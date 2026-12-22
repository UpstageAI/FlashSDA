# Copyright (c) 2026 The Qwen team, Alibaba Group.
# Copyright (c) 2026 Upstage
# Licensed under The MIT License [see LICENSE for details]
#
# Built on the kernel structure of FlashQLA's
# gated_delta_rule/chunk/blackwell/kkt_solve.py (Qwen/Alibaba, MIT).
#
# SDA pair-gradient + assembly kernel: the backward counterpart of
# pair_solve, FUSED with the state/pair gradient assembly (so the glue's
# big-tensor elementwise/reduction pass disappears).  Consumes the raw
# intra-chunk gradients dM (strict-lower, w.r.t. T before masking) and dPg
# (raw dO @ Vd^T) plus the state-path grads (dq_s/dk_s/dkb_s from fused_bwd)
# and beta.  Per group g with Gam^g[r,s] = exp(gc[r,g] - gc[s,g]) (exponent
# <= 0 on the kept triangle):
#
#   X^g   = Gam_strict^g (*) dM                    [C, C]
#   Z^g   = scale * (Gam_incl^g (*) dPg)           [C, C]  (incl = strict+diag)
#   dkb_p = X^g   @ kw^g
#   dkw_p = X^g^T @ kb^g  +  Z^g^T @ q^g
#   dq_p  = Z^g   @ kw^g
#
# and assembles (all in the fp32 accumulator fragments):
#
#   dq_t   = dq_s + dq_p                                   -> dq   (bf16)
#   dkb_t  = dkb_s + dkb_p                                 (internal)
#   dkn    = dk_s + dkw_p + beta (*) dkb_t                 -> dk   (bf16)
#   dgc    = sum_w (q (*) dq_t + kb (*) dkb_t - kw (*) dkw_p)  -> [.., G] fp32
#   c1     = sum_w (kw (*) dk_s)                               -> [.., G] fp32
#   dbeta_g = sum_w (kn (*) dkb_t)                             -> [.., G] fp32
#
# dgc folds the pairwise dg identity rowsum(W)-colsum(W) =
# sum(kb (*) dkb_p + q (*) dq_p - kw (*) dkw_p) together with the state
# rowsums rs(dq_s, q) + rs(dkb_s, kb); it must live in fp32 fragments: at
# deep decay the row/col sums nearly cancel (Gam -> diag) and a bf16
# round-trip leaves only noise (~1e-7 fp32 rounding survives parity at
# |g|*T ~ 20k depth).  The caller adds the seam term and cumsums:
# dg_act = revcumsum(dgc + seam) + cumsum(c1) - c1, and
# dbeta = sum(dwv (*) v) + sum_g dbeta_g.
#
# Group slices only ever touch their own DK columns, so each group's outputs
# are stored straight to its column slice (no cross-group accumulation) --
# which also means the groups are INDEPENDENT: the grid is
# (chunk, head, group), one small block each, instead of a serial in-block
# group loop (the kernel is launch/latency-bound, not FLOP-bound; dm/dp are
# re-read by the G blocks of a chunk-head but stay resident in L2).

from typing import Optional

import torch
import tilelang
import tilelang.language as T

from ...utils import prepare_chunk_indices

LOG2E = 1.442695


@tilelang.jit(
    pass_configs={
        tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True,
    },
)
def tilelang_pair_grad_sda(
    H,
    Hg,
    DK,
    G,
    chunk_size,
    scale,
    accum_dtype,
    qkva_dtype,
    g_dtype,
    seqlen_dtype,
    is_varlen,
    beta_dtype=None,
):
    beta_dtype = qkva_dtype if beta_dtype is None else beta_dtype
    data_batch_size = T.dynamic("data_batch_size")
    real_batch_size = T.dynamic("real_batch_size")
    num_tokens = T.dynamic("num_tokens")
    num_chunks = T.dynamic("num_chunks")
    block_S = chunk_size
    GW = DK // G

    k_shape = (data_batch_size, num_tokens, Hg, DK)
    kb_shape = (data_batch_size, num_tokens, H, DK)
    g_shape = (data_batch_size, num_tokens, H, G)
    a_shape = (data_batch_size, num_tokens, H, chunk_size)
    beta_shape = (data_batch_size, num_tokens, H)

    @T.macro
    def kernel_body(
        bb,
        bh,
        bhg,
        gi,
        chunk_idx,
        seq_start_idx,
        seq_end_idx,
        q,
        k,
        g,
        dm,
        dp,
        dq_s,
        dk_s,
        dkb_s,
        beta,
        dq,
        dk,
        dgc,
        c1,
        dbg,
    ):
        left = seq_start_idx + chunk_idx * block_S
        right = left + block_S

        qs = T.alloc_shared((block_S, GW), dtype=qkva_dtype)
        ks = T.alloc_shared((block_S, GW), dtype=qkva_dtype)
        kbs = T.alloc_shared((block_S, GW), dtype=qkva_dtype)
        dqss = T.alloc_shared((block_S, GW), dtype=qkva_dtype)
        dkss = T.alloc_shared((block_S, GW), dtype=qkva_dtype)
        dkbss = T.alloc_shared((block_S, GW), dtype=qkva_dtype)
        # Match the MMA operand swizzle for state loads and bulk output staging.
        T.annotate_layout({
            dqss: tilelang.layout.make_swizzled_layout(dqss),
            dkss: tilelang.layout.make_swizzled_layout(dkss),
            dkbss: tilelang.layout.make_swizzled_layout(dkbss),
        })
        beta_shared = T.alloc_shared((block_S,), dtype=accum_dtype,
                                     scope="shared")
        g_shared = T.alloc_shared((block_S,), dtype=accum_dtype, scope="shared")
        # Decay lanes read four adjacent columns: transpose their bank indices.
        T.annotate_layout({
            g_shared: T.Layout((block_S,), lambda i: (i % 4) * (block_S // 4) + i // 4),
        })
        # dm/dp are overwritten IN PLACE by the group-decayed operands
        # X = Gam_strict (*) dM and Z = scale * Gam_incl (*) dPg (elementwise,
        # same [r,t] slot): -16KB shared -> ~7 blocks/SM instead of 4 on the
        # latency-bound grid.
        x_shared = T.alloc_shared((block_S, block_S), dtype=qkva_dtype)
        z_shared = T.alloc_shared((block_S, block_S), dtype=qkva_dtype)
        gam_local = T.alloc_local((1,), dtype=accum_dtype)
        x_decay = T.alloc_fragment((8, block_S), dtype=accum_dtype)
        z_decay = T.alloc_fragment((8, block_S), dtype=accum_dtype)
        T.annotate_layout({
            x_decay: T.Fragment(
                (8, block_S),
                forward_thread_fn=lambda i, j: (i * block_S + j) // 4,
                forward_index_fn=lambda i, j: j % 4,
            ),
            z_decay: T.Fragment(
                (8, block_S),
                forward_thread_fn=lambda i, j: (i * block_S + j) // 4,
                forward_index_fn=lambda i, j: j % 4,
            ),
        })

        dq_fragment = T.alloc_fragment((block_S, GW), dtype=accum_dtype)
        dk_fragment = T.alloc_fragment((block_S, GW), dtype=accum_dtype)
        dkb_fragment = T.alloc_fragment((block_S, GW), dtype=accum_dtype)
        k_fragment = T.alloc_fragment((block_S, GW), dtype=qkva_dtype)
        q_fragment = T.alloc_fragment((block_S, GW), dtype=qkva_dtype)
        kb_fragment = T.alloc_fragment((block_S, GW), dtype=qkva_dtype)
        dks_fragment = T.alloc_fragment((block_S, GW), dtype=qkva_dtype)

        prod_fragment = T.alloc_fragment((block_S, GW), dtype=accum_dtype)
        red_fragment = T.alloc_fragment((block_S), dtype=accum_dtype)
        dgc_shared = T.alloc_shared((block_S,), dtype=accum_dtype,
                                    scope="shared")
        c1_shared = T.alloc_shared((block_S,), dtype=accum_dtype,
                                   scope="shared")
        dbg_shared = T.alloc_shared((block_S,), dtype=accum_dtype,
                                    scope="shared")

        # Load operands (zero-padded past the doc end); this block only
        # touches its own group's DK slice.  kb = beta (*) k is computed on
        # the fly (beta fold lives in-kernel: no materialized kb tensor).
        if right <= seq_end_idx:
            T.async_copy(dm[bb, left:right, bh, 0:block_S], x_shared)
            T.async_copy(dp[bb, left:right, bh, 0:block_S], z_shared)
            T.async_copy(
                q[bb, left:right, bhg, gi * GW:(gi + 1) * GW], qs)
            T.async_copy(
                k[bb, left:right, bhg, gi * GW:(gi + 1) * GW], ks)
            T.async_copy(
                dq_s[bb, left:right, bh, gi * GW:(gi + 1) * GW], dqss)
            T.async_copy(
                dk_s[bb, left:right, bh, gi * GW:(gi + 1) * GW], dkss)
            T.async_copy(
                dkb_s[bb, left:right, bh, gi * GW:(gi + 1) * GW], dkbss)
        else:
            for j_s, j_w in T.Parallel(block_S, GW):
                if left + j_s < seq_end_idx:
                    qs[j_s, j_w] = q[bb, left + j_s, bhg, gi * GW + j_w]
                else:
                    qs[j_s, j_w] = 0
            for j_s, j_w in T.Parallel(block_S, GW):
                if left + j_s < seq_end_idx:
                    ks[j_s, j_w] = k[bb, left + j_s, bhg, gi * GW + j_w]
                else:
                    ks[j_s, j_w] = 0
            for j_s, j_w in T.Parallel(block_S, GW):
                if left + j_s < seq_end_idx:
                    dqss[j_s, j_w] = dq_s[bb, left + j_s, bh, gi * GW + j_w]
                else:
                    dqss[j_s, j_w] = 0
            for j_s, j_w in T.Parallel(block_S, GW):
                if left + j_s < seq_end_idx:
                    dkss[j_s, j_w] = dk_s[bb, left + j_s, bh, gi * GW + j_w]
                else:
                    dkss[j_s, j_w] = 0
            for j_s, j_w in T.Parallel(block_S, GW):
                if left + j_s < seq_end_idx:
                    dkbss[j_s, j_w] = dkb_s[bb, left + j_s, bh, gi * GW + j_w]
                else:
                    dkbss[j_s, j_w] = 0
            for j_s, j_t in T.Parallel(block_S, block_S):
                if left + j_s < seq_end_idx:
                    x_shared[j_s, j_t] = dm[bb, left + j_s, bh, j_t]
                else:
                    x_shared[j_s, j_t] = 0
            for j_s, j_t in T.Parallel(block_S, block_S):
                if left + j_s < seq_end_idx:
                    z_shared[j_s, j_t] = dp[bb, left + j_s, bh, j_t]
                else:
                    z_shared[j_s, j_t] = 0

        # Load gc (tail rows use the last valid token: differences stay finite)
        for j_s in T.Parallel(block_S):
            if left + j_s < seq_end_idx:
                g_shared[j_s] = g[bb, left + j_s, bh, gi]
                beta_shared[j_s] = beta[bb, left + j_s, bh]
            else:
                g_shared[j_s] = g[bb, seq_end_idx - 1, bh, gi]
                beta_shared[j_s] = 0.0

        if right <= seq_end_idx:
            T.ptx_wait_group(0)
        T.sync_threads()

        # Reuse the staged raw k after its async copy has completed.
        for j_s, j_w in T.Parallel(block_S, GW):
            kbs[j_s, j_w] = ks[j_s, j_w] * beta_shared[j_s]

        # X = Gam_strict (*) dM, Z = scale * Gam_incl (*) dPg -- IN PLACE on
        # the staged dm/dp (one exp2 per pair, held in a per-iteration local
        # instead of a persistent [S, S] fragment: ~128 fewer regs/thread)
        # Separate packed shared transfers from lane-dependent masking.
        # Eight rows bound register lifetime while retaining packed accesses.
        for r in T.serial(block_S // 8):
            T.copy(x_shared[r * 8:(r + 1) * 8, :], x_decay)
            T.copy(z_shared[r * 8:(r + 1) * 8, :], z_decay)
            for i, j_t in T.Parallel(8, block_S):
                j_s = r * 8 + i
                gam_local[0] = T.if_then_else(
                    j_s >= j_t,
                    T.exp2((g_shared[j_s] - g_shared[j_t]) * LOG2E),
                    0.0,
                )
                x_decay[i, j_t] = T.if_then_else(
                    j_s > j_t, x_decay[i, j_t] * gam_local[0], 0.0,
                )
                z_decay[i, j_t] = scale * z_decay[i, j_t] * gam_local[0]
            T.copy(x_decay, x_shared[r * 8:(r + 1) * 8, :])
            T.copy(z_decay, z_shared[r * 8:(r + 1) * 8, :])
        T.sync_threads()

        # dkb_p^g = X @ kw^g
        T.gemm(x_shared, ks, dkb_fragment, clear_accum=True)
        # dq_p^g = Z @ kw^g
        T.gemm(z_shared, ks, dq_fragment, clear_accum=True)
        # dkw_p^g = X^T @ kb^g + Z^T @ q^g
        T.gemm(
            x_shared, kbs, dk_fragment,
            transpose_A=True, clear_accum=True,
        )
        T.gemm(
            z_shared, qs, dk_fragment,
            transpose_A=True, clear_accum=False,
        )

        # totals in fp32: dq_t = dq_s + dq_p, dkb_t = dkb_s + dkb_p
        # (dk_fragment stays PAIR-only until the dgc reduce below)
        # Keep bf16 operands packed; c1 must round its product before reduction.
        T.copy(ks, k_fragment)
        T.copy(qs, q_fragment)
        T.copy(kbs, kb_fragment)
        T.copy(dkss, dks_fragment)
        for j_s, j_w in T.Parallel(block_S, GW):
            dq_fragment[j_s, j_w] += dqss[j_s, j_w]
            dkb_fragment[j_s, j_w] += dkbss[j_s, j_w]

        # dgc[:, g] = sum_w (q (*) dq_t + kb (*) dkb_t - kw (*) dkw_p)
        # (folds the pairwise rowsum(W)-colsum(W) identity with the state
        # rowsums; fp32 accumulators keep the deep-decay cancellation exact)
        for j_s, j_w in T.Parallel(block_S, GW):
            prod_fragment[j_s, j_w] = (
                kb_fragment[j_s, j_w] * dkb_fragment[j_s, j_w]
                + q_fragment[j_s, j_w] * dq_fragment[j_s, j_w]
                - k_fragment[j_s, j_w] * dk_fragment[j_s, j_w]
            )
        # Four rows/thread have disjoint workspace slots; share their barriers.
        T.reduce_sum(prod_fragment, red_fragment, dim=1, clear=True,
                     batch=4 if GW == 16 else 1)
        T.copy(red_fragment, dgc_shared)

        # c1[:, g] = sum_w (kw (*) dk_state)
        for j_s, j_w in T.Parallel(block_S, GW):
            prod_fragment[j_s, j_w] = k_fragment[j_s, j_w] * dks_fragment[j_s, j_w]
        T.reduce_sum(prod_fragment, red_fragment, dim=1, clear=True,
                     batch=4 if GW == 16 else 1)
        T.copy(red_fragment, c1_shared)

        # dbeta_g[:, g] = sum_w (kn (*) dkb_t)
        for j_s, j_w in T.Parallel(block_S, GW):
            prod_fragment[j_s, j_w] = k_fragment[j_s, j_w] * dkb_fragment[j_s, j_w]
        T.reduce_sum(prod_fragment, red_fragment, dim=1, clear=True,
                     batch=4 if GW == 16 else 1)
        T.copy(red_fragment, dbg_shared)

        # dkn = dk_s + dkw_p + beta (*) dkb_t
        for j_s, j_w in T.Parallel(block_S, GW):
            dk_fragment[j_s, j_w] += (
                dks_fragment[j_s, j_w] + beta_shared[j_s] * dkb_fragment[j_s, j_w]
            )
        T.sync_threads()

        if right <= seq_end_idx:
            # State operands are dead; reuse their shared tiles for bulk stores.
            T.copy(dq_fragment, dqss)
            T.copy(dk_fragment, dkss)
            T.copy(dqss, dq[bb, left:right, bh, gi * GW:(gi + 1) * GW],
                   disable_tma=True)
            T.copy(dkss, dk[bb, left:right, bh, gi * GW:(gi + 1) * GW],
                   disable_tma=True)
        else:
            for j_s, j_w in T.Parallel(block_S, GW):
                if left + j_s < seq_end_idx:
                    dq[bb, left + j_s, bh, gi * GW + j_w] = dq_fragment[j_s, j_w]
            for j_s, j_w in T.Parallel(block_S, GW):
                if left + j_s < seq_end_idx:
                    dk[bb, left + j_s, bh, gi * GW + j_w] = dk_fragment[j_s, j_w]
        for j_s in T.Parallel(block_S):
            if left + j_s < seq_end_idx:
                dgc[bb, left + j_s, bh, gi] = dgc_shared[j_s]
                c1[bb, left + j_s, bh, gi] = c1_shared[j_s]
                dbg[bb, left + j_s, bh, gi] = dbg_shared[j_s]

    if is_varlen:

        @T.prim_func
        def tilelang_pair_grad_sda_kernel(
            q: T.Tensor(k_shape, dtype=qkva_dtype),
            k: T.Tensor(k_shape, dtype=qkva_dtype),
            g: T.Tensor(g_shape, dtype=g_dtype),
            dm: T.Tensor(a_shape, dtype=qkva_dtype),
            dp: T.Tensor(a_shape, dtype=qkva_dtype),
            dq_s: T.Tensor(kb_shape, dtype=qkva_dtype),
            dk_s: T.Tensor(kb_shape, dtype=qkva_dtype),
            dkb_s: T.Tensor(kb_shape, dtype=qkva_dtype),
            beta: T.Tensor(beta_shape, dtype=beta_dtype),
            cu_seqlens: T.Tensor([real_batch_size + 1], dtype=seqlen_dtype),
            chunk_indices: T.Tensor([num_chunks, 2], dtype=seqlen_dtype),
            dq: T.Tensor(kb_shape, dtype=qkva_dtype),
            dk: T.Tensor(kb_shape, dtype=qkva_dtype),
            dgc: T.Tensor(g_shape, dtype=g_dtype),
            c1: T.Tensor(g_shape, dtype=g_dtype),
            dbg: T.Tensor(g_shape, dtype=g_dtype),
        ):
            with T.Kernel(num_chunks * H * G, threads=128) as (bchg,):
                bc, bh, gi = bchg // (H * G), (bchg // G) % H, bchg % G
                bhg = bh // (H // Hg)

                batch_idx = T.alloc_var("int32")
                chunk_idx = T.alloc_var("int32")
                seq_start_idx = T.alloc_var("int32")
                seq_end_idx = T.alloc_var("int32")

                batch_idx = chunk_indices[bc, 0]
                chunk_idx = chunk_indices[bc, 1]
                seq_start_idx = cu_seqlens[batch_idx]
                seq_end_idx = cu_seqlens[batch_idx + 1]

                kernel_body(
                    0, bh, bhg, gi, chunk_idx, seq_start_idx, seq_end_idx,
                    q, k, g, dm, dp, dq_s, dk_s, dkb_s, beta,
                    dq, dk, dgc, c1, dbg,
                )

    else:

        @T.prim_func
        def tilelang_pair_grad_sda_kernel(
            q: T.Tensor(k_shape, dtype=qkva_dtype),
            k: T.Tensor(k_shape, dtype=qkva_dtype),
            g: T.Tensor(g_shape, dtype=g_dtype),
            dm: T.Tensor(a_shape, dtype=qkva_dtype),
            dp: T.Tensor(a_shape, dtype=qkva_dtype),
            dq_s: T.Tensor(kb_shape, dtype=qkva_dtype),
            dk_s: T.Tensor(kb_shape, dtype=qkva_dtype),
            dkb_s: T.Tensor(kb_shape, dtype=qkva_dtype),
            beta: T.Tensor(beta_shape, dtype=beta_dtype),
            dq: T.Tensor(kb_shape, dtype=qkva_dtype),
            dk: T.Tensor(kb_shape, dtype=qkva_dtype),
            dgc: T.Tensor(g_shape, dtype=g_dtype),
            c1: T.Tensor(g_shape, dtype=g_dtype),
            dbg: T.Tensor(g_shape, dtype=g_dtype),
            num_chunks: T.int32,
        ):
            with T.Kernel(num_chunks * H * G, threads=128) as (bchg,):
                bc, bh, gi = bchg // (H * G), (bchg // G) % H, bchg % G
                bhg = bh // (H // Hg)

                bb = bc % data_batch_size
                chunk_idx = T.alloc_var("int32")
                seq_start_idx = T.alloc_var("int32")
                seq_end_idx = T.alloc_var("int32")
                chunk_idx = bc // data_batch_size
                seq_start_idx = 0
                seq_end_idx = num_tokens

                kernel_body(
                    bb, bh, bhg, gi, chunk_idx, seq_start_idx, seq_end_idx,
                    q, k, g, dm, dp, dq_s, dk_s, dkb_s, beta,
                    dq, dk, dgc, c1, dbg,
                )

    return tilelang_pair_grad_sda_kernel


def pair_grad_sda(
    q: torch.Tensor,
    k: torch.Tensor,
    g: torch.Tensor,
    dm: torch.Tensor,
    dp: torch.Tensor,
    dq_s: torch.Tensor,
    dk_s: torch.Tensor,
    dkb_s: torch.Tensor,
    beta: torch.Tensor,
    scale: float | None = None,
    chunk_size: int = 64,
    cu_seqlens: Optional[torch.LongTensor] = None,
    inplace_seams: bool = False,
):
    """Pairwise-path gradients from the raw intra-chunk gradients dm
    (strict-lower dM) and dp (raw dPg), FUSED with the state/pair assembly
    (see file header).  kb = beta (*) k is formed in-kernel.  g is the
    CHUNK-LOCAL CUMSUM of the group log-decay, [B, T, H, G] fp32.  Returns:
      dq  = dq_s + dq_p                     [B, T, H, DK] (q operand grad)
      dk  = dk_s + dkw_p + beta (*) dkb_t   [B, T, H, DK] (kn operand grad)
      dgc = pre-cumsum gate grad, seam NOT included        [B, T, H, G] fp32
      c1  = rs(dk_s, kw) cumsum piece                      [B, T, H, G] fp32
      dbg = rs(dkb_t, kn) dbeta piece                      [B, T, H, G] fp32
    """
    batch_size, num_tokens, Hg, K = k.shape
    _, _, H, G = g.shape
    assert k.dtype == q.dtype == dm.dtype == dp.dtype
    assert dq_s.dtype == dk_s.dtype == dkb_s.dtype == k.dtype
    assert beta.dtype in (k.dtype, torch.float32)
    assert K == 128
    assert chunk_size == 64
    assert K % G == 0 and G <= 64
    scale = scale if scale is not None else K ** -0.5

    if cu_seqlens is None:
        num_chunks = batch_size * tilelang.cdiv(num_tokens, chunk_size)
        seqlen_dtype = "int32"
        is_varlen = False
    else:
        chunk_indices = prepare_chunk_indices(cu_seqlens, chunk_size)
        seqlen_dtype = cu_seqlens.dtype
        is_varlen = True

    # empty is safe: every valid token belongs to exactly one doc-chunk block,
    # which stores all its valid rows (ragged tails past seq_end are the NEXT
    # doc's tokens, covered by that doc's chunks)
    if inplace_seams:
        # Alias the outputs onto the seam-grad inputs (dq <- dq_s, dk <- dk_s).
        # Safe: the grid partitions (token, head, K-slice) tiles disjointly and
        # every block stages its dq_s/dk_s tile into shared memory (behind a
        # wait+barrier) before the final write to the same tile -- no block
        # reads another block's output region.  Saves 2 x [B,T,H,DK] transient
        # buffers at the backward peak; dq_s/dk_s must be dead to the caller.
        dq, dk = dq_s, dk_s
    else:
        dq = torch.empty(
            (batch_size, num_tokens, H, K), dtype=k.dtype, device=k.device
        )
        dk = torch.empty_like(dq)
    dgc = torch.empty_like(g)
    c1 = torch.empty_like(g)
    dbg = torch.empty_like(g)

    kernel = tilelang_pair_grad_sda(
        H,
        Hg,
        K,
        G,
        chunk_size,
        scale,
        qkva_dtype=k.dtype,
        beta_dtype=beta.dtype,
        g_dtype=g.dtype,
        seqlen_dtype=seqlen_dtype,
        accum_dtype="float32",
        is_varlen=is_varlen,
    )
    if is_varlen:
        kernel(q, k, g, dm, dp, dq_s, dk_s, dkb_s, beta,
               cu_seqlens, chunk_indices, dq, dk, dgc, c1, dbg)
    else:
        kernel(q, k, g, dm, dp, dq_s, dk_s, dkb_s, beta,
               dq, dk, dgc, c1, dbg, num_chunks)

    return dq, dk, dgc, c1, dbg
