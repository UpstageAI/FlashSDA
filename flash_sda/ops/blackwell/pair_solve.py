# Copyright (c) 2026 The Qwen team, Alibaba Group.
# Copyright (c) 2026 Upstage
# Licensed under The MIT License [see LICENSE for details]
#
# SDA pair kernel: group-decayed interaction matrices per 64-chunk.  For
# each group, the kernel runs two partial GEMMs (k k^T and q k^T over the GW
# channels of the group) on operands without decay and then scales each
# GEMM output by the pairwise decay Gam^g defined below (the per-group
# partial GEMMs and post-scale of the paper).
# Derived from flash_qla/ops/gated_delta_rule/chunk/blackwell/kkt_solve.py
# (Qwen/Alibaba, MIT), extended with the group-decay axis and the Pg output.
#
# With group log-decay cumsum gc[s, g] (chunk-local, inclusive; G groups of
# GW = DK/G contiguous key channels) and Gam^g[r,s] = exp(gc[r,g] - gc[s,g]):
#
#   T[r,s] = sum_g Gam^g[r,s] * (kb^g_r . k^g_s)     r > s   (strict lower)
#   a      = A = (I + T)^{-1}                                 (decay BAKED IN)
#   p      = Pg = scale * sum_g Gam^g[r,s] * (q^g_r . k^g_s)  r >= s
#
# Unlike in FlashQLA's scalar-decay gated-delta-rule (GDR) kkt_solve, the
# diagonal-conjugation identity does NOT factor across the group sum, so the
# decay must enter T before the inversion; the fused kernels consume `a` as-is
# (no Gam conjugation) and `p` as the ready-made intra-chunk attention matrix.
# All exponents satisfy gc[r,g] - gc[s,g] <= 0 for r >= s: structurally
# overflow-free at any depth.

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
def tilelang_pair_solve_sda(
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
    beta_shape = (data_batch_size, num_tokens, H)
    g_shape = (data_batch_size, num_tokens, H, G)
    a_shape = (data_batch_size, num_tokens, H, chunk_size)

    @T.macro
    def kernel_body(
        bb,
        bc,
        bh,
        bhg,
        batch_idx,
        chunk_idx,
        seq_start_idx,
        seq_end_idx,
        q,
        k,
        beta,
        g,
        a,
        p,
    ):
        left = seq_start_idx + chunk_idx * block_S
        right = left + block_S

        # group-major operand staging: T.gemm takes qs[gi, :, :] (leading-dim
        # index), which the lowering supports, unlike column slices of a
        # [S, DK] buffer ("bad optional access").  No kb staging: kb_r . k_s
        # = beta_r * (k_r . k_s), so beta folds as a ROW scale after the
        # k k^T gemm -- saves 16KB shared (2 -> 3 blocks/SM) and 1/3 of the
        # global loads.
        qs = T.alloc_shared((G, block_S, GW), dtype=qkva_dtype)
        ks = T.alloc_shared((G, block_S, GW), dtype=qkva_dtype)
        g_shared = T.alloc_shared((block_S, G), dtype=accum_dtype, scope="shared")
        beta_row = T.alloc_shared((block_S,), dtype=accum_dtype, scope="shared")

        a64_fragment = T.alloc_fragment((block_S, block_S), dtype=accum_dtype)
        p64_fragment = T.alloc_fragment((block_S, block_S), dtype=accum_dtype)
        # separate accumulators so the two per-group gemms issue back-to-back
        # (a shared accumulator serializes gemm2 behind gemm1's accum loop)
        partt_fragment = T.alloc_fragment((block_S, block_S), dtype=accum_dtype)
        partp_fragment = T.alloc_fragment((block_S, block_S), dtype=accum_dtype)
        gam_local = T.alloc_local((1,), dtype=accum_dtype)

        a16i_row = T.alloc_fragment((4, 16), dtype=accum_dtype)
        a16i_sum = T.alloc_fragment((4, 16), dtype=accum_dtype)

        a16i_shared = T.alloc_shared((4, 17, 16), dtype=accum_dtype)
        a16o_shared = T.alloc_shared((2, 17, 16), dtype=accum_dtype)
        a16o_fragment = T.alloc_fragment((2, 16, 16), dtype=accum_dtype)

        a32i_fragment = T.alloc_fragment((2, 32, 32), dtype=accum_dtype)
        a32i0_shared = T.alloc_shared((32, 32), dtype=accum_dtype)
        a32i1_shared = T.alloc_shared((32, 32), dtype=accum_dtype)
        a32o_shared = T.alloc_shared((32, 32), dtype=accum_dtype)
        a32o_fragment = T.alloc_fragment((32, 32), dtype=accum_dtype)

        a64_shared = T.alloc_shared((block_S, block_S), dtype=qkva_dtype)

        T.annotate_layout(
            {
                a16i_shared: tilelang.layout.make_linear_layout(a16i_shared),
                a16o_shared: tilelang.layout.make_linear_layout(a16o_shared),
            }
        )

        # Load Q / K group-major (beta folds post-gemm as a row scale).
        # Zero-padded past the doc end.
        if right <= seq_end_idx:
            for j_s, j_k in T.Parallel(block_S, DK):
                qs[j_k // GW, j_s, j_k % GW] = q[bb, left + j_s, bhg, j_k]
            for j_s, j_k in T.Parallel(block_S, DK):
                ks[j_k // GW, j_s, j_k % GW] = k[bb, left + j_s, bhg, j_k]
            for j_s in T.Parallel(block_S):
                beta_row[j_s] = beta[bb, left + j_s, bh]
        else:
            for j_s, j_k in T.Parallel(block_S, DK):
                if left + j_s < seq_end_idx:
                    qs[j_k // GW, j_s, j_k % GW] = q[bb, left + j_s, bhg, j_k]
                else:
                    qs[j_k // GW, j_s, j_k % GW] = 0
            for j_s, j_k in T.Parallel(block_S, DK):
                if left + j_s < seq_end_idx:
                    ks[j_k // GW, j_s, j_k % GW] = k[bb, left + j_s, bhg, j_k]
                else:
                    ks[j_k // GW, j_s, j_k % GW] = 0
            for j_s in T.Parallel(block_S):
                if left + j_s < seq_end_idx:
                    beta_row[j_s] = beta[bb, left + j_s, bh]
                else:
                    beta_row[j_s] = 0

        # Load gc (chunk-local cumsum; tail rows use the last valid token so
        # the pair differences stay finite -- their products are zero anyway)
        for j_s, j_g in T.Parallel(block_S, G):
            if left + j_s < seq_end_idx:
                g_shared[j_s, j_g] = g[bb, left + j_s, bh, j_g]
            else:
                g_shared[j_s, j_g] = g[bb, seq_end_idx - 1, bh, j_g]

        T.sync_threads()

        # T (strict lower, group-decayed) and Pg (lower incl, group-decayed):
        # per group, two [S, S, GW] gemms + Gam^g elementwise accumulation.
        T.clear(a64_fragment)
        T.clear(p64_fragment)
        for gi in T.serial(G):
            T.gemm(
                ks[gi, :, :],
                ks[gi, :, :],
                partt_fragment,
                transpose_B=True,
                clear_accum=True,
            )
            T.gemm(
                qs[gi, :, :],
                ks[gi, :, :],
                partp_fragment,
                transpose_B=True,
                clear_accum=True,
            )
            # one pass over the tile: Gam^g[r, s] = exp(gc[r,g] - gc[s,g])
            # (r >= s, 0 above the diagonal) evaluated once into a
            # per-iteration local (no [S, S] fragment).  Both accumulates are
            # UNPREDICATED: gam = 0 above the diagonal masks the upper
            # triangle, and a64's diagonal is overwritten to 1 below.
            for j_s, j_t in T.Parallel(block_S, block_S):
                gam_local[0] = T.if_then_else(
                    j_s >= j_t,
                    T.exp2((g_shared[j_s, gi] - g_shared[j_t, gi]) * LOG2E),
                    0.0,
                )
                a64_fragment[j_s, j_t] += (
                    partt_fragment[j_s, j_t] * gam_local[0]
                )
                p64_fragment[j_s, j_t] += (
                    partp_fragment[j_s, j_t] * gam_local[0]
                )

        # Store Pg = scale * p64 (reuse a64_shared as the staging buffer)
        for j_s, j_t in T.Parallel(block_S, block_S):
            a64_shared[j_s, j_t] = p64_fragment[j_s, j_t] * scale
        if right <= seq_end_idx:
            T.copy(a64_shared, p[bb, left:right, bh, 0:block_S])
        else:
            for j_s, j_t in T.Parallel(block_S, block_S):
                if left + j_s < seq_end_idx:
                    p[bb, left + j_s, bh, j_t] = a64_shared[j_s, j_t]

        # A = I + StrictLower(beta_r * sum_g partt*gam) -> invert.  The beta
        # row scale (kb_r.k_s = beta_r * k_r.k_s) lands here ONCE instead of
        # per group inside the loop.
        for j_s, j_t in T.Parallel(block_S, block_S):
            if j_s < j_t:
                a64_fragment[j_s, j_t] = 0
            elif j_s == j_t:
                a64_fragment[j_s, j_t] = 1
            else:
                a64_fragment[j_s, j_t] *= beta_row[j_s]

        # Prepare inversion input
        for j_s, j_t in T.Parallel(block_S, block_S):
            if j_s >= 32 and j_t < 32:
                a32o_shared[j_s - 32, j_t] = -a64_fragment[j_s, j_t]
            elif (j_s // 16) == (j_t // 16) + 1:
                a16o_shared[j_s // 32, j_s % 16, j_t % 16] = -a64_fragment[j_s, j_t]
            elif (j_s // 16) == (j_t // 16):
                a16i_shared[j_s // 16, j_s % 16, j_t % 16] = a64_fragment[j_s, j_t]

        # Diagonal 4x16x16
        T.clear(a16i_row)
        for k_s in T.unroll(1, 16):
            for j_s, k_t in T.Parallel(4, 16):
                if k_t < k_s:
                    a16i_row[j_s, k_t] = a16i_shared[j_s, k_s, k_t]
            T.clear(a16i_sum)
            for k_r in T.unroll(k_s):
                for j_s, k_t in T.Parallel(4, 16):
                    a16i_sum[j_s, k_t] -= (
                        a16i_shared[j_s, k_r, k_t] * a16i_row[j_s, k_r]
                    )
            for j_s, k_t in T.Parallel(4, 16):
                if k_t < k_s:
                    a16i_shared[j_s, k_s, k_t] = a16i_sum[j_s, k_t]

        # First level 2x16x16
        T.clear(a16o_fragment)
        for k_r in T.unroll(16):
            for j_s, k_s, k_t in T.Parallel(2, 16, 16):
                a16o_fragment[j_s, k_s, k_t] += (
                    a16i_shared[j_s * 2 + 1, k_s, k_r] * a16o_shared[j_s, k_r, k_t]
                )
        for j_s, k_s, k_t in T.Parallel(2, 16, 16):
            a16o_shared[j_s, k_t, k_s] = a16o_fragment[j_s, k_s, k_t]
        T.clear(a16o_fragment)
        for k_r in T.unroll(16):
            for j_s, k_s, k_t in T.Parallel(2, 16, 16):
                a16o_fragment[j_s, k_s, k_t] += (
                    a16o_shared[j_s, k_r, k_s] * a16i_shared[j_s * 2, k_r, k_t]
                )
        T.copy(a16o_fragment, a16o_shared[:, 0:16, 0:16])

        # Second level 1x32x32
        for j_s, k_s, k_t in T.Parallel(2, 32, 32):
            if k_s < 16 and k_t >= 16:
                a32i_fragment[j_s, k_s, k_t] = 0
        for j_s, k_s, k_t in T.Parallel(2, 32, 32):
            if k_s >= 16 and k_t < 16:
                a32i_fragment[j_s, k_s, k_t] = a16o_shared[j_s, k_s - 16, k_t]
        for j_s, k_s, k_t in T.Parallel(2, 32, 32):
            if k_s // 16 == k_t // 16:
                a32i_fragment[j_s, k_s, k_t] = a16i_shared[
                    j_s * 2 + k_s // 16, k_s % 16, k_t % 16
                ]
        for j_s, k_s, k_t in T.Parallel(2, 32, 32):
            if j_s == 0:
                a32i0_shared[k_s, k_t] = a32i_fragment[j_s, k_s, k_t]
            else:
                a32i1_shared[k_s, k_t] = a32i_fragment[j_s, k_s, k_t]
        T.gemm(a32i1_shared, a32o_shared, a32o_fragment, clear_accum=True)
        T.copy(a32o_fragment, a32o_shared)
        T.gemm(a32o_shared, a32i0_shared, a32o_fragment, clear_accum=True)

        # Combine inversion output
        for j_s, k_s, k_t in T.Parallel(2, 32, 32):
            a64_shared[j_s * 32 + k_s, j_s * 32 + k_t] = a32i_fragment[
                j_s, k_s, k_t
            ]
        for k_s, k_t in T.Parallel(32, 32):
            a64_shared[32 + k_s, k_t] = a32o_fragment[k_s, k_t]
        for k_s, k_t in T.Parallel(32, 32):
            a64_shared[k_s, 32 + k_t] = 0

        # Save A (unmasked)
        if right <= seq_end_idx:
            T.copy(a64_shared, a[bb, left:right, bh, 0:block_S])
        else:
            for j_s, j_t in T.Parallel(block_S, block_S):
                if left + j_s < seq_end_idx:
                    a[bb, left + j_s, bh, j_t] = a64_shared[j_s, j_t]

    if is_varlen:

        @T.prim_func
        def tilelang_pair_solve_sda_kernel(
            q: T.Tensor(k_shape, dtype=qkva_dtype),
            k: T.Tensor(k_shape, dtype=qkva_dtype),
            beta: T.Tensor(beta_shape, dtype=beta_dtype),
            g: T.Tensor(g_shape, dtype=g_dtype),
            cu_seqlens: T.Tensor([real_batch_size + 1], dtype=seqlen_dtype),
            chunk_indices: T.Tensor([num_chunks, 2], dtype=seqlen_dtype),
            a: T.Tensor(a_shape, dtype=qkva_dtype),
            p: T.Tensor(a_shape, dtype=qkva_dtype),
        ):
            with T.Kernel(num_chunks * H, threads=256) as (bch,):
                bc, bh = bch // H, bch % H
                bhg = bh // (H // Hg)

                batch_idx = T.alloc_var("int32")
                chunk_idx = T.alloc_var("int32")
                seq_start_idx = T.alloc_var("int32")
                seq_end_idx = T.alloc_var("int32")

                bb = 0
                batch_idx = chunk_indices[bc, 0]
                chunk_idx = chunk_indices[bc, 1]
                seq_start_idx = cu_seqlens[batch_idx]
                seq_end_idx = cu_seqlens[batch_idx + 1]

                kernel_body(
                    bb,
                    bc,
                    bh,
                    bhg,
                    batch_idx,
                    chunk_idx,
                    seq_start_idx,
                    seq_end_idx,
                    q,
                    k,
                    beta,
                    g,
                    a,
                    p,
                )

    else:

        @T.prim_func
        def tilelang_pair_solve_sda_kernel(
            q: T.Tensor(k_shape, dtype=qkva_dtype),
            k: T.Tensor(k_shape, dtype=qkva_dtype),
            beta: T.Tensor(beta_shape, dtype=beta_dtype),
            g: T.Tensor(g_shape, dtype=g_dtype),
            a: T.Tensor(a_shape, dtype=qkva_dtype),
            p: T.Tensor(a_shape, dtype=qkva_dtype),
            num_chunks: T.int32,
        ):
            with T.Kernel(num_chunks * H, threads=256) as (bch,):
                bc, bh = bch // H, bch % H
                bhg = bh // (H // Hg)

                batch_idx = T.alloc_var("int32")
                chunk_idx = T.alloc_var("int32")
                seq_start_idx = T.alloc_var("int32")
                seq_end_idx = T.alloc_var("int32")

                bb = bc % data_batch_size
                batch_idx = bb
                chunk_idx = bc // data_batch_size
                seq_start_idx = 0
                seq_end_idx = num_tokens

                kernel_body(
                    bb,
                    bc,
                    bh,
                    bhg,
                    batch_idx,
                    chunk_idx,
                    seq_start_idx,
                    seq_end_idx,
                    q,
                    k,
                    beta,
                    g,
                    a,
                    p,
                )

    return tilelang_pair_solve_sda_kernel


def pair_solve_sda(
    q: torch.Tensor,
    k: torch.Tensor,
    beta: torch.Tensor,
    g: torch.Tensor,
    scale: float | None = None,
    chunk_size: int = 64,
    cu_seqlens: Optional[torch.LongTensor] = None,
):
    """Per 64-chunk: A = (I + StrictLower(T_group))^{-1} and Pg (group-decayed
    q-side pair matrix, scale included).  g is the CHUNK-LOCAL CUMSUM of the
    group log-decay, [B, T, H, G] fp32.  beta [B, T, H] (activated) enters as
    an fp32 ROW scale on the k k^T gemm output (kb_r . k_s = beta_r k_r . k_s),
    so no kb operand is staged or loaded."""
    batch_size, num_tokens, Hg, K = k.shape
    _, _, H, G = g.shape
    assert k.dtype == q.dtype and beta.dtype in (k.dtype, torch.float32)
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

    a = torch.empty(
        (batch_size, num_tokens, H, chunk_size), dtype=k.dtype, device=k.device
    )
    p = torch.empty_like(a)

    kernel = tilelang_pair_solve_sda(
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
        kernel(q, k, beta, g, cu_seqlens, chunk_indices, a, p)
    else:
        kernel(q, k, beta, g, a, p, num_chunks)

    return a, p
