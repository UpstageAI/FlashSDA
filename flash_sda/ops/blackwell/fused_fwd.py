# Copyright (c) 2026 The Qwen team, Alibaba Group.
# Copyright (c) 2026 Upstage
# Licensed under The MIT License [see LICENSE for details]
#
# SDA fused chunk forward: group-wise decay variant of FlashQLA's scalar-decay
# gated-delta-rule (GDR) fused forward (derived from
# flash_qla/ops/gated_delta_rule/chunk/blackwell/fused_fwd.py, Qwen/Alibaba,
# MIT).
#
# Math per chunk (C=64 tokens; gc = chunk-local inclusive cumsum of the group
# log-decay, [C, G]; group width GW = DK/G; gr(c) = c // GW):
#   E[s,c]  = exp(gc[s, gr(c)])                  <= 1
#   R[s,c]  = exp(gc[C-1, gr(c)] - gc[s, gr(c)]) <= 1
#   U  = (E (*) KB) @ S0          (erase read; decay pre-folded into operand)
#   W  = WV - U
#   Vd = A @ W                    (A comes DECAY-BAKED from pair_solve)
#   O  = scale * (E (*) Q) @ S0 + Pg @ Vd   (Pg precomputed by pair_solve)
#   S1 = EL (*)_rows S0 + (R (*) K)^T @ Vd
#
# Differences vs the scalar-decay GDR kernel:
#   * this kernel has no P = Q K^T gemm and no pairwise decay work (it does
#     not build the pairwise decay matrix or scale A and P by it): the
#     group-decayed A and Pg arrive precomputed from pair_solve (the
#     diagonal-conjugation identity does not hold across the group sum, so
#     the decay must be baked before the inversion).
#   * per-(token, group) scaling of the operands replaces the per-token
#     scaling of the GEMM outputs (the paper's post-scale is in pair_solve):
#     CONSUMER_V computes E/R ([C, G]) at stage 0 and scales q_shared /
#     k_shared / kb_shared in place (all exponents <= 0).  W = beta (*) V - U
#     and V' = Vd need no further scaling.
#   * beta fold lives IN-KERNEL: the kernel takes raw v and beta [B, T, H];
#     kb_shared is loaded from k (head bhg) and scaled by beta*E, and the
#     erase W uses beta (*) v directly -- no materialized kb / wv tensors.
#   * the chunk seam S *= g_last becomes a per-row-group scale.
#   * p (=Pg) is a new [B,T,H,C] input, single-buffered in p_shared, reloaded
#     each iteration after the O += Pg @ Vd gemm consumed it (p_is_ready /
#     tcbar_4 pair, mirroring the kb pattern).

import torch
import tilelang
import tilelang.language as T

from ...utils import prepare_chunk_offsets


MULTI_PROCESSOR_COUNT = torch.cuda.get_device_properties().multi_processor_count
TARGET_NUM_CTAS = int(MULTI_PROCESSOR_COUNT * 0.7)

LOG2E = 1.442695


@tilelang.jit(
    pass_configs={
        tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True,
        tilelang.PassConfigKey.TL_DISABLE_THREAD_STORAGE_SYNC: True,
    },
)
def tilelang_fused_chunk_sda_fwd(
    H,
    Hg,
    DK,
    DV,
    G,
    chunk_size,
    scale,
    accum_dtype,
    qkva_dtype,
    g_dtype,
    h0_dtype,
    ht_dtype,
    h_dtype,
    o_dtype,
    seqlen_dtype,
    use_initial_state,
    store_final_state,
    store_h,
    store_o,
    is_varlen,
    is_cp,
    state_v_first,
    block_DV=128,
    beta_dtype=None,
):
    beta_dtype = qkva_dtype if beta_dtype is None else beta_dtype
    batch_size = T.dynamic("batch_size")
    num_tokens = T.dynamic("num_tokens")
    num_chunks = T.dynamic("num_chunks")
    raw_batch_size = T.dynamic("raw_batch_size")
    block_S = chunk_size
    GW = DK // G

    if is_varlen:
        q_shape = (1, num_tokens, Hg, DK)
        k_shape = (1, num_tokens, Hg, DK)
        v_shape = (1, num_tokens, H, DV)
        o_shape = (1, num_tokens, H, DV)
        a_shape = (1, num_tokens, H, chunk_size)
        g_shape = (1, num_tokens, H, G)
        beta_shape = (1, num_tokens, H)
        h_shape = (
            (1, num_chunks, H, DV, DK)
            if state_v_first
            else (1, num_chunks, H, DK, DV)
        )
    else:
        q_shape = (batch_size, num_tokens, Hg, DK)
        k_shape = (batch_size, num_tokens, Hg, DK)
        v_shape = (batch_size, num_tokens, H, DV)
        o_shape = (batch_size, num_tokens, H, DV)
        a_shape = (batch_size, num_tokens, H, chunk_size)
        g_shape = (batch_size, num_tokens, H, G)
        beta_shape = (batch_size, num_tokens, H)
        h_shape = (
            (batch_size, num_chunks, H, DV, DK)
            if state_v_first
            else (batch_size, num_chunks, H, DK, DV)
        )
    h0_shape = (
        (batch_size, H, DV, DK)
        if state_v_first
        else (batch_size, H, DK, DV)
    )
    ht_shape = (
        (raw_batch_size, H, DV, DK)
        if state_v_first
        else (raw_batch_size, H, DK, DV)
    )

    @T.prim_func
    def tilelang_fused_chunk_sda_fwd_kernel(
        q: T.Tensor(q_shape, dtype=qkva_dtype),
        k: T.Tensor(k_shape, dtype=qkva_dtype),
        v: T.Tensor(v_shape, dtype=qkva_dtype),
        a: T.Tensor(a_shape, dtype=qkva_dtype),
        p: T.Tensor(a_shape, dtype=qkva_dtype),
        g: T.Tensor(g_shape, dtype=g_dtype),
        beta: T.Tensor(beta_shape, dtype=beta_dtype),
        h0: T.Tensor(h0_shape, dtype=h0_dtype),
        cu_seqlens: T.Tensor([batch_size + 1], dtype=seqlen_dtype),
        chunk_offsets: T.Tensor([batch_size + 1], dtype=seqlen_dtype),
        cp_seq_map: T.Tensor([batch_size], dtype=seqlen_dtype),
        raw_cu_seqlens: T.Tensor([raw_batch_size + 1], dtype=seqlen_dtype),
        o: T.Tensor(o_shape, dtype=o_dtype),
        h: T.Tensor(h_shape, dtype=h_dtype),
        ht: T.Tensor(ht_shape, dtype=ht_dtype),
    ):
        with T.Kernel(T.ceildiv(DV, block_DV) * batch_size * H, threads=512) as (bbhv,):
            bbh, bv = bbhv // T.ceildiv(DV, block_DV), bbhv % T.ceildiv(DV, block_DV)
            bb, bh = bbh // H, bbh % H
            bhg = bh // (H // Hg)

            DV_start = bv * block_DV
            DV_end = (bv + 1) * block_DV

            batch_idx = T.alloc_var("int32")
            seq_start_idx = T.alloc_var("int32")
            seq_end_idx = T.alloc_var("int32")
            seq_split_idx = T.alloc_var("int32")
            chunk_start_idx = T.alloc_var("int32")
            chunk_split_idx = T.alloc_var("int32")

            batch_idx = 0 if is_varlen else bb
            seq_start_idx = cu_seqlens[bb] if is_varlen else 0
            seq_end_idx = cu_seqlens[bb + 1] if is_varlen else num_tokens
            chunk_start_idx = chunk_offsets[bb] if is_varlen else 0

            raw_batch_idx = T.alloc_var("int32")
            raw_seq_end_idx = T.alloc_var("int32")
            need_store_final_state = T.alloc_var("bool")
            raw_batch_idx = cp_seq_map[bb] if is_cp else bb
            raw_seq_end_idx = (
                raw_cu_seqlens[raw_batch_idx + 1] if is_cp else seq_end_idx
            )
            need_store_final_state = store_final_state & (
                raw_seq_end_idx == seq_end_idx
            )

            num_iters = T.alloc_var("int32")
            num_unmasked_iters = T.alloc_var("int32")
            num_iters = T.ceildiv(seq_end_idx - seq_start_idx, block_S)
            num_unmasked_iters = (seq_end_idx - seq_start_idx) // block_S

            q_shared = T.alloc_shared((2, block_S, DK), dtype=qkva_dtype)
            k_shared = T.alloc_shared((2, block_S, DK), dtype=qkva_dtype)
            v_shared = T.alloc_shared((2, block_S, block_DV), dtype=qkva_dtype)
            a_shared = T.alloc_shared((2, block_S, block_S), dtype=qkva_dtype)
            g_shared = T.alloc_shared((2, block_S, G), dtype=accum_dtype, scope="shared")
            beta_shared = T.alloc_shared(
                (2, block_S), dtype=accum_dtype, scope="shared"
            )
            # KB operand, single-buffered: loaded as raw k (head bhg), scaled
            # in place to beta*E (*) k by CONSUMER_V; consumed once per
            # iteration by the U = KBg @ S gemm (tcbar_1).
            kb_shared = T.alloc_shared((block_S, DK), dtype=qkva_dtype)
            # Pg from pair_solve, single-buffered: consumed once per iteration
            # by the O += Pg @ Vd gemm (tcbar_4).
            p_shared = T.alloc_shared((block_S, block_S), dtype=qkva_dtype)

            o_shared = T.alloc_shared((block_S, block_DV), dtype=o_dtype)
            h_shared = T.alloc_shared(
                (block_DV, DK) if state_v_first else (DK, block_DV),
                dtype=qkva_dtype,
            )
            vd_shared = T.alloc_shared((block_S, block_DV), dtype=qkva_dtype)
            g_exp_shared = T.alloc_shared(
                (block_S, G), dtype=accum_dtype, scope="shared"
            )
            g_rev_exp_shared = T.alloc_shared(
                (block_S, G), dtype=accum_dtype, scope="shared"
            )

            if block_DV == 128:
                h_fragment_L = T.alloc_fragment(
                    (64, DK) if state_v_first else (DK, 64), dtype=accum_dtype
                )
                h_fragment_R = T.alloc_fragment(
                    (64, DK) if state_v_first else (DK, 64), dtype=accum_dtype
                )
            else:
                h_fragment = T.alloc_fragment(
                    (block_DV, DK) if state_v_first else (DK, block_DV),
                    dtype=accum_dtype,
                )
            o_fragment = T.alloc_fragment((block_S, block_DV), dtype=accum_dtype)
            v_fragment = T.alloc_fragment((block_S, block_DV), dtype=accum_dtype)
            u_fragment = T.alloc_fragment((block_S, block_DV), dtype=accum_dtype)

            v_tmem = T.alloc_tmem((block_S, block_DV), dtype=accum_dtype)
            o_tmem = T.alloc_tmem((block_S, block_DV), dtype=accum_dtype)
            if block_DV == 128:
                h_tmem_L = T.alloc_tmem(
                    (64, DK) if state_v_first else (DK, 64), dtype=accum_dtype
                )
                h_tmem_R = T.alloc_tmem(
                    (64, DK) if state_v_first else (DK, 64), dtype=accum_dtype
                )
            else:
                h_tmem = T.alloc_tmem(
                    (block_DV, DK) if state_v_first else (DK, block_DV),
                    dtype=accum_dtype,
                )

            tcbar_1 = T.alloc_barrier(arrive_count=1)
            tcbar_2 = T.alloc_barrier(arrive_count=1)
            tcbar_3 = T.alloc_barrier(arrive_count=1)
            tcbar_4 = T.alloc_barrier(arrive_count=1)
            if block_DV == 128:
                tcbar_5a = T.alloc_barrier(arrive_count=1)
                tcbar_5b = T.alloc_barrier(arrive_count=1)
            else:
                tcbar_5 = T.alloc_barrier(arrive_count=1)

            data_is_ready = T.alloc_barrier(arrive_count=[64] * 2)
            data_is_free = T.alloc_barrier(arrive_count=[384] * 2)
            kb_is_ready = T.alloc_barrier(arrive_count=32)
            kb_scaled = T.alloc_barrier(arrive_count=128)
            p_is_ready = T.alloc_barrier(arrive_count=32)

            bar_o = T.alloc_barrier(arrive_count=128)
            bar_0 = T.alloc_barrier(arrive_count=448)
            bar_1 = T.alloc_barrier(arrive_count=256)
            bar_3 = T.alloc_barrier(arrive_count=128)
            bar_4 = T.alloc_barrier(arrive_count=256)
            bar_5 = T.alloc_barrier(arrive_count=288)

            T.use_swizzle(10)

            tx = T.get_thread_binding()

            PRODUCER_NREG = 72
            CONSUMER_V_NREG = 128
            CONSUMER_S_NREG = 168
            CONSUMER_O_NREG = 128

            if tx < 128:
                T.set_max_nreg(CONSUMER_S_NREG, 1)

                # Initialize S
                if block_DV == 128:
                    if use_initial_state:
                        if state_v_first:
                            T.copy(h0[bb, bh, :64, 0:DK], h_fragment_L)
                            T.copy(h0[bb, bh, 64:, 0:DK], h_fragment_R)
                        else:
                            T.copy(h0[bb, bh, 0:DK, :64], h_fragment_L)
                            T.copy(h0[bb, bh, 0:DK, 64:], h_fragment_R)
                    else:
                        T.clear(h_fragment_L)
                        T.clear(h_fragment_R)
                else:
                    if use_initial_state:
                        if state_v_first:
                            T.copy(h0[bb, bh, DV_start:DV_end, 0:DK], h_fragment)
                        else:
                            T.copy(h0[bb, bh, 0:DK, DV_start:DV_end], h_fragment)
                    else:
                        T.clear(h_fragment)

                # Main Loop
                for i_s in T.serial(num_iters):
                    # [STAGE 0]
                    T.barrier_wait(data_is_ready[i_s % 2], (i_s // 2 + 0) % 2)
                    T.barrier_arrive(bar_0)

                    # [STAGE 0] 0
                    T.barrier_wait(bar_0, i_s % 2)
                    # S4[S] S
                    if block_DV == 128:
                        if state_v_first:
                            for j_v, j_k in T.Parallel(64, DK):
                                h_shared[j_v, j_k] = h_fragment_L[j_v, j_k]
                            for j_v, j_k in T.Parallel(64, DK):
                                h_shared[j_v + 64, j_k] = h_fragment_R[j_v, j_k]
                        else:
                            for j_k, j_v in T.Parallel(DK, 64):
                                h_shared[j_k, j_v] = h_fragment_L[j_k, j_v]
                            for j_k, j_v in T.Parallel(DK, 64):
                                h_shared[j_k, j_v + 64] = h_fragment_R[j_k, j_v]
                    else:
                        T.copy(h_fragment, h_shared)
                    T.barrier_arrive(bar_1)

                    # [STAGE 0] 1, 2, 3, 4
                    T.barrier_wait(bar_1, i_s % 2)
                    # S = EL (*)_row-groups S   (per-group last-token decay)
                    if block_DV == 128:
                        if state_v_first:
                            for j_v, j_k in T.Parallel(64, DK):
                                h_fragment_L[j_v, j_k] *= g_exp_shared[
                                    block_S - 1, j_k // GW
                                ]
                            for j_v, j_k in T.Parallel(64, DK):
                                h_fragment_R[j_v, j_k] *= g_exp_shared[
                                    block_S - 1, j_k // GW
                                ]
                        else:
                            for j_k, j_v in T.Parallel(DK, 64):
                                h_fragment_L[j_k, j_v] *= g_exp_shared[
                                    block_S - 1, j_k // GW
                                ]
                            for j_k, j_v in T.Parallel(DK, 64):
                                h_fragment_R[j_k, j_v] *= g_exp_shared[
                                    block_S - 1, j_k // GW
                                ]
                        T.sync_threads(100, 128)
                        T.copy(h_fragment_L, h_tmem_L)
                        T.copy(h_fragment_R, h_tmem_R)
                    else:
                        if state_v_first:
                            for j_v, j_k in T.Parallel(block_DV, DK):
                                h_fragment[j_v, j_k] *= g_exp_shared[
                                    block_S - 1, j_k // GW
                                ]
                        else:
                            for j_k, j_v in T.Parallel(DK, block_DV):
                                h_fragment[j_k, j_v] *= g_exp_shared[
                                    block_S - 1, j_k // GW
                                ]
                        T.copy(h_fragment, h_tmem)
                    T.barrier_arrive(bar_5)

                    # [STAGE 0] 5
                    if block_DV == 128:
                        T.barrier_wait(tcbar_5a, i_s % 2)
                        T.barrier_wait(tcbar_5b, i_s % 2)
                    else:
                        T.barrier_wait(tcbar_5, i_s % 2)

                    T.barrier_arrive(data_is_free[i_s % 2])

                    if block_DV == 128:
                        T.copy(h_tmem_L, h_fragment_L)
                        T.copy(h_tmem_R, h_fragment_R)
                    else:
                        T.copy(h_tmem, h_fragment)

                # Store final S
                if need_store_final_state:
                    if block_DV == 128:
                        if state_v_first:
                            T.copy(h_fragment_L, ht[raw_batch_idx, bh, :64, 0:DK])
                            T.copy(h_fragment_R, ht[raw_batch_idx, bh, 64:, 0:DK])
                        else:
                            T.copy(h_fragment_L, ht[raw_batch_idx, bh, 0:DK, :64])
                            T.copy(h_fragment_R, ht[raw_batch_idx, bh, 0:DK, 64:])
                    else:
                        if state_v_first:
                            T.copy(h_fragment, ht[raw_batch_idx, bh, DV_start:DV_end, 0:DK])
                        else:
                            T.copy(h_fragment, ht[raw_batch_idx, bh, 0:DK, DV_start:DV_end])

            elif tx < 256:
                T.set_max_nreg(CONSUMER_V_NREG, 1)

                # Main Loop
                for i_s in T.serial(num_iters):
                    # [STAGE 0]
                    T.barrier_wait(data_is_ready[i_s % 2], (i_s // 2 + 0) % 2)
                    # Precompute E = exp(gc), R = exp(gc_last - gc)  [C, G]
                    for j_s, j_g in T.Parallel(block_S, G):
                        g_exp_shared[j_s, j_g] = T.exp2(
                            g_shared[i_s % 2, j_s, j_g] * LOG2E
                        )
                    for j_s, j_g in T.Parallel(block_S, G):
                        g_rev_exp_shared[j_s, j_g] = T.if_then_else(
                            seq_start_idx + i_s * block_S + j_s < seq_end_idx,
                            T.exp2(
                                (
                                    g_shared[i_s % 2, block_S - 1, j_g]
                                    - g_shared[i_s % 2, j_s, j_g]
                                )
                                * LOG2E
                            ),
                            0.0,
                        )
                    T.sync_threads(103, 128)
                    # Pre-scale operands in place (per token, per group):
                    #   q <- scale * E (*) q  (feeds O = Qg @ S only; P gemm is
                    #        gone and Pg carries its own scale, so o_tmem needs
                    #        no output-scaling roundtrip at all)
                    #   k <- R (*) k   (feeds S += Kr^T @ V' only)
                    for j_s, j_k in T.Parallel(block_S, DK):
                        q_shared[i_s % 2, j_s, j_k] = (
                            q_shared[i_s % 2, j_s, j_k]
                            * (scale * g_exp_shared[j_s, j_k // GW])
                        )
                    for j_s, j_k in T.Parallel(block_S, DK):
                        k_shared[i_s % 2, j_s, j_k] = (
                            k_shared[i_s % 2, j_s, j_k]
                            * g_rev_exp_shared[j_s, j_k // GW]
                        )
                    #   v <- beta (*) v (WV fold; v arrives RAW)
                    for j_s, j_v in T.Parallel(block_S, block_DV):
                        v_shared[i_s % 2, j_s, j_v] = (
                            v_shared[i_s % 2, j_s, j_v]
                            * beta_shared[i_s % 2, j_s]
                        )
                    #   kb <- beta * E (*) k (feeds U = KBg @ S; beta fold
                    #        lives here -- kb_shared was loaded as raw k)
                    T.barrier_wait(kb_is_ready, i_s % 2)
                    for j_s, j_k in T.Parallel(block_S, DK):
                        kb_shared[j_s, j_k] = (
                            kb_shared[j_s, j_k]
                            * (beta_shared[i_s % 2, j_s]
                               * g_exp_shared[j_s, j_k // GW])
                        )
                    # The previous bar_5 protects S's last E/R read, so scaling
                    # can overlap the state update before we join S at bar_0.
                    T.barrier_arrive(bar_0)
                    T.barrier_wait(bar_0, i_s % 2)
                    T.barrier_arrive(kb_scaled)
                    T.barrier_arrive(bar_1)

                    # [STAGE 0] 2
                    T.barrier_wait(tcbar_1, i_s % 2)
                    T.copy(v_tmem, u_fragment)
                    T.sync_threads(101, 128)
                    # W = WV - U   (v_shared holds WV = beta (*) v since the
                    # stage-0 prescale; U carries beta*E via the kb operand)
                    for j_s, j_v in T.Parallel(block_S, block_DV):
                        u_fragment[j_s, j_v] = (
                            v_shared[i_s % 2, j_s, j_v] - u_fragment[j_s, j_v]
                        )
                    # S2[V] W
                    for j_s, j_v in T.Parallel(block_S, block_DV):
                        v_shared[i_s % 2, j_s, j_v] = u_fragment[j_s, j_v]
                    T.barrier_arrive(bar_3)

                    # [STAGE 0] 3
                    T.barrier_wait(tcbar_3, i_s % 2)
                    T.copy(v_tmem, v_fragment)
                    T.sync_threads(101, 128)
                    # S2[2] Vd
                    T.copy(v_fragment, vd_shared)
                    T.barrier_arrive(bar_4)

                    # [STAGE 0] 4
                    # The state and output GEMMs share Vd. Both finish reading it
                    # before the next bar_0 permits reuse.
                    T.barrier_arrive(bar_5)

                    T.barrier_wait(bar_5, i_s % 2)

                    T.barrier_arrive(data_is_free[i_s % 2])

            elif tx < 384:
                T.set_max_nreg(CONSUMER_O_NREG, 1)

                # Main Loop
                for i_s in T.serial(num_iters):
                    # [STAGE 0]
                    T.barrier_wait(data_is_ready[i_s % 2], (i_s // 2 + 0) % 2)
                    T.barrier_arrive(bar_0)

                    # [STAGE 0] 0, 1
                    T.barrier_wait(bar_0, i_s % 2)
                    # (Gam / Ag / Pg conjugation work is gone: a and p arrive
                    #  decay-baked from pair_solve)

                    # [STAGE 0] 2
                    T.barrier_wait(tcbar_2, i_s % 2)

                    # [STAGE 0] 3
                    # (no o_tmem output scaling: scale*E lives in the q operand and
                    #  Pg carries scale from pair_solve)
                    T.barrier_arrive(bar_4)

                    # [STAGE 0] 4
                    T.barrier_wait(tcbar_4, i_s % 2)

                    # [STAGE 0] 5
                    T.barrier_wait(bar_5, i_s % 2)
                    # S2[S] O
                    T.copy(o_tmem, o_fragment)
                    T.sync_threads(102, 128)
                    T.copy(o_fragment, o_shared)

                    T.barrier_arrive(data_is_free[i_s % 2])

                T.barrier_arrive(bar_o)

            else:
                T.set_max_nreg(PRODUCER_NREG, 0)

                if tx < 384 + 32:
                    for i_s in T.serial(num_iters):
                        T.barrier_arrive(bar_0)

                        T.barrier_wait(bar_0, i_s % 2)

                        T.barrier_wait(bar_1, i_s % 2)
                        # U = KBg @ S   (erase read; E pre-folded by CONSUMER_V)
                        T.barrier_wait(kb_scaled, i_s % 2)
                        T.tcgen05_gemm(
                            kb_shared,
                            h_shared,
                            v_tmem,
                            transpose_B=state_v_first,
                            clear_accum=True,
                            mbar=tcbar_1,
                            use_2cta=False,
                        )
                        # O = Qg @ S
                        T.tcgen05_gemm(
                            q_shared[i_s % 2, :, :],
                            h_shared,
                            o_tmem,
                            transpose_B=state_v_first,
                            clear_accum=True,
                            mbar=tcbar_2,
                            use_2cta=False,
                        )

                        T.barrier_wait(bar_3, i_s % 2)
                        # Vd = A @ W   (A decay-baked)
                        T.tcgen05_gemm(
                            a_shared[i_s % 2, :, :],
                            v_shared[i_s % 2, :, :],
                            v_tmem,
                            clear_accum=True,
                            mbar=tcbar_3,
                            use_2cta=False,
                        )

                        # The next chunk depends on S, not O. Issue the state update first.
                        T.barrier_wait(bar_5, i_s % 2)
                        # S += Kr^T @ V'   (R pre-folded into k by CONSUMER_V)
                        if block_DV == 128:
                            if state_v_first:
                                T.tcgen05_gemm(
                                    vd_shared[:, :64],
                                    k_shared[i_s % 2, :, :],
                                    h_tmem_L,
                                    transpose_A=True,
                                    clear_accum=False,
                                    mbar=tcbar_5a,
                                    use_2cta=False,
                                )
                                T.tcgen05_gemm(
                                    vd_shared[:, 64:],
                                    k_shared[i_s % 2, :, :],
                                    h_tmem_R,
                                    transpose_A=True,
                                    clear_accum=False,
                                    mbar=tcbar_5b,
                                    use_2cta=False,
                                )
                            else:
                                T.tcgen05_gemm(
                                    k_shared[i_s % 2, :, :],
                                    vd_shared[:, :64],
                                    h_tmem_L,
                                    transpose_A=True,
                                    clear_accum=False,
                                    mbar=tcbar_5a,
                                    use_2cta=False,
                                )
                                T.tcgen05_gemm(
                                    k_shared[i_s % 2, :, :],
                                    vd_shared[:, 64:],
                                    h_tmem_R,
                                    transpose_A=True,
                                    clear_accum=False,
                                    mbar=tcbar_5b,
                                    use_2cta=False,
                                )
                        else:
                            if state_v_first:
                                T.tcgen05_gemm(
                                    vd_shared,
                                    k_shared[i_s % 2, :, :],
                                    h_tmem,
                                    transpose_A=True,
                                    clear_accum=False,
                                    mbar=tcbar_5,
                                    use_2cta=False,
                                )
                            else:
                                T.tcgen05_gemm(
                                    k_shared[i_s % 2, :, :],
                                    vd_shared,
                                    h_tmem,
                                    transpose_A=True,
                                    clear_accum=False,
                                    mbar=tcbar_5,
                                    use_2cta=False,
                                )

                        T.barrier_wait(bar_4, i_s % 2)
                        # O += Pg @ Vd (wait tcbar_2: the O = Qg @ S gemm must
                        # have completed before accumulating into o_tmem, since
                        # no RMW stage orders the two in this kernel)
                        T.barrier_wait(tcbar_2, i_s % 2)
                        T.barrier_wait(p_is_ready, i_s % 2)
                        T.tcgen05_gemm(
                            p_shared,
                            vd_shared,
                            o_tmem,
                            clear_accum=False,
                            mbar=tcbar_4,
                            use_2cta=False,
                        )

                elif tx < 384 + 64:
                    for i_s in T.serial(num_unmasked_iters):
                        T.barrier_wait(data_is_free[i_s % 2], (i_s // 2 + 1) % 2)
                        left = seq_start_idx + i_s * block_S
                        right = left + block_S

                        # Load Q
                        T.tma_copy(
                            q[batch_idx, left:right, bhg, 0:DK],
                            q_shared[i_s % 2, :, :],
                            barrier=data_is_ready[i_s % 2],
                        )
                        # Load K
                        T.tma_copy(
                            k[batch_idx, left:right, bhg, 0:DK],
                            k_shared[i_s % 2, :, :],
                            barrier=data_is_ready[i_s % 2],
                        )
                        # Load V
                        T.tma_copy(
                            v[batch_idx, left:right, bh, DV_start:DV_end],
                            v_shared[i_s % 2, :, :],
                            barrier=data_is_ready[i_s % 2],
                        )
                        # Load A
                        T.tma_copy(
                            a[batch_idx, left:right, bh, 0:block_S],
                            a_shared[i_s % 2, :, :],
                            barrier=data_is_ready[i_s % 2],
                        )

                        T.barrier_arrive(data_is_ready[i_s % 2])

                    if num_unmasked_iters < num_iters:
                        T.barrier_wait(data_is_free[num_unmasked_iters % 2], (num_unmasked_iters // 2 + 1) % 2)
                        left = seq_start_idx + num_unmasked_iters * block_S
                        right = left + block_S

                        # Load Q
                        for j_s, j_k in T.Parallel(block_S, DK):
                            if left + j_s < seq_end_idx:
                                q_shared[num_unmasked_iters % 2, j_s, j_k] = q[batch_idx, left + j_s, bhg, j_k]
                            else:
                                q_shared[num_unmasked_iters % 2, j_s, j_k] = 0
                        # Load K
                        for j_s, j_k in T.Parallel(block_S, DK):
                            if left + j_s < seq_end_idx:
                                k_shared[num_unmasked_iters % 2, j_s, j_k] = k[batch_idx, left + j_s, bhg, j_k]
                            else:
                                k_shared[num_unmasked_iters % 2, j_s, j_k] = 0
                        # Load V
                        for j_s, j_v in T.Parallel(block_S, block_DV):
                            if left + j_s < seq_end_idx:
                                v_shared[num_unmasked_iters % 2, j_s, j_v] = v[batch_idx, left + j_s, bh, DV_start + j_v]
                            else:
                                v_shared[num_unmasked_iters % 2, j_s, j_v] = 0
                        # Load A
                        for j_s, j_t in T.Parallel(block_S, block_S):
                            if left + j_s < seq_end_idx:
                                a_shared[num_unmasked_iters % 2, j_s, j_t] = a[batch_idx, left + j_s, bh, j_t]
                            else:
                                a_shared[num_unmasked_iters % 2, j_s, j_t] = 0

                        T.barrier_arrive(data_is_ready[num_unmasked_iters % 2])

                elif tx < 384 + 96:
                    for i_s in T.serial(num_iters):
                        T.barrier_wait(data_is_free[i_s % 2], (i_s // 2 + 1) % 2)
                        left = seq_start_idx + i_s * block_S
                        right = left + block_S

                        # Load gamma + beta (grouped; gamma tail rows repeat
                        # the last valid token so pairwise differences stay
                        # finite; beta tail rows are 0 so W tails vanish)
                        if right <= seq_end_idx:
                            for j_s, j_g in T.Parallel(block_S, G):
                                g_shared[i_s % 2, j_s, j_g] = g[batch_idx, left + j_s, bh, j_g]
                            for j_s in T.Parallel(block_S):
                                beta_shared[i_s % 2, j_s] = beta[batch_idx, left + j_s, bh]
                        else:
                            for j_s, j_g in T.Parallel(block_S, G):
                                if left + j_s < seq_end_idx:
                                    g_shared[i_s % 2, j_s, j_g] = g[batch_idx, left + j_s, bh, j_g]
                                else:
                                    g_shared[i_s % 2, j_s, j_g] = g[batch_idx, seq_end_idx - 1, bh, j_g]
                            for j_s in T.Parallel(block_S):
                                if left + j_s < seq_end_idx:
                                    beta_shared[i_s % 2, j_s] = beta[batch_idx, left + j_s, bh]
                                else:
                                    beta_shared[i_s % 2, j_s] = 0.0

                        T.barrier_arrive(data_is_ready[i_s % 2])

                        # Load KB operand = raw k (single buffer): safe to
                        # overwrite once the previous iteration's U = KBg @ S
                        # gemm has completed.  CONSUMER_V folds beta*E in.
                        if i_s > 0:
                            T.barrier_wait(tcbar_1, (i_s + 1) % 2)
                        if right <= seq_end_idx:
                            T.tma_copy(
                                k[batch_idx, left:right, bhg, 0:DK],
                                kb_shared,
                                barrier=kb_is_ready,
                            )
                        else:
                            for j_s, j_k in T.Parallel(block_S, DK):
                                if left + j_s < seq_end_idx:
                                    kb_shared[j_s, j_k] = k[batch_idx, left + j_s, bhg, j_k]
                                else:
                                    kb_shared[j_s, j_k] = 0
                        T.barrier_arrive(kb_is_ready)

                        # Load Pg (single buffer): safe to overwrite once the
                        # previous iteration's O += Pg @ Vd gemm has completed.
                        if i_s > 0:
                            T.barrier_wait(tcbar_4, (i_s + 1) % 2)
                        if right <= seq_end_idx:
                            T.tma_copy(
                                p[batch_idx, left:right, bh, 0:block_S],
                                p_shared,
                                barrier=p_is_ready,
                            )
                        else:
                            for j_s, j_t in T.Parallel(block_S, block_S):
                                if left + j_s < seq_end_idx:
                                    p_shared[j_s, j_t] = p[batch_idx, left + j_s, bh, j_t]
                                else:
                                    p_shared[j_s, j_t] = 0
                        T.barrier_arrive(p_is_ready)

                else:
                    for i_s in T.serial(num_unmasked_iters):
                        right = seq_start_idx + i_s * block_S
                        left = right - block_S

                        T.barrier_arrive(bar_0)

                        T.barrier_wait(bar_0, i_s % 2)
                        # Store O
                        if i_s > 0 and store_o:
                            T.copy(
                                o_shared,
                                o[batch_idx, left:right, bh, DV_start:DV_end],
                            )
                        T.barrier_arrive(bar_5)

                        T.barrier_wait(bar_1, i_s % 2)
                        # Store S
                        if store_h:
                            if state_v_first:
                                T.copy(
                                    h_shared,
                                    h[batch_idx, chunk_start_idx + i_s, bh, DV_start:DV_end, 0:DK],
                                    disable_tma=True,
                                )
                            else:
                                T.copy(
                                    h_shared,
                                    h[batch_idx, chunk_start_idx + i_s, bh, 0:DK, DV_start:DV_end],
                                    disable_tma=True,
                                )

                    if num_unmasked_iters < num_iters:
                        seq_split_idx = seq_start_idx + num_unmasked_iters * block_S
                        chunk_split_idx = chunk_start_idx + num_unmasked_iters
                        right = seq_split_idx
                        left = right - block_S

                        T.barrier_arrive(bar_0)

                        T.barrier_wait(bar_0, num_unmasked_iters % 2)
                        # Store O
                        if num_unmasked_iters > 0 and store_o:
                            T.copy(
                                o_shared,
                                o[batch_idx, left:right, bh, DV_start:DV_end],
                            )
                        T.barrier_arrive(bar_5)

                        T.barrier_wait(bar_1, num_unmasked_iters % 2)
                        # Store S
                        if store_h:
                            if state_v_first:
                                T.copy(
                                    h_shared,
                                    h[batch_idx, chunk_split_idx, bh, DV_start:DV_end, 0:DK],
                                    disable_tma=True,
                                )
                            else:
                                T.copy(
                                    h_shared,
                                    h[batch_idx, chunk_split_idx, bh, 0:DK, DV_start:DV_end],
                                    disable_tma=True,
                                )

                    seq_split_idx = seq_start_idx + (num_iters - 1) * block_S

                    # Store O
                    T.barrier_wait(bar_o, 0)
                    if store_o:
                        for j_s, j_v in T.Parallel(block_S, block_DV):
                            if seq_split_idx + j_s < seq_end_idx:
                                o[batch_idx, seq_split_idx + j_s, bh, DV_start + j_v] = \
                                    o_shared[j_s, j_v]
                            elif bb == batch_size - 1 and seq_split_idx + j_s < num_tokens:
                                # zero the rows of this chunk that lie past the
                                # end of the last sequence
                                o[batch_idx, seq_split_idx + j_s, bh, DV_start + j_v] = 0

    return tilelang_fused_chunk_sda_fwd_kernel


def fused_sda_fwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    a: torch.Tensor,
    p: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    scale: float | None = None,
    initial_state: torch.Tensor | None = None,
    output_final_state: bool = True,
    output_h: bool = False,
    output_o: bool = True,
    cu_seqlens: torch.LongTensor | None = None,
    cp_seq_map: torch.LongTensor | None = None,
    raw_cu_seqlens: torch.LongTensor | None = None,
    chunk_size: int = 64,
    state_v_first: bool = False,
):
    """v and k arrive RAW: the beta folds (wv = beta (*) v, kb = beta (*) k)
    happen in-kernel from beta [B, T, H] (activated, k.dtype or fp32).  g is the
    chunk-local CUMSUM of the group log-decay [B, T, H, G] fp32; a and p come
    from pair_solve_sda (decay baked in)."""
    batch_size, num_tokens, Hg, K = k.shape
    _, _, H, V = v.shape
    G = g.shape[-1]
    scale = scale if scale is not None else K ** (-0.5)
    assert K == V == 128
    assert chunk_size == 64
    assert K % G == 0
    output_final_state = output_final_state or False
    output_h = output_h or False
    output_o = output_o if output_o is not None else True

    if cu_seqlens is None:
        real_batch_size = batch_size
        num_chunks = tilelang.cdiv(num_tokens, chunk_size) if output_h else 0
        cu_seqlens = torch.empty((batch_size + 1), dtype=torch.int32, device=k.device)
        chunk_offsets = torch.empty(
            (batch_size + 1), dtype=torch.int32, device=k.device
        )
        seqlen_dtype = torch.int32
        is_varlen = False
    else:
        real_batch_size = len(cu_seqlens) - 1
        chunk_offsets, num_chunks = prepare_chunk_offsets(cu_seqlens, chunk_size)
        chunk_offsets = chunk_offsets.to(cu_seqlens.dtype)
        num_chunks = num_chunks if output_h else 0
        seqlen_dtype = cu_seqlens.dtype
        is_varlen = True

    if cp_seq_map is None:
        cp_seq_map = torch.empty(
            (real_batch_size,), dtype=seqlen_dtype, device=k.device
        )
        is_cp = False
    else:
        is_cp = True

    use_initial_state = initial_state is not None
    if initial_state is None:
        initial_state = torch.empty(
            (real_batch_size, H, V, K)
            if state_v_first
            else (real_batch_size, H, K, V),
            dtype=torch.float32, device=k.device,
        )
    h = torch.empty(
        (batch_size, num_chunks, H, V, K)
        if state_v_first
        else (batch_size, num_chunks, H, K, V),
        dtype=k.dtype, device=k.device,
    )
    if raw_cu_seqlens is None:
        raw_cu_seqlens = torch.empty(
            (real_batch_size + 1,), dtype=seqlen_dtype, device=k.device
        )
        final_state = torch.empty(
            (real_batch_size, H, V, K)
            if state_v_first
            else (real_batch_size, H, K, V),
            dtype=torch.float32, device=k.device,
        )
    else:
        final_state = torch.empty(
            (raw_cu_seqlens.shape[0] - 1, H, V, K)
            if state_v_first
            else (raw_cu_seqlens.shape[0] - 1, H, K, V),
            dtype=torch.float32, device=k.device,
        )
    o = torch.empty_like(v)

    grid_size = real_batch_size * H
    if grid_size >= TARGET_NUM_CTAS:
        block_DV = 128
    else:
        block_DV = 64

    kernel = tilelang_fused_chunk_sda_fwd(
        H,
        Hg,
        K,
        V,
        G,
        chunk_size,
        scale,
        qkva_dtype=q.dtype,
        beta_dtype=beta.dtype,
        g_dtype=g.dtype,
        h0_dtype=initial_state.dtype,
        ht_dtype=final_state.dtype,
        h_dtype=h.dtype,
        o_dtype=o.dtype,
        seqlen_dtype=seqlen_dtype,
        accum_dtype="float32",
        use_initial_state=use_initial_state,
        store_final_state=output_final_state,
        store_h=output_h,
        store_o=output_o,
        is_varlen=is_varlen,
        is_cp=is_cp,
        state_v_first=state_v_first,
        block_DV=block_DV,
    )
    kernel(
        q,
        k,
        v,
        a,
        p,
        g,
        beta,
        initial_state,
        cu_seqlens,
        chunk_offsets,
        cp_seq_map,
        raw_cu_seqlens,
        o,
        h,
        final_state,
    )

    if not output_final_state:
        final_state = None
    if not output_h:
        h = None
    if not output_o:
        o = None

    return o, h, final_state
