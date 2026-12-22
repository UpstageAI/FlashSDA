# Copyright (c) 2026 The Qwen team, Alibaba Group.
# Copyright (c) 2026 Upstage
# Licensed under The MIT License [see LICENSE for details]
#
# SDA group-decay variant of FlashQLA's gated-delta-rule (GDR) fused backward
# (derived from flash_qla/ops/gated_delta_rule/chunk/blackwell/fused_bwd.py,
# Qwen/Alibaba, MIT).
#
# Forward being differentiated (per chunk; A and Pg DECAY-BAKED from
# pair_solve; E/R/EL per (token, group), GW = DK/G):
#   U = (E (*) KB) @ S0,  W = WV - U,  Vd = A @ W
#   O = (scale*E (*) Q) @ S0 + Pg @ Vd
#   S1 = EL (*)_row-groups S0 + (R (*) K)^T @ Vd
#
# CONSUMER_K scales q (scale*E) and k (R) in shared memory at stage 01
# for the first chunk and during the previous iteration for later chunks.
# It folds beta*E into the raw k in kb_shared at stage 01. The first GEMM
# waits for k_scaled. No kb tensor is materialized in global memory.
# v also arrives raw: W = beta (*) v - U folds wv on the fly. The pairwise
# work exits the kernel entirely:
#   * dM  = StrictLower(-A^T dA A^T) and dPg = dO @ Vd^T are STORED RAW to
#     global; the pair_grad kernel turns them into the group-decayed
#     dq/dk/dkb contributions (this kernel has none of the GDR kernel's
#     stages for that work).
#   * every dg term except the chunk seam reduces to a group-rowsum of
#     output (*) input tensors, so dg here holds ONLY the seam term (written
#     at each chunk's last valid token; host pre-fills zeros) and the glue
#     assembles the rest -- see flash_sda/ops/__init__ glue.
#
# Kernel mechanics: dv_tmem doubles as the dKB
# accumulator after stage 05; guarded fragment stores must be a single `if`
# with no `elif`/`else` (an if/else pair lowers to an unconditional
# select-store that races the neighbouring doc's CTA -- host tail-zeros
# instead); kb_shared is single-buffered (kb_free / kb_ready pair).
# Only state_v_first=False is ported.

import torch
import tilelang
import tilelang.language as T

from ...utils import prepare_chunk_offsets

LOG2E = 1.442695


@tilelang.jit(
    pass_configs={
        tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True,
        tilelang.PassConfigKey.TL_DISABLE_DATA_RACE_CHECK: True,
    },
)
def tilelang_fused_chunk_sda_bwd(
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
    h_dtype,
    o_dtype,
    seqlen_dtype,
    is_varlen,
    use_dht,
    beta_dtype=None,
):
    beta_dtype = qkva_dtype if beta_dtype is None else beta_dtype
    batch_size = T.dynamic("batch_size")
    num_tokens = T.dynamic("num_tokens")
    num_chunks = T.dynamic("num_chunks")
    block_S = chunk_size
    GW = DK // G

    if is_varlen:
        q_shape = (1, num_tokens, Hg, DK)
        k_shape = (1, num_tokens, Hg, DK)
        v_shape = (1, num_tokens, H, DV)
        o_shape = (1, num_tokens, H, DV)
        a_shape = (1, num_tokens, H, chunk_size)
        g_shape = (1, num_tokens, H, G)
        kb_shape = (1, num_tokens, H, DK)
        beta_shape = (1, num_tokens, H)
        h_shape = (1, num_chunks, H, DK, DV)
    else:
        q_shape = (batch_size, num_tokens, Hg, DK)
        k_shape = (batch_size, num_tokens, Hg, DK)
        v_shape = (batch_size, num_tokens, H, DV)
        o_shape = (batch_size, num_tokens, H, DV)
        a_shape = (batch_size, num_tokens, H, chunk_size)
        g_shape = (batch_size, num_tokens, H, G)
        kb_shape = (batch_size, num_tokens, H, DK)
        beta_shape = (batch_size, num_tokens, H)
        h_shape = (batch_size, num_chunks, H, DK, DV)
    h0_shape = (batch_size, H, DK, DV)
    ht_shape = (batch_size, H, DK, DV)

    @T.prim_func
    def tilelang_fused_chunk_sda_bwd_kernel(
        do: T.Tensor(o_shape, dtype=o_dtype),
        dht: T.Tensor(ht_shape, dtype=accum_dtype),
        q: T.Tensor(q_shape, dtype=qkva_dtype),
        k: T.Tensor(k_shape, dtype=qkva_dtype),
        v: T.Tensor(v_shape, dtype=qkva_dtype),
        a: T.Tensor(a_shape, dtype=qkva_dtype),
        p: T.Tensor(a_shape, dtype=qkva_dtype),
        g: T.Tensor(g_shape, dtype=g_dtype),
        beta: T.Tensor(beta_shape, dtype=beta_dtype),
        h: T.Tensor(h_shape, dtype=h_dtype),
        cu_seqlens: T.Tensor([batch_size + 1], dtype=seqlen_dtype),
        chunk_offsets: T.Tensor([batch_size + 1], dtype=seqlen_dtype),
        dq: T.Tensor(v_shape, dtype=qkva_dtype),
        dk: T.Tensor(v_shape, dtype=qkva_dtype),
        dv: T.Tensor(v_shape, dtype=qkva_dtype),
        dg: T.Tensor(g_shape, dtype=g_dtype),
        dkb: T.Tensor(kb_shape, dtype=qkva_dtype),
        dm: T.Tensor(a_shape, dtype=qkva_dtype),
        dpg: T.Tensor(a_shape, dtype=qkva_dtype),
        dh0: T.Tensor(h0_shape, dtype=accum_dtype),
    ):
        with T.Kernel(batch_size * H, threads=512) as (bbh,):
            bb, bh = bbh // H, bbh % H
            bhg = bh // (H // Hg)

            batch_idx = T.alloc_var("int32")
            seq_start_idx = T.alloc_var("int32")
            seq_end_idx = T.alloc_var("int32")
            chunk_start_idx = T.alloc_var("int32")
            batch_idx = 0 if is_varlen else bb
            seq_start_idx = cu_seqlens[bb] if is_varlen else 0
            seq_end_idx = cu_seqlens[bb + 1] if is_varlen else num_tokens
            chunk_start_idx = chunk_offsets[bb] if is_varlen else 0

            num_iters = T.alloc_var("int32")
            num_iters = T.ceildiv(seq_end_idx - seq_start_idx, block_S)

            do_shared = T.alloc_shared((block_S, DV), dtype=o_dtype)
            q_shared = T.alloc_shared((block_S, DK), dtype=qkva_dtype)
            k_shared = T.alloc_shared((block_S, DK), dtype=qkva_dtype)
            v_shared = T.alloc_shared((block_S, DV), dtype=qkva_dtype)
            a_shared = T.alloc_shared((block_S, block_S), dtype=qkva_dtype)
            p_shared = T.alloc_shared((block_S, block_S), dtype=qkva_dtype)
            h_shared = T.alloc_shared((DK, DV), dtype=h_dtype)
            g_shared = T.alloc_shared((block_S, G), dtype=accum_dtype, scope="shared")
            g_exp_shared = T.alloc_shared(
                (block_S, G), dtype=accum_dtype, scope="shared"
            )
            g_rev_exp_shared = T.alloc_shared(
                (block_S, G), dtype=accum_dtype, scope="shared"
            )
            kb_shared = T.alloc_shared((block_S, DK), dtype=qkva_dtype)
            beta_row_shared = T.alloc_shared(
                (block_S,), dtype=accum_dtype, scope="shared"
            )

            # seam reduction staging (row sums over DK -> per-group buckets)
            seam_shared = T.alloc_shared((DK), dtype=accum_dtype, scope="shared")

            tmp_shared_1_2 = T.alloc_shared((block_S, block_S), dtype=qkva_dtype)
            tmp_shared_2_1 = T.alloc_shared((block_S, DK), dtype=qkva_dtype)
            tmp_shared_2_2 = T.alloc_shared((block_S, DK), dtype=qkva_dtype)
            tmp_shared_2_3 = T.alloc_shared((block_S, DK), dtype=qkva_dtype)
            tmp_shared_4_1 = T.alloc_shared((DK, DV), dtype=qkva_dtype)

            # CONSUMER_K
            dk_fragment = T.alloc_fragment((block_S, DK), dtype=accum_dtype)
            dv_fragment = T.alloc_fragment((block_S, DK), dtype=accum_dtype)

            # CONSUMER_A
            a_fragment = T.alloc_fragment((block_S, block_S), dtype=accum_dtype)
            dp_fragment = T.alloc_fragment((block_S, block_S), dtype=accum_dtype)
            da_fragment = T.alloc_fragment((block_S, block_S), dtype=accum_dtype)
            u_fragment = T.alloc_fragment((block_S, DK), dtype=accum_dtype)
            dq_fragment = T.alloc_fragment((block_S, DK), dtype=accum_dtype)
            odot_fragment_2 = T.alloc_fragment((block_S, DK), dtype=accum_dtype)

            # CONSUMER_S
            dh_fragment_L = T.alloc_fragment((DK, DV // 2), dtype=accum_dtype)
            dh_fragment_R = T.alloc_fragment((DK, DV // 2), dtype=accum_dtype)
            reduce_fragment = T.alloc_fragment((128, 2), dtype=accum_dtype)
            seam_row_fragment = T.alloc_fragment((128,), dtype=accum_dtype)
            seam_group_fragment = T.alloc_fragment((G, GW), dtype=accum_dtype)
            seam_group_sum = T.alloc_fragment((G,), dtype=accum_dtype)

            a_tmem = T.alloc_tmem((block_S, block_S), dtype=accum_dtype)
            da_tmem = T.alloc_tmem((block_S, block_S), dtype=accum_dtype)
            dp_tmem = T.alloc_tmem((block_S, block_S), dtype=accum_dtype)
            u_tmem = T.alloc_tmem((block_S, DK), dtype=accum_dtype)
            dq_tmem = T.alloc_tmem((block_S, DK), dtype=accum_dtype)
            dk_tmem = T.alloc_tmem((block_S, DK), dtype=accum_dtype)
            dv_tmem = T.alloc_tmem((block_S, DK), dtype=accum_dtype)
            dh_tmem_L = T.alloc_tmem((DK, DV // 2), dtype=accum_dtype)
            dh_tmem_R = T.alloc_tmem((DK, DV // 2), dtype=accum_dtype)

            tcbar_01 = T.alloc_barrier(arrive_count=1)
            tcbar_02 = T.alloc_barrier(arrive_count=1)
            tcbar_03 = T.alloc_barrier(arrive_count=1)
            tcbar_04 = T.alloc_barrier(arrive_count=1)
            tcbar_05a = T.alloc_barrier(arrive_count=1)
            tcbar_05b = T.alloc_barrier(arrive_count=1)
            tcbar_06 = T.alloc_barrier(arrive_count=1)
            tcbar_07 = T.alloc_barrier(arrive_count=1)
            tcbar_08 = T.alloc_barrier(arrive_count=1)
            tcbar_09 = T.alloc_barrier(arrive_count=1)
            tcbar_11a = T.alloc_barrier(arrive_count=1)
            tcbar_11b = T.alloc_barrier(arrive_count=1)
            tcbar_13a = T.alloc_barrier(arrive_count=1)
            tcbar_13b = T.alloc_barrier(arrive_count=1)
            tcbar_14a = T.alloc_barrier(arrive_count=1)
            tcbar_14b = T.alloc_barrier(arrive_count=1)
            kb_ready = T.alloc_barrier(arrive_count=32)
            kb_free = T.alloc_barrier(arrive_count=128)
            k_scaled = T.alloc_barrier(arrive_count=128)
            # S prepares the next decay tables while K waits for the next Q/K loads.
            g_ready = T.alloc_barrier(arrive_count=32)
            g_prepared = T.alloc_barrier(arrive_count=128)
            qk_ready = T.alloc_barrier(arrive_count=32)

            # 16 stages
            bar_00 = T.alloc_barrier(arrive_count=480)
            bar_01 = T.alloc_barrier(arrive_count=288)
            bar_02 = T.alloc_barrier(arrive_count=288)
            bar_03 = T.alloc_barrier(arrive_count=256)
            bar_04 = T.alloc_barrier(arrive_count=384)
            bar_05 = T.alloc_barrier(arrive_count=288)
            bar_06 = T.alloc_barrier(arrive_count=256)
            bar_07 = T.alloc_barrier(arrive_count=256)
            bar_08 = T.alloc_barrier(arrive_count=384)
            bar_09 = T.alloc_barrier(arrive_count=256)
            bar_10 = T.alloc_barrier(arrive_count=288)
            bar_11 = T.alloc_barrier(arrive_count=256)
            bar_13 = T.alloc_barrier(arrive_count=128)
            bar_13a = T.alloc_barrier(arrive_count=128)
            bar_14 = T.alloc_barrier(arrive_count=256)
            bar_15 = T.alloc_barrier(arrive_count=256)

            T.annotate_layout(
                {
                    do_shared: tilelang.layout.make_swizzled_layout(do_shared),
                    q_shared: tilelang.layout.make_swizzled_layout(q_shared),
                    k_shared: tilelang.layout.make_swizzled_layout(k_shared),
                    v_shared: tilelang.layout.make_swizzled_layout(v_shared),
                    a_shared: tilelang.layout.make_swizzled_layout(a_shared),
                    p_shared: tilelang.layout.make_swizzled_layout(p_shared),
                    h_shared: tilelang.layout.make_swizzled_layout(h_shared),
                    kb_shared: tilelang.layout.make_swizzled_layout(kb_shared),
                    tmp_shared_1_2: tilelang.layout.make_swizzled_layout(
                        tmp_shared_1_2
                    ),
                    tmp_shared_2_1: tilelang.layout.make_swizzled_layout(
                        tmp_shared_2_1
                    ),
                    tmp_shared_2_2: tilelang.layout.make_swizzled_layout(
                        tmp_shared_2_2
                    ),
                    tmp_shared_2_3: tilelang.layout.make_swizzled_layout(
                        tmp_shared_2_3
                    ),
                    tmp_shared_4_1: tilelang.layout.make_swizzled_layout(
                        tmp_shared_4_1
                    ),
                }
            )

            tx = T.get_thread_binding()

            PRODUCER_NREG = 48
            CONSUMER_K_NREG = 152
            CONSUMER_A_NREG = 136
            CONSUMER_S_NREG = 176

            # Prefetch the last chunk of data
            T.copy(
                h[batch_idx, chunk_start_idx + num_iters - 1, bh, 0:DK, 0:DV],
                h_shared,
            )
            for j_s, j_k in T.Parallel(block_S, DK):
                if seq_start_idx + (num_iters - 1) * block_S + j_s < seq_end_idx:
                    q_shared[j_s, j_k] = q[batch_idx, seq_start_idx + (num_iters - 1) * block_S + j_s, bhg, j_k]
                else:
                    q_shared[j_s, j_k] = 0
            for j_s, j_k in T.Parallel(block_S, DK):
                if seq_start_idx + (num_iters - 1) * block_S + j_s < seq_end_idx:
                    k_shared[j_s, j_k] = k[batch_idx, seq_start_idx + (num_iters - 1) * block_S + j_s, bhg, j_k]
                else:
                    k_shared[j_s, j_k] = 0
            for j_s, j_v in T.Parallel(block_S, DV):
                if seq_start_idx + (num_iters - 1) * block_S + j_s < seq_end_idx:
                    v_shared[j_s, j_v] = v[batch_idx, seq_start_idx + (num_iters - 1) * block_S + j_s, bh, j_v]
                else:
                    v_shared[j_s, j_v] = 0
            for j_s, j_t in T.Parallel(block_S, block_S):
                if seq_start_idx + (num_iters - 1) * block_S + j_s < seq_end_idx:
                    a_shared[j_s, j_t] = a[batch_idx, seq_start_idx + (num_iters - 1) * block_S + j_s, bh, j_t]
                else:
                    a_shared[j_s, j_t] = 0
            for j_s, j_t in T.Parallel(block_S, block_S):
                if seq_start_idx + (num_iters - 1) * block_S + j_s < seq_end_idx:
                    p_shared[j_s, j_t] = p[batch_idx, seq_start_idx + (num_iters - 1) * block_S + j_s, bh, j_t]
                else:
                    p_shared[j_s, j_t] = 0
            for j_s, j_v in T.Parallel(block_S, DV):
                if seq_start_idx + (num_iters - 1) * block_S + j_s < seq_end_idx:
                    do_shared[j_s, j_v] = do[batch_idx, seq_start_idx + (num_iters - 1) * block_S + j_s, bh, j_v]
                else:
                    do_shared[j_s, j_v] = 0
            for j_s, j_g in T.Parallel(block_S, G):
                if seq_start_idx + (num_iters - 1) * block_S + j_s < seq_end_idx:
                    g_shared[j_s, j_g] = g[batch_idx, seq_start_idx + (num_iters - 1) * block_S + j_s, bh, j_g]
                else:
                    g_shared[j_s, j_g] = g[batch_idx, seq_end_idx - 1, bh, j_g]
            for j_s, j_k in T.Parallel(block_S, DK):
                if seq_start_idx + (num_iters - 1) * block_S + j_s < seq_end_idx:
                    kb_shared[j_s, j_k] = k[batch_idx, seq_start_idx + (num_iters - 1) * block_S + j_s, bhg, j_k]
                else:
                    kb_shared[j_s, j_k] = 0
            for j_s in T.Parallel(block_S):
                if seq_start_idx + (num_iters - 1) * block_S + j_s < seq_end_idx:
                    beta_row_shared[j_s] = beta[batch_idx, seq_start_idx + (num_iters - 1) * block_S + j_s, bh]
                else:
                    beta_row_shared[j_s] = 0.0

            if tx < 128:
                T.set_max_nreg(CONSUMER_S_NREG, 1)

                if use_dht:
                    T.copy(dht[bb, bh, 0:DK, :DV // 2], dh_fragment_L)
                    T.copy(dht[bb, bh, 0:DK, DV // 2:], dh_fragment_R)
                else:
                    T.clear(dh_fragment_L)
                    T.clear(dh_fragment_R)
                for j_k, j_v in T.Parallel(DK, DV // 2):
                    tmp_shared_4_1[j_k, j_v] = dh_fragment_L[j_k, j_v]
                for j_k, j_v in T.Parallel(DK, DV // 2):
                    tmp_shared_4_1[j_k, j_v + DV // 2] = dh_fragment_R[j_k, j_v]

                for i_s in T.serial(num_iters):
                    T.barrier_arrive(bar_00)

                    # 00
                    T.barrier_wait(bar_00, (i_s + 0) % 2)
                    # E = exp(gc), R = exp(gc_last - gc)  [C, G]
                    # Later iterations inherit E/R from the preceding iteration.
                    if i_s == 0:
                        for j_s, j_g in T.Parallel(block_S, G):
                            g_exp_shared[j_s, j_g] = T.exp2(
                                g_shared[j_s, j_g] * LOG2E
                            )
                        for j_s, j_g in T.Parallel(block_S, G):
                            g_rev_exp_shared[j_s, j_g] = T.exp2(
                                (g_shared[block_S - 1, j_g] - g_shared[j_s, j_g])
                                * LOG2E
                            )
                    T.barrier_arrive(bar_01)

                    # 01, 02, 03
                    T.barrier_wait(bar_01, (i_s + 0) % 2)
                    # dS0 = EL (*)_row-groups dSt
                    for j_k, j_v in T.Parallel(DK, DV // 2):
                        dh_fragment_L[j_k, j_v] *= g_exp_shared[
                            block_S - 1, j_k // GW
                        ]
                    for j_k, j_v in T.Parallel(DK, DV // 2):
                        dh_fragment_R[j_k, j_v] *= g_exp_shared[
                            block_S - 1, j_k // GW
                        ]
                    T.copy(dh_fragment_L, dh_tmem_L)
                    T.copy(dh_fragment_R, dh_tmem_R)
                    T.barrier_arrive(bar_04)

                    # 04, 05, 06, 07
                    T.barrier_wait(bar_04, (i_s + 0) % 2)
                    # seam: dg[last, g] = sum over rows of group g of
                    # sum_v (EL * dSt) (*) S0   (rows of dh/h are DK)
                    # TileLang 0.1.9/0.1.11 lower these modulo-2 buckets to
                    # 2-wide fma2, with distinct destinations in each vector.
                    # Recheck lane aliasing when changing the lowering: wider
                    # vectors must reduce repeated destinations, not overwrite.
                    T.clear(reduce_fragment)
                    for j_k, j_v in T.Parallel(DK, DV // 2):
                        reduce_fragment[
                            j_k, j_v % 2,
                        ] += dh_fragment_L[j_k, j_v] * h_shared[j_k, j_v]
                    for j_k, j_v in T.Parallel(DK, DV // 2):
                        reduce_fragment[
                            j_k, j_v % 2,
                        ] += dh_fragment_R[j_k, j_v] * h_shared[j_k, j_v + DV // 2]
                    T.barrier_arrive(bar_08)

                    # 10
                    T.barrier_wait(bar_10, (i_s + 0) % 2)
                    # The seam reduction only needs local fragments, so it can overlap dS.
                    T.barrier_arrive(bar_11)
                    if i_s < num_iters - 1:
                        # bar_10 retires all current E/R readers.
                        T.barrier_wait(g_ready, i_s % 2)
                        for j_s, j_g in T.Parallel(block_S, G):
                            g_exp_shared[j_s, j_g] = T.exp2(
                                g_shared[j_s, j_g] * LOG2E
                            )
                        for j_s, j_g in T.Parallel(block_S, G):
                            g_rev_exp_shared[j_s, j_g] = T.exp2(
                                (g_shared[block_S - 1, j_g] - g_shared[j_s, j_g])
                                * LOG2E
                            )
                        T.barrier_arrive(g_prepared)
                    T.reduce_sum(reduce_fragment, seam_row_fragment, dim=1, clear=True)
                    T.copy(seam_row_fragment, seam_shared)
                    T.sync_threads(120, 128)
                    # Sum each group explicitly. TileLang 0.1.9 and 0.1.11
                    # miscompile serial shared += into four-wide additions
                    # that overwrite the same scalar, keeping every fourth row.
                    # Preserve this reduction across toolchain updates; do not
                    # reintroduce the shared scalar += loop.
                    for j_g, j_w in T.Parallel(G, GW):
                        seam_group_fragment[j_g, j_w] = seam_shared[j_g * GW + j_w]
                    T.reduce_sum(seam_group_fragment, seam_group_sum, dim=1, clear=True)
                    # store at the chunk's last valid token (host pre-zeros dg;
                    # only the last chunk can be ragged, hence the min)
                    for j_g in T.Parallel(G):
                        dg[
                            batch_idx,
                            T.min(
                                seq_start_idx + (num_iters - i_s) * block_S,
                                seq_end_idx,
                            ) - 1,
                            bh,
                            j_g,
                        ] = seam_group_sum[j_g]

                    # 11
                    T.barrier_wait(bar_11, (i_s + 0) % 2)
                    T.barrier_wait(tcbar_11a, (i_s + 0) % 2)
                    T.barrier_wait(tcbar_11b, (i_s + 0) % 2)

                    # 13
                    # (no dOg stage: scale*E lives in the q operand)
                    T.barrier_arrive(bar_14)

                    # 14
                    T.barrier_wait(tcbar_14a, (i_s + 0) % 2)
                    T.barrier_wait(tcbar_14b, (i_s + 0) % 2)
                    T.barrier_arrive(bar_15)

                    # 15
                    # Order both TMEM loads after the MMA completion waits.
                    # The bar_15 wait comes after the loads and cannot fence them.
                    T.tcgen05_after_thread_sync()
                    T.copy(dh_tmem_L, dh_fragment_L)
                    T.copy(dh_tmem_R, dh_fragment_R)
                    for j_k, j_v in T.Parallel(DK, DV // 2):
                        tmp_shared_4_1[j_k, j_v] = dh_fragment_L[j_k, j_v]
                    for j_k, j_v in T.Parallel(DK, DV // 2):
                        tmp_shared_4_1[j_k, j_v + DV // 2] = dh_fragment_R[j_k, j_v]
                    T.barrier_wait(bar_15, (i_s + 0) % 2)

                # dh0 = dS0 of the first chunk (grad w.r.t. initial_state;
                # stored unconditionally, cheap)
                T.copy(dh_fragment_L, dh0[bb, bh, 0:DK, :DV // 2])
                T.copy(dh_fragment_R, dh0[bb, bh, 0:DK, DV // 2:])

            elif tx < 256:
                T.set_max_nreg(CONSUMER_K_NREG, 1)

                for i_s in T.serial(num_iters):
                    T.barrier_arrive(bar_00)

                    # 00
                    T.barrier_wait(bar_00, (i_s + 0) % 2)
                    T.barrier_arrive(bar_01)

                    # CONSUMER_S publishes the first E/R tables at bar_01.
                    T.barrier_wait(bar_01, (i_s + 0) % 2)
                    if i_s == 0:
                        for j_s, j_k in T.Parallel(block_S, DK):
                            q_shared[j_s, j_k] = q_shared[j_s, j_k] * (
                                scale * g_exp_shared[j_s, j_k // GW]
                            )
                        for j_s, j_k in T.Parallel(block_S, DK):
                            k_shared[j_s, j_k] = (
                                k_shared[j_s, j_k] * g_rev_exp_shared[j_s, j_k // GW]
                            )
                    if i_s > 0:
                        T.barrier_wait(kb_ready, (i_s + 1) % 2)
                    # kb_shared holds raw k: fold beta*E here
                    for j_s, j_k in T.Parallel(block_S, DK):
                        kb_shared[j_s, j_k] = (
                            kb_shared[j_s, j_k]
                            * (beta_row_shared[j_s]
                               * g_exp_shared[j_s, j_k // GW])
                        )
                    T.barrier_arrive(k_scaled)
                    T.barrier_arrive(bar_02)

                    # 02
                    T.barrier_wait(bar_02, (i_s + 0) % 2)
                    T.barrier_wait(tcbar_02, (i_s + 0) % 2)
                    T.copy(dv_tmem, dv_fragment)
                    T.barrier_arrive(bar_03)

                    # 03
                    T.barrier_wait(bar_03, (i_s + 0) % 2)
                    # S2[1] dV' (= dVd, complete)
                    T.copy(dv_fragment, tmp_shared_2_1)
                    T.barrier_arrive(bar_04)

                    # 04
                    T.barrier_wait(bar_04, (i_s + 0) % 2)
                    T.barrier_wait(tcbar_04, (i_s + 0) % 2)
                    T.barrier_arrive(bar_05)

                    # 05
                    T.barrier_wait(bar_05, (i_s + 0) % 2)
                    # Store dV (= d(WV)) directly; single `if` guard only.
                    T.copy(dv_tmem, dv_fragment)
                    for j_s, j_v in T.Parallel(block_S, DV):
                        if seq_start_idx + (num_iters - i_s - 1) * block_S + j_s < seq_end_idx:
                            dv[batch_idx, seq_start_idx + (num_iters - i_s - 1) * block_S + j_s, bh, j_v] = \
                                dv_fragment[j_s, j_v]
                    # dU = -dW  (E already in the kb operand)
                    for j_s, j_v in T.Parallel(block_S, DV):
                        dv_fragment[j_s, j_v] = -dv_fragment[j_s, j_v]
                    # All GEMMs that read dU wait for bar_06.
                    T.copy(dv_fragment, tmp_shared_2_3)
                    T.barrier_arrive(bar_06)

                    # 06
                    T.barrier_wait(bar_06, (i_s + 0) % 2)
                    T.barrier_arrive(bar_07)

                    # 07
                    T.barrier_wait(bar_07, (i_s + 0) % 2)
                    T.barrier_wait(tcbar_07, (i_s + 0) % 2)
                    T.barrier_arrive(bar_08)

                    # 08
                    T.barrier_wait(bar_08, (i_s + 0) % 2)
                    # dK = R (*) dKr_raw  (state part of dkw); store directly.
                    T.copy(dk_tmem, dk_fragment)
                    for j_s, j_k in T.Parallel(block_S, DK):
                        dk_fragment[j_s, j_k] *= g_rev_exp_shared[j_s, j_k // GW]
                    for j_s, j_k in T.Parallel(block_S, DK):
                        if seq_start_idx + (num_iters - i_s - 1) * block_S + j_s < seq_end_idx:
                            dk[batch_idx, seq_start_idx + (num_iters - i_s - 1) * block_S + j_s, bh, j_k] = \
                                dk_fragment[j_s, j_k]
                    T.barrier_arrive(bar_09)

                    # 09
                    T.barrier_wait(bar_09, (i_s + 0) % 2)
                    T.barrier_wait(tcbar_09, (i_s + 0) % 2)
                    # dKB = E (*) dKBg_raw (dv_tmem reused as dKB accumulator)
                    T.copy(dv_tmem, dv_fragment)
                    for j_s, j_k in T.Parallel(block_S, DK):
                        dv_fragment[j_s, j_k] *= g_exp_shared[j_s, j_k // GW]
                    for j_s, j_k in T.Parallel(block_S, DK):
                        if seq_start_idx + (num_iters - i_s - 1) * block_S + j_s < seq_end_idx:
                            dkb[batch_idx, seq_start_idx + (num_iters - i_s - 1) * block_S + j_s, bh, j_k] = \
                                dv_fragment[j_s, j_k]
                    T.barrier_arrive(bar_10)
                    T.barrier_wait(bar_10, (i_s + 0) % 2)

                    # 12
                    T.barrier_wait(tcbar_11a, (i_s + 0) % 2)
                    T.barrier_wait(tcbar_11b, (i_s + 0) % 2)
                    # dS0 gemms (tcbar_11) done: loader may reload kb.
                    T.barrier_arrive(kb_free)
                    # Scale the next Q/K only after both the loads and E/R are ready.
                    if i_s < num_iters - 1:
                        T.barrier_wait(g_prepared, i_s % 2)
                        T.barrier_wait(qk_ready, i_s % 2)
                        for j_s, j_k in T.Parallel(block_S, DK):
                            q_shared[j_s, j_k] = q_shared[j_s, j_k] * (
                                scale * g_exp_shared[j_s, j_k // GW]
                            )
                        for j_s, j_k in T.Parallel(block_S, DK):
                            k_shared[j_s, j_k] = (
                                k_shared[j_s, j_k] * g_rev_exp_shared[j_s, j_k // GW]
                            )

            elif tx < 384:
                T.set_max_nreg(CONSUMER_A_NREG, 1)

                for i_s in T.serial(num_iters):
                    T.barrier_arrive(bar_00)

                    # 00, 01 (pairwise mask/Pg work is gone: a/p decay-baked)
                    T.barrier_wait(bar_00, (i_s + 0) % 2)
                    T.barrier_arrive(bar_02)

                    # 02
                    T.barrier_wait(bar_02, (i_s + 0) % 2)
                    T.barrier_arrive(bar_03)

                    # 03
                    T.barrier_wait(bar_03, (i_s + 0) % 2)
                    T.barrier_wait(tcbar_03, (i_s + 0) % 2)
                    T.barrier_arrive(bar_04)

                    # 04
                    T.barrier_wait(bar_04, (i_s + 0) % 2)
                    # S2[3] U
                    T.copy(u_tmem, u_fragment)
                    # W = beta (*) V - U  (v arrives RAW, the wv fold happens
                    # here in fp32; beta*E already in the kb operand)
                    for j_s, j_v in T.Parallel(block_S, DV):
                        u_fragment[j_s, j_v] = (
                            beta_row_shared[j_s] * v_shared[j_s, j_v]
                            - u_fragment[j_s, j_v]
                        )
                    # S2[2] W
                    T.copy(u_fragment, tmp_shared_2_2)
                    T.barrier_arrive(bar_05)

                    # 05
                    T.barrier_wait(bar_05, (i_s + 0) % 2)
                    T.barrier_wait(tcbar_05a, (i_s + 0) % 2)
                    T.barrier_wait(tcbar_05b, (i_s + 0) % 2)
                    # S2[1] V' (= Vd)
                    T.copy(u_tmem, u_fragment)
                    T.copy(u_fragment, tmp_shared_2_1)
                    T.barrier_arrive(bar_06)

                    # S1[2] dA (raw; no decay conjugation for group)
                    T.copy(a_tmem, da_fragment)
                    T.copy(da_fragment, tmp_shared_1_2)
                    T.barrier_arrive(bar_13)

                    # 06
                    T.barrier_wait(bar_06, (i_s + 0) % 2)
                    T.barrier_wait(tcbar_06, (i_s + 0) % 2)
                    T.barrier_arrive(bar_07)

                    # 07
                    T.barrier_wait(bar_07, (i_s + 0) % 2)
                    # Store raw dPg (= dO @ Vd^T) for pair_grad; single-if guard.
                    T.copy(dp_tmem, dp_fragment)
                    for j_s, j_t in T.Parallel(block_S, block_S):
                        if seq_start_idx + (num_iters - i_s - 1) * block_S + j_s < seq_end_idx:
                            dpg[batch_idx, seq_start_idx + (num_iters - i_s - 1) * block_S + j_s, bh, j_t] = \
                                dp_fragment[j_s, j_t]
                    T.barrier_arrive(bar_08)

                    # 08
                    T.barrier_wait(bar_08, (i_s + 0) % 2)
                    # S2[1] Qg (q pre-scaled by scale*E)
                    T.copy(q_shared, odot_fragment_2)
                    T.copy(odot_fragment_2, tmp_shared_2_1)
                    T.barrier_wait(tcbar_08, (i_s + 0) % 2)
                    T.barrier_arrive(bar_09)

                    # 09
                    T.barrier_wait(bar_09, (i_s + 0) % 2)
                    # dQ = scale * E (*) dQ_raw  (state part)
                    T.copy(dq_tmem, dq_fragment)
                    for j_s, j_k in T.Parallel(block_S, DK):
                        dq_fragment[j_s, j_k] *= scale * g_exp_shared[
                            j_s, j_k // GW
                        ]
                    T.barrier_arrive(bar_10)

                    # 10
                    T.barrier_wait(bar_10, (i_s + 0) % 2)
                    T.barrier_arrive(bar_11)
                    # Store dQ directly; single-if guard.
                    for j_s, j_k in T.Parallel(block_S, DK):
                        if seq_start_idx + (num_iters - i_s - 1) * block_S + j_s < seq_end_idx:
                            dq[batch_idx, seq_start_idx + (num_iters - i_s - 1) * block_S + j_s, bh, j_k] = \
                                dq_fragment[j_s, j_k]

                    # 11, 12
                    T.barrier_wait(bar_11, (i_s + 0) % 2)

                    # 13
                    T.barrier_wait(bar_13, (i_s + 0) % 2)
                    T.barrier_wait(tcbar_13a, (i_s + 0) % 2)
                    T.copy(da_tmem, da_fragment)
                    T.copy(da_fragment, tmp_shared_1_2)
                    T.barrier_arrive(bar_13a)
                    T.barrier_wait(tcbar_13b, (i_s + 0) % 2)
                    T.copy(da_tmem, da_fragment)
                    for j_s, j_t in T.Parallel(block_S, block_S):
                        if j_s <= j_t:
                            da_fragment[j_s, j_t] = 0
                        else:
                            da_fragment[j_s, j_t] = -da_fragment[j_s, j_t]
                    T.barrier_arrive(bar_14)

                    # 14
                    T.barrier_wait(bar_14, (i_s + 0) % 2)
                    # Store dM = StrictLower(-A^T dA A^T) for pair_grad;
                    # single-if guard.
                    for j_s, j_t in T.Parallel(block_S, block_S):
                        if seq_start_idx + (num_iters - i_s - 1) * block_S + j_s < seq_end_idx:
                            dm[batch_idx, seq_start_idx + (num_iters - i_s - 1) * block_S + j_s, bh, j_t] = \
                                da_fragment[j_s, j_t]
                    T.barrier_arrive(bar_15)
                    T.barrier_wait(bar_15, (i_s + 0) % 2)

            else:

                if tx < 384 + 32:

                    T.set_max_nreg(PRODUCER_NREG, 0)
                    for i_s in T.serial(num_iters):
                        T.barrier_arrive(bar_00)

                        T.barrier_wait(bar_00, (i_s + 0) % 2)

                        T.barrier_wait(bar_01, (i_s + 0) % 2)
                        T.barrier_wait(k_scaled, (i_s + 0) % 2)
                        # dV' = Kr @ dSt   (R pre-folded into k)
                        T.tcgen05_gemm(
                            k_shared,
                            tmp_shared_4_1,
                            dv_tmem,
                            clear_accum=True,
                            mbar=tcbar_01,
                            use_2cta=False,
                        )

                        T.barrier_wait(bar_02, (i_s + 0) % 2)
                        # dV' += Pg^T @ dO  (Pg carries scale from pair_solve;
                        # wait tcbar_01 so the accumulate orders after gemm 01)
                        T.barrier_wait(tcbar_01, (i_s + 0) % 2)
                        T.tcgen05_gemm(
                            p_shared,
                            do_shared,
                            dv_tmem,
                            transpose_A=True,
                            clear_accum=False,
                            mbar=tcbar_02,
                            use_2cta=False,
                        )

                        # U = KBg @ S0   (E pre-folded into kb at stage 01,
                        # ordered by k_scaled and bar_02)
                        T.tcgen05_gemm(
                            kb_shared,
                            h_shared,
                            u_tmem,
                            clear_accum=True,
                            mbar=tcbar_03,
                            use_2cta=False,
                        )

                        # dQ_raw = dO @ S0^T; both operands are ready at bar_02.
                        T.tcgen05_gemm(
                            do_shared,
                            h_shared,
                            dq_tmem,
                            transpose_B=True,
                            clear_accum=True,
                            mbar=tcbar_08,
                            use_2cta=False,
                        )

                        T.barrier_wait(bar_04, (i_s + 0) % 2)
                        # dW = A^T @ dV'   (A decay-baked)
                        T.tcgen05_gemm(
                            a_shared,
                            tmp_shared_2_1,
                            dv_tmem,
                            transpose_A=True,
                            clear_accum=True,
                            mbar=tcbar_04,
                            use_2cta=False,
                        )

                        T.barrier_wait(bar_05, (i_s + 0) % 2)
                        # V' = A @ W
                        T.tcgen05_gemm(
                            a_shared,
                            tmp_shared_2_2,
                            u_tmem,
                            clear_accum=True,
                            mbar=tcbar_05a,
                            use_2cta=False,
                        )
                        # dA = dV' @ W^T
                        T.tcgen05_gemm(
                            tmp_shared_2_1,
                            tmp_shared_2_2,
                            a_tmem,
                            transpose_B=True,
                            clear_accum=True,
                            mbar=tcbar_05b,
                            use_2cta=False,
                        )

                        T.barrier_wait(bar_06, (i_s + 0) % 2)
                        # dPg = dO @ V'^T
                        T.tcgen05_gemm(
                            do_shared,
                            tmp_shared_2_1,
                            dp_tmem,
                            transpose_B=True,
                            clear_accum=True,
                            mbar=tcbar_06,
                            use_2cta=False,
                        )

                        # dKr_raw = V' @ dSt^T
                        T.tcgen05_gemm(
                            tmp_shared_2_1,
                            tmp_shared_4_1,
                            dk_tmem,
                            transpose_B=True,
                            clear_accum=True,
                            mbar=tcbar_07,
                            use_2cta=False,
                        )

                        # dKBg_raw = dU @ S0^T  (into dv_tmem, dead after 05)
                        T.tcgen05_gemm(
                            tmp_shared_2_3,
                            h_shared,
                            dv_tmem,
                            transpose_B=True,
                            clear_accum=True,
                            mbar=tcbar_09,
                            use_2cta=False,
                        )

                        # dS0 += KBg^T @ dU
                        T.tcgen05_gemm(
                            kb_shared,
                            tmp_shared_2_3[:, :DV // 2],
                            dh_tmem_L,
                            transpose_A=True,
                            clear_accum=False,
                            mbar=tcbar_11a,
                            use_2cta=False,
                        )
                        T.tcgen05_gemm(
                            kb_shared,
                            tmp_shared_2_3[:, DV // 2:],
                            dh_tmem_R,
                            transpose_A=True,
                            clear_accum=False,
                            mbar=tcbar_11b,
                            use_2cta=False,
                        )

                        T.barrier_wait(bar_13, (i_s + 0) % 2)
                        # dA_chain = -A^T @ dA @ A^T
                        T.tcgen05_gemm(
                            a_shared,
                            tmp_shared_1_2,
                            da_tmem,
                            transpose_A=True,
                            clear_accum=True,
                            mbar=tcbar_13a,
                            use_2cta=False,
                        )

                        # Qg reuses Vd storage only after its readers retire.
                        T.barrier_wait(bar_09, (i_s + 0) % 2)
                        # Preserve dS accumulation order without waiting for dM.
                        T.barrier_wait(tcbar_11a, (i_s + 0) % 2)
                        T.barrier_wait(tcbar_11b, (i_s + 0) % 2)
                        # dS0 += Qg^T @ dO   (scale*E in the q operand)
                        T.tcgen05_gemm(
                            tmp_shared_2_1,
                            do_shared[:, :DV // 2],
                            dh_tmem_L,
                            transpose_A=True,
                            clear_accum=False,
                            mbar=tcbar_14a,
                            use_2cta=False,
                        )
                        T.tcgen05_gemm(
                            tmp_shared_2_1,
                            do_shared[:, DV // 2:],
                            dh_tmem_R,
                            transpose_A=True,
                            clear_accum=False,
                            mbar=tcbar_14b,
                            use_2cta=False,
                        )

                        # Finish (A^T @ dA) @ A^T independently of the state update.
                        T.barrier_wait(bar_13a, (i_s + 0) % 2)
                        T.tcgen05_gemm(
                            tmp_shared_1_2,
                            a_shared,
                            da_tmem,
                            transpose_B=True,
                            clear_accum=True,
                            mbar=tcbar_13b,
                            use_2cta=False,
                        )

                elif tx < 384 + 64:

                    T.set_max_nreg(PRODUCER_NREG, 0)
                    for i_s in T.serial(num_iters - 1):
                        chunk_idx = num_iters - i_s - 2
                        left = seq_start_idx + chunk_idx * block_S
                        right = left + block_S

                        T.barrier_arrive(bar_00)
                        T.barrier_wait(bar_00, (i_s + 0) % 2)

                        T.barrier_wait(bar_03, (i_s + 0) % 2)
                        for j_s, j_g in T.Parallel(block_S, G):
                            g_shared[j_s, j_g] = g[batch_idx, left + j_s, bh, j_g]
                        T.barrier_arrive(g_ready)

                        T.barrier_wait(bar_05, (i_s + 0) % 2)
                        T.tma_copy(
                            v[batch_idx, left:right, bh, 0:DV],
                            v_shared,
                            barrier=bar_00,
                        )
                        # beta reload rides stage 05: its last reader this
                        # iteration is the stage-04 W fold (CONSUMER_A)
                        for j_s in T.Parallel(block_S):
                            beta_row_shared[j_s] = beta[batch_idx, left + j_s, bh]

                        T.barrier_wait(bar_07, (i_s + 0) % 2)
                        T.tma_copy(
                            k[batch_idx, left:right, bhg, 0:DK],
                            k_shared,
                            barrier=qk_ready,
                        )

                        T.barrier_wait(bar_09, (i_s + 0) % 2)
                        T.tma_copy(
                            q[batch_idx, left:right, bhg, 0:DK],
                            q_shared,
                            barrier=qk_ready,
                        )
                        T.barrier_arrive(qk_ready)

                    if num_iters > 0:
                        T.barrier_arrive(bar_00)

                elif tx < 384 + 96:

                    T.set_max_nreg(PRODUCER_NREG, 0)
                    for i_s in T.serial(num_iters - 1):
                        chunk_idx = num_iters - i_s - 2
                        left = seq_start_idx + chunk_idx * block_S
                        right = left + block_S

                        T.barrier_arrive(bar_02)
                        T.barrier_wait(bar_02, (i_s + 0) % 2)

                        T.barrier_wait(bar_10, (i_s + 0) % 2)
                        T.tma_copy(
                            h[batch_idx, chunk_start_idx + chunk_idx, bh, 0:DK, 0:DV],
                            h_shared,
                            barrier=bar_02,
                        )

                        T.barrier_wait(bar_14, (i_s + 0) % 2)
                        T.tma_copy(
                            a[batch_idx, left:right, bh, 0:block_S],
                            a_shared,
                            barrier=bar_02,
                        )
                        T.tma_copy(
                            p[batch_idx, left:right, bh, 0:block_S],
                            p_shared,
                            barrier=bar_02,
                        )

                        # do is read by the stage-14 dS0 gemms now, so its
                        # reload waits bar_15 (unlike the scalar kernel).
                        T.barrier_wait(bar_15, (i_s + 0) % 2)
                        T.tma_copy(
                            do[batch_idx, left:right, bh, 0:DV],
                            do_shared,
                            barrier=bar_02,
                        )

                        # Reload KB operand (= raw k) only after the dS0
                        # gemms consumed it; CONSUMER_K folds beta*E at 01.
                        T.barrier_wait(kb_free, i_s % 2)
                        T.tma_copy(
                            k[batch_idx, left:right, bhg, 0:DK],
                            kb_shared,
                            barrier=kb_ready,
                        )
                        T.barrier_arrive(kb_ready)

                    if num_iters > 0:
                        T.barrier_wait(bar_00, (num_iters - 1) % 2)
                        T.barrier_arrive(bar_02)

                else:

                    T.set_max_nreg(PRODUCER_NREG, 0)
                    for i_s in T.serial(num_iters):
                        T.barrier_arrive(bar_00)
                        T.barrier_wait(bar_00, (i_s + 0) % 2)

                        T.barrier_arrive(bar_01)
                        T.barrier_wait(bar_01, (i_s + 0) % 2)

                        T.barrier_arrive(bar_05)
                        T.barrier_wait(bar_05, (i_s + 0) % 2)

                        T.barrier_arrive(bar_10)
                        T.barrier_wait(bar_10, (i_s + 0) % 2)

    return tilelang_fused_chunk_sda_bwd_kernel


def fused_sda_bwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    a: torch.Tensor,
    p: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    do: torch.Tensor,
    dht: torch.Tensor,
    h: torch.Tensor,
    scale: float | None = None,
    cu_seqlens: torch.LongTensor | None = None,
    chunk_size: int = 64,
):
    """State-chain backward for SDA.  Returns
    (dq_s, dk_s, dwv, dg_seam, dkb_s, dm, dpg, dh0):
      * dq_s/dk_s/dkb_s: state-path parts only (pair_grad adds the rest)
      * dg_seam: [B, T, H, G] fp32, ONLY the chunk-seam term (zeros elsewhere)
      * dm/dpg: raw intra-chunk gradients for pair_grad
    v and k arrive RAW: the beta folds (wv, kb) happen in-kernel from beta
    [B, T, H] (activated, k.dtype or fp32).  dv returned is dWV (grad w.r.t.
    beta (*) v -- caller derives dv/dbeta).  g is the chunk-local CUMSUM
    [B, T, H, G] fp32; a/p come from pair_solve_sda."""
    batch_size, num_tokens, Hg, K = k.shape
    _, _, H, V = v.shape
    G = g.shape[-1]
    scale = scale if scale is not None else K ** (-0.5)
    assert K == V == 128
    assert chunk_size == 64
    assert K % G == 0

    if cu_seqlens is None:
        real_batch_size = batch_size
        cu_seqlens = torch.empty((batch_size + 1), dtype=torch.int32, device=k.device)
        chunk_offsets = torch.empty(
            (batch_size + 1), dtype=torch.int32, device=k.device
        )
        is_varlen = False
    else:
        real_batch_size = len(cu_seqlens) - 1
        chunk_offsets, _ = prepare_chunk_offsets(cu_seqlens, chunk_size)
        chunk_offsets = chunk_offsets.to(cu_seqlens.dtype)
        is_varlen = True

    use_dht = dht is not None
    if dht is None:
        dht = torch.empty(
            (real_batch_size, H, K, V), dtype=torch.float32, device=k.device
        )
    dq = torch.empty_like(v)
    dk = torch.empty_like(v)
    dv = torch.empty_like(v)
    # seam-only dg: the kernel writes just each chunk's last valid token
    dg = torch.zeros_like(g)
    dkb = torch.empty_like(v)
    dm = torch.empty_like(a)
    dpg = torch.empty_like(a)
    dh0 = torch.empty_like(dht)

    kernel = tilelang_fused_chunk_sda_bwd(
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
        h_dtype=h.dtype,
        o_dtype=do.dtype,
        seqlen_dtype=cu_seqlens.dtype,
        accum_dtype="float32",
        is_varlen=is_varlen,
        use_dht=use_dht,
    )
    kernel(
        do,
        dht,
        q,
        k,
        v,
        a,
        p,
        g,
        beta,
        h,
        cu_seqlens,
        chunk_offsets,
        dq,
        dk,
        dv,
        dg,
        dkb,
        dm,
        dpg,
        dh0,
    )
    if is_varlen:
        from ...glue import tail_zero_
        tail_zero_(dq, dk, dv, dkb, cu_seqlens)

    return dq, dk, dv, dg, dkb, dm, dpg, dh0
