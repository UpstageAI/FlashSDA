# Copyright (c) 2026 The Qwen team, Alibaba Group.
# Copyright (c) 2026 Upstage
# Licensed under The MIT License [see LICENSE for details]
#
# SDA group-decay variant of FlashQLA's gated-delta-rule (GDR) prepare_h
# (derived from flash_qla/ops/gated_delta_rule/chunk/blackwell/prepare_h.py,
# Qwen/Alibaba, MIT).
#
# State recurrence per chunk (gc = chunk-local inclusive cumsum, [C, G];
# E = exp(gc), R = exp(gc_last - gc), EL = exp(gc_last), all per (token,
# group), group width GW = DK // G):
#   S_next = EL (*)_row-groups S0 + Kr^T @ Vd
#          = EL (*) S0 + X^T @ Y
#   with X = -(A^T @ (R (*) k)),  Y = (E (*) kb) @ S0 - wv
# (A arrives DECAY-BAKED from pair_solve; kb = beta (*) k and wv = beta (*) v
# are formed IN-KERNEL from raw k/v and beta [B, T, H] -- no materialized
# kb / wv tensors).
# CONSUMER_Y pre-scales k (R) and kb (beta*E) in shared memory at stage 0, so
# unlike the scalar-decay kernel Y needs NO per-token decay scaling at all;
# the seam becomes a per-row-group scale. X waits for x_ready once k is
# scaled. Only U needs bar_1 because it also reads the state.
# Intra-card context parallelism (CP), which the README calls segmentation,
# builds its boundary operators with the transition_operator mode of this
# kernel.

import torch
import tilelang
import tilelang.language as T

from ...utils import prepare_chunk_offsets

LOG2E = 1.442695


@tilelang.jit(
    pass_configs={
        tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True,
        tilelang.PassConfigKey.TL_DISABLE_THREAD_STORAGE_SYNC: True,
    },
)
def tilelang_sda_prepare_h(
    H,
    Hg,
    DK,
    DV,
    G,
    chunk_size,
    accum_dtype,
    qkva_dtype,
    g_dtype,
    h0_dtype,
    ht_dtype,
    h_dtype,
    seqlen_dtype,
    use_initial_state,
    store_final_state,
    store_h,
    is_varlen,
    state_v_first,
    transition_operator=False,
    num_stages=2,
    beta_dtype=None,
):
    beta_dtype = qkva_dtype if beta_dtype is None else beta_dtype
    batch_size = T.dynamic("batch_size")
    num_tokens = T.dynamic("num_tokens")
    num_chunks = T.dynamic("num_chunks")
    block_S = chunk_size
    GW = DK // G

    if is_varlen:
        k_shape = (1, num_tokens, Hg, DK)
        v_shape = (1, num_tokens, H, DV)
        a_shape = (1, num_tokens, H, chunk_size)
        g_shape = (1, num_tokens, H, G)
        beta_shape = (1, num_tokens, H)
        h_shape = (
            (1, num_chunks, H, DV, DK)
            if state_v_first
            else (1, num_chunks, H, DK, DV)
        )
    else:
        k_shape = (batch_size, num_tokens, Hg, DK)
        v_shape = (batch_size, num_tokens, H, DV)
        a_shape = (batch_size, num_tokens, H, chunk_size)
        g_shape = (batch_size, num_tokens, H, G)
        beta_shape = (batch_size, num_tokens, H)
        h_shape = (
            (batch_size, num_chunks, H, DV, DK)
            if state_v_first
            else (batch_size, num_chunks, H, DK, DV)
        )
    if use_initial_state:
        h0_shape = (
            (batch_size, H, DV, DK)
            if state_v_first
            else (batch_size, H, DK, DV)
        )
    else:
        h0_shape = (1,)
    ht_shape = (
        (batch_size, H, DV, DK)
        if state_v_first
        else (batch_size, H, DK, DV)
    )

    @T.prim_func
    def tilelang_sda_prepare_h_kernel(
        k: T.Tensor(k_shape, dtype=qkva_dtype),
        v: T.Tensor(v_shape, dtype=qkva_dtype),
        a: T.Tensor(a_shape, dtype=qkva_dtype),
        g: T.Tensor(g_shape, dtype=g_dtype),
        beta: T.Tensor(beta_shape, dtype=beta_dtype),
        h0: T.Tensor(h0_shape, dtype=h0_dtype),
        cu_seqlens: T.Tensor([batch_size + 1], dtype=seqlen_dtype),
        chunk_offsets: T.Tensor([batch_size + 1], dtype=seqlen_dtype),
        h: T.Tensor(h_shape, dtype=h_dtype),
        ht: T.Tensor(ht_shape, dtype=ht_dtype),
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

            k_shared = T.alloc_shared((num_stages, block_S, DK), dtype=qkva_dtype)
            v_shared = T.alloc_shared((num_stages, block_S, DV), dtype=qkva_dtype)
            a_shared = T.alloc_shared((num_stages, block_S, block_S), dtype=qkva_dtype)
            g_shared = T.alloc_shared(
                (num_stages, block_S, G), dtype=accum_dtype, scope="shared"
            )
            beta_shared = T.alloc_shared(
                (num_stages, block_S), dtype=accum_dtype, scope="shared"
            )
            # KB operand, single-buffered (smem budget): loaded as raw k
            # (head bhg), scaled in place to beta*E (*) k by CONSUMER_Y,
            # consumed once per iteration by the Y = KBg @ S gemm (tcbar_1).
            kb_shared = T.alloc_shared((block_S, DK), dtype=qkva_dtype)
            h_shared = T.alloc_shared(
                (DV, DK) if state_v_first else (DK, DV),
                dtype=qkva_dtype,
            )
            x_shared = T.alloc_shared((block_S, DK), dtype=qkva_dtype)
            y_shared = T.alloc_shared((block_S, DV), dtype=qkva_dtype)
            g_exp_shared = T.alloc_shared(
                (block_S, G), dtype=accum_dtype, scope="shared"
            )
            g_rev_exp_shared = T.alloc_shared(
                (block_S, G), dtype=accum_dtype, scope="shared"
            )

            h_fragment_L = T.alloc_fragment(
                (DV // 2, DK) if state_v_first else (DK, DV // 2),
                dtype=accum_dtype,
            )
            h_fragment_R = T.alloc_fragment(
                (DV // 2, DK) if state_v_first else (DK, DV // 2),
                dtype=accum_dtype,
            )
            x_fragment = T.alloc_fragment((block_S, DK), dtype=accum_dtype)
            y_fragment = T.alloc_fragment((block_S, DV), dtype=accum_dtype)

            x_tmem = T.alloc_tmem((block_S, DK), dtype=accum_dtype)
            y_tmem = T.alloc_tmem((block_S, DV), dtype=accum_dtype)
            h_tmem_L = T.alloc_tmem(
                (DV // 2, DK) if state_v_first else (DK, DV // 2),
                dtype=accum_dtype,
            )
            h_tmem_R = T.alloc_tmem(
                (DV // 2, DK) if state_v_first else (DK, DV // 2),
                dtype=accum_dtype,
            )

            tcbar_0 = T.alloc_barrier(arrive_count=1)
            tcbar_1 = T.alloc_barrier(arrive_count=1)
            tcbar_2a = T.alloc_barrier(arrive_count=1)
            tcbar_2b = T.alloc_barrier(arrive_count=1)

            data_is_ready = T.alloc_barrier(arrive_count=[64] * num_stages)
            data_is_free = T.alloc_barrier(arrive_count=[384] * num_stages)
            kb_is_ready = T.alloc_barrier(arrive_count=32)
            x_ready = T.alloc_barrier(arrive_count=128)

            bar_0 = T.alloc_barrier(arrive_count=448)
            bar_1 = T.alloc_barrier(arrive_count=256)
            bar_2 = T.alloc_barrier(arrive_count=384)

            T.use_swizzle(10)

            tx = T.get_thread_binding()

            PRODUCER_NREG = 40
            CONSUMER_S_NREG = 168
            CONSUMER_X_NREG = 160
            CONSUMER_Y_NREG = 144

            if tx < 128:
                T.set_max_nreg(CONSUMER_S_NREG, 1)

                # Initialize S
                if transition_operator:
                    if state_v_first:
                        for j_v, j_k in T.Parallel(DV // 2, DK):
                            h_fragment_L[j_v, j_k] = T.if_then_else(
                                j_k == j_v, 1.0, 0.0
                            )
                        for j_v, j_k in T.Parallel(DV // 2, DK):
                            h_fragment_R[j_v, j_k] = T.if_then_else(
                                j_k == j_v + DV // 2, 1.0, 0.0
                            )
                    else:
                        for j_k, j_v in T.Parallel(DK, DV // 2):
                            h_fragment_L[j_k, j_v] = T.if_then_else(
                                j_k == j_v, 1.0, 0.0
                            )
                        for j_k, j_v in T.Parallel(DK, DV // 2):
                            h_fragment_R[j_k, j_v] = T.if_then_else(
                                j_k == j_v + DV // 2, 1.0, 0.0
                            )
                elif use_initial_state:
                    if state_v_first:
                        T.copy(h0[bb, bh, :DV // 2, 0:DK], h_fragment_L)
                        T.copy(h0[bb, bh, DV // 2:, 0:DK], h_fragment_R)
                    else:
                        T.copy(h0[bb, bh, 0:DK, :DV // 2], h_fragment_L)
                        T.copy(h0[bb, bh, 0:DK, DV // 2:], h_fragment_R)
                else:
                    T.clear(h_fragment_L)
                    T.clear(h_fragment_R)

                # Main Loop
                for i_s in T.serial(num_iters):
                    # [STAGE = i_s % num_stages]
                    T.barrier_wait(
                        data_is_ready[i_s % num_stages], (i_s // num_stages + 0) % 2
                    )
                    T.barrier_arrive(bar_0)

                    # [STAGE = i_s % num_stages] 0
                    T.barrier_wait(bar_0, i_s % 2)
                    # S4[1] S
                    if state_v_first:
                        for j_v, j_k in T.Parallel(DV // 2, DK):
                            h_shared[j_v, j_k] = h_fragment_L[j_v, j_k]
                        for j_v, j_k in T.Parallel(DV // 2, DK):
                            h_shared[j_v + DV // 2, j_k] = h_fragment_R[j_v, j_k]
                    else:
                        for j_k, j_v in T.Parallel(DK, DV // 2):
                            h_shared[j_k, j_v] = h_fragment_L[j_k, j_v]
                        for j_k, j_v in T.Parallel(DK, DV // 2):
                            h_shared[j_k, j_v + DV // 2] = h_fragment_R[j_k, j_v]
                    T.barrier_arrive(bar_1)

                    # [STAGE = i_s % num_stages] 1
                    T.barrier_wait(bar_1, i_s % 2)
                    # S = EL (*)_row-groups S   (per-group last-token decay;
                    # E computed by CONSUMER_Y at stage 0, before bar_1)
                    if state_v_first:
                        for j_v, j_k in T.Parallel(DV // 2, DK):
                            h_fragment_L[j_v, j_k] *= g_exp_shared[
                                block_S - 1, j_k // GW
                            ]
                        for j_v, j_k in T.Parallel(DV // 2, DK):
                            h_fragment_R[j_v, j_k] *= g_exp_shared[
                                block_S - 1, j_k // GW
                            ]
                    else:
                        for j_k, j_v in T.Parallel(DK, DV // 2):
                            h_fragment_L[j_k, j_v] *= g_exp_shared[
                                block_S - 1, j_k // GW
                            ]
                        for j_k, j_v in T.Parallel(DK, DV // 2):
                            h_fragment_R[j_k, j_v] *= g_exp_shared[
                                block_S - 1, j_k // GW
                            ]
                    T.sync_threads(100, 128)
                    T.copy(h_fragment_L, h_tmem_L)
                    T.copy(h_fragment_R, h_tmem_R)
                    T.barrier_arrive(bar_2)

                    # [STAGE = i_s % num_stages] 2
                    T.barrier_wait(tcbar_2a, i_s % 2)
                    T.barrier_wait(tcbar_2b, i_s % 2)

                    T.barrier_arrive(data_is_free[i_s % num_stages])

                    T.copy(h_tmem_L, h_fragment_L)
                    T.copy(h_tmem_R, h_fragment_R)

                # Store final S
                if store_final_state:
                    T.sync_threads(100, 128)
                    if state_v_first:
                        T.copy(h_fragment_L, ht[bb, bh, :DV // 2, 0:DK])
                        T.copy(h_fragment_R, ht[bb, bh, DV // 2:, 0:DK])
                    else:
                        T.copy(h_fragment_L, ht[bb, bh, 0:DK, :DV // 2])
                        T.copy(h_fragment_R, ht[bb, bh, 0:DK, DV // 2:])

            elif tx < 256:
                T.set_max_nreg(CONSUMER_X_NREG, 1)

                # Main Loop
                for i_s in T.serial(num_iters):
                    # [STAGE = i_s % num_stages]
                    T.barrier_wait(
                        data_is_ready[i_s % num_stages], (i_s // num_stages + 0) % 2
                    )
                    T.barrier_arrive(bar_0)

                    # [STAGE = i_s % num_stages] 1
                    T.barrier_wait(bar_0, i_s % 2)
                    T.barrier_wait(tcbar_0, i_s % 2)
                    T.copy(x_tmem, x_fragment)
                    T.sync_threads(101, 128)
                    # X = -X   (X = A^T @ Kr; R pre-folded into k)
                    for j_s, j_k in T.Parallel(block_S, DK):
                        x_fragment[j_s, j_k] = -x_fragment[j_s, j_k]
                    # S2[1] X
                    T.copy(x_fragment, x_shared)
                    T.barrier_arrive(bar_2)

                    T.barrier_arrive(data_is_free[i_s % num_stages])

            elif tx < 384:
                T.set_max_nreg(CONSUMER_Y_NREG, 1)

                # Main Loop
                for i_s in T.serial(num_iters):
                    # [STAGE = i_s % num_stages]
                    T.barrier_wait(
                        data_is_ready[i_s % num_stages], (i_s // num_stages + 0) % 2
                    )
                    # E = exp(gc), R = exp(gc_last - gc)   [C, G]
                    for j_s, j_g in T.Parallel(block_S, G):
                        g_exp_shared[j_s, j_g] = T.exp2(
                            g_shared[i_s % num_stages, j_s, j_g] * LOG2E
                        )
                    for j_s, j_g in T.Parallel(block_S, G):
                        g_rev_exp_shared[j_s, j_g] = T.exp2(
                            (
                                g_shared[i_s % num_stages, block_S - 1, j_g]
                                - g_shared[i_s % num_stages, j_s, j_g]
                            )
                            * LOG2E
                        )
                    T.sync_threads(103, 128)
                    # Pre-scale operands in place: k <- R (*) k (feeds the
                    # X = A^T @ Kr gemm), kb <- beta*E (*) k (feeds
                    # Y = KBg @ S; the beta fold lives here).
                    for j_s, j_k in T.Parallel(block_S, DK):
                        k_shared[i_s % num_stages, j_s, j_k] = (
                            k_shared[i_s % num_stages, j_s, j_k]
                            * g_rev_exp_shared[j_s, j_k // GW]
                        )
                    T.barrier_arrive(x_ready)
                    T.barrier_wait(kb_is_ready, i_s % 2)
                    for j_s, j_k in T.Parallel(block_S, DK):
                        kb_shared[j_s, j_k] = (
                            kb_shared[j_s, j_k]
                            * (beta_shared[i_s % num_stages, j_s]
                               * g_exp_shared[j_s, j_k // GW])
                        )
                    # Prepare next operands while S finishes the current chunk.
                    T.barrier_arrive(bar_0)
                    T.barrier_wait(bar_0, i_s % 2)
                    T.barrier_arrive(bar_1)

                    # [STAGE = i_s % num_stages] 1
                    T.barrier_wait(tcbar_1, i_s % 2)
                    T.copy(y_tmem, y_fragment)
                    T.sync_threads(102, 128)
                    # Y = U - beta (*) V   (U = KBg @ S; v arrives RAW, the
                    # wv fold happens here in fp32 when the source is live)
                    if not transition_operator:
                        for j_s, j_v in T.Parallel(block_S, DV):
                            y_fragment[j_s, j_v] -= (
                                beta_shared[i_s % num_stages, j_s]
                                * v_shared[i_s % num_stages, j_s, j_v]
                            )
                    # S2[2] Y
                    T.copy(y_fragment, y_shared)
                    T.barrier_arrive(bar_2)

                    # S has consumed EL before the next E/R overwrite.
                    T.barrier_wait(bar_2, i_s % 2)
                    T.barrier_arrive(data_is_free[i_s % num_stages])

            else:
                T.set_max_nreg(PRODUCER_NREG, 0)

                if tx < 384 + 32:
                    for i_s in T.serial(num_iters):
                        T.barrier_arrive(bar_0)

                        # X needs only A and scaled k; U also needs state.
                        T.barrier_wait(x_ready, i_s % 2)
                        # X = A^T @ Kr
                        T.tcgen05_gemm(
                            a_shared[i_s % num_stages, :, :],
                            k_shared[i_s % num_stages, :, :],
                            x_tmem,
                            transpose_A=True,
                            clear_accum=True,
                            mbar=tcbar_0,
                            use_2cta=False,
                        )
                        T.barrier_wait(bar_1, i_s % 2)
                        # U = KBg @ S   (erase read through the gated key)
                        T.tcgen05_gemm(
                            kb_shared,
                            h_shared,
                            y_tmem,
                            transpose_B=state_v_first,
                            clear_accum=True,
                            mbar=tcbar_1,
                            use_2cta=False,
                        )

                        T.barrier_wait(bar_2, i_s % 2)
                        if state_v_first:
                            T.tcgen05_gemm(
                                y_shared[:, :DV // 2],
                                x_shared,
                                h_tmem_L,
                                transpose_A=True,
                                clear_accum=False,
                                mbar=tcbar_2a,
                                use_2cta=False,
                            )
                            T.tcgen05_gemm(
                                y_shared[:, DV // 2:],
                                x_shared,
                                h_tmem_R,
                                transpose_A=True,
                                clear_accum=False,
                                mbar=tcbar_2b,
                                use_2cta=False,
                            )
                        else:
                            T.tcgen05_gemm(
                                x_shared,
                                y_shared[:, :DV // 2],
                                h_tmem_L,
                                transpose_A=True,
                                clear_accum=False,
                                mbar=tcbar_2a,
                                use_2cta=False,
                            )
                            T.tcgen05_gemm(
                                x_shared,
                                y_shared[:, DV // 2:],
                                h_tmem_R,
                                transpose_A=True,
                                clear_accum=False,
                                mbar=tcbar_2b,
                                use_2cta=False,
                            )

                elif tx < 384 + 64:
                    for i_s in T.serial(num_iters):
                        T.barrier_wait(
                            data_is_free[i_s % num_stages], (i_s // num_stages + 1) % 2
                        )
                        left = seq_start_idx + i_s * block_S
                        right = left + block_S

                        # Load K
                        if right <= seq_end_idx:
                            T.tma_copy(
                                k[batch_idx, left:right, bhg, 0:DK],
                                k_shared[i_s % num_stages, :, :],
                                barrier=data_is_ready[i_s % num_stages],
                            )
                        else:
                            for j_s, j_k in T.Parallel(block_S, DK):
                                if left + j_s < seq_end_idx:
                                    k_shared[i_s % num_stages, j_s, j_k] = k[batch_idx, left + j_s, bhg, j_k]
                                else:
                                    k_shared[i_s % num_stages, j_s, j_k] = 0
                        # Load V only when the source term is live.  The
                        # producer's barrier arrival below stays unconditional;
                        # each TMA copy owns its own transaction expectation.
                        if not transition_operator:
                            if right <= seq_end_idx:
                                T.tma_copy(
                                    v[batch_idx, left:right, bh, 0:DV],
                                    v_shared[i_s % num_stages, :, :],
                                    barrier=data_is_ready[i_s % num_stages],
                                )
                            else:
                                for j_s, j_v in T.Parallel(block_S, DV):
                                    if left + j_s < seq_end_idx:
                                        v_shared[i_s % num_stages, j_s, j_v] = v[batch_idx, left + j_s, bh, j_v]
                                    else:
                                        v_shared[i_s % num_stages, j_s, j_v] = 0
                        # Load A
                        if right <= seq_end_idx:
                            T.tma_copy(
                                a[batch_idx, left:right, bh, 0:block_S],
                                a_shared[i_s % num_stages, :, :],
                                barrier=data_is_ready[i_s % num_stages],
                            )
                        else:
                            for j_s, j_t in T.Parallel(block_S, block_S):
                                if left + j_s < seq_end_idx:
                                    a_shared[i_s % num_stages, j_s, j_t] = a[batch_idx, left + j_s, bh, j_t]
                                else:
                                    a_shared[i_s % num_stages, j_s, j_t] = 0

                        T.barrier_arrive(data_is_ready[i_s % num_stages])

                elif tx < 384 + 96:
                    for i_s in T.serial(num_iters):
                        T.barrier_wait(
                            data_is_free[i_s % num_stages], (i_s // num_stages + 1) % 2
                        )
                        left = seq_start_idx + i_s * block_S
                        right = left + block_S

                        # Load gamma + beta (gamma tail rows repeat the last
                        # valid token so pair differences stay finite; beta
                        # tail rows are 0 so Y tails vanish)
                        if right <= seq_end_idx:
                            for j_s, j_g in T.Parallel(block_S, G):
                                g_shared[i_s % num_stages, j_s, j_g] = g[
                                    batch_idx, left + j_s, bh, j_g
                                ]
                            for j_s in T.Parallel(block_S):
                                beta_shared[i_s % num_stages, j_s] = beta[
                                    batch_idx, left + j_s, bh
                                ]
                        else:
                            for j_s, j_g in T.Parallel(block_S, G):
                                if left + j_s < seq_end_idx:
                                    g_shared[i_s % num_stages, j_s, j_g] = g[
                                        batch_idx, left + j_s, bh, j_g
                                    ]
                                else:
                                    g_shared[i_s % num_stages, j_s, j_g] = g[
                                        batch_idx, seq_end_idx - 1, bh, j_g
                                    ]
                            for j_s in T.Parallel(block_S):
                                if left + j_s < seq_end_idx:
                                    beta_shared[i_s % num_stages, j_s] = beta[
                                        batch_idx, left + j_s, bh
                                    ]
                                else:
                                    beta_shared[i_s % num_stages, j_s] = 0.0
                        T.barrier_arrive(data_is_ready[i_s % num_stages])

                        # Load KB operand = raw k (single buffer): safe to
                        # overwrite once the previous iteration's U = KBg @ S
                        # gemm has completed.  CONSUMER_Y folds beta*E in.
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

                else:
                    for i_s in T.serial(num_iters):
                        T.barrier_arrive(bar_0)

                        T.barrier_wait(bar_0, i_s % 2)
                        T.barrier_wait(bar_1, i_s % 2)
                        # Store S
                        if store_h:
                            if state_v_first:
                                T.copy(
                                    h_shared,
                                    h[batch_idx, chunk_start_idx + i_s, bh, 0:DV, 0:DK],
                                )
                            else:
                                T.copy(
                                    h_shared,
                                    h[batch_idx, chunk_start_idx + i_s, bh, 0:DK, 0:DV],
                                )

    return tilelang_sda_prepare_h_kernel


def fused_sda_h(
    k: torch.Tensor,
    v: torch.Tensor,
    a: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    initial_state: torch.Tensor | None = None,
    output_final_state: bool = True,
    output_h: bool = True,
    chunk_size: int = 64,
    cu_seqlens: torch.LongTensor | None = None,
    state_v_first: bool = False,
    transition_operator: bool = False,
):
    """v and k arrive RAW: the beta folds (wv, kb) happen in-kernel from
    beta [B, T, H] (activated, k.dtype or fp32).  g is the chunk-local CUMSUM of the
    group log-decay [B, T, H, G] fp32; a comes from pair_solve_sda (decay
    baked in).  transition_operator initializes I in registers and suppresses
    both the source fold and its v loads."""
    batch_size, num_tokens, Hg, K = k.shape
    _, _, H, V = v.shape
    G = g.shape[-1]
    assert K == V == 128
    assert chunk_size == 64
    assert K % G == 0
    use_initial_state = initial_state is not None
    if transition_operator and use_initial_state:
        raise ValueError(
            "transition_operator=True cannot be combined with a materialized "
            "initial_state"
        )
    output_final_state = output_final_state or False
    output_h = output_h or False

    if cu_seqlens is None:
        real_batch_size = batch_size
        num_chunks = tilelang.cdiv(num_tokens, chunk_size) if output_h else 0
        cu_seqlens = torch.empty((batch_size + 1), dtype=torch.int32, device=k.device)
        chunk_offsets = torch.empty(
            (batch_size + 1), dtype=torch.int32, device=k.device
        )
        is_varlen = False
    else:
        real_batch_size = len(cu_seqlens) - 1
        chunk_offsets, num_chunks = prepare_chunk_offsets(cu_seqlens, chunk_size)
        chunk_offsets = chunk_offsets.to(cu_seqlens.dtype)
        num_chunks = num_chunks if output_h else 0
        is_varlen = True

    if initial_state is None:
        initial_state = torch.empty(
            (1,),
            dtype=torch.float32,
            device=k.device,
        )
    h = torch.empty(
        (batch_size, num_chunks, H, V, K)
        if state_v_first
        else (batch_size, num_chunks, H, K, V),
        dtype=k.dtype,
        device=k.device,
    )
    final_state = torch.empty(
        (real_batch_size, H, V, K)
        if state_v_first
        else (real_batch_size, H, K, V),
        dtype=torch.float32,
        device=k.device,
    )

    kernel = tilelang_sda_prepare_h(
        H,
        Hg,
        K,
        V,
        G,
        chunk_size,
        qkva_dtype=k.dtype,
        beta_dtype=beta.dtype,
        g_dtype=g.dtype,
        h0_dtype=initial_state.dtype,
        ht_dtype=final_state.dtype,
        h_dtype=h.dtype,
        seqlen_dtype=cu_seqlens.dtype,
        accum_dtype="float32",
        use_initial_state=use_initial_state,
        store_final_state=output_final_state,
        store_h=output_h,
        is_varlen=is_varlen,
        state_v_first=state_v_first,
        transition_operator=transition_operator,
    )
    kernel(
        k,
        v,
        a,
        g,
        beta,
        initial_state,
        cu_seqlens,
        chunk_offsets,
        h,
        final_state,
    )

    if not output_final_state:
        final_state = None
    if not output_h:
        h = None

    return h, final_state
