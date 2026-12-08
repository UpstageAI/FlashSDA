# Copyright (c) 2026 Upstage
# Licensed under The MIT License [see LICENSE for details]

"""Causal depthwise conv1d (short convolution) with forward and backward Triton
kernels.  This module covers the training path: it has no conv-state cache and
no initial or final state.

    z[t, d] = bias[d] + sum_{i=0..W-1} weight[d, i] * x[t - (W-1) + i, d]
    y = silu(z)                       (activation optional)

A tap that reaches before the start of its sequence reads zero, so taps never
cross the sequence boundaries given by ``cu_seqlens``.

For W = 4 the forward and the backward are each a single kernel that walks the
time axis with the taps in registers.  The W = 4 backward computes dx, dw and db
in one pass without materializing ds = dy * silu'(z).  For other widths the
forward is one tiled kernel and the backward is two kernels:
  bwd1 (ds):  recompute z in registers from the x taps, ds = dy * silu'(z),
              one ds write, so the silu gradient is computed once per element.
  bwd2 (dx):  dx[t] = sum_u ds[t+u] * w[W-1-u].  The ds taps and x[t] are
              already in registers, so the same kernel computes dw and db
              (dw[W-1-u] = sum_t x[t] * ds[t+u]).  It accumulates them in a
              (W, BD) register tile across many time tiles and stores them once
              per program into a small fixed-size partial buffer.

Sequence boundaries are handled with a per-token ``seq_idx`` (int32) that the
custom op computes from ``cu_seqlens``.  The kernels zero the taps whose
``seq_idx`` differs from that of the output token.  The ops are registered with
``torch.library.custom_op`` (register_fake + register_autograd), like
``flash_sda::sda_chunk_fwd_save``, so torch.compile traces each of them as a
single node.
"""

from typing import Optional

import torch
import triton
import triton.language as tl

__all__ = ["causal_conv1d_fwd_op", "causal_conv1d"]


@triton.autotune(
    configs=[
        triton.Config({"BT": BT, "BD": BD}, num_warps=nw)
        for BT in [64, 128]
        for BD in [64, 128]
        for nw in [4, 8]
    ],
    key=["D", "W", "ACTIVATION"],
)
@triton.jit
def _conv_fwd_kernel(
    x, y, weight, bias, seq_idx,
    T, D: tl.constexpr, W: tl.constexpr,
    BT: tl.constexpr, BD: tl.constexpr,
    ACTIVATION: tl.constexpr, HAS_BIAS: tl.constexpr,
):
    i_t, i_d = tl.program_id(0), tl.program_id(1)
    o_t = i_t * BT + tl.arange(0, BT)
    m_t = o_t < T
    o_d = i_d * BD + tl.arange(0, BD)
    m_d = o_d < D

    b_si = tl.load(seq_idx + o_t, mask=m_t, other=-1)
    b_acc = tl.zeros((BT, BD), dtype=tl.float32)
    if HAS_BIAS:
        b_acc += tl.load(bias + o_d, mask=m_d, other=0.0).to(tl.float32)[None, :]

    for s in tl.static_range(0, W):
        # rows o_t - s via block_ptr (vectorized); cross-doc/OOB taps zeroed by mask
        p_x = tl.make_block_ptr(x, (T, D), (D, 1), (i_t * BT - s, i_d * BD), (BT, BD), (1, 0))
        b_x = tl.load(p_x, boundary_check=(0, 1)).to(tl.float32)
        b_sis = tl.load(seq_idx + o_t - s, mask=m_t & (o_t - s >= 0), other=-2)
        m_tap = (b_sis == b_si) & (o_t - s >= 0)
        b_w = tl.load(weight + o_d * W + (W - 1 - s), mask=m_d, other=0.0).to(tl.float32)
        b_acc += tl.where(m_tap[:, None], b_x, 0.0) * b_w[None, :]

    if ACTIVATION == "silu" or ACTIVATION == "swish":
        b_acc = b_acc * tl.sigmoid(b_acc)
    p_y = tl.make_block_ptr(y, (T, D), (D, 1), (i_t * BT, i_d * BD), (BT, BD), (1, 0))
    tl.store(p_y, tl.cast(b_acc, y.dtype.element_ty, fp_downcast_rounding="rtne"),
             boundary_check=(0, 1))


@triton.autotune(
    configs=[
        triton.Config({"BT": BT, "BD": BD}, num_warps=nw)
        for BT in [64, 128]
        for BD in [64, 128]
        for nw in [4, 8]
    ],
    key=["D", "W", "ACTIVATION"],
)
@triton.jit
def _conv_bwd_ds_kernel(
    x, dy, weight, bias, ds, seq_idx,
    T, D: tl.constexpr, W: tl.constexpr,
    BT: tl.constexpr, BD: tl.constexpr,
    ACTIVATION: tl.constexpr, HAS_BIAS: tl.constexpr,
):
    """ds = dy * silu'(z), z recomputed in-register from the x taps."""
    i_t, i_d = tl.program_id(0), tl.program_id(1)
    o_t = i_t * BT + tl.arange(0, BT)
    m_t = o_t < T
    o_d = i_d * BD + tl.arange(0, BD)
    m_d = o_d < D

    p_dy = tl.make_block_ptr(dy, (T, D), (D, 1), (i_t * BT, i_d * BD), (BT, BD), (1, 0))
    b_ds = tl.load(p_dy, boundary_check=(0, 1)).to(tl.float32)

    if ACTIVATION == "silu" or ACTIVATION == "swish":
        b_si = tl.load(seq_idx + o_t, mask=m_t, other=-1)
        b_z = tl.zeros((BT, BD), dtype=tl.float32)
        if HAS_BIAS:
            b_z += tl.load(bias + o_d, mask=m_d, other=0.0).to(tl.float32)[None, :]
        for s in tl.static_range(0, W):
            p_x = tl.make_block_ptr(x, (T, D), (D, 1), (i_t * BT - s, i_d * BD), (BT, BD), (1, 0))
            b_x = tl.load(p_x, boundary_check=(0, 1)).to(tl.float32)
            b_sis = tl.load(seq_idx + o_t - s, mask=m_t & (o_t - s >= 0), other=-2)
            m_tap = (b_sis == b_si) & (o_t - s >= 0)
            b_w = tl.load(weight + o_d * W + (W - 1 - s), mask=m_d, other=0.0).to(tl.float32)
            b_z += tl.where(m_tap[:, None], b_x, 0.0) * b_w[None, :]
        b_sig = tl.sigmoid(b_z)
        b_ds = b_ds * b_sig * (1 + b_z * (1 - b_sig))

    p_ds = tl.make_block_ptr(ds, (T, D), (D, 1), (i_t * BT, i_d * BD), (BT, BD), (1, 0))
    tl.store(p_ds, tl.cast(b_ds, ds.dtype.element_ty, fp_downcast_rounding="rtne"),
             boundary_check=(0, 1))


@triton.autotune(
    configs=[
        triton.Config({"BT": BT, "BD": BD}, num_warps=nw)
        for BT in [64, 128]
        for BD in [64, 128]
        for nw in [4, 8]
    ],
    key=["D", "W", "HAS_BIAS"],
)
@triton.jit
def _conv_bwd_dx_kernel(
    x, ds, weight, dx, dw, db, seq_idx,
    T, D: tl.constexpr, W: tl.constexpr,
    BT: tl.constexpr, BD: tl.constexpr,
    HAS_BIAS: tl.constexpr,
):
    """dx[t] = sum_u ds[t+u] * w[W-1-u]; dw[W-1-u] = sum_t x[t] * ds[t+u]
    (same-doc taps only).  Grid dim 0 is a FIXED number of T-splits; each
    program walks its share of time tiles, accumulating dw/db in a (W, BD)
    register tile.  The x load and ds taps are shared between dx and dw, and
    each program does ONE coalesced [W, BD] partial store at the end."""
    i_s, i_d = tl.program_id(0), tl.program_id(1)
    o_d = i_d * BD + tl.arange(0, BD)
    m_d = o_d < D
    NC = tl.cdiv(tl.cdiv(T, BT), tl.num_programs(0))

    b_dw = tl.zeros((W, BD), dtype=tl.float32)
    b_db = tl.zeros((BD,), dtype=tl.float32)
    for c in range(NC):
        i_t = i_s * NC + c
        o_t = i_t * BT + tl.arange(0, BT)
        m_t = o_t < T
        b_si = tl.load(seq_idx + o_t, mask=m_t, other=-1)
        p_x = tl.make_block_ptr(x, (T, D), (D, 1), (i_t * BT, i_d * BD), (BT, BD), (1, 0))
        b_x = tl.load(p_x, boundary_check=(0, 1)).to(tl.float32)

        b_dx = tl.zeros((BT, BD), dtype=tl.float32)
        for u in tl.static_range(0, W):
            p_s = tl.make_block_ptr(ds, (T, D), (D, 1), (i_t * BT + u, i_d * BD), (BT, BD), (1, 0))
            b_s = tl.load(p_s, boundary_check=(0, 1)).to(tl.float32)
            b_siu = tl.load(seq_idx + o_t + u, mask=m_t & (o_t + u < T), other=-2)
            m_tap = (b_siu == b_si) & (o_t + u < T)
            b_s = tl.where(m_tap[:, None], b_s, 0.0)
            b_w = tl.load(weight + o_d * W + (W - 1 - u), mask=m_d, other=0.0).to(tl.float32)
            b_dx += b_s * b_w[None, :]
            b_dwu = tl.sum(b_s * b_x, 0)
            b_dw += tl.where((tl.arange(0, W) == (W - 1 - u))[:, None], b_dwu[None, :], 0.0)
            if HAS_BIAS and u == 0:
                b_db += tl.sum(tl.where(m_t[:, None], b_s, 0.0), 0)

        p_dx = tl.make_block_ptr(dx, (T, D), (D, 1), (i_t * BT, i_d * BD), (BT, BD), (1, 0))
        tl.store(p_dx, tl.cast(b_dx, dx.dtype.element_ty, fp_downcast_rounding="rtne"),
                 boundary_check=(0, 1))

    o_w = tl.arange(0, W)
    tl.store(dw + i_s * W * D + o_w[:, None] * D + o_d[None, :], b_dw, mask=m_d[None, :])
    if HAS_BIAS:
        tl.store(db + i_s * D + o_d, b_db, mask=m_d)




@triton.jit
def _silu_bwd(dy, z):
    sig = tl.sigmoid(z)
    return dy * sig * (1 + z * (1 - sig))


@triton.autotune(
    configs=[
        triton.Config({"BD": BD, "RPP": RPP}, num_warps=nw)
        for BD in [128, 256]
        for RPP in [128, 256, 512]
        for nw in [1, 2]
    ],
    key=["D", "ACTIVATION", "HAS_BIAS"],
    reset_to_zero=["dw", "db"],
)
@triton.jit
def _conv_bwd_fused_w4_kernel(
    x, dy, weight, bias, dx, dw, db, seq_idx,
    T, D: tl.constexpr,
    BD: tl.constexpr, RPP: tl.constexpr,   # RPP must be even
    ACTIVATION: tl.constexpr, HAS_BIAS: tl.constexpr,
):
    """Single-pass W=4 backward, CUDA-causal-conv1d style: each program owns BD
    channels and WALKS its RPP time rows sequentially, TWO rows per iteration
    (doubles the bytes in flight and halves the trip count of the serial
    scan), keeping rolling windows of x / ds / seq_idx in registers.  Per row:
    load x[t] + dy[t] once, rebuild z[t] from the x window, ds[t] =
    dy*silu'(z), emit dx[t-3] from the ds window, and accumulate dw/db
    per-thread (NO cross-lane reduction).  One fp32 atomic per (channel, tap)
    at the end.  Minimal traffic: read x + dy, write dx.  The ds tensor is
    never materialized."""
    i_s, i_d = tl.program_id(0), tl.program_id(1)
    # int64: row * D overflows int32 once T * D reaches 2^31
    start = i_s.to(tl.int64) * RPP
    o_d = i_d * BD + tl.arange(0, BD)
    m_d = o_d < D

    w0 = tl.load(weight + o_d * 4 + 0, mask=m_d, other=0.0).to(tl.float32)
    w1 = tl.load(weight + o_d * 4 + 1, mask=m_d, other=0.0).to(tl.float32)
    w2 = tl.load(weight + o_d * 4 + 2, mask=m_d, other=0.0).to(tl.float32)
    w3 = tl.load(weight + o_d * 4 + 3, mask=m_d, other=0.0).to(tl.float32)
    if HAS_BIAS:
        b_b = tl.load(bias + o_d, mask=m_d, other=0.0).to(tl.float32)

    # windows entering an iteration hold rows t0-4..t0-1 (x/seq) and the ds
    # values of rows t0-4..t0-1
    xb = tl.load(x + (start - 3) * D + o_d, mask=m_d & (start - 3 >= 0), other=0.0).to(tl.float32)
    xc = tl.load(x + (start - 2) * D + o_d, mask=m_d & (start - 2 >= 0), other=0.0).to(tl.float32)
    xd = tl.load(x + (start - 1) * D + o_d, mask=m_d & (start - 1 >= 0), other=0.0).to(tl.float32)
    xa = tl.zeros((BD,), dtype=tl.float32)
    sb = tl.load(seq_idx + start - 3, mask=start - 3 >= 0, other=-1)
    sc = tl.load(seq_idx + start - 2, mask=start - 2 >= 0, other=-1)
    sd = tl.load(seq_idx + start - 1, mask=start - 1 >= 0, other=-1)
    sa = sb * 0 - 1
    da = tl.zeros((BD,), dtype=tl.float32)
    db_ = tl.zeros((BD,), dtype=tl.float32)
    dc = tl.zeros((BD,), dtype=tl.float32)
    dd = tl.zeros((BD,), dtype=tl.float32)

    acc0 = tl.zeros((BD,), dtype=tl.float32)
    acc1 = tl.zeros((BD,), dtype=tl.float32)
    acc2 = tl.zeros((BD,), dtype=tl.float32)
    acc3 = tl.zeros((BD,), dtype=tl.float32)
    accb = tl.zeros((BD,), dtype=tl.float32)

    for tt in tl.range(start, start + RPP + 4, 2):
        t0 = tt
        t1 = tt + 1
        in0 = t0 < T
        in1 = t1 < T
        x0 = tl.load(x + t0 * D + o_d, mask=m_d & in0, other=0.0).to(tl.float32)
        s0 = tl.load(seq_idx + t0, mask=in0, other=-2)
        dy0 = tl.load(dy + t0 * D + o_d, mask=m_d & in0, other=0.0).to(tl.float32)
        x1 = tl.load(x + t1 * D + o_d, mask=m_d & in1, other=0.0).to(tl.float32)
        s1 = tl.load(seq_idx + t1, mask=in1, other=-2)
        dy1 = tl.load(dy + t1 * D + o_d, mask=m_d & in1, other=0.0).to(tl.float32)

        # ds(t0): x window (xb, xc, xd, x0); tap validity vs row t0's doc
        f0 = (sb == s0).to(tl.float32)
        f1 = (sc == s0).to(tl.float32)
        f2 = (sd == s0).to(tl.float32)
        if ACTIVATION == "silu" or ACTIVATION == "swish":
            z0 = w0 * xb * f0 + w1 * xc * f1 + w2 * xd * f2 + w3 * x0
            if HAS_BIAS:
                z0 += b_b
            ds0 = _silu_bwd(dy0, z0)
        else:
            ds0 = dy0
        # ds(t1): x window (xc, xd, x0, x1)
        g0 = (sc == s1).to(tl.float32)
        g1 = (sd == s1).to(tl.float32)
        g2 = (s0 == s1).to(tl.float32)
        if ACTIVATION == "silu" or ACTIVATION == "swish":
            z1 = w0 * xc * g0 + w1 * xd * g1 + w2 * x0 * g2 + w3 * x1
            if HAS_BIAS:
                z1 += b_b
            ds1 = _silu_bwd(dy1, z1)
        else:
            ds1 = dy1

        # dw/db: only own rows (overlap rows t >= start+RPP belong to the
        # next program)
        own0 = ((t0 < start + RPP) & in0).to(tl.float32)
        own1 = ((t1 < start + RPP) & in1).to(tl.float32)
        dso0 = ds0 * own0
        dso1 = ds1 * own1
        acc0 += dso0 * xb * f0 + dso1 * xc * g0
        acc1 += dso0 * xc * f1 + dso1 * xd * g1
        acc2 += dso0 * xd * f2 + dso1 * x0 * g2
        acc3 += dso0 * x0 + dso1 * x1
        if HAS_BIAS:
            accb += dso0 + dso1

        # dx[t0-3]: ds rows t0-3..t0 = (db_, dc, dd, ds0), doc ref = sb (row t0-3)
        da0, db0, dc0, dd0 = db_, dc, dd, ds0
        e1 = (sc == sb).to(tl.float32)
        e2 = (sd == sb).to(tl.float32)
        e3 = (s0 == sb).to(tl.float32)
        b_dx0 = da0 * w3 + db0 * w2 * e1 + dc0 * w1 * e2 + dd0 * w0 * e3
        tl.store(dx + (t0 - 3) * D + o_d,
                 tl.cast(b_dx0, dx.dtype.element_ty, fp_downcast_rounding="rtne"),
                 mask=m_d & (t0 - 3 >= start) & (t0 - 3 < T))
        # dx[t1-3]: ds rows t1-3..t1 = (dc0..dd0, ds1), doc ref = sc (row t1-3)
        da1, db1, dc1, dd1 = db0, dc0, dd0, ds1
        h1 = (sd == sc).to(tl.float32)
        h2 = (s0 == sc).to(tl.float32)
        h3 = (s1 == sc).to(tl.float32)
        b_dx1 = da1 * w3 + db1 * w2 * h1 + dc1 * w1 * h2 + dd1 * w0 * h3
        tl.store(dx + (t1 - 3) * D + o_d,
                 tl.cast(b_dx1, dx.dtype.element_ty, fp_downcast_rounding="rtne"),
                 mask=m_d & (t1 - 3 >= start) & (t1 - 3 < T))

        # roll windows by 2 (next iteration enters with rows t1-3..t1)
        xa, xb, xc, xd = xc, xd, x0, x1
        sa, sb, sc, sd = sc, sd, s0, s1
        da, db_, dc, dd = da1, db1, dc1, dd1

    tl.atomic_add(dw + 0 * D + o_d, acc0, mask=m_d)
    tl.atomic_add(dw + 1 * D + o_d, acc1, mask=m_d)
    tl.atomic_add(dw + 2 * D + o_d, acc2, mask=m_d)
    tl.atomic_add(dw + 3 * D + o_d, acc3, mask=m_d)
    if HAS_BIAS:
        tl.atomic_add(db + o_d, accb, mask=m_d)


@triton.autotune(
    configs=[
        triton.Config({"BD": BD, "RPP": RPP}, num_warps=nw)
        for BD in [128, 256]
        for RPP in [128, 256, 512]
        for nw in [1, 2]
    ],
    key=["D", "ACTIVATION", "HAS_BIAS"],
)
@triton.jit
def _conv_fwd_w4_kernel(
    x, y, weight, bias, seq_idx,
    T, D: tl.constexpr,
    BD: tl.constexpr, RPP: tl.constexpr,   # RPP must be even
    ACTIVATION: tl.constexpr, HAS_BIAS: tl.constexpr,
):
    """Single-pass W=4 forward, rolling-window style (same design as the fused
    backward): each program owns BD channels and walks RPP rows sequentially,
    two rows per iteration, keeping the x window in registers -- x is read
    ONCE (the tiled kernel re-reads it per tap, 4x) and y written once."""
    i_s, i_d = tl.program_id(0), tl.program_id(1)
    # int64: row * D overflows int32 once T * D reaches 2^31
    start = i_s.to(tl.int64) * RPP
    o_d = i_d * BD + tl.arange(0, BD)
    m_d = o_d < D

    w0 = tl.load(weight + o_d * 4 + 0, mask=m_d, other=0.0).to(tl.float32)
    w1 = tl.load(weight + o_d * 4 + 1, mask=m_d, other=0.0).to(tl.float32)
    w2 = tl.load(weight + o_d * 4 + 2, mask=m_d, other=0.0).to(tl.float32)
    w3 = tl.load(weight + o_d * 4 + 3, mask=m_d, other=0.0).to(tl.float32)
    if HAS_BIAS:
        b_b = tl.load(bias + o_d, mask=m_d, other=0.0).to(tl.float32)

    # windows entering an iteration hold rows t0-4..t0-1
    xb = tl.load(x + (start - 3) * D + o_d, mask=m_d & (start - 3 >= 0), other=0.0).to(tl.float32)
    xc = tl.load(x + (start - 2) * D + o_d, mask=m_d & (start - 2 >= 0), other=0.0).to(tl.float32)
    xd = tl.load(x + (start - 1) * D + o_d, mask=m_d & (start - 1 >= 0), other=0.0).to(tl.float32)
    xa = tl.zeros((BD,), dtype=tl.float32)
    sb = tl.load(seq_idx + start - 3, mask=start - 3 >= 0, other=-1)
    sc = tl.load(seq_idx + start - 2, mask=start - 2 >= 0, other=-1)
    sd = tl.load(seq_idx + start - 1, mask=start - 1 >= 0, other=-1)
    sa = sb * 0 - 1

    for tt in tl.range(start, start + RPP, 2):
        t0 = tt
        t1 = tt + 1
        in0 = t0 < T
        in1 = t1 < T
        x0 = tl.load(x + t0 * D + o_d, mask=m_d & in0, other=0.0).to(tl.float32)
        s0 = tl.load(seq_idx + t0, mask=in0, other=-2)
        x1 = tl.load(x + t1 * D + o_d, mask=m_d & in1, other=0.0).to(tl.float32)
        s1 = tl.load(seq_idx + t1, mask=in1, other=-2)

        # z(t0): x window (xb, xc, xd, x0)
        f0 = (sb == s0).to(tl.float32)
        f1 = (sc == s0).to(tl.float32)
        f2 = (sd == s0).to(tl.float32)
        z0 = w0 * xb * f0 + w1 * xc * f1 + w2 * xd * f2 + w3 * x0
        if HAS_BIAS:
            z0 += b_b
        if ACTIVATION == "silu" or ACTIVATION == "swish":
            z0 = z0 * tl.sigmoid(z0)
        tl.store(y + t0 * D + o_d,
                 tl.cast(z0, y.dtype.element_ty, fp_downcast_rounding="rtne"),
                 mask=m_d & in0)

        # z(t1): x window (xc, xd, x0, x1)
        g0 = (sc == s1).to(tl.float32)
        g1 = (sd == s1).to(tl.float32)
        g2 = (s0 == s1).to(tl.float32)
        z1 = w0 * xc * g0 + w1 * xd * g1 + w2 * x0 * g2 + w3 * x1
        if HAS_BIAS:
            z1 += b_b
        if ACTIVATION == "silu" or ACTIVATION == "swish":
            z1 = z1 * tl.sigmoid(z1)
        tl.store(y + t1 * D + o_d,
                 tl.cast(z1, y.dtype.element_ty, fp_downcast_rounding="rtne"),
                 mask=m_d & in1)

        xa, xb, xc, xd = xc, xd, x0, x1
        sa, sb, sc, sd = sc, sd, s0, s1


_DW_SPLITS = 592  # dw/db partial splits (4x B200 SM count; keeps the dx kernel saturated)


def _seq_idx_of(cu_seqlens: Optional[torch.Tensor], T: int,
                device: torch.device) -> torch.Tensor:
    """Per-token document id (int32, [T]).  cu_seqlens=None -> single doc."""
    if cu_seqlens is None:
        return torch.zeros(T, dtype=torch.int32, device=device)
    cu = cu_seqlens.to(device=device, dtype=torch.int64)
    pos = torch.arange(T, device=device, dtype=torch.int64)
    return (torch.searchsorted(cu, pos, right=True) - 1).to(torch.int32)


def _flatten(x: torch.Tensor, cu_seqlens: Optional[torch.Tensor]):
    """[B, T, D] -> ([B*T, D], effective cu).  B>1 without cu = per-row docs."""
    B, T, D = x.shape
    if cu_seqlens is not None:
        if B != 1:
            raise ValueError(
                f"batch size must be 1 when using cu_seqlens, got {B}")
        return x.reshape(T, D), cu_seqlens
    if B == 1:
        return x.reshape(T, D), None
    cu = torch.arange(0, B * T + 1, T, dtype=torch.int32, device=x.device)
    return x.reshape(B * T, D), cu


@torch.library.custom_op("flash_sda::causal_conv1d_fwd", mutates_args=())
def causal_conv1d_fwd_op(
    x: torch.Tensor,                       # [B, T, D]
    weight: torch.Tensor,                  # [D, W]
    bias: Optional[torch.Tensor],          # [D] or None
    activation: str,                       # "silu" | "swish" | ""
    cu_seqlens: Optional[torch.Tensor],    # [N+1] or None
) -> torch.Tensor:
    shape = x.shape
    x2, cu = _flatten(x.contiguous(), cu_seqlens)
    T, D = x2.shape
    W = weight.shape[-1]
    w2 = weight.reshape(D, W).contiguous()
    seq_idx = _seq_idx_of(cu, T, x.device)
    y = torch.empty_like(x2)
    if W == 4:
        grid_f = lambda meta: (triton.cdiv(T, meta["RPP"]), triton.cdiv(D, meta["BD"]))  # noqa: E731
        _conv_fwd_w4_kernel[grid_f](
            x2, y, w2, bias, seq_idx, T, D=D,
            ACTIVATION=activation, HAS_BIAS=bias is not None,
        )
        return y.view(shape)
    grid = lambda meta: (triton.cdiv(T, meta["BT"]), triton.cdiv(D, meta["BD"]))  # noqa: E731
    _conv_fwd_kernel[grid](
        x2, y, w2, bias, seq_idx, T, D=D, W=W,
        ACTIVATION=activation, HAS_BIAS=bias is not None,
    )
    return y.view(shape)


@causal_conv1d_fwd_op.register_fake
def _(x, weight, bias, activation, cu_seqlens):
    return torch.empty_like(x, memory_format=torch.contiguous_format)


@torch.library.custom_op("flash_sda::causal_conv1d_bwd", mutates_args=())
def _causal_conv1d_bwd_op(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor],
    dy: torch.Tensor,
    activation: str,
    cu_seqlens: Optional[torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    shape = x.shape
    x2, cu = _flatten(x.contiguous(), cu_seqlens)
    dy2, _ = _flatten(dy.contiguous(), cu_seqlens)
    T, D = x2.shape
    W = weight.shape[-1]
    w2 = weight.reshape(D, W).contiguous()
    seq_idx = _seq_idx_of(cu, T, x.device)
    dx = torch.empty_like(x2)

    if W == 4:
        # single-pass rolling-window kernel (channel-per-thread, no cross-lane
        # reductions, no materialized ds)
        dw_acc = x.new_zeros((W, D), dtype=torch.float32)
        db_acc = (x.new_zeros((D,), dtype=torch.float32)
                  if bias is not None else x.new_empty(0, dtype=torch.float32))
        grid_f = lambda meta: (triton.cdiv(T, meta["RPP"]), triton.cdiv(D, meta["BD"]))  # noqa: E731
        _conv_bwd_fused_w4_kernel[grid_f](
            x2, dy2, w2, bias, dx, dw_acc, db_acc, seq_idx, T, D=D,
            ACTIVATION=activation, HAS_BIAS=bias is not None,
        )
        dw = dw_acc.t().contiguous().to(weight.dtype).view(weight.shape)
        db = (db_acc.to(bias.dtype) if bias is not None else x.new_empty(0))
        return dx.view(shape), dw, db

    grid = lambda meta: (triton.cdiv(T, meta["BT"]), triton.cdiv(D, meta["BD"]))  # noqa: E731
    ds = torch.empty_like(dy2)
    _conv_bwd_ds_kernel[grid](
        x2, dy2, w2, bias, ds, seq_idx, T, D=D, W=W,
        ACTIVATION=activation, HAS_BIAS=bias is not None,
    )
    NS = min(_DW_SPLITS, triton.cdiv(T, 64))   # dw/db partial splits over T
    dw_part = x.new_zeros((NS, W, D), dtype=torch.float32)
    db_part = (x.new_zeros((NS, D), dtype=torch.float32)
               if bias is not None else x.new_empty((1, 1), dtype=torch.float32))
    grid_dx = lambda meta: (NS, triton.cdiv(D, meta["BD"]))  # noqa: E731
    _conv_bwd_dx_kernel[grid_dx](
        x2, ds, w2, dx, dw_part, db_part, seq_idx, T, D=D, W=W,
        HAS_BIAS=bias is not None,
    )

    dw = dw_part.sum(0).t().contiguous().to(weight.dtype).view(weight.shape)
    db = (db_part.sum(0).to(bias.dtype) if bias is not None
          else x.new_empty(0))
    return dx.view(shape), dw, db


@_causal_conv1d_bwd_op.register_fake
def _(x, weight, bias, dy, activation, cu_seqlens):
    cf = torch.contiguous_format
    return (torch.empty_like(x, memory_format=cf),
            torch.empty_like(weight, memory_format=cf),
            (torch.empty_like(bias, memory_format=cf) if bias is not None
             else x.new_empty(0)))


def _conv_setup_context(ctx, inputs, output):
    x, weight, bias, activation, cu_seqlens = inputs
    ctx.save_for_backward(x, weight)
    ctx.bias = bias
    ctx.activation = activation
    ctx.cu_seqlens = cu_seqlens


def _conv_backward(ctx, dy):
    x, weight = ctx.saved_tensors
    dx, dw, db = _causal_conv1d_bwd_op(
        x, weight, ctx.bias, dy, ctx.activation, ctx.cu_seqlens)
    return dx, dw, (db if ctx.bias is not None else None), None, None


causal_conv1d_fwd_op.register_autograd(
    _conv_backward, setup_context=_conv_setup_context)


def causal_conv1d(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    activation: Optional[str] = "silu",
    cu_seqlens: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Causal depthwise conv1d with forward and backward kernels.

        z[t, d] = bias[d] + sum_{i=0..W-1} weight[d, i] * x[t - (W-1) + i, d]

    The output is ``silu(z)`` when the activation is on and ``z`` otherwise.  A
    tap that reaches before the start of its sequence reads zero.

    Args:
        x: ``[B, T, D]``.
        weight: ``[D, W]`` or ``[D, 1, W]`` (the ``nn.Conv1d`` layout).
        bias: ``[D]`` or ``None`` (default).
        activation: ``"silu"`` (default) or ``"swish"`` applies SiLU, and
            ``None`` applies no activation.  Any other value raises
            ``ValueError``.
        cu_seqlens: the ``N + 1`` cumulative offsets of ``N`` sequences packed
            into one row, or ``None`` (default).  With ``cu_seqlens``, ``B``
            must be 1 (``ValueError`` otherwise) and taps do not cross
            sequence boundaries.  With ``B > 1`` and no ``cu_seqlens``, each
            row is its own sequence.

    Returns:
        A tensor with the shape and dtype of ``x``.  Its gradient flows to
        ``x``, ``weight`` and ``bias``.
    """
    if activation not in (None, "silu", "swish"):
        raise ValueError(
            f"activation must be None, 'silu' or 'swish', got {activation!r}")
    return causal_conv1d_fwd_op(x, weight, bias, activation or "", cu_seqlens)
