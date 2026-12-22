"""Fused activation and gradient scans for the 64-token SDA gate."""

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from ..utils import prepare_chunk_indices


@triton.jit
def _scan32(x, REVERSE: tl.constexpr, BC: tl.constexpr):
    # Match the addition order in TileLang's scan.h. A different scan tree
    # changes the rounding of the FP32 prefix sums.
    t = tl.arange(0, 32)
    for step in tl.static_range(5):
        delta = 1 << step
        if REVERSE:
            source = tl.minimum(t + delta, 31)
            active = t + delta < 32
        else:
            source = tl.maximum(t - delta, 0)
            active = t >= delta
        index = tl.broadcast_to(source[:, None], (32, BC))
        neighbor = tl.gather(x, index, 0)
        x = tl.where(active[:, None], x + neighbor, x)
    return x


@triton.jit
def _row(x, ROW: tl.constexpr, BC: tl.constexpr):
    # Copy the carry directly: adding zeros would turn -0.0 into +0.0.
    return tl.gather(x, tl.full((32, BC), ROW, tl.int32), 0)


@triton.jit
def _param_offset(index, SHAPE: tl.constexpr, STRIDES: tl.constexpr):
    # Follow reshape(-1) order without packing transposed or expanded views.
    # Triton 3.3 cannot index a constexpr tuple without unwrapping it.
    offset = 0
    for axis in tl.static_range(len(SHAPE) - 1, 0, -1):
        offset += (index % SHAPE.value[axis]).to(tl.int64) * STRIDES.value[axis]
        index = index // SHAPE.value[axis]
    return offset + index.to(tl.int64) * STRIDES.value[0]


def _gate_grid(shape, cu_seqlens):
    B, T, H, G = shape
    indices = (prepare_chunk_indices(cu_seqlens, 64)
               if cu_seqlens is not None else None)
    chunks = indices.shape[0] if indices is not None else triton.cdiv(T, 64)
    # Fold the batch into grid.x so B is not limited by grid.z.
    return (B * chunks, triton.cdiv(H * G, 32)), indices


@triton.jit
def _gate_indices(CU, CI, B, T, C: tl.constexpr, BC: tl.constexpr):
    pid = tl.program_id(0)
    if CU is not None:
        # Packed sequences occupy one batch row. Restart at each document.
        seq = tl.load(CI + pid * 2)
        local = tl.load(CI + pid * 2 + 1)
        start = tl.load(CU + seq) + local * 64
        end = tl.load(CU + seq + 1)
        base = start.to(tl.int64)
    else:
        # Aligned sequences form a single contiguous run of full chunks.
        # Only a partial last chunk needs the per-sequence offset and mask.
        if T % 64 == 0:
            base = pid.to(tl.int64) * 64
            start = 0
            end = 64
        else:
            chunks = tl.cdiv(T, 64)
            batch = pid // chunks
            start = (pid % chunks) * 64
            end = T
            base = batch.to(tl.int64) * T + start
    t = tl.arange(0, 32)
    c = tl.program_id(1) * BC + tl.arange(0, BC)
    off = (base + t[:, None]) * C + c[None, :]
    m0 = (start + t[:, None] < end) & (c[None, :] < C)
    m1 = (start + 32 + t[:, None] < end) & (c[None, :] < C)
    return c, off, off + 32 * C, m0, m1


@triton.jit(do_not_specialize=["T"])
def _gate_fwd(GRAW, A, BIAS, CU, CI, GC,
              A_SHAPE: tl.constexpr, A_STRIDES: tl.constexpr,
              B_SHAPE: tl.constexpr, B_STRIDES: tl.constexpr,
              B, T, C: tl.constexpr, G: tl.constexpr, BC: tl.constexpr):
    c, off0, off1, m0, m1 = _gate_indices(CU, CI, B, T, C, BC)
    z0 = tl.load(GRAW + off0, m0, other=0).to(tl.float32)
    z1 = tl.load(GRAW + off1, m1, other=0).to(tl.float32)
    if BIAS is not None:
        bias_off = _param_offset(c, B_SHAPE, B_STRIDES)
        bias = tl.load(BIAS + bias_off, c < C, other=0).to(tl.float32)
        z0 = z0 + bias[None, :]
        z1 = z1 + bias[None, :]
    a_off = _param_offset(c // G, A_SHAPE, A_STRIDES)
    a = -libdevice.exp(tl.load(A + a_off, c < C, other=0).to(tl.float32))
    x0 = a[None, :] * tl.where(z0 > 20, z0, libdevice.log1p(libdevice.exp(z0)))
    x1 = a[None, :] * tl.where(z1 > 20, z1, libdevice.log1p(libdevice.exp(z1)))
    s0 = _scan32(tl.where(m0, x0, 0), False, BC)
    s1 = _scan32(tl.where(m1, x1, 0), False, BC)
    s1 = s1 + _row(s0, 31, BC)
    tl.store(GC + off0, s0, m0)
    tl.store(GC + off1, s1, m1)


def gate_fwd(g_raw, A_log, dt_bias, cu_seqlens):
    """Compute the FP32 activated gate's chunk-local prefix sum."""
    B, T, H, G = g_raw.shape
    if A_log.numel() != H or (dt_bias is not None and dt_bias.numel() != H * G):
        raise ValueError("A_log must have H elements and dt_bias must have H * G elements")
    if cu_seqlens is not None and cu_seqlens.stride(0) != 1:
        raise ValueError("cu_seqlens must be contiguous")
    # Raw pointer loads cannot see PyTorch's lazy negative bit.
    g_raw = g_raw.resolve_neg()
    A_log = A_log.resolve_neg()
    if A_log.ndim == 0:
        A_log = A_log.view(1)
    if dt_bias is not None:
        dt_bias = dt_bias.resolve_neg()
        if dt_bias.ndim == 0:
            dt_bias = dt_bias.view(1)
    grid, indices = _gate_grid(g_raw.shape, cu_seqlens)
    gc = torch.empty(g_raw.shape, device=g_raw.device, dtype=torch.float32)
    _gate_fwd[grid](
        g_raw, A_log, dt_bias, cu_seqlens, indices, gc,
        A_SHAPE=tuple(A_log.shape), A_STRIDES=A_log.stride(),
        B_SHAPE=tuple(dt_bias.shape) if dt_bias is not None else (),
        B_STRIDES=dt_bias.stride() if dt_bias is not None else (),
        B=B, T=T, C=H * G, G=G, BC=32, num_warps=4, enable_fp_fusion=False)
    return gc


@triton.jit(do_not_specialize=["T"])
def _gate_bwd_scan(DGC, SEAM, C1, CU, CI, OUT, B, T, C: tl.constexpr, BC: tl.constexpr):
    _, off0, off1, m0, m1 = _gate_indices(CU, CI, B, T, C, BC)
    d0 = tl.load(DGC + off0, m0, 0) + tl.load(SEAM + off0, m0, 0)
    d1 = tl.load(DGC + off1, m1, 0) + tl.load(SEAM + off1, m1, 0)
    r0 = _scan32(d0, True, BC)
    r1 = _scan32(d1, True, BC)
    r0 = r0 + _row(r1, 0, BC)
    c0 = tl.load(C1 + off0, m0, 0)
    c1 = tl.load(C1 + off1, m1, 0)
    s0 = _scan32(c0, False, BC)
    s1 = _scan32(c1, False, BC)
    s1 = s1 + _row(s0, 31, BC)
    tl.store(OUT + off0, (r0 + s0) - c0, m0)
    tl.store(OUT + off1, (r1 + s1) - c1, m1)


def gate_bwd_scan(dgc, dg_seam, c1, cu_seqlens):
    """Return reverse_scan(dgc + dg_seam) + scan(c1) - c1 in FP32.

    The activation derivative and parameter reductions stay in the compiled
    function to preserve the summation order for dA_log and ddt_bias.
    """
    B, T, H, G = dgc.shape
    grid, indices = _gate_grid(dgc.shape, cu_seqlens)
    dg_act = torch.empty_like(dgc)
    _gate_bwd_scan[grid](
        dgc, dg_seam, c1, cu_seqlens, indices, dg_act,
        B=B, T=T, C=H * G, BC=32, num_warps=4, enable_fp_fusion=False)
    return dg_act
