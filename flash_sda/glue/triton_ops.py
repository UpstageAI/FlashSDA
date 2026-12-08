# Copyright (c) 2026 Upstage
# Licensed under The MIT License [see LICENSE for details]

"""Hand-written Triton glue kernels for the chunk op.

Two memory-bound pieces of the backward that torch.compile handles poorly:

* ``l2norm_bwd_triton`` -- the q/k L2-norm backward.  The inductor kernel
  (``l2norm_bwd_compiled`` in ``flash_sda/utils/math.py``) writes the result
  in fp32 and stays far from the memory roofline; this kernel
  reads y/dy once, keeps the row dot in registers and stores the caller's
  dtype directly (the trailing ``.to(q.dtype)`` cast becomes a no-op).

* ``tail_zero_`` -- zero-fills the varlen tail (tokens >= cu_seqlens[-1])
  of the fused-backward outputs.  The TileLang bwd kernel only writes
  tokens inside doc ranges (if-only store guards, see fused_bwd.py).  The
  outputs are not zero-filled at allocation, and this kernel zeroes only the
  tail past cu_seqlens[-1], which avoids a full zero fill of outputs whose
  tail is usually empty.  The boundary lives on the device,
  so the kernel loads it itself: no host sync, and programs below the
  boundary exit after one scalar load.
"""

import torch
import triton
import triton.language as tl

__all__ = ["l2norm_bwd_triton", "tail_zero_"]


@triton.jit
def _l2norm_bwd_kernel(
    Y, RSTD, DY, DX,
    n_rows,
    BLOCK_ROWS: tl.constexpr,
    D: tl.constexpr,
):
    # int64: rows * D passes int32 once B * T * H * D reaches 2^31
    pid = tl.program_id(0).to(tl.int64)
    rows = pid * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS).to(tl.int64)
    rmask = rows < n_rows
    offs = rows[:, None] * D + tl.arange(0, D).to(tl.int64)[None, :]
    mask = rmask[:, None]

    y = tl.load(Y + offs, mask=mask, other=0.0).to(tl.float32)
    dy = tl.load(DY + offs, mask=mask, other=0.0).to(tl.float32)
    rstd = tl.load(RSTD + rows, mask=rmask, other=0.0).to(tl.float32)

    dot = tl.sum(dy * y, axis=1)
    dx = (dy - dot[:, None] * y) * rstd[:, None]
    tl.store(DX + offs, dx.to(DX.dtype.element_ty), mask=mask)


def l2norm_bwd_triton(
    y: torch.Tensor,
    rstd: torch.Tensor,
    dy: torch.Tensor,
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """dx = (dy - <dy, y> y) * rstd over the last dim, output in ``out_dtype``
    (default ``y.dtype``).  ``y``/``dy`` are [..., D] contiguous; ``rstd`` is
    the forward's [...] row rsqrt."""
    D = y.shape[-1]
    assert y.stride(-1) == 1 and dy.stride(-1) == 1
    assert dy.shape == y.shape and rstd.numel() == y.numel() // D
    n_rows = y.numel() // D
    dx = torch.empty(y.shape, dtype=out_dtype or y.dtype, device=y.device)
    BLOCK_ROWS = 16
    grid = (triton.cdiv(n_rows, BLOCK_ROWS),)
    _l2norm_bwd_kernel[grid](
        y, rstd, dy, dx, n_rows,
        BLOCK_ROWS=BLOCK_ROWS, D=D, num_warps=8,
    )
    return dx


@triton.jit
def _tail_zero_kernel(
    T0, T1, T2, T3,
    CU, n_seqs,
    n_tokens,
    ROW: tl.constexpr,       # elements per token row (H * D)
    BLOCK: tl.constexpr,
):
    # int64: tok * H * D can exceed 2^31 for large T
    tok = tl.program_id(0).to(tl.int64)
    boundary = tl.load(CU + n_seqs)
    if tok >= boundary:
        offs = tok * ROW + tl.arange(0, BLOCK).to(tl.int64)
        zeros = tl.zeros((BLOCK,), dtype=tl.float32)
        for i in tl.static_range(ROW // BLOCK):
            tl.store(T0 + offs, zeros.to(T0.dtype.element_ty))
            tl.store(T1 + offs, zeros.to(T1.dtype.element_ty))
            tl.store(T2 + offs, zeros.to(T2.dtype.element_ty))
            tl.store(T3 + offs, zeros.to(T3.dtype.element_ty))
            offs += BLOCK


def tail_zero_(t0, t1, t2, t3, cu_seqlens: torch.Tensor) -> None:
    """Zero rows of four [1, T, H, D] tensors for tokens >= cu_seqlens[-1]
    (device-side boundary; no host sync).  No-op work when the pack is full."""
    n_tokens = t0.shape[1]
    row = t0.shape[2] * t0.shape[3]
    assert all(t.shape == t0.shape and t.is_contiguous() for t in (t1, t2, t3))
    BLOCK = 1024
    while row % BLOCK != 0:
        BLOCK //= 2
    assert BLOCK >= 32, f"token row size {row} not a multiple of 32"
    _tail_zero_kernel[(n_tokens,)](
        t0, t1, t2, t3, cu_seqlens, cu_seqlens.numel() - 1, n_tokens,
        ROW=row, BLOCK=BLOCK, num_warps=4,
    )
