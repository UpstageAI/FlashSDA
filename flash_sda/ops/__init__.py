# Copyright (c) 2026 The Qwen team, Alibaba Group.
# Copyright (c) 2026 Upstage
# Licensed under The MIT License [see LICENSE for details]
#
# SDA: delta-rule linear attention with a grouped decay gate (G decays per
# head, each shared by DK/G contiguous key channels).
#
#   S_t = (I - beta_t k_t k_t^T) Diag(exp(g_t)) S_{t-1} + beta_t k_t v_t^T
#   g_t in R^{H x G}  (broadcast to channels within each group)
#
# beta folds (kb = beta (*) k, wv = beta (*) v) live INSIDE the kernels: no
# materialized kb/wv tensors anywhere (saves 2x [B,T,H,128] bf16 activation
# memory per layer plus the fold pass).
#
# G=1 recovers the head-wise scalar decay of GDN; G=DK recovers the
# channel-wise decay of KDA. Small G keeps every kernel exponential in
# "remaining decay" form (exponent <= 0), i.e. structurally overflow-free --
# no clamp/soft-cap needed at any decay depth.  A channel-wise kernel that
# splits exp(gc_r - gc_s), the decay between tokens r and s of a chunk
# (gc = chunk-local cumsum of g), into exp(gc_r) * exp(-gc_s) can overflow
# when the decay has no lower bound.
#
# Kernel pipeline (sm100 TileLang and Triton, chunk_size 64):
#   fwd: gate_fwd (activation + cumsum) -> pair_solve (A, Pg) -> fused_fwd (o)
#   bwd: prepare_h (per-chunk states) -> fused_bwd (state-path grads + seam
#        + raw dM/dPg) -> pair_grad (pairwise grads FUSED with the state+pair
#        assembly: emits final dq/dkn plus the fp32 [.., G] rowsum pieces
#        dgc / c1 / dbeta_g -- see pair_grad.py header) -> small glue pass:
#             dg_act  = (revcumsum_chunk(dgc + seam) + cumsum_chunk(c1)) - c1
#             dbeta   = sum(dwv (*) v) + sum_g dbeta_g,   dv = beta (*) dwv
#        (all other dg terms of the scalar-decay kernel reduce to these
#         output (*) input rowsums -- see fused_bwd.py header).

from typing import Optional

import torch
import torch.nn.functional as F
import tilelang

from ..utils import l2norm_fwd, input_guard, check_cu_seqlens_cached
from ..glue import chunk_local_cumsum, l2norm_bwd_triton
from ..glue.gate import gate_bwd_scan, gate_fwd

_ARCH = tilelang.contrib.nvcc.get_target_compute_version()
if _ARCH != "10.0":
    raise ValueError(
        "The SDA kernels support sm100 (Blackwell, compute capability 10.0) "
        f"only, got compute capability {_ARCH}.")

from .blackwell import (pair_solve_sda, fused_sda_fwd, fused_sda_h,  # noqa: E402
                        fused_sda_bwd, pair_grad_sda)
from .cp_context import (intra_card_cp_preprocess,  # noqa: E402
                         intra_card_cp_bwd_preprocess, correct_segment_dht)


# ---------------------------------------------------------------------------
# compiled elementwise helpers
# ---------------------------------------------------------------------------


@torch.compile
def _sda_bwd_small_compiled(v, beta, dwv, dbg):
    """Small remainder of the backward assembly (the DK-sized elementwise/
    rowsum work lives inside the pair_grad kernel): dv / dbeta."""
    b = beta.float().unsqueeze(-1)
    dv = (b * dwv.float()).to(v.dtype)
    dbeta = (dwv.float() * v.float()).sum(-1) + dbg.sum(-1)
    return dv, dbeta


@torch.compile
def _sda_act_bwd_compiled(g_raw, A_log, dt_bias, dg_act):
    """softplus-gate backward: g_act = -exp(A_log) * softplus(g_raw + dt_bias).
    Returns (dg_raw fp32, dA_log, ddt_bias)."""
    H, G = g_raw.shape[2], g_raw.shape[3]
    z = g_raw.float()
    if dt_bias is not None:
        z = z + dt_bias.reshape(H, G).float()
    negA = -A_log.reshape(H, 1).float().exp()
    g_act = negA * F.softplus(z)
    dz = dg_act.float() * negA * torch.sigmoid(z)
    dA_log = (dg_act.float() * g_act).sum(dim=(0, 1, 3))
    ddt_bias = dz.sum(dim=(0, 1)).reshape(-1)
    return dz, dA_log, ddt_bias


def _ccs(x, chunk_size, cu_seqlens, reverse=False):
    """Compute the chunk-local cumsum over [B, T, H, G] with the 3-D TileLang scan."""
    B, T, H, G = x.shape
    return chunk_local_cumsum(
        x.reshape(B, T, H * G).contiguous(), chunk_size=chunk_size,
        reverse=reverse, cu_seqlens=cu_seqlens,
    ).view(B, T, H, G)


# ---------------------------------------------------------------------------
# fwd / bwd cores (kernel-facing operands)
# ---------------------------------------------------------------------------


def chunk_sda_fwd(qn, kn, v, gc, beta, scale, initial_state, cu_seqlens,
                   output_final_state, chunk_size=64):
    """qn/kn l2-normalized, v raw, beta activated [B,T,H] (k.dtype or fp32),
    gc the chunk-local fp32 gate prefix sums. Beta folds happen in-kernel.

    At B=1 the state kernel is grid-starved (batch*H blocks walking chunks
    serially), so for long sequences the sequence is cut into chunk-aligned
    segments that run as a pseudo-batch; see cp_context.  gc/a/p are
    chunk-local and the cuts are chunk-aligned, so they are computed once on
    the real document layout and reused as-is.

    Returns (a, p, o, final_state)."""
    a, p = pair_solve_sda(qn, kn, beta, gc, scale=scale,
                           cu_seqlens=cu_seqlens)

    cp_h0, cp_cu_seqlens, cp_seq_map, raw_cu_seqlens = (
        intra_card_cp_preprocess(
            kn, v, a, gc, beta, initial_state, cu_seqlens, chunk_size)
    )
    o, _, final_state = fused_sda_fwd(
        q=qn, k=kn, v=v, a=a, p=p, g=gc, beta=beta,
        scale=scale,
        initial_state=cp_h0 if cp_h0 is not None else initial_state,
        output_final_state=output_final_state,
        output_h=False, output_o=True,
        cu_seqlens=cp_cu_seqlens if cp_h0 is not None else cu_seqlens,
        cp_seq_map=cp_seq_map,
        raw_cu_seqlens=raw_cu_seqlens if cp_h0 is not None else None,
    )
    return a, p, o, final_state


def chunk_sda_bwd(qn, kn, v, gc, beta, a, p, do, dht, scale,
                   initial_state, cu_seqlens, chunk_size=64):
    """Kernel-side backward chain (prepare_h -> fused_bwd -> pair_grad, the
    latter fused with the state+pair assembly).  v raw / beta activated:
    all beta folds happen in-kernel.  Returns the assembled operand grads
    plus the fp32 [.., G] rowsum pieces.

    When the CP path (intra-card context parallelism, called segmentation
    in the README) applies, the segments run as a pseudo-batch (see
    _chunk_sda_bwd_cp).  Otherwise the plain chain below runs."""
    cp_h0, m_p, fb_mask, cp_cu, seq_map_r2c, _ = (
        intra_card_cp_bwd_preprocess(
            kn, v, a, gc, beta, initial_state, cu_seqlens, chunk_size)
    )
    if cp_h0 is not None:
        return _chunk_sda_bwd_cp(
            qn, kn, v, gc, beta, a, p, do, dht, scale, cu_seqlens, chunk_size,
            cp_h0, m_p, fb_mask, cp_cu, seq_map_r2c)
    h, _ = fused_sda_h(
        k=kn, v=v, a=a, g=gc, beta=beta,
        initial_state=initial_state,
        output_final_state=False, output_h=True,
        cu_seqlens=cu_seqlens,
    )
    dq_s, dk_s, dwv, dg_seam, dkb_s, dm, dpg, dh0 = fused_sda_bwd(
        q=qn, k=kn, v=v, a=a, p=p, g=gc, beta=beta,
        do=do, dht=dht, h=h, scale=scale, cu_seqlens=cu_seqlens,
    )
    # h ([B,NC,H,DK,DV], the largest bwd transient) is only consumed by
    # fused_sda_bwd; drop it before pair_grad so it never overlaps the
    # gradient-assembly buffers.  pair_grad writes dq/dk IN PLACE onto the
    # seam grads (dq_s/dk_s are dead afterwards), avoiding 2 more
    # [B,T,H,DK] allocations at the peak.
    del h
    dq_t, dkn, dgc, c1, dbg = pair_grad_sda(
        qn, kn, gc, dm, dpg, dq_s, dk_s, dkb_s, beta,
        scale=scale, cu_seqlens=cu_seqlens, inplace_seams=True)
    del dq_s, dk_s, dkb_s, dm, dpg
    return dq_t, dkn, dwv, dg_seam, dgc, c1, dbg, dh0


def _chunk_sda_bwd_cp(qn, kn, v, gc, beta, a, p, do, dht, scale,
                       cu_seqlens, chunk_size,
                       cp_h0, m_p, fallback_mask, cp_cu, seq_map_r2c):
    """The backward chain over segments that run as a pseudo-batch.

    Both state sweeps, `prepare_h` and `fused_bwd`, are grid-starved at B=1
    for the same reason the forward is.  At B=1 they are the two most
    expensive stages of the backward.  Running the segments as a pseudo-batch
    fills the grid.

    `h` only needs each segment's true incoming state, which the preprocess
    already produced.  The gradient needs each segment's true incoming `dS`,
    which nothing can know until the segment to its RIGHT has run -- so the
    backward is run twice: once with no incoming gradient, to recover the part
    that does not depend on it, and again once the boundary scan has turned
    those into the real ones.  That second sweep is one of the costs of
    running the segments as a pseudo-batch.

    pair_grad keeps the REAL cu_seqlens: it is chunk-local, its operands are in
    document layout, and there is nothing to gain from telling it about cuts."""
    h, _ = fused_sda_h(
        k=kn, v=v, a=a, g=gc, beta=beta,
        initial_state=cp_h0,
        output_final_state=False, output_h=True,
        cu_seqlens=cp_cu, chunk_size=chunk_size,
    )
    # what each segment's gradient is before anything flows in from the right
    probe = fused_sda_bwd(
        q=qn, k=kn, v=v, a=a, p=p, g=gc, beta=beta,
        do=do, dht=None, h=h, scale=scale, cu_seqlens=cp_cu,
        chunk_size=chunk_size,
    )
    cp_dht = correct_segment_dht(dht, probe[-1], m_p, fallback_mask,
                                 seq_map_r2c)
    del probe

    dq_s, dk_s, dwv, dg_seam, dkb_s, dm, dpg, dh0_cp = fused_sda_bwd(
        q=qn, k=kn, v=v, a=a, p=p, g=gc, beta=beta,
        do=do, dht=cp_dht, h=h, scale=scale, cu_seqlens=cp_cu,
        chunk_size=chunk_size,
    )
    del h, cp_dht
    dq_t, dkn, dgc, c1, dbg = pair_grad_sda(
        qn, kn, gc, dm, dpg, dq_s, dk_s, dkb_s, beta,
        scale=scale, cu_seqlens=cu_seqlens, inplace_seams=True)
    del dq_s, dk_s, dkb_s, dm, dpg

    # a document's grad wrt its initial state is its FIRST segment's
    dh0 = dh0_cp[seq_map_r2c[:-1].long()]
    return dq_t, dkn, dwv, dg_seam, dgc, c1, dbg, dh0


def _sum_gqa_heads(grad, heads):
    """[B, T, H, D] per-beta-head gradient -> [B, T, heads, D].

    The kernels write one q/k gradient per beta head, and with GQA the
    H // heads beta heads bh = hg * (H // heads) + i all read q/k head hg, so
    each group sums back onto its head.  A no-op without GQA."""
    B, T, H, D = grad.shape
    if H == heads:
        return grad
    # summed in fp32 and left there: l2norm's backward reads dy in fp32 anyway,
    # and a bf16 round trip here would add an ulp to every q/k gradient
    return grad.view(B, T, heads, H // heads, D).float().sum(3)


def _sda_bwd_full(qn, kn, v, g_raw, beta, A_log, dt_bias, gc, a, p,
                   q_rstd, k_rstd, do, dht, scale, initial_state, cu_seqlens,
                   chunk_size=64):
    """Full backward: kernels + small assembly + activation backward.
    Returns (dq_raw, dk_raw, dv, dg_raw, dbeta, dA_log, ddt_bias, dh0)."""
    dq_t, dkn, dwv, dg_seam, dgc, c1, dbg, dh0 = chunk_sda_bwd(
        qn, kn, v, gc, beta, a, p, do, dht, scale, initial_state,
        cu_seqlens, chunk_size)
    # Release each full-sequence intermediate after its last use.
    dv, dbeta = _sda_bwd_small_compiled(v, beta, dwv, dbg)
    del dwv, dbg
    dg_act = gate_bwd_scan(dgc, dg_seam, c1, cu_seqlens)
    del dgc, dg_seam, c1
    dg_raw, dA_log, ddt_bias = _sda_act_bwd_compiled(
        g_raw, A_log, dt_bias, dg_act)
    del dg_act
    dq_t = _sum_gqa_heads(dq_t, qn.shape[2])
    dkn = _sum_gqa_heads(dkn, kn.shape[2])
    dq_raw = l2norm_bwd_triton(qn, q_rstd, dq_t, out_dtype=qn.dtype)
    del dq_t
    dk_raw = l2norm_bwd_triton(kn, k_rstd, dkn, out_dtype=kn.dtype)
    del dkn
    return dq_raw, dk_raw, dv, dg_raw, dbeta, dA_log, ddt_bias, dh0


# ---------------------------------------------------------------------------
# eager autograd entry (general: initial/final state; tests, inference)
# ---------------------------------------------------------------------------


def _gate_params_for_backward(A_log, dt_bias, flatten):
    # Keep the original reduction layouts. Different strides can make Dynamo
    # fall back to eager reductions with a different FP32 summation order.
    # Only the FLA adapter used flat parameters. Defer any copy to backward,
    # preserving the grad metadata of the original differentiable reshape.
    if flatten:
        with torch.enable_grad():
            A_log = A_log.flatten()
            dt_bias = dt_bias.flatten()
    return A_log, dt_bias


class _ChunkSDAFn(torch.autograd.Function):
    @staticmethod
    @torch.amp.custom_fwd(device_type="cuda")
    def forward(ctx, q, k, v, g_raw, beta, A_log, dt_bias, scale,
                initial_state, output_final_state, cu_seqlens, chunk_size, flat_gate_grads):
        # Unlike the other inputs, the gate parameters can be strided views.
        with torch.cuda.device(q.device):
            if cu_seqlens is not None:
                check_cu_seqlens_cached(cu_seqlens, q.shape[1])
            if initial_state is not None:
                initial_state = initial_state.contiguous()
            q, k, v, g_raw, beta = (t.contiguous() for t in (q, k, v, g_raw, beta))
            qn, q_rstd = l2norm_fwd(q)
            kn, k_rstd = l2norm_fwd(k)
            gc = gate_fwd(g_raw, A_log, dt_bias, cu_seqlens)
            a, p, o, final_state = chunk_sda_fwd(
                qn, kn, v, gc, beta, scale, initial_state, cu_seqlens,
                output_final_state, chunk_size)
        ctx.save_for_backward(qn, kn, q_rstd, k_rstd, v, g_raw, beta, A_log,
                              dt_bias, gc, a, p, initial_state,
                              cu_seqlens)
        ctx.scale = scale
        ctx.chunk_size = chunk_size
        ctx.has_h0 = initial_state is not None
        ctx.out_final = output_final_state
        ctx.flat_gate_grads = flat_gate_grads
        return o.to(q.dtype), final_state

    @staticmethod
    @input_guard
    @torch.amp.custom_bwd(device_type="cuda")
    def backward(ctx, do, dht):
        (qn, kn, q_rstd, k_rstd, v, g_raw, beta, A_log, dt_bias, gc,
         a, p, initial_state, cu_seqlens) = ctx.saved_tensors
        log, bias = _gate_params_for_backward(A_log, dt_bias, ctx.flat_gate_grads)
        dq, dk, dv, dg_raw, dbeta, dA_log, ddt_bias, dh0 = _sda_bwd_full(
            qn, kn, v, g_raw, beta, log.contiguous(),
            bias.contiguous() if bias is not None else None, gc, a, p,
            q_rstd, k_rstd, do,
            dht if ctx.out_final else None,
            ctx.scale,
            initial_state if ctx.has_h0 else None,
            cu_seqlens, ctx.chunk_size)
        return (
            dq, dk, dv,
            dg_raw.to(g_raw.dtype), dbeta.to(beta.dtype),
            dA_log.reshape(A_log.shape).to(A_log.dtype),
            ddt_bias.reshape(dt_bias.shape).to(dt_bias.dtype)
            if dt_bias is not None else None,
            None, (dh0 if ctx.has_h0 else None), None, None, None, None,
        )


# ---------------------------------------------------------------------------
# Custom ops that torch.compile traces as single nodes, for calls with no
# initial state and no final state.  They follow a fwd_save pattern: the
# forward returns the backward's operands, so the backward reuses them instead
# of recomputing the l2norm, the cumsum and pair_solve (the gate backward
# recomputes only the elementwise activation).
# The same holds when full activation checkpointing re-runs the forward before
# the backward.
# ---------------------------------------------------------------------------


@torch.library.custom_op("flash_sda::sda_chunk_fwd_save", mutates_args=())
def _sda_chunk_fwd_save_op(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, g: torch.Tensor,
    beta: torch.Tensor, A_log: torch.Tensor, dt_bias: torch.Tensor,
    scale: float, chunk_size: int, cu_seqlens: Optional[torch.Tensor],
    *, flat_gate_grads: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
           torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Returns (o, qn, kn, q_rstd, k_rstd, gc, a, p)."""
    # Reject a layout the kernels would answer with uninitialized memory,
    # before anything is launched.
    if cu_seqlens is not None:
        check_cu_seqlens_cached(cu_seqlens, q.shape[1])
    q, k, v, g, beta = (t.contiguous() for t in (q, k, v, g, beta))
    qn, q_rstd = l2norm_fwd(q)
    kn, k_rstd = l2norm_fwd(k)
    gc = gate_fwd(g, A_log, dt_bias, cu_seqlens)
    a, p, o, _ = chunk_sda_fwd(
        qn, kn, v, gc, beta, scale, None, cu_seqlens, False, chunk_size)
    return o.to(q.dtype), qn, kn, q_rstd, k_rstd, gc, a, p


@_sda_chunk_fwd_save_op.register_fake
def _(q, k, v, g, beta, A_log, dt_bias, scale, chunk_size, cu_seqlens,
      *, flat_gate_grads=False):
    cf = torch.contiguous_format
    B, T, H, G = g.shape
    return (
        torch.empty_like(v, memory_format=cf),                     # o
        torch.empty_like(q, memory_format=cf),                     # qn
        torch.empty_like(k, memory_format=cf),                     # kn
        # l2norm keeps each operand's own head count: with GQA q and k carry
        # Hg heads while g, v and beta carry H
        torch.empty(B, T, q.shape[2], dtype=torch.float32, device=q.device),  # q_rstd
        torch.empty(B, T, k.shape[2], dtype=torch.float32, device=k.device),  # k_rstd
        torch.empty(B, T, H, G, dtype=torch.float32, device=q.device),  # gc
        torch.empty(B, T, H, chunk_size, dtype=k.dtype, device=k.device),  # a
        torch.empty(B, T, H, chunk_size, dtype=k.dtype, device=k.device),  # p
    )


@torch.library.custom_op("flash_sda::sda_chunk_bwd_save", mutates_args=())
def _sda_chunk_bwd_save_op(
    qn: torch.Tensor, kn: torch.Tensor, v: torch.Tensor, g: torch.Tensor,
    beta: torch.Tensor, A_log: torch.Tensor, dt_bias: torch.Tensor,
    q_rstd: torch.Tensor, k_rstd: torch.Tensor,
    gc: torch.Tensor, a: torch.Tensor, p: torch.Tensor,
    do: torch.Tensor, scale: float, chunk_size: int,
    cu_seqlens: Optional[torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
           torch.Tensor, torch.Tensor, torch.Tensor]:
    do = do.contiguous()
    dq, dk, dv, dg_raw, dbeta, dA_log, ddt_bias, _dh0 = _sda_bwd_full(
        qn, kn, v, g, beta, A_log, dt_bias, gc, a, p,
        q_rstd, k_rstd, do, None, scale, None, cu_seqlens, chunk_size)
    return (dq.to(qn.dtype), dk.to(kn.dtype), dv.to(v.dtype),
            dg_raw.to(g.dtype), dbeta.to(beta.dtype),
            dA_log.reshape(A_log.shape).to(A_log.dtype),
            ddt_bias.reshape(dt_bias.shape).to(dt_bias.dtype))


@_sda_chunk_bwd_save_op.register_fake
def _(qn, kn, v, g, beta, A_log, dt_bias, q_rstd, k_rstd, gc, a, p,
      do, scale, chunk_size, cu_seqlens):
    cf = torch.contiguous_format
    return (
        torch.empty_like(qn, memory_format=cf),
        torch.empty_like(kn, memory_format=cf),
        torch.empty_like(v, memory_format=cf),
        torch.empty_like(g, memory_format=cf),
        torch.empty_like(beta, memory_format=cf),
        torch.empty_like(A_log, memory_format=cf),
        torch.empty_like(dt_bias, memory_format=cf),
    )


def _sda_chunk_fwd_save_setup_context(ctx, inputs, keyword_only_inputs, output):
    ctx.flat_gate_grads = keyword_only_inputs["flat_gate_grads"]
    (q, k, v, g, beta, A_log, dt_bias, scale, chunk_size, cu_seqlens) = inputs
    _o, qn, kn, q_rstd, k_rstd, gc, a, p = output
    ctx.set_materialize_grads(False)
    ctx.save_for_backward(qn, kn, v, g, beta, A_log, dt_bias, q_rstd, k_rstd,
                          gc, a, p)
    ctx.scale = scale
    ctx.chunk_size = chunk_size
    ctx.cu_seqlens = cu_seqlens


def _sda_chunk_fwd_save_backward(ctx, do, *_unused_grads):
    (qn, kn, v, g, beta, A_log, dt_bias, q_rstd, k_rstd, gc, a,
     p) = ctx.saved_tensors
    log, bias = _gate_params_for_backward(A_log, dt_bias, ctx.flat_gate_grads)
    dq, dk, dv, dg, dbeta, dA_log, ddt_bias = _sda_chunk_bwd_save_op(
        qn, kn, v, g, beta, log, bias, q_rstd, k_rstd, gc, a, p,
        do, ctx.scale, ctx.chunk_size, ctx.cu_seqlens)
    return (dq, dk, dv, dg, dbeta, dA_log.view_as(A_log), ddt_bias.view_as(dt_bias),
            None, None, None)


_sda_chunk_fwd_save_op.register_autograd(
    _sda_chunk_fwd_save_backward,
    setup_context=_sda_chunk_fwd_save_setup_context)


def chunk_sda(
    q: torch.Tensor,        # [B, T, Hg, 128] before l2 normalization
    k: torch.Tensor,        # [B, T, Hg, 128] before l2 normalization
    v: torch.Tensor,        # [B, T, H, 128]
    g: torch.Tensor,        # [B, T, H, G] decay gate before activation
    beta: torch.Tensor,     # [B, T, H] after activation
    A_log: torch.Tensor,    # any shape with H elements
    dt_bias: torch.Tensor,  # [H, G] or [H*G]
    scale: float | None = None,
    initial_state: torch.Tensor | None = None,
    output_final_state: bool = False,
    cu_seqlens: torch.LongTensor | None = None,
    chunk_size: int = 64,
):
    r"""Chunkwise SDA: delta-rule linear attention with a grouped decay gate.

    For one head, with the l2-normalized query ``q_t`` and key ``k_t`` and with
    ``b_t = beta_t``:

        S_t = (I - b_t k_t k_t^T) Diag(E exp(g_t)) S_{t-1} + b_t k_t v_t^T
        g_t = -exp(A_log) * softplus(g_raw_t + dt_bias)     g_t in R^G, g_t <= 0
        o_t = scale * S_t^T q_t

    ``E`` repeats each of the G group decays over its 128 / G contiguous key
    channels.  Every decay exponent the kernels evaluate is at most 0, so no
    decay factor exceeds 1 and nothing overflows at any decay depth.  The op
    therefore needs no lower bound on the decay.

    The op applies the q/k l2 normalization and the softplus gate itself, so
    ``q``, ``k`` and ``g`` are passed raw, and ``A_log`` and ``dt_bias`` receive
    gradients.  ``beta`` is passed after its activation.

    Args:
        q, k: ``[B, T, Hg, 128]``.  ``Hg`` must divide ``H``.  With
            ``Hg < H``, q/k head ``hg`` is read by the ``H // Hg`` consecutive
            heads of ``v``, ``g`` and ``beta`` that start at
            ``hg * (H // Hg)``.
        v: ``[B, T, H, 128]``.  ``q``, ``k`` and ``v`` must have the same dtype,
            and the dtype must not be float32.  The tests cover bfloat16
            only.
        g: ``[B, T, H, G]``, the decay gate before activation.  ``G`` must
            be 1, 2, 4 or 8, the values that the tests cover.
        beta: ``[B, T, H]``, already activated by the caller.  The op applies
            no activation to it and does not check its values.  The dtype of
            ``beta`` is the dtype of ``k`` or float32.
        A_log: any shape with ``H`` elements.
        dt_bias: ``[H, G]`` or ``[H*G]``.
        scale: the factor in ``o_t``.  ``None`` (default) means ``128 ** -0.5``.
        initial_state: ``[N, H, 128, 128]``, or ``None`` (default) to start
            from a zero state.  ``N`` is ``B``, or the number of sequences when
            ``cu_seqlens`` is given.
        output_final_state: whether to return the final state.  Default
            ``False``.
        cu_seqlens: boundaries of the sequences packed into one row, or
            ``None`` (default).  The last paragraph gives its requirements.
        chunk_size: must be 64 (default).

    Returns:
        ``(o, final_state)``.  ``o`` is ``[B, T, H, 128]`` in the dtype of
        ``q``.  ``final_state`` is ``[N, H, 128, 128]`` in float32 when
        ``output_final_state=True``, and ``None`` otherwise.

    Raises:
        ValueError: when ``chunk_size`` is not 64, when ``q``, ``k`` or
            ``v`` is not 4-D, when ``Hg`` does not divide ``H``, when ``q``,
            ``k`` and ``v`` differ in dtype or are
            float32, when ``q`` and ``k`` differ in shape, when the width of
            ``k`` or ``v`` is not 128, when ``g`` is not 4-D or differs from
            ``q`` in batch size or sequence length, when ``G`` is not 1, 2,
            4 or 8, when the dtype of ``beta`` is neither the dtype
            of ``k`` nor float32, or when ``cu_seqlens`` is given with
            ``B != 1`` or fails the layout check described below.

    Calls without ``initial_state`` and with ``output_final_state=False`` run
    through the custom op ``flash_sda::sda_chunk_fwd_save``, which
    torch.compile traces as a single node without a graph break.  Other calls
    run an eager ``torch.autograd.Function``.

    ``cu_seqlens`` packs several sequences into one row.  It needs B == 1 and a
    1-D tensor of at least two cumulative offsets that starts at 0, ends at T
    and is strictly increasing (no empty sequence).  The kernels do not check
    the layout: a token outside every sequence would be returned uninitialized,
    and an empty sequence would overwrite the output of the tokens in front of
    it.  So the op checks it on the host before any kernel runs
    (``flash_sda.utils.check_cu_seqlens``) and raises ``ValueError``.
    """
    return _chunk_sda(q, k, v, g, beta, A_log, dt_bias, scale, initial_state,
                      output_final_state, cu_seqlens, chunk_size, flat_gate_grads=False)


def _chunk_sda(q, k, v, g, beta, A_log, dt_bias, scale, initial_state,
               output_final_state, cu_seqlens, chunk_size, *, flat_gate_grads):
    # The gate scans and the state kernels both use 64-token chunks.
    if chunk_size != 64:
        raise ValueError(f"chunk_size must be 64, got {chunk_size}")
    if q.dim() != 4 or k.dim() != 4 or v.dim() != 4:
        raise ValueError(
            "q, k and v must be 4-D, got shapes "
            f"{tuple(q.shape)}, {tuple(k.shape)} and {tuple(v.shape)}")
    # The kernels map value head h to q/k head h // (H // Hg).
    if v.shape[2] % q.shape[2] != 0:
        raise ValueError(
            f"the number of q/k heads ({q.shape[2]}) must divide the number of "
            f"v heads ({v.shape[2]})")
    # The checks in this function raise ValueError and not AssertionError,
    # so that they also run under ``python -O``.
    if not (q.dtype == k.dtype == v.dtype):
        raise ValueError(
            "q, k and v must have the same dtype, got "
            f"{q.dtype}, {k.dtype} and {v.dtype}")
    if q.dtype == torch.float32:
        raise ValueError(
            "q, k and v must not be float32; the kernels are tested with "
            "bfloat16")
    if q.shape != k.shape:
        raise ValueError(
            "q and k must have the same shape, got "
            f"{tuple(q.shape)} and {tuple(k.shape)}")
    if k.shape[-1] != 128 or v.shape[-1] != 128:
        raise ValueError(
            "the widths of k and v must be 128, got "
            f"{k.shape[-1]} and {v.shape[-1]}")
    if g.dim() != 4:
        raise ValueError(
            f"g must be [B, T, H, G], got shape {tuple(g.shape)}")
    if g.shape[:2] != q.shape[:2]:
        raise ValueError("g and q must have the same batch size and sequence length")
    # The kernel wrappers accept every G that divides 128 up to 64, but the
    # tests run only these values.
    if g.shape[-1] not in (1, 2, 4, 8):
        raise ValueError(f"G must be 1, 2, 4 or 8, got {g.shape[-1]}")
    if beta.dtype not in (k.dtype, torch.float32):
        raise ValueError(
            f"the dtype of beta must be {k.dtype} or {torch.float32}, "
            f"got {beta.dtype}")
    if cu_seqlens is not None:
        if q.shape[0] != 1:
            raise ValueError(
                f"batch size must be 1 when using cu_seqlens, got {q.shape[0]}")
        # Both paths save these offsets for backward. Check the values inside
        # the custom op or autograd function to avoid a torch.compile graph break.
        cu_seqlens = cu_seqlens.contiguous()
    if scale is None:
        scale = k.shape[-1] ** -0.5

    if initial_state is None and not output_final_state:
        o, *_saved = _sda_chunk_fwd_save_op(
            q, k, v, g, beta, A_log, dt_bias, scale, chunk_size, cu_seqlens,
            flat_gate_grads=flat_gate_grads)
        return o, None

    o, final_state = _ChunkSDAFn.apply(
        q, k, v, g, beta, A_log, dt_bias, scale,
        initial_state, output_final_state, cu_seqlens, chunk_size, flat_gate_grads)
    return o, (final_state if output_final_state else None)


def chunk_sda_fla(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,        # [B, T, H, G] grouped raw gate (NOT broadcast)
    beta: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,  # [H*G] grouped (NOT broadcast)
    scale: float | None = None,
    initial_state: torch.Tensor | None = None,
    output_final_state: bool = False,
    use_qk_l2norm_in_kernel: bool = True,
    use_gate_in_kernel: bool = True,
    cu_seqlens: torch.LongTensor | None = None,
    safe_gate: bool = False,
    lower_bound: float | None = None,
    chunk_size: int = 64,
    **kwargs,
):
    """Adapter for call sites written for ``chunk_kda`` in flash-linear-attention.

    The adapter checks the flags listed below and passes the other named
    arguments to ``chunk_sda``.  The docstring of ``chunk_sda`` gives their
    shapes and dtypes.

    - ``g`` (``[B, T, H, G]``) and ``dt_bias`` stay at group resolution and are
      not broadcast to channels.  The gate kernel reads ``A_log`` and
      ``dt_bias`` in logical row-major order, so ``dt_bias`` can have any
      shape with ``H * G`` elements.
    - ``beta`` must already be activated.
    - ``use_qk_l2norm_in_kernel`` and ``use_gate_in_kernel`` must be ``True``
      (default), ``safe_gate`` must be ``False`` (default) and ``lower_bound``
      must be ``None`` (default).  Any other value raises ``ValueError``.
    - Some ``chunk_kda`` options would change the result if the adapter
      ignored them, so they raise ``ValueError``:
      ``use_beta_sigmoid_in_kernel=True`` (``beta`` must already be
      activated), ``return_intermediate_states=True``, a ``cp_context``, and
      ``state_v_first=True`` or its alias ``transpose_state_layout=True``
      together with ``initial_state`` or ``output_final_state=True`` (states
      are ``[N, H, d_k, d_v]``).
    - Other keyword arguments that the signature does not name are collected
      in ``**kwargs`` and ignored.

    Returns ``(o, final_state)`` as ``chunk_sda`` does.
    """
    if kwargs.get("use_beta_sigmoid_in_kernel"):
        raise ValueError(
            "use_beta_sigmoid_in_kernel=True is not supported: pass beta already activated")
    if kwargs.get("return_intermediate_states"):
        raise ValueError("return_intermediate_states=True is not supported")
    if kwargs.get("cp_context") is not None:
        raise ValueError("cp_context is not supported")
    if (kwargs.get("state_v_first") or kwargs.get("transpose_state_layout")) and (
            initial_state is not None or output_final_state):
        raise ValueError(
            "state_v_first=True is not supported: states are [N, H, d_k, d_v]")
    if not (use_qk_l2norm_in_kernel and use_gate_in_kernel):
        raise ValueError(
            "use_qk_l2norm_in_kernel and use_gate_in_kernel must be True: "
            "chunk_sda always applies the q/k l2norm and the softplus gate")
    if safe_gate or lower_bound is not None:
        raise ValueError(
            "safe_gate and lower_bound are not supported "
            f"(got safe_gate={safe_gate}, lower_bound={lower_bound})")
    return _chunk_sda(q, k, v, g, beta, A_log, dt_bias, scale, initial_state,
                      output_final_state, cu_seqlens, chunk_size, flat_gate_grads=True)
