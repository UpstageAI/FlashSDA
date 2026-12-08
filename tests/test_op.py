# Copyright (c) 2026 Upstage
# Licensed under The MIT License [see LICENSE for details]

"""chunk_sda against the fp32 recurrent reference.

The op owns l2norm and the softplus gate, so the reference is fed the same
activated gate the kernels compute rather than the raw one.
"""

import pytest
import torch
import torch.nn.functional as F

from _parity_metrics import emit

from flash_sda import chunk_sda
from flash_sda.ops.naive import naive_sda

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(),
                                reason="needs a Blackwell GPU")


def make(B, T, H, D, G, seed=0, dev="cuda", output_grad=False):
    """The operands, from one seeded generator, plus ``do`` on request.

    ``output_grad`` appends ``do``, the incoming output gradient that the
    backward test differences against.  ``do`` is drawn from the same generator
    after every operand.  A separate generator with the same seed would
    reproduce ``q``, because ``q`` is the first draw of this stream and has the
    same shape and dtype as ``do``.  A backward that read ``q`` in place of
    ``do`` would then pass the test.  ``test_backward_matches_reference``
    asserts that ``do`` differs from every operand of its shape.
    """
    gen = torch.Generator(device=dev).manual_seed(seed)
    def mk(*s, dtype=torch.bfloat16):
        return torch.randn(*s, generator=gen, device=dev, dtype=dtype)
    q, k, v = mk(B, T, H, D), mk(B, T, H, D), mk(B, T, H, D)
    g_raw = mk(B, T, H, G)
    beta = torch.rand(B, T, H, generator=gen, device=dev, dtype=torch.bfloat16)
    A_log = torch.rand(H, generator=gen, device=dev, dtype=torch.float32)
    dt_bias = torch.rand(H * G, generator=gen, device=dev, dtype=torch.float32)
    operands = (q, k, v, g_raw, beta, A_log, dt_bias)
    if not output_grad:
        return operands
    return operands + (mk(B, T, H, D),)


def activated_gate(g_raw, A_log, dt_bias, H, G):
    """What the op computes internally: g = -exp(A_log) * softplus(g + bias)."""
    bias = dt_bias.reshape(H, G)
    return (-A_log.exp().reshape(H, 1)
            * F.softplus(g_raw.float() + bias)).float()


@pytest.mark.parametrize("G", [1, 4, 8])
@pytest.mark.parametrize("B,T", [(2, 256), (1, 512)])
def test_forward_matches_reference(B, T, G):
    H, D = 4, 128
    q, k, v, g_raw, beta, A_log, dt_bias = make(B, T, H, D, G)
    o, _ = chunk_sda(q, k, v, g_raw, beta, A_log, dt_bias)

    g_act = activated_gate(g_raw, A_log, dt_bias, H, G)
    ref, _ = naive_sda(q, k, v, g_act, beta)
    assert (o.float() - ref).abs().max() < 2e-2


def test_varlen_matches_per_document_runs():
    B, T, H, D, G = 1, 1024, 4, 128, 8
    q, k, v, g_raw, beta, A_log, dt_bias = make(B, T, H, D, G)
    cu = torch.tensor([0, 192, 640, T], dtype=torch.int32, device="cuda")
    o, _ = chunk_sda(q, k, v, g_raw, beta, A_log, dt_bias, cu_seqlens=cu)

    g_act = activated_gate(g_raw, A_log, dt_bias, H, G)
    ref, _ = naive_sda(q, k, v, g_act, beta, cu_seqlens=cu)
    assert (o.float() - ref).abs().max() < 2e-2


@pytest.mark.parametrize("cu_dtype", [torch.int32, torch.int64],
                         ids=["int32", "int64"])
def test_varlen_ragged_with_scale_matches_reference(cu_dtype):
    """Three sequences whose lengths are not multiples of the chunk size, a
    scale other than the default DK ** -0.5, and both integer widths of
    cu_seqlens.  The kernels are specialized on the dtype of cu_seqlens, and
    scale is baked into them, so each case builds its own kernels."""
    B, T, H, D, G = 1, 3000, 4, 128, 8
    scale = 0.3
    q, k, v, g_raw, beta, A_log, dt_bias = make(B, T, H, D, G)
    cu = torch.tensor([0, 700, 2100, T], dtype=cu_dtype, device="cuda")
    o, _ = chunk_sda(q, k, v, g_raw, beta, A_log, dt_bias, scale=scale,
                     cu_seqlens=cu)

    g_act = activated_gate(g_raw, A_log, dt_bias, H, G)
    # The reference takes scale itself (o_t = scale * S_t^T q_t), which is
    # where the kernels apply it too: on the query side of the output.
    ref, _ = naive_sda(q, k, v, g_act, beta, scale=scale, cu_seqlens=cu)
    delta = o.float() - ref
    err = delta.abs().max()
    l2 = delta.norm() / ref.norm().clamp_min(1e-30)
    tag = "int64" if cu_dtype == torch.int64 else "int32"
    emit(f"  varlen ragged scale={scale} cu={tag}: max_abs={err.item():.6e} "
         f"relative_l2={l2.item():.6e} ref_abs_max={ref.abs().max().item():.6e}")
    assert err < 2e-2


@pytest.mark.parametrize("retain_state", [False, True],
                         ids=["fast-decay", "retained-state"])
def test_backward_matches_reference(retain_state):
    B, T, H, D, G = 1, 256, 4, 128, 8
    # `do` must be deterministic and independent of the operands.  `make`
    # draws it from the operands' generator after them, and the assertion
    # below checks that it differs from every operand of its shape.
    *args, do = make(B, T, H, D, G, output_grad=True)
    if retain_state:
        # The original positive bias strongly forgets across a 64-token chunk,
        # suppressing the seam term. Shift only dt_bias to [-5, -4] so this
        # SAME recurrence test also checks gradients with retained state. Keep
        # every RNG draw, including the independent output cotangent, unchanged.
        args[-1] = args[-1] - 5
    for name, operand in zip(["q", "k", "v", "g", "beta"], args):
        assert operand.shape != do.shape or not torch.equal(operand, do), (
            f"the output gradient is bit-identical to {name}: a backward that "
            f"differenced against {name} instead of do would pass this test")

    kern = [a.detach().clone().requires_grad_(True) for a in args]
    o, _ = chunk_sda(*kern)
    o.backward(do)

    ref_in = [a.detach().clone().requires_grad_(True) for a in args]
    q, k, v, g_raw, beta, A_log, dt_bias = ref_in
    g_act = activated_gate(g_raw, A_log, dt_bias, H, G)
    ref, _ = naive_sda(q, k, v, g_act, beta)
    ref.backward(do.float())

    # Log the decay-only retention across whole chunks, not the full state
    # transition (which also includes the beta/k update).
    retention = g_act.detach().double().reshape(B, T // 64, 64, H, G).sum(2).exp()
    tag = "retained-state" if retain_state else "fast-decay"
    emit(f"  backward {tag}: chunk_decay_retention="
         f"[{retention.min().item():.6e}, {retention.max().item():.6e}]")
    errors = {}
    for name, a, b in zip(["q", "k", "v", "g", "beta", "A_log", "dt_bias"],
                          kern, ref_in):
        scale = b.grad.abs().max().clamp_min(1e-6)
        delta = a.grad.float() - b.grad.float()
        err = delta.abs().max() / scale
        errors[name] = err
        l2 = delta.norm() / b.grad.float().norm().clamp_min(1e-30)
        emit(f"  backward {tag} {name}: max_abs_scaled={err.item():.6e} "
             f"relative_l2={l2.item():.6e}")
    for name, err in errors.items():
        assert err < 2e-2, f"{name} grad relative error {err:.3e}"


def test_final_state_roundtrip():
    """Running T in one shot must equal running two halves and carrying the
    state, which is the property that segmentation relies on."""
    B, T, H, D, G = 1, 512, 4, 128, 8
    q, k, v, g_raw, beta, A_log, dt_bias = make(B, T, H, D, G)
    full, _ = chunk_sda(q, k, v, g_raw, beta, A_log, dt_bias)

    half = T // 2
    o1, s1 = chunk_sda(q[:, :half], k[:, :half], v[:, :half], g_raw[:, :half],
                       beta[:, :half], A_log, dt_bias, output_final_state=True)
    o2, _ = chunk_sda(q[:, half:], k[:, half:], v[:, half:], g_raw[:, half:],
                      beta[:, half:], A_log, dt_bias, initial_state=s1)
    split = torch.cat([o1, o2], dim=1)
    assert (full.float() - split.float()).abs().max() < 2e-2
