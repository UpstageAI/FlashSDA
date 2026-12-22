# Copyright (c) 2026 Upstage
# Licensed under The MIT License [see LICENSE for details]

"""Intra-card context parallelism must be invisible in the numbers.

Segmenting a sequence changes the launch grid, not the recurrence, so the same
inputs have to give the same outputs with FLASHSDA_CP=0 and =1.  The tests
assert on LAST_CP_INFO too: without it a run where segmentation silently
declined to fire would pass while testing nothing.
"""

import os

import pytest
import torch

from flash_sda import chunk_sda
from flash_sda.ops import _ccs, cp_context
from flash_sda.ops import fused_sda_h, pair_solve_sda
from flash_sda.utils import l2norm_fwd

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(),
                                reason="needs a Blackwell GPU")


def make(B, T, H, D, G, decay_scale, seed=0, dev="cuda"):
    """decay_scale shrinks dt_bias, which shrinks softplus and so the decay per
    token.  Small values keep state alive across a whole segment, which is what
    makes the boundary scan load-bearing instead of a no-op on zeros."""
    gen = torch.Generator(device=dev).manual_seed(seed)
    def mk(*s):
        return torch.randn(*s, generator=gen, device=dev, dtype=torch.bfloat16)
    q, k, v = mk(B, T, H, D), mk(B, T, H, D), mk(B, T, H, D)
    g_raw = mk(B, T, H, G)
    beta = torch.rand(B, T, H, generator=gen, device=dev, dtype=torch.bfloat16)
    A_log = torch.rand(H, generator=gen, device=dev, dtype=torch.float32)
    dt_bias = (torch.rand(H * G, generator=gen, device=dev,
                          dtype=torch.float32) * decay_scale)
    return q, k, v, g_raw, beta, A_log, dt_bias


def run(args, mode):
    prev = os.environ.get("FLASHSDA_CP")
    os.environ["FLASHSDA_CP"] = mode
    try:
        o, _ = chunk_sda(*args)
        return o, dict(cp_context.LAST_CP_INFO)
    finally:
        if prev is None:
            os.environ.pop("FLASHSDA_CP", None)
        else:
            os.environ["FLASHSDA_CP"] = prev


@pytest.mark.parametrize("decay_scale", [1.0, 0.01])
def test_cp_matches_sequential(decay_scale):
    args = make(1, 32768, 4, 128, 8, decay_scale)

    off, off_info = run(args, "0")
    on, on_info = run(args, "1")

    assert not off_info["used"]
    assert on_info["used"] and on_info["cp_batch"] > 1, \
        "segmentation did not fire, the comparison would be vacuous"
    assert (off.float() - on.float()).abs().max() < 2e-2


def test_cp_declines_when_batch_already_fills_the_grid():
    """B>1 has batch parallelism already; segmenting on top only adds passes."""
    args = make(4, 8192, 4, 128, 8, 1.0)
    _, info = run(args, "auto")
    assert not info["used"]


def test_cp_off_by_env():
    args = make(1, 32768, 4, 128, 8, 1.0)
    _, info = run(args, "0")
    assert not info["used"]


@pytest.mark.parametrize("state_v_first", [False, True])
@pytest.mark.parametrize(
    "cu_seqlens_values",
    ([0, 64, 128, 192], [0, 100, 192], [0, 320]),
    ids=("single-chunk", "ragged-tail", "five-chunk"),
)
def test_register_identity_matches_materialized_eye(
    state_v_first, cu_seqlens_values,
):
    B, T, H, D, G = 1, cu_seqlens_values[-1], 4, 128, 8
    gen = torch.Generator(device="cuda").manual_seed(1234)
    q = torch.randn(B, T, H, D, generator=gen, device="cuda",
                    dtype=torch.bfloat16)
    k = torch.randn(B, T, H, D, generator=gen, device="cuda",
                    dtype=torch.bfloat16)
    v = torch.randn(B, T, H, D, generator=gen, device="cuda",
                    dtype=torch.bfloat16)
    beta = torch.full((B, T, H), 0.5, device="cuda",
                      dtype=torch.bfloat16)
    cu_seqlens = torch.tensor(cu_seqlens_values, device="cuda",
                               dtype=torch.int32)

    qn, _ = l2norm_fwd(q)
    kn, _ = l2norm_fwd(k)
    decay = torch.full((B, T, H, G), -1e-4, device="cuda",
                       dtype=torch.float32)
    gc = _ccs(decay, chunk_size=64, cu_seqlens=cu_seqlens)
    pair_a, _ = pair_solve_sda(
        qn, kn, beta, gc, chunk_size=64, cu_seqlens=cu_seqlens,
    )

    zero_v = torch.zeros_like(v)
    eye = (torch.eye(D, device="cuda", dtype=torch.float32)
           .expand(cu_seqlens.numel() - 1, H, D, D).contiguous())
    common = dict(
        k=kn, a=pair_a, g=gc, beta=beta,
        output_final_state=True, output_h=False, chunk_size=64,
        cu_seqlens=cu_seqlens, state_v_first=state_v_first,
    )
    _, reference = fused_sda_h(
        v=zero_v, initial_state=eye, **common,
    )
    _, materialized_live_source = fused_sda_h(
        v=v, initial_state=eye, **common,
    )
    # The zero-v arm isolates register identity initialization.  If it passes
    # while the live-v arm fails, source suppression is the likely regression.
    _, register_zero = fused_sda_h(
        v=zero_v, initial_state=None, transition_operator=True, **common,
    )
    _, register_live_v = fused_sda_h(
        v=v, initial_state=None, transition_operator=True, **common,
    )

    assert torch.isfinite(reference).all()
    assert reference.abs().max().item() > 0.1
    assert (reference - eye).abs().max().item() > 1e-3
    assert (materialized_live_source - reference).abs().max().item() > 1e-3
    # The register arm is what feeds the scan.  Hold it and the materialized
    # arm to an fp64 token recurrence,
    # S_t = (I - beta kn kn^T) exp(-1e-4) S_{t-1}.
    assert torch.equal(register_live_v, register_zero)
    eye64 = torch.eye(D, dtype=torch.float64, device="cuda")
    step = torch.exp(torch.tensor(-1e-4, dtype=torch.float64, device="cuda"))
    exact = torch.empty_like(reference, dtype=torch.float64)
    for d in range(cu_seqlens.numel() - 1):
        for h in range(H):
            M = eye64.clone()
            for t in range(cu_seqlens_values[d], cu_seqlens_values[d + 1]):
                kk = kn[0, t, h].double()
                M = (eye64 - 0.5 * torch.outer(kk, kk)) @ M * step
            exact[d, h] = M.T if state_v_first else M
    assert (register_zero.double() - exact).abs().max().item() <= 1e-3
    assert (reference.double() - exact).abs().max().item() <= 2e-3


# --- backward ------------------------------------------------------------


def run_bwd(args, mode, dht=False):
    """Gradients of every operand, plus whether the backward actually segmented.

    Seeded `do` rather than `o.sum()`: a sum weights every position equally and
    would hide a gradient that is right on average and wrong per token."""
    prev = os.environ.get("FLASHSDA_CP")
    os.environ["FLASHSDA_CP"] = mode
    try:
        ins = [a.detach().clone().requires_grad_(True) for a in args]
        h0 = None
        if dht:
            B, _, H, D = ins[0].shape
            h0 = torch.zeros(B, H, D, D, device=ins[0].device,
                             dtype=torch.float32, requires_grad=True)
        o, ht = chunk_sda(*ins, initial_state=h0,
                          output_final_state=dht)
        gen = torch.Generator(device=o.device).manual_seed(7)
        loss = (o.float() * torch.randn(o.shape, generator=gen,
                                        device=o.device)).sum()
        if dht:
            loss = loss + (ht.float() * torch.randn(
                ht.shape, generator=gen, device=ht.device)).sum()
        loss.backward()
        grads = [a.grad for a in ins] + ([h0.grad] if dht else [])
        return grads, dict(cp_context.LAST_CP_BWD_INFO)
    finally:
        if prev is None:
            os.environ.pop("FLASHSDA_CP", None)
        else:
            os.environ["FLASHSDA_CP"] = prev


def rel(x, y):
    d = (x.float() - y.float()).abs().max()
    return (d / y.float().abs().max().clamp_min(1e-6)).item()


@pytest.mark.parametrize("decay_scale", [1.0, 0.01])
def test_cp_backward_matches_sequential(decay_scale):
    """The gradient carries its own state backwards, so it needs its own scan.

    decay_scale=0.01 is the case that matters: at heavy decay a segment forgets
    what enters it and the scan could be wrong without the numbers moving."""
    args = make(1, 32768, 4, 128, 8, decay_scale)

    off, off_info = run_bwd(args, "0")
    on, on_info = run_bwd(args, "1")

    assert not off_info["used"]
    assert on_info["used"] and on_info["cp_batch"] > 1, \
        "backward did not segment, the comparison would be vacuous"
    names = ["q", "k", "v", "g_raw", "beta", "A_log", "dt_bias"]
    for name, a, b in zip(names, off, on):
        assert rel(b, a) < 2e-2, f"{name} grad {rel(b, a):.3e}"


def test_batched_backward_preserves_fp32_state_gradient(monkeypatch):
    # With no decay or writes, the terminal gradient must pass through
    # unchanged. Rounding at an extra segment boundary loses the low bit.
    monkeypatch.setenv("FLASHSDA_CP", "1")
    q, k, v, g, beta, a, bias = make(2, 4096, 4, 128, 8, 1.0)
    h0 = torch.zeros(2, 4, 128, 128, device=q.device, requires_grad=True)
    o, ht = chunk_sda(q, k, v, g.fill_(-200), beta.zero_(), a, bias,
                      initial_state=h0, output_final_state=True)
    dht = torch.full_like(ht, 1 + 2**-10)
    dh0, = torch.autograd.grad((o, ht), h0, (torch.zeros_like(o), dht))
    assert torch.equal(dh0, dht)


def test_cp_backward_carries_the_state_gradient():
    """With initial_state and dht live, dh0 has to travel the whole sequence.

    Without the reverse boundary scan every segment would see dht=0 and dh0
    would come out of the last segment only."""
    args = make(1, 32768, 4, 128, 8, 0.01)

    off, off_info = run_bwd(args, "0", dht=True)
    on, on_info = run_bwd(args, "1", dht=True)

    assert not off_info["used"] and on_info["used"]
    assert rel(on[-1], off[-1]) < 2e-2, f"dh0 {rel(on[-1], off[-1]):.3e}"
    assert off[-1].abs().max() > 0, "dh0 is zero, the test proves nothing"
