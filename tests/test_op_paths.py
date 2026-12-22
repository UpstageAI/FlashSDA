# Copyright (c) 2026 Upstage
# Licensed under The MIT License [see LICENSE for details]

"""The paths into the op: the state path, the adapter under torch.compile, GQA
gradients, and the public names.
"""


import pytest
import torch

import flash_sda
import flash_sda.ops as ops
from flash_sda import chunk_sda, chunk_sda_fla

DEV = "cuda"
BF = torch.bfloat16
D = 128


def make(B, T, H, G, seed=0, Hg=None, beta=None):
    Hg = H if Hg is None else Hg
    gen = torch.Generator(device=DEV).manual_seed(seed)
    r = lambda *s, dt=BF: torch.randn(*s, generator=gen, device=DEV, dtype=dt)
    q, k, v = r(B, T, Hg, D), r(B, T, Hg, D), r(B, T, H, D)
    g = r(B, T, H, G)
    b = (2 * torch.sigmoid(r(B, T, H, dt=torch.float32))).to(BF) if beta is None \
        else torch.full((B, T, H), beta, device=DEV, dtype=BF)
    A_log = torch.full((H,), -2.0, device=DEV)
    dt_bias = torch.zeros(H * G, device=DEV)
    do = r(B, T, H, D)
    return [q, k, v, g, b], A_log, dt_bias, do


def grads(fn, leaves, A_log, dt_bias, do, **kw):
    leaves = [t.detach().clone().requires_grad_() for t in leaves]
    o, _ = fn(*leaves, A_log, dt_bias, **kw)
    o.backward(do)
    return o.detach(), [t.grad for t in leaves]


@pytest.mark.parametrize("fn,stateful", [
    (chunk_sda, False), (chunk_sda, True), (chunk_sda_fla, False),
])
def test_strided_gate_parameters_match_logical_values(fn, stateful):
    # Include a nonzero storage offset, stride zero, and a head layout that
    # cannot be flattened with view(). Use a partial second chunk.
    leaves, _, _, do = make(2, 65, 4, 8, seed=7)
    for x in leaves:
        x.requires_grad_()
    a = torch.linspace(-3, 0, 8, device=DEV)
    bias = torch.linspace(-2, 1, 32, device=DEV).view(8, 4).t()

    def run(log, bias):
        inputs = (*leaves, log.requires_grad_(), bias.requires_grad_())
        o, _ = fn(*inputs, output_final_state=stateful)
        return o, torch.autograd.grad(o, inputs, do)

    for log in (a[1::2], a[:1].expand(4), a[:4].view(2, 2).t()):
        expected, expected_grads = run(log.contiguous(), bias.contiguous())
        actual, actual_grads = run(log, bias)
        assert torch.equal(actual, expected)
        for got, want in zip(actual_grads, expected_grads):
            torch.testing.assert_close(got, want, rtol=1e-5, atol=1e-5)


def test_stateful_gate_reads_negative_views():
    # The imaginary part of a conjugate view has the opposite sign in storage.
    leaves, a, bias, do = make(1, 65, 4, 8, seed=13)
    bias = torch.linspace(-1, 1, bias.numel(), device=DEV)
    log_view = torch.complex(torch.zeros_like(a), -a).conj().imag
    bias_view = torch.complex(torch.zeros_like(bias), -bias).conj().imag
    expected, ref_grads = grads(chunk_sda, leaves, a, bias, do, output_final_state=True)
    actual, got_grads = grads(chunk_sda, leaves, log_view, bias_view, do,
                              output_final_state=True)
    assert torch.equal(actual, expected)
    for got, want in zip(got_grads, ref_grads, strict=True):
        assert torch.equal(got, want)


@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("final", [False, True])
def test_strided_cu_seqlens_matches_contiguous(dtype, final):
    # One single-token document and one that crosses a chunk boundary.
    offsets = torch.tensor([-1, 0, -1, 1, -1, 66], device=DEV, dtype=dtype)[1::2]
    leaves, a, bias, do = make(1, 66, 4, 8, seed=11)
    inputs = [t.requires_grad_() for t in (*leaves, a, bias)]

    def run(cu):
        o, ht = chunk_sda(*inputs, cu_seqlens=cu, output_final_state=final)
        outputs = (o, ht) if final else (o,)
        grads = (do, torch.ones_like(ht)) if final else (do,)
        return outputs + torch.autograd.grad(outputs, inputs, grads)

    expected = run(offsets.contiguous())
    actual = run(offsets)
    for got, want in zip(actual, expected, strict=True):
        assert torch.equal(got, want)


@pytest.mark.parametrize("final", [False, True])
def test_strided_cu_seqlens_rejects_empty_document(final):
    offsets = torch.tensor([0, 1, 32, 33, 32, 34, 64], device=DEV)[::2]
    leaves, a, bias, _ = make(1, 64, 4, 8)
    with pytest.raises(ValueError, match="repeats 32"):
        chunk_sda(*leaves, a, bias, cu_seqlens=offsets, output_final_state=final)


def test_state_path_differentiates_beta():
    """initial_state / output_final_state run the eager autograd.Function; beta
    must get its gradient on that path too."""
    leaves, A_log, dt_bias, do = make(1, 512, 4, 4, seed=2, beta=2.0)
    h0 = torch.zeros(1, 4, D, D, device=DEV)
    leaves = [t.detach().clone().requires_grad_() for t in leaves]
    o, ht = chunk_sda(*leaves, A_log, dt_bias, initial_state=h0,
                      output_final_state=True)
    (o.float() * do.float()).sum().add(ht.sum() * 1e-3).backward()
    assert torch.count_nonzero(leaves[4].grad).item() > 0


def test_compiled_adapter_matches_eager():
    """Under torch.compile, chunk_sda_fla runs the custom op: the compiled call
    must match the eager one."""
    torch._dynamo.reset()
    leaves, A_log, dt_bias, do = make(2, 1024, 4, 4, seed=3, beta=2.0)
    fn = torch.compile(chunk_sda_fla, fullgraph=True)
    o_c, g_c = grads(fn, leaves, A_log, dt_bias, do)
    o_e, g_e = grads(chunk_sda_fla, leaves, A_log, dt_bias, do)
    assert torch.count_nonzero(g_c[4]).item() > 0
    assert torch.equal(o_c, o_e)
    for a, b in zip(g_c, g_e):
        torch.testing.assert_close(a.float(), b.float(), rtol=2e-2, atol=2e-2)


def test_compiled_adapter_matches_eager_with_gqa():
    """GQA (Hg < H) through torch.compile: the shape function the custom op
    registers for tracing has to give the q/k norms Hg heads, and the backward
    has to return the q/k gradients with Hg heads.  The compiled call must match
    the eager one."""
    torch._dynamo.reset()
    H, Hg = 4, 2
    leaves, A_log, dt_bias, do = make(1, 4096, H, 8, seed=6, Hg=Hg)
    fn = torch.compile(chunk_sda_fla, fullgraph=True)
    o_c, g_c = grads(fn, leaves, A_log, dt_bias, do)
    o_e, g_e = grads(chunk_sda_fla, leaves, A_log, dt_bias, do)
    assert torch.count_nonzero(g_c[0]).item() > 0
    assert torch.count_nonzero(g_c[1]).item() > 0
    assert torch.equal(o_c, o_e)
    for a, b in zip(g_c, g_e):
        torch.testing.assert_close(a.float(), b.float(), rtol=2e-2, atol=2e-2)


def test_gqa_gradients_sum_onto_their_head():
    """With GQA (Hg < H) each q/k head's gradient is the sum over the beta heads
    that read it: it must match running the same heads repeated to H and
    summing their gradients."""
    H, Hg = 8, 4
    leaves, A_log, dt_bias, do = make(1, 1024, H, 8, seed=5, Hg=Hg)
    _, gq = grads(chunk_sda, leaves, A_log, dt_bias, do)
    rep = [t.repeat_interleave(H // Hg, dim=2) for t in leaves[:2]] + leaves[2:]
    _, gr = grads(chunk_sda, rep, A_log, dt_bias, do)
    for got, full in zip(gq[:2], gr[:2]):
        assert got.shape == leaves[0].shape
        want = full.float().view(1, 1024, Hg, H // Hg, D).sum(3)
        rel = (got.float() - want).norm() / want.norm()
        assert rel.item() < 1e-2, rel.item()
    for a, b in zip(gq[2:], gr[2:]):
        torch.testing.assert_close(a.float(), b.float(), rtol=2e-2, atol=2e-2)


def test_public_names_are_the_op():
    assert flash_sda.chunk_sda is ops.chunk_sda
    assert flash_sda.chunk_sda_fla is ops.chunk_sda_fla
