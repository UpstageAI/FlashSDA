# Copyright (c) 2026 Upstage
# Licensed under The MIT License [see LICENSE for details]

"""The paths into the op: the state path, the adapter under torch.compile, GQA
gradients, and the public names.
"""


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
