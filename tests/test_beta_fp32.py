# Copyright (c) 2026 Upstage
# Licensed under The MIT License [see LICENSE for details]

"""The op takes beta in fp32 as well as in the operand dtype.

The kernels hold beta in fp32 buffers and fold it in fp32, whichever of the two
dtypes the input tensor has.  So:

* a bf16 beta handed over as fp32 (the same values) must give the same forward
  and gradients bit for bit -- the fp32 input changes nothing but the dtype;
* an fp32 beta whose values bf16 cannot represent (beta = 2 sigmoid(x) near 2,
  where bf16 rounds to 2.0) must reach the kernels unrounded: the output and the
  final state move off the bf16-beta ones;
* computing with the fp32 beta is no less accurate than with its bf16 rounding,
  against the fp32 reference fed the fp32 beta.
"""
import pytest
import torch
import torch.nn.functional as F

import flash_sda
from flash_sda.ops.naive import naive_sda

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(),
                                reason="needs a Blackwell GPU")

B, H, D, G = 1, 4, 128, 8


def operands(T, seed=0, batch=B):
    gen = torch.Generator(device="cuda").manual_seed(seed)

    def mk(*s, dtype=torch.bfloat16):
        return torch.randn(*s, generator=gen, device="cuda", dtype=dtype)
    q, k, v = mk(batch, T, H, D), mk(batch, T, H, D), mk(batch, T, H, D)
    g_raw = mk(batch, T, H, G)
    logit = mk(batch, T, H, dtype=torch.float32) * 3 + 4      # beta spans 0.7 .. 2
    A_log = torch.rand(H, generator=gen, device="cuda", dtype=torch.float32)
    dt_bias = torch.rand(H * G, generator=gen, device="cuda", dtype=torch.float32)
    do = mk(batch, T, H, D)
    return q, k, v, g_raw, logit, A_log, dt_bias, do


def run(q, k, v, g_raw, beta, A_log, dt_bias, do, cu, h0=None, dht=None):
    ins = [t.detach().clone().requires_grad_(True)
           for t in (q, k, v, g_raw, beta, A_log, dt_bias)]
    s0 = None if h0 is None else h0.detach().clone().requires_grad_(True)
    o, ht = flash_sda.chunk_sda(*ins, initial_state=s0, output_final_state=dht is not None,
                                cu_seqlens=cu)
    torch.autograd.backward([o] + ([ht] if dht is not None else []),
                            [do] + ([dht] if dht is not None else []))
    grads = [t.grad for t in ins] + ([s0.grad] if s0 is not None else [])
    return [o.detach()] + ([ht.detach()] if dht is not None else []), grads


# varlen (cu_seqlens with a one-token document) and the dense batch run different kernel
# bodies (pair_solve / pair_grad is_varlen); h0 reaches prepare_h, a final-state cotangent
# reaches fused_bwd's use_dht path.
@pytest.mark.parametrize("dht", [False, True], ids=["no-dht", "dht"])
@pytest.mark.parametrize("h0", [False, True], ids=["no-h0", "h0"])
@pytest.mark.parametrize("varlen", [True, False], ids=["varlen", "dense-B2"])
@pytest.mark.parametrize("cp", ["0", "1"], ids=["no-cp", "intra-card-cp"])
def test_bf16_beta_as_fp32_is_bit_identical(cp, varlen, h0, dht, monkeypatch):
    monkeypatch.setenv("FLASHSDA_CP", cp)
    if varlen:
        T, batch = 4096, 1
        cu = torch.tensor([0, 1000, 1001, 3000, T], dtype=torch.int32, device="cuda")
        n_seq = cu.numel() - 1
    else:
        T, batch, cu = 2048, 2, None
        n_seq = batch
    q, k, v, g_raw, logit, A_log, dt_bias, do = operands(T, batch=batch)
    gen = torch.Generator(device="cuda").manual_seed(7)
    s0 = (0.1 * torch.randn(n_seq, H, D, D, generator=gen, device="cuda")) if h0 else None
    d_ht = torch.randn(n_seq, H, D, D, generator=gen, device="cuda") if dht else None
    beta16 = (2 * torch.sigmoid(logit)).to(torch.bfloat16)
    o16, g16 = run(q, k, v, g_raw, beta16, A_log, dt_bias, do, cu, s0, d_ht)
    o32, g32 = run(q, k, v, g_raw, beta16.float(), A_log, dt_bias, do, cu, s0, d_ht)
    for a, b in zip(o16, o32):
        assert torch.equal(a, b)
    names = ["q", "k", "v", "g", "beta", "A_log", "dt_bias"] + (["h0"] if h0 else [])
    for name, a, b in zip(names, g16, g32):
        if name == "beta":
            # fp32 in, fp32 grad out; rounding it is what the bf16 call returns
            assert b.dtype == torch.float32
            b = b.to(a.dtype)
        assert torch.equal(a, b), f"d{name} differs"


def test_fp32_beta_reaches_the_kernels():
    T = 1024
    q, k, v, g_raw, logit, A_log, dt_bias, do = operands(T, seed=1)
    # logits in [6.3, 10.3]: beta in (1.996, 2) -- bf16 rounds every one to 2.0, fp32 keeps
    # them below 2 (fp32 sigmoid reaches 1.0 only near logit 17)
    logit = 6.3 + 4 * torch.rand(logit.shape, device="cuda",
                                 generator=torch.Generator(device="cuda").manual_seed(2))
    beta32 = 2 * torch.sigmoid(logit)
    beta16 = beta32.to(torch.bfloat16)
    assert (beta16 == 2).all() and (beta32 < 2).all()

    # Both calls share every operand but beta. The fp32 beta must reach the kernels: the output
    # and the fp32 final state move off the bf16-beta ones (a beta rounded to bf16 on the way leaves
    # them bit-identical). How far they move is not asserted: the kernels fold beta in fp32 but store
    # beta*k and beta*v as bf16 operands, and a beta change of this size (< 2^-8) mostly rounds away
    # there -- measured on B200 against the naive fp32 reference (flash_sda.ops.naive), the state error was
    # 2.574e-3 for both betas at T=1024 and 4.582e-3 vs 4.627e-3 at T=4096 with slow decay.
    o32, s32 = flash_sda.chunk_sda(q, k, v, g_raw, beta32, A_log, dt_bias,
                                   output_final_state=True)
    o16, s16 = flash_sda.chunk_sda(q, k, v, g_raw, beta16, A_log, dt_bias,
                                   output_final_state=True)
    assert not torch.equal(s32, s16), "fp32 beta was rounded to bf16 on the way"
    assert not torch.equal(o32, o16), "fp32 beta was rounded to bf16 on the way"


def _rel(a, ref):
    return ((a.float() - ref).norm() / ref.norm()).item()


@pytest.mark.parametrize("logit_mean, logit_std", [(2.0, 3.0), (7.0, 1.0)],
                         ids=["beta-spread", "beta-near-2"])
def test_fp32_beta_is_no_less_accurate_than_its_bf16_rounding(logit_mean, logit_std):
    """Against the fp32 reference fed the fp32 beta, the op's output, final state and every
    per-token gradient are no further off with the fp32 beta than with the same beta rounded
    to bf16.

    dA_log and ddt_bias are left out: each sums every token into 4 / 32 values, and which of
    the two betas lands closer flips with the data -- measured on B200 here, dA_log
    6.55e-3 (fp32) vs 5.08e-3 (bf16) at beta-spread and 3.38e-3 vs 7.93e-3 at beta-near-2,
    ddt_bias 5.49e-3 vs 5.23e-3 and 5.71e-3 vs 7.32e-3 -- so a per-case comparison of them
    measures that noise and not the beta.  Their accuracy is tested in test_op.py."""
    T = 512
    q, k, v, g_raw, _, A_log, dt_bias, do = operands(T, seed=3)
    gen = torch.Generator(device="cuda").manual_seed(4)
    logit = logit_mean + logit_std * torch.randn(B, T, H, generator=gen, device="cuda")
    beta32 = 2 * torch.sigmoid(logit)
    dht = torch.randn(B, H, D, D, generator=gen, device="cuda")
    # dt_bias shifted down so the state is retained across chunks and the erase matters
    dt_bias = dt_bias - 5

    ref_in = [t.detach().clone().float().requires_grad_(True)
              for t in (q, k, v, g_raw, beta32, A_log, dt_bias)]
    rq, rk, rv, rg, rb, ra, rd = ref_in
    g_act = -ra.exp().reshape(H, 1) * F.softplus(rg + rd.reshape(H, G))
    o_ref, s_ref = naive_sda(rq, rk, rv, g_act, rb)
    torch.autograd.backward([o_ref, s_ref], [do.float(), dht])
    want = [o_ref.detach(), s_ref.detach()] + [t.grad for t in ref_in]

    names = ["o", "final_state", "dq", "dk", "dv", "dg", "dbeta", "dA_log", "ddt_bias"]
    per_token = names[:7]
    errors = {}
    for tag, beta in (("fp32", beta32), ("bf16", beta32.to(torch.bfloat16))):
        outs, grads = run(q, k, v, g_raw, beta, A_log, dt_bias, do, None, None, dht)
        errors[tag] = [_rel(a, w) for a, w in zip(outs + grads, want)]
    for name, e32, e16 in zip(names, errors["fp32"], errors["bf16"]):
        print(f"{name}: fp32 beta {e32:.3e}  bf16 beta {e16:.3e}")
    for name, e32, e16 in zip(names, errors["fp32"], errors["bf16"]):
        if name in per_token:
            assert e32 <= e16, f"{name}: fp32 beta {e32:.3e} > bf16 beta {e16:.3e}"
