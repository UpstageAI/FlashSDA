# Copyright (c) 2026 Upstage
# Licensed under The MIT License [see LICENSE for details]

"""Parity check: flash_sda ShortConvolution vs fla ShortConvolution.

fla is the reference because ``ShortConvolution`` keeps fla's parameter names
and shapes, so state dicts must interchange.

Covers y / dx / dw (/db) on: fixed-length batch, packed varlen with mixed doc
lengths (incl. docs shorter than the kernel width), silu on/off, bias on/off.
The last two tests run under pytest only and do not need fla.  They check
that ``causal_conv1d`` returns what the module returns for each activation
that the two accept, and that it addresses rows past a flat offset of 2^31.

    pytest -q tests/test_short_conv.py
    python tests/test_short_conv.py
"""

import os

os.environ.setdefault("FLA_DISABLE_BACKEND_DISPATCH", "1")

import pytest
import torch

try:
    from fla.modules import ShortConvolution as FlaConv
except ImportError:
    FlaConv = None

requires_fla = pytest.mark.skipif(FlaConv is None, reason="needs fla")
requires_cuda = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="needs CUDA"
)


def cos(a, b):
    a, b = a.float().flatten(), b.float().flatten()
    return torch.nn.functional.cosine_similarity(a, b, dim=0).item()


def run_case(name, B, T, D, W, cu, act, bias, dtype=torch.bfloat16):
    from flash_sda.modules import ShortConvolution as SdaConv

    torch.manual_seed(0)
    dev = "cuda"
    fla_c = FlaConv(D, W, bias=bias, activation=act).to(dev, dtype)
    sda_c = SdaConv(D, W, bias=bias, activation=act).to(dev, dtype)
    sda_c.load_state_dict(fla_c.state_dict())

    x = (torch.randn(B, T, D, device=dev, dtype=dtype)).requires_grad_(True)
    x2 = x.detach().clone().requires_grad_(True)
    dy = torch.randn(B, T, D, device=dev, dtype=dtype)

    y_f, _ = fla_c(x=x, cache=None, output_final_state=False, cu_seqlens=cu)
    y_s, _ = sda_c(x=x2, cache=None, output_final_state=False, cu_seqlens=cu)
    y_f.backward(dy)
    y_s.backward(dy)

    rows = [
        ("y", y_f, y_s), ("dx", x.grad, x2.grad),
        ("dw", fla_c.weight.grad, sda_c.weight.grad),
    ]
    if bias:
        rows.append(("db", fla_c.bias.grad, sda_c.bias.grad))
    ok = True
    msgs = []
    for label, a, b in rows:
        c = cos(a, b)
        err = (a.float() - b.float()).abs().max().item()
        ref = a.float().abs().max().item()
        good = c > 0.9999 and err <= max(3e-2 * max(ref, 1.0), 1e-2)
        ok &= good
        msgs.append(f"{label}: cos={c:.6f} maxerr={err:.2e} (ref {ref:.2e})"
                    + ("" if good else "  <-- FAIL"))
    print(f"[{name}] {'OK' if ok else 'FAIL'}")
    for m in msgs:
        print("   " + m)
    return ok


MIXED_LENS = [
    3, 61, 1, 128, 64, 2, 300, 63, 500,
    2048 - 3 - 61 - 1 - 128 - 64 - 2 - 300 - 63 - 500,
]

CASES = [
    ("fixed B4 T512", 4, 512, 256, 4, None, "silu", False),
    ("varlen mixed (docs<W)", 1, 2048, 256, 4, MIXED_LENS, "silu", False),
    ("varlen + bias", 1, 2048, 256, 4, MIXED_LENS, "silu", True),
    ("varlen no-act", 1, 2048, 256, 4, MIXED_LENS, None, False),
    ("packed 48x2048 D3072", 1, 98304, 3072, 4, [2048] * 48,
     "silu", False),
]


def boundaries(lengths):
    if lengths is None:
        return None
    return torch.tensor(
        [0] + list(torch.tensor(lengths).cumsum(0)),
        dtype=torch.int32,
        device="cuda",
    )


@requires_fla
@requires_cuda
@pytest.mark.parametrize(
    "name,B,T,D,W,lengths,act,bias", CASES,
    ids=[case[0] for case in CASES],
)
def test_short_convolution_matches_fla(name, B, T, D, W, lengths, act, bias):
    assert run_case(name, B, T, D, W, boundaries(lengths), act, bias), name


@requires_cuda
@pytest.mark.parametrize("act", [None, "silu", "swish"])
def test_causal_conv1d_matches_the_module(act):
    """``causal_conv1d`` accepts the same three activations as the module and
    returns what the module returns for the same weights."""
    from flash_sda import ShortConvolution, causal_conv1d

    torch.manual_seed(0)
    conv = ShortConvolution(64, 4, bias=True, activation=act).to(
        "cuda", torch.bfloat16)
    x = torch.randn(2, 96, 64, device="cuda", dtype=torch.bfloat16)
    y_module, _ = conv(x)
    y = causal_conv1d(x, conv.weight, conv.bias, activation=act)
    assert torch.equal(y, y_module)

    y_none = causal_conv1d(x, conv.weight, conv.bias, activation=None)
    y_silu = causal_conv1d(x, conv.weight, conv.bias, activation="silu")
    assert not torch.equal(y_none, y_silu), "the activation had no effect"
    if act == "swish":
        assert torch.equal(y, y_silu), "swish must be the same function as silu"


@requires_cuda
def test_causal_conv1d_index_past_2_31():
    """T * D past 2^31: the kernels for kernel size 4 must address their rows
    with int64 offsets.  The last rows must equal the same rows computed on
    their own."""
    if torch.cuda.mem_get_info()[0] < 40 * 2**30:
        pytest.skip("needs ~40 GiB of free GPU memory")
    from flash_sda import causal_conv1d

    torch.manual_seed(0)
    # 2.15e9 elements.  T and n are multiples of every row block of the
    # kernels, so the tail rows sit at the same place in their block in both
    # runs.
    T, D, n = 700_416, 3072, 1024
    bf = torch.bfloat16
    x = torch.randn(1, T, D, device="cuda", dtype=bf).requires_grad_()
    w = torch.randn(D, 4, device="cuda", dtype=bf)
    dy = torch.randn(1, T, D, device="cuda", dtype=bf)
    y = causal_conv1d(x, w)
    y.backward(dy)

    xs = x.detach()[:, T - n:].clone().requires_grad_()
    ys = causal_conv1d(xs, w)
    ys.backward(dy[:, T - n:].contiguous())
    # the first three rows of the slice lack the taps in front of it
    assert torch.equal(y[:, T - n + 3:], ys[:, 3:])
    assert torch.equal(x.grad[:, T - n + 3:], xs.grad[:, 3:])


def main():
    if FlaConv is None:
        print("SKIP: fla is not installed")
        return 0
    if not torch.cuda.is_available():
        print("SKIP: CUDA is not available")
        return 0

    all_ok = all([
        run_case(name, B, T, D, W, boundaries(lengths), act, bias)
        for name, B, T, D, W, lengths, act, bias in CASES
    ])
    print("\nALL", "OK" if all_ok else "FAIL")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
