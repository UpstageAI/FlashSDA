# Copyright (c) 2026 Upstage
# Licensed under The MIT License [see LICENSE for details]

"""KDA (FLA) and FlashSDA runtime at the shapes of the README table.

The script times the chunkwise KDA kernel of flash-linear-attention and
``chunk_sda`` in one process: random inputs, the median of
``triton.testing.do_bench(warmup=25, rep=100)``, forward under
``torch.inference_mode()``, and forward+backward as one call followed by
``torch.autograd.grad`` with respect to all inputs.

flash-linear-attention logs, once per process, each backend other than its
built-in Triton implementation that it selects or rejects for an operation.  It
logs nothing when it falls back to the Triton implementation.  The script
stores these lines in ``fla_dispatch`` of the record (operator and shape)
during which they first appeared.

It needs flash-linear-attention, which FlashSDA does not depend on.  The README
table used the PyPI release of version 0.5.1.

    pip install flash-linear-attention==0.5.1
    python benchmark/bench_vs_fla.py --out results.jsonl
    FLA_TILELANG=0 python benchmark/bench_vs_fla.py --out results.jsonl --tag triton
"""

import argparse
import importlib.metadata as md
import json
import logging
import os
import time

import torch
import triton

H, D = 24, 128


class _Capture(logging.Handler):
    """Collects the backend-dispatch lines that fla logs at INFO."""

    def __init__(self):
        super().__init__(level=logging.INFO)
        self.lines = []

    def emit(self, record):
        msg = record.getMessage()
        if "[FLA Backend]" in msg and msg not in self.lines:
            self.lines.append(msg)


_capture = _Capture()
_fla_log = logging.getLogger("fla")
_fla_log.addHandler(_capture)
_fla_log.setLevel(logging.INFO)

from flash_sda import chunk_sda                      # noqa: E402
from flash_sda.ops.cp_context import LAST_CP_INFO    # noqa: E402
import fla                                           # noqa: E402
from fla.ops.kda import chunk_kda                    # noqa: E402
import flash_sda                                     # noqa: E402


def bench(fn):
    return triton.testing.do_bench(fn, warmup=25, rep=100, return_mode="median")


def mk(*shape, dev, grad, dtype=torch.bfloat16):
    return torch.randn(*shape, device=dev, dtype=dtype, requires_grad=grad)


def inputs(B, T, G, dev, grad):
    q, k, v = (mk(B, T, H, D, dev=dev, grad=grad) for _ in range(3))
    g = mk(B, T, H, G, dev=dev, grad=grad)
    beta = (torch.rand(B, T, H, device=dev, dtype=torch.bfloat16) * 2
            ).requires_grad_(grad)
    A_log = torch.rand(H, device=dev, dtype=torch.float32).requires_grad_(grad)
    dt = (torch.rand(H * G, device=dev, dtype=torch.float32) * 0.1
          ).requires_grad_(grad)
    return q, k, v, g, beta, A_log, dt


def call_sda(args):
    q, k, v, g, beta, A_log, dt = args
    return chunk_sda(q, k, v, g, beta, A_log, dt, scale=D ** -0.5)[0]


def call_kda(args):
    """Channel-wise KDA of fla: no lower bound on the decay."""
    q, k, v, g, beta, A_log, dt = args
    return chunk_kda(q=q, k=k, v=v, g=g, beta=beta, scale=D ** -0.5,
                     use_qk_l2norm_in_kernel=True, use_gate_in_kernel=True,
                     A_log=A_log, dt_bias=dt, safe_gate=False,
                     lower_bound=None)[0]


def timed(make, call, dev):
    """(fwd_ms, fwd_bwd_ms, info)."""
    info = {}
    with torch.inference_mode():
        args = make(dev, False)
        _fla_log.setLevel(logging.INFO)
        LAST_CP_INFO.update(used=False, cp_batch=0, raw_batch=0)
        call(args)
        info["cp_segments_fwd"] = (LAST_CP_INFO["cp_batch"]
                                   if LAST_CP_INFO["used"] else 0)
        _fla_log.setLevel(logging.WARNING)
        fwd = bench(lambda: call(args))
        del args
    torch.cuda.empty_cache()

    args = make(dev, True)
    leaves = [t for t in args if torch.is_tensor(t) and t.requires_grad]
    o = call(args)
    do = torch.randn_like(o)

    def run():
        torch.autograd.grad(call(args), leaves, grad_outputs=do,
                            retain_graph=False)

    _fla_log.setLevel(logging.INFO)
    run()
    _fla_log.setLevel(logging.WARNING)
    fwd_bwd = bench(run)
    del o, do, args, leaves
    torch.cuda.empty_cache()
    return fwd, fwd_bwd, info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--G", type=int, default=8)
    ap.add_argument("--shapes", nargs="+",
                    default=["12x8192", "24x8192", "1x262144", "2x262144"])
    ap.add_argument("--passes", type=int, default=2)
    ap.add_argument("--tag", default="")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    dev = "cuda"

    env = {
        "tag": a.tag,
        "gpu": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "triton": md.version("triton"),
        "tilelang": md.version("tilelang"),
        "fla_version": fla.__version__,
        "fla_dir": os.path.basename(os.path.dirname(os.path.dirname(fla.__file__))),
        "flash_sda_dir": os.path.basename(
            os.path.dirname(os.path.dirname(flash_sda.__file__))),
        "FLA_TILELANG": os.environ.get("FLA_TILELANG"),
        "FLA_DISABLE_BACKEND_DISPATCH": os.environ.get(
            "FLA_DISABLE_BACKEND_DISPATCH"),
        "FLASHSDA_CP": os.environ.get("FLASHSDA_CP"),
    }
    print(json.dumps(env), flush=True)

    with open(a.out, "a") as f:
        f.write(json.dumps({"env": env}) + "\n")
        for p in range(a.passes):
            for shape in a.shapes:
                B, T = (int(x) for x in shape.split("x"))
                torch.manual_seed(0)
                paths = [
                    ("FlashSDA", lambda d, g: inputs(B, T, a.G, d, g), call_sda),
                    ("KDA (FLA)", lambda d, g: inputs(B, T, D, d, g), call_kda),
                ]
                for name, make, call in paths:
                    _capture.lines.clear()
                    fwd, fb, info = timed(make, call, dev)
                    rec = {"tag": a.tag, "pass": p, "shape": shape, "op": name,
                           "fwd_ms": round(fwd, 4), "fwd_bwd_ms": round(fb, 4),
                           "fla_dispatch": list(_capture.lines), **info,
                           "time": time.strftime("%m/%d %H:%M:%S")}
                    print(json.dumps(rec), flush=True)
                    f.write(json.dumps(rec) + "\n")
                    f.flush()


if __name__ == "__main__":
    main()
