# Copyright (c) 2026 Upstage
# Licensed under The MIT License [see LICENSE for details]

"""Forward and forward+backward timing for chunk_sda, with intra-card
segmentation on and off.

Forward alone is the inference-prefill number; forward+backward is the training
number.  Segmentation applies to both the forward and the backward pass.

    python benchmark/bench_sda.py
    python benchmark/bench_sda.py --shapes 1x262144 --no-bwd
"""

import argparse
import math
import os

import torch
import triton

from flash_sda import chunk_sda
from flash_sda.ops.cp_context import LAST_CP_INFO


def bench(fn):
    return triton.testing.do_bench(fn, warmup=10, rep=50, return_mode="median")


def make(B, T, H, D, G, dev, grad):
    def mk(*s, dtype=torch.bfloat16):
        return torch.randn(*s, device=dev, dtype=dtype, requires_grad=grad)
    q, k, v = mk(B, T, H, D), mk(B, T, H, D), mk(B, T, H, D)
    g = mk(B, T, H, G)
    beta = (torch.rand(B, T, H, device=dev, dtype=torch.bfloat16) * 2
            ).requires_grad_(grad)
    A_log = torch.rand(H, device=dev, dtype=torch.float32).requires_grad_(grad)
    dt = (torch.rand(H, G, device=dev, dtype=torch.float32) * 0.1
          ).requires_grad_(grad)
    return q, k, v, g, beta, A_log, dt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--H", type=int, default=24)
    ap.add_argument("--D", type=int, default=128)
    ap.add_argument("--G", type=int, default=8)
    ap.add_argument("--shapes", type=str, nargs="+",
                    default=["1x65536", "1x131072", "1x262144", "2x131072"])
    ap.add_argument("--no-bwd", action="store_true")
    a = ap.parse_args()

    dev, H, D, G = "cuda", a.H, a.D, a.G
    print(f"H={H} D={D} G={G} bf16 {torch.cuda.get_device_name()}\n")
    print(f"{'shape':>12} | {'segs':>4} | {'fwd off':>8} | {'fwd on':>8} | "
          f"{'gain':>6} | {'f+b off':>8} | {'f+b on':>8} | {'gain':>6}")
    print("-" * 82)

    for shape in a.shapes:
        B, T = (int(x) for x in shape.split("x"))
        torch.manual_seed(0)

        def call(args_):
            q, k, v, g, beta, A_log, dt = args_
            return chunk_sda(q, k, v, g, beta, A_log, dt,
                             scale=1.0 / math.sqrt(D))[0]

        row, segs = {}, 0
        for mode in ("0", "auto"):
            os.environ["FLASHSDA_CP"] = mode
            with torch.inference_mode():
                args_ = make(B, T, H, D, G, dev, False)
                call(args_)
                if mode == "auto" and LAST_CP_INFO["used"]:
                    segs = LAST_CP_INFO["cp_batch"]
                row[f"fwd{mode}"] = bench(lambda: call(args_))
                del args_
            torch.cuda.empty_cache()

            if not a.no_bwd:
                args_ = make(B, T, H, D, G, dev, True)
                do = torch.randn(B, T, H, D, device=dev, dtype=torch.bfloat16)

                def fb():
                    o = call(args_)
                    torch.autograd.grad(o, list(args_), grad_outputs=do)
                row[f"fb{mode}"] = bench(fb)
                del args_, do
                torch.cuda.empty_cache()

        f0, f1 = row["fwd0"], row["fwdauto"]
        if a.no_bwd:
            print(f"{shape:>12} | {segs:>4} | {f0:8.2f} | {f1:8.2f} | "
                  f"{f0 / f1:5.2f}x | {'-':>8} | {'-':>8} | {'-':>6}")
        else:
            b0, b1 = row["fb0"], row["fbauto"]
            print(f"{shape:>12} | {segs:>4} | {f0:8.2f} | {f1:8.2f} | "
                  f"{f0 / f1:5.2f}x | {b0:8.2f} | {b1:8.2f} | {b0 / b1:5.2f}x")

    print("\nsegs=0 means the heuristic declined to segment (B>1, or the "
          "sequence is short enough that batch*H already fills the GPU).")


if __name__ == "__main__":
    main()
