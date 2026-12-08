# Copyright (c) 2026 Upstage
# Licensed under The MIT License [see LICENSE for details]

"""Time pair_solve, the pair kernel of the forward, on its own.

pair_solve is a large share of the packed-varlen forward, so it gets timed on
its own rather than inferred from an end-to-end difference.  Also the entry
point for `ncu --kernel-name`.

    python benchmark/bench_pair.py --shape packed32x8k
    python benchmark/bench_pair.py --shape 1x262144 --once   # for ncu
"""

import argparse
import math

import torch
import triton

from flash_sda.ops import _ccs
from flash_sda.ops.blackwell import pair_solve_sda

SHAPES = {
    "1x8192": (1, 8192, None),
    "1x131072": (1, 131072, None),
    "1x262144": (1, 262144, None),
    "packed8x8k": (1, 8 * 8192, 8),
    "packed16x8k": (1, 16 * 8192, 16),
    "packed32x8k": (1, 32 * 8192, 32),
}


def build(shape, H, D, G, dev="cuda"):
    B, T, ndocs = SHAPES[shape]
    torch.manual_seed(0)
    q = torch.randn(B, T, H, D, device=dev, dtype=torch.bfloat16)
    k = torch.randn(B, T, H, D, device=dev, dtype=torch.bfloat16)
    beta = torch.rand(B, T, H, device=dev, dtype=torch.bfloat16) * 2
    g_act = -torch.rand(B, T, H, G, device=dev, dtype=torch.float32) * 0.05
    cu = None
    if ndocs is not None:
        cu = torch.arange(ndocs + 1, dtype=torch.int32,
                          device=dev) * (T // ndocs)
    gc = _ccs(g_act, 64, cu)
    return q, k, beta, gc, cu, T


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shape", default="packed32x8k", choices=list(SHAPES))
    ap.add_argument("--H", type=int, default=24)
    ap.add_argument("--D", type=int, default=128)
    ap.add_argument("--G", type=int, default=8)
    ap.add_argument("--once", action="store_true",
                    help="single launch, for use under ncu")
    a = ap.parse_args()

    q, k, beta, gc, cu, T = build(a.shape, a.H, a.D, a.G)
    scale = 1.0 / math.sqrt(a.D)

    def run():
        return pair_solve_sda(q, k, beta, gc, scale=scale, cu_seqlens=cu)

    if a.once:
        run()
        torch.cuda.synchronize()
        return

    run()
    ms = triton.testing.do_bench(run, warmup=10, rep=50, return_mode="median")
    chunks = T // 64
    print(f"{a.shape:14s} H={a.H} G={a.G}  pair_solve {ms:7.3f} ms   "
          f"{ms * 1e3 / (T / 1024):6.2f} us/1k tokens   "
          f"{chunks * a.H} blocks")


if __name__ == "__main__":
    main()
