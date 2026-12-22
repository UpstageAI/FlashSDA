# Copyright (c) 2026 Upstage
# Licensed under The MIT License [see LICENSE for details]

"""The Triton helpers at flat offsets past 2^31.

``l2norm_bwd_triton`` and ``tail_zero_`` address their operands by a flat
element offset.  Once B * T * H * D reaches 2^31 that offset no longer fits in
int32, so the kernels compute it in int64.  The case here runs both at such a
size and checks the rows at the far end.
"""

import pytest
import torch

from flash_sda.utils import l2norm_fwd

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(),
                                reason="needs a Blackwell GPU")

DEV, BF = "cuda", torch.bfloat16
D = 128


@pytest.mark.parametrize("batch", [65535, 65536])
def test_gate_scans_at_grid_z_limit(batch):
    """With one token per sequence, each scan must return its own row."""
    from flash_sda.glue.gate import gate_bwd_scan, gate_fwd

    rows = torch.arange(batch, device=DEV, dtype=torch.float32).view(batch, 1, 1, 1)
    # Above the softplus threshold the activation is exactly -g when A_log=0.
    g = rows + 21
    gc = gate_fwd(g, torch.zeros(1, device=DEV), None, None)
    assert torch.equal(gc, -g)
    seam = torch.ones_like(rows)
    assert torch.equal(gate_bwd_scan(rows, seam, g, None), rows + 1)


def test_triton_helpers_index_past_2_31():
    """B * T * H * D past 2^31: the q/k l2norm backward and the varlen tail
    zeroing must address their operands with int64 offsets.  Their last rows
    must equal the same rows computed on their own."""
    if torch.cuda.mem_get_info()[0] < 40 * 2**30:
        pytest.skip("needs ~40 GiB of free GPU memory")
    from flash_sda.glue import l2norm_bwd_triton, tail_zero_
    T, Hk = 1_048_576, 17                                    # 2.28e9 elements
    tail = slice(T - 4, T)
    k = torch.randn(1, T, Hk, D, device=DEV, dtype=BF)
    y, rstd = l2norm_fwd(k)
    del k
    dy = torch.randn_like(y)
    dx = l2norm_bwd_triton(y, rstd, dy, out_dtype=y.dtype)
    dx_s = l2norm_bwd_triton(y[:, tail].contiguous(), rstd[:, tail].contiguous(),
                             dy[:, tail].contiguous(), out_dtype=y.dtype)
    assert torch.equal(dx[:, tail], dx_s)
    del y, rstd, dy, dx
    torch.cuda.empty_cache()
    Tz, H = 600_000, 32                                      # tok * H * D reaches 2.46e9
    ts = [torch.ones(1, Tz, H, D, device=DEV, dtype=BF) for _ in range(4)]
    tail_zero_(*ts, torch.tensor([0, Tz - 8], device=DEV, dtype=torch.int32))
    for t in ts:
        assert t[:, Tz - 8:].abs().sum().item() == 0
        assert t[:, Tz - 9].abs().sum().item() == H * D
