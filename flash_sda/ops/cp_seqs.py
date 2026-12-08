# Copyright (c) 2026 The Qwen team, Alibaba Group.
# Copyright (c) 2026 Upstage
# Licensed under The MIT License [see LICENSE for details]
#
# Segment layout for intra-card context parallelism (CP), which the README
# calls segmentation.  Derived from the two layout
# helpers of FlashQLA's gated_delta_rule/chunk/cp_context.py; cp_context.py
# holds the part derived from the rest of that file.  The
# break-even rule in calc_cp_seqs applies to sm100, the only architecture this
# package supports.

import logging
import math

import torch
import tilelang

from ..utils import tensor_cache
from ..utils.env import env_int

# Sweep knob: segment size in chunks; 0 = the heuristic.  Read once at import,
# so a value below the kernel minimum is reported when the module loads.
_CP_CHUNKS = env_int("CP_CHUNKS", 0)
if 0 < _CP_CHUNKS < 4:
    logging.getLogger(__name__).warning("FLASHSDA_CP_CHUNKS=%d is below the kernel minimum of 4 "
                                        "chunks per segment; 4 will be used", _CP_CHUNKS)

_MULTI_PROCESSOR_COUNT = None


def multi_processor_count() -> int:
    """SM count of the current CUDA device, read at first use and cached."""
    global _MULTI_PROCESSOR_COUNT
    if _MULTI_PROCESSOR_COUNT is None:
        _MULTI_PROCESSOR_COUNT = torch.cuda.get_device_properties().multi_processor_count
    return _MULTI_PROCESSOR_COUNT


@tensor_cache
def _create_cu_seqlens(batch_size: int, num_tokens: int, device_idx: int):
    return (
        torch.arange(batch_size + 1, dtype=torch.int32,
                     device=f"cuda:{device_idx}")
        * num_tokens
    )


@tensor_cache
def calc_cp_seqs(
    raw_cu_seqlens: torch.LongTensor,
    chunk_size: int,
    num_v_heads: int,
    force_cp: int = 0,
    is_bwd: int = 0,
):
    """Cut every document that is long enough into equal chunk-aligned segments
    and report the mapping between the real batch and the segment pseudo-batch.

    Returns (use_cp, cp_cu_seqlens, seq_map_r2c, seq_map_c2r).  seq_map_r2c[i]
    is the first segment of document i; seq_map_c2r[p] is the document owning
    segment p.  When use_cp is False every tensor is None and the caller runs
    its ordinary single-sequence path."""
    device = raw_cu_seqlens.device
    seqlen_dtype = raw_cu_seqlens.dtype
    raw_cu_seqlens = raw_cu_seqlens.tolist()
    raw_batch_size = len(raw_cu_seqlens) - 1
    seqlens = [raw_cu_seqlens[i + 1] - raw_cu_seqlens[i]
               for i in range(raw_batch_size)]
    num_chunks = [tilelang.cdiv(x, chunk_size) for x in seqlens]

    H = num_v_heads
    # Latency model T = a*L + b*(B*H*Lc/P)/L + c is minimized at
    # L* ~ sqrt(B*H*Lc/P) with P = SM count; the empirical factor 3 and the
    # power-of-two rounding are what measured best.
    max_local_chunks = 2 ** round(
        math.log2(math.sqrt(H * sum(num_chunks) / multi_processor_count()) * 3)
    )
    if _CP_CHUNKS:
        max_local_chunks = _CP_CHUNKS
    # Below 4 the state kernel loses multi-stage pipelining; 0 would never advance the split loop.
    max_local_chunks = max(max_local_chunks, 4)

    cp_cu_seqlens = []
    seq_map_c2r = []
    seq_map_r2c = [0]
    max_local_tokens = max_local_chunks * chunk_size
    for i, c in enumerate(num_chunks):
        s = raw_cu_seqlens[i]
        e = raw_cu_seqlens[i + 1]
        if c > max_local_chunks:
            while s < e:
                cp_cu_seqlens.append(s)
                seq_map_c2r.append(i)
                s += max_local_tokens
        else:
            cp_cu_seqlens.append(s)
            seq_map_c2r.append(i)
        seq_map_r2c.append(len(cp_cu_seqlens))
    cp_cu_seqlens.append(raw_cu_seqlens[-1])

    # Segmentation costs two extra state sweeps plus the boundary scan, so it
    # only pays when the grid is starved (few effective sequences x heads) and
    # the longest document is long enough to amortize them.  Be is the
    # effective batch: the real batch weighted by how uneven it is.
    Be = sum(num_chunks) / max(num_chunks)

    if force_cp == 1:
        use_cp = True
    elif is_bwd:
        # The bwd chain does more work per chunk and additionally runs a state
        # sweep that itself benefits from segmentation, so it breaks even much
        # earlier than the forward.
        use_cp = Be * H <= 56 and max(num_chunks) >= 64
    else:
        use_cp = (Be * H <= 56 and max(num_chunks) >= 256) or (
            Be * H <= 32 and max(num_chunks) >= 192
        )

    if not use_cp:
        return False, None, None, None

    cp_cu_seqlens = torch.tensor(cp_cu_seqlens, dtype=seqlen_dtype,
                                 device=device, requires_grad=False)
    seq_map_c2r = torch.tensor(seq_map_c2r, dtype=seqlen_dtype, device=device)
    seq_map_r2c = torch.tensor(seq_map_r2c, dtype=seqlen_dtype, device=device,
                               requires_grad=False)
    return True, cp_cu_seqlens, seq_map_r2c, seq_map_c2r
