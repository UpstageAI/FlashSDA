# Copyright (c) 2026 Upstage
# Licensed under The MIT License [see LICENSE for details]

"""``cu_seqlens`` layouts the varlen kernels cannot run are rejected on the host.

The kernels do not check ``cu_seqlens``.  They allocate the output without
initializing it and write only the tokens a sequence covers, so a layout that
does not start at 0 or end at the token count returns uninitialized memory for
the uncovered tokens, and an empty sequence makes its output store write one
chunk of uninitialized values over the tokens in front of it.  Neither case
raises inside the kernels, so ``check_cu_seqlens`` has to refuse them first.

    pytest -q tests/test_cu_seqlens_check.py
"""

import importlib.util
import os

import pytest
import torch

# Loaded straight from its file rather than through ``flash_sda.utils.index``: importing the
# package needs the kernel toolchain and a supported GPU, and the check is pure host code that
# needs neither.
_INDEX = os.path.join(os.path.dirname(__file__), "../flash_sda/utils/index.py")
_spec = importlib.util.spec_from_file_location("_fs_index_layout_check", _INDEX)
index = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(index)
check_cu_seqlens = index.check_cu_seqlens
check_cu_seqlens_cached = index.check_cu_seqlens_cached

requires_cuda = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="needs a Blackwell GPU"
)

VALID = [
    ("one sequence", [0, 128], 128),
    ("three sequences", [0, 64, 100, 128], 128),
    ("a one-token sequence", [0, 1, 65, 200], 200),
]

# name, cu_seqlens, T, a fragment of the message
INVALID = [
    ("0-D", 0, 128, "1-D tensor"),
    ("2-D", [[0, 128]], 128, "1-D tensor"),
    ("no entry", [], 128, "at least two"),
    ("one entry", [0], 0, "at least two"),
    ("does not start at 0", [64, 128], 128, "starts at 64"),
    ("ends before the token count", [0, 64], 128, "ends at 64"),
    ("ends past the token count", [0, 200], 128, "ends at 200"),
    ("empty sequence in the middle", [0, 64, 64, 128], 128, "repeats 64"),
    ("empty first sequence", [0, 0, 128], 128, "repeats 0"),
    ("empty last sequence", [0, 128, 128], 128, "repeats 128"),
    ("decreasing", [0, 200, 128], 128, "decreases from 200 to 128"),
]


@pytest.mark.parametrize("dtype", [torch.int32, torch.int64], ids=["int32", "int64"])
@pytest.mark.parametrize("name,cu,T", VALID, ids=[case[0] for case in VALID])
def test_a_valid_layout_passes(name, cu, T, dtype):
    assert check_cu_seqlens(torch.tensor(cu, dtype=dtype), T) is None


@pytest.mark.parametrize("name,cu,T,message", INVALID, ids=[case[0] for case in INVALID])
def test_an_invalid_layout_raises(name, cu, T, message):
    with pytest.raises(ValueError, match=message):
        check_cu_seqlens(torch.tensor(cu, dtype=torch.int32), T)


def test_the_cached_check_reads_a_layout_once_per_object(monkeypatch):
    """Every layer of a forward pass hands the op the same ``cu_seqlens`` object,
    so a layout that passed is not read from the device again."""
    calls = []
    plain = index.check_cu_seqlens

    def counted(cu_seqlens, T):
        calls.append(T)
        return plain(cu_seqlens, T)

    monkeypatch.setattr(index, "check_cu_seqlens", counted)
    cu = torch.tensor([0, 64, 128], dtype=torch.int32)
    assert check_cu_seqlens_cached(cu, 128) is True
    assert check_cu_seqlens_cached(cu, 128) is True
    assert calls == [128]
    # the token count is part of the key: the same boundaries over another T are read again
    with pytest.raises(ValueError, match="ends at 128"):
        check_cu_seqlens_cached(cu, 192)
    assert calls == [128, 192]


def test_the_cached_check_raises_every_time():
    """A layout that fails is never remembered as checked."""
    cu = torch.tensor([0, 64, 64, 128], dtype=torch.int32)
    for _ in range(2):
        with pytest.raises(ValueError, match="repeats 64"):
            check_cu_seqlens_cached(cu, 128)


@requires_cuda
@pytest.mark.parametrize("final", [False, True], ids=["custom_op", "autograd_fn"])
def test_chunk_sda_rejects_an_empty_sequence(final):
    """``cu_seqlens [0, 64, 64, 128]`` gives the middle sequence no tokens.  The
    op must raise before any kernel runs, on the custom-op path (no state in or
    out) and on the autograd.Function path (a final state is asked for)."""
    from flash_sda import chunk_sda

    T, H, D, G = 128, 4, 128, 8
    gen = torch.Generator(device="cuda").manual_seed(0)

    def mk(*shape, dtype=torch.bfloat16):
        return torch.randn(*shape, generator=gen, device="cuda", dtype=dtype)

    q, k, v = mk(1, T, H, D), mk(1, T, H, D), mk(1, T, H, D)
    g_raw = mk(1, T, H, G)
    beta = torch.rand(1, T, H, generator=gen, device="cuda", dtype=torch.bfloat16)
    A_log = torch.rand(H, generator=gen, device="cuda", dtype=torch.float32)
    dt_bias = torch.rand(H * G, generator=gen, device="cuda", dtype=torch.float32)
    cu = torch.tensor([0, 64, 64, T], dtype=torch.int32, device="cuda")

    with pytest.raises(ValueError, match="repeats 64"):
        chunk_sda(q, k, v, g_raw, beta, A_log, dt_bias, cu_seqlens=cu,
                  output_final_state=final)
