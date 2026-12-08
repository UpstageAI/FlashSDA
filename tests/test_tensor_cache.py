# Copyright (c) 2026 Upstage
# Licensed under The MIT License [see LICENSE for details]

"""``tensor_cache`` must not outlive the inputs it is keyed on.

The cache exists to skip recomputing index metadata for every layer inside one
forward/backward, where each layer is handed the same ``cu_seqlens`` object. A training loop
builds a fresh ``cu_seqlens`` every step, so entries from previous steps can never be hit again --
but while they sit in the cache they pin their output tensors, which live on the GPU.
"""

import gc
import importlib.util
import os
import weakref

import pytest
import torch

# Loaded straight from its file rather than through ``flash_sda.utils.index``: the package
# ``__init__`` chain reaches ``ops/__init__.py``, which raises on anything that is not sm100, so
# importing the package would gate these tests on Blackwell hardware. What they exercise is the
# pure-Python lifetime bookkeeping in this one module, which needs no GPU and no kernel toolchain.
_INDEX = os.path.join(os.path.dirname(__file__), "../flash_sda/utils/index.py")
_spec = importlib.util.spec_from_file_location("_fs_index_under_test", _INDEX)
index = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(index)
prepare_chunk_indices = index.prepare_chunk_indices
prepare_lens = index.prepare_lens
tensor_cache = index.tensor_cache


def _cache_of(fn):
    """The decorated function's cache dict, reached through the closure."""
    names = fn.__wrapped__ and fn.__code__.co_freevars
    return fn.__closure__[names.index("cache")].cell_contents


def test_cache_hits_while_the_input_is_alive():
    calls = []

    @tensor_cache
    def counted(x: torch.Tensor) -> torch.Tensor:
        calls.append(None)
        return x * 2

    cu = torch.tensor([0, 4, 9])
    first = counted(cu)
    again = counted(cu)          # same object: this is the intra-step reuse the cache is for
    assert again is first
    assert len(calls) == 1


def test_entry_is_dropped_when_its_input_dies():
    @tensor_cache
    def counted(x: torch.Tensor) -> torch.Tensor:
        return x * 2

    cache = _cache_of(counted)
    for _ in range(50):
        cu = torch.tensor([0, 4, 9])   # a fresh object each iteration, as a training step builds
        counted(cu)
        del cu
        gc.collect()
    assert len(cache) == 0, f"{len(cache)} entries outlived their inputs"


def test_result_is_released_with_its_input():
    @tensor_cache
    def counted(x: torch.Tensor) -> torch.Tensor:
        return x * 2

    cu = torch.tensor([0, 4, 9])
    dead = weakref.ref(counted(cu))
    assert dead() is not None       # cached while the input is alive
    del cu
    gc.collect()
    assert dead() is None, "the cached output survived the input that keyed it"


def test_an_unwatchable_key_is_not_cached():
    """A key that cannot be watched must not be stored -- ``id()`` outlives what it names.

    ``get_id`` keys anything that is not an exact int/float/str by identity, and ``weakref``
    refuses tuples, bytes and friends. The caller only holds such an argument for the duration
    of the call, so an entry keyed on one is an address waiting to be reused by an unrelated
    object. The cache has to decline rather than serve that hit later.
    """
    calls = []

    @tensor_cache
    def counted(x: torch.Tensor, shape) -> torch.Tensor:
        calls.append(None)
        return x * 2

    cache = _cache_of(counted)
    cu = torch.tensor([0, 4, 9])
    counted(cu, (1, 2))             # tuple: id-keyed, not weak-referenceable
    assert len(cache) == 0, "an entry was keyed on an argument nobody is watching"
    counted(cu, (1, 2))
    assert len(calls) == 2, "a declined entry was served from the cache anyway"

    # The watchable half still caches, so the refusal is scoped to the offending argument.
    counted(cu, 4)
    counted(cu, 4)
    assert len(cache) == 1 and len(calls) == 3


def test_a_singleton_key_still_caches():
    """``None`` and the bools are not weak-referenceable but are never freed either.

    Declining to cache an id nobody can recycle would give up the cache for nothing.
    """
    calls = []

    @tensor_cache
    def counted(x: torch.Tensor, cu) -> torch.Tensor:
        calls.append(None)
        return x * 2

    cache = _cache_of(counted)
    cu = torch.tensor([0, 4, 9])
    for arg in (None, True, False):
        calls.clear()
        counted(cu, arg)
        counted(cu, arg)
        assert len(calls) == 1, f"{arg!r} key was refused: {len(calls)} calls"
    assert len(cache) == 3

    # ... and the entries still die with the tensor they are also keyed on.
    del cu
    gc.collect()
    assert len(cache) == 0


def test_real_helpers_do_not_accumulate_across_steps():
    # The functions the training loop actually calls, driven the way it drives them.
    pytest.importorskip("tilelang", reason="prepare_chunk_indices calls tilelang.cdiv")
    lens_cache = _cache_of(prepare_lens)
    idx_cache = _cache_of(prepare_chunk_indices)
    for _ in range(100):
        cu = torch.tensor([0, 128, 512, 1024], dtype=torch.long)
        prepare_lens(cu)
        prepare_chunk_indices(cu, 64)
        del cu
        gc.collect()
    assert len(lens_cache) == 0 and len(idx_cache) == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
def test_cuda_memory_does_not_grow_across_steps():
    # Live GPU bytes must not grow with the number of steps.
    pytest.importorskip("tilelang", reason="prepare_chunk_indices calls tilelang.cdiv")
    torch.cuda.synchronize()
    gc.collect()
    torch.cuda.empty_cache()

    def run(n):
        for _ in range(n):
            cu = torch.tensor([0, 128, 512, 1024], dtype=torch.long, device="cuda")
            prepare_chunk_indices(cu, 64)
            del cu
            gc.collect()
        torch.cuda.synchronize()

    run(20)                                   # warm up: one-time allocations settle
    base = torch.cuda.memory_allocated()
    run(200)
    assert torch.cuda.memory_allocated() <= base, (
        f"live bytes grew by {torch.cuda.memory_allocated() - base} over 200 steps")
