# Copyright (c) 2023-2025, Songlin Yang, Yu Zhang
# Copyright (c) 2026 The Qwen team, Alibaba Group.
# Copyright (c) 2026 Upstage
# Licensed under The MIT License [see LICENSE for details]

import functools
import weakref
from typing import Any
from collections import OrderedDict
from collections.abc import Callable

import torch


def tensor_cache(
    fn: Callable[..., torch.Tensor],
) -> Callable[..., torch.Tensor]:
    """
    A decorator that caches results of a function with tensor inputs.

    Tensor arguments are keyed by object identity, so an entry is only reachable while the exact
    input object is still alive. Each entry is therefore tied to its inputs' lifetime with weakrefs
    and evicted as soon as any of them is collected. This is what the cache is for: within one
    forward/backward the same ``cu_seqlens`` object is passed by every layer, so the index metadata
    is computed once instead of once per layer (each recomputation costs a ``.tolist()`` device
    sync). Nothing is reusable once that object is gone, and keeping it would pin its output tensors
    -- caller-side memory that grows with every step.

    Identity keys are only sound because of that eviction: ``id()`` is recycled after an object is
    freed, so an entry outliving its input could be hit by an unrelated object that happens to land
    on the same address. An argument that cannot be weak-referenced therefore cannot be cached at
    all -- see ``track`` -- and the call falls through to ``fn``.

    One shape defeats the eviction: a ``fn`` whose result is a VIEW of a keyed input. Outside
    ``inference_mode`` a view holds its base through ``_base``, so the entry keeps the very input
    it is keyed on alive and the finalizer never runs; that entry then lives until ``cache_size``
    evicts it. Decorating such a function is only appropriate when the input outlives the cache
    anyway, for example when the key is a model parameter or a view of one: the entry it pins is
    then bounded by the model rather than by the request stream.

    A call keyed entirely by value has no input to watch, so its entry is not scoped to anything
    and lives until ``cache_size`` evicts it -- ``_create_cu_seqlens`` in ``ops/cp_seqs.py`` is
    the one such caller, and its key is three ints with few distinct values.

    ``cache_size`` remains a backstop for callers that legitimately hold many live inputs at once,
    and for those two shapes it is the only bound.

    Args:
        fn (Callable[..., torch.Tensor]):
            The function to be decorated. It should take tensor inputs and return tensor outputs.

    Returns:
        Callable[..., torch.Tensor]:
            A wrapped version of the input function with lifetime-scoped caching.
    """

    cache: "OrderedDict[tuple[tuple[int, ...], tuple[tuple[str, int], ...]], Any]" = OrderedDict()
    finalizers: "dict[Any, list[weakref.finalize]]" = {}
    cache_size = 256

    def get_id(x: Any):
        if (type(x) is int) or (type(x) is float) or (type(x) is str):
            return x
        else:
            return id(x)

    def make_identity_key(
        args: tuple[Any, ...], kwargs: dict[str, Any]
    ) -> tuple[tuple[int, ...], tuple[tuple[str, int], ...]]:
        args_key = tuple(get_id(a) for a in args)
        kwargs_key = tuple(sorted((k, get_id(v)) for k, v in kwargs.items()))
        return args_key, kwargs_key

    def drop(key: Any) -> None:
        cache.pop(key, None)
        for fin in finalizers.pop(key, ()):
            fin.detach()

    def track(key: Any, args: tuple[Any, ...], kwargs: dict[str, Any]) -> bool:
        """Watch every argument ``key`` was keyed on; report whether all of them are watchable.

        A caller only has to hold an argument for the duration of the call, so an id-keyed
        argument that cannot be watched (``tuple``, ``bytes``, ``torch.device``, a numpy scalar
        -- anything ``get_id`` keys by identity but ``weakref`` refuses) may be freed the moment
        the call returns, leaving an entry keyed on an address that is free to be reused. The
        caller gets a false hit. Refusing to cache is the only sound answer: memoization is an
        optimization and correctness must not rest on it.
        """
        watched = []
        for value in (*args, *kwargs.values()):
            if type(value) in (int, float, str):
                continue  # keyed by value, so it cannot dangle
            if value is None or value is True or value is False:
                # Singletons the interpreter never frees, so their ids cannot be recycled and
                # need no watch. Refusing such a key would drop the cache for nothing.
                continue
            try:
                watched.append(weakref.finalize(value, drop, key))
            except TypeError:
                for fin in watched:
                    fin.detach()
                return False
        finalizers[key] = watched
        return True

    @functools.wraps(fn)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        nonlocal cache, cache_size
        key = make_identity_key(args, kwargs)
        if key in cache:
            cache.move_to_end(key, last=True)
            return cache[key]

        result = fn(*args, **kwargs)
        if not track(key, args, kwargs):
            return result  # unwatchable identity key: see track()
        cache[key] = result
        cache.move_to_end(key, last=True)
        if len(cache) > cache_size:
            evicted, _ = cache.popitem(last=False)
            drop(evicted)
        return result

    return wrapper


def check_cu_seqlens(cu_seqlens: torch.Tensor, T: int) -> None:
    """Raise ``ValueError`` unless ``cu_seqlens`` is a layout the varlen kernels can run.

    ``cu_seqlens`` holds the cumulative boundaries of the sequences packed into ``T`` tokens:
    sequence ``i`` is the tokens ``cu_seqlens[i]`` up to ``cu_seqlens[i + 1]``. It must be 1-D
    with at least two entries, start at 0, end at ``T`` and be strictly increasing, so that every
    token belongs to exactly one sequence and no sequence is empty.

    The kernels do not check this and do not fail on a layout that breaks it. They allocate the
    output without initializing it and write only the tokens a sequence covers, so a token outside
    every sequence is returned uninitialized. A sequence with no tokens runs no chunk, but the
    kernel still stores one chunk of output for it, values that nothing computed, over the tokens
    in front of it.

    The check runs on the host: one ``.tolist()`` reads the boundaries and no GPU work is added.
    """
    if cu_seqlens.dim() != 1 or cu_seqlens.numel() < 2:
        raise ValueError(
            "cu_seqlens must be a 1-D tensor of at least two cumulative offsets, "
            f"got shape {tuple(cu_seqlens.shape)}")
    offsets = cu_seqlens.tolist()
    if offsets[0] != 0 or offsets[-1] != T:
        raise ValueError(
            f"cu_seqlens must start at 0 and end at the token count {T}, but it starts at "
            f"{offsets[0]} and ends at {offsets[-1]}: the kernels write only the tokens a "
            "sequence covers")
    for start, end in zip(offsets, offsets[1:]):
        if end < start:
            raise ValueError(
                f"cu_seqlens must be strictly increasing, but it decreases from {start} "
                f"to {end}")
        if end == start:
            raise ValueError(
                f"cu_seqlens must be strictly increasing, but it repeats {start}: an empty "
                "sequence would make the kernels write uninitialized values over the tokens "
                "in front of it")


@tensor_cache
def check_cu_seqlens_cached(cu_seqlens: torch.Tensor, T: int) -> bool:
    """``check_cu_seqlens``, remembered for as long as the ``cu_seqlens`` object lives.

    Every layer of a forward pass is handed the same ``cu_seqlens`` object, so the boundaries are
    read from the device once per object instead of once per layer. A layout that fails raises on
    every call. As with the other cached helpers here, a tensor that is modified in place after
    it passed is not read again.
    """
    check_cu_seqlens(cu_seqlens, T)
    return True


@tensor_cache
def prepare_lens(cu_seqlens: torch.LongTensor) -> torch.LongTensor:
    return torch.diff(cu_seqlens)


@tensor_cache
def prepare_chunk_indices(
    cu_seqlens: torch.LongTensor,
    chunk_size: int,
) -> torch.LongTensor:
    # Imported here, not at module scope: the cache primitives above are pure Python and must
    # stay importable (and testable) on a host without the kernel toolchain.
    import tilelang

    indices = torch.cat(
        [
            torch.arange(n)
            for n in tilelang.cdiv(prepare_lens(cu_seqlens), chunk_size).tolist()
        ]
    )
    return torch.stack([indices.eq(0).cumsum(0) - 1, indices], 1).to(cu_seqlens)


@tensor_cache
def prepare_chunk_offsets(
    cu_seqlens: torch.LongTensor,
    chunk_size: int,
) -> torch.LongTensor:
    seqlens = torch.diff(cu_seqlens)
    num_chunks_per_seq = (seqlens + chunk_size - 1) // chunk_size
    chunk_offsets = torch.zeros_like(cu_seqlens)
    chunk_offsets[1:] = torch.cumsum(num_chunks_per_seq, dim=0)
    return chunk_offsets, chunk_offsets[-1].item()
