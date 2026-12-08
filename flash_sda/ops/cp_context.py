# Copyright (c) 2026 The Qwen team, Alibaba Group.
# Copyright (c) 2026 Upstage
# Licensed under The MIT License [see LICENSE for details]
#
# Intra-card context parallelism (CP) for the SDA chunk forward and backward.
# The README calls this feature segmentation.  Derived from FlashQLA's
# gated_delta_rule/chunk/cp_context.py (Qwen/Alibaba, MIT); the segment layout
# helpers of that file are in cp_seqs.py.
"""At B=1 the state kernels launch a batch*H grid -- 24 blocks against 148 SMs
-- and walk chunks serially, so a longer sequence buys more serial work and no
extra parallelism.  B=1 at T=256k therefore runs slower per token than B=2 at
T=128k, which has the same number of tokens.  This closes that gap by cutting
one sequence into chunk-aligned segments, handing each segment its true
incoming state, and running them as a pseudo-batch.

The chunk recurrence is affine in the state,

    S_out = A_p @ S_in + b_p

so a segment can be computed before its predecessor is known, as long as both
halves are recovered:

  pass A   b_p = fused_sda_h(v=v, initial_state=None)  -- segment from zero
  pass B   A_p = fused_sda_h(transition_operator=True)
                                                         -- the transition
  scan     h_{p+1} = A_p @ h_p + b_p  over each document's segments
  pass C   the real forward, every segment now knowing where it starts

Pass B's register identity is checked in
tests/test_cp.py::test_register_identity_matches_materialized_eye: suppress the
source term in-kernel, start the state at I, and the final state IS the operator.
Pass B is a sweep of its own: prepare_h does not emit the operator as a second
output of pass A.

There is no warmup path, which would skip the operator for segments whose
incoming state has already decayed: every segment computes the exact transition
operator, so fallback_mask is all-True.

The backward carries two states rather than one -- `h` forward and the gradient
`dS` back -- and both are affine in what they receive, so the same decomposition
runs twice: see intra_card_cp_bwd_preprocess and correct_segment_dht.

Everything here is local to one GPU and needs no collective communication.
"""

import torch

from ..utils import env_str
from .blackwell import fused_sda_h
from .blackwell.cp_scan import correct_initial_states, correct_terminal_states
from .cp_seqs import calc_cp_seqs, _create_cu_seqlens

# Set on every call so tests and benchmarks can tell whether segmentation
# actually fired, and into how many segments, without inferring it from timings.
LAST_CP_INFO: dict = {"used": False, "cp_batch": 0, "raw_batch": 0}
LAST_CP_BWD_INFO: dict = {"used": False, "cp_batch": 0, "raw_batch": 0}


def cp_mode():
    """FLASHSDA_CP: 'auto' (heuristic, default), '0' off, '1' forced."""
    return env_str("CP", "auto").lower()


def _segment_boundary_states(kn, v, a, gc, beta, raw_h0, cp_cu_seqlens,
                             cp_batch_size, seq_map_r2c, chunk_size):
    """Passes A and B plus the forward boundary scan.

    Returns (cp_h0, m_p, fallback_mask).  m_p is the transition operator in the
    scan's buffer dtype; the backward reuses it for the reverse scan rather than
    sweeping for it a second time."""
    H = v.shape[2]
    device = kn.device

    # pass A: what each segment produces starting from nothing
    _, b_p = fused_sda_h(
        k=kn, v=v, a=a, g=gc, beta=beta,
        initial_state=None, output_final_state=True, output_h=False,
        chunk_size=chunk_size, cu_seqlens=cp_cu_seqlens,
    )

    # pass B: suppress the source term and initialize I directly in registers,
    # which leaves the transition operator in the final state.  This compile-time
    # mode intentionally has its own one-time JIT specialization.
    _, m_p = fused_sda_h(
        k=kn, v=v, a=a, g=gc, beta=beta,
        initial_state=None, transition_operator=True,
        output_final_state=True, output_h=False,
        chunk_size=chunk_size, cu_seqlens=cp_cu_seqlens,
    )

    # The scan kernel takes both buffers in one dtype; use k.dtype.  The scan
    # itself accumulates in fp32.
    buf_dtype = kn.dtype
    fallback_mask = torch.ones((cp_batch_size, H), dtype=torch.bool,
                               device=device)
    m_p = m_p.to(buf_dtype)
    cp_h0 = correct_initial_states(
        raw_h0=raw_h0,
        ht_buffer=b_p.to(buf_dtype),
        mt_buffer=m_p,
        fallback_mask=fallback_mask,
        seq_map_r2c=seq_map_r2c,
        state_v_first=False,
    )
    return cp_h0, m_p, fallback_mask


def intra_card_cp_preprocess(
    kn,
    v,
    a,
    gc,
    beta,
    raw_h0,
    raw_cu_seqlens,
    chunk_size=64,
):
    """Returns (cp_h0, cp_cu_seqlens, cp_seq_map, raw_cu_seqlens).

    cp_h0 is None when segmentation is not worth it, in which case the caller
    runs its usual single-sequence path unchanged."""
    LAST_CP_INFO.update(used=False, cp_batch=0, raw_batch=0)
    mode = cp_mode()
    if mode == "0":
        return None, None, None, raw_cu_seqlens

    batch_size, num_tokens, _, DK = kn.shape
    H = v.shape[2]
    device = kn.device

    # B > 1 already has batch parallelism; segmenting on top only adds passes.
    if batch_size > 1:
        return None, None, None, raw_cu_seqlens

    created_cu_seqlens = raw_cu_seqlens is None
    if created_cu_seqlens:
        raw_cu_seqlens = _create_cu_seqlens(batch_size, num_tokens,
                                            device.index)

    use_cp, cp_cu_seqlens, seq_map_r2c, seq_map_c2r = calc_cp_seqs(
        raw_cu_seqlens, chunk_size, H, force_cp=1 if mode == "1" else 0,
    )
    if not use_cp:
        return None, None, None, (None if created_cu_seqlens
                                  else raw_cu_seqlens)

    cp_batch_size = cp_cu_seqlens.numel() - 1
    LAST_CP_INFO.update(used=True, cp_batch=cp_batch_size,
                        raw_batch=raw_cu_seqlens.numel() - 1)

    cp_h0, _, _ = _segment_boundary_states(
        kn, v, a, gc, beta, raw_h0, cp_cu_seqlens, cp_batch_size,
        seq_map_r2c, chunk_size)
    return cp_h0, cp_cu_seqlens, seq_map_c2r, raw_cu_seqlens


def intra_card_cp_bwd_preprocess(
    kn,
    v,
    a,
    gc,
    beta,
    raw_h0,
    raw_cu_seqlens,
    chunk_size=64,
):
    """Segmentation for the backward chain.

    The backward carries two states, not one: `h` runs forward and the gradient
    `dS` runs back, and both are affine in what they receive, so the same
    decomposition applies twice.  This returns everything the forward half needs
    (`cp_h0`) plus the transition operator, which the reverse scan reuses --
    ``dS_in = M^T dS_out + c``, so no second sweep is needed to obtain it.

    Returns (cp_h0, m_p, fallback_mask, cp_cu_seqlens, seq_map_r2c,
    raw_cu_seqlens), or all-None when segmentation is not worth it.

    The threshold is lower than the forward's: the backward does more work per
    chunk and its `h` sweep is itself one of the stages segmentation speeds up,
    so the two extra sweeps amortize much earlier (see cp_seqs, is_bwd)."""
    none6 = (None,) * 6
    LAST_CP_BWD_INFO.update(used=False, cp_batch=0, raw_batch=0)
    if cp_mode() == "0":
        return none6

    batch_size, num_tokens = kn.shape[0], kn.shape[1]
    H = v.shape[2]
    if batch_size > 1:
        return none6

    created = raw_cu_seqlens is None
    if created:
        raw_cu_seqlens = _create_cu_seqlens(batch_size, num_tokens,
                                            kn.device.index)

    use_cp, cp_cu_seqlens, seq_map_r2c, _ = calc_cp_seqs(
        raw_cu_seqlens, chunk_size, H,
        force_cp=1 if cp_mode() == "1" else 0, is_bwd=1,
    )
    if not use_cp:
        return none6

    cp_batch_size = cp_cu_seqlens.numel() - 1
    LAST_CP_BWD_INFO.update(used=True, cp_batch=cp_batch_size,
                            raw_batch=raw_cu_seqlens.numel() - 1)
    cp_h0, m_p, fallback_mask = _segment_boundary_states(
        kn, v, a, gc, beta, raw_h0, cp_cu_seqlens, cp_batch_size,
        seq_map_r2c, chunk_size)
    return (cp_h0, m_p, fallback_mask, cp_cu_seqlens, seq_map_r2c,
            raw_cu_seqlens)


def correct_segment_dht(raw_dht, dh0_probe, m_p, fallback_mask, seq_map_r2c):
    """The gradient's boundary scan, mirroring correct_initial_states.

    `dh0_probe` is what each segment's backward produced with no incoming
    gradient, so the true one is ``dS_in(p) = M_p^T dS_out(p) + dh0_probe(p)``
    swept from the last segment of each document to the first.  Returns the
    per-segment `dht` to feed the real backward pass."""
    return correct_terminal_states(
        raw_dht=raw_dht,
        dht_buffer=dh0_probe.to(m_p.dtype),
        mt_buffer=m_p,
        fallback_mask=fallback_mask,
        seq_map_r2c=seq_map_r2c,
        state_v_first=False,
    )
