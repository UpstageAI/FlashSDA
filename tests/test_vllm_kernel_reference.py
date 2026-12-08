# Copyright (c) 2026 Upstage
# Licensed under The MIT License [see LICENSE for details]

"""chunk_sda against vLLM's KDA kernel at 8k and 64k tokens.

vLLM's ``chunk_kda_with_fused_gate`` knows nothing about group decay: its gate
carries one value per key channel.  A grouped gate broadcast to channel
resolution, each group scalar repeated over the DK/G channels that share it, is
the same function.  So both kernels are fed the same operands, with one grouped
gate kept narrow for ``chunk_sda`` and broadcast for vLLM, and any disagreement
beyond bf16 noise is a fault in one of the kernels.  The vLLM file that
defines this kernel says that it contains code copied from
flash-linear-attention (checked with vLLM 0.24).  vLLM's kernel shares no
kernel code with ``chunk_sda``.  The other tests compare against references
only at short lengths.

Note that vLLM's kernel writes its output into ``v``'s storage, so it must be
handed a copy or every later reader sees the output instead of the values.
``chunk_sda`` allocates its own output and leaves ``v`` intact.

The tests need vLLM installed and are skipped without it.

    pytest -q tests/test_vllm_kernel_reference.py
"""

import pytest
import torch

from _parity_metrics import emit, relative_l2, worst_element, worst_unit_l2

try:
    from vllm.model_executor.layers.fla.ops.kda import chunk_kda_with_fused_gate
except ImportError:
    chunk_kda_with_fused_gate = None

pytestmark = [
    pytest.mark.skipif(chunk_kda_with_fused_gate is None,
                       reason="needs vLLM: the reference kernel is vLLM's"),
    pytest.mark.skipif(not torch.cuda.is_available(),
                       reason="needs a Blackwell GPU"),
]

H, D, G = 24, 128, 8
GW = D // G          # channels sharing one group scalar


def broadcast_gate(g_grp):
    """[B, T, H, G] -> [B, T, H, DK]: each group scalar repeated over its channels."""
    return g_grp.repeat_interleave(GW, dim=-1)


def broadcast_bias(dt_grp):
    """[H*G] -> [H*DK], same broadcast on the bias."""
    return dt_grp.reshape(H, G).repeat_interleave(GW, dim=1).reshape(-1)


def make(T, seed=0, dev="cuda"):
    gen = torch.Generator(device=dev).manual_seed(seed)

    def mk(*s, dtype=torch.bfloat16):
        return torch.randn(*s, generator=gen, device=dev, dtype=dtype)

    q, k, v = mk(1, T, H, D), mk(1, T, H, D), mk(1, T, H, D)
    g_grp = mk(1, T, H, G)
    # vLLM's layer hands its kernel a float32 sigmoid, doubled so that the
    # state transition can have negative eigenvalues; build beta the same way
    beta = torch.rand(1, T, H, generator=gen, device=dev,
                      dtype=torch.float32).sigmoid() * 2.0
    A_log = torch.rand(H, generator=gen, device=dev, dtype=torch.float32)
    dt_grp = torch.rand(H * G, generator=gen, device=dev, dtype=torch.float32)
    return q, k, v, g_grp, beta, A_log, dt_grp


def cuda_randn(*shape, seed, dtype=torch.float32):
    """``torch.randn`` on the GPU from a generator of this call's own.

    A draw from the process-wide CUDA generator depends on which tests ran
    before this one, so a metric computed from it is not reproducible from the
    command that produced it.  Seeded per call, like ``make``, the initial
    state is the same whatever was selected and in whatever order.
    """
    gen = torch.Generator(device="cuda").manual_seed(seed)
    return torch.randn(*shape, generator=gen, device="cuda", dtype=dtype)


def run_pair(T, cu, n_seq, with_initial_state, seed=0):
    from flash_sda import chunk_sda

    q, k, v, g_grp, beta, A_log, dt_grp = make(T, seed)
    if with_initial_state:
        s0 = cuda_randn(n_seq, H, D, D, seed=seed)
    else:
        s0 = torch.zeros(n_seq, H, D, D, device="cuda", dtype=torch.float32)

    o_ref, st_ref = chunk_kda_with_fused_gate(
        q=q, k=k, v=v.clone(),          # consumed destructively, see module doc
        raw_g=broadcast_gate(g_grp),
        beta=beta,
        A_log=A_log.reshape(1, 1, H, 1),
        g_bias=broadcast_bias(dt_grp),
        initial_state=s0.clone(),
        output_final_state=True,
        use_qk_l2norm_in_kernel=True,
        cu_seqlens=cu,
    )
    o, st = chunk_sda(
        q, k, v, g_grp,
        # beta at the operand dtype; vLLM's kernel is handed the fp32 value
        beta.to(q.dtype),
        A_log, dt_grp,
        # the two carry the recurrent state with DK and DV swapped
        initial_state=s0.transpose(-1, -2).contiguous(),
        output_final_state=True,
        cu_seqlens=cu,
    )
    return (o.float(), o_ref.float(),
            st.transpose(-1, -2).float(), st_ref.float())


# What the two kernels are allowed to disagree by, over the whole tensor.  This
# is a bf16 noise budget and nothing else.
PARITY = 2e-2
# ...and per row, where a row is one (token, head) of the output or one
# (sequence, head, key channel) of the state.  A global relative L2 cannot see
# a fault that is confined to a few rows, because it divides that fault's
# energy by every row's: zeroing 3 of 8192 tokens at equal energy scores
# sqrt(3 / 8192) = 1.9e-2, under the budget above, so a kernel that returned
# one wrong token per sequence boundary would pass a test that only looked at
# the norm.  Rows are measured against the typical row rather than their own
# norm, so that a row whose reference is near zero cannot report a large
# relative error from a small absolute one.
#
# report() records the clean worst row on every run.  Over the configurations
# here it was measured at 2.38e-2 (the varlen final_state; the output's own
# worst is 2.19e-2 at 64k), so 8e-2 is a 3.4x margin.  At this bound the gross
# faults are caught (3 of 8192 tokens zeroed reports 2.31e0, one zeroed
# key-channel row of the final_state 1.21e0) and so are partial losses: 15%
# shaved off a typical (token, head) of the output reports 1.53e-1 at 64k, and
# 8% shaved off the first state row reports 9.71e-2 at varlen.  A loss of 3% of
# a typical row reports about 3e-2, close to the clean 2.38e-2, and is below
# what these tests can resolve.
LOCAL = 8e-2
# There is deliberately no per-element bound.  The clean per-element difference
# between the two kernels is not a constant, it grows with T: it was measured
# at 9.41e-2 at 8192 tokens and 1.43e-1 at 65536.  A bound with a margin at 64k
# would be under the noise at longer lengths, so the figure is recorded by
# report() and not asserted on.

rel = relative_l2


def worst_row(a, b):
    """The worst single row's error, in units of a typical row's magnitude."""
    return worst_unit_l2(a, b, a.ndim - 1)


def report(tag, o, o_ref, st, st_ref):
    emit(f"  {tag:<28} o {rel(o, o_ref):.3e} (worst row "
         f"{worst_row(o, o_ref):.3e})   final_state {rel(st, st_ref):.3e} "
         f"(worst row {worst_row(st, st_ref):.3e})")
    # LOCAL's margin, and the reason there is no element bound, are both claims
    # about numbers that move with the kernels, so both are recorded on every
    # run.  `emit` rather than `print` because pytest captures a passing test's
    # stdout and drops it; see `_parity_metrics.emit`.
    emit(f"  {'':<28} worst element  o {worst_element(o, o_ref):.3e}   "
         f"final_state {worst_element(st, st_ref):.3e}")


def assert_matches(o, o_ref, st, st_ref):
    assert rel(o, o_ref) < PARITY, f"output {rel(o, o_ref):.3e}"
    assert rel(st, st_ref) < PARITY, f"final_state {rel(st, st_ref):.3e}"
    assert worst_row(o, o_ref) < LOCAL, (
        f"output worst row {worst_row(o, o_ref):.3e}")
    assert worst_row(st, st_ref) < LOCAL, (
        f"final_state worst row {worst_row(st, st_ref):.3e}")


@pytest.mark.parametrize("with_initial_state", [False, True])
def test_varlen_matches_vllm_kernel(with_initial_state):
    T = 8192
    cu = torch.tensor([0, 1536, 4096, T], dtype=torch.int32, device="cuda")
    o, o_ref, st, st_ref = run_pair(T, cu, len(cu) - 1, with_initial_state)
    report(f"varlen 3 docs, s0={with_initial_state}", o, o_ref, st, st_ref)
    assert_matches(o, o_ref, st, st_ref)


def test_single_long_sequence_matches_vllm_kernel():
    T = 65536
    cu = torch.tensor([0, T], dtype=torch.int32, device="cuda")
    o, o_ref, st, st_ref = run_pair(T, cu, 1, with_initial_state=False)
    report("single 64k sequence", o, o_ref, st, st_ref)
    assert_matches(o, o_ref, st, st_ref)


def test_initial_state_actually_moves_the_output():
    """Guard: without this the comparison above can pass on a state nobody reads.

    At realistic decay a long sequence forgets its incoming state, so agreeing
    on ``final_state`` proves nothing unless the state is shown to matter.  The
    margin has to clear what those tests tolerate by a wide mark and not merely
    exceed it: a guard that fires at 1e-2 while the tests it protects accept
    2e-2 does not separate "the state is read" from "the two kernels disagree
    as much as they are allowed to".

    Measured on this shape, the state moves the output by 5.9e-2 over the whole
    tensor and by 4.8 typical-row-magnitudes at the row where it lives.  The
    guard is on the second: the state's influence is concentrated in the first
    tokens of each sequence, so the global figure divides it by the tokens that
    have already forgotten it.
    """
    T = 8192
    cu = torch.tensor([0, 1536, 4096, T], dtype=torch.int32, device="cuda")
    o_zero, _, _, _ = run_pair(T, cu, 3, with_initial_state=False)
    o_init, _, _, _ = run_pair(T, cu, 3, with_initial_state=True)
    emit(f"  {'initial_state effect':<28} o {rel(o_init, o_zero):.3e} "
         f"(worst row {worst_row(o_init, o_zero):.3e})")
    assert worst_row(o_init, o_zero) > 5 * LOCAL, "initial_state is not read"
