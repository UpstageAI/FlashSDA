# Copyright (c) 2026 Upstage
# Licensed under The MIT License [see LICENSE for details]

"""Measurement lines for the terminal summary, and the error metrics tests share.

``emit`` records one line and ``drain`` hands the recorded lines over.  Tests
call ``emit`` instead of ``print`` because pytest captures stdout and shows it
only for tests that fail; ``conftest.py`` drains the lines into the terminal
summary, which is not captured, so a passing run's log carries the measured
values as well.

``relative_l2``, ``worst_unit_l2`` and ``worst_element`` are the error metrics
of the tests that compare two kernels.  They live here so that every such test
measures with the same normalization and the same arithmetic: a threshold set
from a measured value only means something against the metric that measured it.

Test modules import this as ``_parity_metrics``.  That works because pytest
puts the directory of a test module with no ``__init__.py`` on ``sys.path``
before importing it.
"""

import torch

# Every metric line the tests have recorded so far, in the order they recorded
# it.  A list rather than a stream because the only place output survives
# pytest's capture without `-s` is a reporting hook, and hooks run at the end;
# `conftest.pytest_terminal_summary` is the one that drains this.
_RECORDED: list[str] = []


def emit(line: str) -> None:
    """Record one metric line so the run's own log carries it.

    Not a ``print``: pytest captures stdout and shows it only for tests that
    fail, so a passing test's printed measurements never reach the log.
    Nothing here is asserted on.
    """
    _RECORDED.append(line)


def drain() -> list[str]:
    """Hand over what has been recorded, and forget it.

    Cleared as it is read, so that a reporter which is called more than once,
    or a second session in one process, writes each line once.
    """
    lines = list(_RECORDED)
    _RECORDED.clear()
    return lines


# All three metrics promote both operands to fp32 before they subtract.  The
# kernels store their outputs in bf16, and a norm, a square or a mean computed
# in bf16 rounds its result back to 8 mantissa bits, so a metric computed at
# the operand dtype would report the error as bf16 arithmetic renders it
# rather than the error itself.


def relative_l2(actual: torch.Tensor, expected: torch.Tensor) -> float:
    """The aggregate: the whole tensor's error against the whole tensor.

    This speaks for the bulk of a tensor and should not be the only check: a
    norm over everything divides a fault confined to a few units by the square
    root of everything else.  ``worst_unit_l2`` is the per-unit check.
    """
    actual = actual.float()
    expected = expected.float()
    return ((actual - expected).norm() / expected.norm().clamp_min(1e-9)).item()


def worst_unit_l2(
    actual: torch.Tensor, expected: torch.Tensor, unit_dims: int
) -> float:
    """The largest error any one unit reports, in typical-unit magnitudes.

    ``unit_dims`` says how many leading axes name a unit; every axis after them
    is the vector that unit is judged on.  For an output of shape
    [B, T, H, D], ``worst_unit_l2(output, ..., 3)`` asks whether any single
    (token, head) is wrong.  This catches a few rows of a large tensor being
    wrong while the aggregate over all of them stays small.

    The denominator is the RMS of the units' own norms over the whole tensor,
    not the unit's own norm.  Dividing a unit by itself would make the metric
    depend on the reference's magnitude as much as on the error: a unit whose
    expected value is near zero would turn a tiny absolute disagreement into a
    relative error of order 1.  Measuring every unit against the typical unit
    makes one threshold mean the same thing everywhere in the tensor.
    """
    actual = actual.float().flatten(unit_dims)
    expected = expected.float().flatten(unit_dims)
    units = expected.norm(dim=-1)
    return (
        (actual - expected).norm(dim=-1).max()
        / units.square().mean().sqrt().clamp_min(1e-9)
    ).item()


def worst_element(actual: torch.Tensor, expected: torch.Tensor) -> float:
    """The largest single-element error, in units of a typical element.

    The finest unit there is, and the only one that sees a fault confined
    inside a unit: an error in one channel of a D-channel row is divided by
    sqrt(D) even by ``worst_unit_l2``.  Normalized the same way, against the
    whole tensor's RMS, for the same reason.
    """
    expected = expected.float()
    return (
        (actual.float() - expected).abs().max()
        / expected.square().mean().sqrt().clamp_min(1e-9)
    ).item()
