# Copyright (c) 2026 Upstage
# Licensed under The MIT License [see LICENSE for details]

"""Print the measurements the tests record.

Tests record measurement lines with ``_parity_metrics.emit`` instead of
``print``, because pytest captures stdout and shows it only for tests that
fail.  The terminal-summary hook here writes the recorded lines at the end of
the session, so a passing run's log carries the measured values too.

The recorder is process-local, so xdist workers must explicitly hand their
lines to the controller.  ``pytest_sessionfinish`` places a worker's drained
lines in xdist's serialised ``workeroutput`` and ``pytest_testnodedown`` merges
them in the controller before the terminal summary is written.  The hooks use
only pytest's optional-hook protocol; importing this conftest does not require
xdist to be installed.

The section is written on every run.  If neither the controller nor any worker
recorded a measurement, it says so instead of being left out.
"""

import pytest

import _parity_metrics

NOTHING_RECORDED = "  no parity measurements recorded by this test run"

_WORKER_OUTPUT_KEY = "flashsda_parity_metrics"
_WORKER_RECORDED: list[str] = []


def pytest_configure(config):
    # A second pytest session in one interpreter must not inherit a previous
    # controller's lines.  Workers have a separate interpreter and list.
    if not hasattr(config, "workerinput"):
        _WORKER_RECORDED.clear()


@pytest.hookimpl(tryfirst=True)
def pytest_sessionfinish(session, exitstatus):
    """Move a worker's process-local metrics into xdist's return payload."""
    workeroutput = getattr(session.config, "workeroutput", None)
    if workeroutput is not None:
        workeroutput[_WORKER_OUTPUT_KEY] = _parity_metrics.drain()


@pytest.hookimpl(optionalhook=True)
def pytest_testnodedown(node, error):
    """Receive one finished xdist worker's metrics in the controller."""
    workeroutput = getattr(node, "workeroutput", None) or {}
    _WORKER_RECORDED.extend(workeroutput.get(_WORKER_OUTPUT_KEY, ()))


def pytest_terminal_summary(terminalreporter):
    lines = _parity_metrics.drain()
    lines.extend(_WORKER_RECORDED)
    _WORKER_RECORDED.clear()
    if not lines:
        lines = [NOTHING_RECORDED]
    terminalreporter.write_sep("=", "FlashSDA parity metrics")
    for line in lines:
        terminalreporter.write_line(line)
