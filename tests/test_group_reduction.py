# Copyright (c) 2026 Upstage
# Licensed under The MIT License [see LICENSE for details]

"""Grouped FlashSDA decay must differentiate every channel sharing each gate.

These checks of the public op use a synthetic FP64 recurrence defined in this
file. The reference keeps the q/k values that the kernels receive, which are
l2-normalized in FP32 and then rounded to BF16, and evaluates the state and
gate derivatives in FP64. The FP32 reference in ``flash_sda.ops.naive``
normalizes q/k without that intermediate BF16 rounding.

The inputs use slow decay and several chunks, so the state carried across chunk
boundaries contributes to the gate gradients. The checks use relative L2 error
instead of a bound scaled by the largest gradient.
Run from this checkout on a Blackwell GPU, for example:

    PYTHONPATH=. python -B -m pytest -q -p no:cacheprovider \\
        tests/test_group_reduction.py
"""
import math

import pytest
import torch
import torch.nn.functional as F

from _parity_metrics import emit


_KEYS = ('g', 'A_log', 'dt_bias')
_D = 128


@pytest.fixture(scope='module', autouse=True)
def _bounded_reference_threads():
    # Tiny recurrent CPU operations otherwise pay a thread-pool launch per
    # token. Restore the setting so this module does not change other suites.
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def _case(groups, boundaries, seed, *, batch=1, heads=1, qk_heads=None,
          tokens=None, with_state=False):
    rng = torch.Generator().manual_seed(seed)
    qk_heads = heads if qk_heads is None else qk_heads
    assert heads % qk_heads == 0
    if boundaries is not None:
        assert batch == 1
        tokens = boundaries[-1]
    assert tokens is not None
    p = {name: (.3 * torch.randn(batch, tokens, qk_heads, _D, generator=rng)).bfloat16()
         for name in ('q', 'k')}
    p.update(v=(.3 * torch.randn(batch, tokens, heads, _D, generator=rng)).bfloat16(),
             g=.15 * torch.randn(batch, tokens, heads, groups, generator=rng),
             beta=(.5 + .9 * torch.rand(batch, tokens, heads, generator=rng)).bfloat16(),
             A_log=.7 + .5 * torch.rand(heads, generator=rng),
             dt_bias=-4.5 + .4 * torch.randn(heads * groups, generator=rng))
    cot = (torch.randn(batch, tokens, heads, _D, generator=rng)
           / math.sqrt(batch * tokens * heads * _D)).bfloat16()
    h0 = final_cot = None
    if with_state:
        documents = len(boundaries) - 1 if boundaries is not None else batch
        shape = (documents, heads, _D, _D)
        h0 = .2 * torch.randn(shape, generator=rng)
        final_cot = torch.randn(shape, generator=rng) / math.sqrt(math.prod(shape))
    return p, cot, h0, final_cot


def _fp64_reference(p, cot, boundaries, h0=None, final_cot=None):
    batch, tokens, heads, _ = p['v'].shape
    qk_heads = p['q'].shape[2]
    # Match the values the kernels receive, including the BF16 rounding after
    # the FP32 l2norm.  This reference calls no flash_sda code.
    q, k = [(p[name].float() * (p[name].float().square().sum(-1, keepdim=True)
                              + 1e-6).rsqrt()).bfloat16().double()
            .repeat_interleave(heads // qk_heads, dim=2)
            for name in ('q', 'k')]
    v, beta = p['v'].double(), p['beta'].double()
    gate = {name: p[name].double().requires_grad_() for name in _KEYS}
    groups = p['g'].shape[-1]
    log_decay = -gate['A_log'].reshape(1, 1, heads, 1).exp() * F.softplus(
        gate['g'] + gate['dt_bias'].reshape(1, 1, heads, groups))
    decay = log_decay.exp().repeat_interleave(_D // groups, dim=-1)
    initial = h0.double().requires_grad_() if h0 is not None else None
    spans = ([(0, lo, hi) for lo, hi in zip(boundaries, boundaries[1:])]
             if boundaries is not None else [(b, 0, tokens) for b in range(batch)])
    outputs, finals = [], []
    for document, (b, lo, hi) in enumerate(spans):
        state = (initial[document] if initial is not None
                 else torch.zeros(heads, _D, _D, dtype=torch.float64))
        document_outputs = []
        for t in range(lo, hi):
            pre = decay[b, t].unsqueeze(-1) * state
            residual = v[b, t] - (k[b, t].unsqueeze(-1) * pre).sum(-2)
            state = pre + k[b, t].unsqueeze(-1) * (
                beta[b, t].unsqueeze(-1) * residual).unsqueeze(-2)
            document_outputs.append((q[b, t].unsqueeze(-1) * state).sum(-2)
                                    / math.sqrt(_D))
        outputs.append(torch.stack(document_outputs))
        finals.append(state)
    output = (torch.cat(outputs).unsqueeze(0) if boundaries is not None
              else torch.stack(outputs))
    final_state = torch.stack(finals)
    loss = (output * cot.double()).sum()
    if final_cot is not None:
        loss = loss + (final_state * final_cot.double()).sum()
    operands = {**gate, **({'h0': initial} if initial is not None else {})}
    grads = torch.autograd.grad(loss, list(operands.values()))
    return output.detach(), final_state.detach(), dict(zip(operands, grads))


def _relative(actual, expected):
    return (actual.double() - expected.double()).norm() / expected.double().norm().clamp_min(1e-30)


@pytest.mark.parametrize('groups,boundaries,seed,options', [
    pytest.param(8, [0, 512], 260929, {}, id='g8-interior-chunks'),
    pytest.param(1, [0, 257], 260933, {}, id='g1-full-head-sharing'),
    pytest.param(2, [0, 257], 260935, {}, id='g2-interior-chunks'),
    pytest.param(4, [0, 193, 450], 260934, {}, id='g4-packed-ragged'),
    pytest.param(8, [0, 129, 322], 260936, {'heads': 2, 'with_state': True},
                 id='g8-packed-ragged-initial-final-state'),
    # q/k and value head counts are equal here; tests/test_op_paths.py covers
    # GQA (Hg < H).
    pytest.param(4, None, 260937, {'batch': 2, 'heads': 2, 'tokens': 193},
                 id='g4-batched-multihead'),
    # chunk_sda rejects G >= 16, and no test in this repository runs it.
])
def test_group_decay_backward_matches_fp64(groups, boundaries, seed, options, request):
    if not torch.cuda.is_available():
        pytest.skip('FlashSDA requires a CUDA GPU')
    if torch.cuda.get_device_capability()[0] != 10:
        pytest.skip('FlashSDA supports Blackwell sm100 kernels')
    from flash_sda import chunk_sda_fla

    p, cot, h0, final_cot = _case(groups, boundaries, seed, **options)
    pg = {name: value.cuda().requires_grad_(name in _KEYS) for name, value in p.items()}
    h0g = h0.cuda().requires_grad_() if h0 is not None else None
    cu = (torch.tensor(boundaries, device='cuda', dtype=torch.int32)
          if boundaries is not None else None)
    output, final_state = chunk_sda_fla(
        **pg, initial_state=h0g, output_final_state=final_cot is not None,
        use_qk_l2norm_in_kernel=True, use_gate_in_kernel=True,
        safe_gate=False, lower_bound=None, cu_seqlens=cu)
    loss = (output.float() * cot.cuda().float()).sum()
    if final_cot is not None:
        assert final_state is not None
        loss = loss + (final_state.float() * final_cot.cuda()).sum()
    else:
        assert final_state is None
    operands = {name: pg[name] for name in _KEYS}
    if h0g is not None:
        operands['h0'] = h0g
    grads = dict(zip(operands, torch.autograd.grad(loss, list(operands.values()))))
    expected, expected_final, references = _fp64_reference(p, cot, boundaries, h0, final_cot)
    output_error = _relative(output.detach().cpu(), expected)
    metrics = [f'output_l2={float(output_error):.6e}']
    errors = {'output': (output_error, .02)}
    assert torch.isfinite(output).all()
    if final_state is not None:
        assert torch.isfinite(final_state).all()
        final_error = _relative(final_state.detach().cpu(), expected_final)
        metrics.append(f'final_state_l2={float(final_error):.6e}')
        errors['final_state'] = (final_error, .02)

    # Summed scalar/vector gate parameters can nearly cancel even when each raw
    # gate derivative is accurate. Bound their error by the sum of absolute
    # chain-rule contributions, while retaining a strict raw-g vector check.
    heads = p['v'].shape[2]
    z = p['g'].double() + p['dt_bias'].double().reshape(1, 1, heads, groups)
    ref_g = references['g']
    scales = {
        'g': ref_g.norm(),
        'A_log': (ref_g * F.softplus(z) / z.sigmoid()).abs().sum((0, 1, 3)).norm(),
        'dt_bias': ref_g.abs().sum((0, 1)).norm(),
    }
    if h0 is not None:
        scales['h0'] = references['h0'].norm()
    for name, actual in grads.items():
        actual = actual.detach().double().cpu()
        reference = references[name]
        assert torch.isfinite(actual).all(), name
        error = (actual - reference).norm() / scales[name].clamp_min(1e-30)
        errors[name] = (error, .03)
        label = 'component_scaled' if name in ('A_log', 'dt_bias') else 'l2'
        metrics.append(f'{name}_{label}={float(error):.6e}')
        if name in ('A_log', 'dt_bias'):
            metrics.append(f'{name}_ordinary_l2={float(_relative(actual, reference)):.6e}')
    # The shared terminal-summary hook preserves these measurements even for
    # passing tests under pytest capture (no -s needed).
    emit(f'  group_decay {request.node.callspec.id}: ' + ' '.join(metrics))
    for name, (error, tolerance) in errors.items():
        assert error < tolerance, (name, groups, float(error), tolerance)
