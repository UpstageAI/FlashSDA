# Copyright (c) 2026 Upstage
# Licensed under The MIT License [see LICENSE for details]

"""Inputs that the kernels would mis-handle without an error are rejected at the
entry points.

``chunk_sda`` raises for a chunk size other than 64, for a group count other
than 1, 2, 4 or 8, for a q/k head count that does not divide the value head
count, and for dtypes and shapes that the kernels do not support.
``chunk_sda_fla`` raises for the ``chunk_kda`` options of
flash-linear-attention that would change the result.  ``ShortConvolution`` and
``causal_conv1d`` raise for an unknown activation, for ``cu_seqlens`` with a
batch size other than 1, and for the arguments of the paths that they do not
implement.  Every check raises ``ValueError``, so it also runs under
``python -O``, and runs before any kernel, so the inputs here are small.

    pytest -q tests/test_input_checks.py
"""

import pytest
import torch

import flash_sda

DEVICE = "cuda"
B, T, H, D, G = 1, 128, 2, 128, 8


def make(hg=H):
    torch.manual_seed(0)
    q = torch.randn(B, T, hg, D, device=DEVICE, dtype=torch.bfloat16)
    k = torch.randn(B, T, hg, D, device=DEVICE, dtype=torch.bfloat16)
    v = torch.randn(B, T, H, D, device=DEVICE, dtype=torch.bfloat16)
    g = torch.randn(B, T, H, G, device=DEVICE, dtype=torch.bfloat16)
    beta = torch.sigmoid(torch.randn(B, T, H, device=DEVICE)).to(torch.bfloat16)
    A_log = torch.full((H,), -2.0, device=DEVICE)
    dt_bias = torch.zeros(H * G, device=DEVICE)
    return q, k, v, g, beta, A_log, dt_bias


@pytest.mark.parametrize("chunk_size", [32, 128])
def test_chunk_size_other_than_64_raises(chunk_size):
    with pytest.raises(ValueError, match="chunk_size must be 64"):
        flash_sda.chunk_sda(*make(), chunk_size=chunk_size)


@pytest.mark.parametrize("groups", [16, 32, 64])
def test_group_count_outside_the_tested_values_raises(groups):
    args = list(make())
    args[3] = torch.randn(B, T, H, groups, device=DEVICE, dtype=torch.bfloat16)
    args[6] = torch.zeros(H * groups, device=DEVICE)
    with pytest.raises(ValueError, match="G must be 1, 2, 4 or 8"):
        flash_sda.chunk_sda(*args)


def test_qk_heads_that_do_not_divide_value_heads_raise():
    args = list(make())
    v = torch.randn(B, T, 3, D, device=DEVICE, dtype=torch.bfloat16)
    args[2] = v
    with pytest.raises(ValueError, match="must divide"):
        flash_sda.chunk_sda(*args)


def test_adapter_rejects_beta_sigmoid_in_kernel():
    with pytest.raises(ValueError, match="use_beta_sigmoid_in_kernel"):
        flash_sda.chunk_sda_fla(*make(), use_beta_sigmoid_in_kernel=True)


def test_adapter_rejects_intermediate_states():
    with pytest.raises(ValueError, match="return_intermediate_states"):
        flash_sda.chunk_sda_fla(*make(), return_intermediate_states=True)


def test_adapter_rejects_state_v_first_with_states():
    with pytest.raises(ValueError, match="state_v_first"):
        flash_sda.chunk_sda_fla(*make(), output_final_state=True, state_v_first=True)
    state = torch.zeros(B, H, D, D, device=DEVICE)
    with pytest.raises(ValueError, match="state_v_first"):
        flash_sda.chunk_sda_fla(*make(), initial_state=state, state_v_first=True)
    # the deprecated alias of state_v_first in flash-linear-attention
    with pytest.raises(ValueError, match="state_v_first"):
        flash_sda.chunk_sda_fla(*make(), output_final_state=True,
                                transpose_state_layout=True)


def test_adapter_rejects_cp_context():
    with pytest.raises(ValueError, match="cp_context"):
        flash_sda.chunk_sda_fla(*make(), cp_context=object())


def test_adapter_accepts_flags_that_do_not_change_the_result():
    """Without states the layout flag has no effect, and a False flag asks for
    what the adapter already does, so both calls match the plain call."""
    args = make()
    ref, _ = flash_sda.chunk_sda_fla(*args)
    out, state = flash_sda.chunk_sda_fla(
        *args, state_v_first=True, use_beta_sigmoid_in_kernel=False,
        return_intermediate_states=False, allow_neg_eigval=False, cp_context=None)
    assert state is None
    assert torch.equal(out, ref)


@pytest.mark.parametrize("index", [0, 1, 2])
def test_operand_that_is_not_4d_raises(index):
    args = list(make())
    args[index] = args[index][:, :, 0]
    with pytest.raises(ValueError, match="must be 4-D"):
        flash_sda.chunk_sda(*args)


def test_operands_of_different_dtypes_raise():
    args = list(make())
    args[2] = args[2].to(torch.float16)
    with pytest.raises(ValueError, match="same dtype"):
        flash_sda.chunk_sda(*args)


def test_float32_operands_raise():
    args = list(make())
    args[:3] = [t.float() for t in args[:3]]
    args[4] = args[4].float()
    with pytest.raises(ValueError, match="must not be float32"):
        flash_sda.chunk_sda(*args)


def test_q_and_k_of_different_shapes_raise():
    args = list(make())
    args[0] = args[0][:, : T // 2]
    with pytest.raises(ValueError, match="same shape"):
        flash_sda.chunk_sda(*args)


@pytest.mark.parametrize("width", [64, 256])
def test_width_other_than_128_raises(width):
    args = list(make())
    args[0] = torch.randn(B, T, H, width, device=DEVICE, dtype=torch.bfloat16)
    args[1] = torch.randn(B, T, H, width, device=DEVICE, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="must be 128"):
        flash_sda.chunk_sda(*args)
    args = list(make())
    args[2] = torch.randn(B, T, H, width, device=DEVICE, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="must be 128"):
        flash_sda.chunk_sda(*args)


def test_gate_that_is_not_4d_raises():
    args = list(make())
    args[3] = args[3][..., 0]
    with pytest.raises(ValueError, match="g must be"):
        flash_sda.chunk_sda(*args)


@pytest.mark.parametrize("batch,tokens", [(2, T), (1, T - 1)])
def test_packed_gate_must_match_query_batch_and_length(batch, tokens):
    args = list(make())
    args[3] = torch.zeros(batch, tokens, H, G, dtype=torch.bfloat16, device=DEVICE)
    cu = torch.tensor([0, T], device=DEVICE)
    with pytest.raises(ValueError, match="batch size and sequence length"):
        flash_sda.chunk_sda(*args, cu_seqlens=cu)


def test_beta_of_another_dtype_raises():
    args = list(make())
    args[4] = args[4].to(torch.float16)
    with pytest.raises(ValueError, match="dtype of beta"):
        flash_sda.chunk_sda(*args)


@pytest.mark.parametrize("flag", ["use_qk_l2norm_in_kernel", "use_gate_in_kernel"])
def test_adapter_rejects_a_false_kernel_flag(flag):
    with pytest.raises(ValueError, match="must be True"):
        flash_sda.chunk_sda_fla(*make(), **{flag: False})


@pytest.mark.parametrize("option", [{"safe_gate": True}, {"lower_bound": -5.0}])
def test_adapter_rejects_a_gate_lower_bound(option):
    with pytest.raises(ValueError, match="safe_gate and lower_bound"):
        flash_sda.chunk_sda_fla(*make(), **option)


def test_short_convolution_rejects_an_unknown_activation():
    with pytest.raises(ValueError, match="activation must be"):
        flash_sda.ShortConvolution(8, 4, activation="gelu")
    x = torch.randn(1, 16, 8, device=DEVICE, dtype=torch.bfloat16)
    weight = torch.randn(8, 4, device=DEVICE, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="activation must be"):
        flash_sda.causal_conv1d(x, weight, activation="gelu")


@pytest.mark.parametrize("option", [
    {"cache": "state"}, {"mask": "mask"}, {"residual": "residual"},
    {"output_final_state": True},
])
def test_short_convolution_rejects_the_arguments_of_other_paths(option):
    conv = flash_sda.ShortConvolution(8, 4).to(DEVICE, torch.bfloat16)
    x = torch.randn(1, 16, 8, device=DEVICE, dtype=torch.bfloat16)
    option = {name: (x if isinstance(value, str) else value)
              for name, value in option.items()}
    with pytest.raises(ValueError, match="training path"):
        conv(x, **option)


def test_short_convolution_rejects_cu_seqlens_with_a_batch():
    conv = flash_sda.ShortConvolution(8, 4).to(DEVICE, torch.bfloat16)
    x = torch.randn(2, 16, 8, device=DEVICE, dtype=torch.bfloat16)
    cu = torch.tensor([0, 8, 16], dtype=torch.int32, device=DEVICE)
    with pytest.raises(ValueError, match="batch size must be 1"):
        conv(x, cu_seqlens=cu)
    weight = torch.randn(8, 4, device=DEVICE, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="batch size must be 1"):
        flash_sda.causal_conv1d(x, weight, cu_seqlens=cu)
