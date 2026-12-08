# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
# Copyright (c) 2026 Upstage
# Licensed under The MIT License [see LICENSE for details]
#
# The class interface is derived from ShortConvolution in
# flash-linear-attention (fla/modules/conv/short_conv.py, MIT).

"""``ShortConvolution``, an ``nn.Conv1d`` subclass whose forward and backward run
the causal conv kernels of ``flash_sda.ops.short_conv``.  Only the training
path is implemented; the class docstring gives the interface.
"""

from typing import Optional

import torch
import torch.nn as nn

from flash_sda.ops.short_conv import causal_conv1d_fwd_op


class ShortConvolution(nn.Conv1d):
    """Causal depthwise short convolution for the training path.

    The module subclasses ``nn.Conv1d`` with ``groups=hidden_size``.  Its
    parameters are ``weight`` of shape ``[hidden_size, 1, kernel_size]`` and,
    with ``bias=True``, ``bias`` of shape ``[hidden_size]``.  The forward and
    the backward run the kernels of ``flash_sda.ops.short_conv``.
    ``tests/test_short_conv.py`` loads the state dict of ``ShortConvolution``
    from flash-linear-attention into this module and compares the outputs and
    the gradients of the two.

    Args:
        hidden_size: number of channels.
        kernel_size: number of taps.
        bias: whether the convolution has a bias.  Default ``False``.
        activation: ``"silu"`` (default) or ``"swish"`` applies SiLU to the
            output, and ``None`` applies no activation.  Any other value
            raises ``ValueError``.
        device, dtype: passed to ``nn.Conv1d``.
        **kwargs: accepted and ignored.

    ``forward(x, residual=None, mask=None, cache=None,
    output_final_state=False, cu_seqlens=None, **kwargs)`` takes ``x`` of shape
    ``[B, T, hidden_size]`` and returns ``(y, None)``, where ``y`` has the shape
    and dtype of ``x``.  ``cu_seqlens`` holds the ``N + 1`` cumulative offsets
    of ``N`` sequences packed into one row.  With ``cu_seqlens``, ``B`` must be
    1 and taps do not cross sequence boundaries.  Only the training path is
    implemented: ``forward`` raises ``ValueError`` when ``cache``, ``mask`` or
    ``residual`` is given, when ``output_final_state=True``, or when
    ``cu_seqlens`` is given with ``B != 1``.  ``forward`` ignores ``**kwargs``.
    """

    def __init__(
        self,
        hidden_size: int,
        kernel_size: int,
        bias: bool = False,
        activation: Optional[str] = "silu",
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None,
        **kwargs,
    ):
        super().__init__(
            in_channels=hidden_size,
            out_channels=hidden_size,
            kernel_size=kernel_size,
            groups=hidden_size,
            bias=bias,
            padding=kernel_size - 1,
            device=device,
            dtype=dtype,
        )
        self.hidden_size = hidden_size
        self.activation = None
        if activation is not None:
            if activation not in ("silu", "swish"):
                raise ValueError(
                    "activation must be None, 'silu' or 'swish', "
                    f"got {activation!r}")
            self.activation = activation
        self.backend = "flashsda"

    def forward(
        self,
        x: torch.Tensor,
        residual: Optional[torch.Tensor] = None,
        mask: Optional[torch.Tensor] = None,
        cache: Optional[torch.Tensor] = None,
        output_final_state: bool = False,
        cu_seqlens: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        if (cache is not None or output_final_state or mask is not None
                or residual is not None):
            raise ValueError(
                "only the training path is implemented: cache, mask and "
                "residual must be None and output_final_state must be False")
        y = causal_conv1d_fwd_op(
            x, self.weight.squeeze(1), self.bias,
            self.activation or "", cu_seqlens)
        return y, None
