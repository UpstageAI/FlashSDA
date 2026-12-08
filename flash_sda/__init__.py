# Copyright (c) 2026 The Qwen team, Alibaba Group.
# Copyright (c) 2026 Upstage
# Licensed under The MIT License [see LICENSE for details]

"""FlashSDA: fused TileLang kernels for Solar Delta Attention (SDA) on sm100.

For one head, SDA updates the state ``S_t`` as

    S_t = (I - b_t k_t k_t^T) Diag(E exp(g_t)) S_{t-1} + b_t k_t v_t^T
    g_t = -exp(A_log) * softplus(g_raw_t + dt_bias)        g_t in R^G, g_t <= 0

``k_t`` is the l2-normalized key and ``b_t`` is ``beta``.  ``E`` repeats each of
the G group decays over its DK/G contiguous key channels.  In this recurrence,
G = 1 is the head-wise scalar decay of Gated DeltaNet (GDN) and G = DK is the
channel-wise decay of Kimi Delta Attention (KDA).  The kernels require
DK = DV = 128, and ``chunk_sda`` accepts G = 1, 2, 4 or 8.

``chunk_sda`` is the chunkwise operator, with forward and backward kernels.
``chunk_sda_fla`` is an adapter for call sites written for ``chunk_kda`` in
flash-linear-attention.

``ShortConvolution`` and ``causal_conv1d`` are a causal depthwise short
convolution with forward and backward Triton kernels.  They cover the training
path only: they have no conv-state cache and no initial or final state.

Importing the package raises ``ValueError`` when the GPU compute capability
that TileLang reports is not 10.0 (sm100).
"""

from .modules import ShortConvolution
from .ops import chunk_sda, chunk_sda_fla
from .ops.short_conv import causal_conv1d

__version__ = "0.1.0"

__all__ = [
    "chunk_sda",
    "chunk_sda_fla",
    "ShortConvolution",
    "causal_conv1d",
    "__version__",
]
