# FlashSDA

English | [한국어](README.ko.md)

FlashSDA is a set of GPU kernels for **Solar Delta Attention (SDA)**, a delta-rule linear attention that places one decay gate on each group of key channels.

- **Speed**: on a B200, forward+backward on 12 sequences of 8k tokens ran about 3× faster with FlashSDA than with the Kimi Delta Attention (KDA) kernel of [flash-linear-attention](https://github.com/fla-org/flash-linear-attention) ([Results](#results)).
- **Training and prefill**: FlashSDA provides fused forward and backward SDA kernels written in [TileLang](https://github.com/tile-ai/tilelang), and has no decode kernel.
- **Hardware**: the kernels run only on NVIDIA GPUs with compute capability 10.0 (SM100), for example B200.

Paper: [Solar Delta Attention: Channel-Grouped Decay Gates for Chunkwise Delta-Rule Linear Attention](https://arxiv.org/abs/2612.08728) (arXiv:2612.08728)

<p align="center">
  <img src="assets/fig_gate_axis_en.png" width="720" alt="Decay gates of GDN, SDA and KDA over the key channels of one head">
</p>

<p align="center"><em>For readability, the three top panels are drawn at reduced scale, with 16 key channels per head and, for SDA, 2 groups.</em></p>

## Introduction

Recent linear attention models keep past context in a fixed-size state, and a decay gate sets how much of the state is kept at each step. The table compares [Gated DeltaNet](https://arxiv.org/abs/2412.06464) (GDN), [Kimi Delta Attention](https://arxiv.org/abs/2510.26692) (KDA), [Kimi K3](https://arxiv.org/abs/2607.24653)'s attention and SDA.

| | Decay gate | Decay resolution | Attention matrix | Decay lower bound |
| --- | --- | --- | --- | --- |
| GDN | 1 per head | 1 | GEMM | no |
| KDA | 1 per channel | 128 | GEMM + elementwise | no |
| Kimi K3 | 1 per channel | 128 | GEMM | yes |
| **SDA** | 1 per group | 8 | GEMM | no |

Kimi K3 places a lower bound on the decay of KDA and so computes the whole attention matrix with matrix multiplication (GEMM), but the bound limits how much the state can decay in one step. Unlike Kimi K3, SDA places no lower bound on the decay. Instead, it divides the key channels of a head into `G = 8` groups, which lowers the decay resolution from 128 to 8 and lets it compute the whole attention matrix with GEMM. On 1.3B models trained on public data, SDA's training loss was within 0.1% of KDA's in all three seeds despite the lower decay resolution ([Results](#results)).

This repository provides:

- `chunk_sda`, the chunkwise SDA operator with forward and backward kernels. It covers training, and its forward pass alone covers prefill. The repository has no decode kernel.
- Sequence segmentation inside `chunk_sda`: at batch size 1, a long sequence can be split into segments that run in parallel on one GPU.
- `chunk_sda_fla`, an adapter for call sites written for `chunk_kda` in [flash-linear-attention](https://github.com/fla-org/flash-linear-attention) (FLA).
- `ShortConvolution` and `causal_conv1d`, which provide a causal depthwise short convolution with forward and backward kernels.

## Requirements

- An NVIDIA GPU with compute capability 10.0 (SM100), for example B200
- A CUDA toolkit with `nvcc` (tested with CUDA 13.2)
- Python 3.10 or above
- PyTorch 2.8 or above

## Installation

```bash
git clone https://github.com/UpstageAI/FlashSDA.git
cd FlashSDA
pip install -e .
```

## Usage

```python
from flash_sda import chunk_sda

o, final_state = chunk_sda(
    q, k, v,              # [B, T, H, 128] bf16; q and k are L2-normalized inside the operator
    g_raw,                # [B, T, H, G]   decay gate before activation
    beta,                 # [B, T, H]      after activation
    A_log, dt_bias,       # [H], [H*G]     fp32 gate parameters; both receive gradients
    initial_state=None,   # [N, H, 128, 128] or None; N = number of sequences
    output_final_state=True,
    cu_seqlens=None,      # packed variable-length input (requires B = 1)
)
```

`chunk_sda` requires `d_k = d_v = 128`, chunk size 64 and `G` of 1, 2, 4 or 8, and the tests cover only bf16 for `q`, `k` and `v`. [docs/usage.md](docs/usage.md) describes what `chunk_sda` computes, the supported configuration, the environment, the arguments, sequence segmentation (`FLASHSDA_CP`), the `chunk_sda_fla` adapter and the short convolution.

## Tests

```bash
pip install -e ".[dev]"
python -m pytest tests/test_op.py -v
```

## Results

<p align="center">
  <img src="assets/fig_results_summary_en.png" width="100%" alt="Training loss, kernel runtime and training wall-clock time of SDA compared with KDA">
</p>

<p align="center"><em>Results from the paper: (a) training loss of 1.3B models relative to KDA, (b) kernel runtime for forward+backward at 12×8k on a B200, and (c) training wall-clock time of a 35B hybrid model relative to KDA.</em></p>

### Kernel benchmark

The tables compare FlashSDA with KDA (FLA), the KDA kernel of flash-linear-attention 0.5.1, and with [FlashKDA](https://github.com/MoonshotAI/FlashKDA). As of December 2026, FlashKDA's public repository provides only the forward pass. We ran FlashKDA with a lower bound on the decay (`lower_bound=-5.0`). The tables give kernel runtime in ms on a single B200 in bf16, with `H = 24`, `d_k = d_v = 128` and, for FlashSDA, `G = 8`. Each shape is given as batch × sequence length.

**Forward**

| shape | KDA (FLA) | FlashKDA | FlashSDA |
| --- | --- | --- | --- |
| 12×8k | 6.64 | **2.18** | 3.25 |
| 24×8k | 13.12 | **4.35** | 6.38 |
| 1×256k | 24.6 | 22.4 | **12.8** † |
| 2×256k | 39.8 | 24.9 | **23.7** |

**Forward+backward**

| shape | KDA (FLA) | FlashSDA | speedup over KDA (FLA) |
| --- | --- | --- | --- |
| 12×8k | 36.37 | **10.98** | 3.3× |
| 24×8k | 72.40 | **21.81** | 3.3× |
| 1×256k | 116.5 | **45.4** † | 2.6× |
| 2×256k | 206.2 | **95.4** | 2.2× |

† with [sequence segmentation](docs/usage.md#sequence-segmentation).

[benchmark/README.md](benchmark/README.md) gives the measurement method, the settings of each operator, the forward+backward times of KDA (FLA) with `FLA_TILELANG=0` and the benchmark scripts.

## Roadmap

This release does not include the vLLM and SGLang plugins described in the paper. The plugins make vLLM and SGLang run FlashSDA as the prefill kernel of SDA layers without modifying the source of either framework. We plan to release the plugins in a later update.

## Acknowledgements

FlashSDA takes the `ShortConvolution` interface and several utility functions from [flash-linear-attention](https://github.com/fla-org/flash-linear-attention), and it builds its SDA kernels and sequence segmentation on the code of [FlashQLA](https://github.com/QwenLM/FlashQLA) 0.1.1.

## License

FlashSDA is released under the MIT License. See [LICENSE](LICENSE).

## Citation

```bibtex
@article{sda2026,
  title   = {Solar Delta Attention: Channel-Grouped Decay Gates for Chunkwise Delta-Rule Linear Attention},
  author  = {Kim, Sanghoon and Cho, Han-Cheol and Joo, Sehwan and Kang, Seunggu and Kim, Taesung and Kim, Yunsu and Song, Wonho and Yang, Seonghoon},
  journal = {arXiv preprint arXiv:2612.08728},
  year    = {2026}
}
```
