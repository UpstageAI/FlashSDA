# Benchmark details

English | [한국어](README.ko.md)

This page describes how we produced the tables in the [Kernel benchmark](../README.md#kernel-benchmark) section of the README and how to run the benchmark scripts.

## Measurement

We timed KDA (FLA), FlashKDA and FlashSDA, the three operators in the tables, in one session on one GPU, each in its own process. We used PyTorch 2.13, Triton 3.7.1 and TileLang 0.1.11. Each value in the tables is the mean of two measurements, and each measurement is the median from `triton.testing.do_bench`.

- We timed each operator alone, on random inputs. Each call includes the L2 normalization of `q` and `k` and the activation of the decay gate, but not the projections or the short convolution of a model layer. The FlashKDA call also applies the sigmoid to `beta`. For the forward rows, we timed one call under `torch.inference_mode()`. For the forward+backward rows, we timed one call followed by `torch.autograd.grad` with respect to all inputs.
- KDA (FLA) is the chunkwise KDA kernel of the PyPI release of FLA 0.5.1. We called `chunk_kda` with `use_qk_l2norm_in_kernel=True`, `use_gate_in_kernel=True`, `safe_gate=False` and `lower_bound=None`. The last two settings leave the decay without a lower bound, as in FlashSDA. FLA documents its `safe_gate=True` path as having higher throughput, but that path requires a lower bound, so we did not use it. FlashSDA and KDA (FLA) differ in the level of kernel optimization as well as in decay resolution. We did not compare FlashSDA against a channel-wise kernel that has no lower bound and is optimized to the same level as FlashSDA.
- [FlashKDA](https://github.com/MoonshotAI/FlashKDA) assumes a lower bound on the decay. We built commit `b8a96a6` (November 15, 2026) of its public repository and called `flash_kda.fwd` with `lower_bound=-5.0`, the loosest bound in the range of -5.0 to 0 that FlashKDA documents for this argument. As of December 2026, FlashKDA's public repository provides only the forward pass.
- Segmentation is applied only to the FlashSDA values in the two 1×256k rows. FLA has its own forward-only counterpart of segmentation, intra-card context parallelism (`FLA_INTRACARD_CP`, off by default). It runs only under `torch.inference_mode()` with `cu_seqlens`. We left it off when timing KDA (FLA), and our calls passed no `cu_seqlens`.
- In the tables, one kernel of the KDA (FLA) backward pass, `chunk_kda_bwd_wy_dqkg_fused`, ran in FLA's TileLang implementation and the others in Triton. By default, FLA 0.5.1 selects the TileLang implementation of that kernel when TileLang can be imported. In the same session, with `FLA_TILELANG=0`, the entire backward pass ran in Triton. With this setting, the forward times of KDA (FLA) changed by less than 0.1%. Forward+backward of KDA (FLA) then took 33.26 ms at 12×8k, 66.16 ms at 24×8k, 107.9 ms at 1×256k and 189.8 ms at 2×256k. These times are 7 to 9% shorter than with the default setting, so the forward+backward table compares FlashSDA with the slower of the two FLA settings. In forward+backward, FlashSDA ran 3.0× faster than KDA (FLA) with `FLA_TILELANG=0` at each 8k shape, 2.4× faster at 1×256k and 2.0× faster at 2×256k. Against KDA (FLA) with the default setting, which the tables use, FlashSDA ran 3.3× faster at each 8k shape, 2.6× faster at 1×256k and 2.2× faster at 2×256k.
- Panel (b) of the results figure in the README also shows GQA (FA4), which is not in the tables. GQA (FA4) is softmax grouped-query attention (24 query heads and 4 key-value heads), run with the FlashAttention-4 backend of FlexAttention (FA4 4.0.0b19). We timed it in the same session as the three operators.

## Scripts

Run the commands below from the root of the repository.

`benchmark/bench_vs_fla.py` times KDA (FLA) and FlashSDA with the same method that we used for the tables, but it runs both operators in one process and does not time FlashKDA. We did not produce the tables with this script. We produced them with a separate script that times one operator per process and that also times FlashKDA and GQA (FA4). That script is not in this repository. On a second B200 with the same software, the values from `bench_vs_fla.py` were within 0.5% of the values in the tables and of the `FLA_TILELANG=0` values above. To run `bench_vs_fla.py`, install `flash-linear-attention==0.5.1`, which FlashSDA does not depend on:

```bash
pip install flash-linear-attention==0.5.1
python benchmark/bench_vs_fla.py --out results.jsonl
FLA_TILELANG=0 python benchmark/bench_vs_fla.py --out results.jsonl --tag triton    # entire backward of KDA (FLA) in Triton
```

`benchmark/bench_sda.py` measures only FlashSDA, in the forward pass and in forward+backward, each with `FLASHSDA_CP=0` and with `FLASHSDA_CP=auto`. The first command below runs the benchmark at the shapes of the tables:

```bash
python benchmark/bench_sda.py --shapes 12x8192 24x8192 1x262144 2x262144
python benchmark/bench_sda.py --shapes 1x262144 --no-bwd    # forward only
```
