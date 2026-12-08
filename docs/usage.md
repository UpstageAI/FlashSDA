# Usage details

English | [한국어](usage.ko.md)

This page gives the details that the [README](../README.md) leaves out: what `chunk_sda` computes, the supported configuration, notes on the environment and on the arguments, sequence segmentation, the `chunk_sda_fla` adapter and the short convolution.

## What `chunk_sda` computes

SDA divides the `d_k` key channels of a head into `G` groups of equal size and places one decay gate on each group.

The kernels process a sequence in chunks of 64 tokens. Every decay exponent that the kernels evaluate is at most 0, so no decay factor exceeds 1. Because no decay factor can overflow, no matter how strong the decay, the kernels need no lower bound on the decay.

For one head:

```
S_t = (I - b_t k_t k_t^T) Diag(E exp(g_t)) S_{t-1} + b_t k_t v_t^T
g_t = -exp(A_log) * softplus(g_raw_t + dt_bias)        g_t in R^G, g_t <= 0
```

Here:

- `S_t` is the `d_k x d_v` state of the head, and `k_t` and `v_t` are the key and the value at step `t`. `k_t` is L2-normalized.
- `b_t` (`beta` in the code) sets how strongly the update erases the old value stored under `k_t` and writes `v_t`.
- `E` is the `d_k x G` broadcast matrix that repeats each group's decay over the channels of that group.
- `g_raw_t` is the decay gate before activation, and `A_log` and `dt_bias` are gate parameters.
- In the first figure of the README, `W_f` is the projection that produces `g_raw`, and δ is `dt_bias`.

Because all channels of a group share one decay, the decay between two tokens can be factored out of that group's query-key dot product. FlashSDA uses this to compute the attention matrix of a chunk with one partial GEMM per group. Each partial GEMM sums over only the channels of its group. FlashSDA then scales each entry of a group's GEMM output by the decay between the two tokens of that entry and sums the scaled outputs over the groups. The paper calls this scaling of the GEMM output post-scale.

## Supported configuration

`chunk_sda` supports the following configuration:

| | Supported |
| --- | --- |
| dtype of `q`, `k` and `v` | bf16, the only dtype that the tests cover |
| Head dimensions | `d_k = d_v = 128` |
| Number of groups `G` | 1, 2, 4 or 8, the values that the tests cover (designed for 8) |
| Chunk size (`chunk_size`) | 64, the default |

Any other head dimension, `G` or chunk size raises `ValueError`. So does passing `q`, `k` and `v` in fp32 or with mismatched dtypes. The operator does not reject fp16, but the tests do not cover it.

## Environment

- An NVIDIA GPU with compute capability 10.0 (SM100), for example B200. `import flash_sda` raises an error on a GPU with any other compute capability, including 10.3 (SM103), and on a machine without a GPU.
- A CUDA toolkit with `nvcc`, which TileLang uses to compile the kernels. If `CUDA_HOME` or `CUDA_PATH` is set, TileLang uses that toolkit. Otherwise, it searches for `nvcc`, starting with `PATH`. We tested with CUDA 13.2.
- `triton>=3.0`, `tilelang==0.1.11` and `apache-tvm-ffi==0.1.11` (installed as dependencies)

FlashSDA pins `tilelang==0.1.11`, the version that the tests ran with. Install FlashSDA into a fresh environment so that this pin does not change the TileLang version that other packages need.

TileLang compiles each kernel configuration on first use and reuses the compiled kernel after that, so the first call with a new configuration takes longer.

## Arguments of `chunk_sda`

The [Usage](../README.md#usage) section of the README shows the call and the tensor shapes.

- `beta` is passed after its activation. The 1.3B and 35B models trained in the paper activate `beta` with a sigmoid, so their `beta` lies in [0, 1].
- `final_state` has shape `[N, H, d_k, d_v]` and dtype fp32, where `N` is the number of sequences when `cu_seqlens` is given and `B` otherwise. It is `None` unless `output_final_state=True`. `initial_state` has the same shape, and a returned `final_state` can be passed back as `initial_state`.
- `cu_seqlens` is a 1-D tensor that holds the cumulative lengths of the sequences packed into one batch row. It requires `B = 1`. It must start at 0, end at `T`, and be strictly increasing, so that no sequence is empty. If any of these conditions fails, the operator raises `ValueError`.

## Sequence segmentation

When the batch size is 1, `chunk_sda` can split a long sequence into segments that run in parallel, in both the forward and the backward pass. With `cu_seqlens`, it splits each long sequence of the row.

The environment variable `FLASHSDA_CP` controls segmentation. CP stands for context parallelism, which usually means splitting a long sequence across GPUs. Segmentation applies this splitting within one GPU.

- `auto` (default) uses a heuristic on the sequence lengths and the number of heads to decide whether to segment, with different thresholds for the forward and the backward pass.
- `0` turns segmentation off.
- `1` turns segmentation on at batch size 1, bypassing the heuristic. `chunk_sda` still chooses the segment length itself, and a sequence no longer than one segment runs as a single segment.

When the batch size is larger than 1, `chunk_sda` does not apply segmentation for any value of `FLASHSDA_CP`.

Segmentation is exact up to floating-point rounding. The paper reports that, on random inputs of length 256k, the relative L2 difference between the results with segmentation on and off is at most 4.4e-3 for the output and at most 6.0e-3 for the gradients.

<details>
<summary>Where the difference comes from</summary>

The state that leaves a segment is an affine function of the state that enters it. Before FlashSDA computes the state at each segment boundary, it rounds each segment's transition operator and offset to the dtype of `k`. The scan over the segments also rounds the state to that dtype before multiplying it by the transition operator. The backward pass applies the same rounding to the gradient of the state. The path without segmentation has no such rounding step.

</details>

## chunk_sda_fla

`chunk_sda_fla` is an adapter for call sites written for `chunk_kda` in [flash-linear-attention](https://github.com/fla-org/flash-linear-attention) (FLA). It accepts the keyword arguments of `chunk_kda` under these conditions:

- The gate and its bias must be passed at group resolution (`[..., G]` and `[H*G]`), not broadcast to channels.
- `beta` must already be activated.
- `use_qk_l2norm_in_kernel` and `use_gate_in_kernel` must be `True`, `safe_gate` must be `False`, and `lower_bound` must be `None`. Other values raise `ValueError`.
- The adapter raises `ValueError` for options that would change the result if it ignored them: `use_beta_sigmoid_in_kernel=True`, `return_intermediate_states=True` and a `cp_context`. The same holds for `state_v_first=True` or its alias `transpose_state_layout=True` when a state is passed in or returned (FlashSDA states are `[N, H, d_k, d_v]`).

The adapter ignores any other keyword argument that its signature does not name.

## Short convolution

`ShortConvolution` and `causal_conv1d` implement only the training path. `ShortConvolution` raises `ValueError` when `cache`, `mask` or `residual` is given or when `output_final_state=True`. Both also raise `ValueError` for an `activation` other than `None`, `"silu"` or `"swish"`, and when `cu_seqlens` is given for an input whose batch size is not 1.
