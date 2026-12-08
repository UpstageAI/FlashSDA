# 사용법 상세

[English](usage.md) | 한국어

이 문서는 [README](../README.ko.md)에 싣지 않은 상세를 설명합니다. `chunk_sda`가 계산하는 것, 지원 범위, 환경과 인자에 대한 설명, sequence segmentation, `chunk_sda_fla` adapter, short convolution을 다룹니다.

## `chunk_sda`가 계산하는 것

SDA는 한 head의 key channel `d_k`개를 같은 크기의 group `G`개로 나누고, group마다 decay gate를 하나씩 둡니다.

커널은 시퀀스를 64 토큰 chunk 단위로 처리합니다. 커널이 계산하는 decay exponent는 모두 0 이하이므로 decay factor는 1을 넘지 않습니다. decay가 아무리 강해도 decay factor가 overflow하지 않으므로, 커널은 decay에 하한을 둘 필요가 없습니다.

head 하나의 갱신식은 다음과 같습니다.

```
S_t = (I - b_t k_t k_t^T) Diag(E exp(g_t)) S_{t-1} + b_t k_t v_t^T
g_t = -exp(A_log) * softplus(g_raw_t + dt_bias)        g_t in R^G, g_t <= 0
```

기호의 뜻은 다음과 같습니다.

- `S_t`는 그 head의 `d_k x d_v` state이고, `k_t`와 `v_t`는 step `t`의 key와 value입니다. `k_t`는 L2 정규화돼 있습니다.
- `b_t`(코드의 `beta`)는 갱신에서 `k_t`를 key로 해 저장돼 있던 이전 value를 얼마나 강하게 지우고 `v_t`를 쓸지 정합니다.
- `E`는 group마다 하나인 decay를 그 group의 channel들에 반복해 놓는 `d_k x G` broadcast 행렬입니다.
- `g_raw_t`는 activation을 적용하기 전의 decay gate이고, `A_log`와 `dt_bias`는 gate 파라미터입니다.
- README 첫 그림의 `W_f`는 `g_raw`를 만드는 projection이고, δ는 `dt_bias`입니다.

한 group의 channel들은 decay 하나를 공유하므로, 두 토큰 사이의 decay를 그 group의 query-key 내적 밖으로 묶어 낼 수 있습니다. FlashSDA는 이 성질을 이용해 chunk의 attention 행렬을 group마다 partial GEMM 한 번으로 계산합니다. partial GEMM은 그 group의 channel에 대해서만 합을 구합니다. FlashSDA는 그다음 각 group의 GEMM 출력에서 원소마다 그 원소에 해당하는 두 토큰 사이의 decay를 곱하고, 그 결과를 group에 걸쳐 더합니다. 논문은 GEMM 출력에 decay를 곱하는 이 단계를 post-scale이라고 부릅니다.

## 지원 범위

`chunk_sda`가 지원하는 구성은 다음과 같습니다.

| | 지원 범위 |
| --- | --- |
| `q`, `k`, `v`의 dtype | bf16 (테스트가 다루는 유일한 dtype) |
| head 차원 | `d_k = d_v = 128` |
| group 수 `G` | 1, 2, 4, 8 (테스트가 다루는 값, 8을 기준으로 설계) |
| chunk size (`chunk_size`) | 64 (기본값) |

head 차원, `G`, chunk size에 다른 값을 주면 `ValueError`가 납니다. `q`, `k`, `v`가 fp32이거나 셋의 dtype이 서로 달라도 `ValueError`가 납니다. 연산자는 fp16을 거부하지 않지만, 테스트는 fp16을 다루지 않습니다.

## 환경

- compute capability 10.0(SM100)의 NVIDIA GPU가 필요합니다(예: B200). compute capability가 다른 GPU(10.3인 SM103 포함)나 GPU가 없는 머신에서는 `import flash_sda`가 오류를 냅니다.
- `nvcc`가 들어 있는 CUDA toolkit이 필요합니다. TileLang은 커널을 컴파일할 때 이 toolkit의 `nvcc`를 씁니다. `CUDA_HOME`이나 `CUDA_PATH`가 설정돼 있으면 TileLang은 그 toolkit을 씁니다. 설정돼 있지 않으면 `PATH`부터 `nvcc`를 찾습니다. CUDA 13.2에서 테스트했습니다.
- `triton>=3.0`, `tilelang==0.1.11`, `apache-tvm-ffi==0.1.11` (의존성으로 함께 설치됩니다)

FlashSDA는 테스트에 쓴 버전인 `tilelang==0.1.11`을 고정합니다. 다른 패키지가 쓰는 TileLang 버전이 바뀌지 않도록 FlashSDA를 새 환경에 설치하십시오.

TileLang은 커널 구성마다 처음 쓸 때 컴파일하고 그 뒤로는 컴파일한 커널을 재사용합니다. 그래서 새 구성의 첫 호출은 더 오래 걸립니다.

## `chunk_sda`의 인자

호출 방법과 tensor shape은 README의 [사용법](../README.ko.md#사용법) 절에 있습니다.

- `beta`는 activation을 적용한 값으로 넘깁니다. 논문에서 학습한 1.3B와 35B 모델은 `beta`의 activation으로 sigmoid를 쓰므로 `beta`가 [0, 1]에 있습니다.
- `final_state`의 shape은 `[N, H, d_k, d_v]`이고 dtype은 fp32입니다. `N`은 `cu_seqlens`를 주면 시퀀스의 수이고, 주지 않으면 `B`입니다. `output_final_state=True`가 아니면 `final_state`는 `None`입니다. `initial_state`의 shape도 같으며, 반환된 `final_state`를 `initial_state`로 다시 넘길 수 있습니다.
- `cu_seqlens`는 batch의 한 행에 이어 붙인 시퀀스들의 누적 길이를 담은 1차원 tensor입니다. `B = 1`일 때만 쓸 수 있습니다. 0에서 시작해 `T`에서 끝나야 하고, 빈 시퀀스가 없도록 각 값이 바로 앞 값보다 커야 합니다. 이 조건 가운데 하나라도 어긋나면 연산자가 `ValueError`를 냅니다.

## Sequence segmentation

batch size가 1이면 `chunk_sda`는 긴 시퀀스를 segment로 나누어 병렬로 실행할 수 있습니다. forward와 backward 모두에 해당합니다. `cu_seqlens`를 주면 batch의 한 행에 이어 붙인 시퀀스 가운데 긴 시퀀스를 각각 나눕니다.

환경 변수 `FLASHSDA_CP`가 segmentation을 제어합니다. CP는 context parallelism의 줄임말이며, 보통 긴 시퀀스를 여러 GPU에 나누어 처리하는 방식을 가리킵니다. Segmentation은 이 방식을 GPU 하나 안에서 적용합니다.

- `auto`(기본값)는 시퀀스 길이와 head 수로 적용 여부를 정하는 heuristic을 쓰며, forward와 backward의 기준이 다릅니다.
- `0`은 segmentation을 끕니다.
- `1`은 batch size가 1일 때 heuristic의 판단 없이 segmentation을 켭니다. segment 길이는 이때도 `chunk_sda`가 정하며, segment 하나보다 길지 않은 시퀀스는 나누지 않습니다.

batch size가 1보다 크면 `chunk_sda`는 `FLASHSDA_CP`가 어떤 값이어도 segmentation을 적용하지 않습니다.

Segmentation의 결과는 부동소수점 반올림에서 생기는 차이를 빼면 segmentation을 끈 결과와 같습니다. 논문은 길이 256k의 무작위 입력에서 segmentation을 켠 경우와 끈 경우의 상대 L2 차이가 출력에서 최대 4.4e-3, gradient에서 최대 6.0e-3이라고 보고합니다.

<details>
<summary>차이가 생기는 곳</summary>

segment를 나가는 state는 그 segment에 들어오는 state의 affine 함수입니다. FlashSDA는 segment 경계의 state를 구하기 전에 segment마다 이 함수의 transition operator와 offset을 `k`의 dtype으로 반올림합니다. segment들을 scan할 때도 state를 같은 dtype으로 반올림한 뒤 transition operator와 곱합니다. backward도 state gradient에 같은 반올림을 적용합니다. segmentation을 끈 경로에는 이 반올림 단계가 없습니다.

</details>

## chunk_sda_fla

`chunk_sda_fla`는 [flash-linear-attention](https://github.com/fla-org/flash-linear-attention)(FLA)의 `chunk_kda`를 호출하도록 작성한 코드에서 쓰는 adapter입니다. 다음 조건에서 `chunk_kda`의 keyword 인자를 받습니다.

- gate와 그 bias는 channel로 broadcast하지 않고 group 해상도(`[..., G]`, `[H*G]`)로 넘겨야 합니다.
- `beta`는 이미 activation을 적용한 값이어야 합니다.
- `use_qk_l2norm_in_kernel`과 `use_gate_in_kernel`은 `True`, `safe_gate`는 `False`, `lower_bound`는 `None`이어야 합니다. 다른 값을 주면 `ValueError`가 납니다.
- 무시하면 결과가 달라지는 옵션을 주면, adapter는 그 옵션을 무시하지 않고 `ValueError`를 냅니다. `use_beta_sigmoid_in_kernel=True`, `return_intermediate_states=True`, `cp_context`가 여기에 해당합니다. state를 넘기거나 반환받을 때의 `state_v_first=True`와 그 별칭 `transpose_state_layout=True`도 마찬가지입니다(FlashSDA의 state는 `[N, H, d_k, d_v]`입니다).

adapter는 signature에 이름이 없는 그 밖의 keyword 인자를 무시합니다.

## Short convolution

`ShortConvolution`과 `causal_conv1d`에는 학습용 code path만 구현했습니다. `ShortConvolution`을 호출할 때 `cache`, `mask`, `residual` 가운데 하나를 주거나 `output_final_state=True`를 주면 `ValueError`가 납니다. `ShortConvolution`과 `causal_conv1d` 모두 `activation`이 `None`, `"silu"`, `"swish"` 가운데 하나가 아니면 `ValueError`가 납니다. batch size가 1이 아닌 입력에 `cu_seqlens`를 주어도 마찬가지입니다.
