# 벤치마크 상세

[English](README.md) | 한국어

이 문서는 README의 [커널 벤치마크](../README.ko.md#커널-벤치마크) 절에 있는 표의 측정 방법과 벤치마크 스크립트의 실행 방법을 설명합니다.

## 측정

KDA (FLA), FlashKDA, FlashSDA 세 연산자는 PyTorch 2.13, Triton 3.7.1, TileLang 0.1.11 환경의 한 세션에서 같은 GPU로 쟀고, 연산자마다 프로세스를 따로 띄웠습니다. 표의 값은 두 번 잰 값의 평균이고, 한 번의 측정값은 `triton.testing.do_bench`의 중앙값입니다.

- 각 값은 무작위 입력에서 연산자만 실행한 시간입니다. 각 연산자 호출에는 `q`와 `k`의 L2 정규화와 decay gate의 activation이 들어 있습니다. 모델 layer의 projection과 short convolution은 들어 있지 않습니다. FlashKDA 호출에는 `beta`의 sigmoid도 들어 있습니다. forward 행은 `torch.inference_mode()`에서 연산자를 한 번 호출하는 시간입니다. forward+backward 행은 연산자를 한 번 호출한 뒤 `torch.autograd.grad`로 모든 입력의 gradient를 구하는 시간입니다.
- KDA (FLA)는 PyPI에 배포된 FLA 0.5.1의 chunkwise KDA 커널입니다. `chunk_kda`를 `use_qk_l2norm_in_kernel=True`, `use_gate_in_kernel=True`, `safe_gate=False`, `lower_bound=None`으로 호출했습니다. 뒤의 두 설정에서는 FlashSDA와 마찬가지로 decay에 하한이 없습니다. FLA 문서는 `safe_gate=True` 경로의 throughput이 더 높다고 적고 있습니다. 하지만 이 경로는 decay에 하한이 있어야 쓸 수 있어서 쓰지 않았습니다. FlashSDA와 KDA (FLA)는 decay 해상도뿐 아니라 커널 최적화 수준도 다릅니다. decay에 하한을 가정하지 않으면서 FlashSDA와 같은 수준으로 최적화한 channel-wise 커널과는 비교하지 않았습니다.
- [FlashKDA](https://github.com/MoonshotAI/FlashKDA)는 decay에 하한이 있다고 가정합니다. 공개 repository의 commit `b8a96a6`(2026년 11월 15일)을 빌드해 `flash_kda.fwd`를 `lower_bound=-5.0`으로 호출했습니다. 이 값은 FlashKDA 문서가 이 인자에 적은 범위(-5.0에서 0)에서 가장 느슨한 하한입니다. 2026년 12월 기준으로 FlashKDA의 공개 repository는 forward만 제공합니다.
- Segmentation은 두 표의 1×256k 행에서 FlashSDA 열에만 적용했습니다. FLA에도 segmentation에 해당하는 forward 전용 기능인 intra-card context parallelism이 있습니다(`FLA_INTRACARD_CP`, 기본값은 꺼짐). 이 기능은 `torch.inference_mode()`에서 `cu_seqlens`를 줄 때만 동작합니다. KDA (FLA)를 잴 때는 이 기능을 끈 채로 두었고, 호출에 `cu_seqlens`도 주지 않았습니다.
- 표의 KDA (FLA) 값을 잴 때는 backward를 이루는 커널 가운데 하나(`chunk_kda_bwd_wy_dqkg_fused`)가 FLA의 TileLang 구현으로, 나머지는 Triton 구현으로 실행됐습니다. FLA 0.5.1은 TileLang을 import할 수 있으면 기본 설정에서 이 커널의 TileLang 구현을 고릅니다. 같은 세션에서 `FLA_TILELANG=0`으로 두고 잰 경우에는 backward 전체가 Triton으로 실행됐습니다. `FLA_TILELANG=0`에서 KDA (FLA)의 forward 시간은 기본 설정과 0.1% 미만으로 달랐습니다. 이때 KDA (FLA)의 forward+backward 시간은 12×8k에서 33.26 ms, 24×8k에서 66.16 ms, 1×256k에서 107.9 ms, 2×256k에서 189.8 ms였습니다. 이 시간은 기본 설정의 값보다 7–9% 짧습니다. 따라서 forward+backward 표는 FlashSDA를 FLA의 두 설정 가운데 느린 쪽과 비교합니다. forward+backward에서 FlashSDA는 `FLA_TILELANG=0`으로 실행한 KDA (FLA)보다 8k 두 shape에서 3.0배, 1×256k에서 2.4배, 2×256k에서 2.0배 빨랐습니다. 표에 쓴 기본 설정과 비교하면 FlashSDA는 8k 두 shape에서 3.3배, 1×256k에서 2.6배, 2×256k에서 2.2배 빨랐습니다.
- README 결과 그림의 (b)에는 표에 없는 GQA (FA4)도 있습니다. GQA (FA4)는 grouped-query attention(query head 24개, key-value head 4개)을 쓰는 softmax attention을 FlexAttention의 FlashAttention-4 backend(FA4 4.0.0b19)로 실행한 것입니다. 세 연산자와 같은 세션에서 쟀습니다.

## 스크립트

아래 명령은 repository의 최상위 디렉터리에서 실행합니다.

`benchmark/bench_vs_fla.py`는 KDA (FLA)와 FlashSDA를 표와 같은 방식으로 재지만, 두 연산자를 한 프로세스에서 실행하고 FlashKDA는 재지 않습니다. 표의 값은 이 스크립트가 아니라, 프로세스 하나에서 연산자 하나만 재는 별도 스크립트로 쟀습니다. 이 별도 스크립트는 FlashKDA와 GQA (FA4)도 재며, 이 repository에는 들어 있지 않습니다. 소프트웨어 버전이 같은 다른 B200에서 `bench_vs_fla.py`로 잰 값은 표의 값과도, 위의 `FLA_TILELANG=0` 값과도 차이가 0.5% 이내였습니다. `bench_vs_fla.py`를 실행하려면 FlashSDA가 의존하지 않는 `flash-linear-attention==0.5.1`을 설치합니다.

```bash
pip install flash-linear-attention==0.5.1
python benchmark/bench_vs_fla.py --out results.jsonl
FLA_TILELANG=0 python benchmark/bench_vs_fla.py --out results.jsonl --tag triton    # KDA (FLA)의 backward 전체를 Triton으로
```

`benchmark/bench_sda.py`는 FlashSDA만 측정합니다. forward와 forward+backward를 `FLASHSDA_CP=0`과 `FLASHSDA_CP=auto`에서 각각 잽니다. 아래 첫 명령은 표의 shape에서 FlashSDA를 잽니다.

```bash
python benchmark/bench_sda.py --shapes 12x8192 24x8192 1x262144 2x262144
python benchmark/bench_sda.py --shapes 1x262144 --no-bwd    # forward만
```
