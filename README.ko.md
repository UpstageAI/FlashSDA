# FlashSDA

[English](README.md) | 한국어

FlashSDA는 **Solar Delta Attention**(SDA)용 GPU 커널입니다. SDA는 key channel group마다 decay gate를 하나씩 두는 delta-rule linear attention입니다.

- **속도**: B200에서 8k 토큰 시퀀스 12개의 forward+backward는 FlashSDA가 [flash-linear-attention](https://github.com/fla-org/flash-linear-attention)의 Kimi Delta Attention(KDA) 커널보다 약 3배 빨랐습니다([결과](#결과)).
- **학습과 prefill**: [TileLang](https://github.com/tile-ai/tilelang)으로 작성한 SDA의 fused forward·backward 커널입니다. decode 커널은 없습니다.
- **하드웨어**: 커널은 compute capability 10.0(SM100)의 NVIDIA GPU(예: B200)에서만 동작합니다.

논문: [Solar Delta Attention: Channel-Grouped Decay Gates for Chunkwise Delta-Rule Linear Attention](https://arxiv.org/abs/2612.08728) (arXiv:2612.08728)

<p align="center">
  <img src="assets/fig_gate_axis_ko.png" width="720" alt="한 head의 key channel에 놓인 GDN, SDA, KDA의 decay gate">
</p>

<p align="center"><em>그림 위쪽의 세 패널은 보기 쉽게 head당 key channel 16개, SDA의 group 2개로 줄여 그렸습니다.</em></p>

## 소개

최근의 linear attention은 지나간 문맥을 고정 크기의 state에 담고, decay gate로 step마다 state를 얼마나 남길지 정합니다. 아래 표는 [Gated DeltaNet](https://arxiv.org/abs/2412.06464)(GDN), [Kimi Delta Attention](https://arxiv.org/abs/2510.26692)(KDA), [Kimi K3](https://arxiv.org/abs/2607.24653)의 attention과 SDA를 비교합니다.

| | decay gate | decay 해상도 | attention 행렬 계산 | decay 하한 |
| --- | --- | --- | --- | --- |
| GDN | head당 1개 | 1 | GEMM | X |
| KDA | channel당 1개 | 128 | GEMM + elementwise | X |
| Kimi K3 | channel당 1개 | 128 | GEMM | O |
| **SDA** | group당 1개 | 8 | GEMM | X |

Kimi K3는 KDA의 decay에 하한을 두어 attention 행렬을 전부 행렬 곱(GEMM)으로 계산하지만, 그 하한이 state가 한 step에 감쇠할 수 있는 폭을 제한합니다. SDA는 Kimi K3와 달리 decay에 하한을 두지 않습니다. 대신 한 head의 key channel을 group `G = 8`개로 묶어 decay 해상도를 128에서 8로 낮춰 attention 행렬 전체를 GEMM으로 계산합니다. 해상도를 낮췄는데도, 공개 데이터로 학습한 1.3B 모델에서 SDA와 KDA의 training loss 차이는 세 seed 모두에서 0.1% 이내였습니다([결과](#결과)).

이 repository가 제공하는 것은 다음과 같습니다.

- `chunk_sda`: forward와 backward 커널을 갖춘 chunkwise SDA 연산자입니다. 학습에 쓸 수 있고, forward만으로 prefill에 쓸 수 있습니다. 이 repository에는 decode 커널이 없습니다.
- `chunk_sda` 안의 sequence segmentation: batch size가 1일 때 긴 시퀀스를 segment로 나누어 GPU 하나에서 병렬로 실행할 수 있습니다.
- `chunk_sda_fla`: [flash-linear-attention](https://github.com/fla-org/flash-linear-attention)(FLA)의 `chunk_kda`를 호출하도록 작성한 코드에서 쓰는 adapter입니다.
- `ShortConvolution`과 `causal_conv1d`: forward와 backward 커널을 갖춘 causal depthwise short convolution입니다.

## 요구 사항

- compute capability 10.0(SM100)의 NVIDIA GPU (예: B200)
- `nvcc`가 들어 있는 CUDA toolkit (CUDA 13.2에서 테스트)
- Python 3.10 이상
- PyTorch 2.8 이상

## 설치

```bash
git clone https://github.com/UpstageAI/FlashSDA.git
cd FlashSDA
pip install -e .
```

## 사용법

```python
from flash_sda import chunk_sda

o, final_state = chunk_sda(
    q, k, v,              # [B, T, H, 128] bf16. q와 k는 연산자 안에서 L2 정규화
    g_raw,                # [B, T, H, G]   activation 전의 decay gate
    beta,                 # [B, T, H]      activation 후의 값
    A_log, dt_bias,       # [H], [H*G]     fp32 gate 파라미터. 둘 다 gradient를 받음
    initial_state=None,   # [N, H, 128, 128] 또는 None. N은 시퀀스 수
    output_final_state=True,
    cu_seqlens=None,      # 여러 시퀀스를 이어 붙인 가변 길이 입력 (B = 1 필요)
)
```

`chunk_sda`는 `d_k = d_v = 128`, chunk size 64, 그리고 1, 2, 4, 8 가운데 하나인 `G`를 요구하며, 테스트는 `q`, `k`, `v`의 dtype으로 bf16만 다룹니다. `chunk_sda`가 계산하는 것, 지원 범위, 환경, 인자, sequence segmentation(`FLASHSDA_CP`), `chunk_sda_fla` adapter, short convolution은 [docs/usage.ko.md](docs/usage.ko.md)에서 설명합니다.

## 테스트

```bash
pip install -e ".[dev]"
python -m pytest tests/test_op.py -v
```

## 결과

<p align="center">
  <img src="assets/fig_results_summary_ko.png" width="100%" alt="KDA와 견준 SDA의 training loss, 커널 시간, 학습 실행 시간">
</p>

<p align="center"><em>논문의 결과입니다. (a) 1.3B 모델의 KDA 대비 training loss, (b) B200에서 잰 12×8k forward+backward의 커널 시간, (c) 35B hybrid 모델의 KDA 대비 학습 실행 시간(wall-clock time)입니다.</em></p>

### 커널 벤치마크

아래 표는 FlashSDA를 KDA (FLA)와 [FlashKDA](https://github.com/MoonshotAI/FlashKDA)에 견줍니다. KDA (FLA)는 flash-linear-attention 0.5.1의 KDA 커널입니다. 2026년 12월 기준으로 FlashKDA의 공개 repository는 forward만 제공합니다. FlashKDA는 decay에 하한(`lower_bound=-5.0`)을 두고 실행했습니다. 값은 B200 한 장에서 bf16으로 잰 커널 실행 시간(ms)입니다. 조건은 `H = 24`, `d_k = d_v = 128`이고, FlashSDA는 `G = 8`로 실행했습니다. shape은 batch × 시퀀스 길이로 적었습니다.

**Forward**

| shape | KDA (FLA) | FlashKDA | FlashSDA |
| --- | --- | --- | --- |
| 12×8k | 6.64 | **2.18** | 3.25 |
| 24×8k | 13.12 | **4.35** | 6.38 |
| 1×256k | 24.6 | 22.4 | **12.8** † |
| 2×256k | 39.8 | 24.9 | **23.7** |

**Forward+backward**

| shape | KDA (FLA) | FlashSDA | KDA (FLA) 대비 speedup |
| --- | --- | --- | --- |
| 12×8k | 36.37 | **10.98** | 3.3× |
| 24×8k | 72.40 | **21.81** | 3.3× |
| 1×256k | 116.5 | **45.4** † | 2.6× |
| 2×256k | 206.2 | **95.4** | 2.2× |

† [sequence segmentation](docs/usage.ko.md#sequence-segmentation)을 적용한 값입니다.

측정 방법, 연산자별 설정, `FLA_TILELANG=0`에서 잰 KDA (FLA)의 forward+backward 시간, 벤치마크 스크립트는 [benchmark/README.ko.md](benchmark/README.ko.md)에 있습니다.

## 로드맵

이번 공개에는 논문에 기술한 vLLM과 SGLang plugin이 들어 있지 않습니다. 이 plugin은 두 프레임워크의 소스를 수정하지 않고 vLLM과 SGLang이 SDA layer의 prefill 커널로 FlashSDA를 실행하게 합니다. 이후 업데이트에서 공개할 계획입니다.

## 감사의 글

FlashSDA는 [flash-linear-attention](https://github.com/fla-org/flash-linear-attention)에서 `ShortConvolution` interface와 여러 유틸리티 함수를 가져왔고, [FlashQLA](https://github.com/QwenLM/FlashQLA) 0.1.1의 코드를 바탕으로 SDA 커널과 sequence segmentation을 구현했습니다.

## 라이선스

FlashSDA는 MIT License로 공개합니다. [LICENSE](LICENSE)를 참고하십시오.

## 인용

```bibtex
@article{sda2026,
  title   = {Solar Delta Attention: Channel-Grouped Decay Gates for Chunkwise Delta-Rule Linear Attention},
  author  = {Kim, Sanghoon and Cho, Han-Cheol and Joo, Sehwan and Kang, Seunggu and Kim, Taesung and Kim, Yunsu and Song, Wonho and Yang, Seonghoon},
  journal = {arXiv preprint arXiv:2612.08728},
  year    = {2026}
}
```
