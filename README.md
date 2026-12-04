# 사진이 망가지면 AI는 얼마나 버틸까?
### 이미지 손상 환경에서 사전학습 인코더 3종(ResNet50 · CLIP · DINOv2)의 강건성 비교

센서 노이즈, 초점 흐림, 어두운 노출처럼 흔한 화질 손상을 세 사전학습 인코더가 얼마나 견디는지 **같은 조건**에서 비교한 미니 프로젝트입니다.

![손상 예시](figures/corruption_examples.png)

## 1. 데이터셋

**CIFAR-10** (32×32 컬러 이미지, 10개 클래스) — https://www.cs.toronto.edu/~kriz/cifar.html

| 용도 | 구성 |
|---|---|
| 학습 | 클래스당 2,000장 = 20,000장. 학습 표본 Seed 42/43/44로 서로 다른 표본을 세 번 뽑아 반복 |
| 테스트 | 공식 테스트셋 전체 10,000장(클래스당 1,000장). 모든 모델·조건에 같은 이미지 사용 |

데이터는 첫 실행 시 `torchvision`이 `data/`에 자동으로 내려받습니다(용량 때문에 저장소에는 포함하지 않음).

## 2. 구현 내용

```
이미지 → 손상 적용 → 사전학습 인코더(고정) → 특징 추출 + L2 정규화 → 로지스틱 회귀 → 예측
```

| 구성 | 내용 |
|---|---|
| 인코더 (가중치 고정) | ResNet50 `IMAGENET1K_V2`(라벨 지도학습, 2048차원), CLIP `openai/clip-vit-base-patch32`(이미지-텍스트 대조학습, 512차원), DINOv2 `facebook/dinov2-small`(자기지도학습, 384차원) |
| 손상 (11조건 + Clean) | Gaussian noise σ = 5/10/15/25 · Gaussian blur 커널 3/5/7 · 밝기 감소 20/40/60/80. 32×32 원본에 적용 후 모델별 전처리, 노이즈 난수는 이미지별로 고정 |
| 분류기 | Clean 이미지로만 학습한 로지스틱 회귀(linear probe), 손상 이미지로 평가 |

### 튜닝
- 로지스틱 회귀의 규제 강도 **C를 학습 데이터 5-fold 교차검증**으로 선택(C ∈ {0.01, 0.1, 1, 10, 100, 1000}, 테스트셋은 사용하지 않음).
- C=1 고정 대비 mCA: ResNet50 66.06 → **67.82**, CLIP 75.27 → **76.49**, DINOv2 83.67 → **83.78**. 순위는 같음.

### 개선 실험(전후 비교): 손상 혼합 학습
인코더는 그대로 두고 분류기만, 같은 학습 이미지를 Clean/Noise/Blur/Dark로 25%씩 섞어 다시 학습했습니다(사전 기준: mCA 상승, Clean 하락 ≤ 1pp).

| 모델 | Clean 전 → 후 | mCA 전 → 후 | ΔmCA |
|---|---|---|---|
| ResNet50 | 90.98 → 90.30 | 67.82 → 79.05 | **+11.23pp** |
| CLIP | 94.43 → 94.07 | 76.49 → 83.10 | **+6.61pp** |
| DINOv2 | 96.83 → 96.64 | 83.78 → 87.99 | **+4.21pp** |

세 모델 모두 기준 충족. 단, 평가와 같은 종류의 손상으로 학습했으므로 처음 보는 손상에 대한 개선은 아닙니다.

![개선 전후](figures/mixed_vs_baseline.png)

## 3. 평가 방법

| 지표 | 정의 |
|---|---|
| Accuracy | 손상된 테스트 이미지 중 맞힌 비율 |
| Drop (pp) | Clean 정확도 − 손상 정확도. 원래 실력과 분리해 "얼마나 떨어졌나"를 봄 |
| mCA | 손상 유형별로 강도 평균 → Noise·Blur·Dark를 같은 비중으로 평균 |
| 클래스별 F1 | 예측이 한 클래스로 쏠릴 때 recall이 부풀려지는 착시를 막기 위해 recall 대신 사용 |

- **반복과 불확실성**: Seed 3개마다 계산 후 평균 ± 표준편차. 모델 비교는 같은 테스트 이미지로 짝지은 paired bootstrap(2,000회) 95% 신뢰구간과 McNemar 검정(Holm 보정).
- **판정 규칙은 결과를 보기 전에 고정**: 예) "Drop 차이의 신뢰구간이 0 아래이고 3 Seed가 모두 같을 때만 강건성 우위로 확정".
- **결과 검증**: `verify.py`로 중복·결측·재계산 일치 등 17개 항목 검사. 한 클래스 예측이 25%를 넘으면(균등 10%의 2.5배) 쏠림으로 표시.
- **견고성 점검**: Dark를 뺀 평균(mCA_NB), 분류기 교체(NCM·kNN), 특징 수준 분석(특징 보존도, 클래스 마진).

## 4. 결과 요약

| 모델 | Clean | mCA |
|---|---|---|
| ResNet50 | 90.98 ± 0.10 | 67.82 ± 0.26 |
| CLIP | 94.43 ± 0.18 | 76.49 ± 0.50 |
| DINOv2 | **96.83 ± 0.07** | **83.78 ± 0.08** |

1. **순위 DINOv2 > CLIP > ResNet50**은 모든 조건, Dark 제외 평균, 세 분류기(로지스틱·NCM·kNN), 세 Seed에서 유지됐습니다.
2. **정확도가 높다고 덜 떨어진 것은 아닙니다.** CLIP이 ResNet50보다 확실히 덜 떨어진 곳은 Blur뿐이고, Noise 우위는 Clean 실력 차이가 이어진 것이었습니다.
3. **클래스별 역전은 대부분 예측 쏠림의 착시**였습니다(recall 역전 25칸 → F1 기준 7칸, F1 1위는 120칸 모두 DINOv2).
4. (탐색적 분석) 순위와 일치한 것은 특징이 원본을 얼마나 지켰는지가 아니라 **클래스 사이의 여유(마진)**였습니다.

![강도별 정확도](figures/severity_curves.png)

자세한 수치와 해석은 [REPORT.md](REPORT.md), 실험 원리는 [EXPERIMENT_GUIDE.md](EXPERIMENT_GUIDE.md)를 참고하세요.

## 5. 데모

같은 사진을 망가뜨렸을 때 세 모델이 각각 무엇으로 읽는지 바로 보여줍니다. 분류기는 본 실험과 같은 설정(Clean 20,000장, Seed 42, CV로 고른 C)입니다.

```bash
python demo.py --prepare                         # 발표 전 1회: 분류기 준비
python demo.py                                   # 대화형 모드
python demo.py --preset                          # 예시: blur 7에서 ResNet50만 틀리는 4장
python demo.py --sweep --kind blur --index 168   # 한 장을 blur 3 → 5 → 7로 점점 망가뜨리기
python demo.py --kind noise --level 25 --random 4
```

대화형 모드 입력 예: `blur 7 168 216`, `noise 25 random 4`, `sweep blur 168`, `preset`, `q`
결과 그림은 `results/demo/`에 저장됩니다. 인코더를 불러올 수 없을 때는 `--fast`로 저장된 특징 캐시를 사용할 수 있습니다.

## 6. 실행 방법

```bash
pip install -r requirements.txt

python step5_robustness.py --quick     # 동작 확인(소규모)
python step5_robustness.py             # 본 실험(CPU 약 10.7시간, 특징은 data/feature_cache에 캐시)
python verify.py                       # 결과 검증
python analyze_robustness.py           # 표·그림
python step6_mixed_training.py         # 개선 실험(손상 혼합 학습)
python analyze_mixed.py                # 개선 전후 비교
python analyze_v3_correction.py        # 보정 분석(mCA_NB, Drop 판정, F1)
python analyze_v3_features.py          # 특징 수준 분석(분류기 교체, 보존도, 마진)
```

## 7. 파일 구조

| 파일 | 역할 |
|---|---|
| `main.py`, `step2_resnet.py`, `step3_evaluate.py`, `step4_compare_models.py` | 전처리 확인 → 특징 추출 확인 → 소규모 예비 실험 (개발 단계) |
| `step5_robustness.py` | 본 실험: 손상 생성, 특징 추출, 분류기 학습·평가 |
| `step6_mixed_training.py` | 개선 실험: 손상 혼합 학습 |
| `verify.py` | 결과 검증 |
| `analyze_robustness.py`, `analyze_mixed.py` | 기본 결과·개선 전후 분석 |
| `analyze_v3_*.py`, `build_v3_key_numbers.py`, `check_v3_consistency.py`, `v3_common.py` | 추가 분석(보정·특징 수준)과 보고서 수치 대조 |
| `demo.py` | 발표용 데모 |
| `results/` | 실험 결과 CSV·그림 (`analysis_v3/presentation_figures/`에 발표용 그림) |
| `figures/` | 주요 그림 |

## 8. 한계

- 세 모델은 구조·사전학습 방식·데이터·크기가 동시에 달라, 어떤 요인 때문인지는 분리하지 못했습니다.
- CIFAR-10(32×32를 224로 확대) 하나와 인공 손상 3종에서의 결과입니다.
- 결론은 "고정 인코더 + 선형 분류기로 읽었을 때"의 강건성입니다.
- 학습량 포화 여부(클래스당 2,000장이 충분한지)는 확인하지 않았습니다.
