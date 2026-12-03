# REPORT: 사전학습 인코더의 손상 강건성 비교 (CIFAR-10)

> 작성: 2026-12-02 12:50, 갱신 15:30. **기본 실험·검증·분석·개선 실험 모두 완료.**
> 개선 실험 수치는 `results/analysis_mixed_train20000_test10000/`(원자료 `results/mixed_training_train20000_test10000/`)에서 가져왔습니다.
> 모든 수치는 `results/analysis_robustness_train20000_test10000/`의 CSV(원자료: `results/robustness_train20000_test10000/`)에서 가져왔고, 별도 표시가 없으면 대표 분류기(cv_C), Seed 42/43/44 평균 ± 표본표준편차(%)입니다.

## 핵심 결론 3가지
1. **DINOv2 > CLIP > ResNet50 순서가 Clean과 mCA에서 같고, Clean 포함 12개 조건 모두에서 순위가 바뀌지 않았다.**
   Clean 96.83 / 94.43 / 90.98, mCA 83.78 ± 0.08 / 76.49 ± 0.50 / 67.82 ± 0.26 (표1). 모델 쌍의 mCA 차이는 세 Seed 모두 paired bootstrap 95% CI가 0을 포함하지 않고(표3), 조건별 McNemar 108개(3쌍×12조건×3Seed)가 Holm 보정 후 모두 유의(최대 보정 p = 8.1×10⁻⁹).
2. **Clean 격차보다 손상 격차가 더 크다. 특히 Blur에서 차이가 벌어진다.**
   Clean 격차 CLIP−ResNet50 = 3.45pp인데, Blur 평균 격차는 18.41pp(68.99 vs 50.58), blur7에서는 24.28pp(51.52 vs 27.24)(표1·표2, `figures/severity_curves.png`). DINOv2−CLIP 격차도 Clean 2.40pp → Noise 평균 9.72pp, Blur 평균 8.36pp.
3. **분류기만 손상 혼합으로 다시 학습해도 세 모델 모두 사전 기준(mCA 상승, Clean 하락 ≤ 1pp)을 충족했다. 개선 폭은 원래 약한 모델일수록 컸다.**
   mCA +11.23 / +6.61 / +4.21pp (ResNet50 / CLIP / DINOv2), Clean −0.68 / −0.36 / −0.19pp. mCA 향상의 bootstrap 95% CI는 세 Seed 모두 0을 포함하지 않음(표5·표6). 단, 학습과 평가에 같은 종류의 손상을 썼으므로 **처음 보는 손상에 대한 강건성이 좋아졌다는 뜻은 아님**.

참고(본문): 세 모델 모두 이 강도 범위에서 Dark에는 거의 영향을 받지 않고(dark80 Retention 91.6~95.8%), 강한 손상에서는 예측이 특정 클래스로 쏠림(ResNet50 blur7: Seed 42·43 예측의 47~49%가 'bird'). 가장 흔한 오류는 dog↔cat(표4).

## 연구 질문
1. 고정된 사전학습 인코더(ResNet50, CLIP ViT-B/32, DINOv2-small) 위에 선형 분류기를 학습했을 때, 노이즈·블러·어둡게 하기 손상에서 정확도가 얼마나 떨어지는가?
2. Clean 정확도 1위 모델이 mCA에서도 1위인가? 강도에 따라 순위가 바뀌는가?
3. 모델별로 가장 약한 손상 유형과 가장 많이 무너지는 클래스·혼동 쌍은 무엇인가?
4. (개선) 같은 학습 이미지를 손상과 섞어 분류기만 다시 학습하면 Clean을 1pp 넘게 잃지 않고 mCA가 오르는가? → **예, 세 모델 모두** (개선 전후 절)

## 방법
| 항목 | 설정 |
|---|---|
| 데이터 | CIFAR-10. 학습: 클래스당 2,000장(총 20,000), 학습 표본 Seed 42/43/44(Seed마다 다른 학습 이미지). 테스트: 10,000장 전체, 모든 조건·모델·Seed에 같은 이미지 |
| 인코더 (고정) | ResNet50 `IMAGENET1K_V2`(2048차원), CLIP `openai/clip-vit-base-patch32` image_embeds(512), DINOv2 `facebook/dinov2-small` pooler_output(384). 모델별 기본 전처리 사용 |
| 손상 | 32x32 원본에 적용한 뒤 모델 전처리. Gaussian noise σ = 5/10/15/25(0~255 단위, 이미지 인덱스별 고정 난수), Gaussian blur 커널 3/5/7, Dark: 모든 픽셀에서 20/40/60/80 빼기 |
| 분류기 | 특징 L2 정규화 → Logistic Regression(lbfgs). 대표 cv_C: 학습 데이터 5-fold CV로 C ∈ {0.01, 0.1, 1, 10, 100, 1000} 선택. 보조: C=1 고정 |
| 학습 데이터의 손상 | 없음 (Clean만) |
| 주 지표 | mCA = 유형 안에서 강도 평균 → 3유형 같은 비중 평균. Seed별 계산 후 평균 ± 표본표준편차 |
| 보조 지표 | Clean 정확도, 조건별 정확도, Drop(pp) = Clean − 조건, Retention(%) = 조건 / Clean × 100, 클래스별 recall |
| 짝지은 비교 | Seed별, 같은 테스트 이미지 단위. paired bootstrap(이미지 재표집 2,000회) 95% CI, McNemar exact test(불일치 쌍 이항검정), Seed마다 36개 검정(3쌍×12조건)에 Holm 보정 |
| 실행 환경 | CPU(i5-11300H), torch 2.15.0+cpu. 1부 실행 시간 01:22~12:02 (약 10.7시간) |

해석 원칙: 서로 다른 손상 유형의 강도는 단위가 달라 직접 비교하지 않습니다("blur7이 noise25보다 심하다"고 말하지 않음). "유형 평균이 가장 낮다"는 말은 **이번에 고른 강도 범위 안에서**만 성립합니다.

## 검증 결과 (`verify_report.txt`)
- **필수 검사 17개 모두 통과**: summary 72행, per_seed 216행, predictions 1,080,000행. 중복·결측 없음. predictions로 다시 계산한 정확도가 per_seed cv_C와 일치(최대 차이 0.0000pp). summary 평균·SD가 per_seed와 일치. 모든 모델·Seed·조건이 같은 테스트 인덱스를 같은 순서로 사용.
- **강도가 커지는데 정확도가 1pp 넘게 오르는 곳: 없음.**
- **선택된 C**: ResNet50 10/10/10, CLIP 10/10/10, DINOv2 1/10/1 (Seed 42/43/44). **탐색 범위 끝값(0.01, 1000)인 경우 없음.** DINOv2 Seed 42·44는 cv_C와 C=1이 같은 모델.
- **경고 34개 = 예측 쏠림**(한 클래스 예측이 25% 초과). 모두 가장 강한 손상(noise25, blur5, blur7, CLIP fixed_C1 noise15)에서 발생. cv_C 기준: ResNet50 blur7 'bird' 49.2/47.2%(Seed 42/43), 'cat' 37.0%(Seed 44); CLIP blur7 'cat' 32.2~39.8%; ResNet50 noise25 'frog' 42.3/42.0%; DINOv2 noise25 Seed 42만 'frog' 26.0%. 오류가 아니라 손상 때문에 분류기가 무너지는 모습으로 보고 해석에 포함함(오류 분석 참고).

## 기본 결과

### 표1. Clean, 유형 평균, mCA (cv_C)
| 모델 | Clean | Noise 평균 | Blur 평균 | Dark 평균 | **mCA** | mCA/Clean |
|---|---|---|---|---|---|---|
| ResNet50 | 90.98 ± 0.10 | 65.28 ± 0.60 | 50.58 ± 0.50 | 87.60 ± 0.18 | **67.82 ± 0.26** | 74.5 ± 0.3% |
| CLIP | 94.43 ± 0.18 | 69.14 ± 0.45 | 68.99 ± 1.32 | 91.34 ± 0.09 | **76.49 ± 0.50** | 81.0 ± 0.5% |
| DINOv2 | 96.83 ± 0.07 | 78.86 ± 0.17 | 77.35 ± 0.10 | 95.14 ± 0.08 | **83.78 ± 0.08** | 86.5 ± 0.1% |

보조(C=1 고정): mCA ResNet50 66.06 ± 0.21, CLIP 75.27 ± 0.32, DINOv2 83.67 ± 0.16. Clean 89.58 / 93.77 / 96.77. **순위와 결론은 cv_C와 같음.** C=1은 ResNet50 Blur 평균을 2.9pp, CLIP Noise 평균을 2.7pp 낮추는 등 cv_C보다 조금 낮음.

### 표2. 조건별 정확도, Drop(pp), Retention(%) (cv_C)
| 조건 | ResNet50 정확도 | Drop | Ret. | CLIP 정확도 | Drop | Ret. | DINOv2 정확도 | Drop | Ret. |
|---|---|---|---|---|---|---|---|---|---|
| clean | 90.98 ± 0.10 | – | – | 94.43 ± 0.18 | – | – | 96.83 ± 0.07 | – | – |
| noise 5 | 87.29 ± 0.06 | 3.68 | 96.0 | 90.92 ± 0.16 | 3.51 | 96.3 | 95.03 ± 0.07 | 1.79 | 98.2 |
| noise 10 | 76.59 ± 0.24 | 14.38 | 84.2 | 81.00 ± 0.33 | 13.43 | 85.8 | 87.70 ± 0.23 | 9.12 | 90.6 |
| noise 15 | 62.01 ± 0.52 | 28.96 | 68.2 | 65.54 ± 0.55 | 28.90 | 69.4 | 77.37 ± 0.37 | 19.45 | 79.9 |
| noise 25 | 35.20 ± 1.61 | 55.77 | 38.7 | 39.08 ± 1.42 | 55.35 | 41.4 | 55.35 ± 0.15 | 41.48 | 57.2 |
| blur 3 | 73.49 ± 0.43 | 17.49 | 80.8 | 83.93 ± 0.30 | 10.50 | 88.9 | 87.77 ± 0.24 | 9.06 | 90.6 |
| blur 5 | 51.01 ± 0.72 | 39.97 | 56.1 | 71.52 ± 1.13 | 22.91 | 75.7 | 79.66 ± 0.08 | 17.17 | 82.3 |
| blur 7 | 27.24 ± 0.34 | 63.73 | 29.9 | 51.52 ± 2.62 | 42.91 | 54.6 | 64.61 ± 0.20 | 32.21 | 66.7 |
| dark 20 | 90.58 ± 0.14 | 0.40 | 99.6 | 94.15 ± 0.07 | 0.29 | 99.7 | 96.70 ± 0.09 | 0.13 | 99.9 |
| dark 40 | 89.46 ± 0.12 | 1.52 | 98.3 | 93.11 ± 0.04 | 1.32 | 98.6 | 96.14 ± 0.06 | 0.69 | 99.3 |
| dark 60 | 87.05 ± 0.22 | 3.92 | 95.7 | 91.00 ± 0.07 | 3.43 | 96.4 | 94.95 ± 0.03 | 1.87 | 98.1 |
| dark 80 | 83.30 ± 0.26 | 7.68 | 91.6 | 87.11 ± 0.22 | 7.33 | 92.2 | 92.77 ± 0.17 | 4.06 | 95.8 |

(그림: `figures/severity_curves.png`, `figures/drop_heatmap.png`, `figures/mca_bar.png`)

### 표3. 모델 쌍 짝지은 비교 (A − B, pp, paired bootstrap 95% CI)
| 쌍 (A − B) | Seed | Clean 차이 [95% CI] | mCA 차이 [95% CI] |
|---|---|---|---|
| ResNet50 − CLIP | 42 | −3.31 [−3.90, −2.72] | −9.26 [−9.71, −8.82] |
| | 43 | −3.49 [−4.08, −2.91] | −8.09 [−8.53, −7.65] |
| | 44 | −3.57 [−4.15, −2.96] | −8.66 [−9.11, −8.22] |
| ResNet50 − DINOv2 | 42 | −5.76 [−6.31, −5.19] | −16.26 [−16.70, −15.84] |
| | 43 | −6.01 [−6.57, −5.43] | −16.01 [−16.45, −15.60] |
| | 44 | −5.78 [−6.33, −5.22] | −15.62 [−16.06, −15.19] |
| CLIP − DINOv2 | 42 | −2.45 [−2.92, −1.98] | −7.00 [−7.39, −6.63] |
| | 43 | −2.52 [−2.98, −2.04] | −7.92 [−8.31, −7.54] |
| | 44 | −2.21 [−2.68, −1.74] | −6.96 [−7.34, −6.57] |

- 조건별 McNemar(`mcnemar_models.csv`): 모든 쌍·조건·Seed(108개)가 Holm 보정 후 p < 0.05 (가장 큰 보정 p = 8.1×10⁻⁹). 조건별 bootstrap CI도 0을 포함하는 경우가 없음.
- 주의: 테스트가 10,000장이라 작은 차이도 유의해지므로, 유의성보다 **차이의 크기**(위 표의 pp)를 중심으로 해석해야 함.

### 연구 질문에 대한 답
- **Clean 1위가 mCA도 1위인가?** 예. DINOv2가 Clean(96.83)과 mCA(83.78) 모두 1위 (표1, 표3).
- **순위가 뒤바뀌는 강도가 있는가?** 없음. 11개 손상 조건 모두 정확도 순서가 DINOv2 > CLIP > ResNet50 (표2). 다만 **Drop 기준**으로는 CLIP과 ResNet50이 Noise에서 거의 같음(noise25 Drop 55.35 vs 55.77pp, noise15 28.90 vs 28.96pp): CLIP이 Noise에서 앞서는 것은 대부분 Clean 우위가 이어진 결과로 보임(관찰).
- **모델별 가장 약한 손상**(이번 강도 범위의 유형 평균 기준): 세 모델 모두 Blur(50.58 / 68.99 / 77.35)가 가장 낮고, CLIP은 Noise(69.14)와 Blur(68.99)가 거의 같음. 측정한 조건 중 정확도가 가장 낮은 곳은 ResNet50 blur7(27.24), CLIP noise25(39.08), DINOv2 noise25(55.35) (강도 단위가 달라 유형 간 심각도 비교는 아님).

## 오류 분석

### 표4-a. 손상으로 recall이 가장 많이 떨어진 클래스 (Clean recall − 유형 평균 recall, pp)
| 모델 | Noise | Blur | Dark | 가장 덜 떨어진 클래스 (Noise / Blur / Dark) |
|---|---|---|---|---|
| ResNet50 | horse −42.0 (91.8→49.8) | automobile −55.3 (94.7→39.4) | deer −6.9 | frog / bird / truck |
| CLIP | horse −44.3 (95.9→51.6) | frog −48.7 (95.1→46.5) | dog −6.2 | frog / cat / frog |
| DINOv2 | dog −30.3 (94.4→64.1) | dog −34.3 (94.4→60.1) | deer −3.5 | frog / airplane / frog |

### 표4-b. 가장 많은 혼동 쌍 (참 → 예측, 3 Seed 합산, 해당 유형 전체 강도)
| 모델 | Clean | Noise | Blur | Dark |
|---|---|---|---|---|
| ResNet50 | cat→dog (240), dog→cat (238) | horse→deer (3,864), automobile→frog (2,332) | deer→bird (3,781), frog→bird (2,709) | dog→cat (1,239), cat→dog (993) |
| CLIP | dog→cat (180), cat→dog (139) | horse→deer (3,017), dog→cat (2,173) | dog→cat (3,499), frog→cat (2,803) | dog→cat (1,210), cat→dog (585) |
| DINOv2 | dog→cat (135), cat→dog (81) | dog→cat (2,798), horse→deer (2,480) | dog→cat (2,483), horse→deer (1,147) | dog→cat (774), cat→dog (409) |

(그림: `figures/class_recall_heatmap.png`, `figures/confusion_representative.png`; 전체 표: `class_recall_by_type.csv`, `most_dropped_class.csv`, `top_confusion_pairs.csv`)

**관찰**
- dog↔cat은 Clean에서도 가장 흔한 오류이고, 손상 시 더 커짐(세 모델 공통).
- Noise에서 frog recall은 거의 유지되거나(ResNet50 93.8→89.4) 덜 떨어지는 반면 다른 클래스가 frog로 몰림(ResNet50 automobile→frog, verify의 'frog' 쏠림).
- Blur에서 ResNet50은 bird로, CLIP은 cat으로 예측이 쏠림. 이 때문에 ResNet50 Blur의 bird recall(80.5)과 CLIP Blur의 cat recall(87.8)은 높게 남지만, 이는 정확도가 아니라 쏠림의 결과임.
- Dark에서는 클래스별 하락이 모두 7pp 이하.

**가능한 원인 (미검증)**
- 고주파 노이즈의 질감이 frog(얼룩진 피부·배경) 특징과 비슷하게 인코딩될 가능성.
- Blur로 윤곽이 사라지면 형태보다 색·배경 단서가 남아, 하늘·풀 배경의 클래스(bird, deer)나 털 질감의 cat으로 끌려갈 가능성.
- Dark는 픽셀값을 빼는 변환이라 모델 전처리의 정규화 후에도 상대 구조가 대부분 남아 영향이 작을 가능성.
이들은 이번 실험으로 확인하지 않았음.

## 개선 전후 (손상 혼합 학습)

**설계(결과를 보기 전에 고정)**: 기준선은 1부의 Clean 학습 cv_C. 개선안은 같은 학습 이미지 인덱스(Seed 42/43/44, 클래스당 2,000장)에서 클래스마다 정확히 25%씩 Clean/Noise/Blur/Dark로 바꾸고, 손상 강도는 평가 강도 중 균등 무작위(RNG seed 7000+학습 Seed, `train_assignment.csv`). 인코더 고정, C는 학습 데이터 5-fold CV(선택된 C: ResNet50 10/10/10, CLIP 100/10/10, DINOv2 10/10/10; 끝값 없음). 테스트 특징은 1부 캐시를 그대로 사용. 성공 기준: Seed 평균 mCA 상승 그리고 Clean 하락 ≤ 1pp.

### 표5. 개선 전후 (Seed 평균 ± SD, 변화 = 혼합 − Clean 학습, Seed별 계산 후 평균)
| 모델 | Clean 전 → 후 | ΔClean | mCA 전 → 후 | ΔmCA | ΔNoise 평균 | ΔBlur 평균 | ΔDark 평균 | 기준 충족 |
|---|---|---|---|---|---|---|---|---|
| ResNet50 | 90.98 ± 0.10 → 90.30 ± 0.14 | −0.68 ± 0.07 | 67.82 ± 0.26 → 79.05 ± 0.10 | **+11.23 ± 0.16** | +12.94 ± 0.55 | +20.98 ± 0.18 | −0.23 ± 0.05 | 충족 |
| CLIP | 94.43 ± 0.18 → 94.07 ± 0.20 | −0.36 ± 0.19 | 76.49 ± 0.50 → 83.10 ± 0.09 | **+6.61 ± 0.58** | +9.93 ± 0.61 | +9.31 ± 1.43 | +0.58 ± 0.25 | 충족 |
| DINOv2 | 96.83 ± 0.07 → 96.64 ± 0.13 | −0.19 ± 0.10 | 83.78 ± 0.08 → 87.99 ± 0.12 | **+4.21 ± 0.16** | +6.78 ± 0.30 | +5.84 ± 0.16 | +0.00 ± 0.16 | 충족 |

### 표6. 짝지은 비교 (혼합 − Clean 학습, pp, paired bootstrap 95% CI)
| 모델 | Seed | ΔClean [95% CI] | ΔmCA [95% CI] |
|---|---|---|---|
| ResNet50 | 42 | −0.75 [−1.12, −0.39] | +11.39 [11.03, 11.76] |
| | 43 | −0.67 [−1.09, −0.31] | +11.22 [10.86, 11.60] |
| | 44 | −0.61 [−1.02, −0.23] | +11.08 [10.70, 11.44] |
| CLIP | 42 | −0.46 [−0.83, −0.09] | +6.18 [5.88, 6.50] |
| | 43 | −0.14 [−0.42, +0.15] | +7.27 [6.95, 7.58] |
| | 44 | −0.48 [−0.78, −0.19] | +6.38 [6.10, 6.68] |
| DINOv2 | 42 | −0.22 [−0.50, +0.08] | +4.04 [3.77, 4.30] |
| | 43 | −0.27 [−0.53, 0.00] | +4.24 [3.96, 4.50] |
| | 44 | −0.07 [−0.36, +0.22] | +4.34 [4.06, 4.62] |

McNemar(Holm, Seed마다 36개 검정): 유의한 조건 수 ResNet50 26/36, CLIP 26/36, DINOv2 18/36. 유의하지 않은 조건은 모두 Clean, noise5, Dark 계열(`mcnemar_mixed_vs_clean.csv`). Noise 10~25와 Blur 3~7은 세 모델·세 Seed 모두 유의하게 개선.

### 강도별 변화 (Seed 평균 정확도, 전 → 후)
| 조건 | ResNet50 | CLIP | DINOv2 |
|---|---|---|---|
| noise 25 | 35.20 → 64.27 (+29.06) | 39.08 → 61.37 (+22.29) | 55.35 → 71.82 (+16.47) |
| blur 7 | 27.24 → 62.37 (+35.13) | 51.52 → 68.78 (+17.26) | 64.61 → 75.15 (+10.53) |
| blur 3 | 73.49 → 79.84 (+6.35) | 83.93 → 86.83 (+2.90) | 87.77 → 89.90 (+2.13) |
| dark 20 | 90.58 → 89.92 (−0.65) | 94.15 → 94.11 (−0.04) | 96.70 → 96.55 (−0.15) |

(그림: `figures/mixed_vs_baseline.png`, 전체: `accuracy_per_seed.csv`)

**관찰**
- 손상이 강할수록 개선 폭이 큼. 원래 가장 약했던 ResNet50 blur7은 +35.13pp.
- 대가: Clean 정확도가 조금 떨어짐. ResNet50은 세 Seed 모두 CI가 0 아래(−0.61~−0.75pp)이고 McNemar로도 유의함. 1pp 기준 안이지만 "비용이 없다"고는 말할 수 없음. ResNet50은 dark20·dark40도 약 −0.5~−0.65pp(dark20은 Seed 42·43에서 유의). DINOv2의 Clean 변화는 세 Seed 모두 CI가 0을 포함함.
- 개선 후에도 모델 순서는 DINOv2(87.99) > CLIP(83.10) > ResNet50(79.05)로 같음. 개선 후 ResNet50의 mCA(79.05)는 Clean 학습 CLIP(76.49)보다 높지만, 이는 학습 방식이 다른 두 결과의 비교임.

**가능한 원인 (미검증)**: 인코더가 손상 이미지에 대해서도 클래스 정보를 상당히 담고 있지만 Clean으로만 학습한 분류 경계가 손상 특징의 이동을 따라가지 못했을 가능성. 혼합 학습은 그 이동을 분류기가 직접 보게 함.

**해석의 한계**: 학습과 평가가 같은 3가지 손상 종류·같은 강도 값을 씀(테스트 이미지는 학습과 다름). 따라서 이 결과는 "알고 있는 손상에 맞춘 분류기 보정"의 효과이며, 처음 보는 손상(예: JPEG 압축, 움직임 흐림)에 대한 강건성은 측정하지 않았음.

## 한계
- **차이를 아키텍처 하나의 효과로 볼 수 없음**: 세 인코더는 구조(CNN vs ViT), 사전학습 데이터(ImageNet-1k 지도학습 / 이미지-텍스트 대조학습 / 자기지도 학습), 크기, 특징 차원(2048/512/384)이 모두 다름.
- **선형 분류기만 평가**: 인코더를 미세조정하면 결과가 달라질 수 있음.
- **저해상도 입력**: 32x32 이미지를 224 입력으로 확대해 쓰므로, 고해상도 이미지에서의 강건성과 다를 수 있음. 손상도 32x32에서 적용되어 blur 커널 7은 이미지 크기에 비해 매우 강함.
- **인공 손상 3종, 고른 강도만**: 유형 간 강도는 비교할 수 없고, mCA 값은 고른 강도 범위에 따라 달라짐. 실제 환경의 손상(압축, 움직임 흐림, 조명 색 등)은 포함하지 않음.
- **변동 요인**: Seed는 학습 표본만 바꾸고 테스트 이미지와 손상 난수는 고정. 표준편차는 학습 표본에 따른 변동만 나타냄(Seed 3개라 추정도 거침). bootstrap CI는 테스트 이미지 재표집에 따른 불확실성만 반영.
- **데이터셋 하나**(CIFAR-10).
- **개선 실험**은 평가와 같은 손상 종류·강도로 학습했으므로 미학습 손상에 대한 일반화는 알 수 없음. 혼합 비율(25%씩)과 강도 분포는 하나만 시험함.
- verify의 예측 쏠림 경고는 강한 손상에서 분류기가 무너진 결과로 해석했지만, 쏠리는 클래스가 Seed에 따라 바뀌는 경우도 있음(ResNet50 blur7: bird/bird/cat).

## 재현 방법
```
conda activate cv
set PYTHONUTF8=1
python step5_robustness_night.py      # 1부 (CPU 약 10.7시간, 특징 캐시 data/feature_cache)
python verify.py                      # 검증 → results/analysis_robustness_train20000_test10000/verify_report.txt
python analyze_robustness.py          # 표·그림 → results/analysis_robustness_train20000_test10000/, figures/
python step6_mixed_training.py        # 개선 실험 → results/mixed_training_train20000_test10000/
python analyze_mixed.py               # 개선 전후 비교 → results/analysis_mixed_train20000_test10000/
```
동작 확인: `python step5_robustness_night.py --quick`, `python verify.py --run robustness_quick`, `python analyze_robustness.py --run robustness_quick --figdir results/analysis_robustness_quick/figures`.
`step5_robustness_night.py`는 원본 `step5_robustness.py`에서 예측 저장 부분만 바꾼 사본(모든 Seed의 cv_C 예측과 seed 열 저장)이며, 이번 실행에서 코드 수정은 없었음.

## 부록

### 발표에 쓸 그림과 한 문장 메시지 (`figures/`)
| 그림 | 한 문장 메시지 |
|---|---|
| `corruption_examples.png` | 32x32 원본에 노이즈·블러·어둡게 하기를 4/3/4단계로 적용했다. |
| `severity_curves.png` | 강도가 올라갈수록 세 모델 모두 떨어지지만 순서(DINOv2 > CLIP > ResNet50)는 끝까지 유지된다. |
| `mca_bar.png` | Clean 격차(최대 5.9pp)보다 mCA 격차(최대 16.0pp)가 훨씬 크다. |
| `drop_heatmap.png` | 손상 피해는 Blur·Noise에 몰려 있고 Dark는 거의 영향이 없다. ResNet50 blur7은 63.7pp 하락. |
| `class_recall_heatmap.png` | 손상 시 무너지는 클래스가 모델마다 다르다(예: ResNet50 Blur는 automobile·horse가 55pp 넘게, DINOv2는 dog가 가장 많이 하락). |
| `confusion_representative.png` | 강한 손상에서는 예측이 bird·cat·frog 같은 특정 클래스로 쏠린다. |
| `mixed_vs_baseline.png` | 분류기만 손상 혼합으로 다시 학습하면 Clean을 1pp 안쪽으로 잃고 mCA가 4~11pp 오른다(같은 종류의 손상 기준). |

### 예상 질문 5개와 답
1. **Q. 차이가 너무 작은데 유의한가?** — 가장 작은 mCA 차이(CLIP−DINOv2, Seed 44)도 −6.96pp [−7.34, −6.57]이고, 조건별 McNemar 108개가 Holm 보정 후 모두 유의함. 다만 10,000장이라 유의성보다 차이 크기로 판단하는 것이 맞음.
2. **Q. DINOv2가 더 강건한 이유는 ViT 구조 때문인가?** — 단정할 수 없음. CLIP도 ViT인데 DINOv2와 mCA가 7~8pp 차이 나고, 사전학습 방식·데이터·크기가 모두 다름. 이번 실험은 "이 세 체크포인트의 비교"임.
3. **Q. Blur가 Noise보다 더 해롭다고 할 수 있나?** — 아니요. 강도 단위가 달라 유형 간 비교는 하지 않음. "이번에 고른 강도 범위의 평균에서 Blur 정확도가 가장 낮았다"까지만 말할 수 있음.
4. **Q. C를 바꾸면 결론이 달라지나?** — C=1 고정에서도 순위와 결론이 같음(mCA 66.06 / 75.27 / 83.67). CV로 선택한 C는 1 또는 10이고 탐색 범위 끝값이 아님.
5. **Q. Retention만 보면 되지 않나?** — Retention은 Clean이 높을수록 유리하거나 불리할 수 있어서 절대 정확도와 함께 봐야 함. 예: noise25에서 CLIP과 ResNet50의 Drop은 거의 같지만(55.35 vs 55.77pp) 절대 정확도는 39.08 vs 35.20.
6. **Q. 혼합 학습으로 손상에 강해진 것 아닌가?** — 평가와 같은 손상 종류로 학습했기 때문에 "알고 있는 손상에 대한 성능 보정"까지만 말할 수 있음. 처음 보는 손상에 강해졌는지는 이번에 측정하지 않았음(학습에서 뺀 손상 유형으로 평가하는 실험이 필요).


---

# 추가 분석 (TASK v3, 2026-12-03 작성)

> 아래 두 절은 TASK_v3.md에 따른 추가 분석이다. 위 본문은 고치지 않았다. 새 특징 추출·재학습은 하지 않았고, 기존 특징 캐시(`data/feature_cache/`)와 `predictions.csv`만 사용했다.
> 수치 출처: `results/analysis_v3/`의 CSV(모든 슬라이드 수치는 `results/analysis_v3/key_numbers.md`에 출처와 함께 정리). 그림: `results/analysis_v3/figures/`.
> 스크립트: `analyze_v3_correction.py`(1단계), `analyze_v3_features.py`(0단계 점검 + 2단계), `analyze_v3_supplement.py`(반박 단계용 보조 분석), `build_v3_key_numbers.py`, `check_v3_consistency.py`. 모두 처음부터 두 번 실행해 CSV가 바이트 단위로 같음을 확인했다.
> 결론의 범위: **이 세 체크포인트를 고정 인코더 + 선형(또는 NCM/kNN) 분류기로 읽었을 때**. 원인을 단정하지 않는다.

## 추가 분석 ①: 기존 해석 보정

### 시작 점검과 판단 기록
- 캐시 45개 파일(3모델 × 테스트 12조건 + 학습 3 Seed)을 `md5(indices)` 해시로 찾았고 모양·L2 노름(=1)이 모두 정상. 테스트 라벨(pickle)과 `predictions.csv`의 정답이 10,000장 모두 일치 (`start_check.txt`).
- **정렬 확인 기준(NCM Clean ≥ 85%)은 ResNet50에서 실패**(Seed 42: 80.94%). 이 기준의 목적은 행 순서 어긋남(이때 약 10%)을 잡는 것이므로 원인을 따로 확인했다: 라벨을 섞은 대조군 NCM은 약 10%, ResNet50 학습셋 자기 NCM도 81.69%로 테스트와 같은 수준. → **정렬 문제가 아니라 ResNet50 특징에서 NCM 자체가 약한 것**으로 판단하고 2단계를 진행했다. 원래 기준의 "실패"는 `start_check.txt`에 그대로 남겼다. (사용자 확인 항목)
- quick 모드(`--quick`): 테스트 인덱스가 클래스 순서로 묶여 있어 "앞 1,000장"은 전부 airplane이 되므로 **10장마다 1장(클래스당 100장)**으로 바꿨다.
- 판정 해석이 필요했던 곳: (1) 1-3의 "역전"은 세 모델의 전체 순위가 D>C>R와 다른 칸으로 정의했다(시범 계산의 25칸과 같은 정의). 1위만 비교하는 정의도 함께 보고. (2) H6의 "그 절반 이하"는 "Blur 평균 차이의 절반"으로 읽었고, "0.05의 절반"으로 읽은 판정도 함께 적었다(둘 다 기각). (3) 1-2의 모델 쌍은 Clean이 높은 쪽을 A로 두었다(CLIP−ResNet50, DINOv2−CLIP, DINOv2−ResNet50).
- 줄인 분석: **없음**(2-D AUC, kNN, 마진 모두 실행).

### 보정표: 기존 문장 → 보정된 문장
| 기존 문장 (위 본문) | 보정된 문장 | 근거 |
|---|---|---|
| mCA 83.78 / 76.49 / 67.82, 순위 DINOv2 > CLIP > ResNet50 | Dark를 빼도(mCA_NB 78.11 / 69.06 / 57.93) 3 Seed 모두 순위가 같고, **모델 쌍 격차는 모두 커진다**: CLIP−ResNet50 8.67→11.13, DINOv2−CLIP 7.29→9.04, DINOv2−ResNet50 15.97→20.18pp. mCA_NB 차이의 bootstrap CI는 9개(3쌍×3 Seed) 모두 0을 포함하지 않음(하한 최솟값 8.07pp). 즉 Dark는 순위가 아니라 **격차를 작게 보이게** 했다. | `mca_nb_summary.csv`, `mca_nb_gaps.csv`, `mca_nb_pairs_bootstrap.csv`, `fig1_mca_vs_mca_nb.png` |
| "Clean 격차보다 손상 격차가 더 크다. 특히 Blur에서 차이가 벌어진다" | 모델 쌍마다 성격이 다르다. **CLIP−ResNet50**: 강건성 우위(Drop 차이 CI < 0, 3 Seed 일치)는 Blur 3조건뿐(Drop 차이 −7.0 / −17.1 / −20.8pp). 나머지는 Clean 우위 이월 6조건(noise5, noise15, Dark 4개), 불확정 2조건(noise10, noise25). **DINOv2−CLIP**: 강건성 우위 9/11(불확정 blur3, 이월 dark20). **DINOv2−ResNet50**: 강건성 우위 10/11(불확정 dark20). | `robustness_vs_carryover.csv`, `fig2_drop_diff_heatmap.png` |
| "CLIP이 Noise에서 앞서는 것은 대부분 Clean 우위가 이어진 결과로 보임(관찰)" | 대체로 맞지만 사전 기준(Noise 4조건 중 ≥3 이월)에는 못 미친다(**Hb 기각**). Noise에서 강건성 우위로 **확정된 조건은 0개**, 이월 2개, 불확정 2개(noise10은 Seed 42, noise25는 Seed 43 한 개에서만 Drop 차이 CI가 0 아래). Drop 차이는 −0.2 / −1.0 / −0.1 / −0.4pp로 작다. 문장은 "CLIP의 Noise 우위는 주로 Clean 우위의 이월이며, 실제 강건성 우위는 확인되지 않았다"로 쓴다. | 같음 |
| 표4-a/관찰: recall 기준 클래스별 비교(예: ResNet50 Blur bird recall, CLIP Blur cat recall이 높게 남음) | F1로 보면 **120칸(12조건×10클래스) 모두 F1 1위가 DINOv2**. recall 1위가 DINOv2가 아니던 13칸은 F1에서 0칸. 전체 순위 기준으로 recall 역전 25칸 중 F1에서도 역전인 칸은 7칸(**Hc 지지**, 기준 ≤ 1/3). 남은 7칸은 모두 2·3위 역전(ResNet50 > CLIP: noise10 dog, noise15 deer·dog·truck, noise25 deer·truck, blur7 dog)이다. F1에서만 새로 생긴 역전 1칸. | `class_winner_recall_vs_f1.csv`, `fig3_class_f1_winner.png` |
| 표4-a "손상으로 가장 많이 떨어진 클래스"(recall 기준) | **F1 기준으로 다시 계산하면 9칸 중 2칸만 같은 클래스**(ResNet50 Noise horse, CLIP Blur frog). 예: DINOv2는 recall로는 dog였지만 F1로는 Noise·Blur·Dark 모두 cat(Noise 23.6, Blur 26.8pp). ResNet50 Blur는 automobile → deer(48.0pp). recall 하락에는 다른 클래스로의 쏠림(정밀도 저하가 반영되지 않음)이 섞여 있으므로 클래스별 결론은 F1 표를 쓴다. | `supplement_most_dropped_f1.csv`, `class_f1.csv` |
| CLIP 우위가 인공물 클래스에 몰리는가(TASK 확인 항목) | 경향은 있다: 손상 11조건 평균 F1 격차 CLIP−ResNet50이 인공물 4클래스 평균 11.0pp, 동물 6클래스 평균 6.0pp. 다만 horse(9.3)가 airplane(9.3)과 같고 truck(8.3)보다 크며, dog(1.7)가 유독 작아 "인공물에 몰린다"보다는 "dog·frog에서 거의 없다"가 더 정확하다. **관찰로만 둔다.** | `class_f1_gap_by_class.csv`, `fig3b_class_f1_gap.png` |
| 본문 한계: "쏠리는 클래스가 Seed에 따라 바뀌는 경우도 있음" | Seed 3개가 같은 이미지에 같은 답을 낸 비율이 80% 미만인 **분류기 불안정 구간 6칸**: ResNet50 noise15(78.6), noise25(64.5), blur5(69.6), blur7(62.7), CLIP noise25(67.2), blur7(77.3)%. DINOv2는 최솟값 81.0%로 해당 없음. 이 칸들의 클래스별 수치·쏠림 클래스(예: ResNet50 blur7 bird/bird/cat)는 학습 표본에 따라 달라지므로 "어느 클래스로 쏠린다"를 단정하지 않는다. 정확도 평균(Seed SD ≤ 2.62)은 쓸 수 있다. 시범 계산(`analysis_extra/`)과 Seed 일치율은 완전히 같음(엔트로피는 Seed별 평균 기준 같음). | `instability.csv`, `fig4_instability.png` |

## 추가 분석 ②: 특징 수준 분석

### 가설 판정표
| ID | 판정 | 측정값 | 근거 파일·그림 | 판정 기준(사전 고정) |
|---|---|---|---|---|
| H* | **부분 지지 (끊긴 고리: H1)** | H1 기각, H4 지지, H2 지지, H3 기각, H5 지지 | hypothesis_judgments.csv | H1·H4·H2 지지 + (H3 또는 H5 지지) → 지지; H4 기각 → 기각; 그 외 부분 지지 |
| Ha | **지지** | mCA_NB 순위 D>C>R Seed 3/3; 격차 mCA→mCA_NB CLIP-ResNet50 8.67→11.13, DINOv2-CLIP 7.29→9.04, DINOv2-ResNet50 15.97→20.18 | mca_nb_summary.csv; mca_nb_gaps.csv; fig1_mca_vs_mca_nb.png | 3 Seed 모두 mCA_NB 순위 D>C>R, 모델 쌍 3개 모두 mCA_NB 격차 > mCA 격차(Seed 평균) |
| Hb | **기각** | CLIP−ResNet50 Noise 이월 2/4 (noise5:Clean 우위 이월, noise10:불확정, noise15:Clean 우위 이월, noise25:불확정); Blur 강건성 우위 3/3 (blur3:강건성 우위, blur5:강건성 우위, blur7:강건성 우위) | robustness_vs_carryover.csv; fig2_drop_diff_heatmap.png | CLIP−ResNet50: Noise 4조건 중 ≥3 'Clean 우위 이월', Blur 3조건 모두 '강건성 우위'(3 Seed 일치 판정) |
| Hc | **지지** | recall 기준 역전(전체 순위≠D>C>R) 25칸 중 F1에서도 역전 7칸 (0.28); F1에서만 새로 역전 1칸; 보조: recall 1위≠DINOv2 13칸 중 F1 1위≠DINOv2 0칸 | class_winner_recall_vs_f1.csv; fig3_class_f1_winner.png | recall 기준 역전 칸 중 F1에서도 역전인 칸 ≤ 1/3 |
| H1 | **기각** | P와 Top-1 모두 D>C>R: 0/11 조건; 불일치: noise5(P X, Top1 X), noise10(P X, Top1 X), noise15(P X, Top1 X), noise25(P X, Top1 X), blur3(P O, Top1 X), blur5(P O, Top1 X), blur7(P O, Top1 X), dark20(P X, Top1 X), dark40(P X, Top1 X), dark60(P X, Top1 X), dark80(P X, Top1 X) | feature_preservation.csv; fig5_preservation_curves.png; fig6_self_retrieval_top1.png | 손상 11조건 중 ≥10에서 평균 P와 자기 원본 Top-1이 모두 D>C>R → 지지, 7~9 부분 지지 |
| H2 | **지지** | Spearman ρ(P, F1 하락): ResNet50 -0.974, CLIP -0.924, DINOv2 -0.975, 전체 -0.950 (p값 참고용) | preservation_vs_f1.csv; preservation_vs_f1_spearman.csv; fig10_preservation_vs_f1drop.png | 모델별 Spearman ρ(클래스×조건 평균 P, F1 하락) 모두 ≤ −0.3 → 지지, 일부 → 부분 지지 |
| H3 | **기각** | NCM 최다 배정 = LR 최다 예측: 8/27 (noise25, blur5, blur7 × 모델 × Seed) | drift_direction.csv; fig8_drift_heatmap.png | noise25·blur5·blur7 × 모델 × Seed 중 과반에서 NCM 최다 배정 클래스 = LR 최다 예측 클래스 |
| H4 | **지지** | LogReg_cvC mCA DINOv2>CLIP>ResNet50; LogReg_cvC mCA_NB DINOv2>CLIP>ResNet50; NCM mCA DINOv2>CLIP>ResNet50; NCM mCA_NB DINOv2>CLIP>ResNet50; kNN10 mCA DINOv2>CLIP>ResNet50; kNN10 mCA_NB DINOv2>CLIP>ResNet50; Seed별로도 모두 D>C>R: 예 | alt_classifiers_mca.csv; fig7_classifier_rank.png | LR, NCM, kNN 모두에서 mCA와 mCA_NB 순위가 같음(D>C>R) |
| H5 | **지지** | 강한 손상 4조건 중 DINOv2 평균 마진 최대 4/4 (noise15: -0.009/-0.002/0.083, noise25: -0.051/-0.032/0.004, blur5: -0.010/0.006/0.085, blur7: -0.038/-0.005/0.031 R/C/D); 마진 AUC > P AUC 33/33 | class_margin.csv; auc_preservation_margin.csv; fig9_margin_curves.png | noise15/25·blur5/7에서 DINOv2 평균 마진 최대 + 마진 AUC > P AUC인 (모델, 조건)이 과반 |
| H6 | **기각** | CLIP−ResNet50 P: Blur +0.006, +0.009, +0.005 (평균 +0.007); Noise -0.151, -0.123, -0.109, -0.088 (평균 -0.118); '절반'을 Blur 평균의 절반으로 해석. 0.05의 절반(0.025)으로 해석하면 기각 | feature_preservation.csv; fig5_preservation_curves.png | Blur 3조건 모두 CLIP P − ResNet50 P ≥ 0.05, Noise 4조건 평균 차이 ≤ 그 절반 |

(이 표는 `hypothesis_judgments.csv`에서 코드로 옮겼다.)

**성격: 탐색적 분석(사후 가설).** 가설은 1부 결과를 본 뒤 세웠고, 판정 기준은 TASK_v3.md에 적힌 대로 결과를 보기 전에 고정해 그대로 썼다. 기준 해석이 필요했던 곳(H6의 "절반", 1-3의 "역전" 정의)은 위 "판단 기록"에 두 해석의 판정을 함께 적었다.

**H*의 교란 요인(분리하지 못함)**: 세 모델은 동시에 다음이 모두 다르다 — 구조(CNN / ViT-B/32 / ViT-S/14), 사전학습 방식(ImageNet 지도학습 / 이미지-텍스트 대조학습 / 자기지도학습), 사전학습 데이터, 크기, 특징 차원(2048 / 512 / 384), 출력 특징 선택(평균 풀링 / 투영된 image_embeds / CLS pooler), 입력 패치 크기(32 / 14). CLIP과 DINOv2는 둘 다 ViT라서 "구조가 같은 계열 안에서도 차이가 난다"까지는 말할 수 있지만, 패치 크기와 크기가 달라 사전학습 방식만의 효과라고 쓰지 않는다. H*가 "부분 지지"인 이유는 H1(유지 순서) 고리가 끊겼기 때문이다: **분류기를 바꿔도 순위는 같고(H4), 클래스 여유(H5)는 순위와 같지만, "원본에 가깝게 남는 정도"의 순서는 정확도 순서와 다르다.**

### 관찰
**2-A 특징 유지 (H1, H6)** — `feature_preservation.csv`, `fig5_preservation_curves.png`, `fig6_self_retrieval_top1.png`
- 정규화 유지도 P는 **11조건 모두 DINOv2가 1위**(예: noise25 0.30, blur7 0.39). 그러나 **ResNet50의 P가 CLIP보다 높은 조건이 8/11**(Noise 4개, Dark 4개), Blur에서는 CLIP과 ResNet50이 거의 같다(차이 평균 +0.007). 자기 원본 검색 Top-1은 **11조건 모두 ResNet50 > CLIP**(noise25 7.7 vs 0.9%, blur7 8.0 vs 2.5%), noise5·dark40·dark60에서는 ResNet50이 DINOv2보다도 높다. → H1(D>C>R) 0/11 조건, **기각**.
- CLIP은 특징 공간이 한쪽으로 몰려 있다(Clean 이미지 간 평균 코사인 s_rand 0.76, ResNet50 0.40, DINOv2 0.15). P는 이것을 보정하도록 정의했지만, 순위만 쓰는 Top-1도 같은 결론(ResNet50 > CLIP)이므로 "CLIP의 기하 때문에 P가 낮게 나온 착시"만으로는 설명되지 않는다.
- 손상 뒤에도 "같은 클래스 다른 이미지들보다 자기 원본에 더 가까운" 비율은 모든 손상 조건에서 ResNet50 ≥ 92.5%, DINOv2 ≥ 92.9%, CLIP ≥ 74.4%(최솟값은 모두 noise25).
- H6: CLIP−ResNet50 P 차이는 Blur 평균 +0.007, Noise 평균 −0.118. **CLIP의 Blur 우위는 특징 유지(P)에서는 보이지 않는다 → 기각.**

**2-B 다른 분류기, 끌려가는 방향, 마진 (H3, H4, H5)** — `alt_classifiers_mca.csv`, `drift_direction.csv`, `class_margin.csv`, `fig7`~`fig9`
- mCA(로지스틱 / NCM / kNN): DINOv2 83.8 / 79.5 / 81.4, CLIP 76.5 / 65.4 / 68.5, ResNet50 67.8 / 58.9 / 65.2. mCA_NB도 세 분류기 모두 D > C > R이고, Seed별로도 모두 같다 → **H4 지지**. 단 CLIP−ResNet50 격차는 분류기에 따라 크게 달라진다(kNN mCA 68.5 vs 65.2로 좁음).
- 끌려가는 방향: NCM의 최다 배정 클래스가 로지스틱 회귀의 최다 예측 클래스와 같은 사례는 **8/27 → H3 기각**. 쏠림 자체는 특징 공간에서도 생긴다(NCM 최다 클래스 비율: CLIP noise25 78.2%, ResNet50 noise25 58.6%, 균등이면 10%). 그러나 쏠리는 클래스는 분류기마다 다르다(CLIP: NCM은 세 조건 모두 frog, 로지스틱은 cat·bird). DINOv2는 덜 쏠린다(NCM 최다 비율 noise25 33.4, blur5 14.4, blur7 18.8% vs ResNet50 58.6 / 24.1 / 43.3, CLIP 78.2 / 33.7 / 45.8%).
- 클래스 마진: 강한 손상 4조건 모두 DINOv2 평균 마진이 가장 크다. 마진 값의 크기는 인코더 기하에 따라 달라지므로(Clean 마진 DINOv2 0.209, ResNet50 0.053, CLIP 0.038) 크기에 덜 민감한 지표로도 확인했다: 마진 < 0 비율(= NCM 오류율)이 **11조건 모두 DINOv2에서 가장 낮고**, Clean 대비 마진 비율도 11조건 모두 DINOv2가 가장 높다.
- CLIP vs ResNet50 마진 < 0 비율: Blur에서 CLIP이 확실히 낮다(blur3 27.7 vs 38.4, blur5 41.9 vs 54.4, blur7 59.2 vs 72.3%). 강한 Noise에서는 오히려 CLIP이 높다(noise15 52.2 vs 51.0, noise25 78.7 vs 73.6%). **CLIP의 Blur 특이성은 P가 아니라 마진에서 나타난다.**

**2-D 유지와 성능의 연결 (H2, H5)** — `preservation_vs_f1.csv`, `auc_preservation_margin.csv`, `fig10_preservation_vs_f1drop.png`
- 클래스×조건 단위 Spearman ρ(P, F1 하락): ResNet50 −0.97, CLIP −0.92, DINOv2 −0.98, 전체 −0.95 → **H2 지지**(점들이 독립이 아니므로 p값은 참고용).
- **단, 이 상관은 대부분 손상 강도 효과다.** 같은 조건 안에서 클래스 10개끼리만 보면 ρ 중앙값은 ResNet50 −0.43, CLIP 0.12, DINOv2 −0.67이고, ρ ≤ −0.3인 조건 수는 6 / 2 / 9개(11개 중). CLIP은 "어느 클래스가 더 떨어지는가"를 P로 설명하지 못한다(`supplement_within_condition_rho*.csv`).
- 이미지 단위 정답 여부(cv_C 3 Seed 다수결) 예측 AUC: P 0.56~0.77, 마진 0.81~0.99. **33/33 (모델, 조건)에서 마진 AUC > P AUC → H5 지지.** 단 마진은 학습 라벨로 만든 클래스 중심을 쓰므로 정답 여부와 가까울 수밖에 없다(마진 < 0이면 NCM 오답). "P는 클래스 정보 없이도 0.56~0.77을 설명한다"와 함께 읽어야 한다.
- 모델 단위 연결(`model_level_link.csv`): 평균 P 순서 D > R > C, 평균 마진 순서 D > C > R, mCA_NB 순서 D > C > R. **정확도 순위와 같은 것은 마진이고, 유지도는 아니다.**

### 가능한 해석 (미검증)
- CLIP은 손상 이미지의 특징이 원본에서 멀어지는 정도(P, Top-1)는 ResNet50보다 크거나 비슷하지만, Blur에서는 클래스 중심 사이의 상대 위치가 더 유지된다. "얼마나 움직였나"보다 "클래스와 무관한 방향으로 움직였나"가 중요할 수 있다.
- 강한 손상에서 특징이 한 영역으로 모이는 현상(NCM 쏠림)은 특징 공간에서 이미 나타나지만, 그 영역이 어느 클래스 경계 안에 들어가는지는 분류기에 따라 다르다. 즉 "noise는 frog처럼 보인다" 같은 의미 해석은 이 데이터로 지지되지 않는다.
- DINOv2가 앞서는 것은 "덜 움직임"과 "클래스 여유 유지"가 함께 나타난 결과로 보인다. 어느 설계 요소(사전학습 방식, 패치 크기, 출력 특징 등) 때문인지는 이 실험이 분리하지 않는다.

### 정보는 특징에 남아 있는가 (개선 전후 절과 연결)
손상 뒤에도 자기 원본이 같은 클래스 다른 이미지들보다 가까운 비율이 ResNet50·DINOv2는 모든 조건에서 92% 이상이고(CLIP은 noise25에서 74.4%), 분류기만 손상 혼합으로 다시 학습하면 원래 하락의 상당 부분이 돌아온다(회복 비율 = 향상 / 원래 하락: noise25에서 ResNet50 0.52, CLIP 0.40, DINOv2 0.40; blur7에서 0.55 / 0.40 / 0.33). 가장 마진이 무너졌던 ResNet50이 가장 큰 비율을 회복했다는 점은, Clean으로만 학습한 경계가 손상 특징을 잘못 읽는 몫이 크다는 해석과 맞는다. 단 (1) 혼합 학습은 평가와 같은 손상 종류·강도를 썼으므로 "알고 있는 손상의 정보가 **선형으로 읽을 수 있는 형태로** 남아 있다"까지만 말할 수 있고, (2) 향상 폭 자체는 원래 하락이 클수록 커서(ρ = 0.97) "특징이 많이 움직인 곳에서 더 좋아졌다"는 식의 해석은 하지 않는다. 또한 혼합 학습 후에도 순위는 같다(87.99 / 83.10 / 79.05, 위 표5).

### 한계
- 특징 공간 지표(코사인, P, 마진)는 인코더별 기하(차원, 이방성: CLIP s_rand 0.76 vs DINOv2 0.15)에 영향을 받는다. P는 무작위 이미지 기준선으로 정규화했고, 순위 기반(Top-1)과 비율 기반(마진 < 0 비율, Clean 대비 마진 비율) 지표로 교차 확인했지만 완전히 보정되지는 않는다.
- 원인을 분리하는 실험이 아니다(교란 요인 목록 위). 세 체크포인트 비교일 뿐이다.
- 사후 가설에 대한 탐색적 분석이다. 10,000장이라 작은 차이도 유의해지므로 크기를 중심으로 읽어야 한다.
- 마진·NCM·kNN은 모두 Clean 학습 특징만 쓴다. 혼합 학습 특징 공간은 분석하지 않았다.
- 불안정 구간 6칸의 클래스 수준 결과는 Seed에 따라 달라진다.

### 새 그림과 한 문장 메시지 (`results/analysis_v3/figures/`)
| 그림 | 한 문장 메시지 |
|---|---|
| `fig1_mca_vs_mca_nb.png` | Dark를 빼도 순위는 같고, 모델 간 격차는 모든 쌍에서 커진다(최대 15.97→20.18pp). |
| `fig2_drop_diff_heatmap.png` | DINOv2의 우위는 거의 모든 조건에서 "덜 떨어짐"이지만, CLIP의 ResNet50 대비 실제 강건성 우위는 Blur에만 있다. |
| `fig3_class_f1_winner.png` | F1로 보면 120칸 모두 DINOv2가 1위이며, recall에서 보이던 클래스별 역전은 대부분 예측 쏠림 때문이다. |
| `fig3b_class_f1_gap.png` | CLIP의 ResNet50 대비 F1 우위는 automobile·ship에서 크고 dog·frog에서 작다. |
| `fig4_instability.png` | ResNet50·CLIP의 강한 손상 6칸은 Seed끼리 답이 80% 미만으로 일치해 클래스 수준 해석을 조심해야 한다. |
| `fig5_preservation_curves.png` | DINOv2가 원본 특징을 가장 잘 유지하지만, CLIP이 ResNet50보다 잘 유지하지는 않는다. |
| `fig6_self_retrieval_top1.png` | 손상 이미지가 10,000장 중 자기 원본을 찾는 비율은 CLIP이 가장 낮다(noise25 0.9%). |
| `fig7_classifier_rank.png` | 로지스틱·NCM·kNN 어느 분류기로 읽어도 DINOv2 > CLIP > ResNet50. |
| `fig8_drift_heatmap.png` | 강한 손상에서 특징은 한 클래스 쪽으로 모이지만(CLIP noise25 78%가 frog 중심), 어느 클래스인지는 분류기마다 다르고 DINOv2는 덜 모인다. |
| `fig9_margin_curves.png` | 클래스 여유(마진)는 DINOv2가 가장 잘 유지하고, CLIP은 Blur에서만 ResNet50보다 여유를 더 지킨다. |
| `fig10_preservation_vs_f1drop.png` | 특징이 덜 유지될수록 F1이 더 떨어지지만, 이 관계는 대부분 손상 강도 차이에서 온다. |

### 예상 질문 추가
7. **Q. 왜 DINOv2인가?** — 이 세 체크포인트 중 DINOv2가 손상 뒤 특징을 가장 잘 유지했고(P 11/11 조건 1위, 예: blur7 0.39 vs 0.28 / 0.28), 클래스 여유도 가장 잘 지켰다(마진 < 0 비율 11/11 조건 최저, blur7 41.6 vs CLIP 59.2, ResNet50 72.3%). 사전학습 방식·패치 크기·크기가 동시에 달라 어느 요소 때문인지는 말할 수 없다(`fig5`, `fig9`).
8. **Q. 공정한 비교인가?** — 같은 테스트 이미지·손상 난수·학습 표본·분류기 절차를 썼고, 분류기를 NCM·kNN으로 바꿔도, Dark를 빼도 순위는 같다(`fig7`, `fig1`). 다만 인코더의 크기·차원·사전학습 데이터가 달라 "같은 조건의 구조 비교"는 아니다. 공정성의 범위는 "공개 체크포인트를 그대로 쓰는 사용자 입장의 비교"다.
9. **Q. 분류기를 바꾸면?** — mCA가 로지스틱 83.8 / 76.5 / 67.8에서 NCM 79.5 / 65.4 / 58.9, kNN 81.4 / 68.5 / 65.2로 바뀌지만 순위는 세 분류기·세 Seed 모두 같다(H4, `fig7`). 다만 쏠리는 클래스는 분류기마다 달라진다(H3 8/27, `fig8`).

### 발표 흐름 점검
| 단계 | 결과가 지지하는가 | 제안 문장 |
|---|---|---|
| 1. 순위는 견고하다 (Dark를 빼도, 분류기를 바꿔도) | **지지** (Ha, H4) | 그대로 사용 |
| 2. 우위가 생기는 위치는 모델마다 다르다 | **부분 지지**: 손상 유형 수준에서는 맞음(CLIP은 Blur만, DINOv2는 거의 전부). 클래스 수준에서는 F1 1위가 120칸 모두 DINOv2라 "클래스마다 1위가 다르다"는 지지되지 않음 | "DINOv2는 거의 모든 손상에서 덜 떨어지고, CLIP의 ResNet50 대비 강건성 우위는 Blur에만 있다. 클래스별 역전처럼 보이던 것은 대부분 예측 쏠림이었다." |
| 3. 손상을 받으면 특징이 특정 클래스 쪽으로 끌려가고, DINOv2는 덜 끌려간다 | **부분 지지**: 모이는 현상과 DINOv2가 덜 모이는 것은 지지, "특정 클래스"는 분류기마다 달라 지지되지 않음(H3 기각) | "강한 손상에서 특징은 한 영역으로 모이고 DINOv2는 덜 모인다. 그 영역이 어느 클래스로 읽히는지는 분류기에 따라 다르다." |
| 4. 그래도 정보는 남아 있다 (혼합 학습 +4~11pp) | **지지(범위 제한)** | "같은 종류의 손상에 대해서는, 분류기만 다시 학습해도 noise25·blur7에서 하락의 33~55%가 돌아온다 — 정보가 선형으로 읽을 수 있는 형태로 남아 있다." |
