# 사전학습 인코더의 이미지 손상 강건성 비교 (CIFAR-10) — 최종 보고서

> 대상: ResNet50(`IMAGENET1K_V2`), CLIP ViT-B/32(`openai/clip-vit-base-patch32`), DINOv2-small(`facebook/dinov2-small`)
> 범위: **이 세 체크포인트를 고정 인코더 + 선형(또는 NCM/kNN) 분류기로 읽었을 때**의 결과다. 원인을 단정하지 않는다.
> 수치 표기: 별도 표시가 없으면 대표 분류기(cv_C), 학습 Seed 42/43/44 평균 ± 표본표준편차(%)다. 모든 수치의 출처 CSV는 각 절에 적었고, 슬라이드용 수치는 `results/analysis_v3/key_numbers.md`에 출처와 함께 모아 두었다.

## 요약: 핵심 결론 4가지

1. **순위 DINOv2 > CLIP > ResNet50은 견고하다.**
   Clean 96.83 / 94.43 / 90.98, mCA 83.78 / 76.49 / 67.82. 손상 11개 조건 모두 순위가 같고, Dark를 빼도(mCA_NB 78.11 / 69.06 / 57.93), 분류기를 NCM·kNN으로 바꿔도, 클래스별 F1로 봐도(120칸 모두 DINOv2 1위) 순위가 바뀌지 않았다.
2. **Clean보다 손상에서 격차가 커지지만, "어디서 덜 떨어지는가"는 모델 쌍마다 다르다.**
   DINOv2는 CLIP·ResNet50보다 거의 모든 조건에서 실제로 덜 떨어진다(강건성 우위 9/11, 10/11). 반면 CLIP의 ResNet50 대비 강건성 우위는 **Blur에서만** 확인됐다(Drop 차이 −7.0 / −17.1 / −20.8pp). Noise·Dark에서 CLIP이 앞서는 것은 Clean 우위가 이어진 결과다.
3. **(탐색적) 순위와 맞는 것은 "특징이 덜 변함"이 아니라 "클래스 여유(마진)"다.**
   ResNet50은 CLIP보다 원본 특징을 더 잘 유지하는데도(유지도 P 8/11 조건, 자기 원본 Top-1 11/11 조건) 정확도는 낮다. 반면 마진 < 0 비율은 11/11 조건에서 DINOv2가 가장 낮고, Blur에서는 CLIP이 ResNet50보다 낮다.
4. **분류기만 손상 혼합으로 다시 학습해도 하락의 상당 부분이 돌아온다(같은 종류의 손상에 한해).**
   mCA +11.23 / +6.61 / +4.21pp (ResNet50 / CLIP / DINOv2), Clean 하락은 1pp 이내(−0.68 / −0.36 / −0.19pp). 개선 후에도 순위는 같다(79.05 / 83.10 / 87.99). 처음 보는 손상에 강해졌다는 뜻은 아니다.

**한 문장 결론: 순위는 견고하고, 승부는 '덜 움직임'보다 '클래스 여유'에서 갈린다.**

---

## 1. 연구 질문

| # | 질문 | 답 (절) |
|---|---|---|
| Q1 | 고정 인코더 + 선형 분류기에서 노이즈·블러·어둡게 하기 손상에 정확도가 얼마나 떨어지는가? | 3절 표1·표2 |
| Q2 | Clean 1위가 mCA에서도 1위인가? 강도·지표·분류기에 따라 순위가 바뀌는가? | 예 / 바뀌지 않음 (3·4절) |
| Q3 | 정확도 우위는 "덜 떨어져서"인가, "Clean에서 앞선 만큼"인가? | 모델 쌍마다 다름 (4절) |
| Q4 | 어떤 클래스가 무너지고, 예측은 어디로 쏠리는가? | 5절 |
| Q5 | (탐색) 특징 공간에서 무엇이 순위와 맞는가? | 클래스 여유(마진) (6절) |
| Q6 | (개선) 분류기만 손상 혼합으로 다시 학습하면 Clean을 1pp 넘게 잃지 않고 mCA가 오르는가? | 예, 세 모델 모두 (7절) |

## 2. 방법

| 항목 | 설정 |
|---|---|
| 데이터 | CIFAR-10. 학습: 클래스당 2,000장(총 20,000), 학습 표본 Seed 42/43/44(Seed마다 다른 학습 이미지). 테스트: 10,000장 전체, 모든 조건·모델·Seed에 같은 이미지 |
| 인코더 (고정) | ResNet50 `IMAGENET1K_V2`(2048차원), CLIP `openai/clip-vit-base-patch32` image_embeds(512), DINOv2 `facebook/dinov2-small` pooler_output(384). 모델별 기본 전처리 사용 |
| 손상 | 32x32 원본에 적용한 뒤 모델 전처리. Gaussian noise σ = 5/10/15/25(0~255 단위, 이미지 인덱스별 고정 난수), Gaussian blur 커널 3/5/7, Dark: 모든 픽셀에서 20/40/60/80 빼기 (그림 `figures/corruption_examples.png`) |
| 분류기 | 특징 L2 정규화 → Logistic Regression(lbfgs). 대표 cv_C: 학습 데이터 5-fold CV로 C ∈ {0.01, 0.1, 1, 10, 100, 1000} 선택. 보조: C=1 고정. 특징 분석에서는 NCM(최근접 클래스 중심), kNN(k=10)도 사용 |
| 학습 데이터의 손상 | 기본 실험: 없음(Clean만). 개선 실험: 25%씩 Clean/Noise/Blur/Dark (7절) |
| 주 지표 | mCA = 유형 안에서 강도 평균 → 3유형 같은 비중 평균. mCA_NB = Dark를 뺀 같은 지표. Seed별 계산 후 평균 ± 표본표준편차 |
| 보조 지표 | Clean 정확도, 조건별 정확도, Drop(pp) = Clean − 조건, Retention(%) = 조건 / Clean × 100, 클래스별 recall·F1 |
| 짝지은 비교 | Seed별, 같은 테스트 이미지 단위. paired bootstrap(이미지 재표집 2,000회) 95% CI, McNemar exact test, Seed마다 36개 검정(3쌍×12조건)에 Holm 보정 |
| 실행 환경 | CPU(i5-11300H), torch 2.15.0+cpu. 기본 실험 약 10.7시간 |

**해석 원칙**
- 서로 다른 손상 유형의 강도는 단위가 달라 직접 비교하지 않는다("blur7이 noise25보다 심하다"고 말하지 않음). "유형 평균이 가장 낮다"는 말은 **이번에 고른 강도 범위 안에서**만 성립한다.
- 테스트가 10,000장이라 작은 차이도 유의해진다. 유의성보다 **차이의 크기(pp)**로 판단한다.
- 6절 특징 수준 분석은 기본 결과를 본 뒤 세운 가설에 대한 **탐색적 분석**이다. 판정 기준은 결과를 보기 전에 문서로 고정했고(`archive/TASK_v3.md`), 기각된 가설도 그대로 보고한다.

### 결과 검증 (`results/analysis_robustness_train20000_test10000/verify_report.txt`)
- **필수 검사 17개 모두 통과**: summary 72행, per_seed 216행, predictions 1,080,000행. 중복·결측 없음. predictions로 다시 계산한 정확도가 per_seed cv_C와 일치. 모든 모델·Seed·조건이 같은 테스트 인덱스를 같은 순서로 사용.
- 강도가 커지는데 정확도가 1pp 넘게 오르는 곳: 없음.
- 선택된 C: ResNet50 10/10/10, CLIP 10/10/10, DINOv2 1/10/1 (Seed 42/43/44). 탐색 범위 끝값(0.01, 1000)인 경우 없음.
- 경고 34개 = 예측 쏠림(한 클래스 예측이 25% 초과). 모두 가장 강한 손상(noise25, blur5, blur7 등)에서 발생했고, 오류가 아니라 손상으로 분류기가 무너지는 모습으로 보고 5절에서 해석한다.
- 특징 분석용 캐시 45개 파일의 모양·L2 노름, 테스트 라벨 10,000장 일치도 확인했다(`results/analysis_v3/start_check.txt`, 부록 C).
- 보고서·발표 문서의 소수 수치는 `src/check_v3_consistency.py`로 CSV와 대조했다(`results/analysis_v3/consistency_check.txt`).

---

## 3. 결과 ①: 기본 강건성

### 표1. Clean, 유형 평균, mCA (cv_C)
| 모델 | Clean | Noise 평균 | Blur 평균 | Dark 평균 | **mCA** | mCA/Clean | mCA_NB (Dark 제외) |
|---|---|---|---|---|---|---|---|
| ResNet50 | 90.98 ± 0.10 | 65.28 ± 0.60 | 50.58 ± 0.50 | 87.60 ± 0.18 | **67.82 ± 0.26** | 74.5 ± 0.3% | 57.93 ± 0.37 |
| CLIP | 94.43 ± 0.18 | 69.14 ± 0.45 | 68.99 ± 1.32 | 91.34 ± 0.09 | **76.49 ± 0.50** | 81.0 ± 0.5% | 69.06 ± 0.71 |
| DINOv2 | 96.83 ± 0.07 | 78.86 ± 0.17 | 77.35 ± 0.10 | 95.14 ± 0.08 | **83.78 ± 0.08** | 86.5 ± 0.1% | 78.11 ± 0.13 |

(출처: `analysis_robustness_train20000_test10000/mca_summary.csv`, `analysis_v3/mca_nb_summary.csv`. 그림: `figures/mca_bar.png`, `results/analysis_v3/figures/fig1_mca_vs_mca_nb.png`)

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

(출처: `accuracy_table.csv`. 그림: `figures/severity_curves.png`, `figures/drop_heatmap.png`)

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

조건별 McNemar 108개(3쌍×12조건×3 Seed)는 Holm 보정 후 모두 유의(가장 큰 보정 p = 8.1×10⁻⁹). (출처: `paired_bootstrap_models.csv`, `mcnemar_models.csv`)

### 순위는 지표·분류기를 바꿔도 같다
| 확인 | 결과 | 출처 |
|---|---|---|
| Dark 제외 (mCA_NB) | 78.11 / 69.06 / 57.93, 3 Seed 모두 같은 순위. 모델 쌍 격차는 모두 커짐: CLIP−ResNet50 8.67→11.13, DINOv2−CLIP 7.29→9.04, DINOv2−ResNet50 15.97→20.18pp. 9개(3쌍×3 Seed) bootstrap CI 모두 0을 포함하지 않음(하한 최솟값 8.07pp). → Dark는 순위가 아니라 **격차를 작게 보이게** 했다. | `mca_nb_gaps.csv`, `mca_nb_pairs_bootstrap.csv`, `fig1` |
| C=1 고정 | mCA 66.06 ± 0.21 / 75.27 ± 0.32 / 83.67 ± 0.16 (ResNet50 / CLIP / DINOv2), 순위 같음 | `mca_summary.csv` |
| 분류기 교체 | mCA 로지스틱 83.8 / 76.5 / 67.8, NCM 79.5 / 65.4 / 58.9, kNN 81.4 / 68.5 / 65.2 (DINOv2 / CLIP / ResNet50). mCA_NB도 같은 순위이고 Seed별로도 모두 같음. 단 CLIP−ResNet50 격차는 kNN에서 크게 좁아짐 | `alt_classifiers_mca.csv`, `fig7_classifier_rank.png` |
| 클래스별 F1 | 120칸(12조건 × 10클래스) 모두 F1 1위가 DINOv2 (5절) | `class_winner_recall_vs_f1.csv`, `fig3` |

**Q2의 답**: DINOv2가 Clean과 mCA 모두 1위이고, 순위가 뒤바뀌는 강도·지표·분류기는 없었다. 다만 2·3위(CLIP vs ResNet50) 격차의 **크기**는 분류기에 따라 달라지므로 강조하지 않는다.

---

## 4. 결과 ②: 정확도 우위 = 강건성 우위인가?

정확도가 높다고 더 강건한 것은 아니다. Clean에서 앞선 만큼 손상에서도 앞선 것인지(**Clean 우위 이월**), 실제로 덜 떨어진 것인지(**강건성 우위**)를 조건마다 나눴다. 판정은 모델 쌍의 Drop 차이(A − B)의 paired bootstrap CI로 하고, 3 Seed가 일치할 때만 확정했다(Clean이 높은 쪽을 A로 둠).

### 표4. 조건별 판정 (Drop 차이, pp, Seed 평균)
| 조건 | CLIP − ResNet50 | DINOv2 − CLIP | DINOv2 − ResNet50 |
|---|---|---|---|
| noise 5 | −0.2 이월 | −1.7 **우위** | −1.9 **우위** |
| noise 10 | −1.0 불확정 | −4.3 **우위** | −5.3 **우위** |
| noise 15 | −0.1 이월 | −9.4 **우위** | −9.5 **우위** |
| noise 25 | −0.4 불확정 | −13.9 **우위** | −14.3 **우위** |
| blur 3 | −7.0 **우위** | −1.4 불확정 | −8.4 **우위** |
| blur 5 | −17.1 **우위** | −5.7 **우위** | −22.8 **우위** |
| blur 7 | −20.8 **우위** | −10.7 **우위** | −31.5 **우위** |
| dark 20 | −0.1 이월 | −0.2 이월 | −0.3 불확정 |
| dark 40 | −0.2 이월 | −0.6 **우위** | −0.8 **우위** |
| dark 60 | −0.5 이월 | −1.6 **우위** | −2.1 **우위** |
| dark 80 | −0.4 이월 | −3.3 **우위** | −3.6 **우위** |
| **강건성 우위 합계** | **3 / 11 (Blur만)** | **9 / 11** | **10 / 11** |

(우위 = 강건성 우위, 이월 = Clean 우위 이월. 출처: `robustness_vs_carryover.csv`, `robustness_vs_carryover_summary.csv`. 그림: `results/analysis_v3/figures/fig2_drop_diff_heatmap.png`)

**해석**
- DINOv2의 우위는 거의 모든 조건에서 "덜 떨어짐"이다.
- CLIP은 11개 손상 조건 모두 ResNet50보다 정확도가 높지만, **실제로 덜 떨어지는 것은 Blur뿐**이다. Noise의 Drop 차이는 −0.2 / −1.0 / −0.1 / −0.4pp로 작고, 강건성 우위로 확정된 Noise 조건은 0개다(불확정 2개는 Seed 1개에서만 유의). 따라서 "CLIP은 노이즈에 강하다"가 아니라 **"CLIP의 Noise 우위는 Clean 우위의 이월이며, 실제 강건성 우위는 확인되지 않았다"**고 쓴다.
- 참고: 사전 가설 Hb("Noise 4조건 중 ≥3 이월")는 기준상 기각이었다(이월 2, 불확정 2). 반대 증거(Noise 강건성 우위 확정)도 없다.
- Retention만 보면 오해할 수 있다: noise25에서 CLIP과 ResNet50의 Drop은 거의 같지만(55.35 vs 55.77pp) 절대 정확도는 39.08 vs 35.20이다. 강건성 비교는 절대 정확도와 Drop 차이를 함께 본다.

---

## 5. 결과 ③: 클래스 수준 — 무너지는 클래스와 예측 쏠림

### 5-1. 클래스별 "역전"은 대부분 예측 쏠림의 착시였다
recall로 보면 일부 칸에서 순위가 뒤집혀 보인다(예: ResNet50 Blur의 bird recall, CLIP Blur의 cat recall이 높게 남음). 그러나 이는 모든 이미지를 그 클래스로 찍어서 생긴 값이다(정밀도 저하가 recall에 반영되지 않음).
- F1로 보면 **120칸 모두 F1 1위가 DINOv2**. recall 1위가 DINOv2가 아니던 13칸은 F1에서 0칸이 됐다.
- 전체 순위(D > C > R) 기준 recall 역전 25칸 중 F1에서도 역전인 칸은 7칸이며, 모두 2·3위 역전(ResNet50 > CLIP: noise10 dog, noise15 deer·dog·truck, noise25 deer·truck, blur7 dog)이다.
- 따라서 클래스별 결론은 **F1 기준**으로 쓴다. (출처: `class_winner_recall_vs_f1.csv`, `class_f1.csv`, 그림 `fig3_class_f1_winner.png`)

### 표5. 손상으로 F1이 가장 많이 떨어진 클래스 (Clean F1 − 유형 평균 F1, pp)
| 모델 | Noise | Blur | Dark | 가장 덜 떨어진 클래스 (Noise / Blur / Dark) |
|---|---|---|---|---|
| ResNet50 | horse 31.8 | deer 48.0 | cat 4.6 | dog / airplane / ship |
| CLIP | deer 35.4 | frog 36.7 | cat 5.2 | airplane / ship / ship |
| DINOv2 | cat 23.6 | cat 26.8 | cat 3.1 | automobile / ship / ship |

(출처: `results/analysis_v3/supplement_most_dropped_f1.csv`. recall 기준 표(`most_dropped_class.csv`)와는 9칸 중 2칸만 같은 클래스다.)

### 표6. 가장 많은 혼동 쌍 (참 → 예측, 3 Seed 합산, 해당 유형 전체 강도)
| 모델 | Clean | Noise | Blur | Dark |
|---|---|---|---|---|
| ResNet50 | cat→dog (240), dog→cat (238) | horse→deer (3,864), automobile→frog (2,332) | deer→bird (3,781), frog→bird (2,709) | dog→cat (1,239), cat→dog (993) |
| CLIP | dog→cat (180), cat→dog (139) | horse→deer (3,017), dog→cat (2,173) | dog→cat (3,499), frog→cat (2,803) | dog→cat (1,210), cat→dog (585) |
| DINOv2 | dog→cat (135), cat→dog (81) | dog→cat (2,798), horse→deer (2,480) | dog→cat (2,483), horse→deer (1,147) | dog→cat (774), cat→dog (409) |

(출처: `top_confusion_pairs.csv`. 그림: `figures/class_recall_heatmap.png`, `figures/confusion_representative.png`)

**관찰**
- dog↔cat은 Clean에서도 가장 흔한 오류이고, 손상 시 더 커진다(세 모델 공통).
- 강한 손상에서는 로지스틱 회귀의 예측이 한 클래스로 쏠린다: ResNet50 blur7 'bird' 49.2 / 47.2%(Seed 42 / 43), Seed 44는 'cat' 37.0%; ResNet50 noise25 'frog' 42.3 / 42.0%; CLIP blur7 'cat' 32.2~39.8%.
- Dark에서는 클래스별 하락이 모두 작다(F1 기준 최대 5.2pp).

### 5-2. 쏠리는 클래스는 분류기·Seed에 따라 달라진다
- **분류기 불안정 구간 6칸**: Seed 3개가 같은 이미지에 같은 답을 낸 비율이 80% 미만인 칸 — ResNet50 noise15(78.6), noise25(64.5), blur5(69.6), blur7(62.7), CLIP noise25(67.2), blur7(77.3)%. DINOv2는 최솟값 81.0%로 해당 없음. 이 칸들의 클래스 수준 결과(예: ResNet50 blur7 bird/bird/cat)는 학습 표본에 따라 달라지므로 단정하지 않는다. 정확도 평균(Seed SD ≤ 2.62)은 쓸 수 있다. (`instability.csv`, `fig4_instability.png`)
- 특징 공간에서도 쏠림은 생기지만(6-2절), NCM이 가장 많이 배정한 클래스와 로지스틱의 최다 예측 클래스가 같은 경우는 27개 중 8개뿐이다. 따라서 **"노이즈 이미지는 개구리처럼 보인다" 같은 의미 해석은 하지 않는다.**
- 참고(관찰로만 둠): CLIP의 ResNet50 대비 F1 우위는 automobile·ship에서 크고 dog·frog에서 작다(인공물 4클래스 평균 11.0pp, 동물 6클래스 평균 6.0pp). 다만 horse(9.3)가 airplane(9.3)과 같아 "인공물에 몰린다"고 쓰지는 않는다. (`class_f1_gap_by_class.csv`, `fig3b_class_f1_gap.png`)

---

## 6. 결과 ④: 특징 수준 분석 (탐색적)

새 특징 추출·재학습 없이 기존 특징 캐시와 `predictions.csv`만 사용했다. 질문: "모델 간 강건성 차이는 분류기가 아니라 특징 추출 단계에서 이미 만들어지는가?"

**사용한 특징 지표**
- **유지도 P**: 손상 이미지 특징과 자기 원본 특징의 코사인 유사도를, 무작위 이미지 쌍의 기준선으로 정규화한 값(1 = 그대로, 0 = 무작위 수준).
- **자기 원본 Top-1**: 손상 이미지가 Clean 10,000장 중 자기 원본을 가장 가깝게 찾는 비율.
- **클래스 마진**: (정답 클래스 중심과의 유사도) − (가장 가까운 오답 클래스 중심과의 유사도). 마진 < 0 비율 = NCM 오류율.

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

(이 표는 `results/analysis_v3/hypothesis_judgments.csv`에서 옮겼다. 가설 원문은 `archive/TASK_v3.md`.)

**H*가 "부분 지지"인 이유**: 분류기를 바꿔도 순위는 같고(H4), 클래스 여유(H5)는 순위와 같지만, "원본에 가깝게 남는 정도"의 순서는 정확도 순서와 다르다(H1 기각).

### 6-1. 특징 유지: DINOv2는 가장 덜 변하지만, CLIP이 ResNet50보다 덜 변하지는 않는다
- 유지도 P는 **11조건 모두 DINOv2가 1위**(예: noise25 0.30, blur7 0.39). 그러나 **ResNet50의 P가 CLIP보다 높은 조건이 8/11**(Noise 4개, Dark 4개)이고, Blur에서는 거의 같다(차이 평균 +0.007).
- 자기 원본 Top-1은 **11조건 모두 ResNet50 > CLIP**(noise25 7.7 vs 0.9%, blur7 8.0 vs 2.5%). noise5·dark40·dark60에서는 ResNet50이 DINOv2보다도 높다.
- CLIP은 특징 공간이 한쪽으로 몰려 있다(Clean 이미지 간 평균 코사인 0.76, ResNet50 0.40, DINOv2 0.15). P는 이를 보정하도록 정의했고, 순위만 쓰는 Top-1도 같은 결론이므로 "CLIP 기하 때문의 착시"만으로는 설명되지 않는다.
- (출처: `feature_preservation.csv`, 그림 `fig5_preservation_curves.png`, `fig6_self_retrieval_top1.png`)

### 6-2. 클래스 여유(마진)와 쏠림
- 강한 손상 4조건 모두 DINOv2 평균 마진이 가장 크다. 마진 값의 크기는 인코더 기하에 따라 다르므로(Clean 마진 DINOv2 0.209, ResNet50 0.053, CLIP 0.038), 크기에 덜 민감한 **마진 < 0 비율**로도 확인했다: **11조건 모두 DINOv2가 가장 낮다.**
- CLIP vs ResNet50의 마진 < 0 비율: Blur에서는 CLIP이 확실히 낮다(blur3 27.7 vs 38.4, blur5 41.9 vs 54.4, blur7 59.2 vs 72.3%). 강한 Noise에서는 오히려 CLIP이 높다(noise15 52.2 vs 51.0, noise25 78.7 vs 73.6%). → **CLIP의 Blur 강건성 우위(4절)는 유지도 P가 아니라 마진에서 나타난다.**
- 쏠림: NCM 최다 클래스 비율(균등이면 10%)은 noise25 / blur5 / blur7에서 DINOv2 33.4 / 14.4 / 18.8%, ResNet50 58.6 / 24.1 / 43.3%, CLIP 78.2 / 33.7 / 45.8%. **DINOv2가 가장 덜 모인다.** 그러나 모이는 영역이 어느 클래스로 읽히는지는 분류기마다 다르다(H3 기각, 5-2절).
- (출처: `class_margin.csv`, `drift_direction.csv`, `supplement_concentration.csv`, 그림 `fig8_drift_heatmap.png`, `fig9_margin_curves.png`)

### 6-3. 유지도·마진과 성능의 연결
- 클래스×조건 단위 Spearman ρ(P, F1 하락): ResNet50 −0.97, CLIP −0.92, DINOv2 −0.98. **단, 이 상관은 대부분 손상 강도 효과다.** 같은 조건 안의 10개 클래스끼리만 보면 ρ 중앙값은 −0.43 / 0.12 / −0.67이고, ρ ≤ −0.3인 조건은 11개 중 6 / 2 / 9개다. 즉 "특징이 덜 유지되는 클래스일수록 더 떨어진다"는 주장은 하지 않는다. (`supplement_within_condition_rho*.csv`, `fig10_preservation_vs_f1drop.png`)
- 이미지 단위 정답 여부 예측 AUC: P 0.56~0.77, 마진 0.81~0.99. 33/33 (모델, 조건)에서 마진이 높다. 단 마진은 학습 라벨로 만든 클래스 중심을 쓰므로 정답 여부와 가까울 수밖에 없다. 그래서 주장은 "마진이 더 잘 맞힌다"가 아니라 아래의 **모델 단위 순서 비교**다.
- 모델 단위 순서(`model_level_link.csv`): 평균 P D > R > C, 평균 마진 D > C > R, mCA_NB D > C > R. **정확도 순위와 같은 것은 마진이고, 유지도는 아니다.**

### 6-4. 정보는 특징에 남아 있다 (7절과 연결)
손상 뒤에도 "같은 클래스 다른 이미지들보다 자기 원본에 더 가까운" 비율은 모든 손상 조건에서 ResNet50 ≥ 92.5%, DINOv2 ≥ 92.9%, CLIP ≥ 74.4%(최솟값은 모두 noise25)다. 분류기만 손상 혼합으로 다시 학습하면 원래 하락의 상당 부분이 돌아온다(회복 비율 = 향상 / 원래 하락: noise25 0.52 / 0.40 / 0.40, blur7 0.55 / 0.40 / 0.33, ResNet50 / CLIP / DINOv2). 마진이 가장 무너졌던 ResNet50이 가장 큰 비율을 회복했다 — Clean으로만 학습한 분류 경계가 손상 특징을 잘못 읽는 몫이 크다는 해석과 맞는다. 단 향상 폭 자체는 원래 하락과 ρ = 0.97이라(바닥 효과) 향상 폭이 아니라 회복 비율로만 비교한다. (`supplement_mixed_link.csv`)

### 가능한 해석 (미검증)
- "얼마나 움직였나"보다 "클래스와 무관한 방향으로 움직였나"가 중요할 수 있다. CLIP은 Blur에서 원본에서 멀어지는 정도는 ResNet50과 비슷하지만 클래스 중심 사이의 상대 위치가 더 유지된다.
- DINOv2가 앞서는 것은 "덜 움직임"과 "클래스 여유 유지"가 함께 나타난 결과로 보인다. 어느 설계 요소 때문인지는 이 실험이 분리하지 않는다(8절 한계).

---

## 7. 결과 ⑤: 개선 실험 — 손상 혼합 학습

**설계(결과를 보기 전에 고정)**: 기준선은 3절의 Clean 학습 cv_C. 개선안은 같은 학습 이미지 인덱스(Seed 42/43/44, 클래스당 2,000장)에서 클래스마다 정확히 25%씩 Clean/Noise/Blur/Dark로 바꾸고, 손상 강도는 평가 강도 중 균등 무작위(RNG seed 7000+학습 Seed, `train_assignment.csv`). 인코더 고정, C는 학습 데이터 5-fold CV(선택된 C: ResNet50 10/10/10, CLIP 100/10/10, DINOv2 10/10/10; 끝값 없음). 테스트 특징은 기본 실험 캐시를 그대로 사용. **성공 기준: Seed 평균 mCA 상승 그리고 Clean 하락 ≤ 1pp.**

### 표7. 개선 전후 (Seed 평균 ± SD, 변화 = 혼합 − Clean 학습)
| 모델 | Clean 전 → 후 | ΔClean | mCA 전 → 후 | ΔmCA | ΔNoise 평균 | ΔBlur 평균 | ΔDark 평균 | 기준 |
|---|---|---|---|---|---|---|---|---|
| ResNet50 | 90.98 ± 0.10 → 90.30 ± 0.14 | −0.68 ± 0.07 | 67.82 ± 0.26 → 79.05 ± 0.10 | **+11.23 ± 0.16** | +12.94 ± 0.55 | +20.98 ± 0.18 | −0.23 ± 0.05 | 충족 |
| CLIP | 94.43 ± 0.18 → 94.07 ± 0.20 | −0.36 ± 0.19 | 76.49 ± 0.50 → 83.10 ± 0.09 | **+6.61 ± 0.58** | +9.93 ± 0.61 | +9.31 ± 1.43 | +0.58 ± 0.25 | 충족 |
| DINOv2 | 96.83 ± 0.07 → 96.64 ± 0.13 | −0.19 ± 0.10 | 83.78 ± 0.08 → 87.99 ± 0.12 | **+4.21 ± 0.16** | +6.78 ± 0.30 | +5.84 ± 0.16 | +0.00 ± 0.16 | 충족 |

### 표8. 짝지은 비교 (혼합 − Clean 학습, pp, paired bootstrap 95% CI)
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

McNemar(Holm, Seed마다 36개 검정): 유의한 조건 수 ResNet50 26/36, CLIP 26/36, DINOv2 18/36. 유의하지 않은 조건은 모두 Clean, noise5, Dark 계열. Noise 10~25와 Blur 3~7은 세 모델·세 Seed 모두 유의하게 개선. (출처: `results/analysis_mixed_train20000_test10000/`)

### 표9. 강도별 변화 (Seed 평균 정확도, 전 → 후)
| 조건 | ResNet50 | CLIP | DINOv2 |
|---|---|---|---|
| noise 25 | 35.20 → 64.27 (+29.06) | 39.08 → 61.37 (+22.29) | 55.35 → 71.82 (+16.47) |
| blur 7 | 27.24 → 62.37 (+35.13) | 51.52 → 68.78 (+17.26) | 64.61 → 75.15 (+10.53) |
| blur 3 | 73.49 → 79.84 (+6.35) | 83.93 → 86.83 (+2.90) | 87.77 → 89.90 (+2.13) |
| dark 20 | 90.58 → 89.92 (−0.65) | 94.15 → 94.11 (−0.04) | 96.70 → 96.55 (−0.15) |

(그림: `figures/mixed_vs_baseline.png`)

**관찰**
- 손상이 강할수록, 원래 약한 모델일수록 개선 폭이 크다(ResNet50 blur7 +35.13pp).
- 대가: ResNet50은 Clean 하락이 세 Seed 모두 CI가 0 아래(−0.61~−0.75pp)이고 McNemar로도 유의하다. 1pp 기준 안이지만 "비용이 없다"고는 말할 수 없다. DINOv2의 Clean 변화는 세 Seed 모두 CI가 0을 포함한다.
- 개선 후에도 순위는 DINOv2(87.99) > CLIP(83.10) > ResNet50(79.05)로 같고, Clean 학습 DINOv2(83.78)가 혼합 학습 ResNet50(79.05)보다 높다. 인코더 선택의 효과가 사라지지는 않는다.
- **해석의 한계**: 학습과 평가가 같은 3가지 손상 종류·같은 강도 값을 썼다(테스트 이미지는 다름). 이 결과는 "알고 있는 손상에 맞춘 분류기 보정"의 효과이며, 처음 보는 손상(예: JPEG 압축, 움직임 흐림)에 대한 강건성은 측정하지 않았다.

---

## 8. 한계

- **원인을 분리하지 못한다**: 세 인코더는 구조(CNN / ViT-B/32 / ViT-S/14), 사전학습 방식(ImageNet 지도학습 / 이미지-텍스트 대조학습 / 자기지도학습), 사전학습 데이터, 크기, 특징 차원(2048 / 512 / 384), 출력 특징 선택(평균 풀링 / 투영된 image_embeds / CLS pooler), 입력 패치 크기(32 / 14)가 동시에 다르다. CLIP과 DINOv2는 둘 다 ViT라 "같은 구조 계열 안에서도 차이가 난다"까지만 말할 수 있다. 이 연구는 **"공개 체크포인트를 그대로 쓰는 사용자 입장의 비교"**다.
- **선형(및 NCM/kNN) 분류기만 평가**: 인코더를 미세조정하면 결과가 달라질 수 있다.
- **저해상도·단일 데이터셋**: CIFAR-10 32x32 이미지를 224 입력으로 확대해 쓴다. 손상도 32x32에서 적용되어 blur 커널 7은 이미지 크기에 비해 매우 강하다.
- **인공 손상 3종, 고른 강도만**: 유형 간 강도는 비교할 수 없고, mCA 값은 고른 강도 범위에 따라 달라진다. 압축·움직임 흐림·색 변화 등은 포함하지 않았다.
- **변동 요인**: Seed는 학습 표본만 바꾸고 테스트 이미지와 손상 난수는 고정했다. 표준편차는 학습 표본에 따른 변동만, bootstrap CI는 테스트 이미지 재표집에 따른 불확실성만 반영한다(Seed 3개라 추정도 거침).
- **특징 지표의 기하 의존성**: 코사인·P·마진은 인코더별 기하(차원, 이방성)에 영향을 받는다. 순위 기반(Top-1)·비율 기반(마진 < 0 비율) 지표로 교차 확인했지만 완전히 보정되지는 않는다. 마진·NCM·kNN은 Clean 학습 특징만 썼다.
- **6절은 사후 가설에 대한 탐색적 분석**이다.
- **개선 실험**은 평가와 같은 손상 종류·강도로 학습했다. 혼합 비율(25%씩)과 강도 분포도 하나만 시험했다.

## 9. 재현 방법

```bash
conda activate cv
python -m pip install -r requirements.txt
set PYTHONUTF8=1                              # Windows

# 1) 기본 실험: 특징 추출 + 분류기 학습·평가 (CPU 약 10.7시간, 특징 캐시는 data/feature_cache)
python src/step5_robustness.py
# 2) 검증 → results/analysis_robustness_train20000_test10000/verify_report.txt
python src/verify.py
# 3) 기본 분석: 표·그림 → results/analysis_robustness_train20000_test10000/, figures/
python src/analyze_robustness.py
# 4) 개선 실험과 전후 비교
python src/step6_mixed_training.py
python src/analyze_mixed.py
# 5) 추가 분석(해석 보정 + 특징 수준) → results/analysis_v3/
python src/analyze_v3_correction.py
python src/analyze_v3_features.py
python src/analyze_v3_supplement.py
python src/build_v3_key_numbers.py
python src/check_v3_consistency.py           # 문서 수치 ↔ CSV 대조
```

동작 확인(quick): `python src/step5_robustness.py --quick`, `python src/verify.py --run robustness_quick`, `python src/analyze_robustness.py --run robustness_quick --figdir results/analysis_robustness_quick/figures`, `python src/analyze_v3_correction.py --quick`.
5)의 v3 분석은 처음부터 두 번 실행해 CSV가 바이트 단위로 같음을 확인했다(bootstrap seed 2026, 대조군 seed 0 고정).

---

## 부록 A. 그림 목록과 한 문장 메시지

발표용으로 번호를 붙인 사본은 `results/analysis_v3/presentation_figures/`(01~15)에 있다. 슬라이드 흐름은 `docs/PRESENTATION_BRIEF.md`.

| 그림 | 한 문장 메시지 |
|---|---|
| `figures/corruption_examples.png` | 32x32 원본에 노이즈·블러·어둡게 하기를 4/3/4단계로 적용했다. |
| `figures/severity_curves.png` | 강도가 올라갈수록 세 모델 모두 떨어지지만 순서(DINOv2 > CLIP > ResNet50)는 끝까지 유지된다. |
| `figures/mca_bar.png` | Clean 격차(최대 5.9pp)보다 mCA 격차(최대 16.0pp)가 훨씬 크다. |
| `figures/drop_heatmap.png` | 손상 피해는 Blur·Noise에 몰려 있고 Dark는 거의 영향이 없다. ResNet50 blur7은 63.7pp 하락. |
| `figures/class_recall_heatmap.png` | 클래스별 recall 변화(쏠림이 섞여 있으므로 클래스 결론은 F1 표5를 쓴다). |
| `figures/confusion_representative.png` | 강한 손상에서는 예측이 한 클래스로 쏠린다(어느 클래스인지는 분류기·Seed에 따라 다름). |
| `figures/mixed_vs_baseline.png` | 분류기만 손상 혼합으로 다시 학습하면 Clean을 1pp 안쪽으로 잃고 mCA가 4~11pp 오른다(같은 종류의 손상 기준). |
| `fig1_mca_vs_mca_nb.png` | Dark를 빼도 순위는 같고, 모델 간 격차는 모든 쌍에서 커진다(최대 15.97→20.18pp). |
| `fig2_drop_diff_heatmap.png` | DINOv2의 우위는 거의 모든 조건에서 "덜 떨어짐"이지만, CLIP의 ResNet50 대비 실제 강건성 우위는 Blur에만 있다. |
| `fig3_class_f1_winner.png` | F1로 보면 120칸 모두 DINOv2가 1위이며, recall에서 보이던 클래스별 역전은 대부분 예측 쏠림 때문이다. |
| `fig3b_class_f1_gap.png` | CLIP의 ResNet50 대비 F1 우위는 automobile·ship에서 크고 dog·frog에서 작다. |
| `fig4_instability.png` | ResNet50·CLIP의 강한 손상 6칸은 Seed끼리 답이 80% 미만으로 일치해 클래스 수준 해석을 조심해야 한다. |
| `fig5_preservation_curves.png` | DINOv2가 원본 특징을 가장 잘 유지하지만, CLIP이 ResNet50보다 잘 유지하지는 않는다. |
| `fig6_self_retrieval_top1.png` | 손상 이미지가 10,000장 중 자기 원본을 찾는 비율은 CLIP이 가장 낮다(noise25 0.9%). |
| `fig7_classifier_rank.png` | 로지스틱·NCM·kNN 어느 분류기로 읽어도 DINOv2 > CLIP > ResNet50. |
| `fig8_drift_heatmap.png` | 강한 손상에서 특징은 한 영역으로 모이지만, 어느 클래스인지는 분류기마다 다르고 DINOv2는 덜 모인다. |
| `fig9_margin_curves.png` | 클래스 여유(마진)는 DINOv2가 가장 잘 유지하고, CLIP은 Blur에서만 ResNet50보다 여유를 더 지킨다. |
| `fig10_preservation_vs_f1drop.png` | 특징이 덜 유지될수록 F1이 더 떨어지지만, 이 관계는 대부분 손상 강도 차이에서 온다. |

(`fig*` 파일은 `results/analysis_v3/figures/`에 있다.)

## 부록 B. 예상 질문과 답

1. **차이가 작은데 유의한가?** — 가장 작은 mCA 차이(CLIP−DINOv2, Seed 44)도 −6.96pp [−7.34, −6.57]이고, 조건별 McNemar 108개가 Holm 보정 후 모두 유의하다. 다만 10,000장이라 유의성보다 차이 크기로 판단한다.
2. **공정한 비교인가?** — 같은 테스트 이미지·손상 난수·학습 표본·분류기 절차를 썼고, 분류기를 NCM·kNN으로 바꿔도, Dark를 빼도 순위는 같다. 다만 인코더의 크기·차원·사전학습 데이터가 달라 "같은 조건의 구조 비교"는 아니다.
3. **왜 DINOv2인가? ViT라서인가?** — 이 세 체크포인트 중 DINOv2가 손상 뒤 특징을 가장 잘 유지했고(P 11/11 조건 1위, blur7 0.39 vs 0.28 / 0.28), 클래스 여유도 가장 잘 지켰다(마진 < 0 비율 11/11 조건 최저, blur7 41.6 vs CLIP 59.2, ResNet50 72.3%). CLIP도 ViT인데 mCA가 7pp 넘게 차이 나므로 구조만으로는 설명할 수 없고, 어느 요소 때문인지는 분리하지 않았다.
4. **Blur가 Noise보다 더 해롭다고 할 수 있나?** — 아니다. 강도 단위가 달라 유형 간 비교는 하지 않는다. "이번 강도 범위의 평균에서 Blur 정확도가 가장 낮았다"까지만 말한다.
5. **C나 분류기를 바꾸면?** — C=1 고정에서도 순위가 같고(mCA 66.06 / 75.27 / 83.67), CV로 고른 C는 1 또는 10으로 탐색 범위 끝값이 아니다. NCM·kNN에서도 순위가 같다. 다만 강한 손상에서 어느 클래스로 쏠리는지는 분류기마다 다르다(8/27만 일치).
6. **Dark는 왜 넣었나?** — 조명 저하는 흔한 손상이라 사전에 포함했다. 이 강도 범위에서는 영향이 작았고(dark80 Retention 91.6~95.8%) 평균에 넣으면 격차를 작게 보이게 해서 mCA_NB를 함께 보고했다.
7. **Retention만 보면 되지 않나?** — 아니다. noise25에서 CLIP과 ResNet50의 Drop은 거의 같지만(55.35 vs 55.77pp) 절대 정확도는 39.08 vs 35.20이다. 절대 정확도와 Drop 차이를 함께 본다.
8. **사후 가설 아닌가?** — 맞다. 6절은 탐색적 분석이라고 명시했다. 대신 판정 기준을 결과를 보기 전에 고정했고, 지지되지 않은 가설(H1, H3, H6, Hb)도 그대로 보고한다.
9. **혼합 학습으로 손상에 강해진 것 아닌가?** — 평가와 같은 손상 종류로 학습했기 때문에 "알고 있는 손상에 대한 분류기 보정"까지만 말할 수 있다. 처음 보는 손상은 학습에서 뺀 손상 유형으로 평가하는 실험이 필요하다.
10. **실제 환경에도 적용되나?** — 직접은 아니다. 가져갈 것은 "공개 인코더를 고를 때 Clean 순위보다 손상 격차가 크다"는 점과 비교 방법(Drop 차이·F1·분류기 교체)이다.

## 부록 C. 분석 중 판단 기록

- **정렬 점검**: 특징 분석 시작 점검의 정렬 기준(NCM Clean ≥ 85%)이 ResNet50에서 실패했다(Seed 42: 80.94%). 이 기준의 목적은 행 순서 어긋남(이때 약 10%)을 잡는 것이므로 따로 확인했다: 라벨을 섞은 대조군 NCM은 약 10%, ResNet50 학습셋 자기 NCM도 81.69%로 테스트와 같은 수준. → 정렬 문제가 아니라 ResNet50 특징에서 NCM 자체가 약한 것으로 판단하고 진행했다(`start_check.txt`).
- **quick 모드**: 테스트 인덱스가 클래스 순서로 묶여 있어 "앞 1,000장"은 전부 airplane이 되므로 10장마다 1장(클래스당 100장)으로 바꿨다(출력 `results/analysis_v3_quick/`).
- **판정 해석**: (1) "역전"은 세 모델의 전체 순위가 D>C>R과 다른 칸으로 정의했고, 1위만 비교하는 정의도 함께 보고했다. (2) H6의 "그 절반 이하"는 "Blur 평균 차이의 절반"으로 읽었다(0.025로 읽어도 기각). (3) 4절의 모델 쌍은 Clean이 높은 쪽을 A로 두었다.
- **버린 주장**(근거와 반박 시도는 `docs/PRESENTATION_BRIEF.md` 6절): 클래스 수준 유지도–F1 관계, 혼합 학습 향상 폭과 특징 이동의 관계, CLIP Blur 우위의 원인으로서의 유지도(H6), 특정 클래스로 끌려감(H3), DINOv2 모든 특징 지표 1위, 유지 순서 = 강건성 순서(H1), CLIP F1 우위의 인공물 편중, recall 기준 "가장 많이 떨어진 클래스".

### 이전 버전 대비 바뀐 해석
처음 작성한 보고서(2026-12-02)의 일부 문장은 추가 분석 뒤 다음처럼 바뀌었다. 이 최종본에는 바뀐 해석만 반영했다.

| 이전 문장 | 최종 문장 | 절 |
|---|---|---|
| "Clean 격차보다 손상 격차가 더 크다. 특히 Blur에서 차이가 벌어진다" | 격차는 커지지만 성격이 쌍마다 다르다. CLIP의 ResNet50 대비 강건성 우위는 Blur에만 있고, DINOv2는 거의 모든 조건에서 덜 떨어진다. | 4 |
| "CLIP이 Noise에서 앞서는 것은 대부분 Clean 우위가 이어진 결과로 보임" | Noise에서 강건성 우위로 확정된 조건 0개(이월 2, 불확정 2). "실제 강건성 우위는 확인되지 않았다". | 4 |
| recall 기준 "가장 많이 떨어진 클래스"(예: DINOv2 dog), ResNet50 Blur bird·CLIP Blur cat recall이 높게 남음 | F1 기준으로 다시 계산(DINOv2는 cat). 높은 recall은 쏠림의 결과이며 F1 1위는 120칸 모두 DINOv2. | 5 |
| 강한 손상에서 예측이 bird·cat·frog 같은 특정 클래스로 쏠린다 | 쏠림은 있지만 어느 클래스인지는 분류기(8/27만 일치)·Seed에 따라 다르다. 의미 해석은 하지 않는다. | 5, 6 |
| mCA 순위 DINOv2 > CLIP > ResNet50 | 그대로이며, Dark를 빼면 격차가 오히려 커진다(mCA_NB). | 3 |
