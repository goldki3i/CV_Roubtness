# key_numbers (v3 추가 분석)

슬라이드·보고서에 쓰는 수치와 출처. `build_v3_key_numbers.py`가 CSV에서 직접 만든 표이므로 손으로 고치지 않는다.
출처 경로는 `results/analysis_v3/` 기준(‘analysis_robustness_...’, ‘analysis_mixed_...’은 기존 폴더).

| ID | 설명 | 값 | 출처 CSV | 행/조건 |
|---|---|---|---|---|
| clean_ResNet50 | ResNet50 Clean 정확도(%) | 90.98 | analysis_robustness_.../mca_summary.csv | cv_C, ResNet50 |
| mca_ResNet50 | ResNet50 mCA(%) | 67.82 | analysis_robustness_.../mca_summary.csv | cv_C, ResNet50 |
| clean_CLIP | CLIP Clean 정확도(%) | 94.43 | analysis_robustness_.../mca_summary.csv | cv_C, CLIP |
| mca_CLIP | CLIP mCA(%) | 76.49 | analysis_robustness_.../mca_summary.csv | cv_C, CLIP |
| clean_DINOv2 | DINOv2 Clean 정확도(%) | 96.83 | analysis_robustness_.../mca_summary.csv | cv_C, DINOv2 |
| mca_DINOv2 | DINOv2 mCA(%) | 83.78 | analysis_robustness_.../mca_summary.csv | cv_C, DINOv2 |
| mix_dmca_ResNet50 | ResNet50 혼합 학습 ΔmCA(pp) | 11.23 | analysis_mixed_.../before_after_summary.csv | ResNet50 |
| mix_dmca_CLIP | CLIP 혼합 학습 ΔmCA(pp) | 6.61 | analysis_mixed_.../before_after_summary.csv | CLIP |
| mix_dmca_DINOv2 | DINOv2 혼합 학습 ΔmCA(pp) | 4.21 | analysis_mixed_.../before_after_summary.csv | DINOv2 |
| mcanb_ResNet50 | ResNet50 mCA_NB(%) | 57.93 | mca_nb_summary.csv | ResNet50 |
| mcanb_sd_ResNet50 | ResNet50 mCA_NB SD | 0.37 | mca_nb_summary.csv | ResNet50 |
| mcanb_CLIP | CLIP mCA_NB(%) | 69.06 | mca_nb_summary.csv | CLIP |
| mcanb_sd_CLIP | CLIP mCA_NB SD | 0.71 | mca_nb_summary.csv | CLIP |
| mcanb_DINOv2 | DINOv2 mCA_NB(%) | 78.11 | mca_nb_summary.csv | DINOv2 |
| mcanb_sd_DINOv2 | DINOv2 mCA_NB SD | 0.13 | mca_nb_summary.csv | DINOv2 |
| gap_mca_CLIP-ResNet50 | CLIP-ResNet50 mCA 격차(pp) | 8.67 | mca_nb_gaps.csv | CLIP-ResNet50 |
| gap_nb_CLIP-ResNet50 | CLIP-ResNet50 mCA_NB 격차(pp) | 11.13 | mca_nb_gaps.csv | CLIP-ResNet50 |
| gap_mca_DINOv2-CLIP | DINOv2-CLIP mCA 격차(pp) | 7.29 | mca_nb_gaps.csv | DINOv2-CLIP |
| gap_nb_DINOv2-CLIP | DINOv2-CLIP mCA_NB 격차(pp) | 9.04 | mca_nb_gaps.csv | DINOv2-CLIP |
| gap_mca_DINOv2-ResNet50 | DINOv2-ResNet50 mCA 격차(pp) | 15.97 | mca_nb_gaps.csv | DINOv2-ResNet50 |
| gap_nb_DINOv2-ResNet50 | DINOv2-ResNet50 mCA_NB 격차(pp) | 20.18 | mca_nb_gaps.csv | DINOv2-ResNet50 |
| nb_ci_min_low | mCA_NB 차이 CI 하한의 최솟값(9개 쌍×Seed) | 8.07 | mca_nb_pairs_bootstrap.csv | metric=mCA_NB |
| judg_CLIP-ResNet50_강건성 우위 | CLIP−ResNet50 '강건성 우위' 조건 수(/11) | 3 | robustness_vs_carryover_summary.csv | CLIP−ResNet50 |
| judg_CLIP-ResNet50_Clean 우위 이월 | CLIP−ResNet50 'Clean 우위 이월' 조건 수(/11) | 6 | robustness_vs_carryover_summary.csv | CLIP−ResNet50 |
| judg_CLIP-ResNet50_불확정 | CLIP−ResNet50 '불확정' 조건 수(/11) | 2 | robustness_vs_carryover_summary.csv | CLIP−ResNet50 |
| judg_CLIP-ResNet50_반대 | CLIP−ResNet50 '반대' 조건 수(/11) | 0 | robustness_vs_carryover_summary.csv | CLIP−ResNet50 |
| dropdiff_CLIP-ResNet50_noise5 | CLIP−ResNet50 noise5 Drop 차이(pp) | -0.2 | robustness_vs_carryover_summary.csv | CLIP−ResNet50, noise5 |
| accdiff_CLIP-ResNet50_noise5 | CLIP−ResNet50 noise5 정확도 차이(pp) | 3.6 | robustness_vs_carryover_summary.csv | CLIP−ResNet50, noise5 |
| dropdiff_CLIP-ResNet50_noise10 | CLIP−ResNet50 noise10 Drop 차이(pp) | -1.0 | robustness_vs_carryover_summary.csv | CLIP−ResNet50, noise10 |
| accdiff_CLIP-ResNet50_noise10 | CLIP−ResNet50 noise10 정확도 차이(pp) | 4.4 | robustness_vs_carryover_summary.csv | CLIP−ResNet50, noise10 |
| dropdiff_CLIP-ResNet50_noise15 | CLIP−ResNet50 noise15 Drop 차이(pp) | -0.1 | robustness_vs_carryover_summary.csv | CLIP−ResNet50, noise15 |
| accdiff_CLIP-ResNet50_noise15 | CLIP−ResNet50 noise15 정확도 차이(pp) | 3.5 | robustness_vs_carryover_summary.csv | CLIP−ResNet50, noise15 |
| dropdiff_CLIP-ResNet50_noise25 | CLIP−ResNet50 noise25 Drop 차이(pp) | -0.4 | robustness_vs_carryover_summary.csv | CLIP−ResNet50, noise25 |
| accdiff_CLIP-ResNet50_noise25 | CLIP−ResNet50 noise25 정확도 차이(pp) | 3.9 | robustness_vs_carryover_summary.csv | CLIP−ResNet50, noise25 |
| dropdiff_CLIP-ResNet50_blur3 | CLIP−ResNet50 blur3 Drop 차이(pp) | -7.0 | robustness_vs_carryover_summary.csv | CLIP−ResNet50, blur3 |
| accdiff_CLIP-ResNet50_blur3 | CLIP−ResNet50 blur3 정확도 차이(pp) | 10.4 | robustness_vs_carryover_summary.csv | CLIP−ResNet50, blur3 |
| dropdiff_CLIP-ResNet50_blur5 | CLIP−ResNet50 blur5 Drop 차이(pp) | -17.1 | robustness_vs_carryover_summary.csv | CLIP−ResNet50, blur5 |
| accdiff_CLIP-ResNet50_blur5 | CLIP−ResNet50 blur5 정확도 차이(pp) | 20.5 | robustness_vs_carryover_summary.csv | CLIP−ResNet50, blur5 |
| dropdiff_CLIP-ResNet50_blur7 | CLIP−ResNet50 blur7 Drop 차이(pp) | -20.8 | robustness_vs_carryover_summary.csv | CLIP−ResNet50, blur7 |
| accdiff_CLIP-ResNet50_blur7 | CLIP−ResNet50 blur7 정확도 차이(pp) | 24.3 | robustness_vs_carryover_summary.csv | CLIP−ResNet50, blur7 |
| dropdiff_CLIP-ResNet50_dark20 | CLIP−ResNet50 dark20 Drop 차이(pp) | -0.1 | robustness_vs_carryover_summary.csv | CLIP−ResNet50, dark20 |
| accdiff_CLIP-ResNet50_dark20 | CLIP−ResNet50 dark20 정확도 차이(pp) | 3.6 | robustness_vs_carryover_summary.csv | CLIP−ResNet50, dark20 |
| dropdiff_CLIP-ResNet50_dark40 | CLIP−ResNet50 dark40 Drop 차이(pp) | -0.2 | robustness_vs_carryover_summary.csv | CLIP−ResNet50, dark40 |
| accdiff_CLIP-ResNet50_dark40 | CLIP−ResNet50 dark40 정확도 차이(pp) | 3.7 | robustness_vs_carryover_summary.csv | CLIP−ResNet50, dark40 |
| dropdiff_CLIP-ResNet50_dark60 | CLIP−ResNet50 dark60 Drop 차이(pp) | -0.5 | robustness_vs_carryover_summary.csv | CLIP−ResNet50, dark60 |
| accdiff_CLIP-ResNet50_dark60 | CLIP−ResNet50 dark60 정확도 차이(pp) | 3.9 | robustness_vs_carryover_summary.csv | CLIP−ResNet50, dark60 |
| dropdiff_CLIP-ResNet50_dark80 | CLIP−ResNet50 dark80 Drop 차이(pp) | -0.4 | robustness_vs_carryover_summary.csv | CLIP−ResNet50, dark80 |
| accdiff_CLIP-ResNet50_dark80 | CLIP−ResNet50 dark80 정확도 차이(pp) | 3.8 | robustness_vs_carryover_summary.csv | CLIP−ResNet50, dark80 |
| judg_DINOv2-CLIP_강건성 우위 | DINOv2−CLIP '강건성 우위' 조건 수(/11) | 9 | robustness_vs_carryover_summary.csv | DINOv2−CLIP |
| judg_DINOv2-CLIP_Clean 우위 이월 | DINOv2−CLIP 'Clean 우위 이월' 조건 수(/11) | 1 | robustness_vs_carryover_summary.csv | DINOv2−CLIP |
| judg_DINOv2-CLIP_불확정 | DINOv2−CLIP '불확정' 조건 수(/11) | 1 | robustness_vs_carryover_summary.csv | DINOv2−CLIP |
| judg_DINOv2-CLIP_반대 | DINOv2−CLIP '반대' 조건 수(/11) | 0 | robustness_vs_carryover_summary.csv | DINOv2−CLIP |
| dropdiff_DINOv2-CLIP_noise5 | DINOv2−CLIP noise5 Drop 차이(pp) | -1.7 | robustness_vs_carryover_summary.csv | DINOv2−CLIP, noise5 |
| accdiff_DINOv2-CLIP_noise5 | DINOv2−CLIP noise5 정확도 차이(pp) | 4.1 | robustness_vs_carryover_summary.csv | DINOv2−CLIP, noise5 |
| dropdiff_DINOv2-CLIP_noise10 | DINOv2−CLIP noise10 Drop 차이(pp) | -4.3 | robustness_vs_carryover_summary.csv | DINOv2−CLIP, noise10 |
| accdiff_DINOv2-CLIP_noise10 | DINOv2−CLIP noise10 정확도 차이(pp) | 6.7 | robustness_vs_carryover_summary.csv | DINOv2−CLIP, noise10 |
| dropdiff_DINOv2-CLIP_noise15 | DINOv2−CLIP noise15 Drop 차이(pp) | -9.4 | robustness_vs_carryover_summary.csv | DINOv2−CLIP, noise15 |
| accdiff_DINOv2-CLIP_noise15 | DINOv2−CLIP noise15 정확도 차이(pp) | 11.8 | robustness_vs_carryover_summary.csv | DINOv2−CLIP, noise15 |
| dropdiff_DINOv2-CLIP_noise25 | DINOv2−CLIP noise25 Drop 차이(pp) | -13.9 | robustness_vs_carryover_summary.csv | DINOv2−CLIP, noise25 |
| accdiff_DINOv2-CLIP_noise25 | DINOv2−CLIP noise25 정확도 차이(pp) | 16.3 | robustness_vs_carryover_summary.csv | DINOv2−CLIP, noise25 |
| dropdiff_DINOv2-CLIP_blur3 | DINOv2−CLIP blur3 Drop 차이(pp) | -1.4 | robustness_vs_carryover_summary.csv | DINOv2−CLIP, blur3 |
| accdiff_DINOv2-CLIP_blur3 | DINOv2−CLIP blur3 정확도 차이(pp) | 3.8 | robustness_vs_carryover_summary.csv | DINOv2−CLIP, blur3 |
| dropdiff_DINOv2-CLIP_blur5 | DINOv2−CLIP blur5 Drop 차이(pp) | -5.7 | robustness_vs_carryover_summary.csv | DINOv2−CLIP, blur5 |
| accdiff_DINOv2-CLIP_blur5 | DINOv2−CLIP blur5 정확도 차이(pp) | 8.1 | robustness_vs_carryover_summary.csv | DINOv2−CLIP, blur5 |
| dropdiff_DINOv2-CLIP_blur7 | DINOv2−CLIP blur7 Drop 차이(pp) | -10.7 | robustness_vs_carryover_summary.csv | DINOv2−CLIP, blur7 |
| accdiff_DINOv2-CLIP_blur7 | DINOv2−CLIP blur7 정확도 차이(pp) | 13.1 | robustness_vs_carryover_summary.csv | DINOv2−CLIP, blur7 |
| dropdiff_DINOv2-CLIP_dark20 | DINOv2−CLIP dark20 Drop 차이(pp) | -0.2 | robustness_vs_carryover_summary.csv | DINOv2−CLIP, dark20 |
| accdiff_DINOv2-CLIP_dark20 | DINOv2−CLIP dark20 정확도 차이(pp) | 2.6 | robustness_vs_carryover_summary.csv | DINOv2−CLIP, dark20 |
| dropdiff_DINOv2-CLIP_dark40 | DINOv2−CLIP dark40 Drop 차이(pp) | -0.6 | robustness_vs_carryover_summary.csv | DINOv2−CLIP, dark40 |
| accdiff_DINOv2-CLIP_dark40 | DINOv2−CLIP dark40 정확도 차이(pp) | 3.0 | robustness_vs_carryover_summary.csv | DINOv2−CLIP, dark40 |
| dropdiff_DINOv2-CLIP_dark60 | DINOv2−CLIP dark60 Drop 차이(pp) | -1.6 | robustness_vs_carryover_summary.csv | DINOv2−CLIP, dark60 |
| accdiff_DINOv2-CLIP_dark60 | DINOv2−CLIP dark60 정확도 차이(pp) | 4.0 | robustness_vs_carryover_summary.csv | DINOv2−CLIP, dark60 |
| dropdiff_DINOv2-CLIP_dark80 | DINOv2−CLIP dark80 Drop 차이(pp) | -3.3 | robustness_vs_carryover_summary.csv | DINOv2−CLIP, dark80 |
| accdiff_DINOv2-CLIP_dark80 | DINOv2−CLIP dark80 정확도 차이(pp) | 5.7 | robustness_vs_carryover_summary.csv | DINOv2−CLIP, dark80 |
| judg_DINOv2-ResNet50_강건성 우위 | DINOv2−ResNet50 '강건성 우위' 조건 수(/11) | 10 | robustness_vs_carryover_summary.csv | DINOv2−ResNet50 |
| judg_DINOv2-ResNet50_Clean 우위 이월 | DINOv2−ResNet50 'Clean 우위 이월' 조건 수(/11) | 0 | robustness_vs_carryover_summary.csv | DINOv2−ResNet50 |
| judg_DINOv2-ResNet50_불확정 | DINOv2−ResNet50 '불확정' 조건 수(/11) | 1 | robustness_vs_carryover_summary.csv | DINOv2−ResNet50 |
| judg_DINOv2-ResNet50_반대 | DINOv2−ResNet50 '반대' 조건 수(/11) | 0 | robustness_vs_carryover_summary.csv | DINOv2−ResNet50 |
| dropdiff_DINOv2-ResNet50_noise5 | DINOv2−ResNet50 noise5 Drop 차이(pp) | -1.9 | robustness_vs_carryover_summary.csv | DINOv2−ResNet50, noise5 |
| accdiff_DINOv2-ResNet50_noise5 | DINOv2−ResNet50 noise5 정확도 차이(pp) | 7.7 | robustness_vs_carryover_summary.csv | DINOv2−ResNet50, noise5 |
| dropdiff_DINOv2-ResNet50_noise10 | DINOv2−ResNet50 noise10 Drop 차이(pp) | -5.3 | robustness_vs_carryover_summary.csv | DINOv2−ResNet50, noise10 |
| accdiff_DINOv2-ResNet50_noise10 | DINOv2−ResNet50 noise10 정확도 차이(pp) | 11.1 | robustness_vs_carryover_summary.csv | DINOv2−ResNet50, noise10 |
| dropdiff_DINOv2-ResNet50_noise15 | DINOv2−ResNet50 noise15 Drop 차이(pp) | -9.5 | robustness_vs_carryover_summary.csv | DINOv2−ResNet50, noise15 |
| accdiff_DINOv2-ResNet50_noise15 | DINOv2−ResNet50 noise15 정확도 차이(pp) | 15.4 | robustness_vs_carryover_summary.csv | DINOv2−ResNet50, noise15 |
| dropdiff_DINOv2-ResNet50_noise25 | DINOv2−ResNet50 noise25 Drop 차이(pp) | -14.3 | robustness_vs_carryover_summary.csv | DINOv2−ResNet50, noise25 |
| accdiff_DINOv2-ResNet50_noise25 | DINOv2−ResNet50 noise25 정확도 차이(pp) | 20.1 | robustness_vs_carryover_summary.csv | DINOv2−ResNet50, noise25 |
| dropdiff_DINOv2-ResNet50_blur3 | DINOv2−ResNet50 blur3 Drop 차이(pp) | -8.4 | robustness_vs_carryover_summary.csv | DINOv2−ResNet50, blur3 |
| accdiff_DINOv2-ResNet50_blur3 | DINOv2−ResNet50 blur3 정확도 차이(pp) | 14.3 | robustness_vs_carryover_summary.csv | DINOv2−ResNet50, blur3 |
| dropdiff_DINOv2-ResNet50_blur5 | DINOv2−ResNet50 blur5 Drop 차이(pp) | -22.8 | robustness_vs_carryover_summary.csv | DINOv2−ResNet50, blur5 |
| accdiff_DINOv2-ResNet50_blur5 | DINOv2−ResNet50 blur5 정확도 차이(pp) | 28.6 | robustness_vs_carryover_summary.csv | DINOv2−ResNet50, blur5 |
| dropdiff_DINOv2-ResNet50_blur7 | DINOv2−ResNet50 blur7 Drop 차이(pp) | -31.5 | robustness_vs_carryover_summary.csv | DINOv2−ResNet50, blur7 |
| accdiff_DINOv2-ResNet50_blur7 | DINOv2−ResNet50 blur7 정확도 차이(pp) | 37.4 | robustness_vs_carryover_summary.csv | DINOv2−ResNet50, blur7 |
| dropdiff_DINOv2-ResNet50_dark20 | DINOv2−ResNet50 dark20 Drop 차이(pp) | -0.3 | robustness_vs_carryover_summary.csv | DINOv2−ResNet50, dark20 |
| accdiff_DINOv2-ResNet50_dark20 | DINOv2−ResNet50 dark20 정확도 차이(pp) | 6.1 | robustness_vs_carryover_summary.csv | DINOv2−ResNet50, dark20 |
| dropdiff_DINOv2-ResNet50_dark40 | DINOv2−ResNet50 dark40 Drop 차이(pp) | -0.8 | robustness_vs_carryover_summary.csv | DINOv2−ResNet50, dark40 |
| accdiff_DINOv2-ResNet50_dark40 | DINOv2−ResNet50 dark40 정확도 차이(pp) | 6.7 | robustness_vs_carryover_summary.csv | DINOv2−ResNet50, dark40 |
| dropdiff_DINOv2-ResNet50_dark60 | DINOv2−ResNet50 dark60 Drop 차이(pp) | -2.1 | robustness_vs_carryover_summary.csv | DINOv2−ResNet50, dark60 |
| accdiff_DINOv2-ResNet50_dark60 | DINOv2−ResNet50 dark60 정확도 차이(pp) | 7.9 | robustness_vs_carryover_summary.csv | DINOv2−ResNet50, dark60 |
| dropdiff_DINOv2-ResNet50_dark80 | DINOv2−ResNet50 dark80 Drop 차이(pp) | -3.6 | robustness_vs_carryover_summary.csv | DINOv2−ResNet50, dark80 |
| accdiff_DINOv2-ResNet50_dark80 | DINOv2−ResNet50 dark80 정확도 차이(pp) | 9.5 | robustness_vs_carryover_summary.csv | DINOv2−ResNet50, dark80 |
| rev_recall | recall 기준 전체 순위 역전 칸 | 25 | class_winner_recall_vs_f1.csv | recall_reversed |
| rev_both | 그중 F1에서도 역전 | 7 | class_winner_recall_vs_f1.csv | recall&f1_reversed |
| rev_f1_only | F1에서만 역전 | 1 | class_winner_recall_vs_f1.csv | f1_reversed only |
| win_recall_notD | recall 1위가 DINOv2가 아닌 칸 | 13 | class_winner_recall_vs_f1.csv | recall_winner |
| win_f1_D | F1 1위가 DINOv2인 칸(/120) | 120 | class_winner_recall_vs_f1.csv | f1_winner |
| f1gap_CR_airplane | airplane 평균 F1 격차 CLIP−ResNet50(pp) | 9.3 | class_f1_gap_by_class.csv | airplane |
| f1gap_DC_airplane | airplane 평균 F1 격차 DINOv2−CLIP(pp) | 4.0 | class_f1_gap_by_class.csv | airplane |
| f1gap_CR_automobile | automobile 평균 F1 격차 CLIP−ResNet50(pp) | 15.3 | class_f1_gap_by_class.csv | automobile |
| f1gap_DC_automobile | automobile 평균 F1 격차 DINOv2−CLIP(pp) | 3.5 | class_f1_gap_by_class.csv | automobile |
| f1gap_CR_bird | bird 평균 F1 격차 CLIP−ResNet50(pp) | 7.1 | class_f1_gap_by_class.csv | bird |
| f1gap_DC_bird | bird 평균 F1 격차 DINOv2−CLIP(pp) | 9.3 | class_f1_gap_by_class.csv | bird |
| f1gap_CR_cat | cat 평균 F1 격차 CLIP−ResNet50(pp) | 7.2 | class_f1_gap_by_class.csv | cat |
| f1gap_DC_cat | cat 평균 F1 격차 DINOv2−CLIP(pp) | 7.5 | class_f1_gap_by_class.csv | cat |
| f1gap_CR_deer | deer 평균 F1 격차 CLIP−ResNet50(pp) | 7.0 | class_f1_gap_by_class.csv | deer |
| f1gap_DC_deer | deer 평균 F1 격차 DINOv2−CLIP(pp) | 9.2 | class_f1_gap_by_class.csv | deer |
| f1gap_CR_dog | dog 평균 F1 격차 CLIP−ResNet50(pp) | 1.7 | class_f1_gap_by_class.csv | dog |
| f1gap_DC_dog | dog 평균 F1 격차 DINOv2−CLIP(pp) | 7.7 | class_f1_gap_by_class.csv | dog |
| f1gap_CR_frog | frog 평균 F1 격차 CLIP−ResNet50(pp) | 4.0 | class_f1_gap_by_class.csv | frog |
| f1gap_DC_frog | frog 평균 F1 격차 DINOv2−CLIP(pp) | 11.2 | class_f1_gap_by_class.csv | frog |
| f1gap_CR_horse | horse 평균 F1 격차 CLIP−ResNet50(pp) | 9.3 | class_f1_gap_by_class.csv | horse |
| f1gap_DC_horse | horse 평균 F1 격차 DINOv2−CLIP(pp) | 9.1 | class_f1_gap_by_class.csv | horse |
| f1gap_CR_ship | ship 평균 F1 격차 CLIP−ResNet50(pp) | 11.2 | class_f1_gap_by_class.csv | ship |
| f1gap_DC_ship | ship 평균 F1 격차 DINOv2−CLIP(pp) | 3.2 | class_f1_gap_by_class.csv | ship |
| f1gap_CR_truck | truck 평균 F1 격차 CLIP−ResNet50(pp) | 8.3 | class_f1_gap_by_class.csv | truck |
| f1gap_DC_truck | truck 평균 F1 격차 DINOv2−CLIP(pp) | 6.9 | class_f1_gap_by_class.csv | truck |
| f1gap_CR_artifact | CLIP−ResNet50 F1 격차 인공물 4클래스 평균 | 11.0 | class_f1_gap_by_class.csv | artifact=True 평균 |
| f1gap_CR_animal | CLIP−ResNet50 F1 격차 동물 6클래스 평균 | 6.0 | class_f1_gap_by_class.csv | artifact=False 평균 |
| md_same | 표4-a 가장 많이 떨어진 클래스가 recall·F1에서 같은 칸(/9) | 2 | supplement_most_dropped_f1.csv | same_class |
| mdf1_ResNet50_noise | ResNet50 noise F1 기준 최대 하락 클래스 horse(pp) | 31.8 | supplement_most_dropped_f1.csv | ResNet50, noise |
| mdf1_ResNet50_blur | ResNet50 blur F1 기준 최대 하락 클래스 deer(pp) | 48.0 | supplement_most_dropped_f1.csv | ResNet50, blur |
| mdf1_ResNet50_dark | ResNet50 dark F1 기준 최대 하락 클래스 cat(pp) | 4.6 | supplement_most_dropped_f1.csv | ResNet50, dark |
| mdf1_CLIP_noise | CLIP noise F1 기준 최대 하락 클래스 deer(pp) | 35.4 | supplement_most_dropped_f1.csv | CLIP, noise |
| mdf1_CLIP_blur | CLIP blur F1 기준 최대 하락 클래스 frog(pp) | 36.7 | supplement_most_dropped_f1.csv | CLIP, blur |
| mdf1_CLIP_dark | CLIP dark F1 기준 최대 하락 클래스 cat(pp) | 5.2 | supplement_most_dropped_f1.csv | CLIP, dark |
| mdf1_DINOv2_noise | DINOv2 noise F1 기준 최대 하락 클래스 cat(pp) | 23.6 | supplement_most_dropped_f1.csv | DINOv2, noise |
| mdf1_DINOv2_blur | DINOv2 blur F1 기준 최대 하락 클래스 cat(pp) | 26.8 | supplement_most_dropped_f1.csv | DINOv2, blur |
| mdf1_DINOv2_dark | DINOv2 dark F1 기준 최대 하락 클래스 cat(pp) | 3.1 | supplement_most_dropped_f1.csv | DINOv2, dark |
| unstable_n | Seed 일치율 80% 미만 칸 수(/36) | 6 | instability.csv | unstable_lt80 |
| agree_ResNet50_noise15 | ResNet50 noise15 Seed 일치율(%) | 78.6 | instability.csv | ResNet50, noise15 |
| agree_ResNet50_noise25 | ResNet50 noise25 Seed 일치율(%) | 64.5 | instability.csv | ResNet50, noise25 |
| agree_ResNet50_blur5 | ResNet50 blur5 Seed 일치율(%) | 69.6 | instability.csv | ResNet50, blur5 |
| agree_ResNet50_blur7 | ResNet50 blur7 Seed 일치율(%) | 62.7 | instability.csv | ResNet50, blur7 |
| agree_CLIP_noise25 | CLIP noise25 Seed 일치율(%) | 67.2 | instability.csv | CLIP, noise25 |
| agree_CLIP_blur7 | CLIP blur7 Seed 일치율(%) | 77.3 | instability.csv | CLIP, blur7 |
| agree_DINOv2_min | DINOv2 Seed 일치율 최솟값(%) | 81.0 | instability.csv | DINOv2 min |
| entropy_ResNet50_blur7 | ResNet50 blur7 예측 엔트로피(bit) | 2.11 | instability.csv | ResNet50, blur7 |
| entropy_CLIP_blur7 | CLIP blur7 예측 엔트로피(bit) | 2.82 | instability.csv | CLIP, blur7 |
| entropy_DINOv2_blur7 | DINOv2 blur7 예측 엔트로피(bit) | 3.20 | instability.csv | DINOv2, blur7 |
| P_ResNet50_noise5 | ResNet50 noise5 평균 P | 0.85 | feature_preservation.csv | ResNet50, noise5 |
| top1_ResNet50_noise5 | ResNet50 noise5 자기 원본 Top-1(%) | 99.7 | feature_preservation.csv | ResNet50, noise5 |
| P_ResNet50_noise25 | ResNet50 noise25 평균 P | 0.27 | feature_preservation.csv | ResNet50, noise25 |
| top1_ResNet50_noise25 | ResNet50 noise25 자기 원본 Top-1(%) | 7.7 | feature_preservation.csv | ResNet50, noise25 |
| P_ResNet50_blur3 | ResNet50 blur3 평균 P | 0.66 | feature_preservation.csv | ResNet50, blur3 |
| top1_ResNet50_blur3 | ResNet50 blur3 자기 원본 Top-1(%) | 84.9 | feature_preservation.csv | ResNet50, blur3 |
| P_ResNet50_blur7 | ResNet50 blur7 평균 P | 0.28 | feature_preservation.csv | ResNet50, blur7 |
| top1_ResNet50_blur7 | ResNet50 blur7 자기 원본 Top-1(%) | 8.0 | feature_preservation.csv | ResNet50, blur7 |
| P_ResNet50_dark80 | ResNet50 dark80 평균 P | 0.77 | feature_preservation.csv | ResNet50, dark80 |
| top1_ResNet50_dark80 | ResNet50 dark80 자기 원본 Top-1(%) | 94.4 | feature_preservation.csv | ResNet50, dark80 |
| srand_ResNet50 | ResNet50 Clean s_rand(평균 코사인) | 0.40 | feature_preservation.csv | ResNet50, clean0 |
| selfclass_min_ResNet50 | ResNet50 s_self>s_class 비율 최솟값(%) | 92.5 | feature_preservation.csv | ResNet50, noise25 |
| P_CLIP_noise5 | CLIP noise5 평균 P | 0.70 | feature_preservation.csv | CLIP, noise5 |
| top1_CLIP_noise5 | CLIP noise5 자기 원본 Top-1(%) | 72.0 | feature_preservation.csv | CLIP, noise5 |
| P_CLIP_noise25 | CLIP noise25 평균 P | 0.18 | feature_preservation.csv | CLIP, noise25 |
| top1_CLIP_noise25 | CLIP noise25 자기 원본 Top-1(%) | 0.9 | feature_preservation.csv | CLIP, noise25 |
| P_CLIP_blur3 | CLIP blur3 평균 P | 0.67 | feature_preservation.csv | CLIP, blur3 |
| top1_CLIP_blur3 | CLIP blur3 자기 원본 Top-1(%) | 55.4 | feature_preservation.csv | CLIP, blur3 |
| P_CLIP_blur7 | CLIP blur7 평균 P | 0.28 | feature_preservation.csv | CLIP, blur7 |
| top1_CLIP_blur7 | CLIP blur7 자기 원본 Top-1(%) | 2.5 | feature_preservation.csv | CLIP, blur7 |
| P_CLIP_dark80 | CLIP dark80 평균 P | 0.71 | feature_preservation.csv | CLIP, dark80 |
| top1_CLIP_dark80 | CLIP dark80 자기 원본 Top-1(%) | 67.2 | feature_preservation.csv | CLIP, dark80 |
| srand_CLIP | CLIP Clean s_rand(평균 코사인) | 0.76 | feature_preservation.csv | CLIP, clean0 |
| selfclass_min_CLIP | CLIP s_self>s_class 비율 최솟값(%) | 74.4 | feature_preservation.csv | CLIP, noise25 |
| P_DINOv2_noise5 | DINOv2 noise5 평균 P | 0.87 | feature_preservation.csv | DINOv2, noise5 |
| top1_DINOv2_noise5 | DINOv2 noise5 자기 원본 Top-1(%) | 99.0 | feature_preservation.csv | DINOv2, noise5 |
| P_DINOv2_noise25 | DINOv2 noise25 평균 P | 0.30 | feature_preservation.csv | DINOv2, noise25 |
| top1_DINOv2_noise25 | DINOv2 noise25 자기 원본 Top-1(%) | 13.4 | feature_preservation.csv | DINOv2, noise25 |
| P_DINOv2_blur3 | DINOv2 blur3 평균 P | 0.72 | feature_preservation.csv | DINOv2, blur3 |
| top1_DINOv2_blur3 | DINOv2 blur3 자기 원본 Top-1(%) | 85.5 | feature_preservation.csv | DINOv2, blur3 |
| P_DINOv2_blur7 | DINOv2 blur7 평균 P | 0.39 | feature_preservation.csv | DINOv2, blur7 |
| top1_DINOv2_blur7 | DINOv2 blur7 자기 원본 Top-1(%) | 25.4 | feature_preservation.csv | DINOv2, blur7 |
| P_DINOv2_dark80 | DINOv2 dark80 평균 P | 0.84 | feature_preservation.csv | DINOv2, dark80 |
| top1_DINOv2_dark80 | DINOv2 dark80 자기 원본 Top-1(%) | 94.9 | feature_preservation.csv | DINOv2, dark80 |
| srand_DINOv2 | DINOv2 Clean s_rand(평균 코사인) | 0.15 | feature_preservation.csv | DINOv2, clean0 |
| selfclass_min_DINOv2 | DINOv2 s_self>s_class 비율 최솟값(%) | 92.9 | feature_preservation.csv | DINOv2, noise25 |
| P_D_first | DINOv2 평균 P 1위 조건 수(/11) | 11 | supplement_preservation_rank.csv | P_DINOv2_first |
| P_R_gt_C | ResNet50 P > CLIP P 조건 수(/11) | 8 | supplement_preservation_rank.csv | P_ResNet_gt_CLIP |
| top1_R_gt_C | ResNet50 Top-1 > CLIP Top-1 조건 수(/11) | 11 | supplement_preservation_rank.csv | top1_ResNet_gt_CLIP |
| Pdiff_CR_blur | CLIP−ResNet50 P 차이 Blur 평균 | 0.007 | supplement_preservation_rank.csv | blur 3조건 평균 |
| Pdiff_CR_noise | CLIP−ResNet50 P 차이 Noise 평균 | -0.118 | supplement_preservation_rank.csv | noise 4조건 평균 |
| LogReg_cvC_mca_ResNet50 | LogReg_cvC ResNet50 mCA(%) | 67.8 | alt_classifiers_mca.csv | LogReg_cvC, ResNet50 |
| LogReg_cvC_nb_ResNet50 | LogReg_cvC ResNet50 mCA_NB(%) | 57.9 | alt_classifiers_mca.csv | LogReg_cvC, ResNet50 |
| LogReg_cvC_clean_ResNet50 | LogReg_cvC ResNet50 Clean(%) | 91.0 | alt_classifiers_mca.csv | LogReg_cvC, ResNet50 |
| LogReg_cvC_mca_CLIP | LogReg_cvC CLIP mCA(%) | 76.5 | alt_classifiers_mca.csv | LogReg_cvC, CLIP |
| LogReg_cvC_nb_CLIP | LogReg_cvC CLIP mCA_NB(%) | 69.1 | alt_classifiers_mca.csv | LogReg_cvC, CLIP |
| LogReg_cvC_clean_CLIP | LogReg_cvC CLIP Clean(%) | 94.4 | alt_classifiers_mca.csv | LogReg_cvC, CLIP |
| LogReg_cvC_mca_DINOv2 | LogReg_cvC DINOv2 mCA(%) | 83.8 | alt_classifiers_mca.csv | LogReg_cvC, DINOv2 |
| LogReg_cvC_nb_DINOv2 | LogReg_cvC DINOv2 mCA_NB(%) | 78.1 | alt_classifiers_mca.csv | LogReg_cvC, DINOv2 |
| LogReg_cvC_clean_DINOv2 | LogReg_cvC DINOv2 Clean(%) | 96.8 | alt_classifiers_mca.csv | LogReg_cvC, DINOv2 |
| NCM_mca_ResNet50 | NCM ResNet50 mCA(%) | 58.9 | alt_classifiers_mca.csv | NCM, ResNet50 |
| NCM_nb_ResNet50 | NCM ResNet50 mCA_NB(%) | 49.6 | alt_classifiers_mca.csv | NCM, ResNet50 |
| NCM_clean_ResNet50 | NCM ResNet50 Clean(%) | 80.9 | alt_classifiers_mca.csv | NCM, ResNet50 |
| NCM_mca_CLIP | NCM CLIP mCA(%) | 65.4 | alt_classifiers_mca.csv | NCM, CLIP |
| NCM_nb_CLIP | NCM CLIP mCA_NB(%) | 56.6 | alt_classifiers_mca.csv | NCM, CLIP |
| NCM_clean_CLIP | NCM CLIP Clean(%) | 89.3 | alt_classifiers_mca.csv | NCM, CLIP |
| NCM_mca_DINOv2 | NCM DINOv2 mCA(%) | 79.5 | alt_classifiers_mca.csv | NCM, DINOv2 |
| NCM_nb_DINOv2 | NCM DINOv2 mCA_NB(%) | 73.0 | alt_classifiers_mca.csv | NCM, DINOv2 |
| NCM_clean_DINOv2 | NCM DINOv2 Clean(%) | 94.6 | alt_classifiers_mca.csv | NCM, DINOv2 |
| kNN10_mca_ResNet50 | kNN10 ResNet50 mCA(%) | 65.2 | alt_classifiers_mca.csv | kNN10, ResNet50 |
| kNN10_nb_ResNet50 | kNN10 ResNet50 mCA_NB(%) | 56.3 | alt_classifiers_mca.csv | kNN10, ResNet50 |
| kNN10_clean_ResNet50 | kNN10 ResNet50 Clean(%) | 86.7 | alt_classifiers_mca.csv | kNN10, ResNet50 |
| kNN10_mca_CLIP | kNN10 CLIP mCA(%) | 68.5 | alt_classifiers_mca.csv | kNN10, CLIP |
| kNN10_nb_CLIP | kNN10 CLIP mCA_NB(%) | 59.3 | alt_classifiers_mca.csv | kNN10, CLIP |
| kNN10_clean_CLIP | kNN10 CLIP Clean(%) | 92.1 | alt_classifiers_mca.csv | kNN10, CLIP |
| kNN10_mca_DINOv2 | kNN10 DINOv2 mCA(%) | 81.4 | alt_classifiers_mca.csv | kNN10, DINOv2 |
| kNN10_nb_DINOv2 | kNN10 DINOv2 mCA_NB(%) | 74.9 | alt_classifiers_mca.csv | kNN10, DINOv2 |
| kNN10_clean_DINOv2 | kNN10 DINOv2 Clean(%) | 96.3 | alt_classifiers_mca.csv | kNN10, DINOv2 |
| h3_same | NCM 최다 = LR 최다 (사례 수) | 8 | drift_direction.csv | noise25/blur5/blur7 |
| h3_total | H3 사례 총수 | 27 | drift_direction.csv | noise25/blur5/blur7 |
| ncmtop_ResNet50_noise25 | ResNet50 noise25 NCM 최다 클래스 비율(%) | 58.6 | supplement_concentration.csv | ResNet50, noise25 |
| lrtop_ResNet50_noise25 | ResNet50 noise25 LR 최다 클래스 비율(%) | 37.2 | supplement_concentration.csv | ResNet50, noise25 |
| ncmtop_ResNet50_blur5 | ResNet50 blur5 NCM 최다 클래스 비율(%) | 24.1 | supplement_concentration.csv | ResNet50, blur5 |
| lrtop_ResNet50_blur5 | ResNet50 blur5 LR 최다 클래스 비율(%) | 27.2 | supplement_concentration.csv | ResNet50, blur5 |
| ncmtop_ResNet50_blur7 | ResNet50 blur7 NCM 최다 클래스 비율(%) | 43.3 | supplement_concentration.csv | ResNet50, blur7 |
| lrtop_ResNet50_blur7 | ResNet50 blur7 LR 최다 클래스 비율(%) | 44.5 | supplement_concentration.csv | ResNet50, blur7 |
| ncmtop_CLIP_noise25 | CLIP noise25 NCM 최다 클래스 비율(%) | 78.2 | supplement_concentration.csv | CLIP, noise25 |
| lrtop_CLIP_noise25 | CLIP noise25 LR 최다 클래스 비율(%) | 28.3 | supplement_concentration.csv | CLIP, noise25 |
| ncmtop_CLIP_blur5 | CLIP blur5 NCM 최다 클래스 비율(%) | 33.7 | supplement_concentration.csv | CLIP, blur5 |
| lrtop_CLIP_blur5 | CLIP blur5 LR 최다 클래스 비율(%) | 20.4 | supplement_concentration.csv | CLIP, blur5 |
| ncmtop_CLIP_blur7 | CLIP blur7 NCM 최다 클래스 비율(%) | 45.8 | supplement_concentration.csv | CLIP, blur7 |
| lrtop_CLIP_blur7 | CLIP blur7 LR 최다 클래스 비율(%) | 34.7 | supplement_concentration.csv | CLIP, blur7 |
| ncmtop_DINOv2_noise25 | DINOv2 noise25 NCM 최다 클래스 비율(%) | 33.4 | supplement_concentration.csv | DINOv2, noise25 |
| lrtop_DINOv2_noise25 | DINOv2 noise25 LR 최다 클래스 비율(%) | 24.1 | supplement_concentration.csv | DINOv2, noise25 |
| ncmtop_DINOv2_blur5 | DINOv2 blur5 NCM 최다 클래스 비율(%) | 14.4 | supplement_concentration.csv | DINOv2, blur5 |
| lrtop_DINOv2_blur5 | DINOv2 blur5 LR 최다 클래스 비율(%) | 14.8 | supplement_concentration.csv | DINOv2, blur5 |
| ncmtop_DINOv2_blur7 | DINOv2 blur7 NCM 최다 클래스 비율(%) | 18.8 | supplement_concentration.csv | DINOv2, blur7 |
| lrtop_DINOv2_blur7 | DINOv2 blur7 LR 최다 클래스 비율(%) | 19.4 | supplement_concentration.csv | DINOv2, blur7 |
| mneg_ResNet50_clean0 | ResNet50 clean0 마진<0 비율(%) (=NCM 오류율) | 19.1 | class_margin.csv | ResNet50, clean0 |
| mneg_ResNet50_noise15 | ResNet50 noise15 마진<0 비율(%) (=NCM 오류율) | 51.0 | class_margin.csv | ResNet50, noise15 |
| mneg_ResNet50_noise25 | ResNet50 noise25 마진<0 비율(%) (=NCM 오류율) | 73.6 | class_margin.csv | ResNet50, noise25 |
| mneg_ResNet50_blur3 | ResNet50 blur3 마진<0 비율(%) (=NCM 오류율) | 38.4 | class_margin.csv | ResNet50, blur3 |
| mneg_ResNet50_blur5 | ResNet50 blur5 마진<0 비율(%) (=NCM 오류율) | 54.4 | class_margin.csv | ResNet50, blur5 |
| mneg_ResNet50_blur7 | ResNet50 blur7 마진<0 비율(%) (=NCM 오류율) | 72.3 | class_margin.csv | ResNet50, blur7 |
| margin_ResNet50_clean0 | ResNet50 clean0 평균 마진 | 0.053 | class_margin.csv | ResNet50, clean0 |
| margin_ResNet50_noise25 | ResNet50 noise25 평균 마진 | -0.051 | class_margin.csv | ResNet50, noise25 |
| margin_ResNet50_blur7 | ResNet50 blur7 평균 마진 | -0.038 | class_margin.csv | ResNet50, blur7 |
| mneg_CLIP_clean0 | CLIP clean0 마진<0 비율(%) (=NCM 오류율) | 10.7 | class_margin.csv | CLIP, clean0 |
| mneg_CLIP_noise15 | CLIP noise15 마진<0 비율(%) (=NCM 오류율) | 52.2 | class_margin.csv | CLIP, noise15 |
| mneg_CLIP_noise25 | CLIP noise25 마진<0 비율(%) (=NCM 오류율) | 78.7 | class_margin.csv | CLIP, noise25 |
| mneg_CLIP_blur3 | CLIP blur3 마진<0 비율(%) (=NCM 오류율) | 27.7 | class_margin.csv | CLIP, blur3 |
| mneg_CLIP_blur5 | CLIP blur5 마진<0 비율(%) (=NCM 오류율) | 41.9 | class_margin.csv | CLIP, blur5 |
| mneg_CLIP_blur7 | CLIP blur7 마진<0 비율(%) (=NCM 오류율) | 59.2 | class_margin.csv | CLIP, blur7 |
| margin_CLIP_clean0 | CLIP clean0 평균 마진 | 0.038 | class_margin.csv | CLIP, clean0 |
| margin_CLIP_noise25 | CLIP noise25 평균 마진 | -0.032 | class_margin.csv | CLIP, noise25 |
| margin_CLIP_blur7 | CLIP blur7 평균 마진 | -0.005 | class_margin.csv | CLIP, blur7 |
| mneg_DINOv2_clean0 | DINOv2 clean0 마진<0 비율(%) (=NCM 오류율) | 5.4 | class_margin.csv | DINOv2, clean0 |
| mneg_DINOv2_noise15 | DINOv2 noise15 마진<0 비율(%) (=NCM 오류율) | 28.0 | class_margin.csv | DINOv2, noise15 |
| mneg_DINOv2_noise25 | DINOv2 noise25 마진<0 비율(%) (=NCM 오류율) | 51.6 | class_margin.csv | DINOv2, noise25 |
| mneg_DINOv2_blur3 | DINOv2 blur3 마진<0 비율(%) (=NCM 오류율) | 16.9 | class_margin.csv | DINOv2, blur3 |
| mneg_DINOv2_blur5 | DINOv2 blur5 마진<0 비율(%) (=NCM 오류율) | 26.1 | class_margin.csv | DINOv2, blur5 |
| mneg_DINOv2_blur7 | DINOv2 blur7 마진<0 비율(%) (=NCM 오류율) | 41.6 | class_margin.csv | DINOv2, blur7 |
| margin_DINOv2_clean0 | DINOv2 clean0 평균 마진 | 0.209 | class_margin.csv | DINOv2, clean0 |
| margin_DINOv2_noise25 | DINOv2 noise25 평균 마진 | 0.004 | class_margin.csv | DINOv2, noise25 |
| margin_DINOv2_blur7 | DINOv2 blur7 평균 마진 | 0.031 | class_margin.csv | DINOv2, blur7 |
| neg_D_lowest | 마진<0 비율이 DINOv2에서 가장 낮은 조건 수(/11) | 11 | supplement_margin_scale_free.csv | neg_lowest |
| ratio_D_highest | Clean 대비 마진 비율이 DINOv2에서 가장 높은 조건 수(/11) | 11 | supplement_margin_scale_free.csv | ratio_highest |
| rho_ResNet50 | Spearman ρ(P, F1 하락) ResNet50 | -0.97 | preservation_vs_f1_spearman.csv | ResNet50 |
| rho_CLIP | Spearman ρ(P, F1 하락) CLIP | -0.92 | preservation_vs_f1_spearman.csv | CLIP |
| rho_DINOv2 | Spearman ρ(P, F1 하락) DINOv2 | -0.98 | preservation_vs_f1_spearman.csv | DINOv2 |
| rho_ALL | Spearman ρ(P, F1 하락) ALL | -0.95 | preservation_vs_f1_spearman.csv | ALL |
| wrho_med_ResNet50 | ResNet50 조건 내 ρ 중앙값 | -0.43 | supplement_within_condition_rho_summary.csv | ResNet50 |
| wrho_n_ResNet50 | ResNet50 조건 내 ρ ≤ −0.3인 조건 수(/11) | 6 | supplement_within_condition_rho_summary.csv | ResNet50 |
| wrho_med_CLIP | CLIP 조건 내 ρ 중앙값 | 0.12 | supplement_within_condition_rho_summary.csv | CLIP |
| wrho_n_CLIP | CLIP 조건 내 ρ ≤ −0.3인 조건 수(/11) | 2 | supplement_within_condition_rho_summary.csv | CLIP |
| wrho_med_DINOv2 | DINOv2 조건 내 ρ 중앙값 | -0.67 | supplement_within_condition_rho_summary.csv | DINOv2 |
| wrho_n_DINOv2 | DINOv2 조건 내 ρ ≤ −0.3인 조건 수(/11) | 9 | supplement_within_condition_rho_summary.csv | DINOv2 |
| auc_margin_better | 마진 AUC > P AUC (/33) | 33 | auc_preservation_margin.csv | margin_better |
| aucP_min | P AUC 최솟값 | 0.56 | auc_preservation_margin.csv | min |
| aucP_max | P AUC 최댓값 | 0.77 | auc_preservation_margin.csv | max |
| aucM_min | 마진 AUC 최솟값 | 0.81 | auc_preservation_margin.csv | min |
| aucM_max | 마진 AUC 최댓값 | 0.99 | auc_preservation_margin.csv | max |
| recov_ResNet50_noise25 | ResNet50 noise25 혼합 학습 회복 비율(향상/하락) | 0.52 | supplement_mixed_link.csv | ResNet50, noise25 |
| gain_ResNet50_noise25 | ResNet50 noise25 혼합 학습 향상(pp) | 29.06 | supplement_mixed_link.csv | ResNet50, noise25 |
| recov_ResNet50_blur7 | ResNet50 blur7 혼합 학습 회복 비율(향상/하락) | 0.55 | supplement_mixed_link.csv | ResNet50, blur7 |
| gain_ResNet50_blur7 | ResNet50 blur7 혼합 학습 향상(pp) | 35.13 | supplement_mixed_link.csv | ResNet50, blur7 |
| recov_CLIP_noise25 | CLIP noise25 혼합 학습 회복 비율(향상/하락) | 0.40 | supplement_mixed_link.csv | CLIP, noise25 |
| gain_CLIP_noise25 | CLIP noise25 혼합 학습 향상(pp) | 22.29 | supplement_mixed_link.csv | CLIP, noise25 |
| recov_CLIP_blur7 | CLIP blur7 혼합 학습 회복 비율(향상/하락) | 0.40 | supplement_mixed_link.csv | CLIP, blur7 |
| gain_CLIP_blur7 | CLIP blur7 혼합 학습 향상(pp) | 17.26 | supplement_mixed_link.csv | CLIP, blur7 |
| recov_DINOv2_noise25 | DINOv2 noise25 혼합 학습 회복 비율(향상/하락) | 0.40 | supplement_mixed_link.csv | DINOv2, noise25 |
| gain_DINOv2_noise25 | DINOv2 noise25 혼합 학습 향상(pp) | 16.47 | supplement_mixed_link.csv | DINOv2, noise25 |
| recov_DINOv2_blur7 | DINOv2 blur7 혼합 학습 회복 비율(향상/하락) | 0.33 | supplement_mixed_link.csv | DINOv2, blur7 |
| gain_DINOv2_blur7 | DINOv2 blur7 혼합 학습 향상(pp) | 10.53 | supplement_mixed_link.csv | DINOv2, blur7 |
| rho_gain_drop | ρ(혼합 향상, 원래 하락) | 0.97 | supplement_mixed_link_rho.csv | base_drop_pp |
| rho_gain_P | ρ(혼합 향상, P) | -0.98 | supplement_mixed_link_rho.csv | P_mean |
| judg_H* | H* 판정 | 부분 지지 (끊긴 고리: H1) | hypothesis_judgments.csv | H* |
| judg_Ha | Ha 판정 | 지지 | hypothesis_judgments.csv | Ha |
| judg_Hb | Hb 판정 | 기각 | hypothesis_judgments.csv | Hb |
| judg_Hc | Hc 판정 | 지지 | hypothesis_judgments.csv | Hc |
| judg_H1 | H1 판정 | 기각 | hypothesis_judgments.csv | H1 |
| judg_H2 | H2 판정 | 지지 | hypothesis_judgments.csv | H2 |
| judg_H3 | H3 판정 | 기각 | hypothesis_judgments.csv | H3 |
| judg_H4 | H4 판정 | 지지 | hypothesis_judgments.csv | H4 |
| judg_H5 | H5 판정 | 지지 | hypothesis_judgments.csv | H5 |
| judg_H6 | H6 판정 | 기각 | hypothesis_judgments.csv | H6 |
