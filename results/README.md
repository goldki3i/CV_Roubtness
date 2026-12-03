# results/ 폴더 안내

보고서(`REPORT.md`)에 쓰인 최종 결과는 **굵게** 표시한 폴더입니다. `_quick` 폴더는 코드 동작 확인용이므로 연구 결과로 쓰지 않습니다.

## 최종 결과

| 폴더 | 내용 | 만든 코드 | 보고서 |
|---|---|---|---|
| **`robustness_train20000_test10000/`** | 본 실험 원자료: `summary.csv`, `per_seed.csv`, `predictions.csv`(cv_C, 모든 Seed), `settings.txt`, 혼동행렬·강도 곡선 | `src/step5_robustness.py` | 3절 |
| **`analysis_robustness_train20000_test10000/`** | 검증(`verify_report.txt`), mCA·정확도표, 짝지은 비교(bootstrap·McNemar), 클래스 recall, 혼동 쌍 | `src/verify.py`, `src/analyze_robustness.py` | 2·3·5절 |
| **`mixed_training_train20000_test10000/`** | 손상 혼합 학습 원자료(`train_assignment.csv`에 이미지별 손상 배정) | `src/step6_mixed_training.py` | 7절 |
| **`analysis_mixed_train20000_test10000/`** | 개선 전후 비교, bootstrap·McNemar | `src/analyze_mixed.py` | 7절 |
| **`analysis_v3/`** | 해석 보정 + 특징 수준 분석 CSV, `figures/`(fig1~fig10), `presentation_figures/`(슬라이드 순서 01~15), `key_numbers.md`(발표 수치와 출처), `hypothesis_judgments.csv`, `consistency_check.txt` | `src/analyze_v3_*.py`, `src/build_v3_key_numbers.py`, `src/check_v3_consistency.py` | 4·5·6절 |
| `analysis_extra/` | v3 이전의 시범 계산(Seed 일치율, 엔트로피, 클래스별 F1). v3 결과와 대조하는 데 사용 | (시범 계산) | 부록 |

## 동작 확인용 (quick)

| 폴더 | 내용 |
|---|---|
| `robustness_quick/`, `analysis_robustness_quick/` | 본 실험 quick 모드 (테스트 100장) |
| `mixed_training_quick/`, `analysis_mixed_quick/` | 개선 실험 quick 모드 |
| `analysis_v3_quick/` | 추가 분석 quick 모드 (테스트 1,000장, Seed 42) |

## 예비 실습 (초기 소규모 실험)

| 폴더 | 내용 |
|---|---|
| `resnet_pilot/` | ResNet50 단독 예비 실험 (학습 200장, 테스트 100장) |
| `model_comparison/`, `model_comparison_train_1000/`, `model_comparison_train_2000/` | 세 모델 소규모 비교 (학습 200 / 1,000 / 2,000장, 테스트 100장) |
| `cifar10_preprocessing.png`, `preprocessing_demo.png` | 전처리·손상 예시 그림 |

예비 실습은 테스트 100장이라 변동이 크므로 결론에 쓰지 않았습니다.
