# 이미지 손상 환경에서 사전학습 인코더 강건성 비교 (CIFAR-10)

사전학습 인코더 **ResNet50 · CLIP ViT-B/32 · DINOv2-small**을 고정(frozen)하고 선형 분류기만 학습했을 때, 노이즈·블러·어둡게 하기 손상에서 분류 성능이 얼마나 버티는지 비교한 프로젝트입니다.

- 📄 **최종 보고서**: [`REPORT.md`](REPORT.md)
- 🎤 **발표 자료 원고**(슬라이드 흐름, 예상 질문, 피해야 할 표현): [`docs/PRESENTATION_BRIEF.md`](docs/PRESENTATION_BRIEF.md)
- 📘 **실험 원리 가이드**(로지스틱 회귀, 전처리, 손상 함수): [`docs/EXPERIMENT_GUIDE.md`](docs/EXPERIMENT_GUIDE.md)

## 실험 설정 한눈에

| 항목 | 설정 |
|---|---|
| 데이터 | CIFAR-10. 학습 20,000장(클래스당 2,000) × 학습 표본 Seed 42/43/44, 테스트 10,000장 전체 |
| 인코더 | ResNet50 `IMAGENET1K_V2`, CLIP `openai/clip-vit-base-patch32`, DINOv2 `facebook/dinov2-small` (모두 고정) |
| 분류기 | L2 정규화 특징 → Logistic Regression (C는 5-fold CV). 보조로 NCM·kNN |
| 손상 | Gaussian noise σ 5/10/15/25, Gaussian blur 커널 3/5/7, Dark −20/−40/−60/−80 (Clean 포함 12조건) |
| 주 지표 | mCA(손상 유형별 강도 평균의 평균), Drop(pp), F1, paired bootstrap 95% CI, McNemar(Holm) |

## 핵심 결과

| 모델 | Clean (%) | mCA (%) | mCA, Dark 제외 (%) | 손상 혼합 재학습 후 mCA (%) |
|---|---|---|---|---|
| ResNet50 | 90.98 | 67.82 | 57.93 | 79.05 (+11.23) |
| CLIP | 94.43 | 76.49 | 69.06 | 83.10 (+6.61) |
| **DINOv2** | **96.83** | **83.78** | **78.11** | **87.99 (+4.21)** |

(학습 Seed 3개 평균, 대표 분류기 cv_C)

1. **순위 DINOv2 > CLIP > ResNet50은 견고하다.** 11개 손상 조건 모두, Dark를 빼도, 분류기를 NCM·kNN으로 바꿔도, 클래스별 F1(120칸 모두 DINOv2 1위)로 봐도 순위가 같다.
2. **손상에서 격차가 커진다.** Clean 격차는 최대 5.9pp이지만 mCA 격차는 최대 16.0pp. 단 CLIP의 ResNet50 대비 *실제* 강건성 우위(덜 떨어짐)는 **Blur에서만** 확인됐고, Noise·Dark 우위는 Clean 우위가 이어진 것이다.
3. **(탐색적) 순위와 맞는 것은 '특징이 덜 변함'이 아니라 '클래스 여유(마진)'다.** ResNet50이 CLIP보다 원본 특징을 더 잘 유지하는데도 정확도는 낮다.
4. **분류기만 손상 혼합으로 다시 학습해도 Clean 손실 1pp 이내로 mCA가 4~11pp 오른다.** 단 평가와 같은 종류의 손상으로 학습했으므로 처음 보는 손상에 강해졌다는 뜻은 아니다.

> 한 문장 결론: **순위는 견고하고, 승부는 '덜 움직임'보다 '클래스 여유'에서 갈린다.**
> 범위: 이 세 체크포인트를 고정 인코더 + 선형 분류기로 읽었을 때의 결과입니다. 구조·사전학습 방식·데이터·크기가 동시에 달라 원인을 분리하지 않았습니다(보고서 8절).

![손상 강도별 정확도](figures/severity_curves.png)

## 저장소 구조

```
├── REPORT.md                 최종 보고서
├── docs/
│   ├── PRESENTATION_BRIEF.md 발표 원고(슬라이드 12장 흐름, 예상 질문)
│   └── EXPERIMENT_GUIDE.md   실험 원리 가이드
├── src/                      실행 코드 (저장소 루트에서 python src/<파일>.py 로 실행)
├── figures/                  기본 실험 그림 (보고서 3·5·7절)
├── results/                  실험 결과 CSV·그림 → 폴더 설명은 results/README.md
├── archive/                  작업 지시서·진행 로그·PC 이동용 스크립트 (기록 보관용)
└── requirements.txt
```

### `src/` 코드

| 단계 | 파일 | 역할 |
|---|---|---|
| 예비 실습 | `main.py`, `practice_preprocessing.py` | CIFAR-10 전처리·손상 예시 그림 |
| 예비 실습 | `step2_resnet.py` | ResNet50 특징 추출 확인 |
| 공용 + 예비 | `step3_evaluate.py` | 인코더 로딩·표본 선택 공용 함수, 소규모 평가 |
| 예비 실습 | `step4_compare_models.py` | 세 모델 소규모 비교(학습 200~2,000장, 테스트 100장) |
| **본 실험** | `step5_robustness.py` | 특징 추출 + 분류기 학습 + 12조건 평가 (모든 Seed 예측 저장) |
| 검증 | `verify.py` | 결과 무결성 검사 17종 + 예측 쏠림 경고 |
| 분석 | `analyze_robustness.py` | 표1~표6, 짝지은 비교, `figures/` 그림 |
| **개선 실험** | `step6_mixed_training.py`, `analyze_mixed.py` | 손상 혼합 학습과 전후 비교 |
| 추가 분석 | `v3_common.py`, `analyze_v3_correction.py`, `analyze_v3_features.py`, `analyze_v3_supplement.py` | 해석 보정(Drop 차이 판정, F1, mCA_NB) + 특징 수준 분석(유지도, 마진, NCM/kNN) |
| 수치 관리 | `build_v3_key_numbers.py`, `check_v3_consistency.py` | 발표용 수치표 생성, 문서 수치 ↔ CSV 자동 대조 |

## 실행 방법

```bash
conda activate cv
python -m pip install -r requirements.txt

python src/step5_robustness.py --quick     # 동작 확인 (몇 분)
python src/step5_robustness.py             # 본 실험 (CPU 약 10.7시간, 첫 실행 시 데이터·가중치 다운로드)
python src/verify.py
python src/analyze_robustness.py
python src/step6_mixed_training.py
python src/analyze_mixed.py
python src/analyze_v3_correction.py
python src/analyze_v3_features.py
python src/analyze_v3_supplement.py
python src/build_v3_key_numbers.py
python src/check_v3_consistency.py
```

- Windows에서 한글 출력이 깨지면 실행 전에 `set PYTHONUTF8=1`.
- GPU 메모리가 부족하면 `--batch-size 8`처럼 낮춥니다.
- `data/`(CIFAR-10, 특징 캐시)와 모델 가중치는 용량 때문에 저장소에 올리지 않습니다(`.gitignore`). 그래서 `verify.py`처럼 `sample_indices.npz`나 특징 캐시가 필요한 스크립트는 본 실험을 직접 돌린 PC에서만 다시 실행할 수 있습니다.

## 팀 협업 방법
1. GitHub Desktop에서 저장소 Clone → 작업 전 `Fetch origin`, `Pull origin`
2. `Branch > New branch`로 `feature/작업명` 브랜치 생성
3. 수정·실행 확인 후 Commit → Push → Pull Request로 공유, 검토 후 main에 Merge

## 참고
- CIFAR-10: https://www.cs.toronto.edu/~kriz/cifar.html
- torchvision ResNet50: https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet50.html
- CLIP: https://github.com/openai/CLIP
- DINOv2: https://github.com/facebookresearch/dinov2
