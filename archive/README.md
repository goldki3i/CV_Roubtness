# archive/ — 작업 기록 보관

최종 결과와 직접 관련은 없지만, 실험이 어떻게 진행됐는지 추적할 수 있도록 남겨 둔 파일입니다. 최종 내용은 저장소 루트의 `REPORT.md`를 보세요.

| 파일 | 내용 |
|---|---|
| `TASK.md`, `TASK_v2.md` | 본 실험·개선 실험 작업 지시서 (v2가 v1보다 우선) |
| `TASK_v3.md` | 추가 분석 작업 지시서. **가설과 판정 기준 원문**이 있으며, 보고서 6절의 "사전 고정 기준"은 이 문서를 가리킨다 |
| `MORNING_REPORT.md` | 밤샘 실행 진행 로그와 v3 완료 요약 (2026-12-02~03) |
| `ops/` | 실험 도중 PC를 옮기기 위해 쓴 중단·재개 스크립트(`STOP_BEFORE_MOVE.bat`, `RESUME_AFTER_MOVE.bat`, `stop_for_move.ps1`, `resume_after_move.py`)와 밤샘 자동 실행 감시 스크립트(`pipeline_after_night.py`) |

`ops/`의 스크립트는 당시 저장소 루트에 있다고 가정하고 작성됐고, 지금은 실행 코드가 `src/`로 옮겨졌으므로 그대로 실행하지 않습니다.

**파일 이름 변경 참고**: 기록에 나오는 `step5_robustness_night.py`(예측을 모든 Seed에 대해 저장하도록 바꾼 사본)는 최종본에서 `src/step5_robustness.py`로 통합했다. 기록 속 `python xxx.py` 명령은 지금 `python src/xxx.py`에 해당한다.
