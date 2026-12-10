# LiftPoint 실험 근거 안내

최신 설명은 [12월 3일 개정 보고서](IncrementalValue_project_report_2026-11-05.md)와 [최종 결과](IncrementalValue_FINAL_RESULTS_2026-11-05.md)를 먼저 읽습니다. 아래는 기존 실행 기록이며 이번 정리에서 다시 실행하지 않았습니다.

| 단계 | 과정·코드·실제 출력 | 대표 집계 |
|---|---|---|
| 입력 구성·학습곡선 | [full_dev 원문/실행본](../incrementalvalue/baseline_v1/full_dev_20261105/) | [patience 비교](../incrementalvalue/baseline_v1/full_dev_20261105/patience_comparison.csv) |
| 7종 seed42 탐색 | [실행 노트북](../incrementalvalue/baseline_v1/seed42_baseline_20261105/executed/) | [성적표](../incrementalvalue/baseline_v1/seed42_baseline_20261105/seed42_scorecard.csv) |
| 첫 요인 튜닝 | [실행 노트북](../incrementalvalue/baseline_v1/tuning1_20261105/executed/) | [성적표](../incrementalvalue/baseline_v1/tuning1_20261105/tuning_scorecard.csv) |
| MLP 추가 시드 | [실행 노트북](../incrementalvalue/baseline_v1/mlp_seed_repeat_20261105/executed/) | [결과](../incrementalvalue/baseline_v1/mlp_seed_repeat_20261105/RESULTS.md) |
| 4구성×3시드·ML 비교 | [원문](../incrementalvalue/baseline_v1/final_20261105/notebooks/) · [실행본](../incrementalvalue/baseline_v1/final_20261105/executed/) | [DL](../incrementalvalue/baseline_v1/final_20261105/dl_configuration_summary.csv) · [ML](../incrementalvalue/baseline_v1/final_20261105/ml_scorecard.csv) |
| 대표 고정·최종 테스트 | [freeze](../incrementalvalue/baseline_v1/final_20261105/freeze_manifest.json) · [실제 성공한46번](../incrementalvalue/baseline_v1/final_20261105/executed/46_final_test_repair.attempt_002.ipynb) | [테스트·구간](../incrementalvalue/baseline_v1/final_20261105/final_evaluation/attempt_002/) |

`notebooks/`는 실행 전 원문, `executed/`는 당시 실제 셀 출력입니다. 원본의 절대경로·마감 가드·단계별 승인 문구는 과거 실행 환경과 결정 이력이며 현재 설치 명령이 아닙니다. 원문을 편집해 실행한 것처럼 만들지 않았습니다. 핵심 학습 코드는 노트북 안에 있고 support/는 로딩·지표·직렬화 보조 함수입니다.

실험 루트와 비공개 저장소 경로를 그대로 요구하는 옛 명령은 새 PC의 즉시 실행 경로가 아닙니다. 새 PC의 앱 실행은 [준비 안내](RUN_AND_DATA.md)를 따릅니다. 전체 학습 재현에는 원자료·학습 고객 분할·전처리 상태·입력 배열·환경과 경로 연결이 별도로 필요합니다. 모델·고객별 학습/검증 배열을 새로 공개하지 않았습니다.

[누적 결정·실패 기록](IncrementalValue_report.md)은 과거 시점별 기록입니다. 계획의 실행 횟수와 최종 실제 수행을 구분합니다. 이번 확인은 저장 결과 열람·기존 모델 출력 재현에 한정합니다.
