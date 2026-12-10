# Incremental Value 전체 개발 데이터 관찰 학습

시작 원격 커밋: `4380adcd4c21cfd37ece6eaa9b00046ff7687ab6`

학습 120,023명·검증 40,008명. 최종 테스트 40,008명 제외. 한 시드 관찰이며 우승/탈락 선정이 아닙니다.

## 실제 검증

- 가상 자료의 영수증 중복·시간·경계·동일 시각·학습 전처리 검사 및 NumPy/원본 40사례 대조.
- 실제 입력의 분할·테스트 제외·금지 변수·라벨·연령·유한값·범위·분류합·패딩·학습 표준화 평균 검사.
- 실제 모델 양 조건 손실 gradient·학습 전후 패딩 불변성·최고 파일 복원·별도 프로세스 전체 검증 예측 및 수동 지표 일치.

## 관찰 결과

| 모델 | 실제 epochs | 최고 epoch | 학습 BCE 처음→끝 | 검증 BCE 처음→끝 | 최고 효과(%p) | 전체 효과(%p) | 선정 이득(%p) | fit 초 |
|---|---:|---:|---|---|---:|---:|---:|---:|
| mlp | 13 | 3 | 0.54818 → 0.53289 | 0.54690 → 0.54757 | 6.3555 | 3.3239 | 3.0315 | 85.54 |
| gru | 15 | 5 | 0.54943 → 0.52376 | 0.54629 → 0.55110 | 6.4695 | 3.3239 | 3.1456 | 1588.45 |

선정 이득 = 선정군 효과 − 전체 검증 효과(무작위 선정 기대 기준). 최고 epoch 선택에 사용한 검증값입니다. 선택 낙관성·단일 시드·고객 표본 불확실성과 인과 해석 가정은 유지됩니다.

## patience 가상 비교

| 모델 | patience | 종료 epoch | 종료 규칙 관측 | 선택 epoch | 효과(%p) | 놓친 관측 개선(%p) | 기록상 절약 초 |
|---|---:|---:|---|---:|---:|---:|---:|
| mlp | 3 | 6 | True | 3 | 6.3555 | 0.0000 | 43.29 |
| mlp | 5 | 8 | True | 3 | 6.3555 | 0.0000 | 29.97 |
| mlp | 10 | 13 | True | 3 | 6.3555 | 0.0000 | 0.00 |
| gru | 3 | 8 | True | 5 | 6.4695 | 0.0000 | 904.88 |
| gru | 5 | 10 | True | 5 | 6.4695 | 0.0000 | 676.36 |
| gru | 10 | 15 | True | 5 | 6.4695 | 0.0000 | 0.00 |

patience 10 또는 최대 50 epochs 이후를 추정하지 않습니다. 본 비교 patience는 별도로 결정합니다.

## 전체 규모 비용 실측

| 모델 | 비용 epoch 1 초 | 비용 epoch 2 초 | 비용 fit 초 | 비용 sampled RSS GiB |
|---|---:|---:|---:|---:|---:|
| mlp | 8.11 | 5.79 | 13.98 | 0.497 |
| gru | 106.03 | 116.38 | 222.53 | 2.878 |

입력 단계 실제 시간: `{"scan_and_aggregate_seconds": 410.1729103999678, "static_preprocessing_seconds": 0.3908565000165254, "sequence_preprocessing_seconds": 54.04016220010817}`

각 모델/비용/관찰은 별도 커널에서 새 초기화했습니다. RSS는 mmap 상주 페이지·프레임워크·커널을 포함한 샘플링값으로 순간 peak나 GPU 메모리가 아닙니다. 외부 process-tree 합계는 공유 페이지를 중복 계상할 수 있습니다.

배치 순서 경쟁 조건이 있던 MLP 시도 001은 결과와 무관하게 제외했고, 공식 관찰은 새 초기화한 시도 002입니다. 초기 비용은 자원 측정으로만 보존합니다. GRU 공식 관찰은 배치별 mmap 해제를 적용했습니다. 전체 입력은 원본 01로 완료했고, 01b의 전체 재생성은 미실행이며 재개방 함수만 가상 검증했습니다.

## 다음 결정

- 본 반복 비교 공통 patience
- 반복 시드와 총 비교·튜닝 예산
- 나머지 후보 구조·마스킹 구현 검증
- 최종 테스트 모델·재학습 정책

## 로컬 산출물

- run_root: `C:\Users\human-09\Documents\ChatGPT\DL\.local\restart_v1_full_20261105`
- inputs: `C:\Users\human-09\Documents\ChatGPT\DL\.local\restart_v1_full_20261105\inputs`
- cost_runs: `C:\Users\human-09\Documents\ChatGPT\DL\.local\restart_v1_full_20261105\runs\cost`
- observations: `C:\Users\human-09\Documents\ChatGPT\DL\.local\restart_v1_full_20261105\runs\observation`
- cost/mlp: `C:\Users\human-09\Documents\ChatGPT\DL\.local\restart_v1_full_20261105\runs\cost\mlp` (best.keras, history.json, summary.json, validation_predictions.npz, fresh_reload_verification.json, learning_curves.png)
- cost/gru: `C:\Users\human-09\Documents\ChatGPT\DL\.local\restart_v1_full_20261105\runs\cost\gru` (best.keras, history.json, summary.json, validation_predictions.npz, fresh_reload_verification.json, learning_curves.png)
- observation/mlp: `C:\Users\human-09\Documents\ChatGPT\DL\.local\restart_v1_full_20261105\runs\observation\mlp` (best.keras, history.json, summary.json, validation_predictions.npz, fresh_reload_verification.json, learning_curves.png)
- observation/gru: `C:\Users\human-09\Documents\ChatGPT\DL\.local\restart_v1_full_20261105\runs\observation\gru` (best.keras, history.json, summary.json, validation_predictions.npz, fresh_reload_verification.json, learning_curves.png)

## 미실행

- 7 models x 3 seeds
- tuning
- final test
- bootstrap
- winner selection

