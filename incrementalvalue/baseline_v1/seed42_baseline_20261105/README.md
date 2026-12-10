# 7개 DL 모델 seed42 기본 비교 1회

공유 저장소의 `incrementalvalue/baseline_v1/seed42_baseline_20261105`는 실제 Windows 폴더 `C:/Users/human-09/Documents/ChatGPT/DL/.local/restart_v1_seed42_20261105`에 대응한다. 입력·기준 모델은 형제 `.local/restart_v1_full_20261105`에 로컬로 보존한다. 원격 폴더에서 바로 실행하는 것으로 가정하지 않고 이 배치·Python 환경·커널을 준비한 뒤 입력/분할 SHA부터 확인한다. 공유 그래프 SVG는 이후 첫 튜닝의96번 노트북에서 기존 기록만 같은 방식으로 다시 그린 것이며 기존 PNG·학습·예측·집계 수치는 바꾸지 않는다. 개별 로그는 로컬에 남기고 실제 명령·환경 집계는 execution_manifest.json으로 제공한다.

**완료: 2026-11-05 20:12경 KST, 7/7 결과·성적표·곡선 저장 및 최종 감사 PASS.** 새5종 학습과 기존2종의 검증된 p5 기록 재생을 구분했다. 모두 정상 조기 종료했으며50 상한 도달·강제중단은 없다. 추가 실행은 멈췄다.

바로 보기: [결과 보고서](RESULTS.md), [성적표 CSV](seed42_scorecard.csv), [학습곡선](seed42_learning_curves.svg), [효과 비교 그림](seed42_effect_comparison.svg), [실제 결과 집계 노트북](executed/90_results.attempt_002.ipynb), [최종 감사 노트북](executed/95_completion_checks.attempt_002.ipynb), [완료 검사](completion_checks.json), [경과 시간](task_timing.json).

결과·곡선까지 실제 경과 약47.8분, 새5종 fit 시간 합계67.3분이다. 동시 실행 구간이 있어 두 값은 다르다. 학습 모델별 샘플링 최고 커널 RSS는 약0.542~0.600GiB였다. 재사용된 MLP·GRU의 원래 fit/RSS는 이번 새 비용에 포함하지 않는다. 실행 형식/메타데이터 주석은 [METADATA_NOTES](source/METADATA_NOTES.md)를 참고한다. 90번 시도002는 범례 겹침만 정리해 재집계했으며 새 학습·예측을 수행하지 않았다. 이전 시도도 보존했다.

사용자 최신 승인: 최대50epochs·batch64·patience5·min_delta0, seed42만 실행한다. 최고 전체 검증 Uplift@30% 저장, 동점이면 앞 epoch를 유지한다. 20:40(KST)은 목표 시각이며 진행 중 학습을 강제로 끊는 제한이 아니다.

현재 범위는 기존 전체 개발 입력 재사용 → 모델별 단계적 학습 → 최고 모델 복원 → 별도 프로세스 재로딩 → 7개 성적표·학습곡선 정리다. 추가 시드2026/3407·별도 비용 학습·튜닝·ML 비교·최종 테스트는 실행하지 않는다. 이전 3시드 준비본은 그대로 보존한다.

## 실행과 파일

- [SimpleRNN](notebooks/11_train_simplernn.ipynb), [LSTM](notebooks/12_train_lstm.ipynb), [BiLSTM](notebooks/14_train_bilstm.ipynb), [1D CNN](notebooks/15_train_cnn1d.ipynb), [TCN](notebooks/16_train_tcn.ipynb): 각각 한 모델을 새 초기화한다. 핵심 구조·손실·fit·평가·저장·재로딩 원문이 단계별 셀에 있다.
- [MLP·GRU 재사용 감사](notebooks/80_reuse_mlp_gru_audit.ipynb): 기존 p10 실행의 기록을 p5 최초 종료까지만 재생하고, 그때 선택되는 checkpoint를 현재 best 파일에서 복구 가능한지 실제 전체 검증 예측으로 확인한다. 새 p5 학습이라고 표시하지 않는다. 감사 실패 시 재학습한다.
- notebooks는 출력 없는 원문, executed는 실제 커널 실행 사본, logs는 실제 명령·패키지 버전·셀 시간·프로세스 트리 샘플링 메모리다. 실패한 셀/시도도 보존한다.
- 새 학습 결과: `runs/baseline7_seed42_p5/comparison/{model}/seed_42/`의 best.keras·history.json·summary.json·learning_curves.png·validation_predictions.npz·fresh_reload_verification.json. 고객별 예측은 로컬에만 저장하고 출력하지 않는다.
- 지원 코드 원문: support/runtime.py(배치 mmap·예측·메모리), support/metrics.py(동점·선정 효과), support/model_objects.py(노트북에도 같은 원문이 있는 직렬화 정의), support/protocol.py(입력/코드 동일성). support/execute_notebook.py는 실제 Jupyter 커널 실행 도구다.

루트 절대 경로: `C:/Users/human-09/Documents/ChatGPT/DL/.local/restart_v1_seed42_20261105`.
기존 입력: `C:/Users/human-09/Documents/ChatGPT/DL/.local/restart_v1_full_20261105/inputs`.
학습120,023명·검증40,008명만 포함한다. 최종 테스트40,008명은 배열·전처리 적합·학습·평가에 제외돼 있다. 고객 분할은 기존 seed42이며 바꾸지 않는다. 전처리 재적합/새 피처/입력 재생성을 하지 않는다. 최근 검사와 SHA는 readiness/input_lock.json에 있다.

## 비용 기록 해석

CPU4코어/8논리프로세서, TensorFlow intra2/inter1 설정을 각 모델에 유지한다. 장비 자원이 허용하는 동안 최대 두 모델을 동시 실행한다. 따라서 새 시간은 이 실행의 **동시 작업 부하가 포함된 경과 시간**이며 단독 실행 벤치마크와 구분한다. 모델·입력·학습·평가 수학적 조건을 속도 목적으로 변경하지 않는다.

epoch_wall_seconds는 학습·내장 검증·전체40,008명 추가 예측/평가·checkpoint 저장/early stop을 포함한다. fit_seconds는 fit 준비와 callback을 포함하며 최종 곡선/재로딩은 별도다. RSS는0.2초마다 커널 메모리를 샘플링하며 진정한 순간 최고점이나 GPU 메모리가 아니다. mmap 상주 페이지·프레임워크를 포함한다. 별도 실행도구의 process-tree RSS는 재로딩 자식 프로세스까지 합하므로 공유 페이지를 중복 계상할 수 있다.

## 기준과 완료 판정

읽은 원격 main: `ffce1f3f650f4384f785c8b89570408c34a9e802`. source/에 AGENTS·누적 보고서34절까지 보존한다. 보고서의 준비/미확정 설명보다 최신 사용자의 patience5·seed42 기본1회 지시가 우선한다. 원본 고객·대용량 입력·모델 파일을 원격 저장소에 업로드하지 않는다.

매 epoch 전체 검증을 p1−p0 순위·기존 SHA256 동점 규칙으로 정확히12,002명 선정한다. 선정군 효과·전체 고객 효과·선정 이득을 구분한다. 관측된 조건 손실만 학습하고 반대 조건 정답을 만들지 않는다. 최고 저장 파일의 별도 프로세스 예측 일치와 패딩 검사가 통과해야 완료로 집계한다. max50 도달 여부와 정상 early stop을 구분한다. 단일 시드 성적표로 최종 우승·후보 탈락을 결정하지 않는다.
