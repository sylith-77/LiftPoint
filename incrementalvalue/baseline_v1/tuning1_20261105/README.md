# GRU·MLP 첫 튜닝 — seed42 한 번의 2×2 요인 실험

**실행 완료:** 기준2개 감사 재사용+신규6회 학습, 모든 구성 정상patience5 종료·50상한도달0. 구조·관측손실·Dropout 추론 비활성·재로딩·고객순서·BCE 기록·상호작용·출력 개인정보 검사를 통과했다. 결과·곡선까지41.54분, 신규fit 합계53.59분이며 병렬 구간을 구분한다. 추가 학습은 멈췄다.

바로 보기: [전체 결과와 BCE·비용 표](RESULTS.md), [8구성 성적표](tuning_scorecard.csv), [변경 효과·상호작용](interactions.csv), [학습곡선](tuning_learning_curves.svg), [요인 효과](factorial_effects.svg), [변화·상호작용 그림](factorial_changes.svg), [완료 검사](completion_checks.json), [실제 명령·환경](execution_manifest.json).

이번 사용자 승인 범위는 기준/A/B/A+B 비교다. 기준2개는 검증된 저장 모델·검증 예측과 p5 최초 종료 기록을 재사용하고 **신규 전체 규모 학습은6회**만 수행한다. 완료 후 결과를 게시하고 멈춘다. 두번째 튜닝·추가 시드·ML 비교·최종 테스트·별도 비용 학습은 실행하지 않는다.

|모델|기준|A|B|A+B|
|---|---|---|---|---|
|GRU|GRU32, Dropout없음|GRU16, 없음|GRU32, 공통Dropout0.2|GRU16, 공통Dropout0.2|
|MLP|첫Dense64, Dropout없음|첫Dense32, 없음|첫Dense64, 공통Dropout0.2|첫Dense32, 공통Dropout0.2|

B는 공통 Dense32 활성화 뒤 p0/p1로 갈라지기 직전 한 곳이다. 공통층 Dense32·각분기Dense16→sigmoid와 층수는 고정한다. GRU내부 dropout/recurrent_dropout은0 그대로다. 실제 학습 모델의 난수 상태를 학습 전 검사에서 소비하지 않도록, 학습 Dropout 동작은 별도 동일 설정 probe로 확인하고 실제 모델은 training=False 경로만 검사한다. 모든 신규 구성은 새초기화·optimizer step0에서 시작한다.

## 실행 노트북

1. [기준 재사용 확인](notebooks/00_baseline_reuse_check.ipynb): 기존 감사·원본 파일 SHA·저장 epoch·입력/고객 순서·저장된 전체검증 예측과 점수를 새 예측 없이 확인한다. PASS 이전 신규 학습을 막는다.
2. [GRU A](notebooks/10_train_gru_A.ipynb), [GRU B](notebooks/11_train_gru_B.ipynb), [GRU A+B](notebooks/12_train_gru_AB.ipynb).
3. [MLP A](notebooks/13_train_mlp_A.ipynb), [MLP B](notebooks/14_train_mlp_B.ipynb), [MLP A+B](notebooks/15_train_mlp_AB.ipynb).
4. [집계·요인 효과·곡선](notebooks/90_results.ipynb), [공유용 SVG 그래프](notebooks/96_shareable_graphs.ipynb), [완료 검사](notebooks/95_completion_checks.ipynb).

학습 노트북은 입력 준비/검사 → 손실 → 모델 정의 → 배치 검사 → 변경구조·Dropout·관측손실 검사 → 패딩 검사 → 설정 → fit → 곡선 → 최고복원/평가 → 로컬저장 → 별도프로세스 재로딩으로 나뉜다. 핵심 코드는 노트북에서 직접 읽을 수 있다. 한 셀에서 모든 모델·시드를 자동 실행하지 않는다. notebooks/는 출력없는 원문, executed/는 실제 셀 출력 사본이다. logs/는 실제 명령·환경·셀 시간이며 실패도 보존한다.

지원 원문은 support/runtime.py(기존 mmap배치·추론·메모리), support/metrics.py(기존 전역순위/동점/효과), support/model_objects.py(직렬화 정의, 노트북에도원문), support/protocol.py(입력/코드동일성)에 있다. support/execute_notebook.py는 실제 Jupyter 커널 실행 도구이며 학습 코드를 숨기는 .py 래퍼가 아니다.

## 공통 조건과 데이터

학습120,023명·검증40,008명, 고객91차원·60시점×65차원 입력을 그대로 재사용한다. 최종 테스트40,008명은 이번 배열·적합·학습·예측·평가에서 제외한다. 원자료·대용량 입력 검사를 반복하거나 전처리를 재적합하지 않는다. 기존 고객 순서, seed42 분할·배치 셔플 정책을 유지한다.

seed42·Adam lr0.001·batch64·최대50epochs·patience5/min_delta0. 매 epoch 전체검증을 training=False로 예측해 p1−p0 내림차순·기존 SHA256 동점 규칙으로 정확히12,002명을 전역 선정한다. 배치 지표 평균이나 처치군별 선정이 아니다. Uplift@30%가 엄격히 개선될 때만 저장하고 동점은 앞 epoch를 유지한다. 관측 조건의 BCE만 학습하고 반대 조건 정답은 만들지 않는다. 검증·패딩·저장/재로딩 검사는 모두 training=False다.

## 시간·손실·해석 범위

기준 시간은 **p5 최초 종료 prefix의 기록상 epoch 누적시간**, 기준 메모리는 **원래p10 전체 실행에서 샘플링한 RSS**로 분리한다. 신규 구성은 이번 fit·epoch 실측과0.2초 샘플링 RSS다. RSS는 프레임워크·mmap·커널을 포함하며 순간 최고점/GPU 메모리가 아니다. 최대2개 학습/재로딩 작업을 병렬로 실행하므로 구성별 시간 합계와 전체 시계 경과시간은 다르다. 동시 부하가 포함된 시간을 단독 속도와 동일하게 해석하지 않는다.

학습 loss는 fit 중 실제 기록(해당되는 경우 Dropout과 갱신 과정을 포함), val_loss는 검증 경로 기록이다. 기존 history에서 최고/종료 epoch의 두 값을 읽는다. manual_val_bce는 같은 epoch 검증 예측으로 당시 별도 계산한 값으로 구분한다. 이를 위해 전체 학습자료를 재평가하지 않는다.

선정군 효과를 %p의 S0, SA, SB, SAB로 두고 반올림 전 값에서 SA−S0, SB−S0, SAB−S0, SAB−SA−SB+S0를 계산한다. 양의 상호작용과 A+B의 기준 대비 향상은 별개다. 이번 결과는 단일시드 탐색이며 개선 없는 결과도 모두 남긴다. 개인별 인과 정답·사업 효과 확정이나 최종 우승 판정으로 표현하지 않는다.

## 경로·게시

실행 루트: `C:/Users/human-09/Documents/ChatGPT/DL/.local/restart_v1_tune1_20261105`.
기존 입력: `C:/Users/human-09/Documents/ChatGPT/DL/.local/restart_v1_full_20261105/inputs`.
기준 원본: `C:/Users/human-09/Documents/ChatGPT/DL/.local/restart_v1_full_20261105/runs/observation/{mlp,gru}`.
기준 감사: `C:/Users/human-09/Documents/ChatGPT/DL/.local/restart_v1_seed42_20261105/reuse`.
새 결과: `runs/tune1_seed42/{mlp,gru}/{A,B,AB}/seed_42`의 best.keras·history.json·summary.json·fit_measurements.json·learning_curves.png·validation_predictions.npz·fresh_reload_verification.json·protocol.json.

원격 최신 main `ffce1f3f650f4384f785c8b89570408c34a9e802`의 AGENTS와 누적 보고서를 읽었다. 원격은 아직 기본 비교 완료 전의 문서 상태이므로 실행·재사용 판단은 로컬 원본과 감사 기록에 근거한다. 게시할 때 최신 원격 변경을 다시 읽어 보존하고, 기본7모델×1회와 이번 튜닝을 별도 절로 누적한다. 계획7×3회와 실제1회를 구분한다. 원본 고객·입력 배열·모델·고객별 예측은 로컬에만 보존한다.

공유 경로 `incrementalvalue/baseline_v1/tuning1_20261105`는 위 실제 Windows `.local/restart_v1_tune1_20261105` 폴더에 대응한다. 기본 비교 공유 경로 `seed42_baseline_20261105`는 형제 `.local/restart_v1_seed42_20261105`, 기존 `full_dev_20261105`는 `.local/restart_v1_full_20261105`에 대응한다. 로그·실행 원문 해시를 보존하므로 저장소 경로에서 바로 실행하는 것으로 가정하지 않는다. 재현 시 이 폴더 배치와 기록된 Python 환경을 만들고 같은 입력/분할 SHA 검사부터 통과해야 한다. 비공유 jupyter kernelspec은 해당 가상환경으로 `python -m ipykernel install --prefix <runroot>/jupyter --name incrementalvalue-comparison`을 별도로 등록한다. 전처리 보조 원문 절대 경로는 `C:/Users/human-09/Documents/ChatGPT/DL/.local/restart_v1_full_20261105/support/preprocessing.py`다.

원격 승인 요청을 줄이기 위해 텍스트·SVG는 한 번의 Git tree 생성으로 묶고 하나의 커밋·브랜치 갱신으로 게시한다. 이미 생성한 동일 Git blob SHA는 재사용한다. PNG와 세부 로그는 로컬에 보존하고, 원격에는 SVG 집계 그래프와 실제 명령·환경을 모은 execution_manifest.json을 제공한다. SVG는 기존 집계 기록만 다시 그린 것으로 추가 학습·추론·손실 재평가를 하지 않는다.
