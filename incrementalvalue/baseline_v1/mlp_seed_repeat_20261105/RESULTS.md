# MLP 추가 시드 반복 확인

이번 작업은 두 번째 튜닝이 아니다. 첫Dense64를 고정하고 공통Dense32 뒤·출력분기 직전 Dropout 없음/0.2 한 곳만 비교했다.
Adam0.001·batch64·최대50epochs·patience5·min_delta0, 전체 검증40,008명에서 기존 동점 규칙으로 정확히12,002명을 전역 선정했다.
seed42 두 결과는 후보 선택에 사용한 탐색 결과로 감사 재사용했고 새학습은2026/3407×기준형/B 네 유효 조합이다.

## 주 확인: 새 두 시드

|시드|기준형 효과(%p)|B 효과(%p)|B−기준형(%p)|
|---|---|---|---|
|2026|6.6824|6.8243|+0.1419|
|3407|7.1914|6.4949|-0.6965|

새 두 시드 평균 차이: **-0.2773%p**. 새 시드에서 개선 방향이 일관되지 않았다.
반올림 전 효과로 차이를 계산했고 가장 좋은 시드만 골라 대표 성과로 쓰지 않았다.

## 보조 요약: 탐색 seed42 포함3회

|구성|효과 평균(%p)|효과 표본std(ddof=1)|선정 이득 평균(%p)|선정 이득 표본std|
|---|---|---|---|---|
|baseline|6.7431|0.4213|3.4192|0.4213|
|B|6.6979|0.1775|3.3739|0.1775|

seed42는 탐색 결과이며 독립적인 확인3회라고 해석하지 않는다. 새 두 시드와3회 전체 요약을 분리한다.

## 구성별 기록

|seed|구성|구분|선정군 효과(%p)|전체 고객 효과(%p)|선정 이득(%p)|최고/종료epoch|50상한|
|---|---|---|---|---|---|---|---|
|42|baseline|exploratory_selected_on_seed42|6.3555|3.3239|3.0315|3/8|False|
|42|B|exploratory_selected_on_seed42|6.7743|3.3239|3.4504|1/6|False|
|2026|baseline|new_confirmation_seed|6.6824|3.3239|3.3585|8/13|False|
|2026|B|new_confirmation_seed|6.8243|3.3239|3.5004|10/15|False|
|3407|baseline|new_confirmation_seed|7.1914|3.3239|3.8675|1/6|False|
|3407|B|new_confirmation_seed|6.4949|3.3239|3.1710|1/6|False|

## 기록된 BCE

|seed|구성|선택epoch 학습/검증BCE|종료epoch 학습/검증BCE|선택epoch 당시수동valBCE|종료epoch 당시수동valBCE|
|---|---|---|---|---|---|
|42|baseline|0.540342 / 0.546131|0.536821 / 0.544885|0.546131|0.544885|
|42|B|0.551772 / 0.548448|0.540180 / 0.544301|0.548448|0.544302|
|2026|baseline|0.536312 / 0.545129|0.532741 / 0.545747|0.545129|0.545748|
|2026|B|0.538039 / 0.544900|0.535427 / 0.544887|0.544900|0.544887|
|3407|baseline|0.548554 / 0.547836|0.537689 / 0.547516|0.547837|0.547516|
|3407|B|0.552390 / 0.547828|0.540061 / 0.548633|0.547829|0.548633|

B 학습BCE는 Dropout이 활성화된 학습 과정의 기록이며 검증BCE는 Dropout이 비활성화된 경로다. loss/val_loss와 당시 callback의 manual_val_bce를 구분했다. 보고서 작성을 위한 추가 학습·예측·전체 학습자료 손실 재평가는 없다.

## 비용과 실제 시도

|seed|구성|시간분|시간범위|RSS GiB|메모리범위|
|---|---|---|---|---|---|
|42|baseline|0.922|p5 first-stop prefix: recorded epoch sum|0.498|original full p10 fit, not p5 prefix peak|
|42|B|0.668|original seed42 B fit wall|0.503|original seed42 B full fit|
|2026|baseline|2.059|this execution fit wall|0.512|this execution fit sampled kernel RSS|
|2026|B|2.318|this execution fit wall|0.512|this execution fit sampled kernel RSS|
|3407|baseline|0.756|this execution fit wall|0.507|this execution fit sampled kernel RSS|
|3407|B|0.731|this execution fit wall|0.507|this execution fit sampled kernel RSS|

신규 실행의 커널 준비·구조검사·학습·곡선·저장·별도프로세스 재로딩까지 포함한 시간은 다음과 같다. fit 시간과 구분하며 병렬 부하가 포함된다.

|seed|구성|유효 노트북 벽시계분|별도 재로딩 셀분|
|---|---|---|---|
|2026|baseline|5.155|2.712|
|2026|B|5.437|2.776|
|3407|baseline|3.220|2.066|
|3407|B|3.011|1.993|

신규 학습 실제 시도4건·유효 완료4건·seed42 재사용2건이다. 실패·제외가 있으면 attempts와원래로그에 보존한다. 정상 완료 저점수는 재시도 이유가 아니다.
seed42 재사용 사전감사는2번 시도했고 그중 실패1건이다. 이는 파일검사 오류/수정 기록이며 학습시도에는 포함하지 않는다. 실패 원인과 수정은 원래 로그·실행 노트북에 보존했다.
결과 집계까지 실제 경과16.44분, 신규fit 합계5.86분이다. 병렬 시간이 겹치므로 서로 다르다. RSS는0.2초 샘플링이며 순간peak/GPU 메모리가 아니다.
유효 신규 노트북 벽시계 합계는16.82분이다. 이 합계도 병렬시간을 중복 포함한다. 별도 재로딩 셀시간은 학습 fit시간에 포함되지 않는다. 감사 실패·결과 집계/검사 노트북 비용은 execution_cost_ledger.json에서 별도로 확인한다.

## 같은 시드의 학습 순서

|시드|공통 확인epoch수|기준형 전체epoch|B 전체epoch|판정|
|---|---|---|---|---|
|2026|13|13|15|passed|
|3407|6|6|6|passed|

실제 epoch 시작 시점에 캡처한 인덱스/고객 순서 SHA를 공통epoch마다 비교했다. 순서를 맞추려고 로더·초기화 규칙을 바꾸지 않았다. 자세한 해시는 order_pair_checks.json에 있다.

## 그림

![새 시드 짝지은 효과](paired_seed_differences.svg)

![학습곡선](seed_repeat_learning_curves.svg)

## 해석과 범위

이 비교는 초기화·학습 순서와 Dropout 난수에 대한 반복 확인이다. 같은 검증 고객을 사용하므로 새로운 고객에서의 일반화 검증이 아니다. 3회 표준편차가 고객 표본 불확실성이나 통계적 유의성을 증명하지 않는다.
MLP의7개 모델 대비 우승이나 GRU A의 탈락으로 표현하지 않는다. 추가 시드·GRU 반복·두 번째 튜닝·ML 비교·앙상블·최종 테스트는 실행하지 않았다.

## 파일과 로컬 보존

읽은 원격 커밋: `4d665c3384ffb41fdd917de233742433bb3702af`.
- 실행루트: `C:\Users\human-09\Documents\ChatGPT\DL\.local\restart_v1_mlp_seedcheck_20261105`
- 입력: `C:\Users\human-09\Documents\ChatGPT\DL\.local\restart_v1_full_20261105\inputs`
- 상세성적표 all_runs_scorecard.csv, 새/탐색 시드별차이 paired_results.csv, 보조요약 seed_summary.csv, 전체JSON seed_repeat_results.json, 순서근거 order_pair_checks.json.
- notebooks/는 미실행 원문, executed/는 실제 셀 출력, logs/는 실제 명령·환경·셀 시간이다. 원본 고객·입력 배열·모델·고객별 예측은 로컬에만 보관한다.
- 42/baseline: `C:\Users\human-09\Documents\ChatGPT\DL\.local\restart_v1_full_20261105\runs\observation\mlp` (모델best.keras·history·summary·validation_predictions.npz·재로딩 근거)
- 42/B: `C:\Users\human-09\Documents\ChatGPT\DL\.local\restart_v1_tune1_20261105\runs\tune1_seed42\mlp\B\seed_42` (모델best.keras·history·summary·validation_predictions.npz·재로딩 근거)
- 2026/baseline: `C:\Users\human-09\Documents\ChatGPT\DL\.local\restart_v1_mlp_seedcheck_20261105\runs\mlp_seed_repeat\baseline\seed_2026\attempt_001` (모델best.keras·history·summary·validation_predictions.npz·재로딩 근거)
- 2026/B: `C:\Users\human-09\Documents\ChatGPT\DL\.local\restart_v1_mlp_seedcheck_20261105\runs\mlp_seed_repeat\B\seed_2026\attempt_001` (모델best.keras·history·summary·validation_predictions.npz·재로딩 근거)
- 3407/baseline: `C:\Users\human-09\Documents\ChatGPT\DL\.local\restart_v1_mlp_seedcheck_20261105\runs\mlp_seed_repeat\baseline\seed_3407\attempt_001` (모델best.keras·history·summary·validation_predictions.npz·재로딩 근거)
- 3407/B: `C:\Users\human-09\Documents\ChatGPT\DL\.local\restart_v1_mlp_seedcheck_20261105\runs\mlp_seed_repeat\B\seed_3407\attempt_001` (모델best.keras·history·summary·validation_predictions.npz·재로딩 근거)
