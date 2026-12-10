# GRU·MLP 첫 튜닝 결과

seed42·Adam0.001·batch64·최대50·patience5·min_delta0, 학습120,023명·검증40,008명이다. 최종 테스트는 입력·예측·평가에서 제외했다.
원격 기준 읽은 커밋: `ffce1f3f650f4384f785c8b89570408c34a9e802`. 로컬 기본 비교와 원본 감사 기록으로 기준 재사용을 확인했다.

기준2개는 원래p10 학습 기록의 첫p5 종료를 감사 재생했다. 새 학습은 A·B·A+B 각모델3개씩 총6개이며 기준 추가 학습·비용 전용 학습은 없다.
A는 GRU32→16/MLP 첫Dense64→32, B는 공통Dense32 뒤·두 출력 분기 직전 Dropout0.2 한 곳이다. GRU 내부 dropout/recurrent_dropout, 공통/분기 유닛과 층 수는 유지했다.

## 성적표

|모델|구성|선정군 효과(%p)|선정 이득(%p)|기준 대비(%p)|최고/종료 epoch|50상한|
|---|---|---:|---:|---:|---:|---|
|gru|기준|6.4695|3.1456|+0.0000|5/10|False|
|gru|A|6.6402|3.3163|+0.1707|12/17|False|
|gru|B|5.9050|2.5810|-0.5645|5/10|False|
|gru|A+B|6.1237|2.7998|-0.3458|3/8|False|
|mlp|기준|6.3555|3.0315|+0.0000|3/8|False|
|mlp|A|6.2137|2.8898|-0.1418|8/13|False|
|mlp|B|6.7743|3.4504|+0.4188|1/6|False|
|mlp|A+B|6.1789|2.8549|-0.1766|11/16|False|

전체 검증 효과는 공통 3.3239%p다. 선정 이득은 선정군 효과−전체 효과다. 실제 발송군/미발송군 구매율 차이를 사용하며 개인의 반대 조건 정답을 만들지 않았다.

## 기록된 BCE

|모델|구성|최고epoch 학습/검증 BCE|종료epoch 학습/검증 BCE|최고epoch 당시 수동 검증BCE|종료epoch 당시 수동 검증BCE|
|---|---|---|---|---:|---:|
|gru|기준|0.537098 / 0.543266|0.531338 / 0.546797|0.543267|0.546797|
|gru|A|0.531821 / 0.545973|0.527692 / 0.550637|0.545973|0.550638|
|gru|B|0.539303 / 0.543206|0.534367 / 0.545373|0.543206|0.545373|
|gru|A+B|0.541797 / 0.544149|0.537687 / 0.544893|0.544149|0.544893|
|mlp|기준|0.540342 / 0.546131|0.536821 / 0.544885|0.546131|0.544885|
|mlp|A|0.537226 / 0.545009|0.534597 / 0.545614|0.545009|0.545614|
|mlp|B|0.551772 / 0.548448|0.540180 / 0.544301|0.548448|0.544302|
|mlp|A+B|0.537770 / 0.544078|0.536491 / 0.546637|0.544078|0.546637|

loss/val_loss는 당시fit의 학습/검증 기록이다. B/AB 학습 BCE는 Dropout이 활성화된 손실이다. 수동 검증BCE는 당시epoch 전체 검증 예측으로 대조한 값이며 이번 집계에서 추가 평가하지 않았다. 전체 학습자료의 사후 추론 손실은 계산하지 않았다.

## 변경 효과와 상호작용

아래는 반올림 전 S0·SA·SB·SAB(%p)로 계산했다. 한 모델 안에서만 계산한 단일시드 탐색 차이다.

|모델|A−기준(%p)|B−기준(%p)|A+B−기준(%p)|상호작용(%p)|상호작용 양수|A+B가 기준 향상|
|---|---:|---:|---:|---:|---|---|
|gru|+0.1707|-0.5645|-0.3458|+0.0481|True|False|
|mlp|-0.1418|+0.4188|-0.1766|-0.4537|False|False|

상호작용=SAB−SA−SB+S0이다. 양수는 두 변경의 조합이 단순 가산 기대보다 높다는 뜻이며, A+B가 기준보다 좋다는 뜻과 다르다. 하락한 결과도 그대로 보존한다. 한 시드 결과로 일반적인 요인 효과·우승 모델을 확정하지 않는다.

## 시간·메모리

|모델|구성|시간(분)|시간 측정 방식|RSS GiB|메모리 측정 범위|
|---|---|---:|---|---:|---|
|gru|기준|15.20|p5 최초 종료 구간의 기록상 epoch 누적시간|0.563|원래 p10 전체 실행 측정값|
|gru|A|23.61|이번 실행 fit 실제 경과시간|0.566|이번 fit 중0.2초 샘플링 최고 커널RSS|
|gru|B|16.68|이번 실행 fit 실제 경과시간|0.565|이번 fit 중0.2초 샘플링 최고 커널RSS|
|gru|A+B|9.77|이번 실행 fit 실제 경과시간|0.566|이번 fit 중0.2초 샘플링 최고 커널RSS|
|mlp|기준|0.92|p5 최초 종료 구간의 기록상 epoch 누적시간|0.498|원래 p10 전체 실행 측정값|
|mlp|A|1.33|이번 실행 fit 실제 경과시간|0.503|이번 fit 중0.2초 샘플링 최고 커널RSS|
|mlp|B|0.67|이번 실행 fit 실제 경과시간|0.503|이번 fit 중0.2초 샘플링 최고 커널RSS|
|mlp|A+B|1.52|이번 실행 fit 실제 경과시간|0.503|이번 fit 중0.2초 샘플링 최고 커널RSS|

결과·곡선 완료 2026-11-05T21:12:48.658108+09:00. 전체 경과 41.54분, 신규6개 fit 합계 53.59분이다. 병렬 실행 시간이 겹치므로 합계와 실제 경과가 다르다. 기준 원래 학습 비용은 이번 신규 합계에서 제외했다.
신규 시간에는 동시 작업 부하가 포함된다. 이전 단독 실행 속도와 동일하게 해석하지 않는다. RSS는mmap/프레임워크를 포함한 샘플링값이며 순간 peak/GPU 메모리가 아니다.

## 그림과 실행 근거

![학습곡선](tuning_learning_curves.svg)

![요인별 효과](factorial_effects.svg)

![변화와 상호작용](factorial_changes.svg)

학습곡선의 기준은 p5 최초 종료까지만 표시한다. 실선의 끝 epoch와 저장된 최고 epoch는 다르며 점선이 최고 epoch다. 손실 감소와 선정군 효과 개선이 항상 일치하지 않는다.

- 상세 성적표: `C:\Users\human-09\Documents\ChatGPT\DL\.local\restart_v1_tune1_20261105\tuning_scorecard.csv`
- 반올림 전 요인 효과: `C:\Users\human-09\Documents\ChatGPT\DL\.local\restart_v1_tune1_20261105\interactions.csv`
- 전체 기록/입력SHA/실행근거: `C:\Users\human-09\Documents\ChatGPT\DL\.local\restart_v1_tune1_20261105\tuning_results.json`
- 실제 셀 출력/명령·환경·메모리 로그: `C:\Users\human-09\Documents\ChatGPT\DL\.local\restart_v1_tune1_20261105\executed`, `C:\Users\human-09\Documents\ChatGPT\DL\.local\restart_v1_tune1_20261105\logs`
- 입력: `C:\Users\human-09\Documents\ChatGPT\DL\.local\restart_v1_full_20261105\inputs`

- gru/baseline: 모델 `C:\Users\human-09\Documents\ChatGPT\DL\.local\restart_v1_full_20261105\runs\observation\gru\best.keras`, 고객별 예측 `C:\Users\human-09\Documents\ChatGPT\DL\.local\restart_v1_full_20261105\runs\observation\gru\validation_predictions.npz`, history `C:\Users\human-09\Documents\ChatGPT\DL\.local\restart_v1_full_20261105\runs\observation\gru\history.json`
- gru/A: 모델 `C:\Users\human-09\Documents\ChatGPT\DL\.local\restart_v1_tune1_20261105\runs\tune1_seed42\gru\A\seed_42\best.keras`, 고객별 예측 `C:\Users\human-09\Documents\ChatGPT\DL\.local\restart_v1_tune1_20261105\runs\tune1_seed42\gru\A\seed_42\validation_predictions.npz`, history `C:\Users\human-09\Documents\ChatGPT\DL\.local\restart_v1_tune1_20261105\runs\tune1_seed42\gru\A\seed_42\history.json`
- gru/B: 모델 `C:\Users\human-09\Documents\ChatGPT\DL\.local\restart_v1_tune1_20261105\runs\tune1_seed42\gru\B\seed_42\best.keras`, 고객별 예측 `C:\Users\human-09\Documents\ChatGPT\DL\.local\restart_v1_tune1_20261105\runs\tune1_seed42\gru\B\seed_42\validation_predictions.npz`, history `C:\Users\human-09\Documents\ChatGPT\DL\.local\restart_v1_tune1_20261105\runs\tune1_seed42\gru\B\seed_42\history.json`
- gru/AB: 모델 `C:\Users\human-09\Documents\ChatGPT\DL\.local\restart_v1_tune1_20261105\runs\tune1_seed42\gru\AB\seed_42\best.keras`, 고객별 예측 `C:\Users\human-09\Documents\ChatGPT\DL\.local\restart_v1_tune1_20261105\runs\tune1_seed42\gru\AB\seed_42\validation_predictions.npz`, history `C:\Users\human-09\Documents\ChatGPT\DL\.local\restart_v1_tune1_20261105\runs\tune1_seed42\gru\AB\seed_42\history.json`
- mlp/baseline: 모델 `C:\Users\human-09\Documents\ChatGPT\DL\.local\restart_v1_full_20261105\runs\observation\mlp\best.keras`, 고객별 예측 `C:\Users\human-09\Documents\ChatGPT\DL\.local\restart_v1_full_20261105\runs\observation\mlp\validation_predictions.npz`, history `C:\Users\human-09\Documents\ChatGPT\DL\.local\restart_v1_full_20261105\runs\observation\mlp\history.json`
- mlp/A: 모델 `C:\Users\human-09\Documents\ChatGPT\DL\.local\restart_v1_tune1_20261105\runs\tune1_seed42\mlp\A\seed_42\best.keras`, 고객별 예측 `C:\Users\human-09\Documents\ChatGPT\DL\.local\restart_v1_tune1_20261105\runs\tune1_seed42\mlp\A\seed_42\validation_predictions.npz`, history `C:\Users\human-09\Documents\ChatGPT\DL\.local\restart_v1_tune1_20261105\runs\tune1_seed42\mlp\A\seed_42\history.json`
- mlp/B: 모델 `C:\Users\human-09\Documents\ChatGPT\DL\.local\restart_v1_tune1_20261105\runs\tune1_seed42\mlp\B\seed_42\best.keras`, 고객별 예측 `C:\Users\human-09\Documents\ChatGPT\DL\.local\restart_v1_tune1_20261105\runs\tune1_seed42\mlp\B\seed_42\validation_predictions.npz`, history `C:\Users\human-09\Documents\ChatGPT\DL\.local\restart_v1_tune1_20261105\runs\tune1_seed42\mlp\B\seed_42\history.json`
- mlp/AB: 모델 `C:\Users\human-09\Documents\ChatGPT\DL\.local\restart_v1_tune1_20261105\runs\tune1_seed42\mlp\AB\seed_42\best.keras`, 고객별 예측 `C:\Users\human-09\Documents\ChatGPT\DL\.local\restart_v1_tune1_20261105\runs\tune1_seed42\mlp\AB\seed_42\validation_predictions.npz`, history `C:\Users\human-09\Documents\ChatGPT\DL\.local\restart_v1_tune1_20261105\runs\tune1_seed42\mlp\AB\seed_42\history.json`

모델 바이너리·원본 고객·입력 배열·고객별 예측은 로컬 보존한다. GitHub에는 재현 노트북·코드·설정·곡선·집계·감사만 게시한다.

첫 튜닝 결과를 정리한 뒤 멈춘다. 두 번째 튜닝·추가 시드·ML 비교·최종 테스트는 실행하지 않았다.
