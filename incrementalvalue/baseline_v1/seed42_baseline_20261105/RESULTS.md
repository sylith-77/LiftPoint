# 7개 모델 · seed42 기본 비교 결과

전체 개발 입력의 학습120,023명·검증40,008명, batch64·최대50epochs·patience5·min_delta0이다. 최종 테스트는 사용하지 않았다.
읽은 원격 기준 커밋: `ffce1f3f650f4384f785c8b89570408c34a9e802`.

MLP·GRU가 재사용된 경우 p10 관찰 기록에서 p5 최초 종료 시점을 재생하고 해당 시점의 최고 저장 모델을 감사한 결과다. 새 p5 학습으로 표시하지 않는다.

|모델|결과 출처|최고/종료 epoch|50 상한 도달|선정군 효과(%p)|전체 효과(%p)|선정 이득(%p)|유효 epoch 누적 분|원본 fit 분|RSS GiB|
|---|---|---:|---|---:|---:|---:|---:|---:|---:|
|mlp|p10 기록의 p5 감사 재생|3/8|False|6.3555|3.3239|3.0315|0.92|1.43|0.498|
|simplernn|새 p5 학습|6/11|False|6.4050|3.3239|3.0811|8.60|8.60|0.549|
|lstm|새 p5 학습|5/10|False|5.9855|3.3239|2.6616|15.63|15.63|0.561|
|gru|p10 기록의 p5 감사 재생|5/10|False|6.4695|3.3239|3.1456|15.20|26.47|0.563|
|bilstm|새 p5 학습|6/11|False|5.9798|3.3239|2.6559|29.62|29.63|0.600|
|cnn1d|새 p5 학습|5/10|False|5.6529|3.3239|2.3290|3.89|3.90|0.542|
|tcn|새 p5 학습|6/11|False|6.0597|3.3239|2.7358|9.54|9.54|0.588|

재생 결과의 원본 fit·RSS는 원래 p10 전체 실행 측정이다. p5 시점의 새 fit 실측 또는 해당 prefix만의 peak로 해석하지 않는다.
선정군 효과는 실제 발송군−미발송군 구매율 차이, 전체 효과는 검증 전체의 구매율 차이, 선정 이득은 두 효과의 차이다. 한 시드의 최고 검증점으로 우승·탈락을 정하지 않는다.

## 학습곡선

![학습곡선](seed42_learning_curves.svg)

![효과 비교](seed42_effect_comparison.svg)

학습 BCE가 내려가면서 검증 BCE가 오르는 구간은 과적합 징후다. 손실 최저 epoch와 선정군 효과 최고 epoch는 다를 수 있다. 아래 실제 변화량은 우열 확정이 아닌 이번 궤적의 관측이다.

- mlp: 학습 BCE 0.54818→0.53682, 검증 BCE 0.54690→0.54489; 선정군 효과 5.7687→5.6981%p(끝 값, 최고점과 구분).
- simplernn: 학습 BCE 0.55025→0.53130, 검증 BCE 0.54717→0.54762; 선정군 효과 5.1317→4.8222%p(끝 값, 최고점과 구분).
- lstm: 학습 BCE 0.54840→0.52974, 검증 BCE 0.54581→0.54848; 선정군 효과 4.9920→5.5336%p(끝 값, 최고점과 구분).
- gru: 학습 BCE 0.54943→0.53134, 검증 BCE 0.54629→0.54680; 선정군 효과 4.5094→5.8254%p(끝 값, 최고점과 구분).
- bilstm: 학습 BCE 0.54836→0.52254, 검증 BCE 0.54570→0.55036; 선정군 효과 5.4789→4.6886%p(끝 값, 최고점과 구분).
- cnn1d: 학습 BCE 0.55106→0.53386, 검증 BCE 0.54711→0.54610; 선정군 효과 4.8596→5.5659%p(끝 값, 최고점과 구분).
- tcn: 학습 BCE 0.55118→0.52828, 검증 BCE 0.54740→0.54782; 선정군 효과 5.9267→5.4678%p(끝 값, 최고점과 구분).

## 산출물과 실행 경로

- 성적표: `C:\Users\human-09\Documents\ChatGPT\DL\.local\restart_v1_seed42_20261105\seed42_scorecard.csv`
- epoch 기록: `C:\Users\human-09\Documents\ChatGPT\DL\.local\restart_v1_seed42_20261105\seed42_epoch_history.csv`
- JSON·입력 SHA·근거 파일: `C:\Users\human-09\Documents\ChatGPT\DL\.local\restart_v1_seed42_20261105\seed42_results.json`
- 실제 셀 출력: `C:\Users\human-09\Documents\ChatGPT\DL\.local\restart_v1_seed42_20261105\executed`
- 실제 명령·환경·셀 시간: `C:\Users\human-09\Documents\ChatGPT\DL\.local\restart_v1_seed42_20261105\logs`
- 기존 입력: `C:\Users\human-09\Documents\ChatGPT\DL\.local\restart_v1_full_20261105\inputs`

- mlp: 모델 `C:\Users\human-09\Documents\ChatGPT\DL\.local\restart_v1_full_20261105\runs\observation\mlp\best.keras`, 기록 `C:\Users\human-09\Documents\ChatGPT\DL\.local\restart_v1_full_20261105\runs\observation\mlp\history.json`
- simplernn: 모델 `C:\Users\human-09\Documents\ChatGPT\DL\.local\restart_v1_seed42_20261105\runs\baseline7_seed42_p5\comparison\simplernn\seed_42\best.keras`, 기록 `C:\Users\human-09\Documents\ChatGPT\DL\.local\restart_v1_seed42_20261105\runs\baseline7_seed42_p5\comparison\simplernn\seed_42\history.json`
- lstm: 모델 `C:\Users\human-09\Documents\ChatGPT\DL\.local\restart_v1_seed42_20261105\runs\baseline7_seed42_p5\comparison\lstm\seed_42\best.keras`, 기록 `C:\Users\human-09\Documents\ChatGPT\DL\.local\restart_v1_seed42_20261105\runs\baseline7_seed42_p5\comparison\lstm\seed_42\history.json`
- gru: 모델 `C:\Users\human-09\Documents\ChatGPT\DL\.local\restart_v1_full_20261105\runs\observation\gru\best.keras`, 기록 `C:\Users\human-09\Documents\ChatGPT\DL\.local\restart_v1_full_20261105\runs\observation\gru\history.json`
- bilstm: 모델 `C:\Users\human-09\Documents\ChatGPT\DL\.local\restart_v1_seed42_20261105\runs\baseline7_seed42_p5\comparison\bilstm\seed_42\best.keras`, 기록 `C:\Users\human-09\Documents\ChatGPT\DL\.local\restart_v1_seed42_20261105\runs\baseline7_seed42_p5\comparison\bilstm\seed_42\history.json`
- cnn1d: 모델 `C:\Users\human-09\Documents\ChatGPT\DL\.local\restart_v1_seed42_20261105\runs\baseline7_seed42_p5\comparison\cnn1d\seed_42\best.keras`, 기록 `C:\Users\human-09\Documents\ChatGPT\DL\.local\restart_v1_seed42_20261105\runs\baseline7_seed42_p5\comparison\cnn1d\seed_42\history.json`
- tcn: 모델 `C:\Users\human-09\Documents\ChatGPT\DL\.local\restart_v1_seed42_20261105\runs\baseline7_seed42_p5\comparison\tcn\seed_42\best.keras`, 기록 `C:\Users\human-09\Documents\ChatGPT\DL\.local\restart_v1_seed42_20261105\runs\baseline7_seed42_p5\comparison\tcn\seed_42\history.json`

추가 시드2026·3407, 튜닝, ML 비교, 최종 테스트는 실행하지 않았다. 기본 결과를 검토한 뒤 다음 작업을 정한다.

## 이번 작업 실제 경과와 계산 비용

결과·곡선 완료: 2026-11-05T20:12:27.846610+09:00. 요청 이후 약47.78분. 새5종 fit 합계는67.29분이며 두 작업이 겹치는 구간이 있어 실제 시계 경과 시간과 다릅니다. 원본 MLP·GRU p10 fit은 새 학습 비용에 포함하지 않습니다.

각 새 학습의 시간에는 동시 작업 부하가 포함됩니다. 단독 실행 속도 비교로 해석하지 않습니다. RSS는0.2초 샘플링값이며 순간 최고점/GPU 메모리가 아닙니다.

일부 복사 템플릿의 오래된 설명 문구와 실제 실행 범위의 구분은 source/METADATA_NOTES.md에 기록했습니다. 실제 실행은 seed42만이며 추가 시드·비용 전용 학습이 없습니다.
