# Incremental Value 최종 결과

상태: **completed**. 작업 시작 `2026-11-05T22:25:04+09:00`, 신규 DL·ML 및 모든 재시도 공통 마감 `2026-11-06T04:25:04+09:00`.
원격 기준 `885ab6a380023289076f2012346f93e6b52658e1`. 핵심 코드는 단계별 Notebook에 있고 실제 실행은 executed/, 원문은 notebooks/로 분리한다.

## 문제와 데이터

같은 수의 고객에게 SMS를 보낼 때 추가 구매 효과가 큰 고객을 고르는 프로젝트다. 제공된 target을 쓰며 쿠폰 효과·발송일·결과 관찰기간을 임의로 만들지 않는다. 학습120023명·검증40008명·보관 테스트40008명의 기존 분할과 학습 고객 적합 전처리를 유지했다. 전체 EDA에 테스트가 포함된 이력은 있으나 모델 선택용 테스트 성능은 이번 freeze 전 사용하지 않았다.

## 7종 탐색 → 첫 튜닝 → MLP 반복 확인

기본7종은 seed42 한 번의 비교였다. 전부3회 비교한 것이 아니다. GRU·MLP의 첫2×2 튜닝은 기준2개 감사 재사용+신규6건이었다. GRU A는 단일seed42에서+0.1707%p, MLP B는+0.4188%p였으나 MLP B 새2026/3407 차이는+0.1419/−0.6965%p, 평균−0.2773%p로 개선 방향이 일관되지 않았다. 이번은 추가 튜닝이 아니라 승인한 DL 결선과 제한 ML 및 고정 테스트다.

## DL 결선과 대표 선정

세 시드42·2026·3407의 반올림 전 평균 선정 이득이 가장 높은 구성을 정한다. 완전 동점은 표본std(ddof1)·파라미터·구성ID 순이다. 정상 저점수도 포함하고 기술적 검사 실패/미완료만 제외한다.

|구성|유효시드수|평균효과(%p)|평균선정이득(%p)|선정이득표본std|파라미터|
|---|---|---|---|---|---|
|mlp_baseline|3|6.7431|3.4192|0.4213|9058|
|mlp_B|3|6.6979|3.3739|0.1775|9058|
|gru_A|3|6.4776|3.1537|0.1829|7602|
|simple_rnn|3|6.1322|2.8082|0.3141|7266|

|구성|seed|재사용/신규|효과(%p)|선정이득(%p)|최고/종료|최고 학습/검증BCE|종료 학습/검증BCE|시간분/RSS GiB|
|---|---|---|---|---|---|---|---|---|
|mlp_baseline|42|audited_reuse|6.3555|3.0315|3/8|0.540342/0.546131|0.536821/0.544885|0.92/0.498|
|mlp_B|42|audited_reuse|6.7743|3.4504|1/6|0.551772/0.548448|0.540180/0.544301|0.67/0.503|
|gru_A|42|audited_reuse|6.6402|3.3163|12/17|0.531821/0.545973|0.527692/0.550637|23.61/0.566|
|simple_rnn|42|audited_reuse|6.4050|3.0811|6/11|0.536641/0.545379|0.531300/0.547625|8.60/0.549|
|mlp_baseline|2026|audited_reuse|6.6824|3.3585|8/13|0.536312/0.545129|0.532741/0.545747|2.06/0.512|
|mlp_B|2026|audited_reuse|6.8243|3.5004|10/15|0.538039/0.544900|0.535427/0.544887|2.32/0.512|
|mlp_baseline|3407|audited_reuse|7.1914|3.8675|1/6|0.548554/0.547836|0.537689/0.547516|0.76/0.507|
|mlp_B|3407|audited_reuse|6.4949|3.1710|1/6|0.552390/0.547828|0.540061/0.548633|0.73/0.507|
|gru_A|2026|new_DL_finalist|6.2795|2.9556|10/15|0.533365/0.544322|0.528934/0.546611|18.44/0.570|
|gru_A|3407|new_DL_finalist|6.5131|3.1892|6/11|0.537059/0.545419|0.532245/0.547480|13.94/0.565|
|simple_rnn|2026|new_DL_finalist|5.7887|2.4648|5/10|0.537936/0.547498|0.532012/0.547582|7.44/0.550|
|simple_rnn|3407|new_DL_finalist|6.2027|2.8788|3/8|0.540375/0.544828|0.534071/0.545719|5.77/0.553|

DL 작업 대표: **mlp_baseline**. 검증은3시드 평균이며 실제 최종 평가는 사전 고정seed42 최고 파일이다. 통계적 보편 우위나7종 전부3회 수행을 뜻하지 않는다. B 학습 BCE는 Dropout 활성, 검증 BCE는 비활성의 history 기록이며 사후 전체 학습자료 재평가를 하지 않았다.

## 제한 ML 비교

LogisticRegression C1/0.1 및 HistGradientBoosting leaf15/31만 비교했다. 각 설정의 p0/p1은 실제 미발송/발송 학습 고객에서 따로 학습한 T-learner다. 관측하지 않은 반대 조건 정답은 만들지 않았다. DL의3시드 평균과 ML의 고정random_state42 한 번을 구분한다.

|구성|유효|효과(%p)|선정이득(%p)|관측BCE|fit초|RSS GiB|제외사유|
|---|---|---|---|---|---|---|---|
|lr_C1|True|5.5471|2.2232|0.552292|3.78|0.330|없음|
|lr_C01|True|5.6504|2.3264|0.552271|2.39|0.331|없음|
|hgb_L15|True|4.6934|1.3695|0.543641|12.81|0.342|없음|
|hgb_L31|True|5.4658|2.1418|0.544154|15.92|0.348|없음|

ML 작업 대표: **lr_C01**. 검증 선정 이득 최고, 완전 동점이면 사전 지정 계열/설정 순서로 결정했다.

## 고정 대표 최종 테스트와 불확실성

freeze_manifest.json에 대표 파일/SHA·전처리·피처/분할·선정/동점·코드·부트스트랩 규칙을 저장했다. 테스트 변환/평가 완료 여부는 다음 상태와 표를 따른다. 학습+검증 합산 재학습·전처리 재적합·최고 시드 고르기·앙상블은 없다.

|대표|구성|선정군효과(%p)|테스트전체효과(%p)|선정이득(%p)|관측BCE|추론초|
|---|---|---|---|---|---|---|
|DL|mlp_baseline|5.2803|3.3239|1.9564|0.542673|0.386|
|ML|lr_C01|4.8303|3.3239|1.5064|0.548940|0.090|

주 비교값 DL선정이득−ML선정이득: **+0.4501%p**. 테스트 자체의 전체 효과를 재계산했고 검증 기준을 가져오지 않았다.

### 고정 최종 평가의 기술 복구

45 attempt001은 원래 MLP seed42 파일의 compile 손실 등록명 IncrementalValue>factual_bce를 현재 모듈에서 찾지 못해 모델 로딩에서 실패했다. 테스트 예측·점수를 계산하기 전이었고 실패 원문·실행을 보존했다. 원래 freeze와 고정 코드24개·모델 가중치·seed·피처·전처리·선정비율·동점 정책은 변경하지 않았다.
새46_final_test_repair의 attempt002에서 기존 관측조건 BCE 함수에 과거 등록명 별칭만 추가했다. 먼저 저장된 전체 검증40008명 예측과 비교한 최대오차는0.0였고 training=False·가중치 불변을 확인한 뒤 같은 테스트 평가를 수행했다. 추가 학습0, 성능에 따른 재선정0이다. 첫 성공 테스트 예측은 이 복구 실행이다.
복구 source SHA `420e1f41a4a684105551767001e8b1a527ae85698f7c908971e6de928d5d36ad`, 변경 없는 freeze SHA `7a1c42fb57861db97829ae088e375268d852bfc5e69a51bee5df66bd814b897f`. 자세한 근거는 evaluation_repairs/metadata.json과실제46실행로그다.

|95% percentile 지표|점추정(%p)|하한|상한|
|---|---|---|---|
|DL_selected_effect|5.2803|3.5555|7.1685|
|DL_selection_gain|1.9564|0.4948|3.4588|
|ML_selected_effect|4.8303|3.1211|6.6934|
|ML_selection_gain|1.5064|0.0493|3.0505|
|DL_gain_minus_ML_gain|0.4501|-1.0374|1.8991|

고객 paired2000회·seed20261105·95% percentile. 같은 재표집 인덱스에서 각 정책의 상위30%와 전체 효과를 다시 계산했다. 고객 중복을 허용하고 원래 고객 SHA 동점 순서를 보존했다. 95% percentile 구간이0을 포함하므로 확실한 우위를 주장하지 않는다.

고정 정책의 평가 고객 표본 불확실성이다. 학습·후보선택·배정편향 전체를 제거한 구간이 아니며 인과 해석에는 발송 배정의 비교가능성·미측정 교란 부재·일관성 등 가정이 필요하다. 개인의 실제 반대 상황이나 실제 매출 증가를 검증한 것이 아니다. 무작위 기준은 전체 고객 효과로 계산한 기대 기준이다.

## 비용·시도·실패·실행 범위

신규 DL 노트북 시도4·유효4, 감사 재사용8건. ML uplift 노트북 시도6·유효설정4, 실제 분류모델 fit8건(허용 수렴 재시도0). 학습 노트북 실패2, 별도 메타데이터 감사/결과 노트북 실패3건을 구분한다.
신규 DL fit합계45.60분, ML fit합계0.58분, 학습 노트북(재로딩 포함)합계50.20분, 보고서 시점 실제 경과47.49분이다. 병렬 시간은 겹치며 각 값의 범위가 다르다. 메모리는0.2초 RSS 샘플링이며 순간최대/GPU 메모리가 아니다.
모든 신규 fit과 재시도는 동일 시작시각 기준6시간 admission gate를 사용한다. 마감 후 새 학습을 시작하지 않으며 정상 진행 학습은 정해진 종료를 따른다. 실패·경고 원문은 로컬 로그에 보존하고 집계에는 원인/복구 위치만 기록한다.

## 미완료·복구 지점

요청한 비교 범위의 필수 단계가 완료됐다. 추가 모델·튜닝·시드·PPT는 실행하지 않는다.

## 산출물과 로컬 보존

실행 루트: `C:\Users\human-09\Documents\ChatGPT\DL\.local\restart_v1_final_20261105`. 노트북 `C:\Users\human-09\Documents\ChatGPT\DL\.local\restart_v1_final_20261105\notebooks`, 실제 실행 `C:\Users\human-09\Documents\ChatGPT\DL\.local\restart_v1_final_20261105\executed`, 전체 로그 `C:\Users\human-09\Documents\ChatGPT\DL\.local\restart_v1_final_20261105\logs`.
개발 입력 `C:\Users\human-09\Documents\ChatGPT\DL\.local\restart_v1_full_20261105\inputs`. 원본 고객·입력 배열·모델 바이너리·고객별 예측은 로컬만 보존한다. GitHub에는 코드/노트북/설정/SVG/집계/검사만 게시한다.
실제 명령·환경/버전/소스SHA·각 셀 시간은 execution_manifest.json, 전체 비용은 cost_summary.json, 기술적 제외 근거는 dl_selection_results.json과ml_selection_results.json이다.

DL 모델 `C:\Users\human-09\Documents\ChatGPT\DL\.local\restart_v1_full_20261105\runs\observation\mlp\best.keras`.
ML p0 `C:\Users\human-09\Documents\ChatGPT\DL\.local\restart_v1_final_20261105\runs\ml\lr_C01\attempt_002\model_p0.joblib`, p1 `C:\Users\human-09\Documents\ChatGPT\DL\.local\restart_v1_final_20261105\runs\ml\lr_C01\attempt_002\model_p1.joblib`.

테스트 예측 `C:\Users\human-09\Documents\ChatGPT\DL\.local\restart_v1_final_20261105\final_evaluation\attempt_002\final_predictions.npz`. 테스트 집계·구간 `C:\Users\human-09\Documents\ChatGPT\DL\.local\restart_v1_final_20261105\final_evaluation\attempt_002`.

![DL 학습곡선](dl_learning_curves.svg)

![ML 비교](ml_comparison.svg)

![고정 최종 테스트](final_test_comparison.svg)

![paired bootstrap](final_evaluation/attempt_002/bootstrap_difference.svg)
