# LiftPoint

**구매 이력으로 문자 발송에 따른 구매확률 증가분을 추정하고, 정해진 인원만 선정하는 딥러닝 프로젝트입니다.**

원래 구매할 가능성이 높은 고객과 문자 때문에 구매할 가능성이 높아지는 고객은 다릅니다. 미발송·발송 조건의 구매확률 `p0`, `p1`을 추정해 `p1-p0` 순서로 발송 대상을 선정했습니다. 개인 프로젝트로 데이터 점검·입력 구성, 딥러닝 비교·튜닝·반복 확인, ML 비교, 대표 고정 후 테스트와 불확실성 분석, 저장 결과 시연 앱을 구현했습니다.

## 대표 결과

고정 테스트 **40,008명**에서 각 정책이 **12,002명(상위 약 30%)**을 선정한 기존 결과입니다. 선정 이득은 선정군의 발송/미발송 관측 구매율 차이에서 전체 고객의 같은 차이를 뺀 값입니다.

| 고정 대표 | 선정군 효과 | 선정 이득 | 관측 BCE |
|---|---:|---:|---:|
| DL: MLP 기준형 seed42 | 5.2803%p | 1.9564%p | 0.542673 |
| ML: LR C=0.1 T-learner | 4.8303%p | 1.5064%p | 0.548940 |

**DL−ML 선정 이득 차이 +0.4501%p, 95% percentile 구간 [−1.0374, +1.8991]%p**입니다. 점추정은 DL이 높았지만 구간에 0이 포함돼 확실한 우위를 확인하지 못했습니다. 동등함을 입증한 결과도 아닙니다. 고객 paired bootstrap 2,000회의 구간은 고정 정책의 표본 불확실성이며 학습·후보선택·배정편향 전체를 반영하지 않습니다.

![기존 최종 테스트 비교](incrementalvalue/baseline_v1/final_20261105/final_test_comparison.svg)

[최종 결과 보고서](docs/IncrementalValue_FINAL_RESULTS_2026-11-05.md) · [저장 결과표](incrementalvalue/baseline_v1/final_20261105/final_evaluation/attempt_002/test_scorecard.csv) · [기존 신뢰구간](incrementalvalue/baseline_v1/final_20261105/final_evaluation/attempt_002/bootstrap_intervals.csv)

## 입력과 실제 기술

X5 RetailHero의 연락 전 구매 이력과 제공된 발송 여부·구매 여부를 사용했습니다. 학습 120,023명·검증 40,008명·테스트 40,008명으로 분할했습니다. 상품 행에 반복된 금액은 영수증당 한 번 집계하고, 의미가 불명확한 고객 날짜는 제외했습니다.

- **pandas/NumPy/scikit-learn**: 고객 요약 91개, 최대 60×65 구매 시퀀스와 마스크, 학습 고객 기준 전처리
- **TensorFlow/Keras**: MLP·SimpleRNN·LSTM·GRU·BiLSTM·CNN·TCN의 공유 표현과 p0/p1 출력, 관측 조건 BCE 학습
- **scikit-learn**: LR·HistGradientBoosting의 조건별 T-learner 비교
- **Streamlit**: 고정 테스트 고객의 저장 예측 재생, 고객 조회, 선택적 기존 모델 추론

## 탐색에서 최종 선택까지

1. 학습곡선을 관찰한 뒤 **7종을 seed42 한 번씩** 비교했습니다.
2. GRU·MLP의 유닛 축소와 Dropout을 첫 요인 튜닝으로 비교했습니다.
3. 첫 시드에서 좋아진 MLP B를 새 두 시드에서 확인했으나 개선 방향이 일관되지 않았습니다.
4. **4구성×3시드 결선**에서 평균 선정 이득으로 MLP 기준형을 선택했습니다. 평균 3.4192%p와 최종 단일 seed42 파일의 검증 3.0315%p를 구분합니다.
5. ML 4설정을 비교해 LR C=0.1을 선택하고 모델·전처리·정책을 고정한 뒤 최종 테스트와 신뢰구간을 확인했습니다.

7종 전체를 같은 횟수로 반복한 실험은 아닙니다. 전체 EDA에 테스트가 포함된 이력이 있으며 최종 테스트 성능은 대표 고정 뒤 확인했습니다. 개인의 반대 상황 정답이나 실제 매출 증가를 측정하지 않았습니다. 정확한 발송 시각·관찰기간·원래 배정 절차도 미확인입니다.

[상세 보고서](docs/IncrementalValue_project_report_2026-11-05.md) · [단계별 코드·실행 노트북](docs/EXPERIMENTS.md)

## 실행과 공개 자료

Python 3.12, 저장소 루트 기준입니다. 저장 예측 재생에는 새 학습이나 API가 필요하지 않습니다.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
$env:LIFTPOINT_BUNDLE_PATH = 'private_artifacts/liftpoint-v1.zip'
$env:LIFTPOINT_BUNDLE_SHA256 = '0667d1c8025c745f66713171faf121e3b905c4f69a9febe119ff6d1de02ffc62'
.\.venv\Scripts\python.exe -m streamlit run streamlit_app.py
```

`private_artifacts`라는 이름과 관계없이 포함 ZIP은 공개 자료입니다. 기존 공개 번들의 고정 모델·테스트 입력·저장 예측·집계를 사용합니다. 원자료 전체, 발송/정답 배열, 학습·검증·시퀀스 입력은 포함하지 않습니다. 실제 추론은 현재 환경의 별도 재현 검사 통과 후 활성화됩니다.

[실행·데이터·모델 준비](docs/RUN_AND_DATA.md) · 이번 확인 범위（원기록의 미포함 자료: `docs/VERIFICATION.md`）

원 데이터는 [ODS 대회 데이터 안내](https://ods.ai/competitions/x5-retailhero-uplift-modeling/data)를 따릅니다. 원자료의 재배포 허용 라이선스를 확인했다고 주장하지 않으며 새 라이선스를 부여하지 않습니다. 실험 코드·노트북·집계를 이 저장소에 함께 보존해 비공개 저장소 권한 없이 확인할 수 있게 했습니다.

기존 [공개 시연 주소](https://liftpoint-sylith-77.streamlit.app/)는 2026-12-10 익명 접속에서 휴면 안내 화면을 확인했습니다. 이번 정리에서는 깨우기·재배포를 하지 않았습니다. 코드와 결과는 이 저장소에서 확인할 수 있습니다.
