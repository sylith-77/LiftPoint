# 제한 ML 네 설정 실행 안내

각 Notebook은 새 커널에서 별도로 실행합니다. DL 대표가 유효 선정되어 dl_representative.json이 저장된 뒤에만 실행하며 부모 작업이 전역 최대2학습 병렬도를 관리합니다. 데이터는 기존 정적91차원 입력이고 최종 테스트는 읽지 않습니다.

- 20_ml_lr_C1.ipynb: LogisticRegression C1.0.
- 21_ml_lr_C01.ipynb: LogisticRegression C0.1.
- 22_ml_hgb_L15.ipynb: HGB max_leaf_nodes15.
- 23_ml_hgb_L31.ipynb: HGB max_leaf_nodes31.

핵심 생성·fit·전역예측·평가·joblib 저장/새프로세스 재로딩 코드는 노트북에서 직접 볼 수 있습니다. 보조 metrics.py는 기존 전역선정 함수, protocol.py는 기존 입력잠금, training_budget.py는 공통6시간 경계/상태를 처리합니다. ML에는 TensorFlow를 import하지 않습니다.

sklearn1.8.0 설치 소스 _logistic.py1116~1119를 읽어, 기본penalty sentinel와 l1_ratio=0 경로가 L2임을 확인했습니다. 기존환경을 변경하지 않고 이 동등API를 씁니다. LR수렴경고가 있을 때만 같은C의 max_iter3000을 새로 초기화해한번 재실행하며 원래1000결과와경고를 보존합니다.

각 구성은 조건0/1 실제고객으로 두 분류모델을 따로 학습합니다. 기술오류는 원인수정 뒤 같은조건으로 새attempt(최대추가2회)에 보존하며 낮은효과는재시도사유가아닙니다. 공통마감이 지나면 새fit·재시도는시작하지않고 이미시작한정상fit은끝냅니다. 불완전한T-learner는기술적미완료로기록합니다.

출력은 root/runs/ml/{configuration}/attempt_001/입니다. 두 model_p?.joblib와 validation_predictions.npz는 로컬전용입니다. summary.json·configuration.json·fit_attempts.json·fit_measurements.json·technical_checks.json·fresh_reload_verification.json은 집계/검사입니다. 모든정상유효완료는점수와관계없이성적표에남깁니다.
