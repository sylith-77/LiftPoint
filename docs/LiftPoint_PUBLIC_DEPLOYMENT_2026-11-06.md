# LiftPoint 무료 공개 배포 결과 — 2026-11-06

**공개 접속 주소: [https://liftpoint-sylith-77.streamlit.app/](https://liftpoint-sylith-77.streamlit.app/)**

사용자 PC의 실행·localhost·임시 터널에 의존하지 않고 Streamlit Community Cloud의 외부 서버에서 작동한다. 선생님 PC에는 Python·모델·데이터 설치나 계정 로그인이 필요하지 않다. 최신 사용자 지시가 초기 비공개·지정 이메일 접근 조건을 대체했다. 선생님 이메일은 등록·초대하지 않았다.

## 서비스·소스·접근 범위

- 무료 서비스: Streamlit Community Cloud. 유료 요금제·결제수단·자동 과금 체험·유료 API 사용0.
- 앱 설정에서 **This app is public and searchable**를 확인했다. 앱의 공개 상태를 저장소 상태만으로 추정하지 않았다.
- [배포 전용 공개 저장소](https://github.com/sylith-77/LiftPoint), 실제 배포 코드 `ade636af75a7f99b23a06d12508cb308789626ed`, tree `16d875c1e04963264172f5fbb427ce94ba37677c`.
- 기존 `sylith-77/MD_files` 저장소는 비공개로 유지했다. 기존 QuietRisk 공개 앱을 삭제하거나 공개 범위를 변경하지 않았다.
- 공개 ZIP과 코드만 새 저장소에 게시했다. 비밀번호·GitHub 토큰·관리자 토큰·인증키는 커밋·로그·캡처에 넣지 않았다. 관리자 검사 토큰은 Cloud Secrets에서만 사용하고 확인을 마친 뒤 제거했다.
- 적용 데이터의 별도 라이선스 허용 조항은 확인됐다고 주장하지 않는다. 명시적 이용 제한은 확인되지 않았고, 최신 사용자 지시에 따른 최소 파생 산출물 공개·미국 서버 전송 승인으로 진행했다.

## 실제 서버 재현 결과

고정 허용오차는 **atol=1e-6, rtol=0**이며, 기존 로컬에서 관측한 오차0을 새로운 기준으로 바꾸지 않았다.

|고정 모델|전체 확률 최대 절대오차|상위12,002명 내부ID집합 차이|판정|
|---|---:|---:|---|
|DL|1.7881393432617188e-07|0명|PASS|
|ML|2.2204460492503131e-16|0명|PASS|

실제 환경은 Python **3.12.16**, `Linux-6.12.94+-x86_64-with-glibc2.41`, TensorFlow CPU2.20.0·Keras3.15.1이다. 40,008명·91변수 이름/순서·원래 내부ID 순서·고정 전처리·p0/p1·LR 구매 클래스 열·Dropout 비활성·모델/입력/기준예측/코드 해시를 연결했다. 실제 서비스 중인 코드/의존성 파일의 SHA가 위 Git 커밋과 일치함을 확인했다. Windows PASS 기록은 외부 서버 활성화에 사용하지 않았다.

관리자만 명시적으로 실행한 별도 CLI 검사이며 일반 접속·고객 선택 때 자동 실행하지 않는다. 서버에서 얻은 집계 PASS 기록을 Cloud Secrets에 영속 보존한다. 서버 재시작과 새 추출 캐시 경로로 저장소의 ZIP을 다시 확보한 뒤, 같은 현재 파일/코드/환경 지문에 대해서만 두 추론 gate가 활성화되는 것을 확인했다. 로컬 실패 기록이 있거나 지문이 달라지면 저장된 과거 PASS로 활성화하지 않는다.

## 실제 접속·기능 점검

서버 재시작 후 새 앱 세션에서 기본 저장 예측 재생, DL/ML 전환·선정·원단위 상세, 익명ID 정확 검색, 고객 변경, DL/ML 실제 추론과 확정 집계/CI 화면을 확인했다. 12,002명 선정, 두 확률의%·차이의%p, 원래 단위 구매 요약, 고정2019-03-19 기준을 유지했다. 실제 추론 모드에서도 저장된 성적만 표시한다. 고객 상세 선택으로 전체 추론·재현 검사를 반복하지 않는 구조와 로컬 UI 검사도 유지했다.

계정 쿠키·Authorization 없이 새 HTTP 세션에서 HTTPS200·실제 앱 프레임 health200/ok·공개 ZIP의 크기/SHA/Git blob 일치를 확인했다. 플랫폼의 익명 쿠키 초기화 리다이렉트는 자동으로 처리됐으며 사용자 계정 인증정보를 입력하지 않았다. HTTP 전송 검사만으로 브라우저 기능이 통과했다고 판단하지 않았고, 위 기능은 별도의 실제 앱 브라우저에서 확인했다.

점검 중 자원 제한 페이지·추론 실패·원단위 결측·호스트 경로/비밀정보 노출을 관측하지 않았다. 선생님 PC 자체를 원격 조작해 확인한 것은 아니며, Windows 시크릿 창 UI 추가 점검은 URL 식별을 확신할 수 없다는 Computer Use 종료로 완료하지 않았다. 해당 Windows 창에는 추가 입력을 하지 않았다. 장시간 가동·동시 사용자 스트레스 검사는 이번 범위에 포함하지 않았다. 무료 서비스의 공통 자원·운영 정책은 적용된다.

## 전송·저장한 최소 산출물

ZIP **8,093,025 bytes**, 17개 항목. SHA-256 `0667d1c8025c745f66713171faf121e3b905c4f69a9febe119ff6d1de02ffc62`.
저장 위치는 공개 저장소의 `private_artifacts/liftpoint-v1.zip`와 Cloud 체크아웃이다. 폴더명의 `private_artifacts`는 접근 제한을 뜻하지 않으며, 이 최신 공개 배포에서는 해당 ZIP도 공개다. 추출 캐시는 내용 해시로 검증하며 복구 원본을 대신하지 않는다.

|파일|크기(bytes)|목적|
|---|---:|---|
|`inputs/customers.npz`|6,104,358|same 40008 internal IDs/order and fixed static91 input; target/treatment excluded|
|`predictions/final_predictions.npz`|1,158,225|saved final p0/p1 probabilities; no outcomes or assignment|
|`summaries/summaries.npz`|722,433|five original-unit display summaries for all fixed customers|
|`evidence/freeze_manifest.json`|23,731|immutable experiment freeze and model hashes|
|`evidence/preprocessing_manifest.json`|10,277|unchanged final training preprocessing state and feature order|
|`evidence/test_input_manifest.json`|13,319|fixed cohort/input provenance|
|`evidence/results.json`|4,040|existing fixed aggregate and source prediction hash|
|`evidence/summary_manifest.json`|2,811|original-unit summary extraction audit|
|`models/dl.keras`|155,042|frozen MLP baseline seed42 checkpoint|
|`models/model_p0.joblib`|1,599|frozen LR C0.1 p0|
|`models/model_p1.joblib`|1,599|frozen LR C0.1 p1|
|`aggregates/test_scorecard.csv`|654|existing final aggregate only; never recomputed|
|`aggregates/bootstrap_results.json`|2,219|existing final aggregate only; never recomputed|
|`aggregates/bootstrap_intervals.csv`|423|existing final aggregate only; never recomputed|
|`support/model_objects.py`|2,056|original frozen inference loader/predictor source|
|`support/runtime.py`|5,458|original frozen inference loader/predictor source|

원자료4.46GB, 학습/검증 입력, sequence, 전체 고객 분할, 실제 발송 여부·구매 정답, 다른 후보 모델, Windows 검사 기록은 전송하지 않았다. 고정 테스트 전체를 일부 표본으로 줄이거나 합성 자료로 바꾸지 않았다. 입력/예측은 필요한 키만 동일 값·자료형·순서로 투영했고 구매 요약·모델 파일은 같은 바이트를 사용했다.

## 유지한 결과와 종료

DL−ML 선정 이득 차이+0.4501%p, 기존95%구간−1.0374~+1.8991%p와 0 기준선을 유지했다. DL의 점추정은 높았지만 구간에0이 포함되어 확실한 우위를 확인하지 못했다는 해석도 그대로다. 신규 학습·튜닝·전처리 적합·대표 변경·최종 성능 재평가·bootstrap·PPT 수정0. 기존 로컬 앱·확정 실험 산출물은 보존했다.

로컬 배포 전용 소스: `C:/Users/human-09/Documents/ChatGPT/DL/streamlit_deploy`.
상세 증거: `.local/liftpoint_deploy/cloud_reproduction.json`, `deployment_checks.json`, `public_external_audit.json`, `bundle_independent_review.json`, `liftpoint-v1.inventory.json`, `screenshots/`.

공식 근거: [무료 Community Cloud](https://docs.streamlit.io/deploy/streamlit-community-cloud), [공개·비공개 설정](https://docs.streamlit.io/deploy/streamlit-community-cloud/share-your-app), [자원 제한](https://docs.streamlit.io/deploy/streamlit-community-cloud/manage-your-app), [서버·플랫폼 조건](https://docs.streamlit.io/deploy/streamlit-community-cloud/status).
