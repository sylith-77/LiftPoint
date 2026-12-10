# MLP 추가 시드 반복 확인

이번 작업은 첫 튜닝에서 탐색한 MLP B를 새 시드 2026·3407에서 기준형과 짝지어 확인하는 반복 실험이다. 두 번째 튜닝이 아니다.

## 고정 조건

기준형과 B 모두 고객 집계91차원 → Dense64 → 공통 Dense32 → 각 Dense16·sigmoid 출력 p0/p1을 사용한다. B만 공통 Dense32 뒤 분기 직전 Dropout0.2를 한 곳에 둔다. Dense32로 첫 층을 축소한 A는 이번에 실행하지 않는다.

Adam(0.001), batch64, 최대50epochs, patience5/min_delta0. 관측된 발송 조건의 구매 결과만 BCE로 학습한다. 전체 검증40008명에서 p1−p0를 정렬하고 기존 SHA 동점 규칙으로 정확히12002명을 선정한다. Uplift@30%가 엄격히 개선될 때만 저장하고 동점은 먼저 나온 epoch를 유지한다. 네 실행 모두 시드에 따라 새로 초기화하며 기존 모델을 이어 학습하지 않는다.

## 단계별 노트북

- `notebooks/00_seed42_reuse_check.ipynb`: seed42 기준형·B의 원본 설정·기록·저장 근거 감사. 새 학습/추론 없음.
- `10_train_mlp_baseline_2026.ipynb`, `11_train_mlp_B_2026.ipynb`, `12_train_mlp_baseline_3407.ipynb`, `13_train_mlp_B_3407.ipynb`: 설정→기존 입력→모델/손실→관측조건 gradient→실제 고객순서→학습→평가/곡선→저장/별도프로세스 재로딩. 모델·손실·학습 코드를 직접 볼 수 있다. 각 실행은 새 커널/별도 결과 폴더다.
- `90_results.ipynb`: history와 저장된 감사만 읽어 새 시드 짝차이, 탐색 seed42 포함 보조 평균/표본표준편차, 학습곡선과 비용을 집계한다. 추가 학습·전체 학습자료 재평가 없음.
- `95_completion_checks.ipynb`: 네 유효 완료·고객순서·구조·손실·최고파일/재로딩·출력 개인정보 검사를 집계한다.

코드 재사용 원문은 `support/runtime.py`(수정 완료 배치 로더/배치 추론), `support/metrics.py`(전역 선정/동점), `support/model_objects.py`(저장모델 손실 역직렬화)다. runtime과 metrics는 첫 튜닝에서 검증한 파일과 바이트 단위로 같다. 초기화·배치 순서·Dropout 난수에 해당 시드를 적용한다. 실제 epoch 시작 시 고객순서 SHA를 기록하며 로더/셔플 규칙을 바꾸지 않는다.

## 실행 명령

Windows 프로젝트 루트 `C:/Users/human-09/Documents/ChatGPT/DL`에서 실행했다. Python은 `.local/incrementalvalue-venv/Scripts/python.exe`다. 노트북 실행기만 호출하며 모델 학습은 노트북 셀에서 실행한다.

```powershell
.local/incrementalvalue-venv/Scripts/python.exe -X utf8 .local/restart_v1_mlp_seedcheck_20261105/support/execute_notebook.py 00_seed42_reuse_check.ipynb --attempt 002
.local/incrementalvalue-venv/Scripts/python.exe -X utf8 .local/restart_v1_mlp_seedcheck_20261105/support/execute_notebook.py 10_train_mlp_baseline_2026.ipynb
.local/incrementalvalue-venv/Scripts/python.exe -X utf8 .local/restart_v1_mlp_seedcheck_20261105/support/execute_notebook.py 11_train_mlp_B_2026.ipynb
.local/incrementalvalue-venv/Scripts/python.exe -X utf8 .local/restart_v1_mlp_seedcheck_20261105/support/execute_notebook.py 12_train_mlp_baseline_3407.ipynb
.local/incrementalvalue-venv/Scripts/python.exe -X utf8 .local/restart_v1_mlp_seedcheck_20261105/support/execute_notebook.py 13_train_mlp_B_3407.ipynb
.local/incrementalvalue-venv/Scripts/python.exe -X utf8 .local/restart_v1_mlp_seedcheck_20261105/support/execute_notebook.py 90_results.ipynb
.local/incrementalvalue-venv/Scripts/python.exe -X utf8 .local/restart_v1_mlp_seedcheck_20261105/support/execute_notebook.py 95_completion_checks.ipynb --attempt 002
```

최대2개 작업을 병렬 실행한다. 감사00의 attempt001은 기존 JSON 참조 KeyError로 학습/추론 전 실패했으며 보존했다. 수정한 attempt002를 사용하고 신규 학습의 시도/유효 완료 수와 구분한다.

## 入力と保存

기존 입력 `C:/Users/human-09/Documents/ChatGPT/DL/.local/restart_v1_full_20261105/inputs`를 재사용한다. 학습120023명·검증40008명·최종테스트0명. 분할·고객순서·학습고객 적합 전처리를 유지하고 재집계/입력재생성/재적합하지 않는다. MLP의 시퀀스 배열 읽기·패딩 검사는 추가하지 않는다.

실제 모델·고객별 예측은 로컬 `C:/Users/human-09/Documents/ChatGPT/DL/.local/restart_v1_mlp_seedcheck_20261105/runs/mlp_seed_repeat/{baseline,B}/seed_{2026,3407}/attempt_001/`에 둔다. `best.keras`, `validation_predictions.npz`, 입력배열, 원본 고객 행은 공유하지 않는다. 재현 코드·노트북·설정·SVG곡선·집계·검사만 게시하며 고객 행이나 고객별 예측을 노트북에 출력하지 않는다.

seed42는 B 후보 선택에 사용한 탐색 결과다. 주 확인은 새 두 시드 각각의 B−기준형과 평균이며, 탐색seed42 포함3회 평균/표본표준편차(ddof=1)는 보조다. 최선 시드만 대표로 고르지 않는다. 같은 검증 고객이므로 새 고객 일반화 검증이나 7모델 우승·GRU A 탈락을 확인하는 실험이 아니다.

B 학습BCE는 Dropout 활성 학습 과정의 값, 검증BCE와 재로딩 비교는 training=False다. 최고/종료epoch BCE는 history에서 읽고 전체 학습자료 사후 손실 재평가는 하지 않는다. 병렬 구성별 fit시간 합계와 전체 경과시간을 구분한다.

네 유효 완료 후 멈춘다. 추가시드·GRU반복·두번째튜닝·ML비교·앙상블·최종테스트는 시작하지 않는다.

완료검사95 attempt001은 검사 자신의 금지 문자열을 오탐했다. 실제 무제한 배열 출력 호출을 AST로 검사하도록 수정해 attempt002에서8개 셀을 통과했다. 실패 원문/출력/로그는 로컬 보존하며 집계 실행 기록에 원인과 비용을 남겼다. 학습 시도4·유효4와 구분한다.
