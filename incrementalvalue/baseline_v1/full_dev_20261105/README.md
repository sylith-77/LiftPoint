# Incremental Value 전체 개발 데이터 관찰 학습

기준 원격 커밋: `4380adcd4c21cfd37ece6eaa9b00046ff7687ab6`.

이번 범위는 전체 개발 입력을 새로 만들고, MLP·GRU의 전체 규모 비용을 측정한 다음, 각각 seed 42·batch 64·최대 50 epochs·patience 10·min_delta 0으로 새 초기화해 학습량을 관찰하는 것입니다. 최종 테스트·7개 모델×3회·추가 튜닝·우승 모델 선정은 포함하지 않습니다.

## 노트북 실행 순서

각 노트북을 열어 위에서부터 **Shift+Enter로 한 셀씩** 실행하세요. 설명과 확인 출력/검사를 보고 다음 단계로 넘어갑니다. 오류가 나면 중단합니다. `notebooks/`는 실행 전 소스, `executed/`는 실제 Jupyter 커널이 실행한 출력·execution_count·실패 기록을 포함한 사본입니다. 실행 여부의 근거는 `logs/*execution.json`과 실행 사본입니다.

완료된 공식 실행 사본: [MLP](executed/06_observation_mlp.attempt_002.ipynb), [GRU](executed/07_observation_gru.attempt_001.ipynb), [전체 결과·patience 분석](executed/08_patience_and_results.attempt_001.ipynb). **MLP 13 epochs(최고 3), GRU 15 epochs(최고 5)**이며 두 모델의 별도 프로세스 재로딩 예측 차이는 0입니다. 상세값은 RESULTS.md를 따릅니다.

| 순서 | 소스 | 역할 |
|---|---|---|
| 00 | [가상 검증](notebooks/00_synthetic_checks.ipynb) | 영수증 중복·분류·시간·60번째 경계·전처리 누수·원본/NumPy 산식 대조 |
| 보조 | [배치 로더 검사](notebooks/00_batch_loading_checks.ipynb) | 셔플·스레드 시작 전후 순서·동일 시드·배치별 mmap 값 보존 |
| 01 | [전체 입력 생성](notebooks/01_build_full_inputs.ipynb) | 전체 학습 120,023명·검증 40,008명 새 입력 생성 |
| 02 | [전체 입력 검사](notebooks/02_inspect_full_inputs.ipynb) | 실제 분할·값·패딩·라벨·학습 적합 통계 검증 |
| 03 | [MLP 비용](notebooks/03_cost_mlp.ipynb) | 전체 규모 2 epochs 실측 |
| 04 | [GRU 비용](notebooks/04_cost_gru.ipynb) | 전체 규모 2 epochs 실측 |
| 05 | [비용 검토](notebooks/05_cost_review.ipynb) | 실측 비용·메모리로 관찰 학습 가능 여부 판단 |
| 06 | [MLP 관찰](notebooks/06_observation_mlp.ipynb) | 비용 모델을 불러오지 않고 새 초기화해 최대 50 epochs 관찰 |
| 07 | [GRU 관찰](notebooks/07_observation_gru.ipynb) | 별도 새 초기화로 최대 50 epochs 관찰 |
| 08 | [patience·결과](notebooks/08_patience_and_results.ipynb) | 관측 기록에서 3·5·10 가상 종료 비교·결과 저장 |

MLP와 GRU는 각각 별도 노트북·깨끗한 커널로 실행합니다. 모델 구조·관측 조건 손실·fit·전체 검증·저장·재로딩 코드를 노트북에서 직접 읽을 수 있습니다. 보조 함수 원문은 [support/preprocessing.py](support/preprocessing.py), [support/runtime.py](support/runtime.py), [support/metrics.py](support/metrics.py), [support/model_objects.py](support/model_objects.py)에 있습니다. 원본 산식·이전 실행은 `source/`에 커밋을 고정해 보존했습니다. 현재 소스 파일과 실행 사본은 구분해서 보세요. 이후 보완한 소스를 이미 실행한 것으로 표현하지 않습니다.

입력 생성 시 원본 CSV 전체를 스캔하지만 결과에는 학습·검증 고객만 담습니다. 테스트 40,008명은 배열·전처리 적합·학습·평가에 포함하지 않습니다. 전체 EDA 이력이 있는 최종 테스트라는 기존 설명은 유지합니다.

## 메모리와 집계 구현

- 소표본 전처리는 재사용하지 않습니다. 전체 학습 고객에서 연령 중앙값·최종 분류 사전·고객 scaler와 실제 유효 시점의 sequence scaler를 새로 적합합니다.
- 기존 고객별 pandas 집계와 같은 산식을 NumPy로 계산합니다. 가상 40사례와 실제 38고객(동일 시각 사례 포함)의 원본 함수 대조를 통과했습니다. 실제 대조 최대 차이는 0입니다. 정수 상품·브랜드·매장 코드는 임시 집계 키이며 모델 입력에 추가하지 않습니다.
- 학습은 mmap과 배치 로더를 사용합니다. 전체 시퀀스의 학습/검증 선택 복사 대신 64명씩 복사하며 대기 배치 수를 제한합니다. 학습은 epoch마다 seed+epoch 순서로 섞고, 검증은 ID 순서로 고정합니다. [Keras PyDataset 문서](https://keras.io/api/utils/python_utils/#pydataset-class)의 배치 인터페이스를 사용합니다.
- 최초 배치 로더는 Keras가 스레드를 시작한 뒤 셔플 순서를 바꾸는 경쟁 조건이 있었습니다. 실제 설치 Keras의 hook 순서를 확인해 초기 생성 시와 스레드가 중단된 epoch 종료 후에만 순서를 확정하도록 고쳤습니다. MLP 관찰 시도 001은 수치 결과와 무관하게 제외해 `runs/invalid/mlp_prefetch_race_attempt001/`에 보존했고, 공식 결과는 새 초기화한 시도 002입니다. `run_validity.json`·`failure_record.json`을 함께 보세요. 비용 측정은 모델·입력·배치 크기가 같은 자원 실측으로만 보존하며 그 점수를 모델 선택에 사용하지 않습니다.
- GRU 공식 관찰은 배치마다 독립 mmap을 열어 64명만 복사하고 닫습니다. 스레드끼리 매핑 핸들을 공유/종료하지 않으며 값 보존 검사를 통과했습니다. 이전 비용 측정의 상주 매핑 방식과 공식 관찰의 메모리 수치는 구현 차이를 명시해 구분합니다.
- 최초 전체 입력 생성에서 raw/final 두 매핑의 상주 페이지 때문에 RSS가 크게 증가한 사실은 실제 측정 그대로 남깁니다. [01b 개선판](notebooks/01b_build_full_inputs_bounded_mmap.ipynb)은 이후 입력 생성 시 매핑을 주기적으로 재개방하도록 보완한 **전체 데이터 미실행 소스**입니다. [매핑 가상 검사](notebooks/00_memory_mapping_checks.ipynb)에서 재개방·이어쓰기·값 일치를 실제 검증했습니다. 완료된 입력을 다시 만들거나 그 개선으로 최초 측정 메모리가 줄었다고 주장하지 않습니다.
- RSS는 커널/프레임워크와 mmap 상주 페이지를 포함한 샘플링값입니다. 외부 runner/process-tree 합계는 공유 페이지 중복 계상이 가능하며 순간 peak·GPU 메모리가 아닙니다. CPU만 사용하며 TensorFlow intra threads=2, inter threads=1입니다. 관찰 실행 시간은 측정값과 50 epochs 계획 추정치를 구분합니다.

## 환경과 실제 실행 방법

기존 Python: `C:/Users/human-09/Documents/ChatGPT/DL/.local/incrementalvalue-venv/Scripts/python.exe`.

TensorFlow 2.20.0·Keras 3.15.1·NumPy 2.5.4·pandas 2.2.3·scikit-learn 1.8.0·psutil 7.1.3을 유지했습니다. 실제 주피터 커널 실행을 위해 nbformat 5.11.1·nbclient 0.11.0·ipykernel 7.4.0과 그 의존 패키지를 추가했습니다. 로컬 커널 사양은 `jupyter/share/jupyter/kernels/incrementalvalue-full/`에 있습니다. VS Code에서는 위 기존 Python을 선택해 실행할 수 있습니다.

실제 자동 기록은 모델 코드를 숨긴 .py 실행이 아니라 **작성한 ipynb의 셀을 실제 Jupyter 커널에서 실행**하는 [NBClient 방식](https://nbclient.readthedocs.io/en/latest/client.html)입니다. [실행기](support/execute_notebook.py)는 커널 실행·셀 시간·출력·실패·RSS만 기록합니다. 예시(프로젝트 루트):

```powershell
.local/incrementalvalue-venv/Scripts/python.exe .local/restart_v1_full_20261105/support/execute_notebook.py 01_build_full_inputs.ipynb
.local/incrementalvalue-venv/Scripts/python.exe .local/restart_v1_full_20261105/support/execute_notebook.py 06_observation_mlp.ipynb
.local/incrementalvalue-venv/Scripts/python.exe .local/restart_v1_full_20261105/support/execute_notebook.py 07_observation_gru.ipynb
```

각 명령은 노트북 하나만 실행하며 실제 명령·환경·벽시계 시간은 `logs/*execution.json`에 있습니다. 오류 재시도는 `--attempt 002`처럼 다른 번호를 사용해 실패 실행 사본과 로그를 보존합니다. 모델/입력 폴더가 이미 있으면 덮어쓰지 않습니다. 모든 과정을 다시 수행하려면 새 실행 루트에 소스/지원 파일을 복사하고 첫 셀의 경로를 확인하세요.

## 결과와 공유 범위

실제 완료 결과는 [RESULTS.md](RESULTS.md), [execution_summary.json](execution_summary.json), [patience_comparison.csv](patience_comparison.csv)에 기록합니다. 각각의 `runs/cost/{mlp,gru}/`와 `runs/observation/{mlp,gru}/`에 best.keras·history.json·summary.json·validation_predictions.npz·fresh_reload_verification.json·learning_curves.png가 있습니다.

원격 공유 폴더의 `records/cost/`·`records/observation/`·`records/excluded/`에는 집계 JSON 기록만 두었습니다. 모델·배열·고객별 예측은 위 로컬 runs 경로에 있습니다. [학습곡선](learning_curves_comparison.png)과 [실행 비용 합계](execution_cost_ledger.json)도 함께 보세요. Notebook wall 합계는 실패·제외·검증까지 약 54분 39초이며 작성·설치·게시 시간은 제외합니다.

전체 로컬 루트: `C:/Users/human-09/Documents/ChatGPT/DL/.local/restart_v1_full_20261105`.

입력 배열·모델·고객별 예측·원본 고객 행은 공유 저장소에 올리지 않습니다. 공유 대상은 노트북, 보조 코드, 집계 표/검증/실행 기록, 보고서입니다. 노트북에도 고객별 행과 대용량 배열을 출력하지 않습니다. 미래 성능이나 미실행 결과를 출력으로 채우지 않습니다. patience 비교는 본 비교 값을 정할 자료이며 최종 확정이 아닙니다.
