# Incremental Value: 축소 기본안 v1 실행 점검

> **최신 실행 형식(사용자 확정): 이후 학습은 단계별 Jupyter Notebook(.ipynb) 필수입니다.** 아래 .py와 터미널 명령은 기존 점검·보조 코드의 기록입니다. 다음 실제 학습 전에 기준 보고서 32절대로 설명·입력 검사·모델 정의·학습·평가·저장/재로딩을 분리한 노트북을 준비하세요. 전체 .py 호출 한 셀만 넣은 노트북으로 대체하지 않습니다. 이번 문서 변경에서 노트북 자체를 생성한 것은 아닙니다.

이 폴더의 `.py` 파일이 실제 읽고 수정할 수 있는 소스 코드입니다. 모델 파일은 코드와 별도로 실행 결과 폴더에 생성됩니다.

## 파일

| 파일 | 역할 |
|---|---|
| `build_inputs.py` | 축소 입력 생성, 학습 고객 기준 사전·대체·표준화 |
| `train_smoke.py` | 공유 표현+두 분기를 사용하는 GRU·MLP 점검 |
| `metrics.py` | 전체에서 상위 30%를 선정한 뒤 관측 구매율 차이 계산 |
| `check_preprocessing.py` | 가상 자료를 사용하는 전처리·지표 검증 |

## 현재 검증 상태

클라우드 환경에서는 가상 자료의 전처리·평가 계산과 Python 문법을 검증했습니다. TensorFlow·PyTorch가 없고 실제 clients/uplift_train 원본이 없어 실제 고객의 학습은 실행하지 않았습니다. 가상 자료의 성공을 실제 성능이나 TensorFlow 실행 성공으로 해석하면 안 됩니다. Keras 저장/복원·패딩/gradient 점검은 TensorFlow 실행 환경에서 실제로 통과해야 합니다.

기존 Windows DL 환경의 Python과 TensorFlow를 우선 사용하세요. 필요한 패키지는 numpy, pandas, scikit-learn, tensorflow이며 psutil은 프로세스 메모리 측정용입니다. 실행 전에 설치된 버전을 확인하고 결과와 함께 기록하세요. 새 환경 설치나 기존 환경 대규모 업그레이드는 이 문서의 필수 작업이 아닙니다.

## 입력 정책

- 기존 customer_split.csv를 읽고 확정 SHA-256을 확인합니다. 분할을 새로 만들지 않습니다.
- 기본 점검은 학습 2,000명·검증 500명을 ID 고정 해시로 고릅니다. 정답으로 표본을 고르지 않습니다. 최종 테스트 고객은 입력 배열·평가에서 제외합니다.
- 점검 표본의 전처리는 그 표본 안의 학습 고객만으로 적합합니다. 전체 학습용 전처리가 완료된 것이 아닙니다. 본 입력은 전체 학습 고객으로 새로 적합해야 합니다.
- 최근 60번째 영수증 시각의 경계 묶음을 포함합니다. 시각별 묶음을 시간순으로 넣고 오른쪽을 0으로 패딩하며 별도 길이로 마스킹합니다.
- 금액·포인트는 영수증당 한 번 반영합니다. 구성은 상품 행 기준입니다. 일반·추가 포인트 사용량과 사용 여부를 분리합니다.
- 고객 두 날짜·수량 및 의존 변수·주류 중복 비중·netto·미확인 trn_sum·7/90일·기간별 세부 구성은 사용하지 않습니다.
- 최근 30일·이전 30일의 횟수·금액, 각 구매 기록 없음 표시, 두 차이를 사용합니다. 기준 시각은 2019-03-19 00:00:00입니다.
- 연속 수치는 StandardScaler, 표시·원핫·비중은 원척도를 사용하는 첫 구현입니다. 연령 범위 밖은 학습 고객 중앙값과 별도 표시를 사용합니다. 로그 변환·임의 clipping은 하지 않습니다.
- 다중 매장 시각 묶음은 현재 원본에서 0이므로, 발견하면 대표 매장을 임의 선택하지 않고 오류로 중단합니다. 원본 필드 불일치·미연결 상품·잘못된 분할 등도 중단합니다.
- 한 번 완성된 입력/실행 폴더는 덮어쓰지 않습니다. 명령의 출력 경로는 새 경로여야 합니다.

## 실행 예시

아래 명령은 이 폴더를 현재 디렉터리로 한 경우입니다. 원본과 분할의 기존 경로를 사용하고 출력은 새로운 폴더를 지정합니다.

```powershell
python check_preprocessing.py --split "C:\Users\human-09\Documents\ChatGPT\DL\.local\incrementalvalue_inputs\project_inputs\customer_split.csv"

python build_inputs.py --data-dir "C:\Users\human-09\Documents\ChatGPT\DL\data\raw" --split "C:\Users\human-09\Documents\ChatGPT\DL\.local\incrementalvalue_inputs\project_inputs\customer_split.csv" --output "C:\Users\human-09\Documents\ChatGPT\DL\.local\restart_v1_inputs_smoke" --train-limit 2000 --validation-limit 500

python train_smoke.py --inputs "C:\Users\human-09\Documents\ChatGPT\DL\.local\restart_v1_inputs_smoke" --output "C:\Users\human-09\Documents\ChatGPT\DL\.local\restart_v1_runs_smoke" --epochs 3 --patience 10 --batch-size 64 --seed 42
```

`3 epochs`는 실행 점검의 짧은 상한이며 `patience=3`을 채택했다는 뜻이 아닙니다. 이 실행으로 patience 3·5·10 비교를 끝냈다고 주장하지 않습니다. 속도·정확성을 확인한 뒤 별도 출력 폴더에서 최대 50 epochs·patience 10의 관찰 실행을 준비하고 기록에서 3·5를 비교합니다.

학습의 첫 설정은 GRU 유닛 32, MLP Dense 64→32, 공통 표현 32, 각 분기 Dense 16→확률 1, Adam 학습률 0.001입니다. 구매 흐름과 고객 요약을 결합한 GRU와 고객 요약 MLP의 실행 가능성을 확인하는 설정이며, 파라미터 규모를 맞춘 구조 기여 비교나 최적 설정이 아닙니다.

## 결과 파일

입력 폴더: `manifest.json`, `sequence.npy`, `customers.npz`. 명세·사전·feature 순서·학습 대체값·스케일러 파라미터를 기록합니다.

실행 폴더의 `mlp/`, `gru/` 각각에 다음이 생성됩니다.

- `best.keras`: 검증 Uplift@30% 최고 epoch 저장 모델.
- `history.json`: epoch별 손실·효과·시간.
- `summary.json`: 장치·규모·최고/종료 epoch·총시간·점검 결과·메모리 측정 범위.
- `validation_predictions.npz`: 복원한 모델의 검증 p0·p1·정답·발송 여부.

`sampled_max_process_rss_bytes`는 샘플링한 프로세스 RSS 최댓값이지 보장된 순간 최대 메모리가 아닙니다. tracemalloc은 대부분의 프레임워크/GPU 할당을 포함하지 않습니다. GPU 메모리는 이 코드에서 측정하지 않습니다. 두 모델이 같은 프로세스에서 실행되므로 메모리 비교도 엄밀한 모델별 격리 측정이 아닙니다.

검증 고객 전체 예측을 모아 지표를 계산합니다. 반대 처치 가짜 정답은 만들지 않습니다. 마스크로 가린 값 변경·뒤쪽 패딩 추가 시 GRU 예측 유지, 관측 조건 분기에만 직접 손실 gradient가 있는지 실행 중 확인합니다. CNN·TCN 패딩 검증은 아직 구현하지 않았습니다.

작은 표본·짧은 실행의 효과 점수는 최종 성능 비교나 다른 후보 탈락에 사용하지 않습니다. 시간 측정은 입력 생성 시간과 epoch 시간을 구분합니다. GRU·MLP의 시간만으로 나머지 모델들의 시간까지 동일하다고 가정하지 않습니다.

Codex 실행 후에는 실제 명령·코드 커밋·환경 버전·검사 통과/실패·시간/메모리 범위와 결과 경로를 기준 보고서에 기록하세요. 실제 자료의 모델 파일·예측 대용량 배열은 이 문서 저장소에 자동 업로드하지 않습니다.

## Windows 실제 실행 확인 — 2026-11-05

원본 코드 커밋 `e29924486ecd76dd634f099ea172583864fa2d0e`를 읽고 기존 Windows 환경(Python 3.12.6, TensorFlow 2.20.0, Keras 3.15.1, CPU)에서 실제 학습 2,000명·검증 500명 입력을 생성했다. 두 모델 각각 seed 42·batch 64·최대 3 epochs·patience 10으로 실행했다. 고객 입력은 91차원, 시퀀스는 최대 60시점×65차원이다. 최종 테스트 고객은 제외했다.

전처리 가상 검사, 실제 배열·분할 검사, 양쪽 관측 조건의 직접 손실 gradient, GRU 패딩 불변성, 최고점 파일 저장·재로딩·예측 일치가 통과했다. 상세 결과는 기준 보고서 31절과 `smoke_20261105/RESULTS.md`를 참고한다. 이 점수는 모델 순위나 후보 탈락에 사용하지 않는다.

수정: Windows 임시 폴더 정리 전 NPZ 명시적 닫기, 검증값 변경에 대한 학습 전처리 통계 불변성 검사, 재로딩 가능한 모듈 수준 사용자 정의 객체와 `load_checkpoint`, 실제 저장 파일 예측 비교를 추가했다. 입력 범위·학습 설정은 확대하지 않았다.

별도 Python 프로세스에서 모델을 읽을 때 이 폴더를 모듈 검색 경로에 두고 다음처럼 사용한다.

```python
from train_smoke import load_checkpoint
model = load_checkpoint(r"실제_실행_폴더\gru\best.keras")
# GRU 입력: [sequence_float32, lengths_int32, customer_static_float32]
# MLP 입력: customer_static_float32
```

프로세스 RSS는 외부에서 0.1초 간격으로도 샘플링했다. Windows venv 실행 파일은 실제 인터프리터를 자식으로 실행하므로 외부 수치는 프로세스 트리 기준을 사용한다. 모델별 내부 RSS는 같은 프로세스에 앞선 모델 할당이 남을 수 있어 격리 비교가 아니다. 첫 epoch는 그래프 준비 비용이 포함된다. GPU 메모리와 본 반복 비용은 측정하지 않았다.

## 전체 개발 데이터 관찰 학습 — 2026-11-05

학습 120,023명·검증 40,008명의 새 입력과 실제 단계별 Notebook 실행 결과는 [full_dev_20261105](full_dev_20261105/README.md)에 보존했습니다. MLP 13 epochs(최고 3), GRU 15 epochs(최고 5), 별도 프로세스 재로딩과 기록상 patience 3·5·10 비교를 완료했습니다. 최종 테스트·7개×3회·추가 튜닝·우승 선정은 실행하지 않았습니다. 상세 기준은 누적 보고서 33절입니다.

