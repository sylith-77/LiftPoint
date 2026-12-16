<p align="center">
  <a href="docs/images/readme-banner.png"><img src="docs/images/readme-banner.png" width="100%" alt="LiftPoint · 문자 발송에 따른 구매확률 증가분 추정과 발송 대상 선정"></a>
</p>

<p align="center">마케팅 담당자가 <b>문자 한 통으로 구매 가능성이 얼마나 달라질지</b>를 기준으로 발송 대상을 고릅니다.<br>같은 고객의 미발송·발송 구매확률을 추정하고 두 정책의 선정 결과를 비교합니다.</p>

<p align="center">
  <a href="https://liftpoint-sylith-77.streamlit.app/"><img src="https://img.shields.io/badge/%EC%84%9C%EB%B9%84%EC%8A%A4%20%EC%97%B4%EA%B8%B0-0969DA?style=for-the-badge" height="31" alt="서비스 열기"></a>
  <a href="docs/LiftPoint_report.pdf"><img src="https://img.shields.io/badge/%EB%B3%B4%EA%B3%A0%EC%84%9C%20PDF-0A7768?style=for-the-badge" height="31" alt="보고서 PDF"></a>
  <a href="incrementalvalue/baseline_v1/final_20261105/executed/46_final_test_repair.attempt_002.ipynb"><img src="https://img.shields.io/badge/Notebook-475569?style=for-the-badge" height="31" alt="Notebook"></a>
  <a href="docs/EXPERIMENTS.md"><img src="https://img.shields.io/badge/%EC%8B%A4%ED%97%98%20%EA%B8%B0%EB%A1%9D-475569?style=for-the-badge" height="31" alt="실험 기록"></a>
</p>

<h2 align="center">핵심 성과</h2>

<p align="center">
  <a href="docs/images/readme-results.png"><img src="docs/images/readme-results.png" width="100%" alt="딥러닝 7종 비교. 테스트 40,008명 중 12,002명 선정. MLP 선정 이득 1.9564%p. DL−ML 차이 +0.4501%p의 95% 신뢰구간은 0 포함"></a>
</p>

<details>
<summary><b>선정 이득의 정의와 95% 신뢰구간</b></summary>

**선정 이득**은 선정 고객의 발송군 구매율에서 미발송군 구매율을 뺀 뒤, 전체 고객의 같은 차이를 다시 뺀 값입니다. 발송 인원이 같을 때 고객을 골라 보내는 정책이 얼마나 유리한지를 이 지표로 비교했습니다.

전체 고객의 발송군과 미발송군 구매율 차이는 3.3239%p였습니다. 아래 수치는 같은 고객 40,008명을 대상으로 각 정책이 12,002명씩 고른 결과입니다.

| 고정한 정책 | 선정군 구매율 차이 | 선정 이득 | 선정 이득의 95% 신뢰구간 | 관측 BCE |
|---|---:|---:|---:|---:|
| MLP 기준형 | 5.2803%p | **1.9564%p** | [0.4948, 3.4588]%p | 0.542673 |
| 로지스틱 회귀 | 4.8303%p | **1.5064%p** | [0.0493, 3.0505]%p | 0.548940 |

두 정책에 같은 고객 표본을 적용한 paired bootstrap 2,000회에서 **딥러닝 − 머신러닝은 +0.4501%p, 95% 신뢰구간은 [−1.0374, +1.8991]%p**였습니다. 차이는 반올림 전 값으로 계산했습니다. 구간에 0이 포함되므로 딥러닝의 우위도, 두 정책의 동등성도 입증되지 않았습니다.

</details>

<h2 align="center">문제 정의와 주요 기능</h2>

<p align="center">
  <a href="docs/images/readme-features.png"><img src="docs/images/readme-features.png" width="100%" alt="미발송 p0와 발송 p1의 차이로 순위를 매겨 같은 수의 고객을 고른 뒤 두 정책을 비교"></a>
</p>

<details>
<summary><b>구매확률과 예상 증가분의 차이</b></summary>

이미 구매할 가능성이 높은 고객은 문자를 받지 않아도 살 수 있습니다. LiftPoint는 마케팅 담당자가 발송 인원을 정해 두고, **문자 한 통이 구매 결정에 미칠 것으로 예상되는 차이**를 기준으로 고객을 고르는 과정을 보여 줍니다.

일반적인 구매 예측은 고객이 구매할 확률을 추정합니다. **Uplift Modeling**은 같은 고객이 문자를 받는 경우와 받지 않는 경우를 각각 추정합니다. 두 값을 빼면 발송으로 구매확률이 얼마나 달라질지 예상할 수 있습니다.

한 사람이 두 상황을 동시에 경험할 수는 없습니다. 고객별 차이는 모델의 추정값입니다. 정책의 성과는 실제 발송군과 미발송군의 **집단 구매율**로 검증했습니다.

</details>

<h2 align="center">문자 발송 대상 선정과 검증</h2>

<p align="center">
  <a href="docs/screens/selection.png"><img src="docs/screens/selection.png" width="800" alt="LiftPoint 문자 발송 대상 선정 화면. 모델 선택, 발송 인원, 익명 고객별 미발송·발송 구매확률과 예상 증가분"></a>
</p>

첫 번째 고객은 문자 발송 시 구매확률이 <strong>66.17%</strong>로 두 번째 고객의 <strong>77.72%</strong>보다 낮습니다. 하지만 미발송 대비 증가분은 **49.19%p**로 두 번째 고객의 **45.34%p**보다 큽니다. 이 차이가 순위를 결정합니다.

<details>
<summary><b>화면의 p0, p1과 선정 점수 읽기</b></summary>

| 화면에서 읽는 값 | 의미 | 위 화면의 1위 고객 |
|---|---|---:|
| p0 | 문자를 보내지 않을 때의 구매확률 | 16.98% |
| p1 | 문자를 보낼 때의 구매확률 | 66.17% |
| **p1 − p0** | 발송 대상 선정 점수 | **+49.19%p** |

**문자 발송 대상 선정**에서 모델을 고르고 ‘선정 결과 보기’를 누르면 상위 약 30%를 선정합니다. 익명 ID를 검색하면 선정 여부와 두 확률을 볼 수 있습니다. **확정된 최종 검증 결과**에서는 두 정책의 집계와 불확실성을 비교합니다. 앱은 고정된 테스트 고객을 사용하며 실제 문자를 발송하지 않습니다.

</details>

<table>
  <tr><th width="50%">대표 모델과 선정 인원 확인</th><th width="50%">확정된 최종 검증 결과와 신뢰구간</th></tr>
  <tr>
    <td align="center" valign="top"><a href="docs/assets/report_revision_20261203/public_intro.jpg"><img src="docs/assets/report_revision_20261203/public_intro.jpg" width="100%" alt="대표 모델과 선정 인원 확인"></a></td>
    <td align="center" valign="top"><a href="docs/screens/results.png"><img src="docs/screens/results.png" width="100%" alt="확정된 최종 검증 결과와 신뢰구간"></a></td>
  </tr>
</table>

<h2 align="center">기술 스택과 시스템 구조</h2>

<p align="center">
  <a href="docs/images/readme-stack.png"><img src="docs/images/readme-stack.png" width="100%" alt="pandas와 NumPy로 입력 구성, TensorFlow와 scikit-learn으로 두 조건의 구매확률 추정, Streamlit에서 저장 결과 재생"></a>
</p>

<details>
<summary><b>직접 구현한 입력 처리와 학습 방식</b></summary>

개인 프로젝트로 입력 설계부터 모델 정의, 검증 기준 수립, 대표 선정과 테스트, 저장 예측을 재생하는 Streamlit 앱까지 구현했습니다.

X5 RetailHero의 연락 전 구매 이력과 발송·구매 여부를 사용했습니다. 상품마다 영수증 총액이 반복돼 그대로 더하면 상품을 많이 산 고객의 지출이 부풀었습니다. 영수증별로 금액과 포인트를 한 번만 반영하고, 의미가 분명하지 않은 고객 날짜와 수량은 제외했습니다.

- **고객 요약 91개**로 최근 활동과 구매 습관을 표현했습니다. MLP와 머신러닝 모델은 이 요약을 사용했습니다.
- **최근 영수증 최대 60건 × 65개 값**과 빈 자리를 구분하는 마스크를 만들어 순서 정보를 처리하는 모델과 비교했습니다.
- 발송 여부와 구매 여부를 함께 고려해 나눈 학습 **120,023명**·검증 **40,008명**·테스트 **40,008명**을 유지했습니다. 결측값 대체와 스케일링 기준은 학습 고객에서만 구했습니다.

TensorFlow/Keras로 고객 특성을 함께 학습한 뒤 p0와 p1을 따로 출력하도록 설계했습니다. 각 고객이 실제로 경험한 조건에 해당하는 출력만 구매 여부와 비교해 이진 교차 엔트로피(BCE)를 계산했습니다.

Streamlit 앱은 기본적으로 고정 테스트 고객의 저장 예측을 읽습니다. 모델을 직접 실행하는 모드는 해당 환경에서 예측값과 선정 집합을 재현하는 검사를 통과해야 사용할 수 있습니다. 고객을 조회하거나 모델을 변경해도 실제 문자는 발송되지 않습니다.

</details>

<h2 align="center">실험과 기술 선택</h2>

<p align="center">
  <a href="docs/images/readme-decisions.png"><img src="docs/images/readme-decisions.png" width="100%" alt="첫 시드에서 개선된 Dropout이 다른 시드에서 하락. 4개 구성의 평균으로 MLP 기준형을 고르고 로지스틱 회귀와 비교"></a>
</p>

<details>
<summary><b>딥러닝 7종 비교와 배치 로더의 셔플 문제</b></summary>

| 고객 이력을 읽는 방식 | 모델별 검증 선정 이득 · seed 42 |
|---|---|
| 고객 요약 | MLP 3.0315%p |
| 순환 신경망 | SimpleRNN 3.0811%p · LSTM 2.6616%p · **GRU 3.1456%p** · BiLSTM 2.6559%p |
| 합성곱 | 1D CNN 2.3290%p · TCN 2.7358%p |

전체 입력을 읽는 과정에서 배치 로더가 이미 데이터를 읽기 시작한 뒤 셔플 순서를 바꾸는 문제가 발견됐습니다. 최초 생성 시점과 스레드가 멈춘 에포크 종료 시점에만 순서를 정하도록 수정했습니다. 첫 MLP 실행은 무효로 남기고 [두 번째 실행](incrementalvalue/baseline_v1/full_dev_20261105/executed/06_observation_mlp.attempt_002.ipynb)을 사용했습니다.

</details>

<details>
<summary><b>GRU·MLP 튜닝, 3개 시드 재확인과 머신러닝 대표 선정</b></summary>

GRU의 유닛을 32개에서 16개로, MLP의 첫 층을 64개에서 32개로 줄이는 조건과 공통 층 뒤에 Dropout 0.2를 적용하는 조건을 각각, 또 함께 비교했습니다. 첫 시드에서는 GRU 유닛 축소가 +0.1707%p, MLP Dropout이 +0.4188%p 개선됐습니다.

MLP에 Dropout을 적용한 효과는 추가 시드에서 **+0.1419%p와 −0.6965%p**로 방향이 달랐습니다. 최종 후보 네 구성만 세 시드의 평균으로 다시 비교했습니다.

| 검증 선정 이득 평균 | MLP 기준형 | MLP Dropout | GRU 유닛 축소 | SimpleRNN |
|---|---:|---:|---:|---:|
| 시드 42·2026·3407 | **3.4192%p** | 3.3739%p | 3.1537%p | 2.8082%p |

평균이 가장 높은 MLP 기준형을 선택했습니다. 실제 테스트에는 미리 정한 seed 42의 3번째 에포크 파일을 썼습니다. 이 단일 파일의 검증 선정 이득은 3.0315%p입니다.

### 3. 같은 고객 요약으로 머신러닝과 비교

scikit-learn으로 발송군과 미발송군의 분류기를 따로 학습하는 T-learner를 구현했습니다. 로지스틱 회귀 두 설정과 HistGradientBoosting 두 설정 중 검증 선정 이득이 가장 높은 **로지스틱 회귀 C=0.1**을 선택했습니다. 두 대표 모델과 전처리, 선정 규칙을 고정한 뒤 테스트를 열었습니다.

</details>

<h2 align="center">튜닝에서 고정 테스트까지</h2>

<table>
  <tr><th width="50%">유닛 축소와 Dropout 적용 전후</th><th width="50%">시드별 MLP Dropout 효과</th></tr>
  <tr>
    <td align="center" valign="top"><a href="incrementalvalue/baseline_v1/tuning1_20261105/factorial_changes.svg"><img src="incrementalvalue/baseline_v1/tuning1_20261105/factorial_changes.svg" width="100%" alt="유닛 축소와 Dropout 적용 전후"></a></td>
    <td align="center" valign="top"><a href="incrementalvalue/baseline_v1/mlp_seed_repeat_20261105/paired_seed_differences.svg"><img src="incrementalvalue/baseline_v1/mlp_seed_repeat_20261105/paired_seed_differences.svg" width="100%" alt="시드별 MLP Dropout 효과"></a></td>
  </tr>
</table>

첫 시드에서 MLP에 Dropout을 적용하자 선정 이득이 **0.4188%p** 높아졌습니다. 다른 시드에서 개선 방향이 달라져 최종 구성은 **3개 시드 평균**으로 골랐습니다.

<table>
  <tr><th width="50%">두 대표 모델의 고정 테스트 비교</th><th width="50%">같은 고객을 2,000회 재표집한 선정 이득 차이</th></tr>
  <tr>
    <td align="center" valign="top"><a href="incrementalvalue/baseline_v1/final_20261105/final_test_comparison.svg"><img src="incrementalvalue/baseline_v1/final_20261105/final_test_comparison.svg" width="100%" alt="두 대표 모델의 고정 테스트 비교"></a></td>
    <td align="center" valign="top"><a href="incrementalvalue/baseline_v1/final_20261105/final_evaluation/attempt_002/bootstrap_difference.svg"><img src="incrementalvalue/baseline_v1/final_20261105/final_evaluation/attempt_002/bootstrap_difference.svg" width="100%" alt="같은 고객을 2,000회 재표집한 선정 이득 차이"></a></td>
  </tr>
</table>

<h2 align="center">최종 판단과 한계</h2>

MLP 기준형의 선정 이득은 **1.9564%p**, 로지스틱 회귀는 **1.5064%p**였습니다. 두 정책의 차이는 **+0.4501%p**이지만 95% 신뢰구간 **[−1.0374, +1.8991]%p**에 0이 포함됩니다. 이 결과만으로 딥러닝을 우선 채택할 근거는 충분하지 않습니다.

<details>
<summary><b>이 실험에서 확인할 수 없는 것</b></summary>

이 구간은 고정한 정책의 고객 표본 불확실성만 보여 줍니다. 후보 선택과 학습 변동까지 포함하지 않습니다. 초기 탐색에 테스트 고객이 포함된 이력이 있고, 정확한 발송 시각·결과 관찰 기간·배정 절차도 확인되지 않았습니다. 실제 캠페인의 추가 매출은 측정하지 않았습니다.

</details>

<h2 align="center">자료와 실행 방법</h2>

[개정 종합 보고서 PDF](docs/LiftPoint_report.pdf) · [개정 원문](docs/IncrementalValue_project_report_2026-11-05.md) · [실행 및 데이터 안내](docs/RUN_AND_DATA.md) · [기존 검증 기록](docs/VERIFICATION.md)

<details>
<summary><b>모델별 실험, 테스트 Notebook과 서비스 코드</b></summary>

| 확인할 내용 | 원본 기록 |
|---|---|
| 입력과 학습 | [전체 입력 구성 Notebook](incrementalvalue/baseline_v1/full_dev_20261105/executed/01_build_full_inputs.attempt_001.ipynb) · [7종 성적표](incrementalvalue/baseline_v1/seed42_baseline_20261105/seed42_scorecard.csv) · [튜닝](incrementalvalue/baseline_v1/tuning1_20261105/tuning_scorecard.csv) · [전체 실험 색인](docs/EXPERIMENTS.md) |
| 모델 선정 | [딥러닝 결선](incrementalvalue/baseline_v1/final_20261105/dl_configuration_summary.csv) · [머신러닝 비교](incrementalvalue/baseline_v1/final_20261105/ml_scorecard.csv) · [선정 기준과 고정 파일](incrementalvalue/baseline_v1/final_20261105/freeze_manifest.json) |
| 테스트 | [실행 Notebook](incrementalvalue/baseline_v1/final_20261105/executed/46_final_test_repair.attempt_002.ipynb) · [성적표](incrementalvalue/baseline_v1/final_20261105/final_evaluation/attempt_002/test_scorecard.csv) · [신뢰구간](incrementalvalue/baseline_v1/final_20261105/final_evaluation/attempt_002/bootstrap_intervals.csv) |
| 서비스 | [화면](streamlit_app.py) · [선정 순위](selection.py) · [추론](inference.py) · [저장 결과 재현 검사](verify_reproduction.py) |

</details>

<details>
<summary><b>Python 환경과 공개 번들로 실행</b></summary>

**Python 3.12 · 저장소 루트에서 실행**합니다. 공개 앱은 휴면 상태일 수 있습니다. 기본 모드는 저장소에 포함한 공개 ZIP에서 예측을 읽습니다.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
$env:LIFTPOINT_BUNDLE_PATH = 'private_artifacts/liftpoint-v1.zip'
$env:LIFTPOINT_BUNDLE_SHA256 = '0667d1c8025c745f66713171faf121e3b905c4f69a9febe119ff6d1de02ffc62'
.\.venv\Scripts\python.exe -m streamlit run streamlit_app.py
```

실제 모델 추론은 해당 환경에서 재현 검사를 통과한 뒤 활성화됩니다. 원자료 전체와 학습·검증 배열, 전체 시퀀스는 포함하지 않습니다. 이전 실험의 프로젝트명은 **Incremental Value**입니다.

</details>
