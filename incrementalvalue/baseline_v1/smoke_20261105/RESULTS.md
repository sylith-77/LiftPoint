# Incremental Value 축소 기본안 실제 실행 점검

실행 원본 커밋: `e29924486ecd76dd634f099ea172583864fa2d0e`

학습 2,000명·검증 500명, 시퀀스 최대 60시점, seed 42·batch 64·최대 3 epochs·patience 10. 실행 점검이며 후보 순위·탈락 근거가 아니다. 최종 테스트 제외.

## 입력

- 고객 요약: [2500, 91]
- 시퀀스: [2500, 60, 65]
- 학습 고객에서만 연령 대체·분류 사전·스케일러 적합. 검증값 변경 시 적합 결과 불변 검사 통과.

### 시퀀스 변수 (정확한 순서)

amount, receipt_count, regular_received, express_received, regular_used, express_used, regular_used_flag, express_used_flag, product_rows, unique_products, own_share, known_brands, top_known_brand_share, unknown_brand_share, all_brands_unknown, category_share_034aca0659, category_share_14d373dff5, category_share_15e7af62dd, category_share_1d2939ba1d, category_share_26ae5a7da8, category_share_2ede06c1ee, category_share_35642addd4, category_share_36bd2cad67, category_share_3ef03403a0, category_share_3f9010c11e, category_share_4202626fcb, category_share_428e08386e, category_share_52f13dac0c, category_share_63852cb2ab, category_share_6b4ae3f25d, category_share_6f624f4be0, category_share_703f4b6eb0, category_share_70ac384d6a, category_share_749c619457, category_share_79666b6e44, category_share_825fe699ab, category_share_8a277809e5, category_share_91fb12a54a, category_share_93073a7304, category_share_a2963967ff, category_share_a49a930a49, category_share_a75f1bad01, category_share_ad2b2e17d2, category_share_b0c4967fce, category_share_be86806c6b, category_share_c2a3ea8d5e, category_share_c3d6b407d9, category_share_c6e84cdac8, category_share_d283080a93, category_share_de6f3b925a, category_share_e8705574ff, category_share_ed2ad1797c, category_share_f2333c90fb, category_share_f93982269d, category_share_f980df59e1, category_share_fb3d79909e, category_share_fb84f08028, category_share_MISSING, category_share_UNSEEN, same_store, store_comparison_unknown, new_store, gap_days, first_observed, event_age_days

### 고객 변수 (정확한 순서)

age, age_unknown, gender_F, gender_M, gender_U, receipt_count, amount_total, amount_mean, amount_max, amount_std, recency_days, first_observed_age_days, history_span_days, gap_mean, gap_median, gap_std, gap_count, gap_none, regular_received, express_received, regular_used, express_used, regular_use_count, express_use_count, regular_use_share, express_use_share, regular_use_none, express_use_none, product_rows, unique_products, own_share, known_brands, top_known_brand_share, unknown_brand_share, all_brands_unknown, category_share_034aca0659, category_share_14d373dff5, category_share_15e7af62dd, category_share_1d2939ba1d, category_share_26ae5a7da8, category_share_2ede06c1ee, category_share_35642addd4, category_share_36bd2cad67, category_share_3ef03403a0, category_share_3f9010c11e, category_share_4202626fcb, category_share_428e08386e, category_share_52f13dac0c, category_share_63852cb2ab, category_share_6b4ae3f25d, category_share_6f624f4be0, category_share_703f4b6eb0, category_share_70ac384d6a, category_share_749c619457, category_share_79666b6e44, category_share_825fe699ab, category_share_8a277809e5, category_share_91fb12a54a, category_share_93073a7304, category_share_a2963967ff, category_share_a49a930a49, category_share_a75f1bad01, category_share_ad2b2e17d2, category_share_b0c4967fce, category_share_be86806c6b, category_share_c2a3ea8d5e, category_share_c3d6b407d9, category_share_c6e84cdac8, category_share_d283080a93, category_share_de6f3b925a, category_share_e8705574ff, category_share_ed2ad1797c, category_share_f2333c90fb, category_share_f93982269d, category_share_f980df59e1, category_share_fb3d79909e, category_share_fb84f08028, category_share_MISSING, category_share_UNSEEN, unique_stores, dominant_store_share, store_switch_share, store_switch_unknown, recent30_receipts, recent30_amount, recent30_none, previous30_receipts, previous30_amount, previous30_none, delta30_receipts, delta30_amount

## 실제 명령

### checks

```powershell
C:\Users\human-09\Documents\ChatGPT\DL\.local\incrementalvalue-venv\Scripts\python.exe C:\Users\human-09\Documents\ChatGPT\DL\.local\restart_v1_smoke_20261105\code\check_preprocessing.py --split C:\Users\human-09\Documents\ChatGPT\DL\.local\incrementalvalue_inputs\project_inputs\customer_split.csv
```

wall: 10.316초; sampled process-tree RSS: 338.47 MiB

### build

```powershell
C:\Users\human-09\Documents\ChatGPT\DL\.local\incrementalvalue-venv\Scripts\python.exe C:\Users\human-09\Documents\ChatGPT\DL\.local\restart_v1_smoke_20261105\code\build_inputs.py --data-dir C:\Users\human-09\Documents\ChatGPT\DL\data\raw --split C:\Users\human-09\Documents\ChatGPT\DL\.local\incrementalvalue_inputs\project_inputs\customer_split.csv --output C:\Users\human-09\Documents\ChatGPT\DL\.local\restart_v1_smoke_20261105\inputs --train-limit 2000 --validation-limit 500
```

wall: 232.640초; sampled process-tree RSS: 438.22 MiB

### train

```powershell
C:\Users\human-09\Documents\ChatGPT\DL\.local\incrementalvalue-venv\Scripts\python.exe C:\Users\human-09\Documents\ChatGPT\DL\.local\restart_v1_smoke_20261105\code\train_smoke.py --inputs C:\Users\human-09\Documents\ChatGPT\DL\.local\restart_v1_smoke_20261105\inputs --output C:\Users\human-09\Documents\ChatGPT\DL\.local\restart_v1_smoke_20261105\runs --epochs 3 --patience 10 --batch-size 64 --seed 42
```

wall: 37.001초; sampled process-tree RSS: 647.55 MiB

## 환경

{
  "executable": "C:\\Users\\human-09\\Documents\\ChatGPT\\DL\\.local\\incrementalvalue-venv\\Scripts\\python.exe",
  "python": "3.12.6 (tags/v3.12.6:a4a2d2b, Sep  6 2024, 20:11:23) [MSC v.1940 64 bit (AMD64)]",
  "platform": "Windows-10-10.0.19045-SP0",
  "packages": {
    "tensorflow": "2.20.0",
    "keras": "3.15.1",
    "numpy": "2.5.4",
    "pandas": "2.2.3",
    "scikit-learn": "1.8.0",
    "psutil": "7.1.3"
  }
}

## 모델별 결과

| 모델 | epoch 시간(초) | fit 총시간(초) | 최고 epoch | 최고 Uplift@30% | sampled in-process RSS(MiB) |
|---|---|---:|---:|---:|---:|
| mlp | 5.108, 0.347, 0.353 | 6.269 | 3 | 12.6833%p | 406.83 |
| gru | 10.113, 1.062, 1.008 | 12.609 | 2 | 14.5348%p | 637.09 |

## 검증

{
  "status": "passed",
  "input_checks": [
    "fixed split hash",
    "2000 train and 500 validation",
    "zero final test customers",
    "forbidden variables absent",
    "unique feature names",
    "finite arrays",
    "zero padded inputs",
    "category shares sum to one",
    "training scaled means near zero"
  ],
  "models": {
    "mlp": {
      "fresh_process_reload_max_abs_error": 0.0,
      "overall_metric_manual_check": "passed",
      "selected_treated_buyers": 29,
      "selected_control_buyers": 30,
      "selected": 150,
      "selected_treated": 62,
      "selected_control": 88,
      "uplift_at_30": 0.12683284282684326,
      "whole_population_uplift": 0.1040915846824646,
      "selection_gain": 0.022741258144378662,
      "estimated_additional_buyers": 19.02492642402649
    },
    "gru": {
      "fresh_process_reload_max_abs_error": 0.0,
      "overall_metric_manual_check": "passed",
      "selected_treated_buyers": 40,
      "selected_control_buyers": 31,
      "selected": 150,
      "selected_treated": 73,
      "selected_control": 77,
      "uplift_at_30": 0.14534780383110046,
      "whole_population_uplift": 0.1040915846824646,
      "selection_gain": 0.041256219148635864,
      "estimated_additional_buyers": 21.80217057466507
    }
  },
  "sequence_shape": [
    2500,
    60,
    65
  ],
  "static_shape": [
    2500,
    91
  ],
  "selected_train_ids_sha256": "a5687bd51c3fdb88aa1ed0fdf20004fe78e5598cbb5b57c997023157fbba89e7",
  "selected_validation_ids_sha256": "fdc5561d578394d21fb5c14b7cf07dae165cd758856a03d32e429d4ea5cfe7ac"
}

## 수정 이유

- check_preprocessing.py: explicitly close NPZ before TemporaryDirectory cleanup; initial Windows WinError 32 failure preserved as a failure record.
- check_preprocessing.py: perturb validation age/amount/points and require identical training fitted median/vocabulary/scalers.
- train_smoke.py: module-level serializable loss and LengthMask plus load_checkpoint helper.
- train_smoke.py: direct loss output and actual output-head bias gradients checked for both treatment conditions.
- train_smoke.py: reload best.keras, compare complete validation predictions with in-memory restored best; verify metric and GRU masking again.
- verify_results.py: fresh-process reload, fixed split/no-test and actual array checks, manual overall metric verification.
- run_stage.py: exact command/versions/code hashes and 0.1-second process-tree RSS sampling; no model/input scope expansion.

## 측정 한계

- Only 2000 train/500 validation, 1 seed and 3 epochs; not evidence for model ranking or candidate elimination.
- CPU only; no GPU memory measurement. RSS includes interpreter/framework/data and is sampled, not guaranteed peak.
- The Windows venv launcher spawns the actual interpreter; outer memory reporting uses process-tree RSS, not launcher-only RSS.
- MLP/GRU run in one process; model-level RSS includes allocations retained from earlier work. This is not isolated memory comparison.
- Epoch time includes built-in validation and full custom validation prediction; checkpoint time excluded from per-epoch callback but included in fit total.
- tracemalloc measures Python allocations, omits most framework-native memory and adds timing overhead.
- NumPy 2.5.4/pandas 2.2.3 emit timedelta DeprecationWarnings; current operations and boundary checks passed, dependencies unchanged.
- Patience 10 never triggered because maximum epochs was 3; patience 3/5/10 comparison not performed.
- CNN/TCN mask validation, full repeat comparison, tuning and final test not executed.

## 전체 산출물 경로

- `C:\Users\human-09\Documents\ChatGPT\DL\.local\restart_v1_smoke_20261105\execution_summary.json`
- `C:\Users\human-09\Documents\ChatGPT\DL\.local\restart_v1_smoke_20261105\failure_record.json`
- `C:\Users\human-09\Documents\ChatGPT\DL\.local\restart_v1_smoke_20261105\RESULTS.md`
- `C:\Users\human-09\Documents\ChatGPT\DL\.local\restart_v1_smoke_20261105\run_stage.py`
- `C:\Users\human-09\Documents\ChatGPT\DL\.local\restart_v1_smoke_20261105\source_provenance.json`
- `C:\Users\human-09\Documents\ChatGPT\DL\.local\restart_v1_smoke_20261105\summarize.py`
- `C:\Users\human-09\Documents\ChatGPT\DL\.local\restart_v1_smoke_20261105\verification.json`
- `C:\Users\human-09\Documents\ChatGPT\DL\.local\restart_v1_smoke_20261105\verify_results.py`
- `C:\Users\human-09\Documents\ChatGPT\DL\.local\restart_v1_smoke_20261105\code\build_inputs.py`
- `C:\Users\human-09\Documents\ChatGPT\DL\.local\restart_v1_smoke_20261105\code\check_preprocessing.py`
- `C:\Users\human-09\Documents\ChatGPT\DL\.local\restart_v1_smoke_20261105\code\metrics.py`
- `C:\Users\human-09\Documents\ChatGPT\DL\.local\restart_v1_smoke_20261105\code\README.md`
- `C:\Users\human-09\Documents\ChatGPT\DL\.local\restart_v1_smoke_20261105\code\train_smoke.py`
- `C:\Users\human-09\Documents\ChatGPT\DL\.local\restart_v1_smoke_20261105\inputs\customers.npz`
- `C:\Users\human-09\Documents\ChatGPT\DL\.local\restart_v1_smoke_20261105\inputs\manifest.json`
- `C:\Users\human-09\Documents\ChatGPT\DL\.local\restart_v1_smoke_20261105\inputs\sequence.npy`
- `C:\Users\human-09\Documents\ChatGPT\DL\.local\restart_v1_smoke_20261105\logs\build.log`
- `C:\Users\human-09\Documents\ChatGPT\DL\.local\restart_v1_smoke_20261105\logs\build_execution.json`
- `C:\Users\human-09\Documents\ChatGPT\DL\.local\restart_v1_smoke_20261105\logs\checks.log`
- `C:\Users\human-09\Documents\ChatGPT\DL\.local\restart_v1_smoke_20261105\logs\checks_execution.json`
- `C:\Users\human-09\Documents\ChatGPT\DL\.local\restart_v1_smoke_20261105\logs\train.log`
- `C:\Users\human-09\Documents\ChatGPT\DL\.local\restart_v1_smoke_20261105\logs\train_execution.json`
- `C:\Users\human-09\Documents\ChatGPT\DL\.local\restart_v1_smoke_20261105\runs\gru\best.keras`
- `C:\Users\human-09\Documents\ChatGPT\DL\.local\restart_v1_smoke_20261105\runs\gru\history.json`
- `C:\Users\human-09\Documents\ChatGPT\DL\.local\restart_v1_smoke_20261105\runs\gru\summary.json`
- `C:\Users\human-09\Documents\ChatGPT\DL\.local\restart_v1_smoke_20261105\runs\gru\validation_predictions.npz`
- `C:\Users\human-09\Documents\ChatGPT\DL\.local\restart_v1_smoke_20261105\runs\mlp\best.keras`
- `C:\Users\human-09\Documents\ChatGPT\DL\.local\restart_v1_smoke_20261105\runs\mlp\history.json`
- `C:\Users\human-09\Documents\ChatGPT\DL\.local\restart_v1_smoke_20261105\runs\mlp\summary.json`
- `C:\Users\human-09\Documents\ChatGPT\DL\.local\restart_v1_smoke_20261105\runs\mlp\validation_predictions.npz`
- `C:\Users\human-09\Documents\ChatGPT\DL\.local\restart_v1_smoke_20261105\execution_summary.json`
- `C:\Users\human-09\Documents\ChatGPT\DL\.local\restart_v1_smoke_20261105\RESULTS.md`
