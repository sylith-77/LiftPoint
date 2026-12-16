"""Build local display summaries from recorded receipts; never fit or evaluate.

The model input remains untouched. This one-time command recovers original-unit
display values from the same raw CSV and proves that their frozen float32
transforms exactly match the five corresponding final input columns.
No assignment, target, individual probability, or customer identifier is logged.
"""
from pathlib import Path
import argparse
import hashlib
import io
import json
import sys
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from artifacts import (
    FREEZE_SHA256, SUMMARY_FIELDS, _validate_input, artifact_paths,
    environment_metadata, load_config, read_json, require, sha256,
)

DAY_NS = 86_400_000_000_000
REF_NS = np.datetime64('2019-03-19T00:00:00', 'ns').astype(np.int64)


class HashingReader(io.RawIOBase):
    """Hash raw CSV bytes during the single pandas scan."""
    def __init__(self, stream):
        self.stream = stream
        self.digest = hashlib.sha256()
        self.bytes_read = 0

    def readable(self):
        return True

    def readinto(self, buffer):
        count = self.stream.readinto(buffer)
        if count:
            self.digest.update(memoryview(buffer)[:count])
            self.bytes_read += count
        return count


def frozen_retransform(summaries, static, names, train):
    """Apply the original vector StandardScaler path with restored attributes.

    NumPy's scalar float32 promotion is different from broadcasting the original
    float64 mean/scale vectors, so scalar arithmetic must not replace transform.
    """
    scaled_columns = list(train['static_scaled_columns'])
    require(all(field in scaled_columns for field in SUMMARY_FIELDS), 'Display field is absent from frozen scaler')
    indices = [scaled_columns.index(field) for field in SUMMARY_FIELDS]
    scaler = StandardScaler()
    scaler.mean_ = np.asarray(train['static_scaler_mean'], dtype=np.float64)[indices]
    scaler.scale_ = np.asarray(train['static_scaler_scale'], dtype=np.float64)[indices]
    scaler.var_ = scaler.scale_ ** 2
    scaler.n_features_in_ = len(indices)
    require(np.isfinite(scaler.mean_).all() and (scaler.scale_ > 0).all(), 'Invalid frozen transform parameters')
    raw_float32 = np.column_stack([summaries[field] for field in SUMMARY_FIELDS]).astype(np.float32)
    transformed = scaler.transform(raw_float32)
    differences = {}
    for i, field in enumerate(SUMMARY_FIELDS):
        original = static[:, names.index(field)]
        differences[field] = float(np.max(np.abs(transformed[:, i] - original)))
        require(np.array_equal(transformed[:, i], original), 'Frozen display-summary retransform mismatch: ' + field)
    return differences


def build_summaries(config):
    started = time.perf_counter()
    p = artifact_paths(config)
    ids, static, names, _ = _validate_input(config, p)
    train = read_json(p['preprocessing'])
    require(pd.Timestamp(train['reference']) == pd.Timestamp('2019-03-19 00:00:00'), 'Unexpected fixed reference')
    source_path = Path(__file__).resolve()
    source_hash = sha256(source_path)
    input_hash = sha256(p['customers'])
    preprocessing_hash = sha256(p['preprocessing'])
    raw_path = Path(p['input_meta']['raw_path'])
    require(raw_path.is_file(), 'Recorded raw purchases CSV is unavailable')
    require(not config.summary_dir.exists(), 'Summary directory exists; preserve it and use a fresh configured summary_dir')
    config.summary_dir.mkdir(parents=True, exist_ok=False)
    manifest_path = config.summary_dir / 'manifest.json'
    manifest = {
        'status': 'running', 'purpose': 'original-unit local display summaries only',
        'started_utc': datetime.now(timezone.utc).isoformat(),
        'freeze_sha256': FREEZE_SHA256, 'source_code_sha256': source_hash,
        'input_sha256': input_hash, 'preprocessing_sha256': preprocessing_hash,
        'customer_order_sha256': hashlib.sha256(ids.tobytes()).hexdigest(),
        'summary_fields': list(SUMMARY_FIELDS), 'reference': '2019-03-19 00:00:00',
        'new_model_inputs': 0, 'preprocessing_fit_calls': 0, 'model_fit_calls': 0,
        'performance_evaluations': 0, 'outcomes_or_assignment_read': False,
        'environment': environment_metadata(),
    }
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8')
    try:
        selected = set(ids.tolist())
        positions = {cid: i for i, cid in enumerate(ids)}
        summaries = {name: np.empty(len(ids), dtype=np.float64) for name in SUMMARY_FIELDS}
        seen = set()
        rows_scanned = 0
        selected_rows = 0
        previous_tail = None

        def process(frame):
            nonlocal selected_rows
            frame = frame[frame.client_id.isin(selected)]
            if frame.empty:
                return
            selected_rows += len(frame)
            cids = frame.client_id.to_numpy()
            times = pd.to_datetime(frame.transaction_datetime, errors='raise').to_numpy(dtype='datetime64[ns]').astype(np.int64)
            amounts = frame.purchase_sum.to_numpy(dtype=np.float64)
            txs = frame.transaction_id.to_numpy()
            require(np.isfinite(amounts).all() and (times < REF_NS).all(), 'Invalid receipt amount/time; values suppressed')
            boundaries = np.r_[0, np.flatnonzero(cids[1:] != cids[:-1]) + 1, len(cids)]
            for left, right in zip(boundaries[:-1], boundaries[1:]):
                cid = cids[left]
                require(cid not in seen, 'Customer split across processing calls; identifier suppressed')
                seen.add(cid)
                part = slice(left, right)
                # The final customer_arrays uses np.unique(transaction) and stable
                # timestamp sorting. Keep that exact receipt sum order.
                _, first, inverse = np.unique(txs[part], return_index=True, return_inverse=True)
                ct = times[part]
                ca = amounts[part]
                require(np.array_equal(ct, ct[first][inverse]) and np.array_equal(ca, ca[first][inverse]),
                        'Conflicting repeated receipt fields; customer values suppressed')
                receipt = first[np.argsort(ct[first], kind='stable')]
                rt = ct[receipt]
                ra = ca[receipt]
                index = positions[cid]
                summaries['receipt_count'][index] = len(receipt)
                summaries['amount_total'][index] = ra.sum()
                summaries['recency_days'][index] = (REF_NS - rt[-1]) / DAY_NS
                summaries['recent30_receipts'][index] = ((rt >= REF_NS - 30 * DAY_NS) & (rt < REF_NS)).sum()
                summaries['previous30_receipts'][index] = ((rt >= REF_NS - 60 * DAY_NS) & (rt < REF_NS - 30 * DAY_NS)).sum()

        columns = ['client_id', 'transaction_id', 'transaction_datetime', 'purchase_sum']
        carry = pd.DataFrame(columns=columns)
        with raw_path.open('rb', buffering=0) as stream:
            reader = HashingReader(stream)
            buffered = io.BufferedReader(reader, buffer_size=8 * 1024**2)
            with pd.read_csv(buffered, usecols=columns, dtype={'client_id': str, 'transaction_id': str,
                            'transaction_datetime': str, 'purchase_sum': np.float64}, chunksize=500_000) as chunks:
                for chunk in chunks:
                    rows_scanned += len(chunk)
                    require(chunk.client_id.notna().all() and chunk.transaction_id.notna().all(), 'Missing receipt/customer identifier')
                    current_ids = chunk.client_id.to_numpy()
                    require((current_ids[1:] >= current_ids[:-1]).all(), 'Raw customer ordering changed')
                    if previous_tail is not None:
                        require(previous_tail <= current_ids[0], 'Raw chunk customer ordering changed')
                    previous_tail = current_ids[-1]
                    combined = pd.concat([carry, chunk], ignore_index=True) if len(carry) else chunk
                    complete = combined.client_id.ne(combined.client_id.iloc[-1])
                    process(combined.loc[complete])
                    carry = combined.loc[~complete].copy()
            if len(carry):
                process(carry)
            raw_hash = reader.digest.hexdigest()
            raw_bytes = reader.bytes_read

        require(raw_hash == p['input_meta']['raw_sha256_single_scan'], 'Raw source content differs from fixed final input source')
        require(rows_scanned == p['input_meta']['raw_rows_scanned'], 'Raw row count mismatch')
        require(selected_rows == p['input_meta']['selected_product_rows'], 'Selected raw row count mismatch')
        require(seen == selected and all(np.isfinite(a).all() for a in summaries.values()), 'Missing original-unit customer summaries')
        require(int(summaries['receipt_count'].sum()) == p['input_meta']['aggregation_audit']['receipts'], 'Receipt total mismatch')
        # Save an explicitly unvalidated local draft before the transform check.
        # It is never read by the app. A validator repair can inspect it without
        # another multi-gigabyte raw scan, and failed attempts remain available.
        draft_path = config.summary_dir / 'summaries.raw_draft.npz'
        np.savez_compressed(draft_path, client_id=ids, **summaries)
        draft_record = {'status': 'unvalidated_draft', 'freeze_sha256': FREEZE_SHA256,
                        'input_sha256': input_hash, 'preprocessing_sha256': preprocessing_hash,
                        'source_code_sha256': source_hash, 'original_raw_sha256': raw_hash,
                        'draft_sha256': sha256(draft_path), 'raw_rows_scanned': rows_scanned,
                        'selected_product_rows': selected_rows, 'customer_count': len(ids)}
        (config.summary_dir / 'draft_manifest.json').write_text(json.dumps(draft_record, ensure_ascii=False, indent=2), encoding='utf-8')
        differences = frozen_retransform(summaries, static, names, train)

        require(source_hash == sha256(source_path) and input_hash == sha256(p['customers']) and
                preprocessing_hash == sha256(p['preprocessing']), 'Summary code/input/preprocessing changed during scan')
        output = config.summary_dir / 'summaries.npz'
        np.savez_compressed(output, client_id=ids, **summaries)
        manifest.update({
            'status': 'passed', 'completed_utc': datetime.now(timezone.utc).isoformat(),
            'customer_count': len(ids), 'raw_rows_scanned': rows_scanned, 'raw_bytes_read': raw_bytes,
            'selected_product_rows': selected_rows, 'receipt_total': int(summaries['receipt_count'].sum()),
            'original_raw_sha256': raw_hash, 'summary_sha256': sha256(output),
            'frozen_retransform_max_abs_error_by_field': differences, 'frozen_retransform_exact_match': True,
            'float64_original_units_from_raw': True, 'summary_has_customer_rows_local_only': True,
            'receipt_policy': 'unique transaction_id per customer; stable timestamp sort; amount once per receipt',
            'recent_window': '[reference-30days, reference)',
            'previous_window': '[reference-60days, reference-30days)',
            'seconds': time.perf_counter() - started,
        })
    except Exception as exc:
        manifest.update({'status': 'failed', 'failure_type': type(exc).__name__,
                         'reason': str(exc) if isinstance(exc, ValueError) else 'Summary extraction failed; values suppressed',
                         'seconds': time.perf_counter() - started})
        manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8')
        raise
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8')
    return manifest


def main():
    parser = argparse.ArgumentParser(description='Prepare local original-unit LiftPoint display summaries without fitting/evaluation')
    parser.add_argument('--config', help='Optional local JSON configuration path')
    args = parser.parse_args()
    try:
        result = build_summaries(load_config(args.config))
    except Exception as exc:
        print(json.dumps({'status': 'failed', 'failure_type': type(exc).__name__,
                          'reason': str(exc) if isinstance(exc, ValueError) else 'Summary extraction failed; customer values suppressed'},
                         ensure_ascii=False))
        return 1
    print(json.dumps({'status': result['status'], 'customer_count': result['customer_count'],
                      'frozen_retransform_max_abs_error_by_field': result['frozen_retransform_max_abs_error_by_field'],
                      'seconds': result['seconds']}, ensure_ascii=False))
    return 0


if __name__ == '__main__':
    sys.exit(main())
