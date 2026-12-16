"""Metadata-only deployment inventory; no external transfer or customer output."""
from pathlib import Path
import hashlib
import io
import json
from datetime import datetime
from zoneinfo import ZoneInfo
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
FINAL = ROOT / '.local/restart_v1_final_20261105'
OUT = Path(__file__).resolve().parent


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for part in iter(lambda: stream.read(8 * 1024**2), b''):
            h.update(part)
    return h.hexdigest()


def entry(path, purpose, *, private=False, keys=None):
    path = Path(path)
    result = {'source_relative_path': path.relative_to(ROOT).as_posix(), 'source_bytes': path.stat().st_size,
              'source_sha256': sha(path), 'purpose': purpose, 'requires_private_storage': private,
              'suggested_storage': 'Free server private checkout or protected private artifact store; not selected or uploaded yet'}
    if keys is not None:
        with np.load(path, allow_pickle=False) as archive:
            arrays = {name: archive[name] for name in keys}
            result['source_archive_keys'] = archive.files
            result['shipping_keys'] = keys
            result['shipping_array_shapes'] = {name: list(a.shape) for name, a in arrays.items()}
            result['shipping_array_dtypes'] = {name: str(a.dtype) for name, a in arrays.items()}
            result['shipping_array_uncompressed_bytes'] = sum(a.nbytes for a in arrays.values())
            buffer = io.BytesIO()
            np.savez_compressed(buffer, **arrays)
            result['estimated_shipping_npz_bytes'] = buffer.tell()
        result['drop_keys'] = [key for key in result['source_archive_keys'] if key not in keys]
    return result


def main():
    freeze = read(FINAL / 'freeze_manifest.json')
    test = Path(read(FINAL / 'test_input_pointer.json')['folder'])
    evaluation = Path(read(FINAL / 'final_test_pointer.json')['folder'])
    summary = ROOT / 'streamlit_demo/.local/customer_summaries'
    files = [
        entry(test / 'customers.npz', 'Exact fixed 40008 internal IDs and 91 float32 inference columns; strip all outcomes, assignment and unused sequence metadata', private=True, keys=['client_id', 'static']),
        entry(evaluation / 'final_predictions.npz', 'Stored probability replay and deployment-environment reproduction reference; never performance recomputation', private=True, keys=['client_id', 'dl_p0', 'dl_p1', 'ml_p0', 'ml_p1']),
        entry(summary / 'summaries.npz', 'Original-unit local display values for the same 40008 customers', private=True, keys=['client_id', 'receipt_count', 'amount_total', 'recency_days', 'recent30_receipts', 'previous30_receipts']),
        entry(freeze['dl']['checkpoint_path'], 'Frozen MLP baseline seed42 live inference', private=True),
        entry(freeze['ml']['model_paths']['p0'], 'Frozen LR C=0.1 non-treatment branch; positive class probability', private=True),
        entry(freeze['ml']['model_paths']['p1'], 'Frozen LR C=0.1 treatment branch; positive class probability', private=True),
        entry(freeze['preprocessing']['manifest_path'], 'Frozen training-only transformation state and exact91 feature names/order'),
        entry(FINAL / 'freeze_manifest.json', 'Immutable experiment model/input/policy provenance; original content preserved'),
        entry(test / 'manifest.json', 'Original final-input version, hashes and no-refit audit'),
        entry(evaluation / 'results.json', 'Already finalized aggregate metadata; no recalculation'),
        entry(evaluation / 'test_scorecard.csv', 'Already finalized table displayed as stored'),
        entry(evaluation / 'bootstrap_results.json', 'Already finalized paired2000 audit, not rerun'),
        entry(evaluation / 'bootstrap_intervals.csv', 'Already finalized contrast+interval display'),
        entry(summary / 'manifest.json', 'Original-unit summaries exact frozen retransform audit'),
        entry(FINAL / 'support/model_objects.py', 'Frozen custom-object/model loader source'),
        entry(FINAL / 'support/runtime.py', 'Frozen bounded training=False predictor and weight hash source'),
    ]
    sources = [
        {'url': 'https://ods.ai/competitions/x5-retailhero-uplift-modeling', 'kind': 'original competition description', 'finding': 'Task and evaluation described; no dataset external-hosting grant found in retrieved page'},
        {'url': 'https://ods.ai/competitions/x5-retailhero-uplift-modeling/data', 'kind': 'original competition data description', 'finding': 'Dataset archive offered and fields described; no private external-hosting or redistribution license found'},
        {'url': 'https://ods.ai/competitions/x5-retailhero-uplift-modeling/rules', 'kind': 'attempted competition rules', 'finding': 'Not accessible through browsing tool'},
        {'url': 'https://huggingface.co/datasets/pytorch-lifestream/retailhero-uplift/blob/main/README.md', 'kind': 'project-recorded redistribution source card', 'finding': '510-byte metadata/configuration card; no license field or license grant'},
        {'url': 'https://huggingface.co/datasets/pytorch-lifestream/retailhero-uplift/blob/main/description.txt', 'kind': 'project-recorded distribution description', 'finding': 'Task and file descriptions only; no data sharing terms'},
        {'url': 'https://huggingface.co/datasets/pytorch-lifestream/retailhero-uplift/tree/main', 'kind': 'source root inventory', 'finding': 'No LICENSE file listed at dataset root'},
    ]
    result = {
        'status': 'local_inventory_complete_external_transfer_not_started',
        'checked_at_kst': datetime.now(ZoneInfo('Asia/Seoul')).isoformat(),
        'experiment_evidence_commit': 'e1d52d29a7ae9145a7637b14a0c3aefc14602b56',
        'app_baseline_commit': '9a155396dc144d009d05c168a131ee90c8b1fc6c',
        'fixed_tolerance': {'atol': 1e-6, 'rtol': 0, 'selected_original_id_set_exact_match_required': True},
        'new_training_refit_metrics_or_bootstrap': 0,
        'external_data_transfer_count': 0,
        'customer_count': 40008, 'feature_count': 91, 'selected_count': 12002,
        'files': files,
        'minimal_recorded_files_estimated_bytes': sum(f.get('estimated_shipping_npz_bytes', f['source_bytes']) for f in files),
        'private_data_and_model_estimated_bytes': sum(f.get('estimated_shipping_npz_bytes', f['source_bytes']) for f in files if f['requires_private_storage']),
        'excluded': [
            {'path': 'data/raw/purchases.csv', 'bytes': (ROOT / 'data/raw/purchases.csv').stat().st_size, 'reason': 'Raw product rows not needed for replay, already prepared summaries or frozen static91 inference'},
            {'path': 'data/raw/clients.csv', 'reason': 'Static features already fixed; raw customers not needed'},
            {'path': 'data/raw/products.csv', 'reason': 'Static features already fixed; raw products not needed'},
            {'path': 'all sequence arrays', 'reason': 'Both fixed representatives use static91 only'},
            {'path': 'training/validation arrays and checkpoints except fixed representatives', 'reason': 'No training or model reselection'},
            {'path': 'target, treatment and outcome-bearing archive members', 'reason': 'No test performance evaluation or selection dependency'},
            {'path': 'Windows reproduction pass records as activation authority', 'reason': 'Cloud must run separate current-environment reproduction'},
            {'path': 'full customer_split.csv', 'reason': 'Contains all200039 IDs; test-only ordered-ID reference may replace it with anchored original split hash recorded as provenance'},
        ],
        'data_terms': {
            'status': 'not_verified',
            'local_license_or_terms_found': False,
            'searched_locations': ['data/raw', '.local/incrementalvalue_inputs', '.local/topic_audit', '.local/liftpoint_build/current_report.md', 'FINAL_HANDOFF.md'],
            'sources_reviewed': sources,
            'conclusion': 'No positive dataset permission for private third-party hosting found. This is not a conclusion that hosting is forbidden; applicability remains unverified.',
            'required_resolution': 'Applicable dataset license/competition terms or permission from data rights holder covering private external processing/storage and designated-teacher educational viewing',
            'user_instruction_applied': 'User explicitly requested no external transfer when data-use/share terms cannot be confirmed; continue local preparation only',
            'existing_project_restriction': 'Prior local-only customer/model/prediction handling is conditionally broadened by latest user request only if data terms permit; public upload remains forbidden',
        },
        'additional_code_metadata': 'Portable app may also include code/dependency metadata and hash-only provenance; exact final tar size must be recorded after bundling. No persistent new sensitive files were created by this audit.',
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'artifact_audit.json').write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({'status': result['status'], 'recorded_files': len(files), 'minimal_estimated_bytes': result['minimal_recorded_files_estimated_bytes'], 'data_terms': result['data_terms']['status'], 'external_data_transfer_count': 0}))


if __name__ == '__main__':
    main()
