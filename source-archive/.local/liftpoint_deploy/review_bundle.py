"""Read-only independent minimal-bundle audit; aggregate output only."""
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
import hashlib
import io
import json
import zipfile
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
BUILD = Path(__file__).resolve().parent
DEPLOY = ROOT / 'streamlit_deploy'


def digest(data):
    return hashlib.sha256(data).hexdigest()


def main():
    archive_path = BUILD / 'liftpoint-v1.zip'
    inventory = json.loads(archive_path.with_suffix('.inventory.json').read_text())
    assert digest(archive_path.read_bytes()) == inventory['bundle_sha256']
    final = ROOT / '.local/restart_v1_final_20261105'
    freeze = json.loads((final / 'freeze_manifest.json').read_text())
    pointers = {kind: json.loads((final / file).read_text()) for kind, file in [('input', 'test_input_pointer.json'), ('output', 'final_test_pointer.json')]}
    source_files = {
        'inputs/customers.npz': (Path(pointers['input']['folder']) / 'customers.npz', {'client_id', 'static'}),
        'predictions/final_predictions.npz': (Path(pointers['output']['folder']) / 'final_predictions.npz', {'client_id', 'dl_p0', 'dl_p1', 'ml_p0', 'ml_p1'}),
        'summaries/summaries.npz': (ROOT / 'streamlit_demo/.local/customer_summaries/summaries.npz', {'client_id', 'receipt_count', 'amount_total', 'recency_days', 'recent30_receipts', 'previous30_receipts'}),
    }
    checks = {}
    with zipfile.ZipFile(archive_path) as archive:
        manifest = json.loads(archive.read('manifest.json'))
        assert len(archive.infolist()) == 17 and set(archive.namelist()) == {'manifest.json', *manifest['files']}
        assert manifest['customer_count'] == 40008 and manifest['selected_count'] == 12002 and manifest['feature_count'] == 91
        assert manifest['outcomes_or_assignment_exported'] is False and manifest['original_raw_rows_exported'] == 0 and manifest['new_model_input_values'] == 0
        for name, item in manifest['files'].items():
            content = archive.read(name)
            assert digest(content) == item['sha256'] and len(content) == item['bytes']
        checks['zip_manifest_all_17_members_exact_hash_and_size'] = True
        all_ids = []
        dtypes = {}
        for member, (source_path, allowed) in source_files.items():
            with np.load(io.BytesIO(archive.read(member)), allow_pickle=False) as projected, np.load(source_path, allow_pickle=False) as original:
                assert set(projected.files) == allowed and not ({'target', 'treatment', 'lengths'} & set(projected.files))
                assert all(np.array_equal(projected[key], original[key]) and projected[key].dtype == original[key].dtype for key in allowed)
                assert projected['client_id'].shape == (40008,)
                all_ids.append(projected['client_id'])
                dtypes[member] = {key: str(projected[key].dtype) for key in sorted(allowed)}
                if member == 'inputs/customers.npz':
                    assert projected['static'].shape == (40008, 91) and projected['static'].dtype == np.float32
                    assert digest(projected['static'].tobytes()) == manifest['static_array_sha256']
                elif member == 'predictions/final_predictions.npz':
                    assert projected['dl_p0'].dtype == projected['dl_p1'].dtype == np.float32
                    assert projected['ml_p0'].dtype == projected['ml_p1'].dtype == np.float64
                else:
                    assert all(np.isfinite(projected[key]).all() for key in allowed if key != 'client_id')
            checks[member + '_exact_source_values_dtypes_order_and_allowed_keys'] = True
        assert all(np.array_equal(all_ids[0], a) for a in all_ids[1:])
        assert digest(all_ids[0].tobytes()) == manifest['customer_order_sha256']
        checks['all_customer_orders_match_original_internal_id_hash'] = True
        assert digest(archive.read('evidence/freeze_manifest.json')) == '7a1c42fb57861db97829ae088e375268d852bfc5e69a51bee5df66bd814b897f'
        assert digest(archive.read('evidence/preprocessing_manifest.json')) == freeze['preprocessing']['manifest_sha256']
        assert digest(archive.read('models/dl.keras')) == freeze['dl']['checkpoint_sha256']
        for head in ('p0', 'p1'):
            assert digest(archive.read('models/model_' + head + '.joblib')) == freeze['ml']['model_sha256'][head]
        for name in ('model_objects.py', 'runtime.py'):
            assert digest(archive.read('support/' + name)) == freeze['code_version']['files_sha256']['support\\' + name]
        checks['original_freeze_preprocessing_models_and_loader_source_hashes'] = True
        summary = json.loads(archive.read('evidence/summary_manifest.json'))
        assert summary['status'] == 'passed' and summary['frozen_retransform_exact_match']
        assert all(v == 0 for v in summary['frozen_retransform_max_abs_error_by_field'].values())
        assert digest(archive.read('summaries/summaries.npz')) == summary['summary_sha256']
        checks['raw_unit_summaries_same_original_accepted_cache_and_audit'] = True
        assert not any(any(part in name.lower() for part in ('sequence', 'uplift_train', 'purchases.csv', 'clients.csv', 'customer_split', 'reproduction_record')) for name in archive.namelist())
        checks['raw_training_sequence_fullsplit_and_windows_pass_not_bundled'] = True
    result = {
        'status': 'passed', 'scope': 'Read-only exact bundle and frozen evidence audit; no model execution, uploads, fitting, performance evaluation or bootstrap',
        'reviewed_at_kst': datetime.now(ZoneInfo('Asia/Seoul')).isoformat(),
        'bundle_bytes': archive_path.stat().st_size, 'bundle_sha256': inventory['bundle_sha256'],
        'checks': checks, 'array_dtypes': dtypes,
        'reviewed_source_sha256': {p.name: digest(p.read_bytes()) for p in sorted(DEPLOY.glob('*.py'))},
        'replay_import_test': 'Reviewed source has no model-library imports on ordinary replay; root/portability agent executes smoke tests separately',
        'terms_scope': 'Latest user public app/minimal file authorization; missing-license finding retained, no license grant invented',
    }
    (BUILD / 'bundle_independent_review.json').write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({'status': result['status'], 'bundle_bytes': result['bundle_bytes'], 'checks_passed': len(checks), 'customer_values_printed': False}))


if __name__ == '__main__':
    main()
