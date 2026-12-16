"""Read-only, TensorFlow-free access to the finalized LiftPoint evidence.

Replay and aggregate display do not import model loaders or inspect model files.
All customer-bearing caches stay in the ignored .local directory.
"""
from dataclasses import dataclass
from pathlib import Path
import csv
import hashlib
import importlib.metadata
import json
import os
import platform
import sys
import numpy as np

EXPERIMENT_COMMIT = 'e1d52d29a7ae9145a7637b14a0c3aefc14602b56'
FREEZE_SHA256 = '7a1c42fb57861db97829ae088e375268d852bfc5e69a51bee5df66bd814b897f'
ATOL = 1e-6
RTOL = 0
SUMMARY_FIELDS = ('receipt_count', 'amount_total', 'recency_days', 'recent30_receipts', 'previous30_receipts')
CODE_DIR = Path(__file__).resolve().parent
INFERENCE_CODE = ('artifacts.py', 'inference.py', 'selection.py', 'verify_reproduction.py')
FINAL_AGGREGATE_SHA256 = {
    'test_scorecard.csv': 'dc8f618df198022bb7e3011f331f465f52e2a154d2b88bd2442435993ff07e68',
    'bootstrap_results.json': '10636ae4c41fac1ba190668d7bcedef4245183cfb240104bdc3b0357088a18e6',
    'bootstrap_intervals.csv': '853cb4eaabc083896959ee7eb6e72662153615da89de3d1b6b36979c507cc4a4',
}


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b''):
            h.update(block)
    return h.hexdigest()


def canonical_hash(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


@dataclass(frozen=True)
class Config:
    project_root: Path
    experiment_root: Path
    record_dir: Path
    summary_dir: Path

    def payload(self):
        return {name: str(getattr(self, name)) for name in ('project_root', 'experiment_root', 'record_dir', 'summary_dir')}


def default_config():
    root = CODE_DIR.parent
    return Config(root, root / '.local/restart_v1_final_20261105', CODE_DIR / '.local/reproduction', CODE_DIR / '.local/customer_summaries')


def load_config(path=None):
    chosen = path or os.environ.get('LIFTPOINT_CONFIG')
    if not chosen:
        return default_config()
    config_path = Path(chosen).expanduser().resolve()
    raw = read_json(config_path)
    root = (config_path.parent / raw.get('project_root', '..')).resolve()
    return Config(root, (root / raw.get('experiment_root', '.local/restart_v1_final_20261105')).resolve(),
                  (root / raw.get('record_dir', 'streamlit_demo/.local/reproduction')).resolve(),
                  (root / raw.get('summary_dir', 'streamlit_demo/.local/customer_summaries')).resolve())


def _freeze(config):
    p = config.experiment_root / 'freeze_manifest.json'
    require(sha256(p) == FREEZE_SHA256, 'Freeze manifest content does not match the finalized experiment')
    freeze = read_json(p)
    require(freeze['status'] == 'frozen' and freeze['dl']['seed'] == 42, 'Invalid frozen representative')
    require(freeze['ml']['configuration_id'] == 'lr_C01', 'Unexpected ML representative')
    return freeze


def artifact_paths(config):
    """Resolve recorded pointers; no model or preprocessing imports."""
    root = config.experiment_root
    freeze = _freeze(config)
    ip = read_json(root / 'test_input_pointer.json')
    fp = read_json(root / 'final_test_pointer.json')
    require(ip['status'] == fp['status'] == 'passed', 'Finalized pointers are not passed')
    require(ip['freeze_sha256'] == fp['freeze_sha256'] == FREEZE_SHA256, 'Pointer freeze mismatch')
    inp = Path(ip['folder'])
    out = Path(fp['folder'])
    require(sha256(inp / 'manifest.json') == ip['manifest_sha256'], 'Test input manifest mismatch')
    require(sha256(out / 'results.json') == fp['results_sha256'], 'Fixed aggregate result mismatch')
    meta = read_json(inp / 'manifest.json')
    results = read_json(out / 'results.json')
    require(meta['freeze_sha256'] == results['freeze_sha256'] == FREEZE_SHA256, 'Artifact freeze mismatch')
    return {'freeze': freeze, 'input_meta': meta, 'results': results, 'input_dir': inp, 'output_dir': out,
            'customers': inp / 'customers.npz', 'predictions': Path(results['prediction_path']),
            'preprocessing': Path(freeze['preprocessing']['manifest_path']), 'summary': config.summary_dir / 'summaries.npz',
            'summary_manifest': config.summary_dir / 'manifest.json'}


def replay_fingerprint(config):
    p = artifact_paths(config)
    labels = {'freeze': config.experiment_root / 'freeze_manifest.json', 'test_pointer': config.experiment_root / 'test_input_pointer.json',
              'final_pointer': config.experiment_root / 'final_test_pointer.json', 'test_manifest': p['input_dir'] / 'manifest.json',
              'results': p['output_dir'] / 'results.json', 'customers': p['customers'], 'predictions': p['predictions'],
              'preprocessing': p['preprocessing'], 'replay_code': Path(__file__), 'selection_code': CODE_DIR / 'selection.py',
              'summary_code': CODE_DIR / 'prepare_summaries.py'}
    labels.update({'fixed_aggregate:' + name: p['output_dir'] / name for name in FINAL_AGGREGATE_SHA256})
    for label in ('summary', 'summary_manifest'):
        if p[label].is_file():
            labels[label] = p[label]
    files = {k: sha256(v) for k, v in labels.items()}
    payload = {'files': files, 'config': config.payload(), 'experiment_commit': EXPERIMENT_COMMIT, 'freeze_sha256': FREEZE_SHA256}
    return {**payload, 'digest': canonical_hash(payload)}


@dataclass
class ReplayData:
    ids: np.ndarray
    static: np.ndarray
    predictions: dict
    summaries: dict
    meta: dict


def _validate_input(config, p):
    freeze = p['freeze']; meta = p['input_meta']
    require(sha256(p['customers']) == meta['files_sha256']['customers.npz'], 'Frozen static input content mismatch')
    require(sha256(p['preprocessing']) == freeze['preprocessing']['manifest_sha256'], 'Frozen training preprocessing mismatch')
    train = read_json(p['preprocessing'])
    require(train['train_customers'] == 120023 and train['final_test_included'] is False, 'Incorrect preprocessing fit population')
    require(meta['preprocessing_refit'] is False and meta['training_state_reused_without_refit'] is True, 'Test preprocessing refit is disallowed')
    names = list(train['static_features'])
    require(len(names) == 91 and names == meta['static_features'] == freeze['preprocessing']['static_features'], '91-variable names/order mismatch')
    feature_hash = hashlib.sha256(json.dumps(names, ensure_ascii=False, separators=(',', ':')).encode()).hexdigest()
    require(feature_hash == freeze['ml']['settings']['feature_order_sha256'], 'Frozen ML variable order hash mismatch')
    with np.load(p['customers'], allow_pickle=False) as data:
        ids = data['client_id']; static = data['static']
    require(ids.shape == (40008,) and static.shape == (40008, 91) and static.dtype == np.float32, 'Fixed input dimensions mismatch')
    require(len(np.unique(ids)) == 40008 and np.isfinite(static).all(), 'Invalid fixed customer input')
    require(hashlib.sha256(ids.tobytes()).hexdigest() == meta['customer_order_sha256'], 'Internal customer order hash mismatch')
    # Split is metadata only; outcomes and assignment are never read.
    split = Path(freeze['split']['path'])
    require(sha256(split) == freeze['split']['sha256'], 'Frozen customer split mismatch')
    with split.open(encoding='utf-8-sig', newline='') as stream:
        expected = sorted(row['client_id'] for row in csv.DictReader(stream) if row['split'] == 'test')
    require(np.array_equal(ids, np.asarray(expected)), 'Final test ID/order mismatch; identifiers suppressed')
    return ids, static, names, feature_hash


def load_replay(config):
    p = artifact_paths(config)
    ids, static, names, feature_hash = _validate_input(config, p)
    require(sha256(p['predictions']) == p['results']['prediction_sha256'], 'Stored final prediction content mismatch')
    with np.load(p['predictions'], allow_pickle=False) as data:
        require(np.array_equal(ids, data['client_id']), 'Prediction customer order mismatch; identifiers suppressed')
        predictions = {key: np.column_stack([data[prefix + '_p0'], data[prefix + '_p1']]) for key, prefix in [('DL', 'dl'), ('ML', 'ml')]}
    from selection import select_indices
    for values in predictions.values():
        select_indices(ids, values)
    summaries = {name: np.full(len(ids), np.nan) for name in SUMMARY_FIELDS}
    summary_status = '원단위 구매 요약 준비 기록 없음'
    if p['summary'].is_file() and p['summary_manifest'].is_file():
        manifest = read_json(p['summary_manifest'])
        require(manifest['status'] == 'passed' and manifest['freeze_sha256'] == FREEZE_SHA256, 'Summary extraction did not pass')
        require(manifest['input_sha256'] == sha256(p['customers']), 'Summary input version mismatch')
        require(manifest['preprocessing_sha256'] == sha256(p['preprocessing']), 'Summary preprocessing version mismatch')
        require(manifest['summary_sha256'] == sha256(p['summary']), 'Summary cache content mismatch')
        require(manifest['source_code_sha256'] == sha256(CODE_DIR / 'prepare_summaries.py'), 'Summary extraction code changed')
        require(manifest['original_raw_sha256'] == p['input_meta']['raw_sha256_single_scan'], 'Summary raw source version mismatch')
        with np.load(p['summary'], allow_pickle=False) as data:
            require(np.array_equal(ids, data['client_id']), 'Summary customer order mismatch; identifiers suppressed')
            summaries = {name: data[name] for name in SUMMARY_FIELDS}
        require(all(v.shape == (40008,) and np.isfinite(v).all() for v in summaries.values()), 'Invalid summary arrays')
        summary_status = '원자료 영수증 단위 요약 · 최종 전처리 재변환 일치 확인'
    for a in [ids, static, *predictions.values(), *summaries.values()]:
        a.flags.writeable = False
    return ReplayData(ids, static, predictions, summaries, {'experiment_commit': EXPERIMENT_COMMIT, 'freeze_sha256': FREEZE_SHA256,
                        'input_version': p['freeze']['preprocessing']['input_version'], 'feature_order_sha256': feature_hash,
                        'customer_order_sha256': p['input_meta']['customer_order_sha256'], 'static_features': names,
                        'reference': '2019-03-19 00:00:00', 'summary_status': summary_status,
                        'prediction_sha256': p['results']['prediction_sha256']})


def load_aggregates(config):
    p = artifact_paths(config)
    root = p['output_dir']
    for name, expected in FINAL_AGGREGATE_SHA256.items():
        require(sha256(root / name) == expected, 'Finalized aggregate content mismatch: ' + name)
    bootstrap = read_json(root / 'bootstrap_results.json')
    require(bootstrap['status'] == 'passed' and bootstrap['freeze_sha256'] == FREEZE_SHA256, 'Fixed bootstrap aggregate mismatch')
    require(bootstrap['valid_replicates'] == 2000 and bootstrap['bootstrap_seed'] == 20261105, 'Unexpected fixed bootstrap record')
    with (root / 'test_scorecard.csv').open(encoding='utf-8-sig', newline='') as stream:
        scorecard = list(csv.DictReader(stream))
    with (root / 'bootstrap_intervals.csv').open(encoding='utf-8-sig', newline='') as stream:
        intervals = list(csv.DictReader(stream))
    return {'results': p['results'], 'bootstrap': bootstrap, 'scorecard': scorecard, 'intervals': intervals}


def environment_metadata():
    packages = {}
    for name in ('numpy', 'pandas', 'scipy', 'tensorflow', 'keras', 'h5py', 'protobuf', 'scikit-learn', 'joblib', 'threadpoolctl', 'streamlit'):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    return {'python': platform.python_version(), 'python_implementation': platform.python_implementation(),
            'platform': platform.platform(), 'executable': sys.executable, 'packages': packages,
            'thread_policy': {'tensorflow_intra': 2, 'tensorflow_inter': 1, 'ml_threadpool': 2},
            'environment': {name: os.environ.get(name) for name in ('TF_ENABLE_ONEDNN_OPTS', 'TF_DETERMINISTIC_OPS', 'CUDA_VISIBLE_DEVICES', 'OMP_NUM_THREADS')}}


def inference_fingerprint(config, model):
    require(model in ('DL', 'ML'), 'Unknown model')
    p = artifact_paths(config)
    freeze = p['freeze']
    labels = {'freeze': config.experiment_root / 'freeze_manifest.json', 'input_pointer': config.experiment_root / 'test_input_pointer.json',
              'final_pointer': config.experiment_root / 'final_test_pointer.json', 'input_manifest': p['input_dir'] / 'manifest.json',
              'input_customers': p['customers'], 'preprocessing': p['preprocessing'], 'predictions': p['predictions'],
              'results': p['output_dir'] / 'results.json', 'split': Path(freeze['split']['path'])}
    for relative, expected in freeze['code_version']['files_sha256'].items():
        path = config.experiment_root / relative
        require(sha256(path) == expected, 'Frozen experiment source changed: ' + relative)
        labels['frozen_source:' + relative] = path
    model_paths = {'model': Path(freeze['dl']['checkpoint_path'])} if model == 'DL' else {head: Path(path) for head, path in freeze['ml']['model_paths'].items()}
    expected_models = {'model': freeze['dl']['checkpoint_sha256']} if model == 'DL' else freeze['ml']['model_sha256']
    for key, path in model_paths.items():
        require(sha256(path) == expected_models[key], 'Frozen model content mismatch: ' + model + '/' + key)
        labels['model:' + key] = path
    labels.update({'demo_source:' + name: CODE_DIR / name for name in INFERENCE_CODE})
    # A changed dependency specification invalidates inference approval as well.
    for path in sorted(CODE_DIR.glob('requirements*.txt')):
        labels['dependency_spec:' + path.name] = path
    files = {name: sha256(path) for name, path in labels.items()}
    payload = {'model': model, 'files': files, 'config': config.payload(), 'environment': environment_metadata(),
               'experiment_commit': EXPERIMENT_COMMIT, 'freeze_sha256': FREEZE_SHA256, 'atol': ATOL, 'rtol': RTOL}
    return {**payload, 'digest': canonical_hash(payload)}


def inference_status(config, model):
    """Fail closed for this model; replay has no dependency on this gate."""
    try:
        fingerprint = inference_fingerprint(config, model)
        pointer = read_json(config.record_dir / (model + '.latest.json'))
        record_path = config.record_dir / pointer['record_file']
        require(record_path.resolve().parent == config.record_dir.resolve(), 'Invalid verification record path')
        require(sha256(record_path) == pointer['record_sha256'], 'Verification record content mismatch')
        record = read_json(record_path)
        require(record['model'] == model and record['status'] == 'passed', '해당 모델의 재현 검사 통과 기록이 없습니다.')
        require(record['fingerprint']['digest'] == fingerprint['digest'], '현재 파일·코드·환경과 재현 검사 기록이 일치하지 않습니다.')
        require(record['atol'] == ATOL and record['rtol'] == RTOL and record['probabilities_match'] and record['selected_set_exact_match'], 'Invalid reproduction acceptance criteria')
        require(record['selected_symmetric_difference'] == 0 and record['customer_count'] == 40008, 'Incomplete reproduction record')
        return {'enabled': True, 'reason': '현재 산출물·코드·환경의 전체 고객 재현 검사 통과', 'record': record, 'fingerprint': fingerprint}
    except Exception as exc:
        return {'enabled': False, 'reason': str(exc), 'record': None, 'fingerprint': None}


def disable_inference(config, model, failure_type='RuntimeError'):
    """Persist an aggregate-only failed runtime event until a fresh separate PASS."""
    from datetime import datetime
    from zoneinfo import ZoneInfo
    require(model in ('DL', 'ML'), 'Unknown model')
    now = datetime.now(ZoneInfo('Asia/Seoul'))
    record = {'model': model, 'status': 'failed', 'checked_at_kst': now.isoformat(), 'atol': ATOL, 'rtol': RTOL,
              'experiment_commit': EXPERIMENT_COMMIT, 'freeze_sha256': FREEZE_SHA256,
              'failure_type': failure_type, 'failure_reason': 'Live inference failed; run the separate reproduction command before enabling again.',
              'probabilities_match': False, 'selected_set_exact_match': False}
    config.record_dir.mkdir(parents=True, exist_ok=True)
    name = model + '.runtime_failed.' + now.strftime('%Y%m%dT%H%M%S%f') + '.json'
    record_path = config.record_dir / name
    record_path.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding='utf-8')
    (config.record_dir / (model + '.latest.json')).write_text(json.dumps({'record_file': name, 'record_sha256': sha256(record_path)}, indent=2), encoding='utf-8')
