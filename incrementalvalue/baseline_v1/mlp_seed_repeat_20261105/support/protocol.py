"""Input/protocol identity only; model and training code remain in notebooks."""
import hashlib
import json
from pathlib import Path
import nbformat


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8*1024**2), b''):
            h.update(block)
    return h.hexdigest()


def input_identity(inputs):
    return {p.name: {'sha256': sha256(p), 'bytes': p.stat().st_size,
                     'mtime_ns': p.stat().st_mtime_ns}
            for p in [inputs/'manifest.json', inputs/'customers.npz', inputs/'sequence.npy']}


def verify_lock(root, inputs):
    lock = json.loads((root/'readiness/input_lock.json').read_text())
    assert lock['status'] == 'passed'
    for name, expected in lock['files'].items():
        path = inputs/name
        assert path.stat().st_size == expected['bytes'], name
        assert path.stat().st_mtime_ns == expected['mtime_ns'], name+' changed; rerun input check'
        if name != 'sequence.npy':
            assert sha256(path) == expected['sha256'], name
    # The large read-only mmap was hashed by 01_input_check. Detect changes by size/mtime here.
    return lock


def protocol_identity(root):
    config = json.loads((root/'comparison_config.json').read_text())
    files = {p.name: sha256(p) for p in (root/'support').glob('*.py')
             if p.name not in ['build_notebooks.py', 'execute_notebook.py']}
    notebooks = {}
    for p in sorted((root/'notebooks').glob('1*_train_*.ipynb')):
        nb = nbformat.read(p, 4)
        source = '\n'.join(c.source for c in nb.cells if c.cell_type == 'code'
                           and 'run-selector' not in c.metadata.get('tags', []))
        notebooks[p.name] = hashlib.sha256(source.encode()).hexdigest()
    lock = json.loads((root/'readiness/input_lock.json').read_text())
    payload = {'config': config, 'support_sha256': files, 'notebook_code_sha256': notebooks,
               'input_sha256': {k: v['sha256'] for k, v in lock['files'].items()}}
    payload['sha256'] = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
    return payload
