"""Execute visible notebook cells in a real Jupyter kernel; no ML code here.

Retains partial executed notebooks and cell-level execution logs on failure.
"""
import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import threading
import time
import asyncio

import nbformat
from nbclient import NotebookClient
import psutil

if sys.platform == 'win32':
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())


class StreamingNotebookClient(NotebookClient):
    def process_message(self, msg, cell, cell_index):
        result = super().process_message(msg, cell, cell_index)
        if msg.get('msg_type') == 'stream':
            message = msg.get('content', {}).get('text', '')
            print(message, end='', flush=True)
            nbformat.write(self.nb, output)
        return result

parser = argparse.ArgumentParser()
parser.add_argument('notebook')
parser.add_argument('--attempt', default='001')
args = parser.parse_args()
base = Path(__file__).resolve().parents[1]
source = base/'notebooks'/args.notebook
output = base/'executed'/(source.stem+'.attempt_'+args.attempt+'.ipynb')
output.parent.mkdir(exist_ok=True)
log_path = base/'logs'/(source.stem+'_attempt_'+args.attempt+'_execution.json')
assert not output.exists() and not log_path.exists(), 'Preserve existing executions; use a new notebook/version.'
os.environ['JUPYTER_PATH'] = str(base/'jupyter/share/jupyter')
os.environ['JUPYTER_RUNTIME_DIR'] = str(base/'jupyter/runtime')
os.environ['IPYTHONDIR'] = str(base/'jupyter/ipython')
os.environ['PYTHONIOENCODING'] = 'utf-8'
os.environ['MPLCONFIGDIR'] = str(base/'jupyter/matplotlib')
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
for key in ['JUPYTER_RUNTIME_DIR', 'IPYTHONDIR', 'MPLCONFIGDIR']:
    Path(os.environ[key]).mkdir(parents=True, exist_ok=True)
nb = nbformat.read(source, as_version=4)
nbformat.validate(nb)
source_hash_at_start = hashlib.sha256(source.read_bytes()).hexdigest()
support_hashes_at_start = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                           for p in (base/'support').glob('*.py')}
started = time.perf_counter()
cell_started = {}
cell_logs = []
samples = []
done = threading.Event()


def monitor():
    process = psutil.Process()
    while not done.is_set():
        rss = process.memory_info().rss
        for child in process.children(recursive=True):
            try:
                rss += child.memory_info().rss
            except psutil.Error:
                pass
        samples.append((time.perf_counter()-started, rss, psutil.virtual_memory().available))
        done.wait(.2)


def on_start(cell, cell_index, **kwargs):
    if cell.cell_type == 'code':
        cell_started[cell_index] = time.perf_counter()
        print(json.dumps({'event': 'cell_start', 'index': cell_index, 'id': cell.id}), flush=True)


def on_executed(cell, cell_index, **kwargs):
    cell_logs.append({'index': cell_index, 'id': cell.id, 'execution_count': cell.execution_count,
                      'seconds': time.perf_counter()-cell_started[cell_index],
                      'error': any(o.output_type == 'error' for o in cell.outputs)})
    nbformat.write(nb, output)
    print(json.dumps({'event': 'cell_complete', **cell_logs[-1]}), flush=True)


thread = threading.Thread(target=monitor, daemon=True)
thread.start()
success = False
failure = None
try:
    client = StreamingNotebookClient(nb, timeout=None, kernel_name='incrementalvalue-full',
                            resources={'metadata': {'path': str(base)}},
                            record_timing=True, on_cell_execute=on_start,
                            on_cell_executed=on_executed)
    client.execute()
    success = True
except Exception as exc:
    failure = repr(exc)
    raise
finally:
    done.set(); thread.join()
    nbformat.write(nb, output)
    record = {'status': 'passed' if success else 'failed', 'failure': failure,
              'source_notebook': str(source), 'executed_notebook': str(output),
              'source_sha256': source_hash_at_start,
              'source_sha256_at_end': hashlib.sha256(source.read_bytes()).hexdigest(),
              'support_sha256_at_start': support_hashes_at_start,
              'command': [sys.executable, str(Path(__file__).resolve()), args.notebook, '--attempt', args.attempt],
              'command_windows': subprocess.list2cmdline([sys.executable, str(Path(__file__).resolve()), args.notebook, '--attempt', args.attempt]),
              'cwd': str(Path.cwd()), 'python': sys.version, 'executable': sys.executable,
              'platform': platform.platform(), 'wall_seconds': time.perf_counter()-started,
              'packages': {p: importlib.metadata.version(p) for p in ['numpy', 'pandas', 'tensorflow', 'keras', 'scikit-learn', 'psutil', 'nbclient', 'nbformat', 'ipykernel']},
              'sampled_max_runner_and_kernel_tree_rss_bytes': max(s[1] for s in samples),
              'minimum_available_system_memory_bytes': min(s[2] for s in samples),
              'memory_note': '0.2 second sampling. Includes execution runner and kernel/process descendants, mmap pages and framework. Shared pages may be counted multiple times. Not true peak or GPU memory.',
              'cells': cell_logs, 'source_commit': '4380adcd4c21cfd37ece6eaa9b00046ff7687ab6'}
    log_path.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding='utf-8')
    ledger = []
    for file in sorted((base/'logs').glob('*execution.json')):
        item = json.loads(file.read_text(encoding='utf-8'))
        excluded = file.name == '06_observation_mlp_attempt_001_execution.json'
        ledger.append({'log': file.name, 'notebook': Path(item['source_notebook']).name,
                       'status': 'excluded' if excluded else item['status'],
                       'wall_seconds': item['wall_seconds']})
    (base/'execution_cost_ledger.json').write_text(json.dumps({
        'total_notebook_wall_seconds_including_failed_and_excluded': sum(x['wall_seconds'] for x in ledger),
        'note': 'Sum of actual notebook execution wall time including kernels, checks, reload, failed/excluded attempts. Excludes authoring, package install and publication time.',
        'runs': ledger}, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps({'status': record['status'], 'wall_seconds': record['wall_seconds'], 'executed': str(output)}), flush=True)
