import concurrent.futures
import json
from pathlib import Path
import urllib.request

PACKAGES = {'streamlit': '1.67.0', 'numpy': '2.5.4', 'pandas': '2.2.3', 'tensorflow-cpu': '2.20.0', 'keras': '3.15.1', 'scikit-learn': '1.8.0', 'joblib': '1.6.0', 'psutil': '7.1.3', 'threadpoolctl': '3.6.0'}

def check(item):
    name, desired = item
    with urllib.request.urlopen('https://pypi.org/pypi/' + name + '/json', timeout=30) as response:
        data = json.load(response)
    version = desired if desired in data['releases'] else data['info']['version']
    files = data['releases'][version]
    compatible = [f['filename'] for f in files if f['filename'].endswith('.whl') and ('py3-none-any' in f['filename'] or 'py2.py3-none-any' in f['filename'] or ('cp312' in f['filename'] and 'manylinux' in f['filename'] and 'x86_64' in f['filename']))]
    with urllib.request.urlopen('https://pypi.org/pypi/' + name + '/' + version + '/json', timeout=30) as response:
        details = json.load(response)
    return {'name': name, 'requested': desired, 'requested_available': desired in data['releases'], 'selected_candidate': version, 'python_requires': details['info']['requires_python'], 'compatible_linux_cp312_wheels': compatible, 'requires_dist': details['info']['requires_dist']}

with concurrent.futures.ThreadPoolExecutor(max_workers=5) as pool:
    results = list(pool.map(check, PACKAGES.items()))
Path(__file__).with_name('pypi_wheel_audit.json').write_text(json.dumps(results, indent=2), encoding='utf-8')
print(json.dumps([{k: r[k] for k in ['name','requested','requested_available','selected_candidate','compatible_linux_cp312_wheels']} for r in results]))
