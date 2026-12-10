"""Record exact commands, elapsed wall time, logs and sampled process RSS."""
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
import psutil

base=Path(__file__).resolve().parent
root=base.parents[1]
stage=argparse.ArgumentParser();stage.add_argument('stage',choices=['checks','build','train']);args=stage.parse_args()
split=root/'.local/incrementalvalue_inputs/project_inputs/customer_split.csv'
commands={
 'checks':[sys.executable,str(base/'code/check_preprocessing.py'),'--split',str(split)],
 'build':[sys.executable,str(base/'code/build_inputs.py'),'--data-dir',str(root/'data/raw'),'--split',str(split),'--output',str(base/'inputs'),'--train-limit','2000','--validation-limit','500'],
 'train':[sys.executable,str(base/'code/train_smoke.py'),'--inputs',str(base/'inputs'),'--output',str(base/'runs'),'--epochs','3','--patience','10','--batch-size','64','--seed','42']}
logs=base/'logs';logs.mkdir(exist_ok=True)
record=logs/(args.stage+'_execution.json')
assert not record.exists(),'Use another run directory for another recorded execution'
env=os.environ.copy();env['PYTHONUNBUFFERED']='1';env['PYTHONIOENCODING']='utf-8'
started=time.perf_counter();samples=[];done=threading.Event()
with (logs/(args.stage+'.log')).open('w',encoding='utf-8') as out:
    child=subprocess.Popen(commands[args.stage],stdout=out,stderr=subprocess.STDOUT,env=env,cwd=root)
    def monitor():
        while not done.is_set():
            try:
                p=psutil.Process(child.pid)
                own=p.memory_info().rss
                tree=own
                for sub in p.children(recursive=True):
                    try:tree+=sub.memory_info().rss
                    except psutil.Error:pass
                samples.append((time.perf_counter()-started,own,tree))
            except psutil.Error:pass
            done.wait(.1)
    thread=threading.Thread(target=monitor,daemon=True);thread.start()
    code=child.wait();done.set();thread.join()
result={'stage':args.stage,'command':commands[args.stage],'command_windows':subprocess.list2cmdline(commands[args.stage]),
 'cwd':str(root),'exit_code':code,'wall_seconds':time.perf_counter()-started,
 'sample_interval_seconds':.1,'sample_count':len(samples),'sampled_max_process_rss_bytes':max((s[1] for s in samples),default=None),
 'sampled_max_process_tree_rss_bytes':max((s[2] for s in samples),default=None),
 'memory_limitations':'Sampled resident memory, not guaranteed instantaneous peak; includes interpreter/framework/data. Shared pages can be counted more than once in process-tree sums. GPU memory not measured.',
 'source_commit':'e29924486ecd76dd634f099ea172583864fa2d0e',
 'code_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (base/'code').glob('*.py')},
 'python':sys.version,'executable':sys.executable,'platform':platform.platform(),
 'packages':{p:importlib.metadata.version(p) for p in ['tensorflow','keras','numpy','pandas','scikit-learn','psutil']}}
record.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(result,ensure_ascii=False,indent=2),flush=True)
if code:print((logs/(args.stage+'.log')).read_text(encoding='utf-8')[-12000:],flush=True)
raise SystemExit(code)
