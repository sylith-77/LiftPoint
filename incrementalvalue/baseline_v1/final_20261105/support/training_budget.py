"""Common persisted six-hour admission gate; does not interrupt active fits."""
from datetime import datetime,timezone
from pathlib import Path
import hashlib,json,os,re,time,uuid
import psutil

class TrainingWindowClosed(RuntimeError):
    pass

def _utc():
    return datetime.now(timezone.utc)

def _safe(value):
    return re.sub(r'[^A-Za-z0-9_.-]+','_',str(value))

def set_status(root,run_id,status,attempt='001',**metadata):
    root=Path(root)
    record={'run_id':str(run_id),'attempt':str(attempt),'status':status,
            'at_utc':_utc().isoformat(),'at_kst':_utc().astimezone(timezone(__import__('datetime').timedelta(hours=9))).isoformat(),**metadata}
    for folder in ['states','events']:(root/folder).mkdir(exist_ok=True)
    target=root/'states'/(_safe(run_id)+'.json')
    temporary=target.with_name(target.name+'.'+uuid.uuid4().hex+'.tmp')
    temporary.write_text(json.dumps(record,ensure_ascii=False,indent=2),encoding='utf-8')
    os.replace(temporary,target)
    event=root/'events'/(_utc().strftime('%Y%m%dT%H%M%S%f')+'_'+_safe(run_id)+'_'+uuid.uuid4().hex[:8]+'.json')
    event.write_text(json.dumps(record,ensure_ascii=False,indent=2),encoding='utf-8')
    return record

def budget_remaining(root):
    root=Path(root)
    p=json.loads((root/'protocol.json').read_text(encoding='utf-8'))
    c=json.loads((root/'budget_clock.json').read_text(encoding='utf-8'))
    now=_utc();start=datetime.fromisoformat(p['task_start_utc'])
    wall_elapsed=(now-start).total_seconds()
    same_boot=abs(psutil.boot_time()-c['system_boot_time'])<2
    mono_elapsed=(time.monotonic_ns()-c['task_start_monotonic_ns'])/1e9 if same_boot else wall_elapsed
    elapsed=max(wall_elapsed,mono_elapsed)
    remaining=p['training_budget_seconds']-elapsed
    return {'checked_utc':now.isoformat(),'elapsed_seconds':elapsed,'remaining_seconds':remaining,
            'deadline_utc':p['new_training_deadline_utc'],'deadline_kst':p['new_training_deadline_kst'],
            'allowed':remaining>0 and now<datetime.fromisoformat(p['new_training_deadline_utc']),
            'monotonic_same_boot':same_boot}

def authorize_fit(root,run_id,attempt='001',fit_label=None):
    root=Path(root);budget=budget_remaining(root)
    if not budget['allowed']:
        set_status(root,run_id,'budget_skipped',attempt=attempt,fit_label=fit_label,budget=budget)
        raise TrainingWindowClosed('Common six-hour window ended; no new fit/retry may start. Evaluation/report may continue.')
    ticket={'fit_label':fit_label,'budget':budget,'protocol_sha256':hashlib.sha256((root/'protocol.json').read_bytes()).hexdigest()}
    set_status(root,run_id,'running',attempt=attempt,**ticket)
    return ticket
