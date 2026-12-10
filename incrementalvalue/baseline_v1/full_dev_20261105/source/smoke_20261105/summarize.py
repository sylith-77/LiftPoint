import hashlib
import json
from pathlib import Path
import numpy as np

base=Path(__file__).resolve().parent
def read(p):return json.loads((base/p).read_text(encoding='utf-8'))
meta=read('inputs/manifest.json');verify=read('verification.json')
stages={s:read('logs/'+s+'_execution.json') for s in ['checks','build','train']}
models={s:read('runs/'+s+'/summary.json') for s in ['mlp','gru']}
data=np.load(base/'inputs/customers.npz',allow_pickle=False)
result={'source_commit':stages['build']['source_commit'],'status':'passed','purpose':'execution smoke check only; no ranking, no final test',
 'environment':{k:stages['train'][k] for k in ['executable','python','platform','packages']},
 'devices':models['gru']['devices'],'inputs':meta,'verification':verify,'stages':stages,
 'models':{name:{k:v for k,v in s.items() if k!='input_manifest'} for name,s in models.items()},
 'shapes':{'static':list(data['static'].shape),'sequence':list(np.load(base/'inputs/sequence.npy',mmap_mode='r').shape)},
 'code_changes':[
  'check_preprocessing.py: explicitly close NPZ before TemporaryDirectory cleanup; initial Windows WinError 32 failure preserved as a failure record.',
  'check_preprocessing.py: perturb validation age/amount/points and require identical training fitted median/vocabulary/scalers.',
  'train_smoke.py: module-level serializable loss and LengthMask plus load_checkpoint helper.',
  'train_smoke.py: direct loss output and actual output-head bias gradients checked for both treatment conditions.',
  'train_smoke.py: reload best.keras, compare complete validation predictions with in-memory restored best; verify metric and GRU masking again.',
  'verify_results.py: fresh-process reload, fixed split/no-test and actual array checks, manual overall metric verification.',
  'run_stage.py: exact command/versions/code hashes and 0.1-second process-tree RSS sampling; no model/input scope expansion.'],
 'known_limitations':[
  'Only 2000 train/500 validation, 1 seed and 3 epochs; not evidence for model ranking or candidate elimination.',
  'CPU only; no GPU memory measurement. RSS includes interpreter/framework/data and is sampled, not guaranteed peak.',
  'The Windows venv launcher spawns the actual interpreter; outer memory reporting uses process-tree RSS, not launcher-only RSS.',
  'MLP/GRU run in one process; model-level RSS includes allocations retained from earlier work. This is not isolated memory comparison.',
  'Epoch time includes built-in validation and full custom validation prediction; checkpoint time excluded from per-epoch callback but included in fit total.',
  'tracemalloc measures Python allocations, omits most framework-native memory and adds timing overhead.',
  'NumPy 2.5.4/pandas 2.2.3 emit timedelta DeprecationWarnings; current operations and boundary checks passed, dependencies unchanged.',
  'Patience 10 never triggered because maximum epochs was 3; patience 3/5/10 comparison not performed.',
  'CNN/TCN mask validation, full repeat comparison, tuning and final test not executed.'],
 'artifacts':{str(p.relative_to(base)):str(p.resolve()) for p in base.rglob('*') if p.is_file() and '__pycache__' not in str(p)}}
assert verify['status']=='passed' and all(s['exit_code']==0 for s in stages.values())
(base/'execution_summary.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
lines=['# Incremental Value 축소 기본안 실제 실행 점검','',
 '실행 원본 커밋: `'+result['source_commit']+'`','',
 '학습 2,000명·검증 500명, 시퀀스 최대 60시점, seed 42·batch 64·최대 3 epochs·patience 10. 실행 점검이며 후보 순위·탈락 근거가 아니다. 최종 테스트 제외.','',
 '## 입력','',f"- 고객 요약: {result['shapes']['static']}",f"- 시퀀스: {result['shapes']['sequence']}",
 '- 학습 고객에서만 연령 대체·분류 사전·스케일러 적합. 검증값 변경 시 적합 결과 불변 검사 통과.','',
 '### 시퀀스 변수 (정확한 순서)','',', '.join(meta['sequence_features']),'',
 '### 고객 변수 (정확한 순서)','',', '.join(meta['static_features']),'',
 '## 실제 명령','']
for stage,r in stages.items():lines += [f'### {stage}','','```powershell',r['command_windows'],'```','',f"wall: {r['wall_seconds']:.3f}초; sampled process-tree RSS: {r['sampled_max_process_tree_rss_bytes']/1024**2:.2f} MiB",'']
lines += ['## 환경','',json.dumps(result['environment'],ensure_ascii=False,indent=2),'','## 모델별 결과','',
 '| 모델 | epoch 시간(초) | fit 총시간(초) | 최고 epoch | 최고 Uplift@30% | sampled in-process RSS(MiB) |',
 '|---|---|---:|---:|---:|---:|']
for name,s in models.items():
    history=read('runs/'+name+'/history.json')
    epoch_times=', '.join(format(r['epoch_including_custom_validation_seconds'],'.3f') for r in history)
    lines += [f"| {name} | {epoch_times} | {s['total_fit_seconds']:.3f} | {s['best_epoch']} | {s['best_validation']['uplift_at_30']*100:.4f}%p | {s['sampled_max_process_rss_bytes']/1024**2:.2f} |"]
lines += ['','## 검증','',json.dumps(verify,ensure_ascii=False,indent=2),'','## 수정 이유','']+['- '+x for x in result['code_changes']]
lines += ['','## 측정 한계','']+['- '+x for x in result['known_limitations']]
lines += ['','## 전체 산출물 경로','']+['- `'+v+'`' for v in result['artifacts'].values()]
lines += ['- `'+str(base/'execution_summary.json')+'`','- `'+str(base/'RESULTS.md')+'`']
(base/'RESULTS.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
print(json.dumps({'shapes':result['shapes'],'models':result['models'],'build_seconds':stages['build']['wall_seconds'],'build_rss_bytes':stages['build']['sampled_max_process_tree_rss_bytes']},ensure_ascii=False,indent=2))
