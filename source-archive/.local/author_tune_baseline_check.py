from pathlib import Path
import nbformat as nf
root=Path(__file__).resolve().parent/'restart_v1_tune1_20261105'
(root/'notebooks').mkdir(parents=True,exist_ok=True)
md=nf.v4.new_markdown_cell;code=nf.v4.new_code_cell
cells=[
md('# 00. GRU·MLP 기준 모델 재사용 사전 확인\n이번 튜닝에서 기준 학습을 추가하지 않습니다. 앞서 완료된 동일성·저장 모델·p5 최초 종료 재생 감사를 근거로, 원본 파일이 바뀌지 않았는지 다시 확인합니다. 새 모델 예측·학습·원자료 EDA·전처리 적합을 하지 않습니다. 이 노트북에 TensorFlow를 import하는 코드가 없습니다.\n\n확인 순서: 기존 감사 근거 → 입력/분할/평가 코드 동일성 → 체크포인트/설정/종료 재생 → 저장 예측의 검증 고객 순서 → 기준 성적표 저장. 모든 검사가 통과해야 status=passed를 저장합니다.'),
code('''from pathlib import Path
import sys,json,hashlib,zipfile,importlib.metadata,time
import numpy as np
import pandas as pd
from IPython.display import display
ROOT=next(p for p in [Path.cwd(),*Path.cwd().parents] if p.name=='restart_v1_tune1_20261105')
BASE=ROOT.parent/'restart_v1_seed42_20261105'
FULL=ROOT.parent/'restart_v1_full_20261105'
INPUTS=FULL/'inputs'
SPLIT=ROOT.parents[1]/'.local/incrementalvalue_inputs/project_inputs/customer_split.csv'
started=time.perf_counter()
def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))
def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(8*1024**2),b''):h.update(block)
    return h.hexdigest()
pending={'status':'in_progress','new_training_runs':0,'new_predictions':0,'final_test_evaluations':0}
(ROOT/'baseline_reuse_check.json').write_text(json.dumps(pending,indent=2),encoding='utf-8')
reuse=read(BASE/'reuse/reuse_summary.json');completion=read(BASE/'completion_checks.json')
steps=read(BASE/'reuse/checkpoint_step_evidence.json');basic=read(BASE/'seed42_results.json')
config=read(BASE/'comparison_config.json');lock=read(BASE/'readiness/input_lock.json')
assert reuse['status']==completion['status']==steps['status']==lock['status']=='passed'
assert basic['status']=='complete_seed42_baseline_only' and sha(BASE/'seed42_results.json')==completion['result_json_sha256']
assert reuse['new_training_runs']==0 and reuse['final_test_evaluations']==0 and steps['new_optimizer_updates']==0
assert config['seeds']==[42] and config['patience']==5 and config['max_epochs']==50 and config['batch_size']==64
assert config['learning_rate']==.001 and config['min_delta']==0
assert config['shared_units']==32 and config['branch_units']==16 and config['static_units']==16
print('PASS: 기존7개 기본 결과·MLP/GRU 재사용 감사·checkpoint epoch 증거')
print('이번 확인: 새 학습0·새 예측0·최종 테스트 평가0')'''),
md('## 1. 입력·분할·평가 규칙\n고객 순서는 저장 배열의 순서를 유지합니다. 기존 manifest와 고객 배열 SHA를 실제 계산하고, 대용량 시퀀스는 완료된 SHA 검사 후 파일 크기·수정 시각이 그대로인지 확인합니다. 2.5GB 전체 배열 재검사나 원자료 재생성은 반복하지 않습니다. 확인: 학습120,023명·검증40,008명·최종 테스트0, 기존 입력 SHA와 동점 처리 코드 동일.'),
code('''for filename,expected in lock['files'].items():
    p=INPUTS/filename
    assert p.stat().st_size==expected['bytes'] and p.stat().st_mtime_ns==expected['mtime_ns'],filename+' changed'
    if filename!='sequence.npy':assert sha(p)==expected['sha256'],filename+' SHA mismatch'
input_sha={k:v['sha256'] for k,v in lock['files'].items()}
assert input_sha==completion['input_sha256']==basic['input_sha256']
assert sha(SPLIT)==lock['split_sha256']=='e2a813ca3d73902f656aca44c9e6a548d7f783c2758ea0e6f0d12e972963d26e'
manifest=read(INPUTS/'manifest.json')
assert manifest['final_test_included'] is False and manifest['train_customers']==120023 and manifest['validation_customers']==40008
assert manifest['split_sha256']==lock['split_sha256']
with np.load(INPUTS/'customers.npz',allow_pickle=False) as d:
    ids=d['client_id'];train=d['is_train'];target=d['target'];treatment=d['treatment'];lengths=d['lengths']
assert len(ids)==160031 and int(train.sum())==120023 and int((~train).sum())==40008
valid=np.flatnonzero(~train)
assert len(valid)==40008 and int(np.floor(.3*len(valid)))==12002
split=pd.read_csv(SPLIT,dtype=str).set_index('client_id')['split']
assert split.loc[ids[train]].eq('train').all() and split.loc[ids[valid]].eq('validation').all()
assert not set(ids).intersection(split.index[split.eq('test')])
assert sha(BASE/'support/metrics.py')==sha(FULL/'support/metrics.py')
assert (ROOT/'support/metrics.py').exists() and sha(ROOT/'support/metrics.py')==sha(BASE/'support/metrics.py')
assert (ROOT/'support/runtime.py').exists() and sha(ROOT/'support/runtime.py')==sha(BASE/'support/runtime.py')
sys.path.insert(0,str(BASE/'support'))
from metrics import evaluate
print('PASS: 입력/분할/고객순서/평가 및 배치 로더 코드 동일; 검증선정12002명')
print('시퀀스 SHA는 기존 완료검사 값, 이번에는 파일 크기·mtime 동일성을 확인했습니다.')'''),
md('## 2. 원본 체크포인트·모델·p5 종료 재생\nMLP는 공식 유효 시도002만 사용합니다. p10 전체 기록에서 p5의 첫 종료까지를 재생하고, 그 구간의 최고 epoch가 현재 저장 파일과 같은지 확인합니다. checkpoint의 Adam optimizer step에 대한 기존 감사도 파일 SHA와 함께 유지합니다. Keras 파일의 구조 설정은 ZIP의 config.json을 읽어 확인하며 모델을 로딩하거나 실행하지 않습니다.'),
code('''models={};baseline_rows=[]
for name,expected in [('mlp',(8,3)),('gru',(10,5))]:
    a=reuse['models'][name];folder=FULL/'runs/observation'/name
    assert a['reused_valid'] and all(a['checks'].values())
    assert a['effective_patience']==5 and a['actual_original_patience']==10 and a['input_sha256']==input_sha
    assert a['official_attempt']==('002' if name=='mlp' else '001')
    for filename in ['best.keras','history.json','summary.json','validation_predictions.npz']:
        assert sha(folder/filename)==a['source_files_sha256'][filename],name+' '+filename+' changed'
    assert sha(Path(a['source_execution_log']))==a['source_files_sha256'][Path(a['source_execution_log']).name]
    s=read(folder/'summary.json');history=read(folder/'history.json')
    assert s['model']==name and s['seed']==42 and s['batch_size']==64 and s['max_epochs']==50
    assert s['patience']==10 and s['min_delta']==0 and s['learning_rate']==.001
    assert s['train_customers']==120023 and s['validation_customers']==40008 and s['final_test_customers']==0
    assert s['warm_started'] is False and s['initial_optimizer_iterations']==0
    assert s['initial_weights_sha256']==a['initial_weights_sha256'] and s['parameters']==a['parameters']
    current_versions={p:importlib.metadata.version(p) for p in s['versions']}
    assert current_versions==s['versions']==reuse['versions']
    best=-np.inf;selected=None;wait=0;stop=None
    for r in history:
        if r['uplift_at_30']>best:best=r['uplift_at_30'];selected=r['epoch'];wait=0
        else:wait+=1
        if wait>=5:stop=r['epoch'];break
    assert (stop,selected)==expected==(a['p5_stop_epoch'],a['best_epoch'])
    assert s['best_epoch']==selected and s['best_validation']['uplift_at_30']==history[selected-1]['uplift_at_30']
    prefix=history[:stop]
    assert prefix==read(BASE/'reuse'/f'{name}_p5_replayed_history.json')
    step=next(x for x in steps['checks'] if x['model']==name)
    assert step['status']=='passed' and step['checkpoint_epoch']==selected and step['stored_optimizer_iterations']==1876*selected
    assert step['model_sha256']==sha(folder/'best.keras')
    fresh=read(BASE/'reuse'/f'{name}_fresh_reload_audit.json')
    assert fresh==a['fresh_audit'] and fresh['status']=='passed'
    assert fresh['max_abs_reload_prediction_error']==fresh['new_definition_max_abs_prediction_error']==fresh['new_definition_observed_loss_error']==fresh['new_definition_gradient_error']==0
    assert fresh['initial_hash_matches'] and fresh['parameters_match']
    if name=='gru':assert fresh['padding_error']==0
    with zipfile.ZipFile(folder/'best.keras') as z:keras_config=json.loads(z.read('config.json'))
    optimizer=keras_config['compile_config']['optimizer']
    assert optimizer['class_name']=='Adam' and np.isclose(optimizer['config']['learning_rate'],.001,atol=1e-10)
    assert 'factual_bce' in str(keras_config['compile_config']['loss'])
    layers=keras_config['config']['layers'];by_name={x['config']['name']:x for x in layers}
    assert by_name['shared_representation']['config']['units']==32
    assert all(by_name[h+'_hidden']['config']['units']==16 and by_name[h]['config']['units']==1 for h in ['p0','p1'])
    assert not any(x['class_name']=='Dropout' for x in layers)
    if name=='gru':
        gru=next(x for x in layers if x['class_name']=='GRU')
        assert gru['config']['units']==32 and gru['config']['dropout']==0 and gru['config']['recurrent_dropout']==0
    else:
        encoder=[x for x in layers if x['class_name']=='Dense' and x['config']['name'] not in ['shared_representation','p0_hidden','p1_hidden','p0','p1']]
        assert len(encoder)==1 and encoder[0]['config']['units']==64
    chosen=prefix[selected-1];last=prefix[-1]
    models[name]={'model':name,'status':'passed','reused_valid':True,'configuration':'baseline','seed':42,
                  'effective_patience':5,'actual_original_patience':10,'p5_stop_epoch':stop,'stop_epoch':stop,'best_epoch':selected,
                  'parameters':s['parameters'],'best_validation':chosen,'last_epoch_record':last,
                  'best_train_bce_from_history':chosen['loss'],'best_validation_bce_from_history':chosen['val_loss'],
                  'last_train_bce_from_history':last['loss'],'last_validation_bce_from_history':last['val_loss'],
                  'best_manual_validation_bce_recorded':chosen.get('manual_val_bce'),
                  'time_seconds':sum(x['epoch_wall_seconds'] for x in prefix),'time_measurement':'recorded cumulative epochs until first p5 stop, not a new fit',
                  'memory_bytes':s['memory']['sampled_max_kernel_rss_bytes'],'memory_measurement':'original entire p10 fit sampled kernel RSS, not p5 prefix peak',
                  'original_fit_seconds':s['fit_seconds'],'source_folder':str(folder),'source_files_sha256':a['source_files_sha256'],
                  'initial_weights_sha256':s['initial_weights_sha256'],'input_sha256':input_sha,'source_audit':str(BASE/'reuse/reuse_summary.json'),
                  'new_training_runs':0,'new_predictions':0,'recomputed_training_loss':False,'checkpoint_optimizer_step':step['stored_optimizer_iterations'],
                  'baseline_definition_note':a['loader_note']}
    baseline_rows.append({'model':name,'best_epoch':selected,'p5_stop_epoch':stop,'effect_pp':100*chosen['uplift_at_30'],'gain_pp':100*chosen['selection_gain'],'best_train_bce':chosen['loss'],'best_valid_bce':chosen['val_loss'],'end_train_bce':last['loss'],'end_valid_bce':last['val_loss'],'p5_recorded_seconds':models[name]['time_seconds'],'original_p10_rss_GiB':models[name]['memory_bytes']/1024**3})
    print(name,'PASS: first p5 stop/best',stop,selected,'stored checkpoint epoch',step['checkpoint_epoch'])
display(pd.DataFrame(baseline_rows))'''),
md('## 3. 保存済み全検証予測の順序確認\n저장된 전체 검증 예측을 재사용합니다. 배열에서 고객ID·target·treatment가 현재 검증 순서와 완전히 일치하는지 확인하고, 기존 평가 함수로 점수만 대조합니다. 원본 고객 행이나 예측 배열은 출력하지 않습니다. 새 모델 추론·학습자료 손실 재평가는 하지 않습니다.'),
code('''for name,entry in models.items():
    folder=Path(entry['source_folder'])
    with np.load(folder/'validation_predictions.npz',allow_pickle=False) as p:
        np.testing.assert_array_equal(p['client_id'],ids[valid])
        np.testing.assert_array_equal(p['target'],target[valid]);np.testing.assert_array_equal(p['treatment'],treatment[valid])
        assert p['p0'].shape==p['p1'].shape==(40008,)
        assert np.isfinite(p['p0']).all() and np.isfinite(p['p1']).all()
        assert ((p['p0']>=0)&(p['p0']<=1)).all() and ((p['p1']>=0)&(p['p1']<=1)).all()
        score=evaluate(p['client_id'],p['treatment'],p['target'],p['p1']-p['p0'])
    assert score['selected']==12002
    for key in ['uplift_at_30','whole_population_uplift','selection_gain']:
        assert score[key]==entry['best_validation'][key],name+' score mismatch'
    entry['saved_predictions_customer_order_matches']=True
    entry['saved_predictions_metric_check']=score
    print(name,'PASS: 저장된40008명 예측 순서·정답·조건 동일, 전체 정렬 선정12002명, 기준점수 동일')'''),
md('## 4. 사전 조건 저장\n두 기준 모델 모두 통과하면 튜닝 학습의 사전 조건 파일을 저장합니다. 미통과 상태이면 새 학습을 시작하지 않고 원인부터 해결해야 합니다. 기록된 BCE는 원래 history 값이며 이번 감사에서 학습자료를 재평가한 값이 아닙니다.'),
code('''assert len(models)==2 and all(x['status']=='passed' and x['saved_predictions_customer_order_matches'] for x in models.values())
evidence_paths=[BASE/'completion_checks.json',BASE/'reuse/reuse_summary.json',BASE/'reuse/checkpoint_step_evidence.json',BASE/'comparison_config.json',BASE/'seed42_results.json',BASE/'readiness/input_lock.json']
result={'status':'passed','scope':'local original evidence reused for first tuning; no fitting or new inference',
        'models':models,'new_training_runs':0,'new_predictions':0,'final_test_evaluations':0,
        'train_customers':120023,'validation_customers':40008,'selected_customers':12002,
        'seed':42,'patience':5,'max_epochs':50,'batch_size':64,'learning_rate':.001,'min_delta':0,
        'input_sha256':input_sha,'split_sha256':lock['split_sha256'],
        'evidence_sha256':{str(p):sha(p) for p in evidence_paths},
        'metrics_sha256':sha(BASE/'support/metrics.py'),'runtime_sha256':sha(BASE/'support/runtime.py'),
        'audit_seconds':time.perf_counter()-started,
        'notes':['No baseline fit added. Original p10 checkpoints and stored validation predictions reused.',
                 'Time means recorded epoch cumulative until first p5 stop; memory is original entire p10 sampled RSS.',
                 'BCE fields are read from history; recorded manual validation BCE is separately labeled.',
                 'Large sequence SHA is previous completed hash, checked for unchanged size and mtime today.',
                 'No raw data scan, no train-loss recomputation, no new inference or final test.']}
(ROOT/'baseline_reuse_check.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
pd.DataFrame(baseline_rows).to_csv(ROOT/'baseline_reused_scorecard.csv',index=False)
print('PASS: baseline_reuse_check.json 저장. 기준 재사용 가능 / 새 기준 학습0 / 새 예측0')''')]
cells[6].source=cells[6].source.replace('保存済み全検証予測の順序確認','저장된 전체 검증 예측의 순서 확인')
n=nf.v4.new_notebook(cells=cells,metadata={'kernelspec':{'name':'incrementalvalue-comparison','display_name':'Incremental Value comparison (Python 3.12.6)','language':'python'},'language_info':{'name':'python','version':'3.12.6'}})
nf.validate(n);nf.write(n,root/'notebooks/00_baseline_reuse_check.ipynb')
print('Authored',root/'notebooks/00_baseline_reuse_check.ipynb')
