"""Create the visible audit document. No training is executed by this authoring utility."""
from pathlib import Path
import nbformat as nf

root=Path(__file__).resolve().parents[1]
def md(s):return nf.v4.new_markdown_cell(s)
def code(s):return nf.v4.new_code_cell(s)
boot='''from pathlib import Path
import sys,json,hashlib,subprocess,os,time,importlib.metadata
import numpy as np
import pandas as pd
import nbformat
from IPython.display import display
ROOT=next(p for p in [Path.cwd(),*Path.cwd().parents] if p.name=='restart_v1_seed42_20261105')
PREVIOUS=ROOT.parent/'restart_v1_full_20261105'
PREPARED=ROOT.parent/'restart_v1_compare_20261105'
INPUTS=PREVIOUS/'inputs'
OUT=ROOT/'reuse';OUT.mkdir(exist_ok=True)
def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(8*1024**2),b''):h.update(block)
    return h.hexdigest()
settings=json.loads((ROOT/'comparison_config.json').read_text())
assert settings['seeds']==[42] and settings['patience']==5 and settings['max_epochs']==50 and settings['batch_size']==64
lock=json.loads((PREPARED/'readiness/input_lock.json').read_text())
for name,record in lock['files'].items():
    path=INPUTS/name
    assert path.stat().st_size==record['bytes'] and path.stat().st_mtime_ns==record['mtime_ns']
    if name!='sequence.npy':assert sha(path)==record['sha256']
assert sha(ROOT/'support/metrics.py')==sha(PREVIOUS/'support/metrics.py')
assert sha(ROOT/'support/runtime.py')==sha(PREVIOUS/'support/runtime.py')
versions={k:importlib.metadata.version(k) for k in ['tensorflow','keras','numpy','pandas','scikit-learn','psutil','nbformat','nbclient','ipykernel']}
summaries={}
print('PASS: 고정 입력 위치/크기/mtime·작은 파일 SHA·평가/현재 로더 원문·p5/seed42 설정')
print('입력 shape 근거:',str(PREVIOUS/'input_verification.json'))
'''
replay='''def replay(name):
    folder=PREVIOUS/'runs/observation'/name
    summary=json.loads((folder/'summary.json').read_text())
    history=json.loads((folder/'history.json').read_text())
    assert summary['seed']==42 and summary['batch_size']==64 and summary['max_epochs']==50
    assert summary['patience']==10 and summary['min_delta']==0. and summary['learning_rate']==.001
    assert summary['final_test_customers']==0 and summary['train_customers']==120023 and summary['validation_customers']==40008
    assert not summary['warm_started'] and summary['initial_optimizer_iterations']==0
    assert summary['versions']==versions
    best=-np.inf;wait=0;best_row=None;stop=None
    for row in history:
        if row['uplift_at_30']>best:best=row['uplift_at_30'];best_row=row;wait=0
        else:wait+=1
        if wait>=5:stop=row['epoch'];break
    assert stop is not None
    assert best_row['epoch']==summary['best_epoch'] and best_row['uplift_at_30']==summary['best_validation']['uplift_at_30']
    assert history[summary['best_epoch']-1]['uplift_at_30']==max(r['uplift_at_30'] for r in history)
    assert min(r['epoch'] for r in history if r['uplift_at_30']==best)==best_row['epoch']
    expected={'mlp':(8,3),'gru':(10,5)}[name]
    assert (stop,best_row['epoch'])==expected
    valid=json.loads((PREVIOUS/'run_validity.json').read_text())
    attempt=valid['official_observation_attempts'][name]
    logname={'mlp':f'06_observation_mlp_attempt_{attempt}_execution.json','gru':f'07_observation_gru_attempt_{attempt}_execution.json'}[name]
    log=json.loads((PREVIOUS/'logs'/logname).read_text())
    assert log['status']=='passed'
    assert log['source_sha256']==log['source_sha256_at_end']==sha(Path(log['source_notebook']))
    assert log['support_sha256_at_start']['metrics.py']==sha(ROOT/'support/metrics.py')
    model_file={'mlp':'10_train_mlp.ipynb','gru':'13_train_gru.ipynb'}[name]
    newnb=nbformat.read(ROOT/'notebooks'/model_file,4)
    prepnb=nbformat.read(PREPARED/'notebooks'/model_file,4)
    definition=lambda n:next(c.source for c in n.cells if 'model-definition' in c.metadata.get('tags',[]))
    assert definition(newnb)==definition(prepnb)
    history_before=[r for r in history if r['epoch']<=stop]
    (OUT/f'{name}_p5_replayed_history.json').write_text(json.dumps(history_before,indent=2))
    result={'model':name,'reuse_method':'record replay of official p10 run, restoring identical saved best before first p5 stop; no new fit',
       'p5_stop_epoch':stop,'best_epoch':best_row['epoch'],'best_validation':best_row,'epochs_replayed':stop,
       'actual_original_epochs':len(history),'actual_original_patience':10,'effective_patience':5,
       'replayed_epoch_seconds':sum(r['epoch_wall_seconds'] for r in history_before),
       'epoch_seconds':[r['epoch_wall_seconds'] for r in history_before],
       'original_fit_seconds':summary['fit_seconds'],'original_sampled_rss_bytes':summary['memory']['sampled_max_kernel_rss_bytes'],
       'parameters':summary['parameters'],'initial_weights_sha256':summary['initial_weights_sha256'],
       'source_best_model':str(folder/'best.keras'),'source_history':str(folder/'history.json'),'source_summary':str(folder/'summary.json'),
       'source_execution_log':str(PREVIOUS/'logs'/logname),'official_attempt':attempt,
       'source_files_sha256':{p.name:sha(p) for p in [folder/'best.keras',folder/'history.json',folder/'summary.json',folder/'validation_predictions.npz',PREVIOUS/'logs'/logname]},
       'model_definition_sha256':hashlib.sha256(definition(newnb).encode()).hexdigest(),
       'input_sha256':{k:v['sha256'] for k,v in lock['files'].items()},
       'loader_note':'Current mmap loader matches official GRU loader. Original MLP runtime predated the sequence-only mmap change; its static-only branch and order policy are unchanged. This implementation-only difference does not change MLP input or ordering.',
       'original_loader_sha256':log['support_sha256_at_start']['runtime.py'],
       'current_loader_sha256':sha(ROOT/'support/runtime.py'),
       'checks':{'fixed_inputs':True,'common_training_settings_except_replayed_patience':True,'versions_equal':True,'official_valid_attempt':True,'current_best_is_same_epoch_and_score':True,'definition_matches_prepared':True,'same_metric_code':True}}
    summaries[name]=result
    print(name,'p5 최초 종료:',stop,'선택 epoch:',best_row['epoch'],'선정군 효과 %p:',100*best)
    return result
'''
fresh=r'''FRESH_CODE="""import sys,json,hashlib
from pathlib import Path
import importlib.util
import numpy as np
import nbformat
root=Path(sys.argv[1]);old=Path(sys.argv[2]);name=sys.argv[3]
sys.path.insert(0,str(old/'support'))
import tensorflow as tf
tf.config.threading.set_intra_op_parallelism_threads(2)
tf.config.threading.set_inter_op_parallelism_threads(1)
tf.keras.utils.set_random_seed(42);tf.config.experimental.enable_op_determinism()
from runtime import Batches,predict_batches,weights_sha256
from metrics import evaluate
from model_objects import load_checkpoint as load_old
with np.load(old/'inputs/customers.npz',allow_pickle=False) as data:
    ids=data['client_id'];tr=data['is_train'];st=data['static'];lengths=data['lengths'];target=data['target'];treatment=data['treatment']
seq=np.load(old/'inputs/sequence.npy',mmap_mode='r')
ix=np.flatnonzero(~tr);packed=np.column_stack([treatment,target]).astype('float32')
assert len(ix)==40008 and int(tr.sum())==120023 and len(ids)==160031
folder=old/'runs/observation'/name
summary=json.loads((folder/'summary.json').read_text())
oldmodel=load_old(folder/'best.keras')
spec=importlib.util.spec_from_file_location('new_objects',root/'support/model_objects.py')
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
CFG=json.loads((root/'comparison_config.json').read_text());SEED=42
filename={'mlp':'10_train_mlp.ipynb','gru':'13_train_gru.ipynb'}[name]
nb=nbformat.read(root/'notebooks'/filename,4)
source=next(c.source for c in nb.cells if 'model-definition' in c.metadata.get('tags',[]))
namespace=dict(globals());namespace.update({k:getattr(module,k) for k in ['factual_bce','LengthMask','ApplyLengthMask','MaskedMean']})
exec(compile(source,'new_model_definition','exec'),namespace)
newmodel=namespace['model']
assert namespace['initial_weights_hash']==summary['initial_weights_sha256']
assert newmodel.count_params()==oldmodel.count_params()==summary['parameters']
assert [x.shape for x in newmodel.get_weights()]==[x.shape for x in oldmodel.get_weights()]
newmodel.set_weights(oldmodel.get_weights())
batch=Batches(seq,st,lengths,packed,ix,name,64)
p=predict_batches(oldmodel,batch);newp=predict_batches(newmodel,batch)
equivalence=float(np.abs(p-newp).max());np.testing.assert_allclose(p,newp,atol=1e-6,rtol=1e-6)
with np.load(folder/'validation_predictions.npz',allow_pickle=False) as expected:
    np.testing.assert_array_equal(expected['client_id'],ids[ix]);np.testing.assert_array_equal(expected['target'],target[ix]);np.testing.assert_array_equal(expected['treatment'],treatment[ix])
    reference=np.column_stack([expected['p0'],expected['p1']])
    reloaderror=float(np.abs(p-reference).max());np.testing.assert_allclose(p,reference,atol=1e-6,rtol=1e-6)
u=p[:,1]-p[:,0];score=evaluate(ids[ix],treatment[ix],target[ix],u)
order=sorted(range(len(ix)),key=lambda i:(-float(u[i]),hashlib.sha256(('IncrementalValue-tie-v1:'+str(ids[ix][i])).encode()).hexdigest(),str(ids[ix][i])))[:12002]
tt=treatment[ix][order];yy=target[ix][order]
manual=float(yy[tt==1].mean()-yy[tt==0].mean())
assert score['selected']==12002 and score['uplift_at_30']==manual==summary['best_validation']['uplift_at_30']
training=Batches(seq,st,lengths,packed,np.flatnonzero(tr),name,64,True,42)
x,y=training[0]
losses=[];grads=[]
for m in [oldmodel,newmodel]:
    with tf.GradientTape() as tape:
        prob=m(x,training=True);loss=tf.reduce_mean(module.factual_bce(tf.constant(y),prob))
    grads.append(tape.gradient(loss,m.trainable_variables));losses.append(float(loss.numpy()))
loss_error=abs(losses[0]-losses[1]);assert loss_error<=1e-6
gradient_error=max(float(np.abs(a.numpy()-b.numpy()).max()) for a,b in zip(*grads))
assert gradient_error<=1e-6
padding_error=None
if name=='gru':
    subset=ix[:16];x=batch.inputs(subset);before=oldmodel(x,training=False).numpy()
    x['sequence'][np.arange(60)[None,:]>=lengths[subset,None]]=12345
    changed=oldmodel(x,training=False).numpy()
    x['sequence']=np.concatenate([x['sequence'],np.full((16,7,65),999,dtype='float32')],axis=1)
    longer=oldmodel(x,training=False).numpy()
    padding_error=float(max(np.abs(before-changed).max(),np.abs(before-longer).max()));assert padding_error<=1e-5
result={'status':'passed','model':name,'max_abs_reload_prediction_error':reloaderror,'new_definition_max_abs_prediction_error':equivalence,'new_definition_observed_loss_error':loss_error,'new_definition_gradient_error':gradient_error,'padding_error':padding_error,'initial_hash_matches':True,'parameters_match':True,'score':score}
print('AUDIT_RESULT='+json.dumps(result))
"""
def fresh_verify(name):
    started=time.perf_counter()
    env=os.environ.copy();env['PYTHONIOENCODING']='utf-8'
    process=subprocess.run([sys.executable,'-c',FRESH_CODE,str(ROOT),str(PREVIOUS),name],capture_output=True,text=True,encoding='utf-8',errors='replace',env=env)
    if process.returncode:print(process.stdout,process.stderr)
    process.check_returncode()
    result=json.loads(next(line for line in process.stdout.splitlines() if line.startswith('AUDIT_RESULT=')).split('=',1)[1])
    result['audit_seconds']=time.perf_counter()-started
    (OUT/f'{name}_fresh_reload_audit.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    summaries[name]['fresh_audit']=result;summaries[name]['reused_valid']=True
    print(name,'PASS:',result)
    return result
'''
cells=[md('# 80. MLP·GRU 저장 최고 모델의 재사용 감사\n\n최대50·batch64·seed42 공통 학습의 기존 공식 p10 기록을 **patience5에서 최초 종료하는 시점까지만** 재생합니다. 새 학습을 실행한 것으로 표현하지 않습니다. p5 이전의 최고 epoch가 현재 저장된 best.keras와 동일할 때만 재사용합니다. 최종 테스트·새 시드·가중치 업데이트는 실행하지 않습니다.'),
md('## 1. 입력·환경·공통 설정\n확인: 기존 전체 개발 입력120,023/40,008, 분할·테스트 제외 근거·파일 잠금, 패키지 버전. 대용량 파일은 이전 전체 SHA와 현재 크기/mtime를 연결하며 중복 재생성하지 않습니다.'),code(boot),
md('## 2. 기록 재생 규칙\n엄격한 최고점 갱신만 개선으로 세며 동점은 먼저 나온 epoch입니다. 5회 연속 미개선에 처음 도달한 시점에서 멈춥니다. 현재 저장된 최고 모델이 그 이전의 최고와 같은 epoch/점수인지 확인합니다. 공식 MLP 시도002만 사용하며 무효 시도001은 제외합니다.'),code(replay),
md('## 3. MLP 기록 재생\n확인: 종료8·선택3. 기존 실제13epoch 실행과 구분합니다.'),code("replay('mlp')"),
md('## 4. GRU 기록 재생\n확인: 종료10·선택5. 기존 실제15epoch 실행과 구분합니다.'),code("replay('gru')"),
md('## 5. 새 Python 프로세스 검증 원문\n기존 직렬화 정의로 저장 모델을 열고 전체 검증40,008명의 저장 예측과 대조합니다. 이번 기본 구성의 모델 정의를 다시 초기화해 초기 해시·파라미터 shape를 대조하고, 저장 가중치를 이식해 전체 예측과 실제 첫 학습배치의 관측조건 손실/gradient가 같은지 확인합니다. gradient 계산만 하며 optimizer 업데이트는 없습니다. 평가 동점 순서를 직접 다시 계산합니다. GRU 추가 입력 마스크는 기존의0패딩에서 항등 연산인지도 검증됩니다.'),code(fresh),
md('## 6. MLP 별도 프로세스 감사\n확인: 예측/손실/gradient 오차≤1e-6, 선정12,002, 최고 점수 일치.'),code("fresh_verify('mlp')"),
md('## 7. GRU 별도 프로세스 감사\n확인: 예측/손실/gradient 오차≤1e-6, 패딩 변경 오차≤1e-5, 선정12,002, 최고 점수 일치.'),code("fresh_verify('gru')"),
md('## 8. 판정·기록\n최고 모델을 새 실행으로 복사하거나 이름을 바꾸지 않고 원본 경로와 해시로 연결합니다. p5 시간은 관측 기록의 prefix 합계이며 새 p5 fit 실측 시간이 아닙니다. 원래p10 메모리도 전체 원실행의 샘플링 수치입니다. 반복 시드 성능으로 일반화하거나 우승을 결정하지 않습니다.'),code('''assert len(summaries)==2 and all(s['reused_valid'] for s in summaries.values())
result={'status':'passed','method':'strict first-stop p5 replay with identical recoverable saved best; no fitting','models':summaries,
        'source_commit':'ffce1f3f650f4384f785c8b89570408c34a9e802','new_training_runs':0,'final_test_evaluations':0,'versions':versions,
        'notes':['Stored p10 best is identical to p5 prefix best for both models. No later checkpoint is borrowed.',
                 'The unused later epochs remain preserved in the original run and are excluded from p5 replay curves.',
                 'This does not prove a fresh p5 run would have bitwise identical wall time. Prefix epoch costs are recorded observations.']}
(OUT/'reuse_summary.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
display(pd.DataFrame([{'model':n,'p5_stop':s['p5_stop_epoch'],'best_epoch':s['best_epoch'],'effect_pp':100*s['best_validation']['uplift_at_30'],'gain_pp':100*s['best_validation']['selection_gain'],'prefix_seconds':s['replayed_epoch_seconds'],'valid':s['reused_valid']} for n,s in summaries.items()]))
print('재사용 감사 PASS; 새 학습0회; 최종 테스트0회; 원본 보존')''')]
nb=nf.v4.new_notebook(cells=cells,metadata={'kernelspec':{'name':'incrementalvalue-comparison','display_name':'Incremental Value comparison (Python 3.12.6)','language':'python'},'language_info':{'name':'python','version':'3.12.6'}})
nf.validate(nb);nf.write(nb,root/'notebooks/80_reuse_mlp_gru_audit.ipynb')
print('audit notebook authored')
