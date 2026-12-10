"""Author four visible limited-ML notebooks; this authoring tool never fits."""
from pathlib import Path
import ast, hashlib, json, textwrap
import nbformat as nbf

ROOT=Path(__file__).resolve().parents[1]
PROJECT=ROOT.parent.parent
INPUTS=PROJECT/'.local/restart_v1_full_20261105/inputs'
manifest=json.loads((INPUTS/'manifest.json').read_text(encoding='utf-8'))
features=manifest['static_features']
feature_hash=hashlib.sha256(json.dumps(features,ensure_ascii=False,separators=(',',':')).encode()).hexdigest()
settings=[('20_ml_lr_C1.ipynb','lr_C1','LogisticRegression',1.0,None),
          ('21_ml_lr_C01.ipynb','lr_C01','LogisticRegression',.1,None),
          ('22_ml_hgb_L15.ipynb','hgb_L15','HistGradientBoostingClassifier',None,15),
          ('23_ml_hgb_L31.ipynb','hgb_L31','HistGradientBoostingClassifier',None,31)]
config={'scope':'limited ML comparison; four T-learner configurations only',
        'source_commit':'885ab6a380023289076f2012346f93e6b52658e1','random_state':42,
        'input_features':features,'input_feature_order_sha256':feature_hash,
        'input_manifest_sha256':hashlib.sha256((INPUTS/'manifest.json').read_bytes()).hexdigest(),
        'lr_equivalent_L2_API':{'l1_ratio':0.0,'penalty':'installed default deprecated sentinel maps internally to l2',
            'source':'sklearn/linear_model/_logistic.py:1116-1119, installed sklearn1.8.0'},
        'settings':[{'id':cid,'family':fam,'C':C,'max_leaf_nodes':L,'tie_order':i} for i,(_,cid,fam,C,L) in enumerate(settings)],
        'lr':{'solver':'lbfgs','l1_ratio':0.0,'max_iter':1000,'tol':1e-4,'class_weight':None,
              'random_state':42,'warm_start':False,'convergence_warning_retry_max_iter':3000,'convergence_warning_retries':1},
        'hgb':{'loss':'log_loss','learning_rate':.05,'max_iter':200,'min_samples_leaf':50,
               'l2_regularization':1.0,'max_features':1.0,'categorical_features':None,
               'early_stopping':False,'random_state':42,'class_weight':None,'warm_start':False},
        'technical_retries_after_first':2,'prediction_threads':2,'fit_threads':2,
        'selection':'largest unrounded validation selection gain; exact tie first specified setting',
        'no_test_read':True,'no_training_in_authoring':True}
(ROOT/'ml').mkdir(exist_ok=True)
(ROOT/'notebooks').mkdir(exist_ok=True)
(ROOT/'ml/ml_config.json').write_text(json.dumps(config,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')

def md(s):return nbf.v4.new_markdown_cell(textwrap.dedent(s).strip())
def code(s,tags=None):
    cell=nbf.v4.new_code_cell(textwrap.dedent(s).strip())
    if tags:cell.metadata['tags']=tags
    return cell

BOOT=r'''
from pathlib import Path
import sys,json,hashlib,time,platform,importlib.metadata,warnings,threading,os,subprocess
from datetime import datetime,timezone
import numpy as np
import pandas as pd
import psutil,joblib,sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.exceptions import ConvergenceWarning
from threadpoolctl import threadpool_limits
from IPython.display import display
PROJECT=next(p for p in [Path.cwd(),*Path.cwd().parents] if (p/'AGENTS.md').is_file() and (p/'.local').is_dir())
ROOT=PROJECT/'.local/restart_v1_final_20261105'
sys.path.insert(0,str(ROOT/'support'))
from metrics import evaluate
from protocol import verify_lock
from training_budget import authorize_fit,set_status
PROTOCOL=json.loads((ROOT/'protocol.json').read_text(encoding='utf-8'))
MLCFG=json.loads((ROOT/'ml/ml_config.json').read_text(encoding='utf-8'))
INPUTS=(ROOT/PROTOCOL['inputs']).resolve();SPLIT=(ROOT/PROTOCOL['split']).resolve()
def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(8*1024**2),b''):h.update(b)
    return h.hexdigest()
def write_json(path,value):Path(path).write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
assert PROTOCOL['source_commit']==MLCFG['source_commit']=='885ab6a380023289076f2012346f93e6b52658e1'
assert PROTOCOL['bootstrap']['seed']==20261105 and PROTOCOL['bootstrap']['interval']=='percentile'
assert PROTOCOL['bootstrap']['primary_contrast']=='DL selection_gain minus ML selection_gain'
versions={p:importlib.metadata.version(p) for p in ['numpy','pandas','scikit-learn','joblib','psutil','threadpoolctl','nbformat']}
assert sklearn.__version__=='1.8.0'
print('제한 ML 비교: 한 설정의 미발송/발송 분류모델 두 개만 학습합니다.')
print('Python:',platform.python_version(),'환경:',versions)
print('전체 작업 시작(KST):',PROTOCOL['task_start_kst'],'신규 학습/재시도 마감:',PROTOCOL['new_training_deadline_kst'])
print('확인할 출력: 설정ID·입력91개·학습120023/검증40008·최종테스트0명')
'''

LOAD=r'''
# DL 대표가 유효하게 선정된 뒤에만 ML 학습 단계로 넘어갑니다.
dl_gate=ROOT/'dl_representative.json'
assert dl_gate.is_file(),'DL representative must be selected before ML comparison starts.'
dl_record=json.loads(dl_gate.read_text(encoding='utf-8'))
assert dl_record.get('status') in ['passed','selected','valid'],'No valid DL representative: do not start ML stage.'
lock=verify_lock(ROOT,INPUTS)
meta=json.loads((INPUTS/'manifest.json').read_text(encoding='utf-8'))
assert sha(INPUTS/'manifest.json')==MLCFG['input_manifest_sha256']
assert meta['static_features']==MLCFG['input_features'] and len(meta['static_features'])==91
assert hashlib.sha256(json.dumps(meta['static_features'],ensure_ascii=False,separators=(',',':')).encode()).hexdigest()==MLCFG['input_feature_order_sha256']
with np.load(INPUTS/'customers.npz',allow_pickle=False) as data:
    ids=data['client_id'];is_train=data['is_train'];static=data['static']
    target=data['target'];treatment=data['treatment']
train_indices=np.flatnonzero(is_train);valid_indices=np.flatnonzero(~is_train)
assert len(train_indices)==120023 and len(valid_indices)==40008 and static.shape==(160031,91)
assert meta['final_test_included'] is False and np.isfinite(static).all()
assert len(set(ids))==160031 and np.isin(target,[0,1]).all() and np.isin(treatment,[0,1]).all()
split=pd.read_csv(SPLIT,dtype=str).set_index('client_id')['split']
assert split.loc[ids[train_indices]].eq('train').all() and split.loc[ids[valid_indices]].eq('validation').all()
assert not set(ids).intersection(split.index[split.eq('test')])
group_indices={t:train_indices[treatment[train_indices]==t] for t in [0,1]}
for condition,index in group_indices.items():
    assert np.all(treatment[index]==condition) and len(np.unique(target[index]))==2
assert len(group_indices[0])+len(group_indices[1])==120023
valid_ids=ids[valid_indices];valid_t=treatment[valid_indices];valid_y=target[valid_indices]
X_valid=static[valid_indices]
validation_order_encoding='UTF-8; str IDs joined with LF; no trailing LF'
validation_order_hash=hashlib.sha256('\n'.join(map(str,valid_ids)).encode('utf-8')).hexdigest()
validation_numpy_order_hash=hashlib.sha256(valid_ids.tobytes()).hexdigest()
assert validation_order_hash=='dbf1c148cc07ccf41b48631ef2e2b9222a3237701090e2c03d955adca34d9072'
print('입력 shape:',static.shape,'학습/검증:',len(train_indices),len(valid_indices),'최종테스트:0')
print('조건별 실제 학습고객 수:',{str(k):len(v) for k,v in group_indices.items()})
print('전처리 적합/입력 재생성 없음. 시퀀스 배열도 읽지 않습니다.')
'''

MODEL=r'''
def make_estimator(max_iter=None):
    if FAMILY=='LogisticRegression':
        # sklearn1.8 설치 소스에서 기본 penalty + l1_ratio=0 경로는 L2입니다.
        return LogisticRegression(C=C_VALUE,solver='lbfgs',l1_ratio=0.0,
                                  max_iter=1000 if max_iter is None else max_iter,tol=1e-4,
                                  class_weight=None,random_state=42,warm_start=False)
    return HistGradientBoostingClassifier(loss='log_loss',learning_rate=.05,max_iter=200,
        max_leaf_nodes=LEAVES,min_samples_leaf=50,l2_regularization=1.0,max_features=1.0,
        categorical_features=None,early_stopping=False,random_state=42,class_weight=None,warm_start=False)
models={0:make_estimator(),1:make_estimator()}
for model in models.values():
    assert not hasattr(model,'classes_') and model.get_params()['warm_start'] is False
if FAMILY=='LogisticRegression':
    assert models[0].get_params()['l1_ratio']==0 and models[0].get_params()['penalty']=='deprecated'
    api_note='sklearn1.8: default penalty sentinel + l1_ratio=0 maps to pure L2 (_logistic.py1116-1119)'
else:api_note='HGB log_loss, exactly200 iterations, early_stopping=False, no categorical features'
print('실제 생성 설정:',models[0].get_params())
print('손실 의미: 조건0 모델에는 실제미발송 고객 정답만, 조건1 모델에는 실제발송 고객 정답만 제공합니다.')
print('반대 조건의 가상 정답을 생성하지 않습니다. 예측 두 확률의 p1-p0만 순위 점수로 씁니다.')
'''

MEMORY=r'''
class MemoryMonitorML:
    def __init__(self,interval=.2):self.interval=interval;self.samples=[];self.done=threading.Event()
    def start(self):
        self.process=psutil.Process();self.started=time.perf_counter()
        self.samples.append((self.process.memory_info().rss,psutil.virtual_memory().available))
        def sample():
            while not self.done.is_set():
                self.samples.append((self.process.memory_info().rss,psutil.virtual_memory().available))
                self.done.wait(self.interval)
        self.thread=threading.Thread(target=sample,daemon=True);self.thread.start();return self
    def stop(self):
        self.done.set();self.thread.join()
        return {'sample_interval_seconds':self.interval,'samples':len(self.samples),
                'sampled_max_kernel_rss_bytes':max(x[0] for x in self.samples),
                'minimum_available_system_memory_bytes':min(x[1] for x in self.samples),
                'note':'Sampled kernel RSS includes input and sklearn/BLAS; not true instantaneous peak or GPU memory.'}
FOLDER.mkdir(parents=True,exist_ok=False)
fit_attempts=[];head_measurements={};convergence_retries=0
write_json(FOLDER/'configuration.json',{'configuration_id':CONFIG_ID,'family':FAMILY,'C':C_VALUE,'max_leaf_nodes':LEAVES,
    'seed':42,'attempt':ATTEMPT,'protocol_sha256':sha(ROOT/'protocol.json'),'ml_config_sha256':sha(ROOT/'ml/ml_config.json'),
    'feature_order_sha256':MLCFG['input_feature_order_sha256'],'api_note':api_note,'original_parameters':models[0].get_params()})
set_status(ROOT,RUN_ID,'pending',attempt=ATTEMPT,configuration=CONFIG_ID,phase='ML model inputs and settings checked')
print('각 실제fit 직전에 공통6시간 마감을 검사합니다. 기술적 재시도는 새attempt에 보존하며 낮은 점수로 재실행하지 않습니다.')
'''

def fit_code(condition):
    return r'''
condition=CONDITION
index=group_indices[condition]
monitor=MemoryMonitorML().start();head_started=time.perf_counter();head_status='running'
try:
    authorize_fit(ROOT,RUN_ID,ATTEMPT,fit_label=f'p{condition} initial')
    set_status(ROOT,RUN_ID,'running',attempt=ATTEMPT,condition=condition,phase='ML initial fit')
    one_started=time.perf_counter()
    fit_attempts.append({'condition':condition,'fit_label':'initial','max_iter':models[condition].max_iter,'status':'running'})
    write_json(FOLDER/'fit_attempts.json',fit_attempts)
    with threadpool_limits(limits=2),warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        models[condition].fit(static[index],target[index])
    warning_rows=[{'category':w.category.__name__,'message':str(w.message)} for w in caught]
    has_convergence_warning=any(issubclass(w.category,ConvergenceWarning) for w in caught)
    fit_attempts[-1].update({'seconds':time.perf_counter()-one_started,'warnings':warning_rows,
                         'status':'convergence_warning' if has_convergence_warning else 'completed'})
    write_json(FOLDER/'fit_attempts.json',fit_attempts)
    if has_convergence_warning:
        assert FAMILY=='LogisticRegression','Unexpected convergence warning must be investigated.'
        # 指定条件の技術的収束確認だけを一度実施し、最初のファイルも保持します。
        joblib.dump(models[condition],FOLDER/f'p{condition}_initial_max_iter1000_convergence_warning.joblib')
        authorize_fit(ROOT,RUN_ID,ATTEMPT,fit_label=f'p{condition} allowed convergence retry max_iter3000')
        models[condition]=make_estimator(max_iter=3000)
        assert not hasattr(models[condition],'classes_') and models[condition].get_params()['warm_start'] is False
        set_status(ROOT,RUN_ID,'running',attempt=ATTEMPT,condition=condition,phase='Allowed LR convergence retry1000 to3000')
        one_started=time.perf_counter()
        fit_attempts.append({'condition':condition,'fit_label':'authorized convergence retry','max_iter':3000,'status':'running'})
        write_json(FOLDER/'fit_attempts.json',fit_attempts)
        with threadpool_limits(limits=2),warnings.catch_warnings(record=True) as retry_caught:
            warnings.simplefilter('always')
            models[condition].fit(static[index],target[index])
        retry_warning=any(issubclass(w.category,ConvergenceWarning) for w in retry_caught)
        fit_attempts[-1].update({'seconds':time.perf_counter()-one_started,
            'warnings':[{'category':w.category.__name__,'message':str(w.message)} for w in retry_caught],
            'status':'convergence_warning' if retry_warning else 'completed'})
        convergence_retries+=1;write_json(FOLDER/'fit_attempts.json',fit_attempts)
        assert not retry_warning,'Still not converged after authorized max_iter3000 retry: technical failure, no performance retry.'
    np.testing.assert_array_equal(models[condition].classes_,[0,1])
    assert models[condition].n_features_in_==91
    if FAMILY=='HistGradientBoostingClassifier':assert models[condition].n_iter_==200
    joblib.dump(models[condition],FOLDER/f'model_p{condition}.joblib')
    head_status='completed'
except BaseException as exc:
    head_status='budget_skipped' if exc.__class__.__name__=='TrainingWindowClosed' else 'failed'
    if fit_attempts and fit_attempts[-1]['status']=='running':
        fit_attempts[-1].update({'status':'failed','exception_type':type(exc).__name__,'message':str(exc),'seconds':time.perf_counter()-one_started})
    write_json(FOLDER/f'p{condition}_failure.json',{'status':head_status,'exception_type':type(exc).__name__,
        'message':str(exc),'condition':condition,'is_technical_exclusion':head_status=='failed'})
    set_status(ROOT,RUN_ID,head_status,attempt=ATTEMPT,condition=condition,error_type=type(exc).__name__,error=str(exc))
    raise
finally:
    write_json(FOLDER/'fit_attempts.json',fit_attempts)
    memory=monitor.stop();head_measurements[str(condition)]={'seconds':time.perf_counter()-head_started,
        'status':head_status,'memory':memory,'training_customers':len(index)}
    write_json(FOLDER/'fit_measurements.json',{'head_measurements':head_measurements,'fit_attempts':fit_attempts,
        'actual_fit_attempts':len(fit_attempts),'convergence_retries':convergence_retries})
print('完了条件:',condition,'学習顧客:',len(index),'反復数:',np.asarray(models[condition].n_iter_).tolist())
print('実測秒/RSS GiB:',head_measurements[str(condition)]['seconds'],memory['sampled_max_kernel_rss_bytes']/1024**3)
'''.replace('CONDITION',str(condition)).replace('# 指定条件の技術的収束確認だけを一度実施し、最初のファイルも保持します。','# 허용된 같은 조건의 수렴 재시도만 한 번 수행하고 첫 모델 파일도 보존합니다.').replace("print('完了条件:',condition,'学習顧客:',len(index),'反復数:'","print('완료 조건:',condition,'학습 고객:',len(index),'실제 반복 수:'").replace("print('実測秒/RSS GiB:'","print('실측 초/RSS GiB:'")

EVALUATE=r'''
inference_started=time.perf_counter()
with threadpool_limits(limits=2):
    prediction=np.column_stack([models[c].predict_proba(X_valid)[:,list(models[c].classes_).index(1)] for c in [0,1]])
validation_inference_seconds=time.perf_counter()-inference_started
assert prediction.shape==(40008,2) and np.isfinite(prediction).all() and ((prediction>=0)&(prediction<=1)).all()
uplift=prediction[:,1]-prediction[:,0]
validation=evaluate(valid_ids,valid_t,valid_y,uplift)
assert validation['selected']==12002 and validation['selection_gain'] is not None
observed=prediction[np.arange(len(valid_ids)),valid_t.astype(int)]
observed=np.clip(observed,1e-7,1-1e-7)
validation_bce=float(np.mean(-valid_y*np.log(observed)-(1-valid_y)*np.log1p(-observed)))
# 독립 수동 전역정렬: 고객ID 배열과 동점 해시는 한 번만 만듭니다.
keys=[hashlib.sha256(('IncrementalValue-tie-v1:'+str(cid)).encode()).hexdigest() for cid in valid_ids]
selected=np.asarray(sorted(range(40008),key=lambda i:(-float(uplift[i]),keys[i],str(valid_ids[i])))[:12002])
selected_t=valid_t[selected];selected_y=valid_y[selected]
manual_effect=float(selected_y[selected_t==1].mean()-selected_y[selected_t==0].mean())
assert validation['uplift_at_30']==manual_effect
assert validation['whole_population_uplift']==float(valid_y[valid_t==1].mean()-valid_y[valid_t==0].mean())
np.savez_compressed(FOLDER/'validation_predictions.npz',client_id=valid_ids,treatment=valid_t,target=valid_y,
                    p0=prediction[:,0],p1=prediction[:,1],uplift=uplift)
print('전체 검증고객:',len(valid_ids),'전역 선정:',validation['selected'])
display(pd.DataFrame([{'selected_effect_pp':100*validation['uplift_at_30'],
                      'whole_population_effect_pp':100*validation['whole_population_uplift'],
                      'selection_gain_pp':100*validation['selection_gain'],
                      'factual_validation_bce':validation_bce,'inference_seconds':validation_inference_seconds}]))
print('선정군 효과·전체 고객 효과·차이(선정 이득)를 구분했습니다. 고객별 자료는 로컬 NPZ에만 저장합니다.')
'''

SAVE=r'''
model_artifacts={f'p{c}':{'path':str((FOLDER/f'model_p{c}.joblib').resolve()),'sha256':sha(FOLDER/f'model_p{c}.joblib'),
    'parameters':models[c].get_params(),'n_iter':np.asarray(models[c].n_iter_).tolist()} for c in [0,1]}
fit_seconds=sum(h['seconds'] for h in head_measurements.values())
memory={'sampled_max_kernel_rss_bytes':max(h['memory']['sampled_max_kernel_rss_bytes'] for h in head_measurements.values()),
        'minimum_available_system_memory_bytes':min(h['memory']['minimum_available_system_memory_bytes'] for h in head_measurements.values()),
        'sample_interval_seconds':.2,'note':'Maximum sampled kernel RSS across both head fits, includes data/framework; not GPU/true peak.'}
checks={'observed_condition_only_training':True,'no_counterfactual_labels_created':True,'feature_count':91,
        'feature_order_sha256':MLCFG['input_feature_order_sha256'],'validation_customer_order_sha256':validation_order_hash,'validation_customer_order_encoding':validation_order_encoding,
        'validation_customer_order_numpy_bytes_sha256':validation_numpy_order_hash,
        'global_selected':12002,'manual_global_metric_check':'passed','final_test_customers':0,
        'no_preprocessing_refit_or_new_features':True,'fixed_random_state':42,'warm_started':False,
        'technical_validity_not_score_threshold':True,'source_input_sha256':{k:v['sha256'] for k,v in lock['files'].items()}}
write_json(FOLDER/'technical_checks.json',checks)
summary={'status':'trained_pending_reload','purpose':'limited four-setting ML comparison','configuration_id':CONFIG_ID,
    'family':FAMILY,'learner':'T-learner','seed':42,'attempt':ATTEMPT,'protocol_sha256':sha(ROOT/'protocol.json'),
    'ml_config_sha256':sha(ROOT/'ml/ml_config.json'),'source_commit':PROTOCOL['source_commit'],
    'train_customers':120023,'validation_customers':40008,'final_test_customers':0,'selected_customers':12002,
    'input_features':91,'feature_order_sha256':MLCFG['input_feature_order_sha256'],
    'validation_customer_order_sha256':validation_order_hash,'validation_customer_order_encoding':validation_order_encoding,
        'validation_customer_order_numpy_bytes_sha256':validation_numpy_order_hash,'validation':validation,'best_validation':validation,
    'factual_validation_bce':validation_bce,'training_bce':'not recomputed; no extra full-training evaluation',
    'fit_seconds':fit_seconds,'head_measurements':head_measurements,'memory':memory,
    'validation_inference_seconds':validation_inference_seconds,'actual_classifier_fit_attempts':len(fit_attempts),
    'convergence_retry_count':convergence_retries,'model_artifacts':model_artifacts,'api_note':api_note,
    'python':platform.python_version(),'versions':versions,'fit_threads':2,'warm_started':False,
    'artifacts':{'validation_predictions':str((FOLDER/'validation_predictions.npz').resolve()),
                 'fit_measurements':str((FOLDER/'fit_measurements.json').resolve())},
    'validity':{'eligible':False,'reason':'Await separate-process reload verification; normal low score is not exclusion.'}}
write_json(FOLDER/'summary.json',summary)
print('저장 경로:',FOLDER,'조건별 모델SHA와 실제 설정을 기록했습니다.')
print('HGB는 고정200회, LR은 수렴 반복 수를 기록합니다. 없는 epoch별 손실곡선을 만들어 넣지 않습니다.')
'''

FRESH_CODE=r'''
import sys,json,hashlib,time
from pathlib import Path
import numpy as np,joblib
from threadpoolctl import threadpool_limits
root=Path(sys.argv[1]);folder=Path(sys.argv[2]);sys.path.insert(0,str(root/'support'))
from metrics import evaluate
protocol=json.loads((root/'protocol.json').read_text(encoding='utf-8'))
inputs=(root/protocol['inputs']).resolve()
summary=json.loads((folder/'summary.json').read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
with np.load(inputs/'customers.npz',allow_pickle=False) as data:
    keep=np.flatnonzero(~data['is_train']);ids=data['client_id'][keep];x=data['static'][keep]
    t=data['treatment'][keep];y=data['target'][keep]
models=[]
for c in [0,1]:
    file=folder/f'model_p{c}.joblib'
    assert sha(file)==summary['model_artifacts'][f'p{c}']['sha256']
    model=joblib.load(file);assert model.n_features_in_==91
    np.testing.assert_array_equal(model.classes_,[0,1]);models.append(model)
started=time.perf_counter()
with threadpool_limits(limits=2):
    p=np.column_stack([m.predict_proba(x)[:,list(m.classes_).index(1)] for m in models])
prediction_seconds=time.perf_counter()-started
with np.load(folder/'validation_predictions.npz',allow_pickle=False) as saved:
    np.testing.assert_array_equal(ids,saved['client_id']);np.testing.assert_array_equal(t,saved['treatment']);np.testing.assert_array_equal(y,saved['target'])
    expected=np.column_stack([saved['p0'],saved['p1']]);error=float(np.abs(p-expected).max())
    np.testing.assert_allclose(p,expected,rtol=0,atol=1e-12)
u=p[:,1]-p[:,0];score=evaluate(ids,t,y,u)
keys=[hashlib.sha256(('IncrementalValue-tie-v1:'+str(cid)).encode()).hexdigest() for cid in ids]
sel=np.asarray(sorted(range(len(ids)),key=lambda i:(-float(u[i]),keys[i],str(ids[i])))[:12002])
tt=t[sel];yy=y[sel];manual=float(yy[tt==1].mean()-yy[tt==0].mean())
assert score['selected']==12002 and score['uplift_at_30']==manual
assert score==summary['validation']
observed=np.clip(p[np.arange(len(t)),t.astype(int)],1e-7,1-1e-7)
bce=float(np.mean(-y*np.log(observed)-(1-y)*np.log1p(-observed)))
assert abs(bce-summary['factual_validation_bce'])<1e-12
result={'status':'passed','configuration_id':summary['configuration_id'],'max_abs_prediction_error':error,
        'predictions_same_customer_order':True,'manual_global_metric_check':'passed','no_fit_called':True,
        'prediction_seconds':prediction_seconds,'factual_validation_bce':bce,**score}
print('FRESH_RELOAD_RESULT='+json.dumps(result))
'''

RELOAD=r'''
FRESH_RELOAD_CODE=FRESH_STRING
env=os.environ.copy();env['PYTHONIOENCODING']='utf-8'
reload_started=time.perf_counter()
completed=subprocess.run([sys.executable,'-c',FRESH_RELOAD_CODE,str(ROOT),str(FOLDER)],capture_output=True,
    text=True,encoding='utf-8',errors='replace',env=env)
if completed.returncode:print(completed.stdout,completed.stderr)
completed.check_returncode()
fresh=json.loads(next(line for line in completed.stdout.splitlines() if line.startswith('FRESH_RELOAD_RESULT=')).split('=',1)[1])
fresh['subprocess_wall_seconds']=time.perf_counter()-reload_started
write_json(FOLDER/'fresh_reload_verification.json',fresh)
assert fresh['status']=='passed' and fresh['selected']==12002
summary['status']='passed';summary['fresh_reload_verification']=fresh
summary['validity']={'eligible':True,'excluded':False,'reason':'All required technical checks passed; score is not a validity gate.'}
summary['reload_max_abs_error']=fresh['max_abs_prediction_error']
write_json(FOLDER/'summary.json',summary)
set_status(ROOT,RUN_ID,'completed',attempt=ATTEMPT,summary=str(FOLDER/'summary.json'),
           selection_gain=validation['selection_gain'],valid=True,eligible=True)
print('PASS: 별도 프로세스에서 두 모델 재로딩·검증 예측·전역 선정·관측조건BCE 일치')
display(pd.DataFrame([{'configuration':CONFIG_ID,'selected_effect_pp':100*validation['uplift_at_30'],
    'selection_gain_pp':100*validation['selection_gain'],'validation_bce':validation_bce,'fit_seconds':fit_seconds,
    'sampled_kernel_rss_GiB':memory['sampled_max_kernel_rss_bytes']/1024**3,
    'actual_classifier_fit_attempts':len(fit_attempts),'convergence_retries':convergence_retries,
    'reload_prediction_error':fresh['max_abs_prediction_error']}]))
print('이 설정은 유효 완료입니다. 낮은 점수여도 제외하거나 성능을 이유로 재시도하지 않습니다.')
'''.replace('FRESH_STRING',repr(textwrap.dedent(FRESH_CODE).strip()))

for filename,cid,family,C,leaves in settings:
    selector=f"CONFIG_ID={cid!r}\nFAMILY={family!r}\nC_VALUE={C!r}\nLEAVES={leaves!r}\nATTEMPT='001'\nRUN_ID='ml_'+CONFIG_ID\nFOLDER=ROOT/'runs'/'ml'/CONFIG_ID/('attempt_'+ATTEMPT)\nnp.random.seed(42)\nassert not FOLDER.exists(),'Existing output is preserved; use a new technical retry attempt, not a performance rerun.'\nprint('고정 설정:',CONFIG_ID,FAMILY,'C:',C_VALUE,'max_leaf_nodes:',LEAVES,'시도:',ATTEMPT)\nprint('출력:',FOLDER)"
    cells=[md(f'''# 제한 ML 비교: {cid}
        이 노트북은 {family} 한 설정의 T-learner입니다. 실제 미발송 고객으로 p0, 실제 발송 고객으로 p1을 따로 학습합니다. 네 설정 이외의 모델·피처·시드 탐색은 하지 않습니다. DL 대표 선정 후 새 커널에서 위부터 순서 실행하며 최종 테스트는 읽지 않습니다.'''),
        md('## 1. 프로토콜·환경 확인\n한국시간 시작/공통6시간 마감과 패키지 버전을 확인합니다. Python과 기존 sklearn 버전을 유지합니다.'),code(BOOT),
        md('## 2. 이번 한 설정과 새 출력 경로\n확인할 값: 설정ID, 고정random_state42, 새로운attempt 폴더입니다. 기술 오류의 재시도만 새attempt로 보존합니다.'),code(selector,['run-selector']),
        md('## 3. 기존 입력·고객 순서 검사\n학습120023명·검증40008명과 고객 요약91개를 그대로 씁니다. 최종 테스트0명·학습 적합 전처리·기존 피처순서를 확인합니다.'),code(LOAD),
        md('## 4. 두 조건별 모델과 관측 조건 손실\n같은 생성 설정의 두 모델이며 각 실제 조건의 고객 정답만 사용합니다. LR은 설치된 sklearn1.8의 l1_ratio=0 순수 L2 API, HGB는 고정200회입니다.'),code(MODEL),
        md('## 5. 저장·시간·메모리 준비\n학습 호출 바로 전에 공통 마감을 검사합니다. RSS는0.2초 샘플링이고 순간peak가 아닙니다.'),code(MEMORY),
        md('## 6. p0 학습: 실제 미발송 학습 고객만\n확인할 출력: 조건0·학습고객 수·실제 반복 수·초·RSS입니다. LR 수렴 경고일 때만 같은 C의 fresh3000 한 번을 허용합니다.'),code(fit_code(0)),
        md('## 7. p1 학습: 실제 발송 학습 고객만\n두 번째 모델 fit 직전에도 같은6시간 마감을 확인합니다. p0와 p1은 같은 고객의 반대 조건 정답을 만들어 학습하지 않습니다.'),code(fit_code(1)),
        md('## 8. 전체 검증 예측·전역 선정·관측조건BCE\n40008명의 두 확률을 모아 p1−p0 순위로 정확히12002명을 선정합니다. 기존 해시 동점 규칙을 적용하고 배치/조건별 따로 선정하지 않습니다.'),code(EVALUATE),
        md('## 9. 모델·설정·검사 저장\n조건별 joblib·고객별 NPZ는 로컬 전용입니다. 원본 고객행/예측 배열을 출력하지 않고 집계만 남깁니다. 추가 전체 학습자료 손실 재평가는 하지 않습니다.'),code(SAVE),
        md('## 10. 별도 프로세스 재로딩·예측 일치\n모델을 새 프로세스에서 읽어 전체 검증 예측·전역 지표·BCE를 대조합니다. 확인할 출력: 유효 완료, 예측 최대오차, 전역12002명입니다. 이 검사 후 정상 저점수도 유효 결과로 유지합니다.'),code(RELOAD)]
    nb=nbf.v4.new_notebook(cells=cells,metadata={'kernelspec':{'display_name':'Python (IncrementalValue comparison)','language':'python','name':'incrementalvalue-comparison'},'language_info':{'name':'python','version':'3.12.6'}})
    nbf.validate(nb)
    for cell in nb.cells:
        if cell.cell_type=='code':ast.parse(cell.source)
    nbf.write(nb,ROOT/'notebooks'/filename)
    print(filename,'code_cells',sum(c.cell_type=='code' for c in nb.cells),'UNEXECUTED')
writeup='''# 제한 ML 네 설정 실행 안내

각 Notebook은 새 커널에서 별도로 실행합니다. DL 대표가 유효 선정되어 dl_representative.json이 저장된 뒤에만 실행하며 부모 작업이 전역 최대2학습 병렬도를 관리합니다. 데이터는 기존 정적91차원 입력이고 최종 테스트는 읽지 않습니다.

- 20_ml_lr_C1.ipynb: LogisticRegression C1.0.
- 21_ml_lr_C01.ipynb: LogisticRegression C0.1.
- 22_ml_hgb_L15.ipynb: HGB max_leaf_nodes15.
- 23_ml_hgb_L31.ipynb: HGB max_leaf_nodes31.

핵심 생성·fit·전역예측·평가·joblib 저장/새프로세스 재로딩 코드는 노트북에서 직접 볼 수 있습니다. 보조 metrics.py는 기존 전역선정 함수, protocol.py는 기존 입력잠금, training_budget.py는 공통6시간 경계/상태를 처리합니다. ML에는 TensorFlow를 import하지 않습니다.

sklearn1.8.0 설치 소스 _logistic.py1116~1119를 읽어, 기본penalty sentinel와 l1_ratio=0 경로가 L2임을 확인했습니다. 기존환경을 변경하지 않고 이 동등API를 씁니다. LR수렴경고가 있을 때만 같은C의 max_iter3000을 새로 초기화해한번 재실행하며 원래1000결과와경고를 보존합니다.

각 구성은 조건0/1 실제고객으로 두 분류모델을 따로 학습합니다. 기술오류는 원인수정 뒤 같은조건으로 새attempt(최대추가2회)에 보존하며 낮은효과는재시도사유가아닙니다. 공통마감이 지나면 새fit·재시도는시작하지않고 이미시작한정상fit은끝냅니다. 불완전한T-learner는기술적미완료로기록합니다.

출력은 root/runs/ml/{configuration}/attempt_001/입니다. 두 model_p?.joblib와 validation_predictions.npz는 로컬전용입니다. summary.json·configuration.json·fit_attempts.json·fit_measurements.json·technical_checks.json·fresh_reload_verification.json은 집계/검사입니다. 모든정상유효완료는점수와관계없이성적표에남깁니다.
'''
(ROOT/'ml/README.md').write_text(writeup,encoding='utf-8')
