"""Author visible test notebooks only; never executes test data or models."""
from pathlib import Path
import nbformat as nb
ROOT=Path(__file__).resolve().parents[1]
(ROOT/'notebooks').mkdir(exist_ok=True)
def md(s):return nb.v4.new_markdown_cell(s)
def code(s):return nb.v4.new_code_cell(s.strip())
def save(name,cells):
    book=nb.v4.new_notebook(cells=cells,metadata={'kernelspec':{'display_name':'IncrementalValue comparison','language':'python','name':'incrementalvalue-comparison'},'language_info':{'name':'python','version':'3.12.6'}})
    nb.validate(book);nb.write(book,ROOT/'notebooks'/name)

common=r'''
from pathlib import Path
import sys,json,hashlib,time,platform,importlib.metadata
import numpy as np
import pandas as pd
from IPython.display import display
ROOT=next(p for p in [Path.cwd(),*Path.cwd().parents] if p.name=='restart_v1_final_20261105')
PROJECT=ROOT.parents[1]
sys.path.insert(0,str(ROOT/'test_support'))
from test_preprocessing import sha256,MemoryMonitor
FREEZE=ROOT/'freeze_manifest.json'
assert FREEZE.is_file(),'최종 대표 freeze가 먼저 필요합니다.'
freeze_sha=sha256(FREEZE);freeze=json.loads(FREEZE.read_text(encoding='utf-8'))
assert freeze['status']=='frozen'
assert freeze_sha==(ROOT/'freeze_manifest.sha256').read_text(encoding='ascii').strip(),'Freeze file changed after persisted hash'
assert sha256(ROOT/'protocol.json')==freeze['protocol_sha256'],'Protocol changed after freeze'
for name,expected in freeze['representative_evidence'].items():
    assert sha256(ROOT/name)==expected,'Representative evidence changed after freeze: '+name
assert freeze['dl']['seed']==42 and freeze['dl']['checkpoint_path']
assert set(freeze['ml']['model_paths'])=={'p0','p1'}
boot=freeze['bootstrap']
assert boot['replicates']==2000 and boot['seed']==20261105
assert boot['confidence']==.95 and boot['interval']=='percentile'
assert boot['primary_contrast']=='DL selection_gain minus ML selection_gain'
assert sha256(freeze['dl']['checkpoint_path'])==freeze['dl']['checkpoint_sha256']
for head in ['p0','p1']:assert sha256(freeze['ml']['model_paths'][head])==freeze['ml']['model_sha256'][head]
assert sha256(freeze['preprocessing']['manifest_path'])==freeze['preprocessing']['manifest_sha256']
assert sha256(freeze['split']['path'])==freeze['split']['sha256']
code_version=freeze['code_version']
assert code_version['remote_source_commit']==json.loads((ROOT/'protocol.json').read_text(encoding='utf-8'))['source_commit']
assert code_version['files_sha256'],'고정 코드 해시 목록이 필요합니다.'
for relative,expected in code_version['files_sha256'].items():
    frozen_code=(ROOT/relative).resolve()
    assert frozen_code.is_relative_to(ROOT.resolve()),'Frozen code path must remain in the experiment root'
    assert sha256(frozen_code)==expected,'Frozen code hash mismatch: '+relative
print('고정 코드 파일 SHA 확인:',len(code_version['files_sha256']))
print('고정 DL/ML 대표와 SHA 확인:',freeze['dl']['configuration_id'],freeze['ml']['configuration_id'])
print('freeze SHA:',freeze_sha,'bootstrap2000/seed20261105/95%percentile; 주차이=DL선정이득−ML선정이득')
print('Python:',platform.python_version(),'실행 시각:',pd.Timestamp.now(tz='Asia/Seoul').isoformat())
'''

save('40_test_input.ipynb',[
md('# 40. 고정 대표의 최종 테스트 입력 변환\nDL·ML 대표와 평가 규칙을 먼저 freeze한 뒤 실행합니다. 기존 학습120,023명에 적합한 중앙값·사전·스케일러를 그대로 적용합니다. 새 전처리 적합이나 개발 입력 덮어쓰기는 없습니다. 원자료 고객행은 출력하지 않습니다.'),
code(common),
md('## 1. 저장된 전처리 상태와 분할 확인\n확인 출력: 테스트40,008명, 학습/검증과 겹침0, 피처91/65. 학습에서 저장한 mean/scale만 복구하고 fit/partial_fit을 호출하지 않습니다. 집계 보조 원문은 test_support/preprocessing.py, test_support/test_preprocessing.py입니다. 원래 pandas 비교 함수는 original_build_inputs.py입니다.'),
code(r'''
from test_preprocessing import TestInputBuilder,source,COLS,HashingReader,frozen_scaler
import io
ATTEMPT='001'
OUT=ROOT/'test_inputs'/('attempt_'+ATTEMPT)
assert not OUT.exists(),'기존 실패/완료 자료를 보존하고 새 attempt를 사용하세요.'
train_meta=json.loads(Path(freeze['preprocessing']['manifest_path']).read_text(encoding='utf-8'))
assert train_meta['train_customers']==120023 and train_meta['validation_customers']==40008
assert train_meta['final_test_included'] is False
assert train_meta['static_features']==freeze['preprocessing']['static_features']
assert train_meta['sequence_features']==freeze['preprocessing']['sequence_features']
splits=pd.read_csv(freeze['split']['path'],dtype=str)
assert splits.client_id.is_unique and len(splits)==200039
test_ids=sorted(splits.loc[splits.split.eq('test'),'client_id'])
development=set(splits.loc[splits.split.ne('test'),'client_id'])
assert len(test_ids)==40008 and not development.intersection(test_ids)
assert len(train_meta['static_features'])==91 and len(train_meta['sequence_features'])==65
for name in train_meta['static_features']+train_meta['sequence_features']:
    assert not any(x in name for x in ['first_issue_date','first_redeem_date','product_quantity','trn_sum','netto'])
print('고정 테스트/개발 겹침:',len(test_ids),0,'피처91/65; 저장 연령 중앙값:',train_meta['age_median'])
print('새 학습/전처리 적합0; 원자료필요파일:',str(PROJECT/'data/raw/purchases.csv'))
'''),
md('## 2. 테스트 변환 준비\n원자료는 purchases.csv를 한 번 순서대로 스캔합니다. 선택한 테스트 고객만 집계하며, 최근60번째 영수증 경계·동일시각 묶음·영수증당 금액/포인트 한 번 규칙을 유지합니다. 변환한 실제 시점 뒤에0을 채웁니다. 시퀀스는 디스크 mmap으로 저장하고 매 청크 후 매핑을 재개방해 상주 메모리를 제한합니다.'),
code(r'''
started=time.perf_counter();monitor=MemoryMonitor().start()
builder=TestInputBuilder(PROJECT/'data/raw',OUT,test_ids,train_meta)
raw_path=source(PROJECT/'data/raw','purchases')
assert raw_path.suffix=='.csv','현재 검증한 비압축 CSV 단일스캔 경로만 허용합니다.'
before_stat={'bytes':raw_path.stat().st_size,'mtime_ns':raw_path.stat().st_mtime_ns}
print('시퀀스 디스크 예상 GiB:',round(40008*60*65*4/2**30,3),'청크500000행; 전체 RAM 복사 없음')
'''),
md('## 3. 한 번의 원자료 스캔\n확인 출력은 읽은 행 수·완료 고객 수·경과시간뿐입니다. 원자료 bytes의 SHA도 같은 읽기에서 계산합니다. 기존 개발 고객의 원자료 재집계나 입력 재생성은 하지 않습니다.'),
code(r'''
rows=0;carry=None;previous=None;scan_start=time.perf_counter()
try:
    with raw_path.open('rb') as source_handle:
        hashing=HashingReader(source_handle)
        with io.BufferedReader(hashing) as csv_stream:
            for chunk in pd.read_csv(csv_stream,usecols=COLS,dtype={x:str for x in ['client_id','transaction_id','transaction_datetime','store_id','product_id']},chunksize=500000):
                rows+=len(chunk)
                assert chunk.client_id.is_monotonic_increasing
                if previous is not None:assert previous<=chunk.client_id.iloc[0]
                previous=chunk.client_id.iloc[-1]
                if carry is not None:chunk=pd.concat([carry,chunk],ignore_index=True)
                last=chunk.client_id.iloc[-1];mask=chunk.client_id.eq(last)
                carry=chunk.loc[mask].copy();builder.process(chunk.loc[~mask])
                builder.recycle_mapping()
                print(json.dumps({'rows_scanned':rows,'test_customers_done':len(builder.seen),'seconds':round(time.perf_counter()-scan_start,2)}),flush=True)
            builder.process(carry)
        raw_sha=hashing.hexdigest();raw_bytes_read=hashing.bytes_read
    assert rows==45786568 and raw_bytes_read==before_stat['bytes']
    assert before_stat=={'bytes':raw_path.stat().st_size,'mtime_ns':raw_path.stat().st_mtime_ns}
    scan_seconds=time.perf_counter()-scan_start
    result=builder.finish()
finally:
    memory=monitor.stop()
    (OUT/'attempt_measurements.json').write_text(json.dumps({'seconds':time.perf_counter()-started,'memory':memory},indent=2),encoding='utf-8')
assert sha256(FREEZE)==freeze_sha
print('PASS: 테스트40008명 단일스캔·분할·영수증/시간 경계 검사; 전처리 적합0')
'''),
md('## 4. 결과 배열 검사와 별도 저장\n확인할 값은 고객40008×91, 시퀀스40008×60×65, 유한값·패딩0, 피처순서와 freeze 일치입니다. 테스트 자체로 스케일러나 사전을 고르지 않습니다. 32명 및 시각 묶음 예외의 집계는 원래 구현과 대조합니다.'),
code(r'''
seq=np.load(OUT/'sequence.npy',mmap_mode='r')
with np.load(OUT/'customers.npz',allow_pickle=False) as data:
    ids=data['client_id'];lengths=data['lengths'];static=data['static']
    assert np.array_equal(ids,np.asarray(test_ids)),'Customer order mismatch; identifiers suppressed'
    assert static.shape==(40008,91) and np.isfinite(static).all()
    assert data['target'].shape==(40008,) and data['treatment'].shape==(40008,)
    for start in range(0,len(ids),256):
        block=np.array(seq[start:start+256]);real=np.arange(60)[None,:]<lengths[start:start+len(block),None]
        assert np.isfinite(block).all() and (block[~real]==0).all()
        flagcols=[i for i,n in enumerate(train_meta['sequence_features']) if n.endswith('_flag') or n in ['same_store','store_comparison_unknown','new_store','first_observed','all_brands_unknown']]
        assert np.isin(block[real][:,flagcols],[0,1]).all()
seq._mmap.close()
manifest={'status':'passed','purpose':'frozen final test input transformation','freeze_sha256':freeze_sha,
          'preprocessing_source_manifest':freeze['preprocessing'],'split':freeze['split'],
          'static_features':train_meta['static_features'],'sequence_features':train_meta['sequence_features'],
          'test_customers':40008,'development_customers_included':0,'preprocessing_refit':False,
          'raw_path':str(raw_path),'raw_sha256_single_scan':raw_sha,'raw_rows_scanned':rows,'raw_bytes_read':raw_bytes_read,
          'scan_seconds':scan_seconds,'seconds':time.perf_counter()-started,'memory':memory,**result,
          'files_sha256':{f:sha256(OUT/f) for f in ['customers.npz','sequence.npy']},
          'helper_sha256':{p.name:sha256(p) for p in (ROOT/'test_support').glob('*.py') if p.name!='author_test_notebooks.py'}}
(OUT/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
(ROOT/'test_input_pointer.json').write_text(json.dumps({'status':'passed','folder':str(OUT),'manifest_sha256':sha256(OUT/'manifest.json'),'freeze_sha256':freeze_sha},indent=2),encoding='utf-8')
display({k:manifest[k] for k in ['test_customers','static_shape','sequence_shape','reference_comparison_customers','reference_comparison_max_abs_error','seconds']})
print('저장 위치:',OUT,'고객행·배열은 로컬에만 보존합니다.')
''')])

save('45_final_test.ipynb',[
md('# 45. 고정 DL·ML 대표의 최종 테스트\n대표 선정·seed42 파일·전처리·평가규칙을 freeze한 뒤 한 차례 평가합니다. 테스트에서 어느 결과가 나오든 모델·시드·저장epoch·피처·선정비율을 바꾸지 않습니다. 테스트 전체 효과를 새로 계산하며 검증의3.3239%p를 가져오지 않습니다.'),
code(common),
md('## 1. 테스트 입력과 모델 파일 무결성\n확인 출력: 테스트40008명, 정확히12002명 선정. 고정 모델 경로/SHA와 입력 변환의 freeze SHA가 같아야 다음 단계로 진행합니다.'),
code(r'''
pointer=json.loads((ROOT/'test_input_pointer.json').read_text(encoding='utf-8'))
assert pointer['status']=='passed' and pointer['freeze_sha256']==freeze_sha
INPUTS=Path(pointer['folder']);assert sha256(INPUTS/'manifest.json')==pointer['manifest_sha256']
test_meta=json.loads((INPUTS/'manifest.json').read_text(encoding='utf-8'))
assert test_meta['status']=='passed' and test_meta['freeze_sha256']==freeze_sha
assert test_meta['test_customers']==40008 and test_meta['preprocessing_refit'] is False
for f,expected in test_meta['files_sha256'].items():assert sha256(INPUTS/f)==expected
with np.load(INPUTS/'customers.npz',allow_pickle=False) as data:
    ids=data['client_id'];static=data['static'];lengths=data['lengths'];target=data['target'];treatment=data['treatment']
splits=pd.read_csv(freeze['split']['path'],dtype=str)
assert np.array_equal(ids,np.asarray(sorted(splits.loc[splits.split.eq('test'),'client_id']))),'Customer order mismatch; identifiers suppressed'
assert len(ids)==40008 and int(np.floor(.3*len(ids)))==12002 and len(set(ids))==40008
assert test_meta['static_features']==freeze['preprocessing']['static_features']
ATTEMPT='001';OUT=ROOT/'final_evaluation'/('attempt_'+ATTEMPT)
OUT.mkdir(parents=True,exist_ok=False)
print('고정 최종 DL seed:',freeze['dl']['seed'],'테스트 고객/선정:',len(ids),12002)
'''),
md('## 2. DL 대표 추론 — training=False\n소스 support/runtime.py의 검증된 배치 로더로64명씩 추론합니다. 대용량 시퀀스 전체를 TensorFlow로 복사하지 않습니다. 공유 Dropout을 사용한 대표라도 여기서는 비활성화됩니다.'),
code(r'''
import tensorflow as tf
tf.config.threading.set_intra_op_parallelism_threads(2)
tf.config.threading.set_inter_op_parallelism_threads(1)
sys.path.insert(0,str(ROOT/'support'))
from runtime import Batches,predict_batches
from model_objects import load_checkpoint
packed=np.column_stack([treatment,target]).astype('float32')
model_name=freeze['dl']['model']
sequence=None if model_name=='mlp' else np.load(INPUTS/'sequence.npy',mmap_mode='r')
dl=load_checkpoint(freeze['dl']['checkpoint_path'])
dl_batches=Batches(sequence,static,lengths,packed,np.arange(len(ids)),model_name,batch_size=64,shuffle=False,seed=42)
monitor=MemoryMonitor().start();start=time.perf_counter()
try:dl_prediction=predict_batches(dl,dl_batches)
finally:dl_seconds=time.perf_counter()-start;dl_memory=monitor.stop()
assert dl_prediction.shape==(40008,2)
print('DL 추론초:',dl_seconds,'확률 shape:',dl_prediction.shape,'training=False')
'''),
md('## 3. ML 대표 T-learner 추론\n미발송/발송 모델을 같은40008명에게 각각 적용합니다. 관측하지 않은 정답은 만들지 않습니다. 복구된 파일의 classes_ 순서를 확인한 뒤 구매확률 열을 고릅니다.'),
code(r'''
import joblib
from threadpoolctl import threadpool_limits
ml_models={head:joblib.load(path) for head,path in freeze['ml']['model_paths'].items()}
ml_prediction=np.empty((len(ids),2),dtype=np.float64)
monitor=MemoryMonitor().start();start=time.perf_counter()
try:
    with threadpool_limits(limits=2):
        for head,column in [('p0',0),('p1',1)]:
            model=ml_models[head];positive=np.flatnonzero(model.classes_==1)
            assert len(positive)==1
            for start_row in range(0,len(ids),4096):
                x=static[start_row:start_row+4096]
                ml_prediction[start_row:start_row+len(x),column]=model.predict_proba(x)[:,positive[0]]
finally:ml_seconds=time.perf_counter()-start;ml_memory=monitor.stop()
assert np.isfinite(ml_prediction).all() and ((ml_prediction>=0)&(ml_prediction<=1)).all()
print('ML 추론초:',ml_seconds,'확률 shape:',ml_prediction.shape)
'''),
md('## 4. 전체 테스트 전역 선정과 관측 조건 BCE\np1−p0 내림차순, 원래 고객 SHA 동점 규칙으로 정확히12002명을 고릅니다. 선정군 효과−테스트 전체 효과가 선정 이득입니다. DL 선정 이득−ML 선정 이득을 주 비교값으로 계산합니다.'),
code(r'''
from metrics import evaluate
def factual_bce(prediction):
    observed=prediction[np.arange(len(target)),treatment.astype(int)].astype(np.float64)
    p=np.clip(observed,1e-7,1-1e-7);y=target.astype(np.float64)
    return float(np.mean(-y*np.log(p)-(1-y)*np.log(1-p)))
rows=[]
for name,prediction,seconds,memory in [('DL',dl_prediction,dl_seconds,dl_memory),('ML',ml_prediction,ml_seconds,ml_memory)]:
    uplift=prediction[:,1]-prediction[:,0]
    metrics=evaluate(ids,treatment,target,uplift)
    assert metrics['selected']==12002
    tie=np.asarray([hashlib.sha256(('IncrementalValue-tie-v1:'+str(cid)).encode()).hexdigest() for cid in ids])
    selected=np.lexsort((ids,tie,-uplift))[:12002]
    yy=target[selected];tt=treatment[selected]
    manual=float(yy[tt==1].mean()-yy[tt==0].mean())
    assert metrics['uplift_at_30']==manual
    whole=float(target[treatment==1].mean()-target[treatment==0].mean())
    assert metrics['whole_population_uplift']==whole
    rows.append({'policy':name,'configuration_id':freeze[name.lower()]['configuration_id'],**metrics,
                 'selected_effect_pp':100*metrics['uplift_at_30'],'whole_effect_pp':100*whole,
                 'selection_gain_pp':100*metrics['selection_gain'],'factual_bce':factual_bce(prediction),
                 'inference_seconds_excluding_loading':seconds,'memory':memory})
primary=rows[0]['selection_gain']-rows[1]['selection_gain']
assert np.isclose(primary,rows[0]['uplift_at_30']-rows[1]['uplift_at_30'],atol=1e-12,rtol=0)
display(pd.DataFrame([{k:v for k,v in row.items() if k!='memory'} for row in rows]))
print('주 비교 DL 선정이득−ML 선정이득:',100*primary,'%p')
'''),
md('## 5. 로컬 예측·집계 저장과 정책 고정 확인\n노트북에는 고객별 예측을 출력하지 않고 파일로만 저장합니다. 이후 부트스트랩은 이 저장 예측만 사용합니다. 성능에 따른 재학습·모델 재선정은 없습니다.'),
code(r'''
assert sha256(FREEZE)==freeze_sha
assert sha256(freeze['dl']['checkpoint_path'])==freeze['dl']['checkpoint_sha256']
for head in ['p0','p1']:assert sha256(freeze['ml']['model_paths'][head])==freeze['ml']['model_sha256'][head]
np.savez(OUT/'final_predictions.npz',client_id=ids,target=target,treatment=treatment,dl_p0=dl_prediction[:,0],dl_p1=dl_prediction[:,1],ml_p0=ml_prediction[:,0],ml_p1=ml_prediction[:,1])
result={'status':'passed','purpose':'one frozen final evaluation stage','freeze_sha256':freeze_sha,
        'test_input_manifest_sha256':pointer['manifest_sha256'],'test_customers':40008,'selected_customers':12002,
        'rows':rows,'primary_contrast':'DL selection_gain minus ML selection_gain',
        'primary_difference':primary,'primary_difference_pp':100*primary,'bootstrap_protocol':boot,
        'prediction_path':str(OUT/'final_predictions.npz'),'prediction_sha256':sha256(OUT/'final_predictions.npz'),
        'no_training_or_model_reselection':True,'bce':'observed treatment branch only',
        'completed_kst':pd.Timestamp.now(tz='Asia/Seoul').isoformat()}
(OUT/'results.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
pd.DataFrame([{k:v for k,v in row.items() if k!='memory'} for row in rows]).to_csv(OUT/'test_scorecard.csv',index=False)
(ROOT/'final_test_pointer.json').write_text(json.dumps({'status':'passed','folder':str(OUT),'results_sha256':sha256(OUT/'results.json'),'freeze_sha256':freeze_sha},indent=2),encoding='utf-8')
print('최종 테스트 집계 저장:',OUT,'부트스트랩 외 새 학습/선택 없음')
if sequence is not None:sequence._mmap.close()
tf.keras.backend.clear_session()
''')])

save('50_bootstrap.ipynb',[
md('# 50. 고정 정책의 고객 단위 paired bootstrap\n저장한 최종 예측만 사용합니다. 2000회·seed20261105·95% percentile을 freeze와 대조합니다. 두 정책에 같은 재표집 인덱스를 쓰고 각 표본의 상위30%와 전체 효과를 다시 계산합니다. 고객 중복을 허용하며 임의 새 ID는 만들지 않습니다.'),
code(common),
md('## 1. 저장 예측과 고정 규칙 확인\n테스트 모델을 다시 학습하거나 재선정하지 않습니다. 각 정책의 원래 점수·고객SHA·고객ID 순위를 한 번 계산하고 재표집된 고객의 이 순서로 상위30%를 다시 선정합니다. 중복된 같은 고객은 같은 점수·SHA·정답을 유지합니다.'),
code(r'''
pointer=json.loads((ROOT/'final_test_pointer.json').read_text(encoding='utf-8'))
assert pointer['status']=='passed' and pointer['freeze_sha256']==freeze_sha
FOLDER=Path(pointer['folder']);assert sha256(FOLDER/'results.json')==pointer['results_sha256']
point=json.loads((FOLDER/'results.json').read_text(encoding='utf-8'))
assert sha256(point['prediction_path'])==point['prediction_sha256']
with np.load(point['prediction_path'],allow_pickle=False) as data:
    ids=data['client_id'];target=data['target'].astype(np.float64);treatment=data['treatment'].astype(np.int8)
    scores={'DL':data['dl_p1']-data['dl_p0'],'ML':data['ml_p1']-data['ml_p0']}
assert len(ids)==40008 and len(np.unique(ids))==40008
ties=np.asarray([hashlib.sha256(('IncrementalValue-tie-v1:'+str(x)).encode()).hexdigest() for x in ids])
ranks={}
for policy,score in scores.items():
    order=np.lexsort((ids,ties,-score));rank=np.empty(len(ids),dtype=np.int64);rank[order]=np.arange(len(ids));ranks[policy]=rank
print('고정 예측40008명·동일 재표집·원래 고객해시 유지; 모델 호출0/학습0')
'''),
md('## 2. 중복 재표집과 동점 계산 검사\n원래 고객 순위로 고른 결과가 중복을 포함한 표본의 직접 score/SHA/ID 정렬과 같은지 합성 자료로 검사합니다. 단순히 원본12002명을 고정한 채 반복 평가하지 않습니다.'),
code(r'''
def resampled_effects(rank,y,t,index):
    yy=y[index];tt=t[index];k=int(np.floor(.3*len(index)))
    chosen=np.argsort(rank[index],kind='stable')[:k]
    st=tt[chosen];sy=yy[chosen]
    if not (np.any(tt==0) and np.any(tt==1) and np.any(st==0) and np.any(st==1)):return None
    whole=float(yy[tt==1].mean()-yy[tt==0].mean())
    selected=float(sy[st==1].mean()-sy[st==0].mean())
    return selected,whole,selected-whole
synthetic_ids=np.asarray(['a','b','c','d','e','f'])
synthetic_ties=np.asarray([hashlib.sha256(('IncrementalValue-tie-v1:'+x).encode()).hexdigest() for x in synthetic_ids])
synthetic_score=np.asarray([.9,.9,.6,.5,.1,0.])
original=np.lexsort((synthetic_ids,synthetic_ties,-synthetic_score));rank=np.empty(6,dtype=int);rank[original]=np.arange(6)
index=np.asarray([0,0,1,1,2,2,3,3,4,5])
direct=np.lexsort((synthetic_ids[index],synthetic_ties[index],-synthetic_score[index]))[:3]
by_rank=np.argsort(rank[index],kind='stable')[:3]
np.testing.assert_array_equal(index[direct],index[by_rank])
assert len(np.unique(index))<len(index) and len(by_rank)==int(np.floor(.3*len(index)))
assert resampled_effects(rank,np.asarray([0.,1.,1.,0.,0.,1.]),np.asarray([0,1,0,1,0,1]),index) is not None
rng1=np.random.default_rng(20261105);rng2=np.random.default_rng(20261105)
np.testing.assert_array_equal(rng1.integers(0,6,size=20),rng2.integers(0,6,size=20))
print('PASS: 중복 고객·동점 순위·재선정 K·고정 난수 재현. 새 ID 생성 없음')
'''),
md('## 3. 2000회 paired bootstrap 실행\n확인 출력은 완료 횟수·경과시간뿐입니다. 매 표본에서 DL·ML에 동일한 고객 인덱스를 적용합니다. 주 차이는 DL선정이득−ML선정이득입니다. 분모가0인 표본이 있으면 실패 수를 명시하고 무효 표본을 몰래 대체하지 않습니다.'),
code(r'''
rng=np.random.default_rng(20261105);n=len(ids);records=[];invalid=0;start=time.perf_counter();monitor=MemoryMonitor().start()
try:
    for replicate in range(2000):
        index=rng.integers(0,n,size=n)
        dl=resampled_effects(ranks['DL'],target,treatment,index)
        ml=resampled_effects(ranks['ML'],target,treatment,index)
        if dl is None or ml is None:
            invalid+=1;continue
        assert dl[1]==ml[1]
        contrast=dl[2]-ml[2]
        assert np.isclose(contrast,dl[0]-ml[0],atol=1e-12,rtol=0)
        records.append([replicate,dl[0],dl[1],dl[2],ml[0],ml[1],ml[2],contrast])
        if (replicate+1)%100==0:print('완료',replicate+1,'/2000; 초',round(time.perf_counter()-start,2),flush=True)
finally:seconds=time.perf_counter()-start;memory=monitor.stop()
assert len(records)+invalid==2000 and len(records)>0
columns=['replicate','DL_selected_effect','DL_whole_effect','DL_selection_gain','ML_selected_effect','ML_whole_effect','ML_selection_gain','DL_gain_minus_ML_gain']
samples=pd.DataFrame(records,columns=columns)
print('유효/분모0 표본:',len(samples),invalid,'경과초:',seconds)
'''),
md('## 4. 95% percentile 구간·그림·해석\n이 구간은 고정된 정책에 대한 평가 고객 표본 불확실성입니다. 학습·후보 선택·배정 편향 전체를 제거하거나 실제 개인 반대 상황·매출 증가를 입증하는 구간이 아닙니다. 0을 포함하는 구간이면 확실한 우위를 주장하지 않습니다.'),
code(r'''
intervals=[]
point_lookup={'DL_selected_effect':point['rows'][0]['uplift_at_30'],'DL_selection_gain':point['rows'][0]['selection_gain'],
              'ML_selected_effect':point['rows'][1]['uplift_at_30'],'ML_selection_gain':point['rows'][1]['selection_gain'],
              'DL_gain_minus_ML_gain':point['primary_difference']}
for name,value in point_lookup.items():
    low,high=np.percentile(samples[name].to_numpy(),[2.5,97.5])
    intervals.append({'metric':name,'point_pp':100*value,'lower_95_pp':100*float(low),'upper_95_pp':100*float(high)})
primary=next(x for x in intervals if x['metric']=='DL_gain_minus_ML_gain')
direction='DL' if primary['point_pp']>0 else ('ML' if primary['point_pp']<0 else '동점')
interpretation=('95% percentile 구간이0을 포함하므로 확실한 우위를 주장하지 않는다.' if primary['lower_95_pp']<=0<=primary['upper_95_pp'] else '고정 정책의 고객 재표집 구간은0을 포함하지 않았다. 학습·선택·배정 전체 불확실성까지 제거한 것은 아니다.')
display(pd.DataFrame(intervals));print('테스트 점수가 높은 쪽:',direction,interpretation)
import matplotlib.pyplot as plt
plt.rcParams['svg.hashsalt']='IncrementalValue-final-paired-bootstrap-20261105'
fig,ax=plt.subplots(figsize=(8,4.5));ax.hist(100*samples.DL_gain_minus_ML_gain,bins=45,color='#4078a8',alpha=.85)
ax.axvline(0,color='black',linestyle='--',label='zero')
for value in [primary['lower_95_pp'],primary['upper_95_pp']]:ax.axvline(value,color='#c95b45',linestyle=':')
ax.set(xlabel='DL selection gain minus ML selection gain (percentage points)',ylabel='paired bootstrap replicates',title='Frozen policies: 2000 customer paired bootstrap; 95% percentile')
fig.tight_layout();fig.savefig(FOLDER/'bootstrap_difference.png',dpi=160);fig.savefig(FOLDER/'bootstrap_difference.svg',metadata={'Date':None});plt.show()
'''),
md('## 5. 집계 저장과 종료\n부트스트랩 표에는 고객 행·예측이 없고 반복별 집계만 있습니다. 추가 학습·대표 변경·최종 테스트 튜닝은 하지 않고 보고서·인계로 넘깁니다.'),
code(r'''
assert sha256(FREEZE)==freeze_sha
samples.to_csv(FOLDER/'bootstrap_aggregate_samples.csv',index=False)
pd.DataFrame(intervals).to_csv(FOLDER/'bootstrap_intervals.csv',index=False)
result={'status':'passed','freeze_sha256':freeze_sha,'bootstrap_seed':20261105,'replicates_requested':2000,
        'valid_replicates':len(samples),'zero_denominator_replicates':invalid,'confidence':.95,'interval':'percentile',
        'resampling':'customer paired with replacement; same indices for both policies; reselect floor(0.3*n)',
        'tie':'original customer score/SHA/ID ordering; repeated occurrences allowed; no synthetic customer IDs',
        'primary_contrast':'DL selection_gain minus ML selection_gain','intervals':intervals,
        'higher_test_point_policy':direction,'interpretation':interpretation,'seconds':seconds,'memory':memory,
        'scope':'fixed policy evaluation customer uncertainty; not training/selection/assignment uncertainty',
        'no_new_training_or_model_selection':True,'numeric_aggregation':'float64 customer means; point table keeps original evaluation implementation values'}
(FOLDER/'bootstrap_results.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
(ROOT/'bootstrap_pointer.json').write_text(json.dumps({'status':'passed','folder':str(FOLDER),'results_sha256':sha256(FOLDER/'bootstrap_results.json'),'freeze_sha256':freeze_sha},indent=2),encoding='utf-8')
print('부트스트랩 집계 완료. 새 학습·모델 재선정 없이 보고서/인계 단계로 이동합니다.')
''')])
print('Prepared test notebooks40/45/50 without executing test data.')
