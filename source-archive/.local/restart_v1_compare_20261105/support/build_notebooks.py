"""Author notebook documents. Does not execute any model training."""
from pathlib import Path
import json
import copy
import nbformat as nf

ROOT = Path(__file__).resolve().parents[1]
OLD = ROOT.parent/'restart_v1_full_20261105'
TEMPLATE = nf.read(OLD/'notebooks/07_observation_gru.ipynb', 4)
CONFIG = json.loads((ROOT/'comparison_config.json').read_text())
MODELS = CONFIG['models']

BOOT = '''from pathlib import Path
import sys,json,hashlib,time,platform,importlib.metadata
import numpy as np
import pandas as pd
import psutil
from IPython.display import display
candidates=[Path.cwd(),*Path.cwd().parents]
RUN_ROOT=next((p for p in candidates if (p/'comparison_config.json').is_file()),None)
if RUN_ROOT is None:
    RUN_ROOT=next(p/'.local/restart_v1_compare_20261105' for p in candidates if (p/'.local/restart_v1_compare_20261105/comparison_config.json').is_file())
PROJECT=RUN_ROOT.parents[1]
SUPPORT=RUN_ROOT/'support'
sys.path.insert(0,str(SUPPORT))
CFG=json.loads((RUN_ROOT/'comparison_config.json').read_text())
INPUTS=(RUN_ROOT/CFG['inputs']).resolve()
PREVIOUS=(RUN_ROOT/CFG['previous_run']).resolve()
SPLIT=PROJECT/'.local/incrementalvalue_inputs/project_inputs/customer_split.csv'
SOURCE_COMMIT=CFG['source_commit']
SPLIT_SHA='e2a813ca3d73902f656aca44c9e6a548d7f783c2758ea0e6f0d12e972963d26e'
assert hashlib.sha256(SPLIT.read_bytes()).hexdigest()==SPLIT_SHA
versions={n:importlib.metadata.version(n) for n in ['tensorflow','keras','numpy','pandas','scikit-learn','psutil','nbformat','nbclient','ipykernel']}
print('Python:',sys.executable,platform.python_version())
print('환경:',versions,'읽은 원격 커밋:',SOURCE_COMMIT)
print('입력:',INPUTS,'가용 RAM GiB:',round(psutil.virtual_memory().available/1024**3,2))'''

OBJECTS = (ROOT/'support/model_objects.py').read_text().split('import tensorflow as tf\n',1)[1].strip()


def model_source(name):
    start = '''tf.keras.backend.clear_session();tf.keras.utils.set_random_seed(SEED)
si=tf.keras.Input(shape=(st.shape[1],),name='customer')
'''
    if name == 'mlp':
        body = "h=tf.keras.layers.Dense(CFG['mlp_units'],activation='relu',name='aggregate_mlp')(si)\ninputs={'customer':si}\n"
    else:
        body = '''qi=tf.keras.Input(shape=(None,seq.shape[2]),name='sequence')
li=tf.keras.Input(shape=(),dtype='int32',name='length')
mask=LengthMask()([qi,li])
clean=ApplyLengthMask(name='input_mask')([qi,li])
'''
        if name in ['simplernn','lstm','gru','bilstm']:
            layer = {'simplernn':'SimpleRNN','lstm':'LSTM','gru':'GRU','bilstm':'LSTM'}[name]
            expr = f"tf.keras.layers.{layer}(CFG['recurrent_units'],name='history_{name}')"
            if name == 'bilstm':
                expr = 'tf.keras.layers.Bidirectional('+expr+",name='bidirectional_history')"
            body += f'encoded={expr}(clean,mask=mask)\n'
        elif name == 'cnn1d':
            body += '''h=clean
for index in range(CFG['cnn_layers']):
    h=tf.keras.layers.Conv1D(CFG['conv_filters'],CFG['conv_kernel'],padding='same',activation='relu',name=f'conv_{index}')(h)
    h=ApplyLengthMask(name=f'conv_mask_{index}')([h,li])
encoded=MaskedMean(name='masked_mean')([h,li])
'''
        else:
            body += '''h=clean
for index,dilation in enumerate(CFG['tcn_dilations']):
    residual=h
    if h.shape[-1]!=CFG['conv_filters']:
        residual=tf.keras.layers.Conv1D(CFG['conv_filters'],1,name=f'projection_{index}')(residual)
        residual=ApplyLengthMask(name=f'projection_mask_{index}')([residual,li])
    for j in range(CFG['tcn_convs_per_block']):
        h=tf.keras.layers.Conv1D(CFG['conv_filters'],CFG['conv_kernel'],padding='causal',dilation_rate=dilation,activation='relu',name=f'tcn_{index}_{j}')(h)
        h=ApplyLengthMask(name=f'tcn_mask_{index}_{j}')([h,li])
    h=tf.keras.layers.Add(name=f'residual_{index}')([h,residual])
    h=tf.keras.layers.Activation('relu')(h)
    h=ApplyLengthMask(name=f'residual_mask_{index}')([h,li])
encoded=MaskedMean(name='masked_mean')([h,li])
'''
        body += '''static_encoded=tf.keras.layers.Dense(CFG['static_units'],activation='relu',name='static_encoded')(si)
h=tf.keras.layers.Concatenate()([encoded,static_encoded])
inputs={'sequence':qi,'length':li,'customer':si}
'''
    tail = '''h=tf.keras.layers.Dense(CFG['shared_units'],activation='relu',name='shared_representation')(h)
heads=[]
for condition in ['p0','p1']:
    branch=tf.keras.layers.Dense(CFG['branch_units'],activation='relu',name=condition+'_hidden')(h)
    heads.append(tf.keras.layers.Dense(1,activation='sigmoid',name=condition)(branch))
model=tf.keras.Model(inputs,tf.keras.layers.Concatenate(name='probabilities')(heads))
model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=CFG['learning_rate']),loss=factual_bce)
initial_weights_hash=weights_sha256(model)
assert int(model.optimizer.iterations.numpy())==0
model.summary()
print('새 초기 가중치 SHA-256:',initial_weights_hash,'optimizer step=0')'''
    return start+body+tail


def md(text): return nf.v4.new_markdown_cell(text)
def code(text,tag=None):
    cell=nf.v4.new_code_cell(text)
    if tag: cell.metadata['tags']=[tag]
    return cell
def save(name,cells):
    nb=nf.v4.new_notebook(cells=cells,metadata={'kernelspec':{'name':'incrementalvalue-comparison','display_name':'Incremental Value comparison (Python 3.12.6)','language':'python'},'language_info':{'name':'python','version':'3.12.6'}})
    nf.validate(nb);nf.write(nb,ROOT/'notebooks'/name)


for number,name in enumerate(MODELS,10):
    nb=copy.deepcopy(TEMPLATE)
    nb.cells[0].source=f'# {number}. {name.upper()} — 전체 개발 데이터, 한 모델·한 시드\n\n현재는 **실행 준비본**입니다. 입력 준비 → 검사 → 손실 → 모델 → 배치 → 학습 설정 → 실행 → 해석 → 평가 → 저장 → 별도 프로세스 재로딩 순서로 진행합니다. 각 셀 출력을 확인한 후 다음 셀을 실행하세요. 최종 테스트는 읽지 않습니다.'
    nb.cells[1].source='## 1. 입력 준비와 환경\n확인: 같은 Python·환경 버전, 원격 기준 SHA, 이전 전체 개발 입력 경로. 전처리 적합을 다시 하거나 작은 표본 값을 가져오지 않습니다. 전처리 원문은 이전 폴더의 `notebooks/01_build_full_inputs.ipynb`, 보조 함수는 `support/preprocessing.py`에 있습니다.'
    nb.cells[2].source=BOOT
    nb.cells[3].source='## 2. 이번 실행 선택\n`SEED`만 42 → 2026 → 3407로 바꾸고 **매번 커널을 재시작**하세요. 비용 확인은 PHASE="cost"·seed42·2epochs로 따로 실행합니다. 본 비교는 PHASE="comparison"이며 비용 모델에서 이어 학습하지 않습니다. 기존 출력이 있으면 중단합니다. 설정을 바꾸면 모든 비교를 새 experiment_id로 시작하세요. 추천 patience=5는 아직 사용자 확정값이 아닙니다.'
    nb.cells[4]=code(f'''MODEL_NAME={name!r}
PHASE='comparison'  # 'cost': 별도 2epochs 실측; 'comparison': 본 비교
SEED=42            # 허용: 42, 2026, 3407; 바꿀 때 커널 재시작
assert PHASE in ['cost','comparison'] and SEED in CFG['seeds']
assert PHASE!='cost' or SEED==42
MODE=PHASE
BATCH_SIZE=CFG['batch_size'];PATIENCE=CFG['patience'];MIN_DELTA=CFG['min_delta']
MAX_EPOCHS=CFG['cost_epochs'] if PHASE=='cost' else CFG['max_epochs']
LEARNING_RATE=CFG['learning_rate'];INTRA_THREADS=CFG['intra_threads'];INTER_THREADS=CFG['inter_threads']
FOLDER=RUN_ROOT/'runs'/CFG['experiment_id']/PHASE/MODEL_NAME/f'seed_{{SEED}}'
assert not FOLDER.exists(),'기존 실행 보존: 새 experiment_id를 사용하세요.'
from protocol import verify_lock,protocol_identity
input_lock=verify_lock(RUN_ROOT,INPUTS)
protocol=protocol_identity(RUN_ROOT)
ready=json.loads((RUN_ROOT/'readiness/model_checks.json').read_text())
assert ready['status']=='passed' and ready['protocol_sha256']==protocol['sha256'],'현재 코드의 00_model_readiness를 먼저 확인하세요.'
print('선택:',MODEL_NAME,PHASE,SEED,'상한:',MAX_EPOCHS,'patience:',PATIENCE)
print('새 결과:',FOLDER,'프로토콜:',protocol['sha256'])''','run-selector')
    nb.cells[5].source='## 3. 입력 검사\n확인: train120,023·validation40,008·최종 테스트0, static91·sequence60×65, 선정12,002. 여기서는 저장된 전체 학습 적합 결과를 고정해 재사용합니다. `01_input_check.ipynb`에서 배열 전체를 나눠 유한값·패딩을 검사하고 SHA를 기록합니다.'
    nb.cells[6].source=nb.cells[6].source.replace("meta['final_test_included'] is False","meta['final_test_included'] is False")
    nb.cells[7].source='## 4. 관측 조건 손실과 마스크\n실제 SMS 조건에 해당하는 한 출력만 BCE에 들어갑니다. 반대 조건 정답을 만들지 않습니다. 아래 원문은 별도 재로딩용 `support/model_objects.py`와 동일합니다. CNN·TCN은 매 중간 연산 뒤 패딩을 다시 0으로 가립니다. 정규화 층은 사용하지 않습니다.'
    nb.cells[8].source=OBJECTS
    nb.cells[9].source='## 5. 모델 직접 정의\n확인: model.summary()의 구조·파라미터 수, optimizer step=0. 공유 표현 뒤 p0·p1 분기입니다. BiLSTM은 방향마다32유닛으로 총64차원입니다. 이는 동일 파라미터 예산 비교가 아니라 미리 고정한 기본 구성 비교입니다. CNN은 kernel3×2층, TCN은 dilation1·2·4×각2층 residual 블록입니다.'
    nb.cells[10]=code(model_source(name),'model-definition')
    nb.cells[11].source='## 6. 배치 로딩 검사\n보조 원문: `support/runtime.py`의 Batches·predict_batches. 시퀀스 전체를 TensorFlow 배열로 복사하지 않고 64명씩 mmap에서 읽습니다. workers2·queue2이며 셔플은 worker 시작 전/종료 후에만 바꿉니다. 확인: 첫 배치 원자료 일치·배치 크기·셔플 SHA.'
    nb.cells[12].source=nb.cells[12].source.replace("MODEL_NAME=='gru'","MODEL_NAME!='mlp'")
    nb.cells[13].source='## 7. 손실 방향 검사 — 학습 전\n확인: 두 관측 조건 각각에서 해당 분기 gradient가 있고 반대 분기 직접 gradient는0. 가중치와 optimizer는 바뀌지 않습니다.'
    nb.cells[15].source='## 8. 패딩 불변성 검사 — 학습 전\n확인: 패딩 값 변경·7시점 추가 후 최대 예측 오차≤1e-5. MLP는 시퀀스를 입력받지 않아 해당 없음입니다. 길이60을 포함한 합성 경계 검사는 00_model_readiness에 있습니다.'
    nb.cells[16].source=nb.cells[16].source.replace("MODEL_NAME!='gru'","MODEL_NAME=='mlp'")
    nb.cells[17].source='## 9. 학습 설정·저장 기준\n각 epoch마다 전체 검증40,008명을 예측해 p1−p0 내림차순·기존 SHA 동점 규칙으로 정확히12,002명을 선정합니다. 원문: `support/metrics.py`. Uplift@30%가 **엄격히 상승**할 때만 저장하고 동점이면 앞 epoch를 유지합니다. 전체 고객 효과·선정 이득을 별도 기록합니다. min_delta0·patience5, 최대50입니다.'
    nb.cells[19].source='## 10. 학습 실행\n이 셀부터 실제 계산이 발생합니다. 앞 단계 PASS를 확인하세요. 한 모델·한 시드만 실행하며 모든 가중치는 새 초기값에서 시작합니다. 확인: epoch별 BCE·효과·시간, fit 시간·샘플링 RSS.'
    nb.cells[20].source=nb.cells[20].source.replace("assert weights_sha256(model)","(FOLDER/'protocol.json').write_text(json.dumps(protocol,indent=2),encoding='utf-8')\nassert weights_sha256(model)")
    nb.cells[21].source='## 11. 학습곡선과 결과 해석\n학습 BCE만 내려가고 검증 BCE가 오르면 과적합 징후입니다. 손실 최저와 효과 최고는 다를 수 있습니다. 선정군 효과, 전체 검증 고객 효과, 무작위 기준 대비 선정 이득을 구분하세요. 효과는 관측 조건 집단의 구매율 차이이며 개인별 인과 정답이 아닙니다.'
    nb.cells[23].source='## 12. 최고 모델 복원·평가\n확인: 저장 모델과 복원 가중치 예측 일치, 전체 검증 선정12,002, 기록 최고점 일치, 패딩 불변성. 최종 테스트는 평가하지 않습니다.'
    nb.cells[25].source='## 13. 로컬 저장\n모델·고객별 예측은 이 실행 폴더에만 저장하며 노트북 출력에 고객 행·큰 배열을 넣지 않습니다. epoch 기록·설정·환경·학습량·계산비용·프로토콜을 보존합니다.'
    nb.cells[26].source=nb.cells[26].source.replace('full development cost/learning observation only; no winner or final test','three-seed development comparison; no final test or automatic winner').replace("'source_commit':SOURCE_COMMIT,","'protocol_sha256':protocol['sha256'],'experiment_id':CFG['experiment_id'],'source_commit':SOURCE_COMMIT,")
    nb.cells[27].source='## 14. 별도 프로세스 재로딩\n새 Python 프로세스에서 저장 모델을 불러 전체 검증 예측과 직접 계산한 선정군 구매율 차이를 확인합니다. 최대 오차≤1e-6, 선정12,002, 패딩 오차≤1e-5가 통과해야 유효 결과로 집계합니다.'
    nb.cells[28].source=nb.cells[28].source.replace("base/'inputs/customers.npz'","(base/json.loads((base/'comparison_config.json').read_text())['inputs'])/'customers.npz'").replace("base/'inputs/sequence.npy'","(base/json.loads((base/'comparison_config.json').read_text())['inputs'])/'sequence.npy'").replace("name=='gru'","name!='mlp'")
    save(f'{number}_train_{name}.ipynb',nb.cells)

save('01_input_check.ipynb',[
md('# 01. 고정 입력과 배치 검사\n기존 전체 학습 고객에서 적합한 입력을 다시 확인합니다. 전처리를 변경하지 않으며 최종 테스트 입력을 읽지 않습니다. 원자료 집계·시간 경계·금지변수 검사는 이전 input_verification.json을 근거로 구분해 표시합니다.'),code(BOOT),
md('## 분할·적합 근거 확인\n확인: 고정 분할 SHA, train120023/validation40008/test0, 기존 전처리 검사 PASS. 기존 보고서를 재실행한 것으로 표현하지 않습니다.'),
code('''previous_check=json.loads((PREVIOUS/'input_verification.json').read_text())
assert previous_check['status']=='passed'
meta=json.loads((INPUTS/'manifest.json').read_text())
assert meta['final_test_included'] is False and meta['split_sha256']==SPLIT_SHA
with np.load(INPUTS/'customers.npz',allow_pickle=False) as d:
    ids=d['client_id'];train=d['is_train'];static=d['static'];lengths=d['lengths'];target=d['target'];treat=d['treatment']
assert len(set(ids))==160031 and int(train.sum())==120023 and int((~train).sum())==40008
split=pd.read_csv(SPLIT,dtype=str).set_index('client_id')['split']
assert split.loc[ids[train]].eq('train').all() and split.loc[ids[~train]].eq('validation').all()
assert not set(ids).intersection(split.index[split.eq('test')])
assert static.shape==(160031,91) and np.isfinite(static).all()
assert np.isin(target,[0,1]).all() and np.isin(treat,[0,1]).all()
assert ((lengths>=1)&(lengths<=60)).all()
print('이번 확인: 고정 분할·테스트 제외·인원·유한값·라벨·길이 PASS')
print('이전 전체 입력 검증 근거:',previous_check['checks'])'''),
md('## 대용량 배열은 나누어 검사\n한 번에512명만 매핑합니다. 유효값 finite·오른쪽 패딩0·전체 shape를 실제 검사하고 파일 SHA-256을 기록합니다. 확인: validsteps3,101,146, 패딩 오류0.'),
code('''from protocol import input_identity
seq=np.load(INPUTS/'sequence.npy',mmap_mode='r')
assert seq.shape==(160031,60,65)
valid_steps=0
for start in range(0,len(ids),512):
    end=min(start+512,len(ids));mapping=np.load(INPUTS/'sequence.npy',mmap_mode='r')
    block=np.array(mapping[start:end]);mapping._mmap.close()
    mask=np.arange(60)[None,:]<lengths[start:end,None]
    assert np.isfinite(block).all() and np.all(block[~mask]==0)
    valid_steps+=int(mask.sum())
assert valid_steps==3101146
identity=input_identity(INPUTS)
lock={'status':'passed','files':identity,'valid_steps':valid_steps,'previous_input_check':str(PREVIOUS/'input_verification.json'),'split_sha256':SPLIT_SHA}
(RUN_ROOT/'readiness/input_lock.json').write_text(json.dumps(lock,indent=2),encoding='utf-8')
print('PASS: 全 배열 유한값·패딩, valid_steps:',valid_steps)
print('입력 SHA:',{k:v['sha256'] for k,v in identity.items()})'''),
md('## 재사용 로더 확인\n시퀀스/집계형 모두 첫 배치의 값·순서가 저장 입력과 일치하는지 검사합니다. 학습은 하지 않습니다.'),
code('''from runtime import Batches
packed=np.column_stack([treat,target]).astype('float32');ix=np.flatnonzero(train)
for kind in ['mlp','gru']:
    batch=Batches(seq,static,lengths,packed,ix,kind,64,True,42)
    x,y=batch[0];take=batch.order[:64]
    np.testing.assert_array_equal(x['customer'],static[take]);np.testing.assert_array_equal(y,packed[take])
    if kind!='mlp':np.testing.assert_array_equal(x['sequence'],seq[take])
    before=batch.order.copy();batch.on_epoch_begin();np.testing.assert_array_equal(before,batch.order)
    batch.on_epoch_end();assert not np.array_equal(before,batch.order)
    print(kind,'PASS', {k:v.shape for k,v in x.items()},'input bytes:',sum(v.nbytes for v in x.values()))''')])

readiness=[md('# 00. 일곱 구조 실행 전 검사 — 합성 입력만 사용\n실제 고객 학습·성능평가를 하지 않습니다. 각 학습 노트북의 **model-definition 셀 원문만** 가져와 구조를 검사합니다. 학습용 노트북에는 모델과 학습 원문이 모두 있습니다. 확인: 출력 범위·양쪽 factual gradient·패딩 값/길이 불변성·가중치 불변·별도 프로세스 재로딩.'),code(BOOT),
code('''import tensorflow as tf
import nbformat
from runtime import weights_sha256
from protocol import verify_lock,protocol_identity
tf.config.threading.set_intra_op_parallelism_threads(CFG['intra_threads'])
tf.config.threading.set_inter_op_parallelism_threads(CFG['inter_threads'])
tf.config.experimental.enable_op_determinism()
verify_lock(RUN_ROOT,INPUTS)
SEED=42
rng=np.random.default_rng(1357)
st=rng.normal(size=(7,91)).astype('float32')
lengths=np.array([1,2,7,13,37,59,60],dtype='int32')
seq=rng.normal(size=(7,60,65)).astype('float32')
seq[np.arange(60)[None,:]>=lengths[:,None]]=0
checks=[]
'''),code(OBJECTS),
md('## 검사 함수\n역전파는 gradient 확인만 하고 optimizer 업데이트는 하지 않습니다. 모델별로 합성 fixture와 미학습 모델을 readiness 폴더에 저장한 뒤 새 Python 프로세스에서 재로딩합니다. 길이60 경계도 포함합니다.'),
code('''def inspect_model(name,number):
    import subprocess,os
    nb=nbformat.read(RUN_ROOT/'notebooks'/f'{number}_train_{name}.ipynb',4)
    source=next(c.source for c in nb.cells if 'model-definition' in c.metadata.get('tags',[]))
    namespace=dict(globals());exec(compile(source,f'{name}:model-definition','exec'),namespace)
    model=namespace['model'];initial=weights_sha256(model)
    x={'customer':st}
    if name!='mlp':x.update(sequence=seq.copy(),length=lengths)
    pred=model(x,training=False).numpy()
    assert pred.shape==(7,2) and np.isfinite(pred).all() and ((pred>=0)&(pred<=1)).all()
    for condition in [0,1]:
        with tf.GradientTape() as tape:
            loss=tf.reduce_mean(factual_bce(tf.constant([[float(condition),1.]]*7),model(x,training=False)))
        variables=model.trainable_variables;gradients=tape.gradient(loss,variables)
        for head in [0,1]:
            bias=model.get_layer('p'+str(head)).bias
            g=next(g for v,g in zip(variables,gradients) if v is bias)
            magnitude=0. if g is None else float(tf.reduce_max(tf.abs(g)))
            assert (magnitude>0) if head==condition else magnitude==0
    padding_error=None
    if name!='mlp':
        mask=np.arange(60)[None,:]>=lengths[:,None]
        x['sequence'][mask]=100
        changed=model(x,training=False).numpy()
        x['sequence']=np.concatenate([x['sequence'],np.full((7,7,65),999,dtype='float32')],axis=1)
        longer=model(x,training=False).numpy()
        padding_error=float(max(np.abs(pred-changed).max(),np.abs(pred-longer).max()))
        assert padding_error<=1e-5
    assert initial==weights_sha256(model) and int(model.optimizer.iterations.numpy())==0
    folder=RUN_ROOT/'readiness'/name;folder.mkdir(exist_ok=True)
    model.save(folder/'untrained.keras')
    np.savez(folder/'synthetic.npz',static=st,sequence=seq,lengths=lengths,prediction=pred)
    script="""import sys,json
from pathlib import Path
import numpy as np
root=Path(sys.argv[1]);folder=Path(sys.argv[2]);name=sys.argv[3]
sys.path.insert(0,str(root/'support'))
import tensorflow as tf
tf.config.threading.set_intra_op_parallelism_threads(2)
tf.config.threading.set_inter_op_parallelism_threads(1)
from model_objects import load_checkpoint
model=load_checkpoint(folder/'untrained.keras')
with np.load(folder/'synthetic.npz') as d:
    x={'customer':d['static']}
    if name!='mlp':x.update(sequence=d['sequence'],length=d['lengths'])
    p=model(x,training=False).numpy();error=float(np.abs(p-d['prediction']).max())
    np.testing.assert_allclose(p,d['prediction'],atol=1e-6,rtol=1e-6)
print('RELOAD='+json.dumps({'error':error}))
"""
    env=os.environ.copy();env['PYTHONIOENCODING']='utf-8'
    result=subprocess.run([sys.executable,'-c',script,str(RUN_ROOT),str(folder),name],capture_output=True,text=True,encoding='utf-8',errors='replace',env=env)
    if result.returncode: print(result.stdout,result.stderr)
    result.check_returncode()
    reload=json.loads(next(line for line in result.stdout.splitlines() if line.startswith('RELOAD=')).split('=',1)[1])
    check={'model':name,'parameters':model.count_params(),'padding_error':padding_error,'reload_error':reload['error'],'optimizer_steps':0,'weights_unchanged':True,'status':'passed'}
    checks.append(check);print(check)
''')]
for number,name in enumerate(MODELS,10):
    readiness.extend([md(f'## {name.upper()}\n確認: PASS、optimizer_steps0、weights_unchanged=True。'),code(f'inspect_model({name!r},{number})')])
readiness.extend([md('## 최종 준비 검사 기록\n합성 추론 검사가 통과했다는 뜻이며 실제 학습 실행이나 유효 성능 결과가 아닙니다.'),code('''assert len(checks)==7 and all(x['status']=='passed' for x in checks)
protocol=protocol_identity(RUN_ROOT)
result={'status':'passed','purpose':'synthetic inference/gradient/serialization only; no fitting','protocol_sha256':protocol['sha256'],'checks':checks,'versions':versions,'source_commit':SOURCE_COMMIT}
(RUN_ROOT/'readiness/model_checks.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
display(pd.DataFrame(checks))
print('학습 실행: 0회; 현재 프로토콜:',protocol['sha256'])''')])
save('00_model_readiness.ipynb',readiness)

save('02_plan_and_budget.ipynb',[
md('# 02. patience·시드·시간 추천\n현재 추천안을 정리하는 노트북입니다. 본 비교를 실행하지 않습니다. patience는 최고 효과 점수가 갱신되지 않은 epoch 수입니다. 시드는 고객 분할을 바꾸는 값이 아니라 초기 가중치·배치 순서를 바꾸는 값입니다.'),code(BOOT),
md('## 실제 관찰 기록의 가상 종료 비교\n관찰한 범위 안에서만 계산합니다. MLP/GRU seed42에서는 p3·5·10이 같은 최고점을 골랐습니다. 다른 다섯 구조나 새 시드에서도 같다는 보장은 없습니다.'),code('''from runtime import patience_replay
rows=[]
for name in ['mlp','gru']:
    records=json.loads((PREVIOUS/'runs/observation'/name/'history.json').read_text())
    for patience in [3,5,10]:rows.append({'model':name,**patience_replay(records,patience)})
table=pd.DataFrame(rows);display(table)
table.to_csv(RUN_ROOT/'patience_evidence.csv',index=False)
known=float(table[table.patience.eq(5)].consumed_seconds.sum()*3)
print('두 모델 ×3회, seed42와 같은 종료 궤적이라는 가정:',round(known/60,2),'분')'''),
md('## 추천: patience5 / seed42·2026·3407 / 최대50 / batch64\npatience3보다 새 구조가 뒤늦게 개선될 여유를 조금 더 둡니다. patience10에 비해 이번 관찰에서는 MLP 약30초·GRU 약11분16초를 아낄 수 있었습니다. 이는 본 비교용 추천이며 최적값으로 확정한 결론이 아닙니다. 세 시드는 성능을 본 뒤 고른 값이 아닙니다. 모든 모델에 같은 세 값을 사전 고정하고 21회 모두 새로 초기화합니다. 이전 seed42 모델은 이번3회 중 하나로 재사용하지 않습니다. 고객 분할 seed42는 그대로 유지합니다.'),
md('## 전체 시간은 아직 시나리오\n미측정 다섯 모델의 15회 실행을 실제로 측정한 것처럼 환산하지 않습니다. 아래 시간은 각 미측정 실행이10/20/30분이라면의 예약 예시입니다. 두 기측정 모델도 다른 시드에서는 종료 시점이 달라집니다. 초기화·저장·재로딩 시간은 추가됩니다.'),code('''scenarios=[{'assumed_minutes_per_unknown_run':minutes,'unknown_runs':15,'conditional_known_minutes':known/60,'total_hours_before_overhead':(known/60+15*minutes)/60} for minutes in [10,20,30]]
display(pd.DataFrame(scenarios))
print('임시 예약 권장: 약6시간 + 여유. 확정 예측 아님; 미측정5종 실측 후 갱신.')
costs=[]
for name in CFG['models']:
    folder=RUN_ROOT/'runs'/CFG['experiment_id']/'cost'/name/'seed_42'
    if (folder/'summary.json').exists() and (folder/'fresh_reload_verification.json').exists():
        summary=json.loads((folder/'summary.json').read_text())
        h=json.loads((folder/'history.json').read_text())
        costs.append({'model':name,'measured_epochs':len(h),'fit_seconds':summary['fit_seconds'],'mean_epoch_seconds':sum(x['epoch_wall_seconds'] for x in h)/len(h),'max50_seconds_at_measured_mean':50*sum(x['epoch_wall_seconds'] for x in h)/len(h)})
display(pd.DataFrame(costs)) if costs else print('새 후보 비용 측정: 아직0회. PHASE=cost에서 전체 데이터2epochs씩 측정한 뒤 갱신.')
(RUN_ROOT/'budget_scenarios.json').write_text(json.dumps({'known_two_models_three_runs_conditional_seconds':known,'scenarios':scenarios,'new_cost_measurements':costs,'is_measured_total_forecast':False},indent=2),encoding='utf-8')''')])

save('20_compare_results.ipynb',[
md('# 20. 7개 모델 ×3시드 집계\n21개 결과가 모두 유효할 때 각 실행과 평균·표준편차를 보여줍니다. 최고 시드만 골라 비교하지 않습니다. 모델 탈락·우승을 자동 결정하지 않으며 최종 테스트를 사용하지 않습니다.'),code(BOOT),
md('## 결과 수집과 일관성 확인\n확인: 같은 입력·코드·설정, 매번 새 초기화, 재로딩 PASS. 미완료 시 누락 목록만 보여줍니다.'),code('''from protocol import protocol_identity,verify_lock
verify_lock(RUN_ROOT,INPUTS);protocol=protocol_identity(RUN_ROOT)
rows=[];missing=[]
for name in CFG['models']:
    for seed in CFG['seeds']:
        folder=RUN_ROOT/'runs'/CFG['experiment_id']/'comparison'/name/f'seed_{seed}'
        if not (folder/'summary.json').exists() or not (folder/'fresh_reload_verification.json').exists():
            missing.append({'model':name,'seed':seed});continue
        s=json.loads((folder/'summary.json').read_text());r=json.loads((folder/'fresh_reload_verification.json').read_text())
        assert s['protocol_sha256']==protocol['sha256'] and r['status']=='passed'
        assert s['seed']==seed and s['model']==name and s['mode']=='comparison'
        assert s['warm_started'] is False and s['final_test_customers']==0
        assert s['patience']==CFG['patience'] and s['max_epochs']==CFG['max_epochs']
        assert r['selected']==12002 and r['max_abs_prediction_error']<=1e-6
        rows.append({'model':name,'seed':seed,'best_epoch':s['best_epoch'],'stop_epoch':s['stop_epoch'],'stop_reason':s['stop_reason'],'fit_seconds':s['fit_seconds'],'parameters':s['parameters'],**{k:s['best_validation'][k] for k in ['uplift_at_30','whole_population_uplift','selection_gain','val_loss']}})
print('완료:',len(rows),'/21')
if missing:display(pd.DataFrame(missing));print('미완료이므로 성능 순위/대표 모델을 만들지 않습니다.')
else:
    frame=pd.DataFrame(rows);display(frame)
    aggregate=frame.groupby('model',sort=False)[['uplift_at_30','whole_population_uplift','selection_gain','val_loss','fit_seconds']].agg(['mean','std'])
    display(aggregate)
    frame.to_csv(RUN_ROOT/'all_21_results.csv',index=False);aggregate.to_csv(RUN_ROOT/'model_mean_std.csv')
    print('std는 세 시드의 표본 표준편차(ddof=1). 고객 표본 불확실성의 신뢰구간이 아닙니다.')
    print('상한50에 걸렸거나 마지막 부근에 최고점이 나온 실행은 추가 실행 여부를 따로 검토하세요.')''')])
print('Notebook authoring complete:',len(list((ROOT/'notebooks').glob('*.ipynb'))))
