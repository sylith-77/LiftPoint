# -*- coding: utf-8 -*-
"""Incremental Value 프로젝트 보조 소스 통합본.

제출: LiftPoint_딥러닝프로젝트.ipynb + 이 파일, 총 두 개.
아래 SOURCES에는 원래 보조 함수/설정의 Python 원문이 경로별로 있다.
Notebook의 모델·손실·학습·평가 핵심 코드는 실제 셀에서 읽는다.
import 시 학습/추론/원자료 읽기/설치/네트워크 작업을 하지 않는다.
Python 3.12.6. 의존성 버전과 실행 구분은 함께 제출한 Notebook 첫 절 참고.
"""
from __future__ import annotations
from pathlib import Path, PurePosixPath
import hashlib
import json
import shutil
import tempfile

SOURCES: dict[str, str] = {}

# ===== 원문: .local/restart_v1_compare_20261105/comparison_config.json =====
SOURCES['.local/restart_v1_compare_20261105/comparison_config.json'] = '''{
  "status": "proposal_prepared_not_training_authorization",
  "experiment_id": "baseline7_v1_p5",
  "source_commit": "df13edb1f7b56b7b6443170e7ae6e44ce2388a64",
  "inputs": "../restart_v1_full_20261105/inputs",
  "previous_run": "../restart_v1_full_20261105",
  "seeds": [42, 2026, 3407],
  "models": ["mlp", "simplernn", "lstm", "gru", "bilstm", "cnn1d", "tcn"],
  "patience": 5,
  "max_epochs": 50,
  "cost_epochs": 2,
  "batch_size": 64,
  "min_delta": 0.0,
  "learning_rate": 0.001,
  "intra_threads": 2,
  "inter_threads": 1,
  "recurrent_units": 32,
  "mlp_units": 64,
  "static_units": 16,
  "shared_units": 32,
  "branch_units": 16,
  "conv_filters": 32,
  "conv_kernel": 3,
  "cnn_layers": 2,
  "tcn_dilations": [1, 2, 4],
  "tcn_convs_per_block": 2,
  "normalization": "none",
  "checkpoint_metric": "overall_uplift_at_30",
  "selected_validation_customers": 12002
}
'''

# ===== 원문: .local/restart_v1_compare_20261105/support/build_notebooks.py =====
SOURCES['.local/restart_v1_compare_20261105/support/build_notebooks.py'] = '''"""Author notebook documents. Does not execute any model training."""
from pathlib import Path
import json
import copy
import nbformat as nf

ROOT = Path(__file__).resolve().parents[1]
OLD = ROOT.parent/'restart_v1_full_20261105'
TEMPLATE = nf.read(OLD/'notebooks/07_observation_gru.ipynb', 4)
CONFIG = json.loads((ROOT/'comparison_config.json').read_text())
MODELS = CONFIG['models']

BOOT = \'\'\'from pathlib import Path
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
print('입력:',INPUTS,'가용 RAM GiB:',round(psutil.virtual_memory().available/1024**3,2))\'\'\'

OBJECTS = (ROOT/'support/model_objects.py').read_text().split('import tensorflow as tf\\n',1)[1].strip()


def model_source(name):
    start = \'\'\'tf.keras.backend.clear_session();tf.keras.utils.set_random_seed(SEED)
si=tf.keras.Input(shape=(st.shape[1],),name='customer')
\'\'\'
    if name == 'mlp':
        body = "h=tf.keras.layers.Dense(CFG['mlp_units'],activation='relu',name='aggregate_mlp')(si)\\ninputs={'customer':si}\\n"
    else:
        body = \'\'\'qi=tf.keras.Input(shape=(None,seq.shape[2]),name='sequence')
li=tf.keras.Input(shape=(),dtype='int32',name='length')
mask=LengthMask()([qi,li])
clean=ApplyLengthMask(name='input_mask')([qi,li])
\'\'\'
        if name in ['simplernn','lstm','gru','bilstm']:
            layer = {'simplernn':'SimpleRNN','lstm':'LSTM','gru':'GRU','bilstm':'LSTM'}[name]
            expr = f"tf.keras.layers.{layer}(CFG['recurrent_units'],name='history_{name}')"
            if name == 'bilstm':
                expr = 'tf.keras.layers.Bidirectional('+expr+",name='bidirectional_history')"
            body += f'encoded={expr}(clean,mask=mask)\\n'
        elif name == 'cnn1d':
            body += \'\'\'h=clean
for index in range(CFG['cnn_layers']):
    h=tf.keras.layers.Conv1D(CFG['conv_filters'],CFG['conv_kernel'],padding='same',activation='relu',name=f'conv_{index}')(h)
    h=ApplyLengthMask(name=f'conv_mask_{index}')([h,li])
encoded=MaskedMean(name='masked_mean')([h,li])
\'\'\'
        else:
            body += \'\'\'h=clean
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
\'\'\'
        body += \'\'\'static_encoded=tf.keras.layers.Dense(CFG['static_units'],activation='relu',name='static_encoded')(si)
h=tf.keras.layers.Concatenate()([encoded,static_encoded])
inputs={'sequence':qi,'length':li,'customer':si}
\'\'\'
    tail = \'\'\'h=tf.keras.layers.Dense(CFG['shared_units'],activation='relu',name='shared_representation')(h)
heads=[]
for condition in ['p0','p1']:
    branch=tf.keras.layers.Dense(CFG['branch_units'],activation='relu',name=condition+'_hidden')(h)
    heads.append(tf.keras.layers.Dense(1,activation='sigmoid',name=condition)(branch))
model=tf.keras.Model(inputs,tf.keras.layers.Concatenate(name='probabilities')(heads))
model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=CFG['learning_rate']),loss=factual_bce)
initial_weights_hash=weights_sha256(model)
assert int(model.optimizer.iterations.numpy())==0
model.summary()
print('새 초기 가중치 SHA-256:',initial_weights_hash,'optimizer step=0')\'\'\'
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
    nb.cells[0].source=f'# {number}. {name.upper()} — 전체 개발 데이터, 한 모델·한 시드\\n\\n현재는 **실행 준비본**입니다. 입력 준비 → 검사 → 손실 → 모델 → 배치 → 학습 설정 → 실행 → 해석 → 평가 → 저장 → 별도 프로세스 재로딩 순서로 진행합니다. 각 셀 출력을 확인한 후 다음 셀을 실행하세요. 최종 테스트는 읽지 않습니다.'
    nb.cells[1].source='## 1. 입력 준비와 환경\\n확인: 같은 Python·환경 버전, 원격 기준 SHA, 이전 전체 개발 입력 경로. 전처리 적합을 다시 하거나 작은 표본 값을 가져오지 않습니다. 전처리 원문은 이전 폴더의 `notebooks/01_build_full_inputs.ipynb`, 보조 함수는 `support/preprocessing.py`에 있습니다.'
    nb.cells[2].source=BOOT
    nb.cells[3].source='## 2. 이번 실행 선택\\n`SEED`만 42 → 2026 → 3407로 바꾸고 **매번 커널을 재시작**하세요. 비용 확인은 PHASE="cost"·seed42·2epochs로 따로 실행합니다. 본 비교는 PHASE="comparison"이며 비용 모델에서 이어 학습하지 않습니다. 기존 출력이 있으면 중단합니다. 설정을 바꾸면 모든 비교를 새 experiment_id로 시작하세요. 추천 patience=5는 아직 사용자 확정값이 아닙니다.'
    nb.cells[4]=code(f\'\'\'MODEL_NAME={name!r}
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
print('새 결과:',FOLDER,'프로토콜:',protocol['sha256'])\'\'\','run-selector')
    nb.cells[5].source='## 3. 입력 검사\\n확인: train120,023·validation40,008·최종 테스트0, static91·sequence60×65, 선정12,002. 여기서는 저장된 전체 학습 적합 결과를 고정해 재사용합니다. `01_input_check.ipynb`에서 배열 전체를 나눠 유한값·패딩을 검사하고 SHA를 기록합니다.'
    nb.cells[6].source=nb.cells[6].source.replace("meta['final_test_included'] is False","meta['final_test_included'] is False")
    nb.cells[7].source='## 4. 관측 조건 손실과 마스크\\n실제 SMS 조건에 해당하는 한 출력만 BCE에 들어갑니다. 반대 조건 정답을 만들지 않습니다. 아래 원문은 별도 재로딩용 `support/model_objects.py`와 동일합니다. CNN·TCN은 매 중간 연산 뒤 패딩을 다시 0으로 가립니다. 정규화 층은 사용하지 않습니다.'
    nb.cells[8].source=OBJECTS
    nb.cells[9].source='## 5. 모델 직접 정의\\n확인: model.summary()의 구조·파라미터 수, optimizer step=0. 공유 표현 뒤 p0·p1 분기입니다. BiLSTM은 방향마다32유닛으로 총64차원입니다. 이는 동일 파라미터 예산 비교가 아니라 미리 고정한 기본 구성 비교입니다. CNN은 kernel3×2층, TCN은 dilation1·2·4×각2층 residual 블록입니다.'
    nb.cells[10]=code(model_source(name),'model-definition')
    nb.cells[11].source='## 6. 배치 로딩 검사\\n보조 원문: `support/runtime.py`의 Batches·predict_batches. 시퀀스 전체를 TensorFlow 배열로 복사하지 않고 64명씩 mmap에서 읽습니다. workers2·queue2이며 셔플은 worker 시작 전/종료 후에만 바꿉니다. 확인: 첫 배치 원자료 일치·배치 크기·셔플 SHA.'
    nb.cells[12].source=nb.cells[12].source.replace("MODEL_NAME=='gru'","MODEL_NAME!='mlp'")
    nb.cells[13].source='## 7. 손실 방향 검사 — 학습 전\\n확인: 두 관측 조건 각각에서 해당 분기 gradient가 있고 반대 분기 직접 gradient는0. 가중치와 optimizer는 바뀌지 않습니다.'
    nb.cells[15].source='## 8. 패딩 불변성 검사 — 학습 전\\n확인: 패딩 값 변경·7시점 추가 후 최대 예측 오차≤1e-5. MLP는 시퀀스를 입력받지 않아 해당 없음입니다. 길이60을 포함한 합성 경계 검사는 00_model_readiness에 있습니다.'
    nb.cells[16].source=nb.cells[16].source.replace("MODEL_NAME!='gru'","MODEL_NAME=='mlp'")
    nb.cells[17].source='## 9. 학습 설정·저장 기준\\n각 epoch마다 전체 검증40,008명을 예측해 p1−p0 내림차순·기존 SHA 동점 규칙으로 정확히12,002명을 선정합니다. 원문: `support/metrics.py`. Uplift@30%가 **엄격히 상승**할 때만 저장하고 동점이면 앞 epoch를 유지합니다. 전체 고객 효과·선정 이득을 별도 기록합니다. min_delta0·patience5, 최대50입니다.'
    nb.cells[19].source='## 10. 학습 실행\\n이 셀부터 실제 계산이 발생합니다. 앞 단계 PASS를 확인하세요. 한 모델·한 시드만 실행하며 모든 가중치는 새 초기값에서 시작합니다. 확인: epoch별 BCE·효과·시간, fit 시간·샘플링 RSS.'
    nb.cells[20].source=nb.cells[20].source.replace("assert weights_sha256(model)","(FOLDER/'protocol.json').write_text(json.dumps(protocol,indent=2),encoding='utf-8')\\nassert weights_sha256(model)")
    nb.cells[21].source='## 11. 학습곡선과 결과 해석\\n학습 BCE만 내려가고 검증 BCE가 오르면 과적합 징후입니다. 손실 최저와 효과 최고는 다를 수 있습니다. 선정군 효과, 전체 검증 고객 효과, 무작위 기준 대비 선정 이득을 구분하세요. 효과는 관측 조건 집단의 구매율 차이이며 개인별 인과 정답이 아닙니다.'
    nb.cells[23].source='## 12. 최고 모델 복원·평가\\n확인: 저장 모델과 복원 가중치 예측 일치, 전체 검증 선정12,002, 기록 최고점 일치, 패딩 불변성. 최종 테스트는 평가하지 않습니다.'
    nb.cells[25].source='## 13. 로컬 저장\\n모델·고객별 예측은 이 실행 폴더에만 저장하며 노트북 출력에 고객 행·큰 배열을 넣지 않습니다. epoch 기록·설정·환경·학습량·계산비용·프로토콜을 보존합니다.'
    nb.cells[26].source=nb.cells[26].source.replace('full development cost/learning observation only; no winner or final test','three-seed development comparison; no final test or automatic winner').replace("'source_commit':SOURCE_COMMIT,","'protocol_sha256':protocol['sha256'],'experiment_id':CFG['experiment_id'],'source_commit':SOURCE_COMMIT,")
    nb.cells[27].source='## 14. 별도 프로세스 재로딩\\n새 Python 프로세스에서 저장 모델을 불러 전체 검증 예측과 직접 계산한 선정군 구매율 차이를 확인합니다. 최대 오차≤1e-6, 선정12,002, 패딩 오차≤1e-5가 통과해야 유효 결과로 집계합니다.'
    nb.cells[28].source=nb.cells[28].source.replace("base/'inputs/customers.npz'","(base/json.loads((base/'comparison_config.json').read_text())['inputs'])/'customers.npz'").replace("base/'inputs/sequence.npy'","(base/json.loads((base/'comparison_config.json').read_text())['inputs'])/'sequence.npy'").replace("name=='gru'","name!='mlp'")
    save(f'{number}_train_{name}.ipynb',nb.cells)

save('01_input_check.ipynb',[
md('# 01. 고정 입력과 배치 검사\\n기존 전체 학습 고객에서 적합한 입력을 다시 확인합니다. 전처리를 변경하지 않으며 최종 테스트 입력을 읽지 않습니다. 원자료 집계·시간 경계·금지변수 검사는 이전 input_verification.json을 근거로 구분해 표시합니다.'),code(BOOT),
md('## 분할·적합 근거 확인\\n확인: 고정 분할 SHA, train120023/validation40008/test0, 기존 전처리 검사 PASS. 기존 보고서를 재실행한 것으로 표현하지 않습니다.'),
code(\'\'\'previous_check=json.loads((PREVIOUS/'input_verification.json').read_text())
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
print('이전 전체 입력 검증 근거:',previous_check['checks'])\'\'\'),
md('## 대용량 배열은 나누어 검사\\n한 번에512명만 매핑합니다. 유효값 finite·오른쪽 패딩0·전체 shape를 실제 검사하고 파일 SHA-256을 기록합니다. 확인: validsteps3,101,146, 패딩 오류0.'),
code(\'\'\'from protocol import input_identity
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
print('입력 SHA:',{k:v['sha256'] for k,v in identity.items()})\'\'\'),
md('## 재사용 로더 확인\\n시퀀스/집계형 모두 첫 배치의 값·순서가 저장 입력과 일치하는지 검사합니다. 학습은 하지 않습니다.'),
code(\'\'\'from runtime import Batches
packed=np.column_stack([treat,target]).astype('float32');ix=np.flatnonzero(train)
for kind in ['mlp','gru']:
    batch=Batches(seq,static,lengths,packed,ix,kind,64,True,42)
    x,y=batch[0];take=batch.order[:64]
    np.testing.assert_array_equal(x['customer'],static[take]);np.testing.assert_array_equal(y,packed[take])
    if kind!='mlp':np.testing.assert_array_equal(x['sequence'],seq[take])
    before=batch.order.copy();batch.on_epoch_begin();np.testing.assert_array_equal(before,batch.order)
    batch.on_epoch_end();assert not np.array_equal(before,batch.order)
    print(kind,'PASS', {k:v.shape for k,v in x.items()},'input bytes:',sum(v.nbytes for v in x.values()))\'\'\')])

readiness=[md('# 00. 일곱 구조 실행 전 검사 — 합성 입력만 사용\\n실제 고객 학습·성능평가를 하지 않습니다. 각 학습 노트북의 **model-definition 셀 원문만** 가져와 구조를 검사합니다. 학습용 노트북에는 모델과 학습 원문이 모두 있습니다. 확인: 출력 범위·양쪽 factual gradient·패딩 값/길이 불변성·가중치 불변·별도 프로세스 재로딩.'),code(BOOT),
code(\'\'\'import tensorflow as tf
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
\'\'\'),code(OBJECTS),
md('## 검사 함수\\n역전파는 gradient 확인만 하고 optimizer 업데이트는 하지 않습니다. 모델별로 합성 fixture와 미학습 모델을 readiness 폴더에 저장한 뒤 새 Python 프로세스에서 재로딩합니다. 길이60 경계도 포함합니다.'),
code(\'\'\'def inspect_model(name,number):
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
\'\'\')]
for number,name in enumerate(MODELS,10):
    readiness.extend([md(f'## {name.upper()}\\n確認: PASS、optimizer_steps0、weights_unchanged=True。'),code(f'inspect_model({name!r},{number})')])
readiness.extend([md('## 최종 준비 검사 기록\\n합성 추론 검사가 통과했다는 뜻이며 실제 학습 실행이나 유효 성능 결과가 아닙니다.'),code(\'\'\'assert len(checks)==7 and all(x['status']=='passed' for x in checks)
protocol=protocol_identity(RUN_ROOT)
result={'status':'passed','purpose':'synthetic inference/gradient/serialization only; no fitting','protocol_sha256':protocol['sha256'],'checks':checks,'versions':versions,'source_commit':SOURCE_COMMIT}
(RUN_ROOT/'readiness/model_checks.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
display(pd.DataFrame(checks))
print('학습 실행: 0회; 현재 프로토콜:',protocol['sha256'])\'\'\')])
save('00_model_readiness.ipynb',readiness)

save('02_plan_and_budget.ipynb',[
md('# 02. patience·시드·시간 추천\\n현재 추천안을 정리하는 노트북입니다. 본 비교를 실행하지 않습니다. patience는 최고 효과 점수가 갱신되지 않은 epoch 수입니다. 시드는 고객 분할을 바꾸는 값이 아니라 초기 가중치·배치 순서를 바꾸는 값입니다.'),code(BOOT),
md('## 실제 관찰 기록의 가상 종료 비교\\n관찰한 범위 안에서만 계산합니다. MLP/GRU seed42에서는 p3·5·10이 같은 최고점을 골랐습니다. 다른 다섯 구조나 새 시드에서도 같다는 보장은 없습니다.'),code(\'\'\'from runtime import patience_replay
rows=[]
for name in ['mlp','gru']:
    records=json.loads((PREVIOUS/'runs/observation'/name/'history.json').read_text())
    for patience in [3,5,10]:rows.append({'model':name,**patience_replay(records,patience)})
table=pd.DataFrame(rows);display(table)
table.to_csv(RUN_ROOT/'patience_evidence.csv',index=False)
known=float(table[table.patience.eq(5)].consumed_seconds.sum()*3)
print('두 모델 ×3회, seed42와 같은 종료 궤적이라는 가정:',round(known/60,2),'분')\'\'\'),
md('## 추천: patience5 / seed42·2026·3407 / 최대50 / batch64\\npatience3보다 새 구조가 뒤늦게 개선될 여유를 조금 더 둡니다. patience10에 비해 이번 관찰에서는 MLP 약30초·GRU 약11분16초를 아낄 수 있었습니다. 이는 본 비교용 추천이며 최적값으로 확정한 결론이 아닙니다. 세 시드는 성능을 본 뒤 고른 값이 아닙니다. 모든 모델에 같은 세 값을 사전 고정하고 21회 모두 새로 초기화합니다. 이전 seed42 모델은 이번3회 중 하나로 재사용하지 않습니다. 고객 분할 seed42는 그대로 유지합니다.'),
md('## 전체 시간은 아직 시나리오\\n미측정 다섯 모델의 15회 실행을 실제로 측정한 것처럼 환산하지 않습니다. 아래 시간은 각 미측정 실행이10/20/30분이라면의 예약 예시입니다. 두 기측정 모델도 다른 시드에서는 종료 시점이 달라집니다. 초기화·저장·재로딩 시간은 추가됩니다.'),code(\'\'\'scenarios=[{'assumed_minutes_per_unknown_run':minutes,'unknown_runs':15,'conditional_known_minutes':known/60,'total_hours_before_overhead':(known/60+15*minutes)/60} for minutes in [10,20,30]]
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
(RUN_ROOT/'budget_scenarios.json').write_text(json.dumps({'known_two_models_three_runs_conditional_seconds':known,'scenarios':scenarios,'new_cost_measurements':costs,'is_measured_total_forecast':False},indent=2),encoding='utf-8')\'\'\')])

save('20_compare_results.ipynb',[
md('# 20. 7개 모델 ×3시드 집계\\n21개 결과가 모두 유효할 때 각 실행과 평균·표준편차를 보여줍니다. 최고 시드만 골라 비교하지 않습니다. 모델 탈락·우승을 자동 결정하지 않으며 최종 테스트를 사용하지 않습니다.'),code(BOOT),
md('## 결과 수집과 일관성 확인\\n확인: 같은 입력·코드·설정, 매번 새 초기화, 재로딩 PASS. 미완료 시 누락 목록만 보여줍니다.'),code(\'\'\'from protocol import protocol_identity,verify_lock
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
    print('상한50에 걸렸거나 마지막 부근에 최고점이 나온 실행은 추가 실행 여부를 따로 검토하세요.')\'\'\')])
print('Notebook authoring complete:',len(list((ROOT/'notebooks').glob('*.ipynb'))))
'''

# ===== 원문: .local/restart_v1_compare_20261105/support/execute_notebook.py =====
SOURCES['.local/restart_v1_compare_20261105/support/execute_notebook.py'] = '''"""Execute visible notebook cells in a real Jupyter kernel; no ML code here.\r
\r
Retains partial executed notebooks and cell-level execution logs on failure.\r
"""\r
import argparse\r
import hashlib\r
import importlib.metadata\r
import json\r
import os\r
from pathlib import Path\r
import platform\r
import subprocess\r
import sys\r
import threading\r
import time\r
import asyncio\r
\r
import nbformat\r
from nbclient import NotebookClient\r
import psutil\r
\r
if sys.platform == 'win32':\r
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())\r
\r
\r
class StreamingNotebookClient(NotebookClient):\r
    def process_message(self, msg, cell, cell_index):\r
        result = super().process_message(msg, cell, cell_index)\r
        if msg.get('msg_type') == 'stream':\r
            message = msg.get('content', {}).get('text', '')\r
            print(message, end='', flush=True)\r
            nbformat.write(self.nb, output)\r
        return result\r
\r
parser = argparse.ArgumentParser()\r
parser.add_argument('notebook')\r
parser.add_argument('--attempt', default='001')\r
args = parser.parse_args()\r
base = Path(__file__).resolve().parents[1]\r
source = base/'notebooks'/args.notebook\r
output = base/'executed'/(source.stem+'.attempt_'+args.attempt+'.ipynb')\r
output.parent.mkdir(exist_ok=True)\r
log_path = base/'logs'/(source.stem+'_attempt_'+args.attempt+'_execution.json')\r
assert not output.exists() and not log_path.exists(), 'Preserve existing executions; use a new notebook/version.'\r
os.environ['JUPYTER_PATH'] = str(base/'jupyter/share/jupyter')\r
os.environ['JUPYTER_RUNTIME_DIR'] = str(base/'jupyter/runtime')\r
os.environ['IPYTHONDIR'] = str(base/'jupyter/ipython')\r
os.environ['PYTHONIOENCODING'] = 'utf-8'\r
os.environ['MPLCONFIGDIR'] = str(base/'jupyter/matplotlib')\r
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'\r
for key in ['JUPYTER_RUNTIME_DIR', 'IPYTHONDIR', 'MPLCONFIGDIR']:\r
    Path(os.environ[key]).mkdir(parents=True, exist_ok=True)\r
nb = nbformat.read(source, as_version=4)\r
nbformat.validate(nb)\r
source_hash_at_start = hashlib.sha256(source.read_bytes()).hexdigest()\r
support_hashes_at_start = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()\r
                           for p in (base/'support').glob('*.py')}\r
started = time.perf_counter()\r
cell_started = {}\r
cell_logs = []\r
samples = []\r
done = threading.Event()\r
\r
\r
def monitor():\r
    process = psutil.Process()\r
    while not done.is_set():\r
        rss = process.memory_info().rss\r
        for child in process.children(recursive=True):\r
            try:\r
                rss += child.memory_info().rss\r
            except psutil.Error:\r
                pass\r
        samples.append((time.perf_counter()-started, rss, psutil.virtual_memory().available))\r
        done.wait(.2)\r
\r
\r
def on_start(cell, cell_index, **kwargs):\r
    if cell.cell_type == 'code':\r
        cell_started[cell_index] = time.perf_counter()\r
        print(json.dumps({'event': 'cell_start', 'index': cell_index, 'id': cell.id}), flush=True)\r
\r
\r
def on_executed(cell, cell_index, **kwargs):\r
    cell_logs.append({'index': cell_index, 'id': cell.id, 'execution_count': cell.execution_count,\r
                      'seconds': time.perf_counter()-cell_started[cell_index],\r
                      'error': any(o.output_type == 'error' for o in cell.outputs)})\r
    nbformat.write(nb, output)\r
    print(json.dumps({'event': 'cell_complete', **cell_logs[-1]}), flush=True)\r
\r
\r
thread = threading.Thread(target=monitor, daemon=True)\r
thread.start()\r
success = False\r
failure = None\r
try:\r
    client = StreamingNotebookClient(nb, timeout=None, kernel_name='incrementalvalue-comparison',\r
                            resources={'metadata': {'path': str(base)}},\r
                            record_timing=True, on_cell_execute=on_start,\r
                            on_cell_executed=on_executed)\r
    client.execute()\r
    success = True\r
except Exception as exc:\r
    failure = repr(exc)\r
    raise\r
finally:\r
    done.set(); thread.join()\r
    nbformat.write(nb, output)\r
    record = {'status': 'passed' if success else 'failed', 'failure': failure,\r
              'source_notebook': str(source), 'executed_notebook': str(output),\r
              'source_sha256': source_hash_at_start,\r
              'source_sha256_at_end': hashlib.sha256(source.read_bytes()).hexdigest(),\r
              'support_sha256_at_start': support_hashes_at_start,\r
              'command': [sys.executable, str(Path(__file__).resolve()), args.notebook, '--attempt', args.attempt],\r
              'command_windows': subprocess.list2cmdline([sys.executable, str(Path(__file__).resolve()), args.notebook, '--attempt', args.attempt]),\r
              'cwd': str(Path.cwd()), 'python': sys.version, 'executable': sys.executable,\r
              'platform': platform.platform(), 'wall_seconds': time.perf_counter()-started,\r
              'packages': {p: importlib.metadata.version(p) for p in ['numpy', 'pandas', 'tensorflow', 'keras', 'scikit-learn', 'psutil', 'nbclient', 'nbformat', 'ipykernel']},\r
              'sampled_max_runner_and_kernel_tree_rss_bytes': max(s[1] for s in samples),\r
              'minimum_available_system_memory_bytes': min(s[2] for s in samples),\r
              'memory_note': '0.2 second sampling. Includes execution runner and kernel/process descendants, mmap pages and framework. Shared pages may be counted multiple times. Not true peak or GPU memory.',\r
              'cells': cell_logs, 'source_commit': 'df13edb1f7b56b7b6443170e7ae6e44ce2388a64'}\r
    log_path.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding='utf-8')\r
    ledger = []\r
    for file in sorted((base/'logs').glob('*execution.json')):\r
        item = json.loads(file.read_text(encoding='utf-8'))\r
        excluded = False\r
        ledger.append({'log': file.name, 'notebook': Path(item['source_notebook']).name,\r
                       'status': 'excluded' if excluded else item['status'],\r
                       'wall_seconds': item['wall_seconds']})\r
    (base/'execution_cost_ledger.json').write_text(json.dumps({\r
        'total_notebook_wall_seconds_including_failed_and_excluded': sum(x['wall_seconds'] for x in ledger),\r
        'note': 'Sum of actual notebook execution wall time including kernels, checks, reload, failed/excluded attempts. Excludes authoring, package install and publication time.',\r
        'runs': ledger}, ensure_ascii=False, indent=2), encoding='utf-8')\r
    print(json.dumps({'status': record['status'], 'wall_seconds': record['wall_seconds'], 'executed': str(output)}), flush=True)\r
'''

# ===== 원문: .local/restart_v1_compare_20261105/support/metrics.py =====
SOURCES['.local/restart_v1_compare_20261105/support/metrics.py'] = '''"""Evaluation helpers; no model predictions are treated as observed effects."""
import hashlib
import numpy as np


def evaluate(ids, treatment, target, uplift):
    ids=np.asarray(ids);t=np.asarray(treatment);y=np.asarray(target);u=np.asarray(uplift)
    assert len(ids)==len(t)==len(y)==len(u) and len(set(ids))==len(ids)
    assert np.isfinite(u).all() and np.isin(t,[0,1]).all() and np.isin(y,[0,1]).all()
    k=int(np.floor(.30*len(ids)))
    keys=[hashlib.sha256(('IncrementalValue-tie-v1:'+str(cid)).encode()).hexdigest() for cid in ids]
    order=sorted(range(len(ids)),key=lambda i:(-float(u[i]),keys[i],str(ids[i])))
    selected=np.asarray(order[:k],dtype=int)
    def effect(index):
        tt=t[index];yy=y[index];n1=int((tt==1).sum());n0=int((tt==0).sum())
        if not n1 or not n0:return None,n1,n0
        return float(yy[tt==1].mean()-yy[tt==0].mean()),n1,n0
    tau,n1,n0=effect(selected);overall,_,_=effect(np.arange(len(ids)))
    return {'selected':k,'selected_treated':n1,'selected_control':n0,'uplift_at_30':tau,
            'whole_population_uplift':overall,'selection_gain':tau-overall if tau is not None and overall is not None else None,
            'estimated_additional_buyers':k*tau if tau is not None else None}
'''

# ===== 원문: .local/restart_v1_compare_20261105/support/model_objects.py =====
SOURCES['.local/restart_v1_compare_20261105/support/model_objects.py'] = '''"""Serialization objects; the same definitions are shown in each training notebook."""
import tensorflow as tf


@tf.keras.utils.register_keras_serializable(package='IncrementalValueComparison')
def factual_bce(y_true, y_pred):
    t = y_true[:, 0]; y = y_true[:, 1]
    observed = (1-t)*y_pred[:, 0]+t*y_pred[:, 1]
    return tf.keras.backend.binary_crossentropy(y, observed)


@tf.keras.utils.register_keras_serializable(package='IncrementalValueComparison')
class LengthMask(tf.keras.layers.Layer):
    def call(self, inputs):
        sequence, lengths = inputs
        return tf.sequence_mask(tf.cast(lengths, tf.int32), maxlen=tf.shape(sequence)[1])
    def compute_output_shape(self, input_shape):
        return input_shape[0][:2]


@tf.keras.utils.register_keras_serializable(package='IncrementalValueComparison')
class ApplyLengthMask(tf.keras.layers.Layer):
    def call(self, inputs):
        sequence, lengths = inputs
        mask = tf.sequence_mask(tf.cast(lengths, tf.int32), maxlen=tf.shape(sequence)[1])
        return tf.where(mask[:, :, None], sequence, tf.zeros_like(sequence))
    def compute_output_shape(self, input_shape):
        return input_shape[0]


@tf.keras.utils.register_keras_serializable(package='IncrementalValueComparison')
class MaskedMean(tf.keras.layers.Layer):
    def call(self, inputs):
        sequence, lengths = inputs
        mask = tf.sequence_mask(tf.cast(lengths, tf.int32), maxlen=tf.shape(sequence)[1])
        clean = tf.where(mask[:, :, None], sequence, tf.zeros_like(sequence))
        return tf.reduce_sum(clean, axis=1)/tf.cast(lengths[:, None], sequence.dtype)
    def compute_output_shape(self, input_shape):
        return (input_shape[0][0], input_shape[0][2])


def load_checkpoint(path):
    objects = {'factual_bce': factual_bce, 'LengthMask': LengthMask,
               'ApplyLengthMask': ApplyLengthMask, 'MaskedMean': MaskedMean}
    objects.update({'IncrementalValueComparison>'+k: v for k, v in list(objects.items())})
    return tf.keras.models.load_model(path, custom_objects=objects)
'''

# ===== 원문: .local/restart_v1_compare_20261105/support/protocol.py =====
SOURCES['.local/restart_v1_compare_20261105/support/protocol.py'] = '''"""Input/protocol identity only; model and training code remain in notebooks."""
import hashlib
import json
from pathlib import Path
import nbformat


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8*1024**2), b''):
            h.update(block)
    return h.hexdigest()


def input_identity(inputs):
    return {p.name: {'sha256': sha256(p), 'bytes': p.stat().st_size,
                     'mtime_ns': p.stat().st_mtime_ns}
            for p in [inputs/'manifest.json', inputs/'customers.npz', inputs/'sequence.npy']}


def verify_lock(root, inputs):
    lock = json.loads((root/'readiness/input_lock.json').read_text())
    assert lock['status'] == 'passed'
    for name, expected in lock['files'].items():
        path = inputs/name
        assert path.stat().st_size == expected['bytes'], name
        assert path.stat().st_mtime_ns == expected['mtime_ns'], name+' changed; rerun input check'
        if name != 'sequence.npy':
            assert sha256(path) == expected['sha256'], name
    # The large read-only mmap was hashed by 01_input_check. Detect changes by size/mtime here.
    return lock


def protocol_identity(root):
    config = json.loads((root/'comparison_config.json').read_text())
    files = {p.name: sha256(p) for p in (root/'support').glob('*.py')
             if p.name not in ['build_notebooks.py', 'execute_notebook.py']}
    notebooks = {}
    for p in sorted((root/'notebooks').glob('1*_train_*.ipynb')):
        nb = nbformat.read(p, 4)
        source = '\\n'.join(c.source for c in nb.cells if c.cell_type == 'code'
                           and 'run-selector' not in c.metadata.get('tags', []))
        notebooks[p.name] = hashlib.sha256(source.encode()).hexdigest()
    lock = json.loads((root/'readiness/input_lock.json').read_text())
    payload = {'config': config, 'support_sha256': files, 'notebook_code_sha256': notebooks,
               'input_sha256': {k: v['sha256'] for k, v in lock['files'].items()}}
    payload['sha256'] = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
    return payload
'''

# ===== 원문: .local/restart_v1_compare_20261105/support/runtime.py =====
SOURCES['.local/restart_v1_compare_20261105/support/runtime.py'] = '''"""Bounded batch loading and memory monitoring; model/loss/fit live in notebooks."""
import hashlib
import json
import threading
import time
from pathlib import Path
import numpy as np
import psutil
import tensorflow as tf


class Batches(tf.keras.utils.PyDataset):
    def __init__(self, sequence, static, lengths, labels, indices, model_name, batch_size=64, shuffle=False, seed=42):
        super().__init__(workers=2, use_multiprocessing=False, max_queue_size=2)
        self.sequence = sequence
        self.static = static
        self.lengths = lengths
        self.labels = labels
        self.indices = np.asarray(indices, dtype=np.int64)
        self.order = self.indices.copy()
        self.model_name = model_name
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.seed = seed
        self.epoch = 0
        self._epoch_active = False
        self._set_order()
    def _set_order(self):
        self.order = self.indices.copy()
        if self.shuffle:
            np.random.default_rng(self.seed+self.epoch).shuffle(self.order)
    def __len__(self):
        return (len(self.indices)+self.batch_size-1)//self.batch_size
    def on_epoch_begin(self):
        # Keras starts its enqueuer before this hook. Never mutate order here.
        self._epoch_active = True
    def on_epoch_end(self):
        if self._epoch_active:
            self.epoch += 1
            self._epoch_active = False
            # Keras stops the enqueuer before this hook: safe for next epoch.
            self._set_order()
    def inputs(self, indices):
        if self.model_name == 'mlp':
            return {'customer': self.static[indices]}
        if isinstance(self.sequence, np.memmap):
            # Each worker owns its mapping. Closing it releases resident mappings
            # without touching another prefetch worker or copying the whole file.
            mapping = np.load(self.sequence.filename, mmap_mode='r')
            try:
                values = np.asarray(mapping[indices])
                assert not np.shares_memory(values, mapping)
            finally:
                mapping._mmap.close()
        else:
            values = np.asarray(self.sequence[indices])
        return {'sequence': values,
                'length': self.lengths[indices].astype('int32'), 'customer': self.static[indices]}
    def __getitem__(self, batch):
        take = self.order[batch*self.batch_size:(batch+1)*self.batch_size]
        return self.inputs(take), self.labels[take]


def predict_batches(model, batches):
    # Do not pass the full mmap to TensorFlow. Validation output is only N x 2.
    if not hasattr(model, '_bounded_predict_function'):
        model._bounded_predict_function = tf.function(
            lambda inputs: model(inputs, training=False), reduce_retracing=True)
    predictions = np.empty((len(batches.indices), 2), dtype=np.float32)
    for start in range(0, len(batches.indices), batches.batch_size):
        take = batches.indices[start:start+batches.batch_size]
        predictions[start:start+len(take)] = model._bounded_predict_function(batches.inputs(take)).numpy()
    assert np.isfinite(predictions).all() and ((predictions >= 0) & (predictions <= 1)).all()
    return predictions


def weights_sha256(model):
    h = hashlib.sha256()
    for w in model.get_weights():
        h.update(str(w.shape).encode()); h.update(w.tobytes())
    return h.hexdigest()


class MemoryMonitor:
    """Sample current kernel RSS and system available memory, not GPU/true peak."""
    def __init__(self, interval=.2):
        self.interval = interval; self.samples = []; self.done = threading.Event()
    def start(self):
        self.started = time.perf_counter(); self.process = psutil.Process()
        def sample():
            while not self.done.is_set():
                self.samples.append((time.perf_counter()-self.started, self.process.memory_info().rss,
                                     psutil.virtual_memory().available))
                self.done.wait(self.interval)
        self.thread = threading.Thread(target=sample, daemon=True); self.thread.start()
        return self
    def stop(self):
        self.done.set(); self.thread.join()
        return {'sample_interval_seconds': self.interval, 'samples': len(self.samples),
                'sampled_max_kernel_rss_bytes': max(x[1] for x in self.samples),
                'minimum_available_system_memory_bytes': min(x[2] for x in self.samples),
                'note': 'Sampled RSS includes mmap resident pages, data/framework/kernel. Not guaranteed instantaneous peak. GPU memory not measured.'}


def patience_replay(records, patience):
    best = -np.inf; selected = None; wait = 0; stopped = False
    for row in records:
        if row['uplift_at_30'] > best:
            best = row['uplift_at_30']; selected = row['epoch']; wait = 0
        else:
            wait += 1
        if wait >= patience:
            stopped = True; break
    stop_epoch = row['epoch']
    total = sum(r['epoch_wall_seconds'] for r in records)
    consumed = sum(r['epoch_wall_seconds'] for r in records if r['epoch'] <= stop_epoch)
    return {'patience': patience, 'stop_epoch': stop_epoch, 'stopping_trigger_observed': stopped,
            'selected_epoch': selected, 'uplift_at_30': best, 'consumed_seconds': consumed,
            'saved_seconds_vs_observed': total-consumed,
            'missed_observed_uplift': max(r['uplift_at_30'] for r in records)-best}
'''

# ===== 원문: .local/restart_v1_final_20261105/comparison_config.json =====
SOURCES['.local/restart_v1_final_20261105/comparison_config.json'] = '''{\r
  "status": "authorized_DL_finalist_four_new_fits",\r
  "experiment_id": "dl_finalist",\r
  "source_commit": "885ab6a380023289076f2012346f93e6b52658e1",\r
  "inputs": "../restart_v1_full_20261105/inputs",\r
  "previous_run": "../restart_v1_full_20261105",\r
  "seeds": [\r
    2026,\r
    3407\r
  ],\r
  "models": [\r
    "gru",\r
    "simplernn"\r
  ],\r
  "patience": 5,\r
  "max_epochs": 50,\r
  "batch_size": 64,\r
  "min_delta": 0.0,\r
  "learning_rate": 0.001,\r
  "intra_threads": 2,\r
  "inter_threads": 1,\r
  "recurrent_units": 32,\r
  "mlp_units": 64,\r
  "static_units": 16,\r
  "shared_units": 32,\r
  "branch_units": 16,\r
  "conv_filters": 32,\r
  "conv_kernel": 3,\r
  "cnn_layers": 2,\r
  "tcn_dilations": [\r
    1,\r
    2,\r
    4\r
  ],\r
  "tcn_convs_per_block": 2,\r
  "normalization": "none",\r
  "checkpoint_metric": "overall_uplift_at_30",\r
  "selected_validation_customers": 12002,\r
  "baseline_run": "../restart_v1_seed42_20261105",\r
  "variants": {\r
    "A": {\r
      "reduce_encoder": true,\r
      "shared_dropout": 0.0\r
    },\r
    "B": {\r
      "reduce_encoder": false,\r
      "shared_dropout": 0.2\r
    },\r
    "AB": {\r
      "reduce_encoder": true,\r
      "shared_dropout": 0.2\r
    }\r
  },\r
  "reduced_gru_units": 16,\r
  "reduced_mlp_units": 32,\r
  "task_start_utc": "2026-11-05T13:25:04+00:00",\r
  "logical_configurations": {\r
    "gru_A": {\r
      "runtime_model": "gru",\r
      "encoder_units": 16,\r
      "shared_dropout": 0\r
    },\r
    "simple_rnn": {\r
      "runtime_model": "simplernn",\r
      "encoder_units": 32,\r
      "shared_dropout": 0\r
    }\r
  }\r
}'''

# ===== 원문: .local/restart_v1_final_20261105/ml/ml_config.json =====
SOURCES['.local/restart_v1_final_20261105/ml/ml_config.json'] = '''{\r
  "scope": "limited ML comparison; four T-learner configurations only",\r
  "source_commit": "885ab6a380023289076f2012346f93e6b52658e1",\r
  "random_state": 42,\r
  "input_features": [\r
    "age",\r
    "age_unknown",\r
    "gender_F",\r
    "gender_M",\r
    "gender_U",\r
    "receipt_count",\r
    "amount_total",\r
    "amount_mean",\r
    "amount_max",\r
    "amount_std",\r
    "recency_days",\r
    "first_observed_age_days",\r
    "history_span_days",\r
    "gap_mean",\r
    "gap_median",\r
    "gap_std",\r
    "gap_count",\r
    "gap_none",\r
    "regular_received",\r
    "express_received",\r
    "regular_used",\r
    "express_used",\r
    "regular_use_count",\r
    "express_use_count",\r
    "regular_use_share",\r
    "express_use_share",\r
    "regular_use_none",\r
    "express_use_none",\r
    "product_rows",\r
    "unique_products",\r
    "own_share",\r
    "known_brands",\r
    "top_known_brand_share",\r
    "unknown_brand_share",\r
    "all_brands_unknown",\r
    "category_share_034aca0659",\r
    "category_share_14d373dff5",\r
    "category_share_15e7af62dd",\r
    "category_share_1d2939ba1d",\r
    "category_share_26ae5a7da8",\r
    "category_share_2ede06c1ee",\r
    "category_share_35642addd4",\r
    "category_share_36bd2cad67",\r
    "category_share_3ef03403a0",\r
    "category_share_3f9010c11e",\r
    "category_share_4202626fcb",\r
    "category_share_428e08386e",\r
    "category_share_52f13dac0c",\r
    "category_share_63852cb2ab",\r
    "category_share_6b4ae3f25d",\r
    "category_share_6f624f4be0",\r
    "category_share_703f4b6eb0",\r
    "category_share_70ac384d6a",\r
    "category_share_749c619457",\r
    "category_share_79666b6e44",\r
    "category_share_825fe699ab",\r
    "category_share_8a277809e5",\r
    "category_share_91fb12a54a",\r
    "category_share_93073a7304",\r
    "category_share_a2963967ff",\r
    "category_share_a49a930a49",\r
    "category_share_a75f1bad01",\r
    "category_share_ad2b2e17d2",\r
    "category_share_b0c4967fce",\r
    "category_share_be86806c6b",\r
    "category_share_c2a3ea8d5e",\r
    "category_share_c3d6b407d9",\r
    "category_share_c6e84cdac8",\r
    "category_share_d283080a93",\r
    "category_share_de6f3b925a",\r
    "category_share_e8705574ff",\r
    "category_share_ed2ad1797c",\r
    "category_share_f2333c90fb",\r
    "category_share_f93982269d",\r
    "category_share_f980df59e1",\r
    "category_share_fb3d79909e",\r
    "category_share_fb84f08028",\r
    "category_share_MISSING",\r
    "category_share_UNSEEN",\r
    "unique_stores",\r
    "dominant_store_share",\r
    "store_switch_share",\r
    "store_switch_unknown",\r
    "recent30_receipts",\r
    "recent30_amount",\r
    "recent30_none",\r
    "previous30_receipts",\r
    "previous30_amount",\r
    "previous30_none",\r
    "delta30_receipts",\r
    "delta30_amount"\r
  ],\r
  "input_feature_order_sha256": "110b61689d75add0b4b0a3643d23125812388411b103f6bd6385d83143569693",\r
  "input_manifest_sha256": "1f7ad324854779604fbeffa3c47bc0012183d9f25b9a1f33e723124c071aad8d",\r
  "lr_equivalent_L2_API": {\r
    "l1_ratio": 0.0,\r
    "penalty": "installed default deprecated sentinel maps internally to l2",\r
    "source": "sklearn/linear_model/_logistic.py:1116-1119, installed sklearn1.8.0"\r
  },\r
  "settings": [\r
    {\r
      "id": "lr_C1",\r
      "family": "LogisticRegression",\r
      "C": 1.0,\r
      "max_leaf_nodes": null,\r
      "tie_order": 0\r
    },\r
    {\r
      "id": "lr_C01",\r
      "family": "LogisticRegression",\r
      "C": 0.1,\r
      "max_leaf_nodes": null,\r
      "tie_order": 1\r
    },\r
    {\r
      "id": "hgb_L15",\r
      "family": "HistGradientBoostingClassifier",\r
      "C": null,\r
      "max_leaf_nodes": 15,\r
      "tie_order": 2\r
    },\r
    {\r
      "id": "hgb_L31",\r
      "family": "HistGradientBoostingClassifier",\r
      "C": null,\r
      "max_leaf_nodes": 31,\r
      "tie_order": 3\r
    }\r
  ],\r
  "lr": {\r
    "solver": "lbfgs",\r
    "l1_ratio": 0.0,\r
    "max_iter": 1000,\r
    "tol": 0.0001,\r
    "class_weight": null,\r
    "random_state": 42,\r
    "warm_start": false,\r
    "convergence_warning_retry_max_iter": 3000,\r
    "convergence_warning_retries": 1\r
  },\r
  "hgb": {\r
    "loss": "log_loss",\r
    "learning_rate": 0.05,\r
    "max_iter": 200,\r
    "min_samples_leaf": 50,\r
    "l2_regularization": 1.0,\r
    "max_features": 1.0,\r
    "categorical_features": null,\r
    "early_stopping": false,\r
    "random_state": 42,\r
    "class_weight": null,\r
    "warm_start": false\r
  },\r
  "technical_retries_after_first": 2,\r
  "prediction_threads": 2,\r
  "fit_threads": 2,\r
  "selection": "largest unrounded validation selection gain; exact tie first specified setting",\r
  "no_test_read": true,\r
  "no_training_in_authoring": true\r
}\r
'''

# ===== 원문: .local/restart_v1_final_20261105/protocol.json =====
SOURCES['.local/restart_v1_final_20261105/protocol.json'] = '''{
  "experiment_id": "finalist_ml_test_20261105",
  "scope": "DL 결선·제한 ML 비교·고정 대표 최종 테스트",
  "status": "preparing",
  "task_start_kst": "2026-11-05T22:25:04+09:00",
  "task_start_utc": "2026-11-05T13:25:04+00:00",
  "new_training_deadline_kst": "2026-11-06T04:25:04+09:00",
  "new_training_deadline_utc": "2026-11-05T19:25:04+00:00",
  "training_budget_seconds": 21600,
  "budget_rule": "Before every DL/ML fit and all retries, compare UTC wall clock to common persisted deadline; no start on/after deadline. Running normal fits finish normally. Evaluation/report/handoff continue.",
  "source_commit": "885ab6a380023289076f2012346f93e6b52658e1",
  "inputs": "../restart_v1_full_20261105/inputs",
  "split": "../incrementalvalue_inputs/project_inputs/customer_split.csv",
  "train_customers": 120023,
  "validation_customers": 40008,
  "test_customers": 40008,
  "selected_count": 12002,
  "dl_new_runs": [
    {
      "configuration": "gru_A",
      "model": "gru",
      "encoder_units": 16,
      "shared_dropout": 0,
      "seed": 2026
    },
    {
      "configuration": "gru_A",
      "model": "gru",
      "encoder_units": 16,
      "shared_dropout": 0,
      "seed": 3407
    },
    {
      "configuration": "simple_rnn",
      "model": "simple_rnn",
      "seed": 2026
    },
    {
      "configuration": "simple_rnn",
      "model": "simple_rnn",
      "seed": 3407
    }
  ],
  "dl_reuse": "GRU A and SimpleRNN seed42; MLP baseline and B all42/2026/3407; audit original metadata/checkpoint/history/predictions, no new fit",
  "dl": {
    "adam_learning_rate": 0.001,
    "batch_size": 64,
    "max_epochs": 50,
    "patience": 5,
    "min_delta": 0,
    "loss": "observed-treatment BCE only",
    "save": "strict full-validation Uplift@30% improvement; earliest tie",
    "fresh_initialization": true
  },
  "dl_selection": [
    "largest unrounded 3-seed mean selection_gain",
    "smaller sample std ddof1",
    "fewer parameters",
    "configuration ID lexicographic"
  ],
  "dl_final_seed": 42,
  "dl_ensemble": false,
  "dl_refit_train_plus_validation": false,
  "ml": {
    "input": "existing static91 identical order",
    "learner": "T-learner; factual groups separately",
    "random_state": 42,
    "settings": [
      {
        "id": "lr_C1",
        "family": "LogisticRegression",
        "C": 1
      },
      {
        "id": "lr_C01",
        "family": "LogisticRegression",
        "C": 0.1
      },
      {
        "id": "hgb_L15",
        "family": "HistGradientBoostingClassifier",
        "max_leaf_nodes": 15
      },
      {
        "id": "hgb_L31",
        "family": "HistGradientBoostingClassifier",
        "max_leaf_nodes": 31
      }
    ],
    "lr": {
      "solver": "lbfgs",
      "regularization": "L2 equivalent installed API",
      "max_iter": 1000,
      "tol": 0.0001,
      "class_weight": null,
      "convergence_warning_retry_max_iter": 3000,
      "convergence_retry_limit": 1
    },
    "hgb": {
      "loss": "log_loss",
      "learning_rate": 0.05,
      "max_iter": 200,
      "min_samples_leaf": 50,
      "l2_regularization": 1,
      "max_features": 1,
      "categorical_features": null,
      "early_stopping": false,
      "random_state": 42,
      "class_weight": null
    },
    "selection": "largest validation selection_gain; exact tie original family/setting order"
  },
  "bootstrap": {
    "replicates": 2000,
    "seed": 20261105,
    "confidence": 0.95,
    "interval": "percentile",
    "unit": "customer paired resampling with replacement",
    "same_resample_for_both_policies": true,
    "reselect_top30_in_each_sample": true,
    "tie_rule": "original customer SHA ordering; duplicate occurrences allowed; no synthetic IDs",
    "primary_contrast": "DL selection_gain minus ML selection_gain"
  },
  "evaluation": {
    "score": "p1-p0",
    "fraction": 0.3,
    "k_rule": "floor(0.3*N)",
    "tie_rule": "SHA256(IncrementalValue-tie-v1:+client_id), then client_id",
    "selected_effect": "mean(target|selected,treatment1)-mean(target|selected,treatment0)",
    "whole_effect": "mean(target|whole,treatment1)-mean(target|whole,treatment0)",
    "selection_gain": "selected_effect-whole_effect",
    "bce": "factual branch only"
  },
  "validity": "Every technically valid normal completion remains eligible irrespective of score; only documented technical-check failure permits exclusion",
  "max_parallel_training": 2,
  "cpu_threads": {
    "intra": 2,
    "inter": 1
  },
  "technical_retries_after_first": 2,
  "test_gate": "Both valid DL and ML representative required; freeze_manifest persisted with bootstrap seed/CI/primary contrast, exact model+preprocessing+feature+split hashes; only then transform held-out labeled test using unchanged train-fitted preprocessing; integrity failure blocks final comparison",
  "excluded": [
    "PPT",
    "extra models",
    "extra tuning",
    "extra seeds",
    "train+validation refit",
    "preprocessing refit on validation/test",
    "performance-based reroll"
  ],
  "remote_publication": "after local completion, text/SVG grouped one tree/commit/ref where possible; no customer rows/input arrays/model binaries/customer predictions"
}
'''

# ===== 원문: .local/restart_v1_final_20261105/support/execute_notebook.py =====
SOURCES['.local/restart_v1_final_20261105/support/execute_notebook.py'] = '''"""Execute visible notebook cells in a real Jupyter kernel; no ML code here.\r
\r
Retains partial executed notebooks and cell-level execution logs on failure.\r
"""\r
import argparse\r
import hashlib\r
import importlib.metadata\r
import json\r
import os\r
from pathlib import Path\r
import platform\r
import subprocess\r
import sys\r
import threading\r
import time\r
import asyncio\r
\r
import nbformat\r
from nbclient import NotebookClient\r
import psutil\r
\r
if sys.platform == 'win32':\r
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())\r
\r
\r
class StreamingNotebookClient(NotebookClient):\r
    def process_message(self, msg, cell, cell_index):\r
        result = super().process_message(msg, cell, cell_index)\r
        if msg.get('msg_type') == 'stream':\r
            message = msg.get('content', {}).get('text', '')\r
            print(message, end='', flush=True)\r
            nbformat.write(self.nb, output)\r
        return result\r
\r
parser = argparse.ArgumentParser()\r
parser.add_argument('notebook')\r
parser.add_argument('--attempt', default='001')\r
args = parser.parse_args()\r
base = Path(__file__).resolve().parents[1]\r
source = base/'notebooks'/args.notebook\r
output = base/'executed'/(source.stem+'.attempt_'+args.attempt+'.ipynb')\r
output.parent.mkdir(exist_ok=True)\r
log_path = base/'logs'/(source.stem+'_attempt_'+args.attempt+'_execution.json')\r
assert not output.exists() and not log_path.exists(), 'Preserve existing executions; use a new notebook/version.'\r
os.environ['JUPYTER_PATH'] = str(base/'jupyter/share/jupyter')\r
os.environ['JUPYTER_RUNTIME_DIR'] = str(base/'jupyter/runtime')\r
os.environ['IPYTHONDIR'] = str(base/'jupyter/ipython')\r
os.environ['PYTHONIOENCODING'] = 'utf-8'\r
os.environ['MPLCONFIGDIR'] = str(base/'jupyter/matplotlib')\r
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'\r
for key in ['JUPYTER_RUNTIME_DIR', 'IPYTHONDIR', 'MPLCONFIGDIR']:\r
    Path(os.environ[key]).mkdir(parents=True, exist_ok=True)\r
nb = nbformat.read(source, as_version=4)\r
nbformat.validate(nb)\r
source_hash_at_start = hashlib.sha256(source.read_bytes()).hexdigest()\r
support_hashes_at_start = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()\r
                           for p in (base/'support').glob('*.py')}\r
started = time.perf_counter()\r
cell_started = {}\r
cell_logs = []\r
samples = []\r
done = threading.Event()\r
\r
\r
def monitor():\r
    process = psutil.Process()\r
    while not done.is_set():\r
        rss = process.memory_info().rss\r
        for child in process.children(recursive=True):\r
            try:\r
                rss += child.memory_info().rss\r
            except psutil.Error:\r
                pass\r
        samples.append((time.perf_counter()-started, rss, psutil.virtual_memory().available))\r
        done.wait(.2)\r
\r
\r
def on_start(cell, cell_index, **kwargs):\r
    if cell.cell_type == 'code':\r
        cell_started[cell_index] = time.perf_counter()\r
        print(json.dumps({'event': 'cell_start', 'index': cell_index, 'id': cell.id}), flush=True)\r
\r
\r
def on_executed(cell, cell_index, **kwargs):\r
    cell_logs.append({'index': cell_index, 'id': cell.id, 'execution_count': cell.execution_count,\r
                      'seconds': time.perf_counter()-cell_started[cell_index],\r
                      'error': any(o.output_type == 'error' for o in cell.outputs)})\r
    nbformat.write(nb, output)\r
    print(json.dumps({'event': 'cell_complete', **cell_logs[-1]}), flush=True)\r
\r
\r
thread = threading.Thread(target=monitor, daemon=True)\r
thread.start()\r
success = False\r
failure = None\r
try:\r
    client = StreamingNotebookClient(nb, timeout=None, kernel_name='incrementalvalue-comparison',\r
                            resources={'metadata': {'path': str(base)}},\r
                            record_timing=True, on_cell_execute=on_start,\r
                            on_cell_executed=on_executed)\r
    client.execute()\r
    success = True\r
except Exception as exc:\r
    failure = repr(exc)\r
    raise\r
finally:\r
    done.set(); thread.join()\r
    nbformat.write(nb, output)\r
    record = {'status': 'passed' if success else 'failed', 'failure': failure,\r
              'source_notebook': str(source), 'executed_notebook': str(output),\r
              'source_sha256': source_hash_at_start,\r
              'source_sha256_at_end': hashlib.sha256(source.read_bytes()).hexdigest(),\r
              'support_sha256_at_start': support_hashes_at_start,\r
              'command': [sys.executable, str(Path(__file__).resolve()), args.notebook, '--attempt', args.attempt],\r
              'command_windows': subprocess.list2cmdline([sys.executable, str(Path(__file__).resolve()), args.notebook, '--attempt', args.attempt]),\r
              'cwd': str(Path.cwd()), 'python': sys.version, 'executable': sys.executable,\r
              'platform': platform.platform(), 'wall_seconds': time.perf_counter()-started,\r
              'packages': {p: importlib.metadata.version(p) for p in ['numpy', 'pandas', 'tensorflow', 'keras', 'scikit-learn', 'psutil', 'nbclient', 'nbformat', 'ipykernel']},\r
              'sampled_max_runner_and_kernel_tree_rss_bytes': max(s[1] for s in samples),\r
              'minimum_available_system_memory_bytes': min(s[2] for s in samples),\r
              'memory_note': '0.2 second sampling. Includes execution runner and kernel/process descendants, mmap pages and framework. Shared pages may be counted multiple times. Not true peak or GPU memory.',\r
              'cells': cell_logs, 'source_commit': json.loads((base/'comparison_config.json').read_text())['source_commit']}\r
    log_path.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding='utf-8')\r
    ledger = []\r
    for file in sorted((base/'logs').glob('*execution.json')):\r
        item = json.loads(file.read_text(encoding='utf-8'))\r
        excluded = False\r
        ledger.append({'log': file.name, 'notebook': Path(item['source_notebook']).name,\r
                       'status': 'excluded' if excluded else item['status'],\r
                       'wall_seconds': item['wall_seconds']})\r
    (base/'execution_cost_ledger.json').write_text(json.dumps({\r
        'total_notebook_wall_seconds_including_failed_and_excluded': sum(x['wall_seconds'] for x in ledger),\r
        'note': 'Sum of actual notebook execution wall time including kernels, checks, reload, failed/excluded attempts. Excludes authoring, package install and publication time.',\r
        'runs': ledger}, ensure_ascii=False, indent=2), encoding='utf-8')\r
    print(json.dumps({'status': record['status'], 'wall_seconds': record['wall_seconds'], 'executed': str(output)}), flush=True)\r
'''

# ===== 원문: .local/restart_v1_final_20261105/support/metrics.py =====
SOURCES['.local/restart_v1_final_20261105/support/metrics.py'] = '''"""Evaluation helpers; no model predictions are treated as observed effects."""
import hashlib
import numpy as np


def evaluate(ids, treatment, target, uplift):
    ids=np.asarray(ids);t=np.asarray(treatment);y=np.asarray(target);u=np.asarray(uplift)
    assert len(ids)==len(t)==len(y)==len(u) and len(set(ids))==len(ids)
    assert np.isfinite(u).all() and np.isin(t,[0,1]).all() and np.isin(y,[0,1]).all()
    k=int(np.floor(.30*len(ids)))
    keys=[hashlib.sha256(('IncrementalValue-tie-v1:'+str(cid)).encode()).hexdigest() for cid in ids]
    order=sorted(range(len(ids)),key=lambda i:(-float(u[i]),keys[i],str(ids[i])))
    selected=np.asarray(order[:k],dtype=int)
    def effect(index):
        tt=t[index];yy=y[index];n1=int((tt==1).sum());n0=int((tt==0).sum())
        if not n1 or not n0:return None,n1,n0
        return float(yy[tt==1].mean()-yy[tt==0].mean()),n1,n0
    tau,n1,n0=effect(selected);overall,_,_=effect(np.arange(len(ids)))
    return {'selected':k,'selected_treated':n1,'selected_control':n0,'uplift_at_30':tau,
            'whole_population_uplift':overall,'selection_gain':tau-overall if tau is not None and overall is not None else None,
            'estimated_additional_buyers':k*tau if tau is not None else None}
'''

# ===== 원문: .local/restart_v1_final_20261105/support/model_objects.py =====
SOURCES['.local/restart_v1_final_20261105/support/model_objects.py'] = '''"""Serialization objects; the same definitions are shown in each training notebook."""
import tensorflow as tf


@tf.keras.utils.register_keras_serializable(package='IncrementalValueComparison')
def factual_bce(y_true, y_pred):
    t = y_true[:, 0]; y = y_true[:, 1]
    observed = (1-t)*y_pred[:, 0]+t*y_pred[:, 1]
    return tf.keras.backend.binary_crossentropy(y, observed)


@tf.keras.utils.register_keras_serializable(package='IncrementalValueComparison')
class LengthMask(tf.keras.layers.Layer):
    def call(self, inputs):
        sequence, lengths = inputs
        return tf.sequence_mask(tf.cast(lengths, tf.int32), maxlen=tf.shape(sequence)[1])
    def compute_output_shape(self, input_shape):
        return input_shape[0][:2]


@tf.keras.utils.register_keras_serializable(package='IncrementalValueComparison')
class ApplyLengthMask(tf.keras.layers.Layer):
    def call(self, inputs):
        sequence, lengths = inputs
        mask = tf.sequence_mask(tf.cast(lengths, tf.int32), maxlen=tf.shape(sequence)[1])
        return tf.where(mask[:, :, None], sequence, tf.zeros_like(sequence))
    def compute_output_shape(self, input_shape):
        return input_shape[0]


@tf.keras.utils.register_keras_serializable(package='IncrementalValueComparison')
class MaskedMean(tf.keras.layers.Layer):
    def call(self, inputs):
        sequence, lengths = inputs
        mask = tf.sequence_mask(tf.cast(lengths, tf.int32), maxlen=tf.shape(sequence)[1])
        clean = tf.where(mask[:, :, None], sequence, tf.zeros_like(sequence))
        return tf.reduce_sum(clean, axis=1)/tf.cast(lengths[:, None], sequence.dtype)
    def compute_output_shape(self, input_shape):
        return (input_shape[0][0], input_shape[0][2])


def load_checkpoint(path):
    objects = {'factual_bce': factual_bce, 'LengthMask': LengthMask,
               'ApplyLengthMask': ApplyLengthMask, 'MaskedMean': MaskedMean}
    objects.update({'IncrementalValueComparison>'+k: v for k, v in list(objects.items())})
    return tf.keras.models.load_model(path, custom_objects=objects)
'''

# ===== 원문: .local/restart_v1_final_20261105/support/protocol.py =====
SOURCES['.local/restart_v1_final_20261105/support/protocol.py'] = '''"""Input/protocol identity only; model and training code remain in notebooks."""
import hashlib
import json
from pathlib import Path
import nbformat


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8*1024**2), b''):
            h.update(block)
    return h.hexdigest()


def input_identity(inputs):
    return {p.name: {'sha256': sha256(p), 'bytes': p.stat().st_size,
                     'mtime_ns': p.stat().st_mtime_ns}
            for p in [inputs/'manifest.json', inputs/'customers.npz', inputs/'sequence.npy']}


def verify_lock(root, inputs):
    lock = json.loads((root/'readiness/input_lock.json').read_text())
    assert lock['status'] == 'passed'
    for name, expected in lock['files'].items():
        path = inputs/name
        assert path.stat().st_size == expected['bytes'], name
        assert path.stat().st_mtime_ns == expected['mtime_ns'], name+' changed; rerun input check'
        if name != 'sequence.npy':
            assert sha256(path) == expected['sha256'], name
    # The large read-only mmap was hashed by 01_input_check. Detect changes by size/mtime here.
    return lock


def protocol_identity(root):
    config = json.loads((root/'comparison_config.json').read_text())
    files = {p.name: sha256(p) for p in (root/'support').glob('*.py')
             if p.name not in ['build_notebooks.py', 'execute_notebook.py']}
    notebooks = {}
    for p in sorted((root/'notebooks').glob('1*_train_*.ipynb')):
        nb = nbformat.read(p, 4)
        source = '\\n'.join(c.source for c in nb.cells if c.cell_type == 'code'
                           and 'run-selector' not in c.metadata.get('tags', []))
        notebooks[p.name] = hashlib.sha256(source.encode()).hexdigest()
    lock = json.loads((root/'readiness/input_lock.json').read_text())
    payload = {'config': config, 'support_sha256': files, 'notebook_code_sha256': notebooks,
               'input_sha256': {k: v['sha256'] for k, v in lock['files'].items()}}
    payload['sha256'] = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
    return payload
'''

# ===== 원문: .local/restart_v1_final_20261105/support/runtime.py =====
SOURCES['.local/restart_v1_final_20261105/support/runtime.py'] = '''"""Bounded batch loading and memory monitoring; model/loss/fit live in notebooks."""
import hashlib
import json
import threading
import time
from pathlib import Path
import numpy as np
import psutil
import tensorflow as tf


class Batches(tf.keras.utils.PyDataset):
    def __init__(self, sequence, static, lengths, labels, indices, model_name, batch_size=64, shuffle=False, seed=42):
        super().__init__(workers=2, use_multiprocessing=False, max_queue_size=2)
        self.sequence = sequence
        self.static = static
        self.lengths = lengths
        self.labels = labels
        self.indices = np.asarray(indices, dtype=np.int64)
        self.order = self.indices.copy()
        self.model_name = model_name
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.seed = seed
        self.epoch = 0
        self._epoch_active = False
        self._set_order()
    def _set_order(self):
        self.order = self.indices.copy()
        if self.shuffle:
            np.random.default_rng(self.seed+self.epoch).shuffle(self.order)
    def __len__(self):
        return (len(self.indices)+self.batch_size-1)//self.batch_size
    def on_epoch_begin(self):
        # Keras starts its enqueuer before this hook. Never mutate order here.
        self._epoch_active = True
    def on_epoch_end(self):
        if self._epoch_active:
            self.epoch += 1
            self._epoch_active = False
            # Keras stops the enqueuer before this hook: safe for next epoch.
            self._set_order()
    def inputs(self, indices):
        if self.model_name == 'mlp':
            return {'customer': self.static[indices]}
        if isinstance(self.sequence, np.memmap):
            # Each worker owns its mapping. Closing it releases resident mappings
            # without touching another prefetch worker or copying the whole file.
            mapping = np.load(self.sequence.filename, mmap_mode='r')
            try:
                values = np.asarray(mapping[indices])
                assert not np.shares_memory(values, mapping)
            finally:
                mapping._mmap.close()
        else:
            values = np.asarray(self.sequence[indices])
        return {'sequence': values,
                'length': self.lengths[indices].astype('int32'), 'customer': self.static[indices]}
    def __getitem__(self, batch):
        take = self.order[batch*self.batch_size:(batch+1)*self.batch_size]
        return self.inputs(take), self.labels[take]


def predict_batches(model, batches):
    # Do not pass the full mmap to TensorFlow. Validation output is only N x 2.
    if not hasattr(model, '_bounded_predict_function'):
        model._bounded_predict_function = tf.function(
            lambda inputs: model(inputs, training=False), reduce_retracing=True)
    predictions = np.empty((len(batches.indices), 2), dtype=np.float32)
    for start in range(0, len(batches.indices), batches.batch_size):
        take = batches.indices[start:start+batches.batch_size]
        predictions[start:start+len(take)] = model._bounded_predict_function(batches.inputs(take)).numpy()
    assert np.isfinite(predictions).all() and ((predictions >= 0) & (predictions <= 1)).all()
    return predictions


def weights_sha256(model):
    h = hashlib.sha256()
    for w in model.get_weights():
        h.update(str(w.shape).encode()); h.update(w.tobytes())
    return h.hexdigest()


class MemoryMonitor:
    """Sample current kernel RSS and system available memory, not GPU/true peak."""
    def __init__(self, interval=.2):
        self.interval = interval; self.samples = []; self.done = threading.Event()
    def start(self):
        self.started = time.perf_counter(); self.process = psutil.Process()
        def sample():
            while not self.done.is_set():
                self.samples.append((time.perf_counter()-self.started, self.process.memory_info().rss,
                                     psutil.virtual_memory().available))
                self.done.wait(self.interval)
        self.thread = threading.Thread(target=sample, daemon=True); self.thread.start()
        return self
    def stop(self):
        self.done.set(); self.thread.join()
        return {'sample_interval_seconds': self.interval, 'samples': len(self.samples),
                'sampled_max_kernel_rss_bytes': max(x[1] for x in self.samples),
                'minimum_available_system_memory_bytes': min(x[2] for x in self.samples),
                'note': 'Sampled RSS includes mmap resident pages, data/framework/kernel. Not guaranteed instantaneous peak. GPU memory not measured.'}


def patience_replay(records, patience):
    best = -np.inf; selected = None; wait = 0; stopped = False
    for row in records:
        if row['uplift_at_30'] > best:
            best = row['uplift_at_30']; selected = row['epoch']; wait = 0
        else:
            wait += 1
        if wait >= patience:
            stopped = True; break
    stop_epoch = row['epoch']
    total = sum(r['epoch_wall_seconds'] for r in records)
    consumed = sum(r['epoch_wall_seconds'] for r in records if r['epoch'] <= stop_epoch)
    return {'patience': patience, 'stop_epoch': stop_epoch, 'stopping_trigger_observed': stopped,
            'selected_epoch': selected, 'uplift_at_30': best, 'consumed_seconds': consumed,
            'saved_seconds_vs_observed': total-consumed,
            'missed_observed_uplift': max(r['uplift_at_30'] for r in records)-best}
'''

# ===== 원문: .local/restart_v1_final_20261105/support/training_budget.py =====
SOURCES['.local/restart_v1_final_20261105/support/training_budget.py'] = '''"""Common persisted six-hour admission gate; does not interrupt active fits."""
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
'''

# ===== 원문: .local/restart_v1_final_20261105/test_support/author_report_notebooks.py =====
SOURCES['.local/restart_v1_final_20261105/test_support/author_report_notebooks.py'] = '''"""Author aggregate-only report/completion notebooks; never execute them."""\r
from pathlib import Path\r
import sys\r
import nbformat as nb\r
ROOT=Path(__file__).resolve().parents[1]\r
def md(x):return nb.v4.new_markdown_cell(x)\r
def code(x):return nb.v4.new_code_cell(x.strip())\r
def save(name,cells):\r
    if len(sys.argv)>1 and name not in sys.argv[1:]:return\r
    b=nb.v4.new_notebook(cells=cells,metadata={'kernelspec':{'display_name':'IncrementalValue comparison','name':'incrementalvalue-comparison','language':'python'},'language_info':{'name':'python','version':'3.12.6'}})\r
    nb.validate(b);nb.write(b,ROOT/'notebooks'/name)\r
\r
base=r\'\'\'\r
from pathlib import Path\r
from datetime import datetime,timezone\r
import sys,json,hashlib,platform,importlib.metadata,ast,re\r
import numpy as np\r
import pandas as pd\r
import nbformat as nf\r
from IPython.display import display\r
ROOT=next(p for p in [Path.cwd(),*Path.cwd().parents] if p.name=='restart_v1_final_20261105')\r
PROJECT=ROOT.parents[1]\r
def read(path,default=None):\r
    p=Path(path)\r
    return json.loads(p.read_text(encoding='utf-8')) if p.is_file() else default\r
def sha(path):\r
    h=hashlib.sha256()\r
    with Path(path).open('rb') as s:\r
        for block in iter(lambda:s.read(8*1024**2),b''):h.update(block)\r
    return h.hexdigest()\r
def write(path,value):Path(path).write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\\n',encoding='utf-8')\r
P=read(ROOT/'protocol.json');DL=read(ROOT/'dl_selection_results.json',{});ML=read(ROOT/'ml_selection_results.json',{})\r
DLREP=read(ROOT/'dl_representative.json',{});MLREP=read(ROOT/'ml_representative.json',{})\r
FREEZE=read(ROOT/'freeze_manifest.json',{})\r
test_pointer=read(ROOT/'final_test_pointer.json',{});test=read(Path(test_pointer['folder'])/'results.json',{}) if test_pointer.get('status')=='passed' else {}\r
boot_pointer=read(ROOT/'bootstrap_pointer.json',{});bootstrap=read(Path(boot_pointer['folder'])/'bootstrap_results.json',{}) if boot_pointer.get('status')=='passed' else {}\r
evaluation_repair=read(ROOT/'evaluation_repairs/metadata.json',{})\r
versions={p:importlib.metadata.version(p) for p in ['numpy','pandas','tensorflow','keras','scikit-learn','psutil','nbformat','nbclient','ipykernel']}\r
print('집계/검사만 실행합니다. 추가 학습·모델 추론·원자료 스캔·전체 학습자료 손실 재평가0.')\r
print('시작/신규학습마감KST:',P['task_start_kst'],P['new_training_deadline_kst'])\r
\'\'\'\r
\r
save('90_final_report.ipynb',[\r
md('# 90. DL 결선·제한 ML·고정 테스트 결과 정리\\n이미 저장된 집계·history·실행 로그만 읽습니다. 새로운 fit·예측·전처리 적합·원자료 감사는 없습니다. 미완료·실패는 그대로 남기고 낮은 정상 점수도 포함합니다.'),\r
code(base),\r
md('## 1. 완료 범위와 비교 가능 여부\\n확인 출력: DL·ML 대표, 최종 테스트/부트스트랩 완료 여부. 두 유효 대표가 없으면 최종 비교를 완료했다고 쓰지 않습니다.'),\r
code(r\'\'\'\r
representatives_valid=DLREP.get('status')=='passed' and MLREP.get('status')=='passed'\r
test_complete=representatives_valid and test.get('status')=='passed'\r
bootstrap_complete=test_complete and bootstrap.get('status')=='passed' and bootstrap.get('valid_replicates')==2000 and bootstrap.get('zero_denominator_replicates')==0\r
limitations=[]\r
if DL.get('new_valid_completed',0)<4:limitations.append('신규 DL 네 조합 중 일부가 기술적 실패/미완료이며, 유효한3시드 구성을 기준으로만 대표를 선정했다.')\r
if ML.get('valid_configurations',0)<4:limitations.append('ML 네 설정 중 일부가 기술적 실패/미완료이며 유효한 설정 안에서만 대표를 선정했다.')\r
if not representatives_valid:limitations.append('유효한 DL·ML 대표가 모두 준비되지 않아 두 대표의 최종 비교를 수행하지 않았다.')\r
elif not test_complete:limitations.append('대표는 있지만 최종 테스트의 필수 무결성/실행 검사가 완료되지 않아 비교 완료로 표시하지 않는다.')\r
elif not bootstrap_complete:limitations.append('최종 점 추정치는 있으나 요청한2000개 유효 paired bootstrap 구간이 완료되지 않았다.')\r
overall='completed' if bootstrap_complete and DL.get('new_valid_completed')==4 and ML.get('valid_configurations')==4 else 'completed_with_limitations'\r
print('현재 완료 상태:',overall,'대표/테스트/2000bootstrap:',representatives_valid,test_complete,bootstrap_complete)\r
for item in limitations:print('미완료/한계:',item)\r
\'\'\'),\r
md('## 2. 실행 시도·명령·환경·비용\\n모델 학습시간 합계와 실제 전체 경과시간, 커널/재로딩을 포함한 노트북 시간을 구분합니다. 과거 재사용 비용은 신규 학습 합계에 넣지 않습니다. 실패 로그 원문은 로컬에 두고 집계에는 실패 유형과 복구 경로만 남깁니다.'),\r
code(r\'\'\'\r
execution=[]\r
for p in sorted((ROOT/'logs').glob('*_execution.json')):\r
    d=read(p);stem=Path(d['source_notebook']).stem\r
    is_dl=bool(re.fullmatch(r'1[0-3]_train_(gru_A|simplernn)_(2026|3407)',stem))\r
    is_ml=bool(re.fullmatch(r'2[0-3]_ml_(lr_C1|lr_C01|hgb_L15|hgb_L31)',stem))\r
    failure=d.get('failure');failure_type=(failure.get('exception_type') or failure.get('type')) if isinstance(failure,dict) else ('see local log' if failure else None)\r
    execution.append({k:v for k,v in d.items() if k!='failure'}|{'failure_type':failure_type,'failure_details_local_only':str(p) if failure else None,'log_sha256':sha(p),'is_DL_training_notebook':is_dl,'is_ML_training_notebook':is_ml,'is_metadata_only_audit':not(is_dl or is_ml)})\r
events=[read(p) for p in sorted((ROOT/'events').glob('*.json'))]\r
admissions=[e for e in events if e.get('status')=='running' and e.get('fit_label') is not None and 'budget' in e]\r
admission_summary=[{k:e.get(k) for k in ['run_id','attempt','at_utc','at_kst','fit_label','budget','protocol_sha256']} for e in admissions]\r
dl_attempts=[e for e in execution if e['is_DL_training_notebook']]\r
ml_attempts=[e for e in execution if e['is_ML_training_notebook']]\r
classifier_fits=[]\r
for p in sorted((ROOT/'runs/ml').glob('*/attempt_*/fit_attempts.json')):\r
    for fit in read(p,[]):classifier_fits.append({'configuration_id':p.parents[1].name,'attempt':p.parent.name,**fit})\r
dl_measurements=[]\r
for p in sorted((ROOT/'runs/dl').glob('*/seed_*/attempt_*/fit_measurements.json')):\r
    d=read(p);dl_measurements.append({'configuration_id':p.parents[2].name,'seed':p.parents[1].name,'attempt':p.parent.name,**d})\r
now=datetime.now(timezone.utc);elapsed=(now-datetime.fromisoformat(P['task_start_utc'])).total_seconds()\r
cost={'elapsed_seconds_to_report':elapsed,'new_DL_fit_seconds_sum_all_attempts':sum(d.get('seconds',0) for d in dl_measurements),\r
      'new_ML_classifier_fit_seconds_sum_all_attempts':sum(d.get('seconds',0) for d in classifier_fits),\r
      'training_notebook_wall_seconds_sum_including_reload':sum(e['wall_seconds'] for e in dl_attempts+ml_attempts),\r
      'all_finished_notebook_wall_seconds_sum':sum(e['wall_seconds'] for e in execution),\r
      'new_DL_notebook_attempts':len(dl_attempts),'new_DL_valid_completions':DL.get('new_valid_completed',0),'audited_DL_reused_results':len(read(ROOT/'reuse_audit.json',{}).get('results',[])),\r
      'ML_uplift_notebook_attempts':len(ml_attempts),'ML_valid_configurations':ML.get('valid_configurations',0),'ML_actual_classifier_fit_attempts':len(classifier_fits),\r
      'ML_authorized_convergence_retries':sum(f.get('fit_label')=='authorized convergence retry' for f in classifier_fits),\r
      'final_evaluation_notebook_attempts':sum(Path(e['source_notebook']).stem in ['45_final_test','46_final_test_repair'] for e in execution),'final_evaluation_successful_notebooks':sum(Path(e['source_notebook']).stem in ['45_final_test','46_final_test_repair'] and e['status']=='passed' for e in execution),\r
      'fit_admission_events':len(admissions),'failed_training_notebooks':sum(e['status']!='passed' for e in dl_attempts+ml_attempts),\r
      'failed_metadata_only_notebooks':sum(e['status']!='passed' for e in execution if e['is_metadata_only_audit']),\r
      'time_note':'Parallel intervals overlap. Fit sum, notebook sum and full elapsed have different scopes. New DL/ML only; reused historic costs excluded.',\r
      'memory_note':'Per-fit kernel RSS and runner+kernel tree sampling are recorded separately; sampled0.2s, shared pages may double count, not true peak/GPU.'}\r
manifest={'status':overall,'scope':P['scope'],'source_commit_read':P['source_commit'],'protocol_sha256':sha(ROOT/'protocol.json'),\r
          'task_start_kst':P['task_start_kst'],'new_training_deadline_kst':P['new_training_deadline_kst'],'environment':versions,'python':platform.python_version(),\r
          'records':execution,'fit_admission_records':admission_summary,'cost':cost,\r
          'source_files_sha256':{str(p.relative_to(ROOT)):sha(p) for folder,pattern in [('support','*.py'),('test_support','*.py'),('notebooks','*.ipynb')] for p in sorted((ROOT/folder).glob(pattern)) if not p.name.startswith('author_')},\r
          'data_and_binary_artifacts_local_only':True,'PPT_work':False}\r
write(ROOT/'execution_manifest.json',manifest);write(ROOT/'cost_summary.json',cost)\r
pd.DataFrame([{k:v for k,v in e.items() if k in ['status','source_notebook','executed_notebook','command_windows','wall_seconds','failure_type','is_DL_training_notebook','is_ML_training_notebook','sampled_max_runner_and_kernel_tree_rss_bytes','minimum_available_system_memory_bytes']} for e in execution]).to_csv(ROOT/'execution_attempts.csv',index=False)\r
display(pd.DataFrame([cost]));print('실제 명령·환경·각 셀 시간은 execution_manifest.json에 저장했습니다.')\r
\'\'\'),\r
md('## 3. 검증 성적표와 고정 대표\\nDL은 네 구성의3시드 평균 선정 이득으로, ML은 네 설정의 고정1회 검증 선정 이득으로 정합니다. 두 반복 방식을 같은 안정성 검증으로 표현하지 않습니다.'),\r
code(r\'\'\'\r
dl_rows=DL.get('scorecard',[]);dl_summary=DL.get('configurations',[]);ml_rows=ML.get('scorecard',[])\r
if dl_summary:display(pd.DataFrame(dl_summary))\r
if dl_rows:display(pd.DataFrame(dl_rows)[['configuration','seed','result_type','selected_effect_pp','selection_gain_pp','best_epoch','stop_epoch','best_train_bce_logged','best_validation_bce_logged','terminal_train_bce_logged','terminal_validation_bce_logged','time_seconds','sampled_kernel_rss_GiB']])\r
if ml_rows:display(pd.DataFrame(ml_rows))\r
print('DL 대표:',DLREP.get('configuration_id'),'실제 최종 파일seed42; 최고시드 선택/앙상블/합산재학습 없음')\r
print('ML 대표:',MLREP.get('configuration_id'),'실제 관측조건별 p0/p1 모델만 학습')\r
\'\'\'),\r
md('## 4. 최종 테스트·부트스트랩 구간과 그림\\n테스트 전체 효과를 다시 계산한 선정 이득을 사용합니다. 주 차이는 DL선정이득−ML선정이득입니다. 미완료 상태이면 수치를 만들지 않습니다.'),\r
code(r\'\'\'\r
if test_complete:display(pd.DataFrame([{k:v for k,v in row.items() if k!='memory'} for row in test['rows']]))\r
if bootstrap_complete:display(pd.DataFrame(bootstrap['intervals']));print(bootstrap['interpretation'])\r
if test_complete:\r
    import matplotlib.pyplot as plt\r
    plt.rcParams['svg.hashsalt']='IncrementalValue-final-report-20261105'\r
    fig,axes=plt.subplots(1,3,figsize=(13,4))\r
    for ax,(key,title) in zip(axes,[('selected_effect_pp','Selected effect (%p)'),('selection_gain_pp','Selection gain (%p)'),('factual_bce','Observed-treatment BCE')]):\r
        vals=[r[key] for r in test['rows']];ax.bar(['DL','ML'],vals,color=['#30679d','#d47b30']);ax.set_title(title);ax.grid(axis='y',alpha=.2)\r
        for i,v in enumerate(vals):ax.annotate(f'{v:.4f}',(i,v),ha='center',va='bottom')\r
    fig.suptitle('Frozen final test: DL seed42 checkpoint vs selected fixed ML T-learner')\r
    fig.tight_layout();fig.savefig(ROOT/'final_test_comparison.svg',metadata={'Date':None});fig.savefig(ROOT/'final_test_comparison.png',dpi=150);plt.show();plt.close(fig)\r
print('고정 정책 평가 표본 구간이며 학습·후보선택·배정편향 전체를 제거하지 않습니다.')\r
\'\'\'),\r
md('## 5. 상세 보고서·최종 요약·인계 데이터 저장\\n확정 결과·미완료·실패·검증 평균과 실제 최종 단일 파일을 구분합니다. 기존 탐색의 MLP Dropout +0.4188%p를 반복 확인된 최종 개선치로 바꾸지 않습니다.'),\r
code(r\'\'\'\r
def table(headers,data):\r
    return '\\n'.join(['|'+'|'.join(headers)+'|','|'+'|'.join('---' for _ in headers)+'|']+['|'+'|'.join(str(x) for x in row)+'|' for row in data])\r
def fmt(value,digits=4):return '미완료' if value is None or pd.isna(value) else f'{value:.{digits}f}'\r
lines=['# Incremental Value 최종 결과','',f'상태: **{overall}**. 작업 시작 `{P["task_start_kst"]}`, 신규 DL·ML 및 모든 재시도 공통 마감 `{P["new_training_deadline_kst"]}`.',\r
       f'원격 기준 `{P["source_commit"]}`. 핵심 코드는 단계별 Notebook에 있고 실제 실행은 executed/, 원문은 notebooks/로 분리한다.','',\r
       '## 문제와 데이터','',\r
       '같은 수의 고객에게 SMS를 보낼 때 추가 구매 효과가 큰 고객을 고르는 프로젝트다. 제공된 target을 쓰며 쿠폰 효과·발송일·결과 관찰기간을 임의로 만들지 않는다. 학습120023명·검증40008명·보관 테스트40008명의 기존 분할과 학습 고객 적합 전처리를 유지했다. 전체 EDA에 테스트가 포함된 이력은 있으나 모델 선택용 테스트 성능은 이번 freeze 전 사용하지 않았다.','',\r
       '## 7종 탐색 → 첫 튜닝 → MLP 반복 확인','',\r
       '기본7종은 seed42 한 번의 비교였다. 전부3회 비교한 것이 아니다. GRU·MLP의 첫2×2 튜닝은 기준2개 감사 재사용+신규6건이었다. GRU A는 단일seed42에서+0.1707%p, MLP B는+0.4188%p였으나 MLP B 새2026/3407 차이는+0.1419/−0.6965%p, 평균−0.2773%p로 개선 방향이 일관되지 않았다. 이번은 추가 튜닝이 아니라 승인한 DL 결선과 제한 ML 및 고정 테스트다.','',\r
       '## DL 결선과 대표 선정','',\r
       '세 시드42·2026·3407의 반올림 전 평균 선정 이득이 가장 높은 구성을 정한다. 완전 동점은 표본std(ddof1)·파라미터·구성ID 순이다. 정상 저점수도 포함하고 기술적 검사 실패/미완료만 제외한다.']\r
if dl_summary:lines+=['',table(['구성','유효시드수','평균효과(%p)','평균선정이득(%p)','선정이득표본std','파라미터'],[[r['configuration'],r['valid_seed_count'],fmt(r.get('mean_selected_effect_pp')),fmt(r.get('mean_selection_gain_pp')),fmt(r.get('sample_std_selection_gain_pp')),r.get('parameters')] for r in dl_summary])]\r
if dl_rows:lines+=['',table(['구성','seed','재사용/신규','효과(%p)','선정이득(%p)','최고/종료','최고 학습/검증BCE','종료 학습/검증BCE','시간분/RSS GiB'],[[r['configuration'],r['seed'],r['result_type'],fmt(r['selected_effect_pp']),fmt(r['selection_gain_pp']),f"{r['best_epoch']}/{r['stop_epoch']}",f"{r['best_train_bce_logged']:.6f}/{r['best_validation_bce_logged']:.6f}",f"{r['terminal_train_bce_logged']:.6f}/{r['terminal_validation_bce_logged']:.6f}",f"{r['time_seconds']/60:.2f}/{r['sampled_kernel_rss_GiB']:.3f}"] for r in dl_rows])]\r
lines+=['',f'DL 작업 대표: **{DLREP.get("configuration_id","미완료")}**. 검증은3시드 평균이며 실제 최종 평가는 사전 고정seed42 최고 파일이다. 통계적 보편 우위나7종 전부3회 수행을 뜻하지 않는다. B 학습 BCE는 Dropout 활성, 검증 BCE는 비활성의 history 기록이며 사후 전체 학습자료 재평가를 하지 않았다.','',\r
        '## 제한 ML 비교','',\r
        'LogisticRegression C1/0.1 및 HistGradientBoosting leaf15/31만 비교했다. 각 설정의 p0/p1은 실제 미발송/발송 학습 고객에서 따로 학습한 T-learner다. 관측하지 않은 반대 조건 정답은 만들지 않았다. DL의3시드 평균과 ML의 고정random_state42 한 번을 구분한다.']\r
if ml_rows:lines+=['',table(['구성','유효','효과(%p)','선정이득(%p)','관측BCE','fit초','RSS GiB','제외사유'],[[r['configuration_id'],r['eligible'],fmt(r.get('selected_effect_pp')),fmt(r.get('selection_gain_pp')),fmt(r.get('factual_validation_bce'),6),fmt(r.get('valid_fit_seconds'),2),fmt(r.get('valid_sampled_kernel_rss_GiB'),3),r.get('exclusion_reason') or '없음'] for r in ml_rows])]\r
lines+=['',f'ML 작업 대표: **{MLREP.get("configuration_id","미완료")}**. 검증 선정 이득 최고, 완전 동점이면 사전 지정 계열/설정 순서로 결정했다.','',\r
        '## 고정 대표 최종 테스트와 불확실성','',\r
        ('freeze_manifest.json에 대표 파일/SHA·전처리·피처/분할·선정/동점·코드·부트스트랩 규칙을 저장했다. 테스트 변환/평가 완료 여부는 다음 상태와 표를 따른다.' if FREEZE.get('status')=='frozen' else '유효한 두 대표와 파일·전처리·분할·코드를 freeze하는 조건이 아직 완료되지 않았다. 최종 비교 완료를 주장하지 않는다.')+' 학습+검증 합산 재학습·전처리 재적합·최고 시드 고르기·앙상블은 없다.']\r
if test_complete:\r
    lines+=['',table(['대표','구성','선정군효과(%p)','테스트전체효과(%p)','선정이득(%p)','관측BCE','추론초'],[[r['policy'],r['configuration_id'],fmt(r['selected_effect_pp']),fmt(r['whole_effect_pp']),fmt(r['selection_gain_pp']),fmt(r['factual_bce'],6),fmt(r['inference_seconds_excluding_loading'],3)] for r in test['rows']]),'',f'주 비교값 DL선정이득−ML선정이득: **{test["primary_difference_pp"]:+.4f}%p**. 테스트 자체의 전체 효과를 재계산했고 검증 기준을 가져오지 않았다.']\r
else:lines+=['','**최종 DL·ML 비교를 완료하지 않았다.** 아래 미완료 원인과 복구 지점을 따른다.']\r
if evaluation_repair.get('status')=='passed':\r
    lines+=['','### 고정 최종 평가의 기술 복구','',\r
            '45 attempt001은 원래 MLP seed42 파일의 compile 손실 등록명 IncrementalValue>factual_bce를 현재 모듈에서 찾지 못해 모델 로딩에서 실패했다. 테스트 예측·점수를 계산하기 전이었고 실패 원문·실행을 보존했다. 원래 freeze와 고정 코드24개·모델 가중치·seed·피처·전처리·선정비율·동점 정책은 변경하지 않았다.',\r
            f'새46_final_test_repair의 attempt002에서 기존 관측조건 BCE 함수에 과거 등록명 별칭만 추가했다. 먼저 저장된 전체 검증40008명 예측과 비교한 최대오차는{evaluation_repair["full_validation_max_abs_error"]}였고 training=False·가중치 불변을 확인한 뒤 같은 테스트 평가를 수행했다. 추가 학습0, 성능에 따른 재선정0이다. 첫 성공 테스트 예측은 이 복구 실행이다.',\r
            f'복구 source SHA `{evaluation_repair["repair_source_sha256"]}`, 변경 없는 freeze SHA `{evaluation_repair["freeze_sha256"]}`. 자세한 근거는 evaluation_repairs/metadata.json과실제46실행로그다.']\r
if bootstrap_complete:\r
    lines+=['',table(['95% percentile 지표','점추정(%p)','하한','상한'],[[r['metric'],fmt(r['point_pp']),fmt(r['lower_95_pp']),fmt(r['upper_95_pp'])] for r in bootstrap['intervals']]),'',f'고객 paired2000회·seed20261105·95% percentile. 같은 재표집 인덱스에서 각 정책의 상위30%와 전체 효과를 다시 계산했다. 고객 중복을 허용하고 원래 고객 SHA 동점 순서를 보존했다. {bootstrap["interpretation"]}']\r
lines+=['','고정 정책의 평가 고객 표본 불확실성이다. 학습·후보선택·배정편향 전체를 제거한 구간이 아니며 인과 해석에는 발송 배정의 비교가능성·미측정 교란 부재·일관성 등 가정이 필요하다. 개인의 실제 반대 상황이나 실제 매출 증가를 검증한 것이 아니다. 무작위 기준은 전체 고객 효과로 계산한 기대 기준이다.','',\r
        '## 비용·시도·실패·실행 범위','',\r
        f'신규 DL 노트북 시도{cost["new_DL_notebook_attempts"]}·유효{cost["new_DL_valid_completions"]}, 감사 재사용{cost["audited_DL_reused_results"]}건. ML uplift 노트북 시도{cost["ML_uplift_notebook_attempts"]}·유효설정{cost["ML_valid_configurations"]}, 실제 분류모델 fit{cost["ML_actual_classifier_fit_attempts"]}건(허용 수렴 재시도{cost["ML_authorized_convergence_retries"]}). 학습 노트북 실패{cost["failed_training_notebooks"]}, 별도 메타데이터 감사/결과 노트북 실패{cost["failed_metadata_only_notebooks"]}건을 구분한다.',\r
        f'신규 DL fit합계{cost["new_DL_fit_seconds_sum_all_attempts"]/60:.2f}분, ML fit합계{cost["new_ML_classifier_fit_seconds_sum_all_attempts"]/60:.2f}분, 학습 노트북(재로딩 포함)합계{cost["training_notebook_wall_seconds_sum_including_reload"]/60:.2f}분, 보고서 시점 실제 경과{elapsed/60:.2f}분이다. 병렬 시간은 겹치며 각 값의 범위가 다르다. 메모리는0.2초 RSS 샘플링이며 순간최대/GPU 메모리가 아니다.',\r
        '모든 신규 fit과 재시도는 동일 시작시각 기준6시간 admission gate를 사용한다. 마감 후 새 학습을 시작하지 않으며 정상 진행 학습은 정해진 종료를 따른다. 실패·경고 원문은 로컬 로그에 보존하고 집계에는 원인/복구 위치만 기록한다.','',\r
        '## 미완료·복구 지점','']\r
lines+=['- '+x for x in limitations] if limitations else ['요청한 비교 범위의 필수 단계가 완료됐다. 추가 모델·튜닝·시드·PPT는 실행하지 않는다.']\r
for e in DL.get('technical_exclusions_or_incomplete',[]):lines.append('- DL 기술/미완료: '+str(e.get('configuration'))+'/'+str(e.get('seed'))+'; '+e.get('reason','')+'; 복구 '+e.get('recovery_folder',''))\r
for e in ML.get('excluded_configurations',[]):lines.append('- ML 기술/미완료: '+str(e.get('configuration_id'))+'; '+e.get('reason','')+'; 상세 ml_selection_results.json')\r
lines+=['','## 산출물과 로컬 보존','',f'실행 루트: `{ROOT}`. 노트북 `{ROOT/"notebooks"}`, 실제 실행 `{ROOT/"executed"}`, 전체 로그 `{ROOT/"logs"}`.',\r
        f'개발 입력 `{(ROOT/P["inputs"]).resolve()}`. 원본 고객·입력 배열·모델 바이너리·고객별 예측은 로컬만 보존한다. GitHub에는 코드/노트북/설정/SVG/집계/검사만 게시한다.',\r
        '실제 명령·환경/버전/소스SHA·각 셀 시간은 execution_manifest.json, 전체 비용은 cost_summary.json, 기술적 제외 근거는 dl_selection_results.json과ml_selection_results.json이다.']\r
if representatives_valid:lines+=['',f'DL 모델 `{DLREP["checkpoint_path"]}`.',f'ML p0 `{MLREP["model_paths"]["p0"]}`, p1 `{MLREP["model_paths"]["p1"]}`.']\r
if test_complete:lines+=['',f'테스트 예측 `{test["prediction_path"]}`. 테스트 집계·구간 `{test_pointer["folder"]}`.']\r
lines+=['','![DL 학습곡선](dl_learning_curves.svg)','','![ML 비교](ml_comparison.svg)']\r
if test_complete:lines+=['','![고정 최종 테스트](final_test_comparison.svg)']\r
if bootstrap_complete:lines+=['',f'![paired bootstrap]({Path(boot_pointer["folder"]).relative_to(ROOT).as_posix()}/bootstrap_difference.svg)']\r
body='\\n'.join(lines)+'\\n'\r
(ROOT/'RESULTS.md').write_text(body,encoding='utf-8');(ROOT/'FINAL_RESULTS.md').write_text(body,encoding='utf-8')\r
handoff={'status':overall,'representatives_valid':representatives_valid,'test_complete':test_complete,'bootstrap_complete':bootstrap_complete,\r
         'limitations':limitations,'evaluation_repair':evaluation_repair,'dl_representative':DLREP,'ml_representative':MLREP,'test':test,'bootstrap':bootstrap,'cost':cost,\r
         'local_root':str(ROOT),'reports':[str(ROOT/'RESULTS.md'),str(ROOT/'FINAL_RESULTS.md')],'source_commit':P['source_commit'],\r
         'publication_status':'not asserted here; root must append verified remote proof or exact blocker','PPT_excluded':True}\r
write(ROOT/'HANDOFF_DATA.json',handoff)\r
assert 'tensorflow' not in sys.modules\r
print('로컬 결과/인계데이터 저장:',overall,'원격 게시 완료 여부는 별도 검증 후 기록합니다.')\r
\'\'\')])\r
\r
save('95_completion_checks.ipynb',[\r
md('# 95. 최종 범위·기술 검증·개인정보 출력 검사\\n저장 기록만 검사합니다. 신규 학습·추론·원자료 감사·사후 전체 학습자료 손실 계산은 없습니다. 미완료를 성공으로 꾸미지 않고 기술적으로 유효한 낮은 점수는 포함합니다.'),\r
code(base),\r
md('## 1. 공통6시간 예산과 모든 실제 fit/재시도\\nadmission 사건의 실제시각·단조시각 경과·허용 판정·공통 deadline을 확인합니다. 정상 진행 학습의 종료가 마감 이후인 것은 허용하며 새 시작만 제한합니다.'),\r
code(r\'\'\'\r
assert P['training_budget_seconds']==21600\r
start=datetime.fromisoformat(P['task_start_utc']);deadline=datetime.fromisoformat(P['new_training_deadline_utc'])\r
assert (deadline-start).total_seconds()==21600\r
assert P['bootstrap']['replicates']==2000 and P['bootstrap']['seed']==20261105 and P['bootstrap']['confidence']==.95 and P['bootstrap']['interval']=='percentile'\r
assert P['bootstrap']['primary_contrast']=='DL selection_gain minus ML selection_gain'\r
events=[read(p) for p in sorted((ROOT/'events').glob('*.json'))]\r
admissions=[e for e in events if e.get('status')=='running' and e.get('fit_label') is not None and 'budget' in e]\r
for event in admissions:\r
    b=event['budget'];at=datetime.fromisoformat(event['at_utc']);checked=datetime.fromisoformat(b['checked_utc'])\r
    assert at<deadline and checked<deadline and b['allowed'] is True\r
    assert b['elapsed_seconds']<21600 and b['remaining_seconds']>0\r
    assert b['deadline_utc']==P['new_training_deadline_utc'] and b['deadline_kst']==P['new_training_deadline_kst']\r
    assert event['protocol_sha256']==sha(ROOT/'protocol.json')\r
all_logs=[(p,read(p)) for p in sorted((ROOT/'logs').glob('*_execution.json'))]\r
print('PASS: 공통6시간 시작/마감 및 fit admission',len(admissions),'건. 마감 후 정상 학습 종료는 위반으로 보지 않습니다.')\r
\'\'\'),\r
md('## 2. DL 네 신규 조합·8개 재사용·낮은 점수 포함\\n새 학습의 시드/구성/설정·최고 저장·관측 손실·순서/패딩·재로딩을 확인합니다. 결선3시드 미완료 구성은 이유를 기록한 뒤 제외할 수 있지만 정상 점수의 크기로 제외하지 않습니다.'),\r
code(r\'\'\'\r
reuse=read(ROOT/'reuse_audit.json',{})\r
expected_reuse={(c,s) for c in ['mlp_baseline','mlp_B'] for s in [42,2026,3407]}|{('gru_A',42),('simple_rnn',42)}\r
assert reuse.get('status')=='passed' and {(r['configuration'],r['seed']) for r in reuse['results']}==expected_reuse\r
assert len(reuse['results'])==8\r
allowed={(c,s) for c in ['gru_A','simple_rnn'] for s in [2026,3407]}\r
valid_dl=[];dl_attempts=[]\r
for p in sorted((ROOT/'runs/dl').glob('*/seed_*/attempt_*/summary.json')):\r
    s=read(p);combo=(s.get('configuration'),s.get('seed'))\r
    # Audit exactly the authoritative valid attempt, never another preserved failed attempt of the same seed/configuration.\r
    selected=next((r for r in DL.get('scorecard',[]) if r['configuration']==combo[0] and r['seed']==combo[1] and r['result_type']=='new_DL_finalist' and Path(r['source_folder']).resolve()==p.parent.resolve()),None)\r
    if selected is None:continue\r
    assert combo in allowed\r
    assert s['batch_size']==64 and s['max_epochs']==50 and s['patience']==5 and s['min_delta']==0 and s['learning_rate']==.001\r
    assert s['initial_optimizer_iterations']==0 and s['warm_started'] is False and s['final_test_customers']==0\r
    h=read(p.parent/'history.json');fresh=read(p.parent/'fresh_reload_verification.json',{})\r
    assert fresh['status']=='passed' and fresh['max_abs_prediction_error']<=1e-6 and fresh['selected']==12002\r
    assert all(r['selected']==12002 and r.get('train_order_matches_original_rule') is True for r in h)\r
    best=min(range(len(h)),key=lambda i:(-h[i]['uplift_at_30'],i))+1;assert best==s['best_epoch']\r
    for name in ['padding_error_before','padding_error_after','padding_error_reloaded']:assert s[name]<=1e-5\r
    assert fresh['padding_error']<=1e-5\r
    running_best=-np.inf;wait=0;first_stop=None\r
    for epoch in h:\r
        if epoch['uplift_at_30']>running_best:running_best=epoch['uplift_at_30'];wait=0\r
        else:wait+=1\r
        if wait>=5:first_stop=epoch['epoch'];break\r
    assert first_stop==len(h) or(first_stop is None and len(h)==50)\r
    import zipfile,io,h5py\r
    with zipfile.ZipFile(p.parent/'best.keras') as archive:\r
        layers=json.loads(archive.read('config.json'))['config']['layers']\r
        configs={x['config']['name']:x['config'] for x in layers}\r
        assert configs['shared_representation']['units']==32\r
        assert all(configs[name+'_hidden']['units']==16 for name in ['p0','p1'])\r
        assert not any(x['class_name']=='Dropout' for x in layers)\r
        encoder='history_gru' if combo[0]=='gru_A' else 'history_simplernn'\r
        if encoder not in configs:encoder=next(x['config']['name'] for x in layers if x['class_name']=='SimpleRNN')\r
        assert configs[encoder]['units']==(16 if combo[0]=='gru_A' else 32)\r
        assert configs[encoder]['dropout']==0 and configs[encoder]['recurrent_dropout']==0\r
        with h5py.File(io.BytesIO(archive.read('model.weights.h5')),'r') as weights:\r
            assert int(weights['optimizer']['vars']['0'][()])==1876*best\r
    assert all(x['observed_gradient_nonzero'] and x['opposite_direct_gradient_zero'] for x in s['factual_branch_checks'])\r
    assert sha(p.parent/'best.keras')==selected['checkpoint_sha256']\r
    assert selected['status']=='valid';valid_dl.append(combo)\r
assert len(valid_dl)==len(set(valid_dl))<=4\r
for configuration,seed in allowed:\r
    stem=('10_train_gru_A_2026' if(configuration,seed)==('gru_A',2026) else '11_train_gru_A_3407' if configuration=='gru_A' else f'{12 if seed==2026 else 13}_train_simplernn_{seed}')\r
    logs=[l for p,l in all_logs if Path(l['source_notebook']).stem==stem]\r
    assert len(logs)<=3,'Initial attempt plus maximum two technical retries only'\r
    dl_attempts.extend(logs)\r
    for l in logs:\r
        if l['status']=='passed':assert len(l['cells'])==14 and all(not c.get('error') for c in l['cells'])\r
        assert l['source_sha256']==l['source_sha256_at_end']\r
if DL:\r
    assert DL['normal_low_scores_excluded'] is False\r
    assert DL['new_valid_completed']==len(valid_dl)\r
    for row in DL.get('scorecard',[]):assert row['status']=='valid'\r
    elig=[r for r in DL.get('configurations',[]) if r['eligible_three_seeds']]\r
    for group in elig:\r
        values=[r for r in DL['scorecard'] if r['configuration']==group['configuration']]\r
        assert sorted(r['seed'] for r in values)==[42,2026,3407]\r
        gains=np.asarray([r['selection_gain'] for r in values],dtype=float)\r
        assert np.isclose(gains.mean(),group['mean_selection_gain'],atol=1e-15,rtol=0)\r
        assert np.isclose(gains.std(ddof=1),group['sample_std_selection_gain'],atol=1e-15,rtol=0)\r
    expected_winner=sorted(elig,key=lambda r:(-r['mean_selection_gain'],r['sample_std_selection_gain'],r['parameters'],r['configuration']))\r
    if expected_winner:assert DLREP['configuration_id']==expected_winner[0]['configuration'] and DLREP['seed']==42 and DLREP['no_ensemble'] and DLREP['no_train_plus_validation_refit']\r
print('PASS: DL 제한 조합·8개 감사재사용·유효 신규',len(valid_dl),'건; 낮은 정상 점수 제외 없음')\r
\'\'\'),\r
md('## 3. ML 네 설정·실제 관측 집단·설정/수렴 재시도\\n조건별 모델8개가 기본이며 실제 시도 수와 수렴/기술 재시도를 분리합니다. 기술 검사를 통과한 모든 설정이 대표 선정에 남아 있어야 합니다.'),\r
code(r\'\'\'\r
allowed_ml=['lr_C1','lr_C01','hgb_L15','hgb_L31'];classifier_count=0;valid_ml=[]\r
if ML:\r
    assert ML['no_low_score_exclusions'] is True\r
    assert [r['configuration_id'] for r in ML['scorecard']]==allowed_ml\r
for cid in allowed_ml:\r
    folders=list((ROOT/'runs/ml'/cid).glob('attempt_*'));assert len(folders)<=3\r
    for folder in folders:\r
        fits=read(folder/'fit_attempts.json',[]);classifier_count+=len(fits)\r
        for condition in [0,1]:\r
            local=[r for r in fits if r['condition']==condition]\r
            assert len(local)<=2\r
            if local:\r
                assert local[0]['fit_label']=='initial'\r
                assert local[0]['max_iter']==(1000 if cid.startswith('lr') else 200)\r
            if len(local)==2:\r
                assert cid.startswith('lr') and local[0]['status']=='convergence_warning'\r
                assert local[1]['fit_label']=='authorized convergence retry' and local[1]['max_iter']==3000\r
        s=read(folder/'summary.json',{});checks=read(folder/'technical_checks.json',{});reload=read(folder/'fresh_reload_verification.json',{})\r
        if s.get('status')!='passed':continue\r
        selected=next((r for r in ML.get('scorecard',[]) if r['configuration_id']==cid and r['eligible'] and r['selected_attempt']==folder.name),None)\r
        if selected is None:continue\r
        stem={'lr_C1':'20_ml_lr_C1','lr_C01':'21_ml_lr_C01','hgb_L15':'22_ml_hgb_L15','hgb_L31':'23_ml_hgb_L31'}[cid]\r
        matching_logs=[l for lp,l in all_logs if Path(l['source_notebook']).stem==stem and Path(l['executed_notebook']).name==stem+'.'+folder.name+'.ipynb' and l['status']=='passed']\r
        assert len(matching_logs)==1 and len(matching_logs[0]['cells'])==10\r
        assert all(not c.get('error') for c in matching_logs[0]['cells'])\r
        assert s['configuration_id']==cid and s['seed']==42 and s['input_features']==91 and s['final_test_customers']==0\r
        assert checks['observed_condition_only_training'] and checks['no_counterfactual_labels_created'] and checks['no_preprocessing_refit_or_new_features']\r
        assert checks['global_selected']==12002 and checks['technical_validity_not_score_threshold']\r
        assert s['validity']['eligible'] is True and s['validity']['excluded'] is False\r
        assert set(s['head_measurements'])=={'0','1'} and sum(h['training_customers'] for h in s['head_measurements'].values())==120023\r
        assert reload['status']=='passed' and reload['max_abs_prediction_error']<=1e-12 and reload['no_fit_called'] is True\r
        for head,a in s['model_artifacts'].items():\r
            assert head in ['p0','p1'] and sha(a['path'])==a['sha256']\r
            params=a['parameters'];assert params['random_state']==42 and params['class_weight'] is None and params['warm_start'] is False\r
            if cid.startswith('lr'):\r
                assert params['C']==(1. if cid=='lr_C1' else .1) and params['solver']=='lbfgs' and params['l1_ratio']==0\r
                assert params['tol']==1e-4 and params['max_iter'] in [1000,3000]\r
                if params['max_iter']==3000:assert any(f['condition']==int(head[-1]) and f['fit_label']=='authorized convergence retry' for f in fits)\r
            else:\r
                assert params['max_leaf_nodes']==(15 if cid=='hgb_L15' else 31)\r
                for name,expected in {'loss':'log_loss','learning_rate':.05,'max_iter':200,'min_samples_leaf':50,'l2_regularization':1.,'max_features':1.,'categorical_features':None,'early_stopping':False}.items():assert params[name]==expected\r
                assert a['n_iter']==200\r
        valid_ml.append(cid)\r
        assert any(r['configuration_id']==cid and r['eligible'] for r in ML.get('scorecard',[]))\r
assert len(valid_ml)==len(set(valid_ml))<=4\r
if ML:\r
    assert ML['actual_classifier_fit_attempts']==classifier_count\r
    eligible=[r for r in ML['scorecard'] if r['eligible']]\r
    if eligible:assert MLREP['configuration_id']==sorted(eligible,key=lambda r:(-r['selection_gain_pp'],r['tie_order']))[0]['configuration_id']\r
assert len(admissions)>=len(valid_dl)+classifier_count\r
if classifier_count:\r
    assert DLREP.get('status')=='passed'\r
    selected_time=datetime.fromisoformat(DLREP['selected_utc'])\r
    for event in admissions:\r
        if str(event['fit_label']).startswith('p'):assert datetime.fromisoformat(event['at_utc'])>=selected_time\r
print('PASS: ML 유효설정',len(valid_ml),'실제 분류모델 fit',classifier_count,'건; 관측조건/설정/저장 재로딩 확인')\r
\'\'\'),\r
md('## 4. freeze 선행·테스트·부트스트랩\\n모델·전처리·분할·코드·seed/구간/주차이가 평가 전에 고정됐는지 확인합니다. 대표가 없거나 필수 검사가 실패했다면 비교 미수행으로 남깁니다.'),\r
code(r\'\'\'\r
both=DLREP.get('status')=='passed' and MLREP.get('status')=='passed'\r
comparison_performed=test.get('status')=='passed'\r
assert not comparison_performed or both\r
test_checks={'both_valid_representatives':both,'final_comparison_performed':comparison_performed,'bootstrap_complete':False}\r
if comparison_performed:\r
    assert FREEZE['status']=='frozen' and FREEZE['dl']['seed']==42\r
    assert FREEZE['bootstrap']['seed']==20261105 and FREEZE['bootstrap']['replicates']==2000 and FREEZE['bootstrap']['confidence']==.95 and FREEZE['bootstrap']['interval']=='percentile'\r
    assert FREEZE['bootstrap']['primary_contrast']=='DL selection_gain minus ML selection_gain'\r
    assert FREEZE['test_inputs_prepared_before_freeze'] is False and FREEZE['test_evaluated_before_freeze'] is False\r
    freeze_sha=sha(ROOT/'freeze_manifest.json');assert test['freeze_sha256']==freeze_sha\r
    assert freeze_sha==(ROOT/'freeze_manifest.sha256').read_text(encoding='ascii').strip()\r
    assert sha(ROOT/'protocol.json')==FREEZE['protocol_sha256']\r
    for name,expected in FREEZE['representative_evidence'].items():assert sha(ROOT/name)==expected\r
    frozen_at=datetime.fromisoformat(FREEZE['frozen_at_utc'])\r
    assert all(datetime.fromisoformat(e['at_utc'])<=frozen_at for e in admissions)\r
    for relative,expected in FREEZE['code_version']['files_sha256'].items():assert sha(ROOT/relative)==expected\r
    assert sha(FREEZE['dl']['checkpoint_path'])==FREEZE['dl']['checkpoint_sha256']\r
    for head in ['p0','p1']:assert sha(FREEZE['ml']['model_paths'][head])==FREEZE['ml']['model_sha256'][head]\r
    successful_source=Path(test.get('source_notebook',ROOT/'notebooks/45_final_test.ipynb'))\r
    assert successful_source.stem in ['45_final_test','46_final_test_repair']\r
    if test.get('source_sha256'):assert sha(successful_source)==test['source_sha256']\r
    actual_attempt=str(test.get('attempt','001'))\r
    matching_evaluation_logs=[l for lp,l in all_logs if Path(l['source_notebook']).resolve()==successful_source.resolve() and Path(l['executed_notebook']).name==successful_source.stem+'.attempt_'+actual_attempt+'.ipynb' and l['status']=='passed']\r
    assert len(matching_evaluation_logs)==1 and len(matching_evaluation_logs[0]['cells'])==6\r
    if successful_source.stem=='46_final_test_repair':\r
        assert actual_attempt=='002' and evaluation_repair['status']=='passed'\r
        assert sha(test['repair_metadata_path'])==test['repair_metadata_sha256']\r
        assert sha(successful_source)==evaluation_repair['repair_source_sha256']\r
        assert evaluation_repair['freeze_sha256']==freeze_sha and evaluation_repair['original_frozen_code_files_unchanged'] is True\r
        assert evaluation_repair['legacy_registered_name']=='IncrementalValue>factual_bce'\r
        assert evaluation_repair['full_validation_max_abs_error']<=1e-6 and test['validation_reload_max_abs_error_before_test']<=1e-6\r
        assert evaluation_repair['new_fit_calls']==0 and evaluation_repair['no_model_weight_or_feature_or_seed_or_selection_policy_change'] is True\r
        assert evaluation_repair['first_failure_before_any_test_prediction_or_score'] is True\r
        assert evaluation_repair['frozen_DL_checkpoint_sha256']==FREEZE['dl']['checkpoint_sha256']\r
        failed=read(evaluation_repair['failed_original_execution_log'])\r
        assert failed['status']=='failed' and failed['cells'][-1]['index']==5 and failed['cells'][-1]['error'] is True\r
        assert not (ROOT/'final_evaluation/attempt_001/final_predictions.npz').exists()\r
        assert not (ROOT/'final_evaluation/attempt_001/results.json').exists()\r
        test_checks['technical_evaluation_repair']='legacy compile-loss alias only; original freeze24files preserved; cached validation agreement before first test prediction'\r
        test_checks['successful_evaluation_source']=successful_source.name\r
    assert test['test_customers']==40008 and test['selected_customers']==12002\r
    assert all(r['selected']==12002 for r in test['rows']) and len(test['rows'])==2\r
    assert all(np.isclose(r['selection_gain'],r['uplift_at_30']-r['whole_population_uplift'],atol=1e-12,rtol=0) for r in test['rows'])\r
    assert np.isclose(test['primary_difference'],test['rows'][0]['selection_gain']-test['rows'][1]['selection_gain'],atol=1e-12,rtol=0)\r
    assert FREEZE['evaluation']['overall_effect_source']=='actual fixed test cohort, recomputed on test'\r
    assert test['no_training_or_model_reselection'] and sha(test['prediction_path'])==test['prediction_sha256']\r
    assert datetime.fromisoformat(test['completed_kst'])>=datetime.fromisoformat(FREEZE['frozen_at_kst'])\r
    input_pointer=read(ROOT/'test_input_pointer.json');input_meta=read(Path(input_pointer['folder'])/'manifest.json')\r
    assert input_pointer['freeze_sha256']==freeze_sha and input_meta['test_customers']==40008 and input_meta['preprocessing_refit'] is False\r
    assert input_meta['development_customers_included']==0 and input_meta['preprocessing_fit_calls']==0\r
    assert input_meta['reference_comparison_max_abs_error']<=1e-6\r
    assert input_meta['raw_rows_scanned']==45786568\r
    if bootstrap.get('status')=='passed':\r
        assert bootstrap['freeze_sha256']==freeze_sha and bootstrap['bootstrap_seed']==20261105 and bootstrap['replicates_requested']==2000\r
        assert bootstrap['confidence']==.95 and bootstrap['interval']=='percentile' and bootstrap['primary_contrast']=='DL selection_gain minus ML selection_gain'\r
        assert bootstrap['valid_replicates']+bootstrap['zero_denominator_replicates']==2000\r
        assert bootstrap['no_new_training_or_model_selection'] is True\r
        sample=pd.read_csv(Path(boot_pointer['folder'])/'bootstrap_aggregate_samples.csv')\r
        assert len(sample)==bootstrap['valid_replicates']\r
        np.testing.assert_allclose(sample.DL_gain_minus_ML_gain,sample.DL_selection_gain-sample.ML_selection_gain,atol=1e-12,rtol=0)\r
        np.testing.assert_allclose(sample.DL_whole_effect,sample.ML_whole_effect,atol=1e-12,rtol=0)\r
        for row in bootstrap['intervals']:\r
            lo,hi=np.percentile(sample[row['metric']],[2.5,97.5])*100\r
            assert np.isclose(lo,row['lower_95_pp'],atol=1e-10) and np.isclose(hi,row['upper_95_pp'],atol=1e-10)\r
        test_checks['bootstrap_complete']=bootstrap['valid_replicates']==2000 and bootstrap['zero_denominator_replicates']==0\r
print('freeze·고정 테스트·paired bootstrap 검사:',test_checks)\r
\'\'\'),\r
md('## 5. 실제 실행 셀·출력 개인정보·허용 코드 검사\\n완료/실패 노트북 출력에는 고객ID·원본 고객 행·대용량 배열이 없어야 합니다. 무제한 배열 출력은 실제 AST 호출을 검사하며 검사 자신의 문자열을 오탐하지 않습니다. 고객ID는 메모리에서 대조하고 출력하지 않습니다.'),\r
code(r\'\'\'\r
INPUTS=(ROOT/P['inputs']).resolve()\r
with np.load(INPUTS/'customers.npz',allow_pickle=False) as d:customer_ids=set(map(str,d['client_id']))\r
input_pointer=read(ROOT/'test_input_pointer.json',{})\r
if input_pointer.get('status')=='passed':\r
    assert FREEZE.get('status')=='frozen'\r
    with np.load(Path(input_pointer['folder'])/'customers.npz',allow_pickle=False) as d:customer_ids.update(map(str,d['client_id']))\r
privacy=[]\r
for path in sorted((ROOT/'executed').glob('*.ipynb')):\r
    book=nf.read(path,4);nf.validate(book);texts=[]\r
    for cell in book.cells:\r
        if cell.cell_type!='code':continue\r
        for node in ast.walk(ast.parse(cell.source)):\r
            if isinstance(node,ast.Call) and isinstance(node.func,ast.Attribute) and node.func.attr=='set_printoptions':\r
                assert not any(k.arg=='threshold' and isinstance(k.value,ast.Attribute) and k.value.attr=='inf' for k in node.keywords)\r
        for out in cell.outputs:\r
            if out.output_type=='stream':texts.append(out.get('text',''))\r
            elif out.output_type in ['display_data','execute_result']:\r
                texts.extend(v if isinstance(v,str) else json.dumps(v) for k,v in out.get('data',{}).items() if k in ['text/plain','text/html','application/json'])\r
            elif out.output_type=='error':texts.extend(out.get('traceback',[]))\r
    text='\\n'.join(texts);tokens=set(re.findall(r'(?<![0-9a-f])[0-9a-f]{10}(?![0-9a-f])',text))\r
    assert not tokens.intersection(customer_ids),'Customer identifiers found in notebook output: '+path.name\r
    assert not re.search(r'array\\(\\[\\[|client_id\\s+p0\\s+p1',text),'Raw-row/array output pattern: '+path.name\r
    privacy.append({'notebook':path.name,'status':'passed','exact_customer_identifier_matches':0,'raw_row_or_large_array_pattern_matches':0})\r
for path,log in all_logs:\r
    if log['status']!='passed':continue\r
    source=Path(log['source_notebook']);executed=nf.read(log['executed_notebook'],4)\r
    code_cells=[c for c in executed.cells if c.cell_type=='code']\r
    assert all(c.execution_count is not None and not any(o.output_type=='error' for o in c.outputs) for c in code_cells)\r
    assert len(code_cells)==len(log['cells']) and all(not c.get('error') for c in log['cells'])\r
    assert log['source_sha256']==log['source_sha256_at_end']\r
    # Older failed checker attempts may have a superseded source hash; successful final attempts must match current source.\r
    later_success=[l for p,l in all_logs if l['source_notebook']==log['source_notebook'] and l['status']=='passed']\r
    if log is later_success[-1]:assert sha(source)==log['source_sha256']\r
print('PASS: 실제 완료 셀·노트북 출력privacy·무제한 실제출력 호출 검사',len(privacy),'노트북')\r
\'\'\'),\r
md('## 6. 완료 판정과 인계\\n요청 단계가 일부 기술적으로 미완료이면 completed_with_limitations로 기록합니다. 두 유효 대표가 없으면 최종 비교를 수행하지 않았음을 명시합니다. 추가 학습·PPT를 시작하지 않습니다.'),\r
code(r\'\'\'\r
scope_complete=len(valid_dl)==4 and len(valid_ml)==4 and comparison_performed and test_checks['bootstrap_complete']\r
status='passed' if scope_complete else 'completed_with_limitations'\r
checks={'status':status,'scope':'authorized DL finalist, limited ML, frozen final test and handoff','source_commit_read':P['source_commit'],\r
        'task_start_kst':P['task_start_kst'],'common_new_fit_deadline_kst':P['new_training_deadline_kst'],'common_six_hour_budget_seconds':21600,\r
        'all_admissions_before_common_deadline':True,'fit_admission_count':len(admissions),\r
        'new_DL_valid_completions':len(valid_dl),'DL_allowed_combinations':[list(x) for x in sorted(allowed)],'DL_audited_reused_results':8,\r
        'ML_valid_configurations':valid_ml,'ML_actual_classifier_fit_attempts':classifier_count,'normal_low_scores_excluded':False,\r
        'technical_or_incomplete_DL_exclusions':DL.get('technical_exclusions_or_incomplete',[]),'technical_or_incomplete_ML_exclusions':ML.get('excluded_configurations',[]),\r
        'final_test_checks':test_checks,'final_test_comparison_completed':comparison_performed,'final_comparison_blocked_reason':None if comparison_performed else ('Both valid representatives were not available' if not both else 'Final test technical gates/execution incomplete; inspect preserved pointer/logs'),'no_final_comparison_without_both_valid_representatives':True,\r
        'required_bootstrap_seed':20261105,'required_interval':'95% percentile','required_primary_contrast':'DL selection_gain minus ML selection_gain',\r
        'output_privacy_checks':privacy,'no_training_or_prediction_in_this_notebook':True,'no_tensorflow_imported':'tensorflow' not in sys.modules,\r
        'no_large_raw_reaudit_or_training_BCE_recomputation':True,'PPT_excluded':True,\r
        'metadata_failed_attempts':[{'source':Path(l['source_notebook']).name,'executed':Path(l['executed_notebook']).name,'status':l['status'],'local_log':str(p)} for p,l in all_logs if l['status']!='passed' and not re.match(r'(1[0-3]_train_|2[0-3]_ml_)',Path(l['source_notebook']).stem)],\r
        'result_files_sha256':{name:sha(ROOT/name) for name in ['RESULTS.md','FINAL_RESULTS.md','HANDOFF_DATA.json','execution_manifest.json','cost_summary.json'] if (ROOT/name).is_file()},\r
        'completed_utc':datetime.now(timezone.utc).isoformat()}\r
assert checks['no_tensorflow_imported']\r
write(ROOT/'completion_checks.json',checks)\r
print('완료 검사:',status,'신규DL',len(valid_dl),'/4; ML',len(valid_ml),'/4; 최종비교',comparison_performed,'bootstrap',test_checks['bootstrap_complete'])\r
print('추가 학습·후보 변경·PPT 없이 로컬/원격 보고서와 인계로 종료합니다.')\r
\'\'\')])\r
print('Prepared90_final_report and95_completion_checks sources only; no execution.')\r
'''

# ===== 원문: .local/restart_v1_final_20261105/test_support/author_test_notebooks.py =====
SOURCES['.local/restart_v1_final_20261105/test_support/author_test_notebooks.py'] = '''"""Author visible test notebooks only; never executes test data or models."""\r
from pathlib import Path\r
import nbformat as nb\r
ROOT=Path(__file__).resolve().parents[1]\r
(ROOT/'notebooks').mkdir(exist_ok=True)\r
def md(s):return nb.v4.new_markdown_cell(s)\r
def code(s):return nb.v4.new_code_cell(s.strip())\r
def save(name,cells):\r
    book=nb.v4.new_notebook(cells=cells,metadata={'kernelspec':{'display_name':'IncrementalValue comparison','language':'python','name':'incrementalvalue-comparison'},'language_info':{'name':'python','version':'3.12.6'}})\r
    nb.validate(book);nb.write(book,ROOT/'notebooks'/name)\r
\r
common=r\'\'\'\r
from pathlib import Path\r
import sys,json,hashlib,time,platform,importlib.metadata\r
import numpy as np\r
import pandas as pd\r
from IPython.display import display\r
ROOT=next(p for p in [Path.cwd(),*Path.cwd().parents] if p.name=='restart_v1_final_20261105')\r
PROJECT=ROOT.parents[1]\r
sys.path.insert(0,str(ROOT/'test_support'))\r
from test_preprocessing import sha256,MemoryMonitor\r
FREEZE=ROOT/'freeze_manifest.json'\r
assert FREEZE.is_file(),'최종 대표 freeze가 먼저 필요합니다.'\r
freeze_sha=sha256(FREEZE);freeze=json.loads(FREEZE.read_text(encoding='utf-8'))\r
assert freeze['status']=='frozen'\r
assert freeze_sha==(ROOT/'freeze_manifest.sha256').read_text(encoding='ascii').strip(),'Freeze file changed after persisted hash'\r
assert sha256(ROOT/'protocol.json')==freeze['protocol_sha256'],'Protocol changed after freeze'\r
for name,expected in freeze['representative_evidence'].items():\r
    assert sha256(ROOT/name)==expected,'Representative evidence changed after freeze: '+name\r
assert freeze['dl']['seed']==42 and freeze['dl']['checkpoint_path']\r
assert set(freeze['ml']['model_paths'])=={'p0','p1'}\r
boot=freeze['bootstrap']\r
assert boot['replicates']==2000 and boot['seed']==20261105\r
assert boot['confidence']==.95 and boot['interval']=='percentile'\r
assert boot['primary_contrast']=='DL selection_gain minus ML selection_gain'\r
assert sha256(freeze['dl']['checkpoint_path'])==freeze['dl']['checkpoint_sha256']\r
for head in ['p0','p1']:assert sha256(freeze['ml']['model_paths'][head])==freeze['ml']['model_sha256'][head]\r
assert sha256(freeze['preprocessing']['manifest_path'])==freeze['preprocessing']['manifest_sha256']\r
assert sha256(freeze['split']['path'])==freeze['split']['sha256']\r
code_version=freeze['code_version']\r
assert code_version['remote_source_commit']==json.loads((ROOT/'protocol.json').read_text(encoding='utf-8'))['source_commit']\r
assert code_version['files_sha256'],'고정 코드 해시 목록이 필요합니다.'\r
for relative,expected in code_version['files_sha256'].items():\r
    frozen_code=(ROOT/relative).resolve()\r
    assert frozen_code.is_relative_to(ROOT.resolve()),'Frozen code path must remain in the experiment root'\r
    assert sha256(frozen_code)==expected,'Frozen code hash mismatch: '+relative\r
print('고정 코드 파일 SHA 확인:',len(code_version['files_sha256']))\r
print('고정 DL/ML 대표와 SHA 확인:',freeze['dl']['configuration_id'],freeze['ml']['configuration_id'])\r
print('freeze SHA:',freeze_sha,'bootstrap2000/seed20261105/95%percentile; 주차이=DL선정이득−ML선정이득')\r
print('Python:',platform.python_version(),'실행 시각:',pd.Timestamp.now(tz='Asia/Seoul').isoformat())\r
\'\'\'\r
\r
save('40_test_input.ipynb',[\r
md('# 40. 고정 대표의 최종 테스트 입력 변환\\nDL·ML 대표와 평가 규칙을 먼저 freeze한 뒤 실행합니다. 기존 학습120,023명에 적합한 중앙값·사전·스케일러를 그대로 적용합니다. 새 전처리 적합이나 개발 입력 덮어쓰기는 없습니다. 원자료 고객행은 출력하지 않습니다.'),\r
code(common),\r
md('## 1. 저장된 전처리 상태와 분할 확인\\n확인 출력: 테스트40,008명, 학습/검증과 겹침0, 피처91/65. 학습에서 저장한 mean/scale만 복구하고 fit/partial_fit을 호출하지 않습니다. 집계 보조 원문은 test_support/preprocessing.py, test_support/test_preprocessing.py입니다. 원래 pandas 비교 함수는 original_build_inputs.py입니다.'),\r
code(r\'\'\'\r
from test_preprocessing import TestInputBuilder,source,COLS,HashingReader,frozen_scaler\r
import io\r
ATTEMPT='001'\r
OUT=ROOT/'test_inputs'/('attempt_'+ATTEMPT)\r
assert not OUT.exists(),'기존 실패/완료 자료를 보존하고 새 attempt를 사용하세요.'\r
train_meta=json.loads(Path(freeze['preprocessing']['manifest_path']).read_text(encoding='utf-8'))\r
assert train_meta['train_customers']==120023 and train_meta['validation_customers']==40008\r
assert train_meta['final_test_included'] is False\r
assert train_meta['static_features']==freeze['preprocessing']['static_features']\r
assert train_meta['sequence_features']==freeze['preprocessing']['sequence_features']\r
splits=pd.read_csv(freeze['split']['path'],dtype=str)\r
assert splits.client_id.is_unique and len(splits)==200039\r
test_ids=sorted(splits.loc[splits.split.eq('test'),'client_id'])\r
development=set(splits.loc[splits.split.ne('test'),'client_id'])\r
assert len(test_ids)==40008 and not development.intersection(test_ids)\r
assert len(train_meta['static_features'])==91 and len(train_meta['sequence_features'])==65\r
for name in train_meta['static_features']+train_meta['sequence_features']:\r
    assert not any(x in name for x in ['first_issue_date','first_redeem_date','product_quantity','trn_sum','netto'])\r
print('고정 테스트/개발 겹침:',len(test_ids),0,'피처91/65; 저장 연령 중앙값:',train_meta['age_median'])\r
print('새 학습/전처리 적합0; 원자료필요파일:',str(PROJECT/'data/raw/purchases.csv'))\r
\'\'\'),\r
md('## 2. 테스트 변환 준비\\n원자료는 purchases.csv를 한 번 순서대로 스캔합니다. 선택한 테스트 고객만 집계하며, 최근60번째 영수증 경계·동일시각 묶음·영수증당 금액/포인트 한 번 규칙을 유지합니다. 변환한 실제 시점 뒤에0을 채웁니다. 시퀀스는 디스크 mmap으로 저장하고 매 청크 후 매핑을 재개방해 상주 메모리를 제한합니다.'),\r
code(r\'\'\'\r
started=time.perf_counter();monitor=MemoryMonitor().start()\r
builder=TestInputBuilder(PROJECT/'data/raw',OUT,test_ids,train_meta)\r
raw_path=source(PROJECT/'data/raw','purchases')\r
assert raw_path.suffix=='.csv','현재 검증한 비압축 CSV 단일스캔 경로만 허용합니다.'\r
before_stat={'bytes':raw_path.stat().st_size,'mtime_ns':raw_path.stat().st_mtime_ns}\r
print('시퀀스 디스크 예상 GiB:',round(40008*60*65*4/2**30,3),'청크500000행; 전체 RAM 복사 없음')\r
\'\'\'),\r
md('## 3. 한 번의 원자료 스캔\\n확인 출력은 읽은 행 수·완료 고객 수·경과시간뿐입니다. 원자료 bytes의 SHA도 같은 읽기에서 계산합니다. 기존 개발 고객의 원자료 재집계나 입력 재생성은 하지 않습니다.'),\r
code(r\'\'\'\r
rows=0;carry=None;previous=None;scan_start=time.perf_counter()\r
try:\r
    with raw_path.open('rb') as source_handle:\r
        hashing=HashingReader(source_handle)\r
        with io.BufferedReader(hashing) as csv_stream:\r
            for chunk in pd.read_csv(csv_stream,usecols=COLS,dtype={x:str for x in ['client_id','transaction_id','transaction_datetime','store_id','product_id']},chunksize=500000):\r
                rows+=len(chunk)\r
                assert chunk.client_id.is_monotonic_increasing\r
                if previous is not None:assert previous<=chunk.client_id.iloc[0]\r
                previous=chunk.client_id.iloc[-1]\r
                if carry is not None:chunk=pd.concat([carry,chunk],ignore_index=True)\r
                last=chunk.client_id.iloc[-1];mask=chunk.client_id.eq(last)\r
                carry=chunk.loc[mask].copy();builder.process(chunk.loc[~mask])\r
                builder.recycle_mapping()\r
                print(json.dumps({'rows_scanned':rows,'test_customers_done':len(builder.seen),'seconds':round(time.perf_counter()-scan_start,2)}),flush=True)\r
            builder.process(carry)\r
        raw_sha=hashing.hexdigest();raw_bytes_read=hashing.bytes_read\r
    assert rows==45786568 and raw_bytes_read==before_stat['bytes']\r
    assert before_stat=={'bytes':raw_path.stat().st_size,'mtime_ns':raw_path.stat().st_mtime_ns}\r
    scan_seconds=time.perf_counter()-scan_start\r
    result=builder.finish()\r
finally:\r
    memory=monitor.stop()\r
    (OUT/'attempt_measurements.json').write_text(json.dumps({'seconds':time.perf_counter()-started,'memory':memory},indent=2),encoding='utf-8')\r
assert sha256(FREEZE)==freeze_sha\r
print('PASS: 테스트40008명 단일스캔·분할·영수증/시간 경계 검사; 전처리 적합0')\r
\'\'\'),\r
md('## 4. 결과 배열 검사와 별도 저장\\n확인할 값은 고객40008×91, 시퀀스40008×60×65, 유한값·패딩0, 피처순서와 freeze 일치입니다. 테스트 자체로 스케일러나 사전을 고르지 않습니다. 32명 및 시각 묶음 예외의 집계는 원래 구현과 대조합니다.'),\r
code(r\'\'\'\r
seq=np.load(OUT/'sequence.npy',mmap_mode='r')\r
with np.load(OUT/'customers.npz',allow_pickle=False) as data:\r
    ids=data['client_id'];lengths=data['lengths'];static=data['static']\r
    assert np.array_equal(ids,np.asarray(test_ids)),'Customer order mismatch; identifiers suppressed'\r
    assert static.shape==(40008,91) and np.isfinite(static).all()\r
    assert data['target'].shape==(40008,) and data['treatment'].shape==(40008,)\r
    for start in range(0,len(ids),256):\r
        block=np.array(seq[start:start+256]);real=np.arange(60)[None,:]<lengths[start:start+len(block),None]\r
        assert np.isfinite(block).all() and (block[~real]==0).all()\r
        flagcols=[i for i,n in enumerate(train_meta['sequence_features']) if n.endswith('_flag') or n in ['same_store','store_comparison_unknown','new_store','first_observed','all_brands_unknown']]\r
        assert np.isin(block[real][:,flagcols],[0,1]).all()\r
seq._mmap.close()\r
manifest={'status':'passed','purpose':'frozen final test input transformation','freeze_sha256':freeze_sha,\r
          'preprocessing_source_manifest':freeze['preprocessing'],'split':freeze['split'],\r
          'static_features':train_meta['static_features'],'sequence_features':train_meta['sequence_features'],\r
          'test_customers':40008,'development_customers_included':0,'preprocessing_refit':False,\r
          'raw_path':str(raw_path),'raw_sha256_single_scan':raw_sha,'raw_rows_scanned':rows,'raw_bytes_read':raw_bytes_read,\r
          'scan_seconds':scan_seconds,'seconds':time.perf_counter()-started,'memory':memory,**result,\r
          'files_sha256':{f:sha256(OUT/f) for f in ['customers.npz','sequence.npy']},\r
          'helper_sha256':{p.name:sha256(p) for p in (ROOT/'test_support').glob('*.py') if p.name!='author_test_notebooks.py'}}\r
(OUT/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')\r
(ROOT/'test_input_pointer.json').write_text(json.dumps({'status':'passed','folder':str(OUT),'manifest_sha256':sha256(OUT/'manifest.json'),'freeze_sha256':freeze_sha},indent=2),encoding='utf-8')\r
display({k:manifest[k] for k in ['test_customers','static_shape','sequence_shape','reference_comparison_customers','reference_comparison_max_abs_error','seconds']})\r
print('저장 위치:',OUT,'고객행·배열은 로컬에만 보존합니다.')\r
\'\'\')])\r
\r
save('45_final_test.ipynb',[\r
md('# 45. 고정 DL·ML 대표의 최종 테스트\\n대표 선정·seed42 파일·전처리·평가규칙을 freeze한 뒤 한 차례 평가합니다. 테스트에서 어느 결과가 나오든 모델·시드·저장epoch·피처·선정비율을 바꾸지 않습니다. 테스트 전체 효과를 새로 계산하며 검증의3.3239%p를 가져오지 않습니다.'),\r
code(common),\r
md('## 1. 테스트 입력과 모델 파일 무결성\\n확인 출력: 테스트40008명, 정확히12002명 선정. 고정 모델 경로/SHA와 입력 변환의 freeze SHA가 같아야 다음 단계로 진행합니다.'),\r
code(r\'\'\'\r
pointer=json.loads((ROOT/'test_input_pointer.json').read_text(encoding='utf-8'))\r
assert pointer['status']=='passed' and pointer['freeze_sha256']==freeze_sha\r
INPUTS=Path(pointer['folder']);assert sha256(INPUTS/'manifest.json')==pointer['manifest_sha256']\r
test_meta=json.loads((INPUTS/'manifest.json').read_text(encoding='utf-8'))\r
assert test_meta['status']=='passed' and test_meta['freeze_sha256']==freeze_sha\r
assert test_meta['test_customers']==40008 and test_meta['preprocessing_refit'] is False\r
for f,expected in test_meta['files_sha256'].items():assert sha256(INPUTS/f)==expected\r
with np.load(INPUTS/'customers.npz',allow_pickle=False) as data:\r
    ids=data['client_id'];static=data['static'];lengths=data['lengths'];target=data['target'];treatment=data['treatment']\r
splits=pd.read_csv(freeze['split']['path'],dtype=str)\r
assert np.array_equal(ids,np.asarray(sorted(splits.loc[splits.split.eq('test'),'client_id']))),'Customer order mismatch; identifiers suppressed'\r
assert len(ids)==40008 and int(np.floor(.3*len(ids)))==12002 and len(set(ids))==40008\r
assert test_meta['static_features']==freeze['preprocessing']['static_features']\r
ATTEMPT='001';OUT=ROOT/'final_evaluation'/('attempt_'+ATTEMPT)\r
OUT.mkdir(parents=True,exist_ok=False)\r
print('고정 최종 DL seed:',freeze['dl']['seed'],'테스트 고객/선정:',len(ids),12002)\r
\'\'\'),\r
md('## 2. DL 대표 추론 — training=False\\n소스 support/runtime.py의 검증된 배치 로더로64명씩 추론합니다. 대용량 시퀀스 전체를 TensorFlow로 복사하지 않습니다. 공유 Dropout을 사용한 대표라도 여기서는 비활성화됩니다.'),\r
code(r\'\'\'\r
import tensorflow as tf\r
tf.config.threading.set_intra_op_parallelism_threads(2)\r
tf.config.threading.set_inter_op_parallelism_threads(1)\r
sys.path.insert(0,str(ROOT/'support'))\r
from runtime import Batches,predict_batches\r
from model_objects import load_checkpoint\r
packed=np.column_stack([treatment,target]).astype('float32')\r
model_name=freeze['dl']['model']\r
sequence=None if model_name=='mlp' else np.load(INPUTS/'sequence.npy',mmap_mode='r')\r
dl=load_checkpoint(freeze['dl']['checkpoint_path'])\r
dl_batches=Batches(sequence,static,lengths,packed,np.arange(len(ids)),model_name,batch_size=64,shuffle=False,seed=42)\r
monitor=MemoryMonitor().start();start=time.perf_counter()\r
try:dl_prediction=predict_batches(dl,dl_batches)\r
finally:dl_seconds=time.perf_counter()-start;dl_memory=monitor.stop()\r
assert dl_prediction.shape==(40008,2)\r
print('DL 추론초:',dl_seconds,'확률 shape:',dl_prediction.shape,'training=False')\r
\'\'\'),\r
md('## 3. ML 대표 T-learner 추론\\n미발송/발송 모델을 같은40008명에게 각각 적용합니다. 관측하지 않은 정답은 만들지 않습니다. 복구된 파일의 classes_ 순서를 확인한 뒤 구매확률 열을 고릅니다.'),\r
code(r\'\'\'\r
import joblib\r
from threadpoolctl import threadpool_limits\r
ml_models={head:joblib.load(path) for head,path in freeze['ml']['model_paths'].items()}\r
ml_prediction=np.empty((len(ids),2),dtype=np.float64)\r
monitor=MemoryMonitor().start();start=time.perf_counter()\r
try:\r
    with threadpool_limits(limits=2):\r
        for head,column in [('p0',0),('p1',1)]:\r
            model=ml_models[head];positive=np.flatnonzero(model.classes_==1)\r
            assert len(positive)==1\r
            for start_row in range(0,len(ids),4096):\r
                x=static[start_row:start_row+4096]\r
                ml_prediction[start_row:start_row+len(x),column]=model.predict_proba(x)[:,positive[0]]\r
finally:ml_seconds=time.perf_counter()-start;ml_memory=monitor.stop()\r
assert np.isfinite(ml_prediction).all() and ((ml_prediction>=0)&(ml_prediction<=1)).all()\r
print('ML 추론초:',ml_seconds,'확률 shape:',ml_prediction.shape)\r
\'\'\'),\r
md('## 4. 전체 테스트 전역 선정과 관측 조건 BCE\\np1−p0 내림차순, 원래 고객 SHA 동점 규칙으로 정확히12002명을 고릅니다. 선정군 효과−테스트 전체 효과가 선정 이득입니다. DL 선정 이득−ML 선정 이득을 주 비교값으로 계산합니다.'),\r
code(r\'\'\'\r
from metrics import evaluate\r
def factual_bce(prediction):\r
    observed=prediction[np.arange(len(target)),treatment.astype(int)].astype(np.float64)\r
    p=np.clip(observed,1e-7,1-1e-7);y=target.astype(np.float64)\r
    return float(np.mean(-y*np.log(p)-(1-y)*np.log(1-p)))\r
rows=[]\r
for name,prediction,seconds,memory in [('DL',dl_prediction,dl_seconds,dl_memory),('ML',ml_prediction,ml_seconds,ml_memory)]:\r
    uplift=prediction[:,1]-prediction[:,0]\r
    metrics=evaluate(ids,treatment,target,uplift)\r
    assert metrics['selected']==12002\r
    tie=np.asarray([hashlib.sha256(('IncrementalValue-tie-v1:'+str(cid)).encode()).hexdigest() for cid in ids])\r
    selected=np.lexsort((ids,tie,-uplift))[:12002]\r
    yy=target[selected];tt=treatment[selected]\r
    manual=float(yy[tt==1].mean()-yy[tt==0].mean())\r
    assert metrics['uplift_at_30']==manual\r
    whole=float(target[treatment==1].mean()-target[treatment==0].mean())\r
    assert metrics['whole_population_uplift']==whole\r
    rows.append({'policy':name,'configuration_id':freeze[name.lower()]['configuration_id'],**metrics,\r
                 'selected_effect_pp':100*metrics['uplift_at_30'],'whole_effect_pp':100*whole,\r
                 'selection_gain_pp':100*metrics['selection_gain'],'factual_bce':factual_bce(prediction),\r
                 'inference_seconds_excluding_loading':seconds,'memory':memory})\r
primary=rows[0]['selection_gain']-rows[1]['selection_gain']\r
assert np.isclose(primary,rows[0]['uplift_at_30']-rows[1]['uplift_at_30'],atol=1e-12,rtol=0)\r
display(pd.DataFrame([{k:v for k,v in row.items() if k!='memory'} for row in rows]))\r
print('주 비교 DL 선정이득−ML 선정이득:',100*primary,'%p')\r
\'\'\'),\r
md('## 5. 로컬 예측·집계 저장과 정책 고정 확인\\n노트북에는 고객별 예측을 출력하지 않고 파일로만 저장합니다. 이후 부트스트랩은 이 저장 예측만 사용합니다. 성능에 따른 재학습·모델 재선정은 없습니다.'),\r
code(r\'\'\'\r
assert sha256(FREEZE)==freeze_sha\r
assert sha256(freeze['dl']['checkpoint_path'])==freeze['dl']['checkpoint_sha256']\r
for head in ['p0','p1']:assert sha256(freeze['ml']['model_paths'][head])==freeze['ml']['model_sha256'][head]\r
np.savez(OUT/'final_predictions.npz',client_id=ids,target=target,treatment=treatment,dl_p0=dl_prediction[:,0],dl_p1=dl_prediction[:,1],ml_p0=ml_prediction[:,0],ml_p1=ml_prediction[:,1])\r
result={'status':'passed','purpose':'one frozen final evaluation stage','freeze_sha256':freeze_sha,\r
        'test_input_manifest_sha256':pointer['manifest_sha256'],'test_customers':40008,'selected_customers':12002,\r
        'rows':rows,'primary_contrast':'DL selection_gain minus ML selection_gain',\r
        'primary_difference':primary,'primary_difference_pp':100*primary,'bootstrap_protocol':boot,\r
        'prediction_path':str(OUT/'final_predictions.npz'),'prediction_sha256':sha256(OUT/'final_predictions.npz'),\r
        'no_training_or_model_reselection':True,'bce':'observed treatment branch only',\r
        'completed_kst':pd.Timestamp.now(tz='Asia/Seoul').isoformat()}\r
(OUT/'results.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')\r
pd.DataFrame([{k:v for k,v in row.items() if k!='memory'} for row in rows]).to_csv(OUT/'test_scorecard.csv',index=False)\r
(ROOT/'final_test_pointer.json').write_text(json.dumps({'status':'passed','folder':str(OUT),'results_sha256':sha256(OUT/'results.json'),'freeze_sha256':freeze_sha},indent=2),encoding='utf-8')\r
print('최종 테스트 집계 저장:',OUT,'부트스트랩 외 새 학습/선택 없음')\r
if sequence is not None:sequence._mmap.close()\r
tf.keras.backend.clear_session()\r
\'\'\')])\r
\r
save('50_bootstrap.ipynb',[\r
md('# 50. 고정 정책의 고객 단위 paired bootstrap\\n저장한 최종 예측만 사용합니다. 2000회·seed20261105·95% percentile을 freeze와 대조합니다. 두 정책에 같은 재표집 인덱스를 쓰고 각 표본의 상위30%와 전체 효과를 다시 계산합니다. 고객 중복을 허용하며 임의 새 ID는 만들지 않습니다.'),\r
code(common),\r
md('## 1. 저장 예측과 고정 규칙 확인\\n테스트 모델을 다시 학습하거나 재선정하지 않습니다. 각 정책의 원래 점수·고객SHA·고객ID 순위를 한 번 계산하고 재표집된 고객의 이 순서로 상위30%를 다시 선정합니다. 중복된 같은 고객은 같은 점수·SHA·정답을 유지합니다.'),\r
code(r\'\'\'\r
pointer=json.loads((ROOT/'final_test_pointer.json').read_text(encoding='utf-8'))\r
assert pointer['status']=='passed' and pointer['freeze_sha256']==freeze_sha\r
FOLDER=Path(pointer['folder']);assert sha256(FOLDER/'results.json')==pointer['results_sha256']\r
point=json.loads((FOLDER/'results.json').read_text(encoding='utf-8'))\r
assert sha256(point['prediction_path'])==point['prediction_sha256']\r
with np.load(point['prediction_path'],allow_pickle=False) as data:\r
    ids=data['client_id'];target=data['target'].astype(np.float64);treatment=data['treatment'].astype(np.int8)\r
    scores={'DL':data['dl_p1']-data['dl_p0'],'ML':data['ml_p1']-data['ml_p0']}\r
assert len(ids)==40008 and len(np.unique(ids))==40008\r
ties=np.asarray([hashlib.sha256(('IncrementalValue-tie-v1:'+str(x)).encode()).hexdigest() for x in ids])\r
ranks={}\r
for policy,score in scores.items():\r
    order=np.lexsort((ids,ties,-score));rank=np.empty(len(ids),dtype=np.int64);rank[order]=np.arange(len(ids));ranks[policy]=rank\r
print('고정 예측40008명·동일 재표집·원래 고객해시 유지; 모델 호출0/학습0')\r
\'\'\'),\r
md('## 2. 중복 재표집과 동점 계산 검사\\n원래 고객 순위로 고른 결과가 중복을 포함한 표본의 직접 score/SHA/ID 정렬과 같은지 합성 자료로 검사합니다. 단순히 원본12002명을 고정한 채 반복 평가하지 않습니다.'),\r
code(r\'\'\'\r
def resampled_effects(rank,y,t,index):\r
    yy=y[index];tt=t[index];k=int(np.floor(.3*len(index)))\r
    chosen=np.argsort(rank[index],kind='stable')[:k]\r
    st=tt[chosen];sy=yy[chosen]\r
    if not (np.any(tt==0) and np.any(tt==1) and np.any(st==0) and np.any(st==1)):return None\r
    whole=float(yy[tt==1].mean()-yy[tt==0].mean())\r
    selected=float(sy[st==1].mean()-sy[st==0].mean())\r
    return selected,whole,selected-whole\r
synthetic_ids=np.asarray(['a','b','c','d','e','f'])\r
synthetic_ties=np.asarray([hashlib.sha256(('IncrementalValue-tie-v1:'+x).encode()).hexdigest() for x in synthetic_ids])\r
synthetic_score=np.asarray([.9,.9,.6,.5,.1,0.])\r
original=np.lexsort((synthetic_ids,synthetic_ties,-synthetic_score));rank=np.empty(6,dtype=int);rank[original]=np.arange(6)\r
index=np.asarray([0,0,1,1,2,2,3,3,4,5])\r
direct=np.lexsort((synthetic_ids[index],synthetic_ties[index],-synthetic_score[index]))[:3]\r
by_rank=np.argsort(rank[index],kind='stable')[:3]\r
np.testing.assert_array_equal(index[direct],index[by_rank])\r
assert len(np.unique(index))<len(index) and len(by_rank)==int(np.floor(.3*len(index)))\r
assert resampled_effects(rank,np.asarray([0.,1.,1.,0.,0.,1.]),np.asarray([0,1,0,1,0,1]),index) is not None\r
rng1=np.random.default_rng(20261105);rng2=np.random.default_rng(20261105)\r
np.testing.assert_array_equal(rng1.integers(0,6,size=20),rng2.integers(0,6,size=20))\r
print('PASS: 중복 고객·동점 순위·재선정 K·고정 난수 재현. 새 ID 생성 없음')\r
\'\'\'),\r
md('## 3. 2000회 paired bootstrap 실행\\n확인 출력은 완료 횟수·경과시간뿐입니다. 매 표본에서 DL·ML에 동일한 고객 인덱스를 적용합니다. 주 차이는 DL선정이득−ML선정이득입니다. 분모가0인 표본이 있으면 실패 수를 명시하고 무효 표본을 몰래 대체하지 않습니다.'),\r
code(r\'\'\'\r
rng=np.random.default_rng(20261105);n=len(ids);records=[];invalid=0;start=time.perf_counter();monitor=MemoryMonitor().start()\r
try:\r
    for replicate in range(2000):\r
        index=rng.integers(0,n,size=n)\r
        dl=resampled_effects(ranks['DL'],target,treatment,index)\r
        ml=resampled_effects(ranks['ML'],target,treatment,index)\r
        if dl is None or ml is None:\r
            invalid+=1;continue\r
        assert dl[1]==ml[1]\r
        contrast=dl[2]-ml[2]\r
        assert np.isclose(contrast,dl[0]-ml[0],atol=1e-12,rtol=0)\r
        records.append([replicate,dl[0],dl[1],dl[2],ml[0],ml[1],ml[2],contrast])\r
        if (replicate+1)%100==0:print('완료',replicate+1,'/2000; 초',round(time.perf_counter()-start,2),flush=True)\r
finally:seconds=time.perf_counter()-start;memory=monitor.stop()\r
assert len(records)+invalid==2000 and len(records)>0\r
columns=['replicate','DL_selected_effect','DL_whole_effect','DL_selection_gain','ML_selected_effect','ML_whole_effect','ML_selection_gain','DL_gain_minus_ML_gain']\r
samples=pd.DataFrame(records,columns=columns)\r
print('유효/분모0 표본:',len(samples),invalid,'경과초:',seconds)\r
\'\'\'),\r
md('## 4. 95% percentile 구간·그림·해석\\n이 구간은 고정된 정책에 대한 평가 고객 표본 불확실성입니다. 학습·후보 선택·배정 편향 전체를 제거하거나 실제 개인 반대 상황·매출 증가를 입증하는 구간이 아닙니다. 0을 포함하는 구간이면 확실한 우위를 주장하지 않습니다.'),\r
code(r\'\'\'\r
intervals=[]\r
point_lookup={'DL_selected_effect':point['rows'][0]['uplift_at_30'],'DL_selection_gain':point['rows'][0]['selection_gain'],\r
              'ML_selected_effect':point['rows'][1]['uplift_at_30'],'ML_selection_gain':point['rows'][1]['selection_gain'],\r
              'DL_gain_minus_ML_gain':point['primary_difference']}\r
for name,value in point_lookup.items():\r
    low,high=np.percentile(samples[name].to_numpy(),[2.5,97.5])\r
    intervals.append({'metric':name,'point_pp':100*value,'lower_95_pp':100*float(low),'upper_95_pp':100*float(high)})\r
primary=next(x for x in intervals if x['metric']=='DL_gain_minus_ML_gain')\r
direction='DL' if primary['point_pp']>0 else ('ML' if primary['point_pp']<0 else '동점')\r
interpretation=('95% percentile 구간이0을 포함하므로 확실한 우위를 주장하지 않는다.' if primary['lower_95_pp']<=0<=primary['upper_95_pp'] else '고정 정책의 고객 재표집 구간은0을 포함하지 않았다. 학습·선택·배정 전체 불확실성까지 제거한 것은 아니다.')\r
display(pd.DataFrame(intervals));print('테스트 점수가 높은 쪽:',direction,interpretation)\r
import matplotlib.pyplot as plt\r
plt.rcParams['svg.hashsalt']='IncrementalValue-final-paired-bootstrap-20261105'\r
fig,ax=plt.subplots(figsize=(8,4.5));ax.hist(100*samples.DL_gain_minus_ML_gain,bins=45,color='#4078a8',alpha=.85)\r
ax.axvline(0,color='black',linestyle='--',label='zero')\r
for value in [primary['lower_95_pp'],primary['upper_95_pp']]:ax.axvline(value,color='#c95b45',linestyle=':')\r
ax.set(xlabel='DL selection gain minus ML selection gain (percentage points)',ylabel='paired bootstrap replicates',title='Frozen policies: 2000 customer paired bootstrap; 95% percentile')\r
fig.tight_layout();fig.savefig(FOLDER/'bootstrap_difference.png',dpi=160);fig.savefig(FOLDER/'bootstrap_difference.svg',metadata={'Date':None});plt.show()\r
\'\'\'),\r
md('## 5. 집계 저장과 종료\\n부트스트랩 표에는 고객 행·예측이 없고 반복별 집계만 있습니다. 추가 학습·대표 변경·최종 테스트 튜닝은 하지 않고 보고서·인계로 넘깁니다.'),\r
code(r\'\'\'\r
assert sha256(FREEZE)==freeze_sha\r
samples.to_csv(FOLDER/'bootstrap_aggregate_samples.csv',index=False)\r
pd.DataFrame(intervals).to_csv(FOLDER/'bootstrap_intervals.csv',index=False)\r
result={'status':'passed','freeze_sha256':freeze_sha,'bootstrap_seed':20261105,'replicates_requested':2000,\r
        'valid_replicates':len(samples),'zero_denominator_replicates':invalid,'confidence':.95,'interval':'percentile',\r
        'resampling':'customer paired with replacement; same indices for both policies; reselect floor(0.3*n)',\r
        'tie':'original customer score/SHA/ID ordering; repeated occurrences allowed; no synthetic customer IDs',\r
        'primary_contrast':'DL selection_gain minus ML selection_gain','intervals':intervals,\r
        'higher_test_point_policy':direction,'interpretation':interpretation,'seconds':seconds,'memory':memory,\r
        'scope':'fixed policy evaluation customer uncertainty; not training/selection/assignment uncertainty',\r
        'no_new_training_or_model_selection':True,'numeric_aggregation':'float64 customer means; point table keeps original evaluation implementation values'}\r
(FOLDER/'bootstrap_results.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')\r
(ROOT/'bootstrap_pointer.json').write_text(json.dumps({'status':'passed','folder':str(FOLDER),'results_sha256':sha256(FOLDER/'bootstrap_results.json'),'freeze_sha256':freeze_sha},indent=2),encoding='utf-8')\r
print('부트스트랩 집계 완료. 새 학습·모델 재선정 없이 보고서/인계 단계로 이동합니다.')\r
\'\'\')])\r
print('Prepared test notebooks40/45/50 without executing test data.')\r
'''

# ===== 원문: .local/restart_v1_final_20261105/test_support/original_build_inputs.py =====
SOURCES['.local/restart_v1_final_20261105/test_support/original_build_inputs.py'] = '''"""Reduced baseline v1. Defaults to a small development-only execution check."""
import argparse
import hashlib
import json
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

REF = pd.Timestamp('2019-03-19 00:00:00')
SPLIT_SHA = 'e2a813ca3d73902f656aca44c9e6a548d7f783c2758ea0e6f0d12e972963d26e'
POINTS = ['regular_points_received', 'express_points_received',
          'regular_points_spent', 'express_points_spent']
COLS = ['client_id', 'transaction_id', 'transaction_datetime', 'store_id',
        'product_id', 'purchase_sum'] + POINTS


def source(directory, name):
    for suffix in ['.csv', '.csv.gz']:
        p = directory / (name + suffix)
        if p.exists():
            return p
    raise FileNotFoundError(f'Missing {name}.csv or .csv.gz in {directory}')


def choose(ids, limit):
    ordered = sorted(ids, key=lambda x: (hashlib.sha256(('IV-smoke-v1:' + x).encode()).hexdigest(), x))
    return ordered[:limit] if limit else ordered


def tie_key(cid):
    return hashlib.sha256(('IncrementalValue-tie-v1:' + cid).encode()).hexdigest()


def product_features(d, cat_count):
    n = len(d)
    assert n > 0
    brands = d['_brand'].dropna().value_counts()
    known = int(brands.sum())
    values = [n, d.product_id.nunique(), float(d['_own'].mean()), len(brands),
              float(brands.max() / known) if known else 0.,
              1. - known / n, float(known == 0)]
    shares = np.bincount(d['_cat'].to_numpy(), minlength=cat_count) / n
    return values + shares.tolist()


def product_names(categories):
    return ['product_rows', 'unique_products', 'own_share', 'known_brands',
            'top_known_brand_share', 'unknown_brand_share', 'all_brands_unknown'] + categories


def point_values(r):
    v = r[POINTS].sum().to_numpy(dtype=float)
    v[2:] *= -1
    return v.tolist() + [float(v[2] > 0), float(v[3] > 0)]


def customer(d, categories):
    unique = d.groupby('transaction_id', sort=False)[['purchase_sum', 'transaction_datetime', 'store_id'] + POINTS].nunique(dropna=False)
    if unique.gt(1).any().any():
        raise ValueError('Conflicting receipt fields')
    r = d.drop_duplicates('transaction_id').sort_values(['transaction_datetime', 'transaction_id'])
    assert r.purchase_sum.notna().all() and np.isfinite(r.purchase_sum).all()
    assert r[POINTS].notna().all().all() and np.isfinite(r[POINTS]).all().all()
    assert r[POINTS[2:]].le(0).all().all()
    assert d.store_id.notna().all() and r.transaction_datetime.lt(REF).all()
    groups = list(d.groupby('transaction_datetime', sort=True))
    seq = []; seen_stores = set(); previous_time = None; previous_store = None
    for t, p in groups:
        rr = p.drop_duplicates('transaction_id')
        stores = set(rr.store_id)
        # Current audited source has no multi-store timestamp groups. Fail explicitly.
        if len(stores) != 1:
            raise ValueError('Multi-store timestamp group requires an explicit new policy')
        store = next(iter(stores))
        gap = (t - previous_time).total_seconds() / 86400 if previous_time is not None else 0.
        seq.append([float(rr.purchase_sum.sum()), len(rr)] + point_values(rr) +
                   product_features(p, len(categories)) +
                   [float(previous_store is not None and store == previous_store),
                    float(previous_store is None), float(store not in seen_stores),
                    gap, float(previous_time is None), (REF - t).total_seconds() / 86400])
        seen_stores.update(stores); previous_store = store; previous_time = t
    seq = np.asarray(seq, dtype=np.float32)
    cutoff = r.transaction_datetime.iloc[max(0, len(r) - 60)]
    take = np.array([t >= cutoff for t, _ in groups])
    kept = seq[take]
    assert 0 < len(kept) <= 60
    times = pd.DatetimeIndex([t for t, _ in groups])
    gaps = np.array([(times[i]-times[i-1]).total_seconds()/86400 for i in range(1,len(times))])
    counts = r.groupby('transaction_datetime').transaction_id.transform('size')
    comparable = counts.eq(1) & counts.shift().eq(1) & r.store_id.shift().notna()
    switches = (r.store_id.ne(r.store_id.shift()) & comparable).sum()
    pvals = point_values(r)
    used_counts = [int(r[POINTS[2]].lt(0).sum()), int(r[POINTS[3]].lt(0).sum())]
    static = [len(r), float(r.purchase_sum.sum()), float(r.purchase_sum.mean()),
              float(r.purchase_sum.max()), float(r.purchase_sum.std(ddof=0)),
              (REF - times[-1]).total_seconds() / 86400,
              (REF - times[0]).total_seconds() / 86400,
              (times[-1] - times[0]).total_seconds() / 86400,
              float(gaps.mean()) if len(gaps) else 0.,
              float(np.median(gaps)) if len(gaps) else 0.,
              float(gaps.std(ddof=0)) if len(gaps) else 0., len(gaps), float(len(gaps) == 0)]
    static += pvals[:4] + used_counts + [x / len(r) for x in used_counts] + [float(x == 0) for x in used_counts]
    static += product_features(d, len(categories))
    static += [r.store_id.nunique(), float(r.store_id.value_counts().max() / len(r)),
               float(switches / comparable.sum()) if comparable.any() else 0., float(not comparable.any())]
    windows = []
    for lo, hi in [(REF-pd.Timedelta(days=30), REF), (REF-pd.Timedelta(days=60), REF-pd.Timedelta(days=30))]:
        sub = r[r.transaction_datetime.ge(lo) & r.transaction_datetime.lt(hi)]
        windows += [len(sub), float(sub.purchase_sum.sum()), float(sub.empty)]
    static += windows + [windows[0]-windows[3], windows[1]-windows[4]]
    return kept, np.asarray(static, dtype=np.float32), set(d['_cat'])


def scalable(name):
    return not (name.startswith('category_share_') or name.startswith('gender_') or
                name.endswith('_flag') or name.endswith('_unknown') or name.endswith('_none') or
                name.endswith('_share') or name in {'first_observed', 'new_store', 'same_store'})


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data-dir', type=Path, required=True)
    p.add_argument('--split', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--train-limit', type=int, default=2000)
    p.add_argument('--validation-limit', type=int, default=500)
    a = p.parse_args()
    if a.output.exists():
        raise FileExistsError('Choose a fresh output directory; inputs are never overwritten')
    assert hashlib.sha256(a.split.read_bytes()).hexdigest() == SPLIT_SHA
    splits = pd.read_csv(a.split, dtype=str)
    assert splits.client_id.is_unique and len(splits) == 200039
    train = choose(splits.loc[splits.split.eq('train'), 'client_id'], a.train_limit)
    valid = choose(splits.loc[splits.split.eq('validation'), 'client_id'], a.validation_limit)
    ids = sorted(train + valid); selected = set(ids); train_set = set(train)
    assert not train_set.intersection(valid)
    pos = {x: i for i, x in enumerate(ids)}; is_train = np.array([x in train_set for x in ids])
    assert is_train.any() and (~is_train).any()
    clients = pd.read_csv(source(a.data_dir, 'clients'), usecols=['client_id', 'age', 'gender'], dtype={'client_id':str}).set_index('client_id').reindex(ids)
    assert clients.gender.isin(['F','M','U']).all()
    ages = pd.to_numeric(clients.age, errors='coerce'); good = ages.between(1,110)
    median = float(ages[good & is_train].median()); assert np.isfinite(median)
    demo = np.column_stack([ages.where(good, median), (~good).astype(float)] + [clients.gender.eq(g).astype(float) for g in ['F','M','U']]).astype(np.float32)
    meta = pd.read_csv(source(a.data_dir, 'products'), usecols=['product_id','level_2','brand_id','is_own_trademark'], dtype={'product_id':str,'level_2':str,'brand_id':str}).set_index('product_id')
    assert meta.index.is_unique
    catalog = sorted(meta.level_2.dropna().unique()); lookup = {x:i for i,x in enumerate(catalog)}
    cats = ['category_share_'+x for x in catalog] + ['category_share_MISSING','category_share_UNSEEN']
    seq_names = ['amount','receipt_count','regular_received','express_received','regular_used','express_used','regular_used_flag','express_used_flag'] + product_names(cats) + ['same_store','store_comparison_unknown','new_store','gap_days','first_observed','event_age_days']
    static_names = ['receipt_count','amount_total','amount_mean','amount_max','amount_std','recency_days','first_observed_age_days','history_span_days','gap_mean','gap_median','gap_std','gap_count','gap_none','regular_received','express_received','regular_used','express_used','regular_use_count','express_use_count','regular_use_share','express_use_share','regular_use_none','express_use_none'] + product_names(cats) + ['unique_stores','dominant_store_share','store_switch_share','store_switch_unknown','recent30_receipts','recent30_amount','recent30_none','previous30_receipts','previous30_amount','previous30_none','delta30_receipts','delta30_amount']
    a.output.mkdir(parents=True)
    raw = np.lib.format.open_memmap(a.output/'sequence_raw.npy', mode='w+', dtype='float32', shape=(len(ids),60,len(seq_names))); raw[:]=0
    stat = np.zeros((len(ids),len(static_names)), dtype=np.float32)
    lengths = np.zeros(len(ids), dtype=np.int16); observed_train = set(); seen=set(); rows=0; kept_rows=0; started=time.time()
    def process(d):
        nonlocal kept_rows
        d = d[d.client_id.isin(selected)].copy()
        if d.empty:return
        kept_rows += len(d)
        assert d.product_id.isin(meta.index).all()
        d['transaction_datetime'] = pd.to_datetime(d.transaction_datetime, errors='raise')
        d['_cat'] = d.product_id.map(meta.level_2).map(lookup).fillna(len(catalog)).astype(int)
        d['_brand'] = d.product_id.map(meta.brand_id)
        d['_own'] = d.product_id.map(meta.is_own_trademark)
        assert d['_own'].isin([0,1]).all()
        for cid, group in d.groupby('client_id', sort=False):
            assert cid not in seen; seen.add(cid)
            sequence, summary, codes = customer(group, cats)
            j=pos[cid]; raw[j,:len(sequence)]=sequence;stat[j]=summary;lengths[j]=len(sequence)
            if cid in train_set:observed_train.update(codes)
    carry=None; previous=None
    for chunk in pd.read_csv(source(a.data_dir,'purchases'),usecols=COLS,dtype={x:str for x in ['client_id','transaction_id','transaction_datetime','store_id','product_id']},chunksize=500000):
        rows += len(chunk)
        assert chunk.client_id.is_monotonic_increasing
        if previous is not None:assert previous <= chunk.client_id.iloc[0]
        previous=chunk.client_id.iloc[-1]
        if carry is not None:chunk=pd.concat([carry,chunk],ignore_index=True)
        last=chunk.client_id.iloc[-1]; mask=chunk.client_id.eq(last)
        carry=chunk.loc[mask].copy();process(chunk.loc[~mask])
        if rows % 5000000 == 0:print(json.dumps({'rows_scanned':rows,'selected_customers_done':len(seen)}),flush=True)
    process(carry);assert seen==selected and (lengths>0).all()
    # Remove catalog-only categories and map validation-only codes to UNSEEN.
    absent = [cats[i] for i in range(len(catalog)) if i not in observed_train]
    def finish_categories(x, names):
        names=list(names); unseen=names.index('category_share_UNSEEN')
        for name in absent:x[...,unseen]+=x[...,names.index(name)]
        take=[i for i,n in enumerate(names) if n not in absent]
        return x[...,take], [names[i] for i in take]
    stat, static_names=finish_categories(stat, static_names)
    full_static=np.column_stack([demo,stat]);static_names=['age','age_unknown','gender_F','gender_M','gender_U']+static_names
    smask=np.array([scalable(n) for n in static_names]); scaler=StandardScaler().fit(full_static[is_train][:,smask])
    full_static[:,smask]=scaler.transform(full_static[:,smask])
    final_seq_names=[n for n in seq_names if n not in absent]
    qmask=np.array([scalable(n) for n in final_seq_names])
    qscaler=StandardScaler()
    for start in range(0,len(ids),512):
        block,names=finish_categories(np.array(raw[start:start+512]),seq_names)
        local_train=is_train[start:start+len(block)]; lens=lengths[start:start+len(block)]
        real=np.arange(60)[None,:]<lens[:,None]
        v=block[real & local_train[:,None]]
        if len(v):qscaler.partial_fit(v[:,qmask])
    out=np.lib.format.open_memmap(a.output/'sequence.npy',mode='w+',dtype='float32',shape=(len(ids),60,len(final_seq_names)))
    for start in range(0,len(ids),512):
        block,_=finish_categories(np.array(raw[start:start+512]),seq_names)
        real=np.arange(60)[None,:]<lengths[start:start+len(block),None]
        v=block[real];v[:,qmask]=qscaler.transform(v[:,qmask]);block[real]=v;block[~real]=0
        assert np.isfinite(block).all();out[start:start+len(block)]=block
    out.flush();assert np.isfinite(full_static).all()
    labels=pd.read_csv(source(a.data_dir,'uplift_train'),dtype={'client_id':str}).set_index('client_id').reindex(ids)
    assert labels.index.is_unique and labels[['target','treatment_flg']].isin([0,1]).all().all()
    np.savez(a.output/'customers.npz',client_id=np.array(ids),is_train=is_train,static=full_static.astype(np.float32),lengths=lengths,target=labels.target.to_numpy(dtype='float32'),treatment=labels.treatment_flg.to_numpy(dtype='float32'))
    manifest={'version':'reduced-v1','purpose':'development smoke check' if a.train_limit or a.validation_limit else 'full development inputs','final_test_included':False,'reference':str(REF),'split_sha256':SPLIT_SHA,'train_customers':int(is_train.sum()),'validation_customers':int((~is_train).sum()),'raw_rows_scanned':rows,'selected_product_rows':kept_rows,'sequence_features':final_seq_names,'static_features':static_names,'training_observed_level2':[catalog[i] for i in sorted(observed_train) if i<len(catalog)],'age_median':median,'scaler_fit_population':'selected training customers; sequence scaler uses all retained valid training steps','static_scaled_columns':[n for n,b in zip(static_names,smask) if b],'sequence_scaled_columns':[n for n,b in zip(final_seq_names,qmask) if b],'static_scaler_mean':scaler.mean_.tolist(),'static_scaler_scale':scaler.scale_.tolist(),'sequence_scaler_mean':qscaler.mean_.tolist(),'sequence_scaler_scale':qscaler.scale_.tolist(),'seconds':time.time()-started,'python':platform.python_version()}
    (a.output/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
    del raw; (a.output/'sequence_raw.npy').unlink()
    print(json.dumps({k:manifest[k] for k in ['purpose','train_customers','validation_customers','seconds']}),flush=True)


if __name__=='__main__':main()
'''

# ===== 원문: .local/restart_v1_final_20261105/test_support/preprocessing.py =====
SOURCES['.local/restart_v1_final_20261105/test_support/preprocessing.py'] = '''"""NumPy implementation of baseline_v1.customer; same feature definitions, no new inputs.

The notebooks compare this implementation against the pinned original pandas function.
Integer product/brand/store codes are temporary aggregation keys, never model inputs.
"""
import numpy as np
from pathlib import Path

DAY_NS = 86_400_000_000_000
REF_NS = np.datetime64('2019-03-19T00:00:00', 'ns').astype(np.int64)


def recycle_memmaps(raw, out):
    """Release resident mappings after owned block copies; reopen the same files.

    Call only when no live views into raw/out will be used after this call.
    This changes mapping lifetime, not array values or fitted statistics.
    """
    raw_path = Path(raw.filename); out_path = Path(out.filename)
    raw.flush(); out.flush()
    raw._mmap.close(); out._mmap.close()
    return np.load(raw_path, mmap_mode='r'), np.load(out_path, mmap_mode='r+')


def product_summary(groups, product, brand, own, category, group_count, category_count):
    n = np.bincount(groups, minlength=group_count).astype(float)
    assert (n > 0).all()
    def distinct(values, valid):
        keys = np.column_stack((groups[valid], values[valid]))
        if not len(keys):
            return np.zeros(group_count), np.zeros(group_count)
        unique, counts = np.unique(keys, axis=0, return_counts=True)
        number = np.bincount(unique[:, 0], minlength=group_count)
        top = np.zeros(group_count)
        np.maximum.at(top, unique[:, 0], counts)
        return number, top
    products, _ = distinct(product, np.ones(len(product), dtype=bool))
    brands, top = distinct(brand, brand >= 0)
    known = np.bincount(groups[brand >= 0], minlength=group_count)
    concentration = np.divide(top, known, out=np.zeros(group_count), where=known > 0)
    shares = np.bincount(groups*category_count+category,
                         minlength=group_count*category_count).reshape(group_count, category_count)/n[:, None]
    return np.column_stack((n, products, np.bincount(groups, weights=own, minlength=group_count)/n,
                            brands, concentration, 1-known/n, known == 0, shares))


def customer_arrays(transaction, timestamp, store, amount, points, product, brand, own, category, category_count):
    """Return retained sequence, all-history summary, observed categories, audit counters.

    All arrays refer to one customer's complete observed product rows. timestamp is ns.
    points has the baseline POINTS column order, spent values still negative.
    """
    assert len(transaction) and np.isfinite(amount).all() and np.isfinite(points).all()
    assert (points[:, 2:] <= 0).all() and (timestamp < REF_NS).all()
    assert (store >= 0).all() and np.isin(own, [0, 1]).all()
    _, first, inv = np.unique(transaction, return_index=True, return_inverse=True)
    for values in [timestamp, store, amount, *points.T]:
        assert np.array_equal(values, values[first][inv]), 'Conflicting receipt fields'
    # np.unique orders transaction IDs; stable time sorting retains that tie order.
    receipt = first[np.argsort(timestamp[first], kind='stable')]
    rt = timestamp[receipt]; rs = store[receipt]; ra = amount[receipt]
    rp = points[receipt].astype(float, copy=True); rp[:, 2:] *= -1
    times, group = np.unique(timestamp, return_inverse=True)
    receipt_group = np.searchsorted(times, rt)
    nt = len(times); nr = len(receipt)
    nreceipt = np.bincount(receipt_group, minlength=nt)
    store_min = np.full(nt, np.iinfo(np.int64).max, dtype=np.int64)
    store_max = np.full(nt, -1, dtype=np.int64)
    np.minimum.at(store_min, receipt_group, rs); np.maximum.at(store_max, receipt_group, rs)
    assert np.array_equal(store_min, store_max), 'Multi-store timestamp group requires explicit new policy'
    stores = store_min
    time_points = np.column_stack([np.bincount(receipt_group, weights=rp[:, i], minlength=nt) for i in range(4)])
    time_products = product_summary(group, product, brand, own, category, nt, category_count)
    same = np.r_[False, stores[1:] == stores[:-1]]
    first_flag = np.arange(nt) == 0
    new_store = np.zeros(nt); new_store[np.unique(stores, return_index=True)[1]] = 1
    gaps = np.diff(times).astype(float)/DAY_NS
    assert (gaps > 0).all()
    seq = np.column_stack((np.bincount(receipt_group, weights=ra, minlength=nt), nreceipt,
                           time_points, time_points[:, 2:] > 0, time_products,
                           same, first_flag, new_store, np.r_[0., gaps], first_flag,
                           (REF_NS-times).astype(float)/DAY_NS)).astype(np.float32)
    cutoff = rt[max(0, nr-60)]
    take = times >= cutoff
    kept = seq[take]
    assert 0 < len(kept) <= 60
    receipt_counts = nreceipt[receipt_group]
    comparable = (receipt_counts[1:] == 1) & (receipt_counts[:-1] == 1)
    switches = ((rs[1:] != rs[:-1]) & comparable).sum()
    pvals = rp.sum(axis=0)
    used = (rp[:, 2:] > 0).sum(axis=0)
    all_products = product_summary(np.zeros(len(product), dtype=int), product, brand, own, category, 1, category_count)[0]
    _, store_counts = np.unique(rs, return_counts=True)
    static = [nr, ra.sum(), ra.mean(), ra.max(), ra.std(ddof=0),
              (REF_NS-times[-1])/DAY_NS, (REF_NS-times[0])/DAY_NS, (times[-1]-times[0])/DAY_NS,
              gaps.mean() if len(gaps) else 0., np.median(gaps) if len(gaps) else 0.,
              gaps.std(ddof=0) if len(gaps) else 0., len(gaps), len(gaps) == 0]
    static = np.r_[static, pvals, used, used/nr, used == 0, all_products,
                   len(store_counts), store_counts.max()/nr,
                   switches/comparable.sum() if comparable.any() else 0., not comparable.any()]
    windows = []
    for lo, hi in [(REF_NS-30*DAY_NS, REF_NS), (REF_NS-60*DAY_NS, REF_NS-30*DAY_NS)]:
        mask = (rt >= lo) & (rt < hi)
        windows += [mask.sum(), ra[mask].sum(), not mask.any()]
    static = np.r_[static, windows, windows[0]-windows[3], windows[1]-windows[4]].astype(np.float32)
    audit = {'receipts': nr, 'retained_receipts': int(nreceipt[take].sum()), 'valid_steps': len(kept),
             'tie_groups': int((nreceipt > 1).sum()), 'boundary_extra_receipts': int(nreceipt[take].sum()-min(nr, 60))}
    return kept, static, set(category.tolist()), audit
'''

# ===== 원문: .local/restart_v1_final_20261105/test_support/test_preprocessing.py =====
SOURCES['.local/restart_v1_final_20261105/test_support/test_preprocessing.py'] = '''"""Frozen train-state application only. Never fits preprocessing or a model.

The notebook owns the freeze gate and visible single raw-file scan. This module
reuses the already-verified receipt/customer aggregation and original reference.
"""
from pathlib import Path
import hashlib,json,time,threading,io
import numpy as np
import pandas as pd
import psutil
from sklearn.preprocessing import StandardScaler
from preprocessing import customer_arrays
from original_build_inputs import source,product_names,customer,POINTS,COLS


class HashingReader(io.RawIOBase):
    """Hash original CSV bytes while pandas performs the sole required scan."""
    def __init__(self,stream):
        self.stream=stream;self.digest=hashlib.sha256();self.bytes_read=0
    def readable(self):return True
    def readinto(self,buffer):
        n=self.stream.readinto(buffer)
        if n:self.digest.update(memoryview(buffer)[:n]);self.bytes_read+=n
        return n
    def hexdigest(self):return self.digest.hexdigest()


def sha256(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as s:
        for block in iter(lambda:s.read(8*1024**2),b''):h.update(block)
    return h.hexdigest()


def frozen_scaler(mean,scale):
    """Restore only transform attributes; no fit or partial_fit call."""
    obj=StandardScaler()
    obj.mean_=np.asarray(mean,dtype=np.float64)
    obj.scale_=np.asarray(scale,dtype=np.float64)
    obj.var_=obj.scale_**2
    obj.n_features_in_=len(obj.mean_)
    assert np.isfinite(obj.mean_).all() and (obj.scale_>0).all()
    return obj


class MemoryMonitor:
    def __init__(self,interval=.2):
        self.interval=interval;self.samples=[];self.done=threading.Event()
    def start(self):
        self.process=psutil.Process();self.started=time.perf_counter()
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
                'note':'sampled kernel RSS; includes mmap resident pages, not instantaneous peak or GPU memory'}


class TestInputBuilder:
    def __init__(self,raw_folder,folder,test_ids,manifest):
        self.raw_folder=Path(raw_folder);self.folder=Path(folder)
        self.ids=np.asarray(sorted(test_ids));self.selected=set(self.ids.tolist())
        assert len(self.ids)==40008 and len(self.selected)==40008
        self.pos={x:i for i,x in enumerate(self.ids)};self.meta_train=manifest
        self.folder.mkdir(parents=True,exist_ok=False)
        self.seq_names=list(manifest['sequence_features']);self.static_names=list(manifest['static_features'])
        assert len(self.seq_names)==65 and len(self.static_names)==91
        self.catalog=list(manifest['training_observed_level2'])
        self.cats=['category_share_'+x for x in self.catalog]+['category_share_MISSING','category_share_UNSEEN']
        self.lookup={x:i for i,x in enumerate(self.catalog)}
        self.meta=pd.read_csv(source(self.raw_folder,'products'),usecols=['product_id','level_2','brand_id','is_own_trademark'],dtype={'product_id':str,'level_2':str,'brand_id':str}).set_index('product_id')
        assert self.meta.index.is_unique
        self.brand_codes=pd.factorize(self.meta.brand_id,sort=True)[0]
        cat=self.meta.level_2.map(self.lookup)
        cat=cat.where(self.meta.level_2.notna(),len(self.catalog))
        self.cat_codes=cat.fillna(len(self.catalog)+1).to_numpy(dtype=int)
        self.own_codes=self.meta.is_own_trademark.to_numpy()
        seq_names=['amount','receipt_count','regular_received','express_received','regular_used','express_used','regular_used_flag','express_used_flag']+product_names(self.cats)+['same_store','store_comparison_unknown','new_store','gap_days','first_observed','event_age_days']
        assert seq_names==self.seq_names
        self.static_raw_names=['receipt_count','amount_total','amount_mean','amount_max','amount_std','recency_days','first_observed_age_days','history_span_days','gap_mean','gap_median','gap_std','gap_count','gap_none','regular_received','express_received','regular_used','express_used','regular_use_count','express_use_count','regular_use_share','express_use_share','regular_use_none','express_use_none']+product_names(self.cats)+['unique_stores','dominant_store_share','store_switch_share','store_switch_unknown','recent30_receipts','recent30_amount','recent30_none','previous30_receipts','previous30_amount','previous30_none','delta30_receipts','delta30_amount']
        assert ['age','age_unknown','gender_F','gender_M','gender_U']+self.static_raw_names==self.static_names
        clients=pd.read_csv(source(self.raw_folder,'clients'),usecols=['client_id','age','gender'],dtype={'client_id':str}).set_index('client_id').reindex(self.ids)
        assert clients.gender.isin(['F','M','U']).all()
        ages=pd.to_numeric(clients.age,errors='coerce');good=ages.between(1,110)
        self.demo=np.column_stack([ages.where(good,manifest['age_median']),(~good).astype(float)]+[clients.gender.eq(x).astype(float) for x in ['F','M','U']]).astype(np.float32)
        self.stat=np.zeros((len(self.ids),len(self.static_raw_names)),dtype=np.float32)
        self.lengths=np.zeros(len(self.ids),dtype=np.int16)
        self.seq_path=self.folder/'sequence.npy'
        self.seq=np.lib.format.open_memmap(self.seq_path,mode='w+',dtype='float32',shape=(len(self.ids),60,65))
        self.qmask=np.array([x in manifest['sequence_scaled_columns'] for x in self.seq_names])
        self.smask=np.array([x in manifest['static_scaled_columns'] for x in self.static_names])
        assert [x for x,b in zip(self.seq_names,self.qmask) if b]==manifest['sequence_scaled_columns']
        assert [x for x,b in zip(self.static_names,self.smask) if b]==manifest['static_scaled_columns']
        self.qscaler=frozen_scaler(manifest['sequence_scaler_mean'],manifest['sequence_scaler_scale'])
        self.sscaler=frozen_scaler(manifest['static_scaler_mean'],manifest['static_scaler_scale'])
        self.seen=set();self.selected_product_rows=0;self.comparison_count=0;self.comparison_max_error=0.
        self.audit={n:0 for n in ['customers','receipts','retained_receipts','valid_steps','tie_groups','boundary_extra_receipts']}

    def process(self,d):
        d=d[d.client_id.isin(self.selected)].copy()
        if d.empty:return
        self.selected_product_rows+=len(d)
        pi=self.meta.index.get_indexer(d.product_id);assert (pi>=0).all(),'Unlinked product'
        assert d.store_id.notna().all() and d.transaction_id.notna().all()
        dt=pd.to_datetime(d.transaction_datetime,errors='raise');assert dt.notna().all()
        times=dt.to_numpy(dtype='datetime64[ns]').astype('int64')
        transactions=pd.factorize(d.transaction_id,sort=True)[0];stores=pd.factorize(d.store_id,sort=True)[0]
        amounts=d.purchase_sum.to_numpy(dtype=float);points=d[POINTS].to_numpy(dtype=float)
        brands=self.brand_codes[pi];own=self.own_codes[pi];category=self.cat_codes[pi]
        cids=d.client_id.to_numpy();starts=np.r_[0,np.flatnonzero(cids[1:]!=cids[:-1])+1,len(cids)]
        for left,right in zip(starts[:-1],starts[1:]):
            cid=cids[left];assert cid not in self.seen,'Customer split across processing calls';self.seen.add(cid)
            sl=slice(left,right)
            sequence,summary,codes,counts=customer_arrays(transactions[sl],times[sl],stores[sl],amounts[sl],points[sl],pi[sl],brands[sl],own[sl],category[sl],len(self.cats))
            if self.comparison_count<32 or counts['tie_groups'] or counts['boundary_extra_receipts']:
                original=d.iloc[left:right].copy();original['transaction_datetime']=dt.iloc[left:right]
                original['_cat']=category[sl];original['_brand']=original.product_id.map(self.meta.brand_id);original['_own']=own[sl]
                expected=customer(original,self.cats)
                assert np.allclose(sequence,expected[0],atol=1e-6,rtol=1e-6),'Reference sequence mismatch; raw values suppressed'
                assert np.allclose(summary,expected[1],atol=1e-6,rtol=1e-6),'Reference summary mismatch; raw values suppressed'
                assert codes==expected[2]
                self.comparison_max_error=max(self.comparison_max_error,float(np.abs(sequence-expected[0]).max()),float(np.abs(summary-expected[1]).max()))
                self.comparison_count+=1
            j=self.pos[cid]
            transformed=sequence.copy();transformed[:,self.qmask]=self.qscaler.transform(transformed[:,self.qmask])
            assert np.isfinite(transformed).all()
            self.seq[j]=0;self.seq[j,:len(sequence)]=transformed;self.stat[j]=summary;self.lengths[j]=len(sequence)
            self.audit['customers']+=1
            for name,value in counts.items():self.audit[name]+=value

    def recycle_mapping(self):
        self.seq.flush();self.seq._mmap.close();self.seq=np.load(self.seq_path,mmap_mode='r+')

    def finish(self):
        assert self.seen==self.selected and (self.lengths>0).all() and (self.lengths<=60).all()
        full_static=np.column_stack([self.demo,self.stat])
        full_static[:,self.smask]=self.sscaler.transform(full_static[:,self.smask])
        assert full_static.shape==(40008,91) and np.isfinite(full_static).all()
        # Labels are accessed only after the parent notebook's immutable freeze gate.
        labels=pd.read_csv(source(self.raw_folder,'uplift_train'),dtype={'client_id':str}).set_index('client_id').reindex(self.ids)
        assert labels.index.is_unique and labels[['target','treatment_flg']].isin([0,1]).all().all()
        np.savez(self.folder/'customers.npz',client_id=self.ids,static=full_static.astype(np.float32),lengths=self.lengths,
                 target=labels.target.to_numpy(dtype='float32'),treatment=labels.treatment_flg.to_numpy(dtype='float32'))
        self.seq.flush();self.seq._mmap.close();self.seq=None
        return {'customers':40008,'static_shape':[40008,91],'sequence_shape':[40008,60,65],
                'selected_product_rows':self.selected_product_rows,'aggregation_audit':self.audit,
                'reference_comparison_customers':self.comparison_count,'reference_comparison_max_abs_error':self.comparison_max_error,
                'customer_order_sha256':hashlib.sha256(self.ids.tobytes()).hexdigest(),
                'preprocessing_fit_calls':0,'sequence_padding':'transformed real rows then zero right padding; explicit lengths',
                'training_state_reused_without_refit':True}
'''

# ===== 원문: .local/restart_v1_full_20261105/source/baseline_v1/build_inputs.py =====
SOURCES['.local/restart_v1_full_20261105/source/baseline_v1/build_inputs.py'] = '''"""Reduced baseline v1. Defaults to a small development-only execution check."""
import argparse
import hashlib
import json
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

REF = pd.Timestamp('2019-03-19 00:00:00')
SPLIT_SHA = 'e2a813ca3d73902f656aca44c9e6a548d7f783c2758ea0e6f0d12e972963d26e'
POINTS = ['regular_points_received', 'express_points_received',
          'regular_points_spent', 'express_points_spent']
COLS = ['client_id', 'transaction_id', 'transaction_datetime', 'store_id',
        'product_id', 'purchase_sum'] + POINTS


def source(directory, name):
    for suffix in ['.csv', '.csv.gz']:
        p = directory / (name + suffix)
        if p.exists():
            return p
    raise FileNotFoundError(f'Missing {name}.csv or .csv.gz in {directory}')


def choose(ids, limit):
    ordered = sorted(ids, key=lambda x: (hashlib.sha256(('IV-smoke-v1:' + x).encode()).hexdigest(), x))
    return ordered[:limit] if limit else ordered


def tie_key(cid):
    return hashlib.sha256(('IncrementalValue-tie-v1:' + cid).encode()).hexdigest()


def product_features(d, cat_count):
    n = len(d)
    assert n > 0
    brands = d['_brand'].dropna().value_counts()
    known = int(brands.sum())
    values = [n, d.product_id.nunique(), float(d['_own'].mean()), len(brands),
              float(brands.max() / known) if known else 0.,
              1. - known / n, float(known == 0)]
    shares = np.bincount(d['_cat'].to_numpy(), minlength=cat_count) / n
    return values + shares.tolist()


def product_names(categories):
    return ['product_rows', 'unique_products', 'own_share', 'known_brands',
            'top_known_brand_share', 'unknown_brand_share', 'all_brands_unknown'] + categories


def point_values(r):
    v = r[POINTS].sum().to_numpy(dtype=float)
    v[2:] *= -1
    return v.tolist() + [float(v[2] > 0), float(v[3] > 0)]


def customer(d, categories):
    unique = d.groupby('transaction_id', sort=False)[['purchase_sum', 'transaction_datetime', 'store_id'] + POINTS].nunique(dropna=False)
    if unique.gt(1).any().any():
        raise ValueError('Conflicting receipt fields')
    r = d.drop_duplicates('transaction_id').sort_values(['transaction_datetime', 'transaction_id'])
    assert r.purchase_sum.notna().all() and np.isfinite(r.purchase_sum).all()
    assert r[POINTS].notna().all().all() and np.isfinite(r[POINTS]).all().all()
    assert r[POINTS[2:]].le(0).all().all()
    assert d.store_id.notna().all() and r.transaction_datetime.lt(REF).all()
    groups = list(d.groupby('transaction_datetime', sort=True))
    seq = []; seen_stores = set(); previous_time = None; previous_store = None
    for t, p in groups:
        rr = p.drop_duplicates('transaction_id')
        stores = set(rr.store_id)
        # Current audited source has no multi-store timestamp groups. Fail explicitly.
        if len(stores) != 1:
            raise ValueError('Multi-store timestamp group requires an explicit new policy')
        store = next(iter(stores))
        gap = (t - previous_time).total_seconds() / 86400 if previous_time is not None else 0.
        seq.append([float(rr.purchase_sum.sum()), len(rr)] + point_values(rr) +
                   product_features(p, len(categories)) +
                   [float(previous_store is not None and store == previous_store),
                    float(previous_store is None), float(store not in seen_stores),
                    gap, float(previous_time is None), (REF - t).total_seconds() / 86400])
        seen_stores.update(stores); previous_store = store; previous_time = t
    seq = np.asarray(seq, dtype=np.float32)
    cutoff = r.transaction_datetime.iloc[max(0, len(r) - 60)]
    take = np.array([t >= cutoff for t, _ in groups])
    kept = seq[take]
    assert 0 < len(kept) <= 60
    times = pd.DatetimeIndex([t for t, _ in groups])
    gaps = np.array([(times[i]-times[i-1]).total_seconds()/86400 for i in range(1,len(times))])
    counts = r.groupby('transaction_datetime').transaction_id.transform('size')
    comparable = counts.eq(1) & counts.shift().eq(1) & r.store_id.shift().notna()
    switches = (r.store_id.ne(r.store_id.shift()) & comparable).sum()
    pvals = point_values(r)
    used_counts = [int(r[POINTS[2]].lt(0).sum()), int(r[POINTS[3]].lt(0).sum())]
    static = [len(r), float(r.purchase_sum.sum()), float(r.purchase_sum.mean()),
              float(r.purchase_sum.max()), float(r.purchase_sum.std(ddof=0)),
              (REF - times[-1]).total_seconds() / 86400,
              (REF - times[0]).total_seconds() / 86400,
              (times[-1] - times[0]).total_seconds() / 86400,
              float(gaps.mean()) if len(gaps) else 0.,
              float(np.median(gaps)) if len(gaps) else 0.,
              float(gaps.std(ddof=0)) if len(gaps) else 0., len(gaps), float(len(gaps) == 0)]
    static += pvals[:4] + used_counts + [x / len(r) for x in used_counts] + [float(x == 0) for x in used_counts]
    static += product_features(d, len(categories))
    static += [r.store_id.nunique(), float(r.store_id.value_counts().max() / len(r)),
               float(switches / comparable.sum()) if comparable.any() else 0., float(not comparable.any())]
    windows = []
    for lo, hi in [(REF-pd.Timedelta(days=30), REF), (REF-pd.Timedelta(days=60), REF-pd.Timedelta(days=30))]:
        sub = r[r.transaction_datetime.ge(lo) & r.transaction_datetime.lt(hi)]
        windows += [len(sub), float(sub.purchase_sum.sum()), float(sub.empty)]
    static += windows + [windows[0]-windows[3], windows[1]-windows[4]]
    return kept, np.asarray(static, dtype=np.float32), set(d['_cat'])


def scalable(name):
    return not (name.startswith('category_share_') or name.startswith('gender_') or
                name.endswith('_flag') or name.endswith('_unknown') or name.endswith('_none') or
                name.endswith('_share') or name in {'first_observed', 'new_store', 'same_store'})


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data-dir', type=Path, required=True)
    p.add_argument('--split', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--train-limit', type=int, default=2000)
    p.add_argument('--validation-limit', type=int, default=500)
    a = p.parse_args()
    if a.output.exists():
        raise FileExistsError('Choose a fresh output directory; inputs are never overwritten')
    assert hashlib.sha256(a.split.read_bytes()).hexdigest() == SPLIT_SHA
    splits = pd.read_csv(a.split, dtype=str)
    assert splits.client_id.is_unique and len(splits) == 200039
    train = choose(splits.loc[splits.split.eq('train'), 'client_id'], a.train_limit)
    valid = choose(splits.loc[splits.split.eq('validation'), 'client_id'], a.validation_limit)
    ids = sorted(train + valid); selected = set(ids); train_set = set(train)
    assert not train_set.intersection(valid)
    pos = {x: i for i, x in enumerate(ids)}; is_train = np.array([x in train_set for x in ids])
    assert is_train.any() and (~is_train).any()
    clients = pd.read_csv(source(a.data_dir, 'clients'), usecols=['client_id', 'age', 'gender'], dtype={'client_id':str}).set_index('client_id').reindex(ids)
    assert clients.gender.isin(['F','M','U']).all()
    ages = pd.to_numeric(clients.age, errors='coerce'); good = ages.between(1,110)
    median = float(ages[good & is_train].median()); assert np.isfinite(median)
    demo = np.column_stack([ages.where(good, median), (~good).astype(float)] + [clients.gender.eq(g).astype(float) for g in ['F','M','U']]).astype(np.float32)
    meta = pd.read_csv(source(a.data_dir, 'products'), usecols=['product_id','level_2','brand_id','is_own_trademark'], dtype={'product_id':str,'level_2':str,'brand_id':str}).set_index('product_id')
    assert meta.index.is_unique
    catalog = sorted(meta.level_2.dropna().unique()); lookup = {x:i for i,x in enumerate(catalog)}
    cats = ['category_share_'+x for x in catalog] + ['category_share_MISSING','category_share_UNSEEN']
    seq_names = ['amount','receipt_count','regular_received','express_received','regular_used','express_used','regular_used_flag','express_used_flag'] + product_names(cats) + ['same_store','store_comparison_unknown','new_store','gap_days','first_observed','event_age_days']
    static_names = ['receipt_count','amount_total','amount_mean','amount_max','amount_std','recency_days','first_observed_age_days','history_span_days','gap_mean','gap_median','gap_std','gap_count','gap_none','regular_received','express_received','regular_used','express_used','regular_use_count','express_use_count','regular_use_share','express_use_share','regular_use_none','express_use_none'] + product_names(cats) + ['unique_stores','dominant_store_share','store_switch_share','store_switch_unknown','recent30_receipts','recent30_amount','recent30_none','previous30_receipts','previous30_amount','previous30_none','delta30_receipts','delta30_amount']
    a.output.mkdir(parents=True)
    raw = np.lib.format.open_memmap(a.output/'sequence_raw.npy', mode='w+', dtype='float32', shape=(len(ids),60,len(seq_names))); raw[:]=0
    stat = np.zeros((len(ids),len(static_names)), dtype=np.float32)
    lengths = np.zeros(len(ids), dtype=np.int16); observed_train = set(); seen=set(); rows=0; kept_rows=0; started=time.time()
    def process(d):
        nonlocal kept_rows
        d = d[d.client_id.isin(selected)].copy()
        if d.empty:return
        kept_rows += len(d)
        assert d.product_id.isin(meta.index).all()
        d['transaction_datetime'] = pd.to_datetime(d.transaction_datetime, errors='raise')
        d['_cat'] = d.product_id.map(meta.level_2).map(lookup).fillna(len(catalog)).astype(int)
        d['_brand'] = d.product_id.map(meta.brand_id)
        d['_own'] = d.product_id.map(meta.is_own_trademark)
        assert d['_own'].isin([0,1]).all()
        for cid, group in d.groupby('client_id', sort=False):
            assert cid not in seen; seen.add(cid)
            sequence, summary, codes = customer(group, cats)
            j=pos[cid]; raw[j,:len(sequence)]=sequence;stat[j]=summary;lengths[j]=len(sequence)
            if cid in train_set:observed_train.update(codes)
    carry=None; previous=None
    for chunk in pd.read_csv(source(a.data_dir,'purchases'),usecols=COLS,dtype={x:str for x in ['client_id','transaction_id','transaction_datetime','store_id','product_id']},chunksize=500000):
        rows += len(chunk)
        assert chunk.client_id.is_monotonic_increasing
        if previous is not None:assert previous <= chunk.client_id.iloc[0]
        previous=chunk.client_id.iloc[-1]
        if carry is not None:chunk=pd.concat([carry,chunk],ignore_index=True)
        last=chunk.client_id.iloc[-1]; mask=chunk.client_id.eq(last)
        carry=chunk.loc[mask].copy();process(chunk.loc[~mask])
        if rows % 5000000 == 0:print(json.dumps({'rows_scanned':rows,'selected_customers_done':len(seen)}),flush=True)
    process(carry);assert seen==selected and (lengths>0).all()
    # Remove catalog-only categories and map validation-only codes to UNSEEN.
    absent = [cats[i] for i in range(len(catalog)) if i not in observed_train]
    def finish_categories(x, names):
        names=list(names); unseen=names.index('category_share_UNSEEN')
        for name in absent:x[...,unseen]+=x[...,names.index(name)]
        take=[i for i,n in enumerate(names) if n not in absent]
        return x[...,take], [names[i] for i in take]
    stat, static_names=finish_categories(stat, static_names)
    full_static=np.column_stack([demo,stat]);static_names=['age','age_unknown','gender_F','gender_M','gender_U']+static_names
    smask=np.array([scalable(n) for n in static_names]); scaler=StandardScaler().fit(full_static[is_train][:,smask])
    full_static[:,smask]=scaler.transform(full_static[:,smask])
    final_seq_names=[n for n in seq_names if n not in absent]
    qmask=np.array([scalable(n) for n in final_seq_names])
    qscaler=StandardScaler()
    for start in range(0,len(ids),512):
        block,names=finish_categories(np.array(raw[start:start+512]),seq_names)
        local_train=is_train[start:start+len(block)]; lens=lengths[start:start+len(block)]
        real=np.arange(60)[None,:]<lens[:,None]
        v=block[real & local_train[:,None]]
        if len(v):qscaler.partial_fit(v[:,qmask])
    out=np.lib.format.open_memmap(a.output/'sequence.npy',mode='w+',dtype='float32',shape=(len(ids),60,len(final_seq_names)))
    for start in range(0,len(ids),512):
        block,_=finish_categories(np.array(raw[start:start+512]),seq_names)
        real=np.arange(60)[None,:]<lengths[start:start+len(block),None]
        v=block[real];v[:,qmask]=qscaler.transform(v[:,qmask]);block[real]=v;block[~real]=0
        assert np.isfinite(block).all();out[start:start+len(block)]=block
    out.flush();assert np.isfinite(full_static).all()
    labels=pd.read_csv(source(a.data_dir,'uplift_train'),dtype={'client_id':str}).set_index('client_id').reindex(ids)
    assert labels.index.is_unique and labels[['target','treatment_flg']].isin([0,1]).all().all()
    np.savez(a.output/'customers.npz',client_id=np.array(ids),is_train=is_train,static=full_static.astype(np.float32),lengths=lengths,target=labels.target.to_numpy(dtype='float32'),treatment=labels.treatment_flg.to_numpy(dtype='float32'))
    manifest={'version':'reduced-v1','purpose':'development smoke check' if a.train_limit or a.validation_limit else 'full development inputs','final_test_included':False,'reference':str(REF),'split_sha256':SPLIT_SHA,'train_customers':int(is_train.sum()),'validation_customers':int((~is_train).sum()),'raw_rows_scanned':rows,'selected_product_rows':kept_rows,'sequence_features':final_seq_names,'static_features':static_names,'training_observed_level2':[catalog[i] for i in sorted(observed_train) if i<len(catalog)],'age_median':median,'scaler_fit_population':'selected training customers; sequence scaler uses all retained valid training steps','static_scaled_columns':[n for n,b in zip(static_names,smask) if b],'sequence_scaled_columns':[n for n,b in zip(final_seq_names,qmask) if b],'static_scaler_mean':scaler.mean_.tolist(),'static_scaler_scale':scaler.scale_.tolist(),'sequence_scaler_mean':qscaler.mean_.tolist(),'sequence_scaler_scale':qscaler.scale_.tolist(),'seconds':time.time()-started,'python':platform.python_version()}
    (a.output/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
    del raw; (a.output/'sequence_raw.npy').unlink()
    print(json.dumps({k:manifest[k] for k in ['purpose','train_customers','validation_customers','seconds']}),flush=True)


if __name__=='__main__':main()
'''

# ===== 원문: .local/restart_v1_full_20261105/source/baseline_v1/check_preprocessing.py =====
SOURCES['.local/restart_v1_full_20261105/source/baseline_v1/check_preprocessing.py'] = '''"""Small synthetic checks. They do not measure real customer/model performance."""
import argparse
import io
import json
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from build_inputs import choose, customer, REF
from metrics import evaluate


def main():
    p=argparse.ArgumentParser();p.add_argument('--split',type=Path,required=True);a=p.parse_args()
    split=pd.read_csv(a.split,dtype=str)
    train=choose(split.loc[split.split.eq('train'),'client_id'],2)
    valid=choose(split.loc[split.split.eq('validation'),'client_id'],2)
    with tempfile.TemporaryDirectory() as temp:
        root=Path(temp);data=root/'raw';data.mkdir()
        ids=train+valid
        pd.DataFrame({'client_id':ids,'age':[-1,40,99,20],'gender':['F','M','U','F'],
                      'first_issue_date':['2099-01-01']*4,'first_redeem_date':['2099-01-01']*4}).to_csv(data/'clients.csv',index=False)
        pd.DataFrame({'product_id':['p1','p2','p3'],'level_2':['A','B',None],'brand_id':['known',None,None],
                      'is_own_trademark':[1,0,0]}).to_csv(data/'products.csv',index=False)
        records=[]
        for j,cid in enumerate(ids):
            for k,days in enumerate([10,10,40]):
                for product in [('p1' if cid in train else 'p2'),'p3']:
                    records.append({'client_id':cid,'transaction_id':f'{cid}-{k}',
                                    'transaction_datetime':str(REF-pd.Timedelta(days=days)),
                                    'store_id':'s1','product_id':product,'purchase_sum':100.,
                                    'regular_points_received':2.,'express_points_received':0.,
                                    'regular_points_spent':-10. if k<2 else 0.,'express_points_spent':0.,
                                    'product_quantity':999999})
        pd.DataFrame(records).sort_values('client_id').to_csv(data/'purchases.csv',index=False)
        pd.DataFrame({'client_id':ids,'treatment_flg':[0,1,0,1],'target':[0,1,1,0]}).to_csv(data/'uplift_train.csv',index=False)
        output=root/'inputs'
        subprocess.run([sys.executable,str(Path(__file__).with_name('build_inputs.py')),'--data-dir',str(data),
                        '--split',str(a.split),'--output',str(output),'--train-limit','2','--validation-limit','2'],check=True)
        manifest=json.loads((output/'manifest.json').read_text())
        arrays=np.load(output/'customers.npz');q=np.load(output/'sequence.npy')
        assert manifest['age_median']==40.
        assert manifest['training_observed_level2']==['A']
        assert 'category_share_B' not in manifest['sequence_features']
        assert arrays['lengths'].tolist()==[2]*4
        cats=[i for i,x in enumerate(manifest['sequence_features']) if x.startswith('category_share_')]
        assert np.allclose(q[:,:2,cats].sum(axis=-1),1.)
        assert (q[:,2:]==0).all()
        forbidden=['first_issue','first_redeem','quantity','netto','vendor','segment','alcohol','recent7','recent90']
        assert not any(x in n for x in forbidden for n in manifest['sequence_features']+manifest['static_features'])
        assert not manifest['final_test_included']
        amount_index=manifest['static_features'].index('amount_total')
        scaled_index=manifest['static_scaled_columns'].index('amount_total')
        restored_amount=arrays['static'][:,amount_index]*manifest['static_scaler_scale'][scaled_index]+manifest['static_scaler_mean'][scaled_index]
        assert np.allclose(restored_amount,300.)  # Three receipts, each repeated on two product rows.
        unseen_index=manifest['sequence_features'].index('category_share_UNSEEN')
        assert np.allclose(q[~arrays['is_train'],:2,unseen_index],.5)
        arrays.close()  # Windows keeps the NPZ open until explicitly closed.
        # Changing validation-only numeric values must not change any fitted state.
        c=pd.read_csv(data/'clients.csv',dtype={'client_id':str})
        c.loc[c.client_id.isin(valid),'age']=110
        c.to_csv(data/'clients.csv',index=False)
        v=pd.read_csv(data/'purchases.csv',dtype={'client_id':str})
        v.loc[v.client_id.isin(valid),'purchase_sum']=1000000.
        v.loc[v.client_id.isin(valid),'regular_points_received']=9999.
        v.to_csv(data/'purchases.csv',index=False)
        output2=root/'validation_changed'
        subprocess.run([sys.executable,str(Path(__file__).with_name('build_inputs.py')),'--data-dir',str(data),
                        '--split',str(a.split),'--output',str(output2),'--train-limit','2','--validation-limit','2'],check=True)
        second=json.loads((output2/'manifest.json').read_text())
        for field in ['age_median','training_observed_level2','static_scaler_mean','static_scaler_scale',
                      'sequence_scaler_mean','sequence_scaler_scale']:
            assert manifest[field]==second[field],field
    # Exercise a cutoff splitting a tie: 59 more-recent receipts plus 3 boundary receipts.
    rows=[]
    for i in range(63):
        t=REF-pd.Timedelta(hours=(i+1 if i<59 else 60 if i<62 else 100))
        rows.append({'client_id':'fixture','transaction_id':str(i),'transaction_datetime':t,
                     'store_id':'s','product_id':'p','purchase_sum':1.,'regular_points_received':0.,
                     'express_points_received':0.,'regular_points_spent':0.,'express_points_spent':0.,
                     '_cat':0,'_brand':'b','_own':1})
    frame=pd.DataFrame(rows)
    x,s,_=customer(frame,['category_share_A'])
    x2,s2,_=customer(frame.sample(frac=1,random_state=7),['category_share_A'])
    assert len(x)==60 and x[:,1].sum()==62 and s[0]==63
    assert np.isclose(x[0,-3],40/24) and x[0,-2]==0  # Gap from the truncated older receipt survives.
    assert np.allclose(x,x2) and np.allclose(s,s2)
    boundary=frame.iloc[:3].copy()
    boundary['transaction_datetime']=[REF-pd.Timedelta(days=n) for n in [29,30,60]]
    _,boundary_static,_=customer(boundary,['category_share_A'])
    assert np.allclose(boundary_static[-8:],[2,2,0,1,1,0,1,1])  # Start included: day 30 is recent; day 60 is previous.
    assert np.allclose([(REF-(REF-pd.Timedelta(hours=h))).total_seconds()/86400 for h in [12,24,36]],[.5,1,1.5])
    result=evaluate([str(i) for i in range(10)],[1,0,1,0,1,0,1,0,1,0],
                    [1,0,0,0,0,0,0,0,0,0],np.arange(10,0,-1))
    assert result['selected']==3 and result['uplift_at_30']==.5
    print(json.dumps({'status':'passed','scope':'synthetic preprocessing and metric checks only',
                      'checks':['train-only age/vocabulary/scalers (validation perturbation)','excluded inputs absent','receipt amount counted once through aggregation',
                                'timestamp ties retained and order invariant','padding zeros','60th-receipt boundary inclusion',
                                'fractional days','overall uplift calculation'],
                      'tensorflow_training_executed':False}))


if __name__=='__main__':main()

'''

# ===== 원문: .local/restart_v1_full_20261105/source/baseline_v1/metrics.py =====
SOURCES['.local/restart_v1_full_20261105/source/baseline_v1/metrics.py'] = '''"""Evaluation helpers; no model predictions are treated as observed effects."""
import hashlib
import numpy as np


def evaluate(ids, treatment, target, uplift):
    ids=np.asarray(ids);t=np.asarray(treatment);y=np.asarray(target);u=np.asarray(uplift)
    assert len(ids)==len(t)==len(y)==len(u) and len(set(ids))==len(ids)
    assert np.isfinite(u).all() and np.isin(t,[0,1]).all() and np.isin(y,[0,1]).all()
    k=int(np.floor(.30*len(ids)))
    keys=[hashlib.sha256(('IncrementalValue-tie-v1:'+str(cid)).encode()).hexdigest() for cid in ids]
    order=sorted(range(len(ids)),key=lambda i:(-float(u[i]),keys[i],str(ids[i])))
    selected=np.asarray(order[:k],dtype=int)
    def effect(index):
        tt=t[index];yy=y[index];n1=int((tt==1).sum());n0=int((tt==0).sum())
        if not n1 or not n0:return None,n1,n0
        return float(yy[tt==1].mean()-yy[tt==0].mean()),n1,n0
    tau,n1,n0=effect(selected);overall,_,_=effect(np.arange(len(ids)))
    return {'selected':k,'selected_treated':n1,'selected_control':n0,'uplift_at_30':tau,
            'whole_population_uplift':overall,'selection_gain':tau-overall if tau is not None and overall is not None else None,
            'estimated_additional_buyers':k*tau if tau is not None else None}
'''

# ===== 원문: .local/restart_v1_full_20261105/source/baseline_v1/train_smoke.py =====
SOURCES['.local/restart_v1_full_20261105/source/baseline_v1/train_smoke.py'] = '''"""GRU/MLP execution check. Requires TensorFlow; never reads final test data."""
import argparse
import json
import time
import tracemalloc
from pathlib import Path

import numpy as np
import tensorflow as tf
from metrics import evaluate


@tf.keras.utils.register_keras_serializable(package='IncrementalValue')
def factual_bce(y_true,y_pred):
    t=y_true[:,0];y=y_true[:,1]
    observed=(1.-t)*y_pred[:,0]+t*y_pred[:,1]
    return tf.keras.backend.binary_crossentropy(y,observed)


@tf.keras.utils.register_keras_serializable(package='IncrementalValue')
class LengthMask(tf.keras.layers.Layer):
    def call(self,inputs):
        x,l=inputs
        return tf.sequence_mask(tf.cast(l,tf.int32),maxlen=tf.shape(x)[1])
    def compute_output_shape(self,input_shape):return input_shape[0][:2]


def load_checkpoint(path):
    """Import this module before loading, or call this helper in a fresh process."""
    return tf.keras.models.load_model(path, custom_objects={
        'LengthMask':LengthMask, 'factual_bce':factual_bce,
        'IncrementalValue>LengthMask':LengthMask,
        'IncrementalValue>factual_bce':factual_bce})


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--inputs',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--epochs',type=int,default=3)
    p.add_argument('--patience',type=int,default=10)
    p.add_argument('--batch-size',type=int,default=64)
    p.add_argument('--seed',type=int,default=42)
    a=p.parse_args()
    if a.output.exists():raise FileExistsError('Choose a new output directory')
    try:import tensorflow as tf
    except ImportError:raise SystemExit('TensorFlow is missing. Use the existing DL training environment; no training was run.')
    try:import psutil;process=psutil.Process()
    except ImportError:process=None
    tf.keras.utils.set_random_seed(a.seed)
    try:tf.config.experimental.enable_op_determinism()
    except (AttributeError,RuntimeError):pass
    data=np.load(a.inputs/'customers.npz',allow_pickle=False)
    seq=np.load(a.inputs/'sequence.npy',mmap_mode='r')
    meta=json.loads((a.inputs/'manifest.json').read_text(encoding='utf-8'))
    assert meta['final_test_included'] is False
    tr=data['is_train'];va=~tr;st=data['static'];lengths=data['lengths']
    target=data['target'];treat=data['treatment'];ids=data['client_id']
    assert seq.shape[:2]==(len(st),60) and (lengths>0).all()
    assert set(treat[tr])=={0.,1.} and set(treat[va])=={0.,1.}
    packed=np.column_stack([treat,target]).astype('float32')
    a.output.mkdir(parents=True)

    # Only the factual output receives direct loss for this example.
    for condition in [0,1]:
        pred=tf.Variable([[.2,.8]],dtype=tf.float32)
        with tf.GradientTape() as tape:loss=tf.reduce_mean(factual_bce(tf.constant([[float(condition),1.]]),pred))
        grad=tape.gradient(loss,pred).numpy()
        assert grad[0,1-condition]==0 and grad[0,condition]!=0
    for name in ['mlp','gru']:
        tf.keras.backend.clear_session();tf.keras.utils.set_random_seed(a.seed)
        si=tf.keras.Input(shape=(st.shape[1],),name='customer')
        if name=='gru':
            qi=tf.keras.Input(shape=(None,seq.shape[2]),name='sequence')
            li=tf.keras.Input(shape=(),dtype='int32',name='length')
            mask=LengthMask()([qi,li])
            encoded=tf.keras.layers.GRU(32,name='history_gru')(qi,mask=mask)
            static_encoded=tf.keras.layers.Dense(16,activation='relu')(si)
            h=tf.keras.layers.Concatenate()([encoded,static_encoded])
            inputs=[qi,li,si]
            xtr=[np.asarray(seq[tr]),lengths[tr],st[tr]]
            xva=[np.asarray(seq[va]),lengths[va],st[va]]
        else:
            h=tf.keras.layers.Dense(64,activation='relu')(si)
            inputs=si;xtr=st[tr];xva=st[va]
        h=tf.keras.layers.Dense(32,activation='relu',name='shared_representation')(h)
        heads=[]
        for condition in ['p0','p1']:
            branch=tf.keras.layers.Dense(16,activation='relu',name=condition+'_hidden')(h)
            heads.append(tf.keras.layers.Dense(1,activation='sigmoid',name=condition)(branch))
        model=tf.keras.Model(inputs,tf.keras.layers.Concatenate(name='probabilities')(heads))
        model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=.001),loss=factual_bce)
        factual_branch_checks=[]
        single=[v[:1] for v in xtr] if name=='gru' else xtr[:1]
        for condition in [0,1]:
            with tf.GradientTape() as tape:
                probs=model(single,training=False)
                loss=tf.reduce_mean(factual_bce(tf.constant([[float(condition),1.]]),probs))
            variables=model.trainable_variables
            grads=tape.gradient(loss,variables)
            for head in [0,1]:
                bias=model.get_layer('p'+str(head)).bias
                g=next(g for v,g in zip(variables,grads) if v is bias)
                magnitude=float(tf.reduce_max(tf.abs(g))) if g is not None else 0.
                assert (magnitude>0) if head==condition else (magnitude==0)
            factual_branch_checks.append({'condition':condition,'observed_head_bias_gradient_nonzero':True,
                                           'opposite_head_bias_gradient_zero':True})
        def padding_check():
            if name!='gru':return None
            count=min(16,len(xva[0]));x=xva[0][:count].copy();l=xva[1][:count];s=xva[2][:count]
            original=model([x,l,s],training=False).numpy()
            masked=np.arange(x.shape[1])[None,:]>=l[:,None]
            rng=np.random.default_rng(123);x[masked]=rng.normal(size=x[masked].shape)*100
            changed=model([x,l,s],training=False).numpy()
            extended=np.concatenate([x,np.full((count,7,x.shape[2]),999,dtype='float32')],axis=1)
            longer=model([extended,l,s],training=False).numpy()
            err=float(max(np.abs(original-changed).max(),np.abs(original-longer).max()))
            if err>1e-5:raise ValueError(f'Padding invariance failed: {err}')
            return err
        pre_padding=padding_check()
        folder=a.output/name;folder.mkdir();records=[];memory=[]
        def sample_memory():
            if process is not None:memory.append(int(process.memory_info().rss))
        class Validation(tf.keras.callbacks.Callback):
            def on_epoch_begin(self,epoch,logs=None):self.started=time.perf_counter()
            def on_train_batch_end(self,batch,logs=None):sample_memory()
            def on_epoch_end(self,epoch,logs=None):
                predictions=self.model.predict(xva,batch_size=a.batch_size,verbose=0)
                assert predictions.shape==(int(va.sum()),2) and np.isfinite(predictions).all()
                assert ((predictions>=0)&(predictions<=1)).all()
                score=evaluate(ids[va],treat[va],target[va],predictions[:,1]-predictions[:,0])
                if score['uplift_at_30'] is None:raise ValueError('Selected group lacks treated/control customers; increase smoke validation sample')
                logs['val_uplift30']=score['uplift_at_30']
                row={'epoch':epoch+1,'epoch_including_custom_validation_seconds':time.perf_counter()-self.started,
                     'loss':float(logs['loss']),'val_loss':float(logs['val_loss']),**score}
                records.append(row);sample_memory()
                (folder/'history.json').write_text(json.dumps(records,indent=2),encoding='utf-8')
                print(json.dumps({'model':name,**row}),flush=True)
        checkpoint=tf.keras.callbacks.ModelCheckpoint(str(folder/'best.keras'),monitor='val_uplift30',mode='max',save_best_only=True)
        stop=tf.keras.callbacks.EarlyStopping(monitor='val_uplift30',mode='max',patience=a.patience,min_delta=0,restore_best_weights=True)
        tracemalloc.start();sample_memory();started=time.perf_counter()
        model.fit(xtr,packed[tr],validation_data=(xva,packed[va]),epochs=a.epochs,batch_size=a.batch_size,
                  callbacks=[Validation(),checkpoint,stop],verbose=0,shuffle=True)
        elapsed=time.perf_counter()-started
        _,python_peak=tracemalloc.get_traced_memory();tracemalloc.stop()
        post_padding=padding_check()
        best=min(range(len(records)),key=lambda i:(-records[i]['uplift_at_30'],i))
        in_memory=model.predict(xva,batch_size=a.batch_size,verbose=0)
        model=load_checkpoint(folder/'best.keras')
        restored=model.predict(xva,batch_size=a.batch_size,verbose=0)
        reload_error=float(np.abs(in_memory-restored).max())
        assert np.allclose(in_memory,restored,atol=1e-6,rtol=1e-6)
        reloaded_padding=padding_check()
        reloaded_score=evaluate(ids[va],treat[va],target[va],restored[:,1]-restored[:,0])
        assert np.isclose(reloaded_score['uplift_at_30'],records[best]['uplift_at_30'])
        np.savez(folder/'validation_predictions.npz',client_id=ids[va],p0=restored[:,0],p1=restored[:,1],target=target[va],treatment=treat[va])
        summary={'purpose':'execution check only; not a model selection result','model':name,'seed':a.seed,'tensorflow':tf.__version__,
                 'devices':[str(x) for x in tf.config.list_physical_devices()],
                 'parameters':model.count_params(),'train_customers':int(tr.sum()),'validation_customers':int(va.sum()),
                 'max_epochs':a.epochs,'patience':a.patience,'epochs_run':len(records),'best_epoch':records[best]['epoch'],
                 'total_fit_seconds':elapsed,'sampled_max_process_rss_bytes':max(memory) if memory else None,
                 'python_tracemalloc_peak_bytes':python_peak,'memory_note':'RSS is sampled, not guaranteed peak; tracemalloc excludes most framework/device allocations. GPU memory not measured.',
                 'batch_size':a.batch_size,'checkpoint_reload_max_abs_error':reload_error,'checkpoint_reload_check':'passed',
                 'padding_error_before':pre_padding,'padding_error_after':post_padding,'padding_error_reloaded':reloaded_padding,
                 'factual_gradient_check':'passed for treatment 0 and 1',
                 'factual_branch_checks':factual_branch_checks,
                 'best_validation':records[best],'input_manifest':meta}
        (folder/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    print('Execution checks finished. Do not use these short sampled runs to eliminate other candidates.')


if __name__=='__main__':main()

'''

# ===== 원문: .local/restart_v1_full_20261105/source/smoke_20261105/run_stage.py =====
SOURCES['.local/restart_v1_full_20261105/source/smoke_20261105/run_stage.py'] = '''"""Record exact commands, elapsed wall time, logs and sampled process RSS."""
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
'''

# ===== 원문: .local/restart_v1_full_20261105/source/smoke_20261105/summarize.py =====
SOURCES['.local/restart_v1_full_20261105/source/smoke_20261105/summarize.py'] = '''import hashlib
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
(base/'RESULTS.md').write_text('\\n'.join(lines)+'\\n',encoding='utf-8')
print(json.dumps({'shapes':result['shapes'],'models':result['models'],'build_seconds':stages['build']['wall_seconds'],'build_rss_bytes':stages['build']['sampled_max_process_tree_rss_bytes']},ensure_ascii=False,indent=2))
'''

# ===== 원문: .local/restart_v1_full_20261105/source/smoke_20261105/verify_results.py =====
SOURCES['.local/restart_v1_full_20261105/source/smoke_20261105/verify_results.py'] = '''"""Fresh-process checkpoint reload and actual input/metric integrity checks."""
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd

base=Path(__file__).resolve().parent
root=base.parents[1]
sys.path.insert(0,str(base/'code'))
from train_smoke import load_checkpoint
from metrics import evaluate

data=np.load(base/'inputs/customers.npz',allow_pickle=False)
seq=np.load(base/'inputs/sequence.npy',mmap_mode='r')
meta=json.loads((base/'inputs/manifest.json').read_text(encoding='utf-8'))
split_path=root/'.local/incrementalvalue_inputs/project_inputs/customer_split.csv'
split=pd.read_csv(split_path,dtype=str).set_index('client_id').split
ids=data['client_id'];tr=data['is_train'];va=~tr
assert len(ids)==2500 and tr.sum()==2000 and va.sum()==500 and len(set(ids))==2500
assert (split.loc[ids[tr]]=='train').all() and (split.loc[ids[va]]=='validation').all()
assert not set(ids).intersection(split.index[split.eq('test')])
assert hashlib.sha256(split_path.read_bytes()).hexdigest()==meta['split_sha256']
names=meta['static_features']+meta['sequence_features']
forbidden=['first_issue','first_redeem','quantity','netto','trn_sum','recent7','recent90','level_3','level_4','vendor','segment']
assert not any(w in n for w in forbidden for n in names)
assert not any(n in ['target','treatment_flg','client_id','transaction_id','brand_id','store_id'] for n in names)
assert len(set(meta['static_features']))==len(meta['static_features'])
assert len(set(meta['sequence_features']))==len(meta['sequence_features'])
lengths=data['lengths'];real=np.arange(60)[None,:]<lengths[:,None]
assert np.isfinite(data['static']).all() and np.isfinite(seq).all()
assert (seq[~real]==0).all()
for x,ns in [(data['static'],meta['static_features']),(seq[real],meta['sequence_features'])]:
    idx=[i for i,n in enumerate(ns) if n.startswith('category_share_')]
    assert np.allclose(x[...,idx].sum(axis=-1),1.,atol=1e-6)
scaled=[meta['static_features'].index(n) for n in meta['static_scaled_columns']]
assert np.abs(data['static'][tr][:,scaled].mean(axis=0)).max()<1e-4
scaled_seq=[meta['sequence_features'].index(n) for n in meta['sequence_scaled_columns']]
assert np.abs(seq[real & tr[:,None]][:,scaled_seq].mean(axis=0)).max()<1e-4
model_results={}
for name in ['mlp','gru']:
    folder=base/'runs'/name
    model=load_checkpoint(folder/'best.keras')
    x=[np.asarray(seq[va]),lengths[va],data['static'][va]] if name=='gru' else data['static'][va]
    predictions=model.predict(x,batch_size=64,verbose=0)
    with np.load(folder/'validation_predictions.npz',allow_pickle=False) as saved:
        expected=np.column_stack([saved['p0'],saved['p1']])
        assert np.array_equal(saved['client_id'],ids[va])
        err=float(np.abs(predictions-expected).max())
        assert np.allclose(predictions,expected,atol=1e-6,rtol=1e-6)
    score=evaluate(ids[va],data['treatment'][va],data['target'][va],predictions[:,1]-predictions[:,0])
    # Independent reference calculation of overall selection and factual purchase rates.
    order=sorted(range(500),key=lambda i:(-float(predictions[i,1]-predictions[i,0]),hashlib.sha256(('IncrementalValue-tie-v1:'+str(ids[va][i])).encode()).hexdigest(),str(ids[va][i])))[:150]
    t=data['treatment'][va][order];y=data['target'][va][order]
    manual=float(y[t==1].mean()-y[t==0].mean())
    assert score['selected']==150 and score['uplift_at_30']==manual
    model_results[name]={'fresh_process_reload_max_abs_error':err,'overall_metric_manual_check':'passed',
                         'selected_treated_buyers':int(y[t==1].sum()),'selected_control_buyers':int(y[t==0].sum()),**score}
out={'status':'passed','input_checks':['fixed split hash','2000 train and 500 validation','zero final test customers','forbidden variables absent','unique feature names','finite arrays','zero padded inputs','category shares sum to one','training scaled means near zero'],
     'models':model_results,'sequence_shape':list(seq.shape),'static_shape':list(data['static'].shape),
     'selected_train_ids_sha256':hashlib.sha256('\\n'.join(ids[tr]).encode()).hexdigest(),
     'selected_validation_ids_sha256':hashlib.sha256('\\n'.join(ids[va]).encode()).hexdigest()}
dest=base/'verification.json';assert not dest.exists()
dest.write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(out,ensure_ascii=False,indent=2))
'''

# ===== 원문: .local/restart_v1_full_20261105/support/execute_notebook.py =====
SOURCES['.local/restart_v1_full_20261105/support/execute_notebook.py'] = '''"""Execute visible notebook cells in a real Jupyter kernel; no ML code here.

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
'''

# ===== 원문: .local/restart_v1_full_20261105/support/metrics.py =====
SOURCES['.local/restart_v1_full_20261105/support/metrics.py'] = '''"""Evaluation helpers; no model predictions are treated as observed effects."""
import hashlib
import numpy as np


def evaluate(ids, treatment, target, uplift):
    ids=np.asarray(ids);t=np.asarray(treatment);y=np.asarray(target);u=np.asarray(uplift)
    assert len(ids)==len(t)==len(y)==len(u) and len(set(ids))==len(ids)
    assert np.isfinite(u).all() and np.isin(t,[0,1]).all() and np.isin(y,[0,1]).all()
    k=int(np.floor(.30*len(ids)))
    keys=[hashlib.sha256(('IncrementalValue-tie-v1:'+str(cid)).encode()).hexdigest() for cid in ids]
    order=sorted(range(len(ids)),key=lambda i:(-float(u[i]),keys[i],str(ids[i])))
    selected=np.asarray(order[:k],dtype=int)
    def effect(index):
        tt=t[index];yy=y[index];n1=int((tt==1).sum());n0=int((tt==0).sum())
        if not n1 or not n0:return None,n1,n0
        return float(yy[tt==1].mean()-yy[tt==0].mean()),n1,n0
    tau,n1,n0=effect(selected);overall,_,_=effect(np.arange(len(ids)))
    return {'selected':k,'selected_treated':n1,'selected_control':n0,'uplift_at_30':tau,
            'whole_population_uplift':overall,'selection_gain':tau-overall if tau is not None and overall is not None else None,
            'estimated_additional_buyers':k*tau if tau is not None else None}
'''

# ===== 원문: .local/restart_v1_full_20261105/support/model_objects.py =====
SOURCES['.local/restart_v1_full_20261105/support/model_objects.py'] = '''"""GRU/MLP execution check. Requires TensorFlow; never reads final test data."""
import argparse
import json
import time
import tracemalloc
from pathlib import Path

import numpy as np
import tensorflow as tf
from metrics import evaluate


@tf.keras.utils.register_keras_serializable(package='IncrementalValue')
def factual_bce(y_true,y_pred):
    t=y_true[:,0];y=y_true[:,1]
    observed=(1.-t)*y_pred[:,0]+t*y_pred[:,1]
    return tf.keras.backend.binary_crossentropy(y,observed)


@tf.keras.utils.register_keras_serializable(package='IncrementalValue')
class LengthMask(tf.keras.layers.Layer):
    def call(self,inputs):
        x,l=inputs
        return tf.sequence_mask(tf.cast(l,tf.int32),maxlen=tf.shape(x)[1])
    def compute_output_shape(self,input_shape):return input_shape[0][:2]


def load_checkpoint(path):
    """Import this module before loading, or call this helper in a fresh process."""
    return tf.keras.models.load_model(path, custom_objects={
        'LengthMask':LengthMask, 'factual_bce':factual_bce,
        'IncrementalValue>LengthMask':LengthMask,
        'IncrementalValue>factual_bce':factual_bce})
'''

# ===== 원문: .local/restart_v1_full_20261105/support/preprocessing.py =====
SOURCES['.local/restart_v1_full_20261105/support/preprocessing.py'] = '''"""NumPy implementation of baseline_v1.customer; same feature definitions, no new inputs.

The notebooks compare this implementation against the pinned original pandas function.
Integer product/brand/store codes are temporary aggregation keys, never model inputs.
"""
import numpy as np
from pathlib import Path

DAY_NS = 86_400_000_000_000
REF_NS = np.datetime64('2019-03-19T00:00:00', 'ns').astype(np.int64)


def recycle_memmaps(raw, out):
    """Release resident mappings after owned block copies; reopen the same files.

    Call only when no live views into raw/out will be used after this call.
    This changes mapping lifetime, not array values or fitted statistics.
    """
    raw_path = Path(raw.filename); out_path = Path(out.filename)
    raw.flush(); out.flush()
    raw._mmap.close(); out._mmap.close()
    return np.load(raw_path, mmap_mode='r'), np.load(out_path, mmap_mode='r+')


def product_summary(groups, product, brand, own, category, group_count, category_count):
    n = np.bincount(groups, minlength=group_count).astype(float)
    assert (n > 0).all()
    def distinct(values, valid):
        keys = np.column_stack((groups[valid], values[valid]))
        if not len(keys):
            return np.zeros(group_count), np.zeros(group_count)
        unique, counts = np.unique(keys, axis=0, return_counts=True)
        number = np.bincount(unique[:, 0], minlength=group_count)
        top = np.zeros(group_count)
        np.maximum.at(top, unique[:, 0], counts)
        return number, top
    products, _ = distinct(product, np.ones(len(product), dtype=bool))
    brands, top = distinct(brand, brand >= 0)
    known = np.bincount(groups[brand >= 0], minlength=group_count)
    concentration = np.divide(top, known, out=np.zeros(group_count), where=known > 0)
    shares = np.bincount(groups*category_count+category,
                         minlength=group_count*category_count).reshape(group_count, category_count)/n[:, None]
    return np.column_stack((n, products, np.bincount(groups, weights=own, minlength=group_count)/n,
                            brands, concentration, 1-known/n, known == 0, shares))


def customer_arrays(transaction, timestamp, store, amount, points, product, brand, own, category, category_count):
    """Return retained sequence, all-history summary, observed categories, audit counters.

    All arrays refer to one customer's complete observed product rows. timestamp is ns.
    points has the baseline POINTS column order, spent values still negative.
    """
    assert len(transaction) and np.isfinite(amount).all() and np.isfinite(points).all()
    assert (points[:, 2:] <= 0).all() and (timestamp < REF_NS).all()
    assert (store >= 0).all() and np.isin(own, [0, 1]).all()
    _, first, inv = np.unique(transaction, return_index=True, return_inverse=True)
    for values in [timestamp, store, amount, *points.T]:
        assert np.array_equal(values, values[first][inv]), 'Conflicting receipt fields'
    # np.unique orders transaction IDs; stable time sorting retains that tie order.
    receipt = first[np.argsort(timestamp[first], kind='stable')]
    rt = timestamp[receipt]; rs = store[receipt]; ra = amount[receipt]
    rp = points[receipt].astype(float, copy=True); rp[:, 2:] *= -1
    times, group = np.unique(timestamp, return_inverse=True)
    receipt_group = np.searchsorted(times, rt)
    nt = len(times); nr = len(receipt)
    nreceipt = np.bincount(receipt_group, minlength=nt)
    store_min = np.full(nt, np.iinfo(np.int64).max, dtype=np.int64)
    store_max = np.full(nt, -1, dtype=np.int64)
    np.minimum.at(store_min, receipt_group, rs); np.maximum.at(store_max, receipt_group, rs)
    assert np.array_equal(store_min, store_max), 'Multi-store timestamp group requires explicit new policy'
    stores = store_min
    time_points = np.column_stack([np.bincount(receipt_group, weights=rp[:, i], minlength=nt) for i in range(4)])
    time_products = product_summary(group, product, brand, own, category, nt, category_count)
    same = np.r_[False, stores[1:] == stores[:-1]]
    first_flag = np.arange(nt) == 0
    new_store = np.zeros(nt); new_store[np.unique(stores, return_index=True)[1]] = 1
    gaps = np.diff(times).astype(float)/DAY_NS
    assert (gaps > 0).all()
    seq = np.column_stack((np.bincount(receipt_group, weights=ra, minlength=nt), nreceipt,
                           time_points, time_points[:, 2:] > 0, time_products,
                           same, first_flag, new_store, np.r_[0., gaps], first_flag,
                           (REF_NS-times).astype(float)/DAY_NS)).astype(np.float32)
    cutoff = rt[max(0, nr-60)]
    take = times >= cutoff
    kept = seq[take]
    assert 0 < len(kept) <= 60
    receipt_counts = nreceipt[receipt_group]
    comparable = (receipt_counts[1:] == 1) & (receipt_counts[:-1] == 1)
    switches = ((rs[1:] != rs[:-1]) & comparable).sum()
    pvals = rp.sum(axis=0)
    used = (rp[:, 2:] > 0).sum(axis=0)
    all_products = product_summary(np.zeros(len(product), dtype=int), product, brand, own, category, 1, category_count)[0]
    _, store_counts = np.unique(rs, return_counts=True)
    static = [nr, ra.sum(), ra.mean(), ra.max(), ra.std(ddof=0),
              (REF_NS-times[-1])/DAY_NS, (REF_NS-times[0])/DAY_NS, (times[-1]-times[0])/DAY_NS,
              gaps.mean() if len(gaps) else 0., np.median(gaps) if len(gaps) else 0.,
              gaps.std(ddof=0) if len(gaps) else 0., len(gaps), len(gaps) == 0]
    static = np.r_[static, pvals, used, used/nr, used == 0, all_products,
                   len(store_counts), store_counts.max()/nr,
                   switches/comparable.sum() if comparable.any() else 0., not comparable.any()]
    windows = []
    for lo, hi in [(REF_NS-30*DAY_NS, REF_NS), (REF_NS-60*DAY_NS, REF_NS-30*DAY_NS)]:
        mask = (rt >= lo) & (rt < hi)
        windows += [mask.sum(), ra[mask].sum(), not mask.any()]
    static = np.r_[static, windows, windows[0]-windows[3], windows[1]-windows[4]].astype(np.float32)
    audit = {'receipts': nr, 'retained_receipts': int(nreceipt[take].sum()), 'valid_steps': len(kept),
             'tie_groups': int((nreceipt > 1).sum()), 'boundary_extra_receipts': int(nreceipt[take].sum()-min(nr, 60))}
    return kept, static, set(category.tolist()), audit
'''

# ===== 원문: .local/restart_v1_full_20261105/support/runtime.py =====
SOURCES['.local/restart_v1_full_20261105/support/runtime.py'] = '''"""Bounded batch loading and memory monitoring; model/loss/fit live in notebooks."""
import hashlib
import json
import threading
import time
from pathlib import Path
import numpy as np
import psutil
import tensorflow as tf


class Batches(tf.keras.utils.PyDataset):
    def __init__(self, sequence, static, lengths, labels, indices, model_name, batch_size=64, shuffle=False, seed=42):
        super().__init__(workers=2, use_multiprocessing=False, max_queue_size=2)
        self.sequence = sequence
        self.static = static
        self.lengths = lengths
        self.labels = labels
        self.indices = np.asarray(indices, dtype=np.int64)
        self.order = self.indices.copy()
        self.model_name = model_name
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.seed = seed
        self.epoch = 0
        self._epoch_active = False
        self._set_order()
    def _set_order(self):
        self.order = self.indices.copy()
        if self.shuffle:
            np.random.default_rng(self.seed+self.epoch).shuffle(self.order)
    def __len__(self):
        return (len(self.indices)+self.batch_size-1)//self.batch_size
    def on_epoch_begin(self):
        # Keras starts its enqueuer before this hook. Never mutate order here.
        self._epoch_active = True
    def on_epoch_end(self):
        if self._epoch_active:
            self.epoch += 1
            self._epoch_active = False
            # Keras stops the enqueuer before this hook: safe for next epoch.
            self._set_order()
    def inputs(self, indices):
        if self.model_name == 'mlp':
            return {'customer': self.static[indices]}
        if isinstance(self.sequence, np.memmap):
            # Each worker owns its mapping. Closing it releases resident mappings
            # without touching another prefetch worker or copying the whole file.
            mapping = np.load(self.sequence.filename, mmap_mode='r')
            try:
                values = np.asarray(mapping[indices])
                assert not np.shares_memory(values, mapping)
            finally:
                mapping._mmap.close()
        else:
            values = np.asarray(self.sequence[indices])
        return {'sequence': values,
                'length': self.lengths[indices].astype('int32'), 'customer': self.static[indices]}
    def __getitem__(self, batch):
        take = self.order[batch*self.batch_size:(batch+1)*self.batch_size]
        return self.inputs(take), self.labels[take]


def predict_batches(model, batches):
    # Do not pass the full mmap to TensorFlow. Validation output is only N x 2.
    if not hasattr(model, '_bounded_predict_function'):
        model._bounded_predict_function = tf.function(
            lambda inputs: model(inputs, training=False), reduce_retracing=True)
    predictions = np.empty((len(batches.indices), 2), dtype=np.float32)
    for start in range(0, len(batches.indices), batches.batch_size):
        take = batches.indices[start:start+batches.batch_size]
        predictions[start:start+len(take)] = model._bounded_predict_function(batches.inputs(take)).numpy()
    assert np.isfinite(predictions).all() and ((predictions >= 0) & (predictions <= 1)).all()
    return predictions


def weights_sha256(model):
    h = hashlib.sha256()
    for w in model.get_weights():
        h.update(str(w.shape).encode()); h.update(w.tobytes())
    return h.hexdigest()


class MemoryMonitor:
    """Sample current kernel RSS and system available memory, not GPU/true peak."""
    def __init__(self, interval=.2):
        self.interval = interval; self.samples = []; self.done = threading.Event()
    def start(self):
        self.started = time.perf_counter(); self.process = psutil.Process()
        def sample():
            while not self.done.is_set():
                self.samples.append((time.perf_counter()-self.started, self.process.memory_info().rss,
                                     psutil.virtual_memory().available))
                self.done.wait(self.interval)
        self.thread = threading.Thread(target=sample, daemon=True); self.thread.start()
        return self
    def stop(self):
        self.done.set(); self.thread.join()
        return {'sample_interval_seconds': self.interval, 'samples': len(self.samples),
                'sampled_max_kernel_rss_bytes': max(x[1] for x in self.samples),
                'minimum_available_system_memory_bytes': min(x[2] for x in self.samples),
                'note': 'Sampled RSS includes mmap resident pages, data/framework/kernel. Not guaranteed instantaneous peak. GPU memory not measured.'}


def patience_replay(records, patience):
    best = -np.inf; selected = None; wait = 0; stopped = False
    for row in records:
        if row['uplift_at_30'] > best:
            best = row['uplift_at_30']; selected = row['epoch']; wait = 0
        else:
            wait += 1
        if wait >= patience:
            stopped = True; break
    stop_epoch = row['epoch']
    total = sum(r['epoch_wall_seconds'] for r in records)
    consumed = sum(r['epoch_wall_seconds'] for r in records if r['epoch'] <= stop_epoch)
    return {'patience': patience, 'stop_epoch': stop_epoch, 'stopping_trigger_observed': stopped,
            'selected_epoch': selected, 'uplift_at_30': best, 'consumed_seconds': consumed,
            'saved_seconds_vs_observed': total-consumed,
            'missed_observed_uplift': max(r['uplift_at_30'] for r in records)-best}
'''

# ===== 원문: .local/restart_v1_mlp_seedcheck_20261105/comparison_config.json =====
SOURCES['.local/restart_v1_mlp_seedcheck_20261105/comparison_config.json'] = '''{\r
  "status": "authorized_mlp_additional_seed_repeat_only",\r
  "experiment_id": "mlp_seed_repeat",\r
  "source_commit": "4d665c3384ffb41fdd917de233742433bb3702af",\r
  "inputs": "../restart_v1_full_20261105/inputs",\r
  "previous_run": "../restart_v1_full_20261105",\r
  "first_tuning_run": "../restart_v1_tune1_20261105",\r
  "baseline_run": "../restart_v1_seed42_20261105",\r
  "seeds": [\r
    2026,\r
    3407\r
  ],\r
  "exploratory_seed": 42,\r
  "models": [\r
    "mlp"\r
  ],\r
  "variants": {\r
    "baseline": {\r
      "shared_dropout": 0.0\r
    },\r
    "B": {\r
      "shared_dropout": 0.2\r
    }\r
  },\r
  "mlp_units": 64,\r
  "shared_units": 32,\r
  "branch_units": 16,\r
  "batch_size": 64,\r
  "max_epochs": 50,\r
  "patience": 5,\r
  "min_delta": 0.0,\r
  "learning_rate": 0.001,\r
  "intra_threads": 2,\r
  "inter_threads": 1,\r
  "selected_validation_customers": 12002,\r
  "task_start_utc": "2026-11-05T12:39:59+00:00",\r
  "is_second_tuning": false,\r
  "valid_runs_required": 4\r
}'''

# ===== 원문: .local/restart_v1_mlp_seedcheck_20261105/support/execute_notebook.py =====
SOURCES['.local/restart_v1_mlp_seedcheck_20261105/support/execute_notebook.py'] = '''"""Execute visible notebook cells in a real Jupyter kernel; no ML code here.\r
\r
Retains partial executed notebooks and cell-level execution logs on failure.\r
"""\r
import argparse\r
import hashlib\r
import importlib.metadata\r
import json\r
import os\r
from pathlib import Path\r
import platform\r
import subprocess\r
import sys\r
import threading\r
import time\r
import asyncio\r
\r
import nbformat\r
from nbclient import NotebookClient\r
import psutil\r
\r
if sys.platform == 'win32':\r
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())\r
\r
\r
class StreamingNotebookClient(NotebookClient):\r
    def process_message(self, msg, cell, cell_index):\r
        result = super().process_message(msg, cell, cell_index)\r
        if msg.get('msg_type') == 'stream':\r
            message = msg.get('content', {}).get('text', '')\r
            print(message, end='', flush=True)\r
            nbformat.write(self.nb, output)\r
        return result\r
\r
parser = argparse.ArgumentParser()\r
parser.add_argument('notebook')\r
parser.add_argument('--attempt', default='001')\r
args = parser.parse_args()\r
base = Path(__file__).resolve().parents[1]\r
source = base/'notebooks'/args.notebook\r
output = base/'executed'/(source.stem+'.attempt_'+args.attempt+'.ipynb')\r
output.parent.mkdir(exist_ok=True)\r
log_path = base/'logs'/(source.stem+'_attempt_'+args.attempt+'_execution.json')\r
assert not output.exists() and not log_path.exists(), 'Preserve existing executions; use a new notebook/version.'\r
os.environ['JUPYTER_PATH'] = str(base/'jupyter/share/jupyter')\r
os.environ['JUPYTER_RUNTIME_DIR'] = str(base/'jupyter/runtime')\r
os.environ['IPYTHONDIR'] = str(base/'jupyter/ipython')\r
os.environ['PYTHONIOENCODING'] = 'utf-8'\r
os.environ['MPLCONFIGDIR'] = str(base/'jupyter/matplotlib')\r
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'\r
for key in ['JUPYTER_RUNTIME_DIR', 'IPYTHONDIR', 'MPLCONFIGDIR']:\r
    Path(os.environ[key]).mkdir(parents=True, exist_ok=True)\r
nb = nbformat.read(source, as_version=4)\r
nbformat.validate(nb)\r
source_hash_at_start = hashlib.sha256(source.read_bytes()).hexdigest()\r
support_hashes_at_start = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()\r
                           for p in (base/'support').glob('*.py')}\r
started = time.perf_counter()\r
cell_started = {}\r
cell_logs = []\r
samples = []\r
done = threading.Event()\r
\r
\r
def monitor():\r
    process = psutil.Process()\r
    while not done.is_set():\r
        rss = process.memory_info().rss\r
        for child in process.children(recursive=True):\r
            try:\r
                rss += child.memory_info().rss\r
            except psutil.Error:\r
                pass\r
        samples.append((time.perf_counter()-started, rss, psutil.virtual_memory().available))\r
        done.wait(.2)\r
\r
\r
def on_start(cell, cell_index, **kwargs):\r
    if cell.cell_type == 'code':\r
        cell_started[cell_index] = time.perf_counter()\r
        print(json.dumps({'event': 'cell_start', 'index': cell_index, 'id': cell.id}), flush=True)\r
\r
\r
def on_executed(cell, cell_index, **kwargs):\r
    cell_logs.append({'index': cell_index, 'id': cell.id, 'execution_count': cell.execution_count,\r
                      'seconds': time.perf_counter()-cell_started[cell_index],\r
                      'error': any(o.output_type == 'error' for o in cell.outputs)})\r
    nbformat.write(nb, output)\r
    print(json.dumps({'event': 'cell_complete', **cell_logs[-1]}), flush=True)\r
\r
\r
thread = threading.Thread(target=monitor, daemon=True)\r
thread.start()\r
success = False\r
failure = None\r
try:\r
    client = StreamingNotebookClient(nb, timeout=None, kernel_name='incrementalvalue-comparison',\r
                            resources={'metadata': {'path': str(base)}},\r
                            record_timing=True, on_cell_execute=on_start,\r
                            on_cell_executed=on_executed)\r
    client.execute()\r
    success = True\r
except Exception as exc:\r
    failure = repr(exc)\r
    raise\r
finally:\r
    done.set(); thread.join()\r
    nbformat.write(nb, output)\r
    record = {'status': 'passed' if success else 'failed', 'failure': failure,\r
              'source_notebook': str(source), 'executed_notebook': str(output),\r
              'source_sha256': source_hash_at_start,\r
              'source_sha256_at_end': hashlib.sha256(source.read_bytes()).hexdigest(),\r
              'support_sha256_at_start': support_hashes_at_start,\r
              'command': [sys.executable, str(Path(__file__).resolve()), args.notebook, '--attempt', args.attempt],\r
              'command_windows': subprocess.list2cmdline([sys.executable, str(Path(__file__).resolve()), args.notebook, '--attempt', args.attempt]),\r
              'cwd': str(Path.cwd()), 'python': sys.version, 'executable': sys.executable,\r
              'platform': platform.platform(), 'wall_seconds': time.perf_counter()-started,\r
              'packages': {p: importlib.metadata.version(p) for p in ['numpy', 'pandas', 'tensorflow', 'keras', 'scikit-learn', 'psutil', 'nbclient', 'nbformat', 'ipykernel']},\r
              'sampled_max_runner_and_kernel_tree_rss_bytes': max(s[1] for s in samples),\r
              'minimum_available_system_memory_bytes': min(s[2] for s in samples),\r
              'memory_note': '0.2 second sampling. Includes execution runner and kernel/process descendants, mmap pages and framework. Shared pages may be counted multiple times. Not true peak or GPU memory.',\r
              'cells': cell_logs, 'source_commit': json.loads((base/'comparison_config.json').read_text())['source_commit']}\r
    log_path.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding='utf-8')\r
    ledger = []\r
    for file in sorted((base/'logs').glob('*execution.json')):\r
        item = json.loads(file.read_text(encoding='utf-8'))\r
        excluded = False\r
        ledger.append({'log': file.name, 'notebook': Path(item['source_notebook']).name,\r
                       'status': 'excluded' if excluded else item['status'],\r
                       'wall_seconds': item['wall_seconds']})\r
    (base/'execution_cost_ledger.json').write_text(json.dumps({\r
        'total_notebook_wall_seconds_including_failed_and_excluded': sum(x['wall_seconds'] for x in ledger),\r
        'note': 'Sum of actual notebook execution wall time including kernels, checks, reload, failed/excluded attempts. Excludes authoring, package install and publication time.',\r
        'runs': ledger}, ensure_ascii=False, indent=2), encoding='utf-8')\r
    print(json.dumps({'status': record['status'], 'wall_seconds': record['wall_seconds'], 'executed': str(output)}), flush=True)\r
'''

# ===== 원문: .local/restart_v1_mlp_seedcheck_20261105/support/metrics.py =====
SOURCES['.local/restart_v1_mlp_seedcheck_20261105/support/metrics.py'] = '''"""Evaluation helpers; no model predictions are treated as observed effects."""
import hashlib
import numpy as np


def evaluate(ids, treatment, target, uplift):
    ids=np.asarray(ids);t=np.asarray(treatment);y=np.asarray(target);u=np.asarray(uplift)
    assert len(ids)==len(t)==len(y)==len(u) and len(set(ids))==len(ids)
    assert np.isfinite(u).all() and np.isin(t,[0,1]).all() and np.isin(y,[0,1]).all()
    k=int(np.floor(.30*len(ids)))
    keys=[hashlib.sha256(('IncrementalValue-tie-v1:'+str(cid)).encode()).hexdigest() for cid in ids]
    order=sorted(range(len(ids)),key=lambda i:(-float(u[i]),keys[i],str(ids[i])))
    selected=np.asarray(order[:k],dtype=int)
    def effect(index):
        tt=t[index];yy=y[index];n1=int((tt==1).sum());n0=int((tt==0).sum())
        if not n1 or not n0:return None,n1,n0
        return float(yy[tt==1].mean()-yy[tt==0].mean()),n1,n0
    tau,n1,n0=effect(selected);overall,_,_=effect(np.arange(len(ids)))
    return {'selected':k,'selected_treated':n1,'selected_control':n0,'uplift_at_30':tau,
            'whole_population_uplift':overall,'selection_gain':tau-overall if tau is not None and overall is not None else None,
            'estimated_additional_buyers':k*tau if tau is not None else None}
'''

# ===== 원문: .local/restart_v1_mlp_seedcheck_20261105/support/model_objects.py =====
SOURCES['.local/restart_v1_mlp_seedcheck_20261105/support/model_objects.py'] = '''import tensorflow as tf\r
@tf.keras.utils.register_keras_serializable(package='IncrementalValueComparison')\r
def factual_bce(y_true,y_pred):\r
    t=y_true[:,0];y=y_true[:,1]\r
    observed=(1.-t)*y_pred[:,0]+t*y_pred[:,1]\r
    return tf.keras.backend.binary_crossentropy(y,observed)\r
def load_checkpoint(path):\r
    return tf.keras.models.load_model(path,custom_objects={'factual_bce':factual_bce,'IncrementalValueComparison>factual_bce':factual_bce})\r
'''

# ===== 원문: .local/restart_v1_mlp_seedcheck_20261105/support/protocol.py =====
SOURCES['.local/restart_v1_mlp_seedcheck_20261105/support/protocol.py'] = '''"""Input/protocol identity only; model and training code remain in notebooks."""
import hashlib
import json
from pathlib import Path
import nbformat


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8*1024**2), b''):
            h.update(block)
    return h.hexdigest()


def input_identity(inputs):
    return {p.name: {'sha256': sha256(p), 'bytes': p.stat().st_size,
                     'mtime_ns': p.stat().st_mtime_ns}
            for p in [inputs/'manifest.json', inputs/'customers.npz', inputs/'sequence.npy']}


def verify_lock(root, inputs):
    lock = json.loads((root/'readiness/input_lock.json').read_text())
    assert lock['status'] == 'passed'
    for name, expected in lock['files'].items():
        path = inputs/name
        assert path.stat().st_size == expected['bytes'], name
        assert path.stat().st_mtime_ns == expected['mtime_ns'], name+' changed; rerun input check'
        if name != 'sequence.npy':
            assert sha256(path) == expected['sha256'], name
    # The large read-only mmap was hashed by 01_input_check. Detect changes by size/mtime here.
    return lock


def protocol_identity(root):
    config = json.loads((root/'comparison_config.json').read_text())
    files = {p.name: sha256(p) for p in (root/'support').glob('*.py')
             if p.name not in ['build_notebooks.py', 'execute_notebook.py']}
    notebooks = {}
    for p in sorted((root/'notebooks').glob('1*_train_*.ipynb')):
        nb = nbformat.read(p, 4)
        source = '\\n'.join(c.source for c in nb.cells if c.cell_type == 'code'
                           and 'run-selector' not in c.metadata.get('tags', []))
        notebooks[p.name] = hashlib.sha256(source.encode()).hexdigest()
    lock = json.loads((root/'readiness/input_lock.json').read_text())
    payload = {'config': config, 'support_sha256': files, 'notebook_code_sha256': notebooks,
               'input_sha256': {k: v['sha256'] for k, v in lock['files'].items()}}
    payload['sha256'] = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
    return payload
'''

# ===== 원문: .local/restart_v1_mlp_seedcheck_20261105/support/runtime.py =====
SOURCES['.local/restart_v1_mlp_seedcheck_20261105/support/runtime.py'] = '''"""Bounded batch loading and memory monitoring; model/loss/fit live in notebooks."""
import hashlib
import json
import threading
import time
from pathlib import Path
import numpy as np
import psutil
import tensorflow as tf


class Batches(tf.keras.utils.PyDataset):
    def __init__(self, sequence, static, lengths, labels, indices, model_name, batch_size=64, shuffle=False, seed=42):
        super().__init__(workers=2, use_multiprocessing=False, max_queue_size=2)
        self.sequence = sequence
        self.static = static
        self.lengths = lengths
        self.labels = labels
        self.indices = np.asarray(indices, dtype=np.int64)
        self.order = self.indices.copy()
        self.model_name = model_name
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.seed = seed
        self.epoch = 0
        self._epoch_active = False
        self._set_order()
    def _set_order(self):
        self.order = self.indices.copy()
        if self.shuffle:
            np.random.default_rng(self.seed+self.epoch).shuffle(self.order)
    def __len__(self):
        return (len(self.indices)+self.batch_size-1)//self.batch_size
    def on_epoch_begin(self):
        # Keras starts its enqueuer before this hook. Never mutate order here.
        self._epoch_active = True
    def on_epoch_end(self):
        if self._epoch_active:
            self.epoch += 1
            self._epoch_active = False
            # Keras stops the enqueuer before this hook: safe for next epoch.
            self._set_order()
    def inputs(self, indices):
        if self.model_name == 'mlp':
            return {'customer': self.static[indices]}
        if isinstance(self.sequence, np.memmap):
            # Each worker owns its mapping. Closing it releases resident mappings
            # without touching another prefetch worker or copying the whole file.
            mapping = np.load(self.sequence.filename, mmap_mode='r')
            try:
                values = np.asarray(mapping[indices])
                assert not np.shares_memory(values, mapping)
            finally:
                mapping._mmap.close()
        else:
            values = np.asarray(self.sequence[indices])
        return {'sequence': values,
                'length': self.lengths[indices].astype('int32'), 'customer': self.static[indices]}
    def __getitem__(self, batch):
        take = self.order[batch*self.batch_size:(batch+1)*self.batch_size]
        return self.inputs(take), self.labels[take]


def predict_batches(model, batches):
    # Do not pass the full mmap to TensorFlow. Validation output is only N x 2.
    if not hasattr(model, '_bounded_predict_function'):
        model._bounded_predict_function = tf.function(
            lambda inputs: model(inputs, training=False), reduce_retracing=True)
    predictions = np.empty((len(batches.indices), 2), dtype=np.float32)
    for start in range(0, len(batches.indices), batches.batch_size):
        take = batches.indices[start:start+batches.batch_size]
        predictions[start:start+len(take)] = model._bounded_predict_function(batches.inputs(take)).numpy()
    assert np.isfinite(predictions).all() and ((predictions >= 0) & (predictions <= 1)).all()
    return predictions


def weights_sha256(model):
    h = hashlib.sha256()
    for w in model.get_weights():
        h.update(str(w.shape).encode()); h.update(w.tobytes())
    return h.hexdigest()


class MemoryMonitor:
    """Sample current kernel RSS and system available memory, not GPU/true peak."""
    def __init__(self, interval=.2):
        self.interval = interval; self.samples = []; self.done = threading.Event()
    def start(self):
        self.started = time.perf_counter(); self.process = psutil.Process()
        def sample():
            while not self.done.is_set():
                self.samples.append((time.perf_counter()-self.started, self.process.memory_info().rss,
                                     psutil.virtual_memory().available))
                self.done.wait(self.interval)
        self.thread = threading.Thread(target=sample, daemon=True); self.thread.start()
        return self
    def stop(self):
        self.done.set(); self.thread.join()
        return {'sample_interval_seconds': self.interval, 'samples': len(self.samples),
                'sampled_max_kernel_rss_bytes': max(x[1] for x in self.samples),
                'minimum_available_system_memory_bytes': min(x[2] for x in self.samples),
                'note': 'Sampled RSS includes mmap resident pages, data/framework/kernel. Not guaranteed instantaneous peak. GPU memory not measured.'}


def patience_replay(records, patience):
    best = -np.inf; selected = None; wait = 0; stopped = False
    for row in records:
        if row['uplift_at_30'] > best:
            best = row['uplift_at_30']; selected = row['epoch']; wait = 0
        else:
            wait += 1
        if wait >= patience:
            stopped = True; break
    stop_epoch = row['epoch']
    total = sum(r['epoch_wall_seconds'] for r in records)
    consumed = sum(r['epoch_wall_seconds'] for r in records if r['epoch'] <= stop_epoch)
    return {'patience': patience, 'stop_epoch': stop_epoch, 'stopping_trigger_observed': stopped,
            'selected_epoch': selected, 'uplift_at_30': best, 'consumed_seconds': consumed,
            'saved_seconds_vs_observed': total-consumed,
            'missed_observed_uplift': max(r['uplift_at_30'] for r in records)-best}
'''

# ===== 원문: .local/restart_v1_seed42_20261105/comparison_config.json =====
SOURCES['.local/restart_v1_seed42_20261105/comparison_config.json'] = '''{\r
  "status": "authorized_seed42_baseline_only",\r
  "experiment_id": "baseline7_seed42_p5",\r
  "source_commit": "ffce1f3f650f4384f785c8b89570408c34a9e802",\r
  "inputs": "../restart_v1_full_20261105/inputs",\r
  "previous_run": "../restart_v1_full_20261105",\r
  "seeds": [\r
    42\r
  ],\r
  "models": [\r
    "mlp",\r
    "simplernn",\r
    "lstm",\r
    "gru",\r
    "bilstm",\r
    "cnn1d",\r
    "tcn"\r
  ],\r
  "patience": 5,\r
  "max_epochs": 50,\r
  "cost_epochs": 2,\r
  "batch_size": 64,\r
  "min_delta": 0.0,\r
  "learning_rate": 0.001,\r
  "intra_threads": 2,\r
  "inter_threads": 1,\r
  "recurrent_units": 32,\r
  "mlp_units": 64,\r
  "static_units": 16,\r
  "shared_units": 32,\r
  "branch_units": 16,\r
  "conv_filters": 32,\r
  "conv_kernel": 3,\r
  "cnn_layers": 2,\r
  "tcn_dilations": [\r
    1,\r
    2,\r
    4\r
  ],\r
  "tcn_convs_per_block": 2,\r
  "normalization": "none",\r
  "checkpoint_metric": "overall_uplift_at_30",\r
  "selected_validation_customers": 12002\r
}'''

# ===== 원문: .local/restart_v1_seed42_20261105/support/execute_notebook.py =====
SOURCES['.local/restart_v1_seed42_20261105/support/execute_notebook.py'] = '''"""Execute visible notebook cells in a real Jupyter kernel; no ML code here.\r
\r
Retains partial executed notebooks and cell-level execution logs on failure.\r
"""\r
import argparse\r
import hashlib\r
import importlib.metadata\r
import json\r
import os\r
from pathlib import Path\r
import platform\r
import subprocess\r
import sys\r
import threading\r
import time\r
import asyncio\r
\r
import nbformat\r
from nbclient import NotebookClient\r
import psutil\r
\r
if sys.platform == 'win32':\r
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())\r
\r
\r
class StreamingNotebookClient(NotebookClient):\r
    def process_message(self, msg, cell, cell_index):\r
        result = super().process_message(msg, cell, cell_index)\r
        if msg.get('msg_type') == 'stream':\r
            message = msg.get('content', {}).get('text', '')\r
            print(message, end='', flush=True)\r
            nbformat.write(self.nb, output)\r
        return result\r
\r
parser = argparse.ArgumentParser()\r
parser.add_argument('notebook')\r
parser.add_argument('--attempt', default='001')\r
args = parser.parse_args()\r
base = Path(__file__).resolve().parents[1]\r
source = base/'notebooks'/args.notebook\r
output = base/'executed'/(source.stem+'.attempt_'+args.attempt+'.ipynb')\r
output.parent.mkdir(exist_ok=True)\r
log_path = base/'logs'/(source.stem+'_attempt_'+args.attempt+'_execution.json')\r
assert not output.exists() and not log_path.exists(), 'Preserve existing executions; use a new notebook/version.'\r
os.environ['JUPYTER_PATH'] = str(base/'jupyter/share/jupyter')\r
os.environ['JUPYTER_RUNTIME_DIR'] = str(base/'jupyter/runtime')\r
os.environ['IPYTHONDIR'] = str(base/'jupyter/ipython')\r
os.environ['PYTHONIOENCODING'] = 'utf-8'\r
os.environ['MPLCONFIGDIR'] = str(base/'jupyter/matplotlib')\r
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'\r
for key in ['JUPYTER_RUNTIME_DIR', 'IPYTHONDIR', 'MPLCONFIGDIR']:\r
    Path(os.environ[key]).mkdir(parents=True, exist_ok=True)\r
nb = nbformat.read(source, as_version=4)\r
nbformat.validate(nb)\r
source_hash_at_start = hashlib.sha256(source.read_bytes()).hexdigest()\r
support_hashes_at_start = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()\r
                           for p in (base/'support').glob('*.py')}\r
started = time.perf_counter()\r
cell_started = {}\r
cell_logs = []\r
samples = []\r
done = threading.Event()\r
\r
\r
def monitor():\r
    process = psutil.Process()\r
    while not done.is_set():\r
        rss = process.memory_info().rss\r
        for child in process.children(recursive=True):\r
            try:\r
                rss += child.memory_info().rss\r
            except psutil.Error:\r
                pass\r
        samples.append((time.perf_counter()-started, rss, psutil.virtual_memory().available))\r
        done.wait(.2)\r
\r
\r
def on_start(cell, cell_index, **kwargs):\r
    if cell.cell_type == 'code':\r
        cell_started[cell_index] = time.perf_counter()\r
        print(json.dumps({'event': 'cell_start', 'index': cell_index, 'id': cell.id}), flush=True)\r
\r
\r
def on_executed(cell, cell_index, **kwargs):\r
    cell_logs.append({'index': cell_index, 'id': cell.id, 'execution_count': cell.execution_count,\r
                      'seconds': time.perf_counter()-cell_started[cell_index],\r
                      'error': any(o.output_type == 'error' for o in cell.outputs)})\r
    nbformat.write(nb, output)\r
    print(json.dumps({'event': 'cell_complete', **cell_logs[-1]}), flush=True)\r
\r
\r
thread = threading.Thread(target=monitor, daemon=True)\r
thread.start()\r
success = False\r
failure = None\r
try:\r
    client = StreamingNotebookClient(nb, timeout=None, kernel_name='incrementalvalue-comparison',\r
                            resources={'metadata': {'path': str(base)}},\r
                            record_timing=True, on_cell_execute=on_start,\r
                            on_cell_executed=on_executed)\r
    client.execute()\r
    success = True\r
except Exception as exc:\r
    failure = repr(exc)\r
    raise\r
finally:\r
    done.set(); thread.join()\r
    nbformat.write(nb, output)\r
    record = {'status': 'passed' if success else 'failed', 'failure': failure,\r
              'source_notebook': str(source), 'executed_notebook': str(output),\r
              'source_sha256': source_hash_at_start,\r
              'source_sha256_at_end': hashlib.sha256(source.read_bytes()).hexdigest(),\r
              'support_sha256_at_start': support_hashes_at_start,\r
              'command': [sys.executable, str(Path(__file__).resolve()), args.notebook, '--attempt', args.attempt],\r
              'command_windows': subprocess.list2cmdline([sys.executable, str(Path(__file__).resolve()), args.notebook, '--attempt', args.attempt]),\r
              'cwd': str(Path.cwd()), 'python': sys.version, 'executable': sys.executable,\r
              'platform': platform.platform(), 'wall_seconds': time.perf_counter()-started,\r
              'packages': {p: importlib.metadata.version(p) for p in ['numpy', 'pandas', 'tensorflow', 'keras', 'scikit-learn', 'psutil', 'nbclient', 'nbformat', 'ipykernel']},\r
              'sampled_max_runner_and_kernel_tree_rss_bytes': max(s[1] for s in samples),\r
              'minimum_available_system_memory_bytes': min(s[2] for s in samples),\r
              'memory_note': '0.2 second sampling. Includes execution runner and kernel/process descendants, mmap pages and framework. Shared pages may be counted multiple times. Not true peak or GPU memory.',\r
              'cells': cell_logs, 'source_commit': json.loads((base/'comparison_config.json').read_text())['source_commit']}\r
    log_path.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding='utf-8')\r
    ledger = []\r
    for file in sorted((base/'logs').glob('*execution.json')):\r
        item = json.loads(file.read_text(encoding='utf-8'))\r
        excluded = False\r
        ledger.append({'log': file.name, 'notebook': Path(item['source_notebook']).name,\r
                       'status': 'excluded' if excluded else item['status'],\r
                       'wall_seconds': item['wall_seconds']})\r
    (base/'execution_cost_ledger.json').write_text(json.dumps({\r
        'total_notebook_wall_seconds_including_failed_and_excluded': sum(x['wall_seconds'] for x in ledger),\r
        'note': 'Sum of actual notebook execution wall time including kernels, checks, reload, failed/excluded attempts. Excludes authoring, package install and publication time.',\r
        'runs': ledger}, ensure_ascii=False, indent=2), encoding='utf-8')\r
    print(json.dumps({'status': record['status'], 'wall_seconds': record['wall_seconds'], 'executed': str(output)}), flush=True)\r
'''

# ===== 원문: .local/restart_v1_seed42_20261105/support/metrics.py =====
SOURCES['.local/restart_v1_seed42_20261105/support/metrics.py'] = '''"""Evaluation helpers; no model predictions are treated as observed effects."""
import hashlib
import numpy as np


def evaluate(ids, treatment, target, uplift):
    ids=np.asarray(ids);t=np.asarray(treatment);y=np.asarray(target);u=np.asarray(uplift)
    assert len(ids)==len(t)==len(y)==len(u) and len(set(ids))==len(ids)
    assert np.isfinite(u).all() and np.isin(t,[0,1]).all() and np.isin(y,[0,1]).all()
    k=int(np.floor(.30*len(ids)))
    keys=[hashlib.sha256(('IncrementalValue-tie-v1:'+str(cid)).encode()).hexdigest() for cid in ids]
    order=sorted(range(len(ids)),key=lambda i:(-float(u[i]),keys[i],str(ids[i])))
    selected=np.asarray(order[:k],dtype=int)
    def effect(index):
        tt=t[index];yy=y[index];n1=int((tt==1).sum());n0=int((tt==0).sum())
        if not n1 or not n0:return None,n1,n0
        return float(yy[tt==1].mean()-yy[tt==0].mean()),n1,n0
    tau,n1,n0=effect(selected);overall,_,_=effect(np.arange(len(ids)))
    return {'selected':k,'selected_treated':n1,'selected_control':n0,'uplift_at_30':tau,
            'whole_population_uplift':overall,'selection_gain':tau-overall if tau is not None and overall is not None else None,
            'estimated_additional_buyers':k*tau if tau is not None else None}
'''

# ===== 원문: .local/restart_v1_seed42_20261105/support/model_objects.py =====
SOURCES['.local/restart_v1_seed42_20261105/support/model_objects.py'] = '''"""Serialization objects; the same definitions are shown in each training notebook."""
import tensorflow as tf


@tf.keras.utils.register_keras_serializable(package='IncrementalValueComparison')
def factual_bce(y_true, y_pred):
    t = y_true[:, 0]; y = y_true[:, 1]
    observed = (1-t)*y_pred[:, 0]+t*y_pred[:, 1]
    return tf.keras.backend.binary_crossentropy(y, observed)


@tf.keras.utils.register_keras_serializable(package='IncrementalValueComparison')
class LengthMask(tf.keras.layers.Layer):
    def call(self, inputs):
        sequence, lengths = inputs
        return tf.sequence_mask(tf.cast(lengths, tf.int32), maxlen=tf.shape(sequence)[1])
    def compute_output_shape(self, input_shape):
        return input_shape[0][:2]


@tf.keras.utils.register_keras_serializable(package='IncrementalValueComparison')
class ApplyLengthMask(tf.keras.layers.Layer):
    def call(self, inputs):
        sequence, lengths = inputs
        mask = tf.sequence_mask(tf.cast(lengths, tf.int32), maxlen=tf.shape(sequence)[1])
        return tf.where(mask[:, :, None], sequence, tf.zeros_like(sequence))
    def compute_output_shape(self, input_shape):
        return input_shape[0]


@tf.keras.utils.register_keras_serializable(package='IncrementalValueComparison')
class MaskedMean(tf.keras.layers.Layer):
    def call(self, inputs):
        sequence, lengths = inputs
        mask = tf.sequence_mask(tf.cast(lengths, tf.int32), maxlen=tf.shape(sequence)[1])
        clean = tf.where(mask[:, :, None], sequence, tf.zeros_like(sequence))
        return tf.reduce_sum(clean, axis=1)/tf.cast(lengths[:, None], sequence.dtype)
    def compute_output_shape(self, input_shape):
        return (input_shape[0][0], input_shape[0][2])


def load_checkpoint(path):
    objects = {'factual_bce': factual_bce, 'LengthMask': LengthMask,
               'ApplyLengthMask': ApplyLengthMask, 'MaskedMean': MaskedMean}
    objects.update({'IncrementalValueComparison>'+k: v for k, v in list(objects.items())})
    return tf.keras.models.load_model(path, custom_objects=objects)
'''

# ===== 원문: .local/restart_v1_seed42_20261105/support/protocol.py =====
SOURCES['.local/restart_v1_seed42_20261105/support/protocol.py'] = '''"""Input/protocol identity only; model and training code remain in notebooks."""
import hashlib
import json
from pathlib import Path
import nbformat


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8*1024**2), b''):
            h.update(block)
    return h.hexdigest()


def input_identity(inputs):
    return {p.name: {'sha256': sha256(p), 'bytes': p.stat().st_size,
                     'mtime_ns': p.stat().st_mtime_ns}
            for p in [inputs/'manifest.json', inputs/'customers.npz', inputs/'sequence.npy']}


def verify_lock(root, inputs):
    lock = json.loads((root/'readiness/input_lock.json').read_text())
    assert lock['status'] == 'passed'
    for name, expected in lock['files'].items():
        path = inputs/name
        assert path.stat().st_size == expected['bytes'], name
        assert path.stat().st_mtime_ns == expected['mtime_ns'], name+' changed; rerun input check'
        if name != 'sequence.npy':
            assert sha256(path) == expected['sha256'], name
    # The large read-only mmap was hashed by 01_input_check. Detect changes by size/mtime here.
    return lock


def protocol_identity(root):
    config = json.loads((root/'comparison_config.json').read_text())
    files = {p.name: sha256(p) for p in (root/'support').glob('*.py')
             if p.name not in ['build_notebooks.py', 'execute_notebook.py']}
    notebooks = {}
    for p in sorted((root/'notebooks').glob('1*_train_*.ipynb')):
        nb = nbformat.read(p, 4)
        source = '\\n'.join(c.source for c in nb.cells if c.cell_type == 'code'
                           and 'run-selector' not in c.metadata.get('tags', []))
        notebooks[p.name] = hashlib.sha256(source.encode()).hexdigest()
    lock = json.loads((root/'readiness/input_lock.json').read_text())
    payload = {'config': config, 'support_sha256': files, 'notebook_code_sha256': notebooks,
               'input_sha256': {k: v['sha256'] for k, v in lock['files'].items()}}
    payload['sha256'] = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
    return payload
'''

# ===== 원문: .local/restart_v1_seed42_20261105/support/runtime.py =====
SOURCES['.local/restart_v1_seed42_20261105/support/runtime.py'] = '''"""Bounded batch loading and memory monitoring; model/loss/fit live in notebooks."""
import hashlib
import json
import threading
import time
from pathlib import Path
import numpy as np
import psutil
import tensorflow as tf


class Batches(tf.keras.utils.PyDataset):
    def __init__(self, sequence, static, lengths, labels, indices, model_name, batch_size=64, shuffle=False, seed=42):
        super().__init__(workers=2, use_multiprocessing=False, max_queue_size=2)
        self.sequence = sequence
        self.static = static
        self.lengths = lengths
        self.labels = labels
        self.indices = np.asarray(indices, dtype=np.int64)
        self.order = self.indices.copy()
        self.model_name = model_name
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.seed = seed
        self.epoch = 0
        self._epoch_active = False
        self._set_order()
    def _set_order(self):
        self.order = self.indices.copy()
        if self.shuffle:
            np.random.default_rng(self.seed+self.epoch).shuffle(self.order)
    def __len__(self):
        return (len(self.indices)+self.batch_size-1)//self.batch_size
    def on_epoch_begin(self):
        # Keras starts its enqueuer before this hook. Never mutate order here.
        self._epoch_active = True
    def on_epoch_end(self):
        if self._epoch_active:
            self.epoch += 1
            self._epoch_active = False
            # Keras stops the enqueuer before this hook: safe for next epoch.
            self._set_order()
    def inputs(self, indices):
        if self.model_name == 'mlp':
            return {'customer': self.static[indices]}
        if isinstance(self.sequence, np.memmap):
            # Each worker owns its mapping. Closing it releases resident mappings
            # without touching another prefetch worker or copying the whole file.
            mapping = np.load(self.sequence.filename, mmap_mode='r')
            try:
                values = np.asarray(mapping[indices])
                assert not np.shares_memory(values, mapping)
            finally:
                mapping._mmap.close()
        else:
            values = np.asarray(self.sequence[indices])
        return {'sequence': values,
                'length': self.lengths[indices].astype('int32'), 'customer': self.static[indices]}
    def __getitem__(self, batch):
        take = self.order[batch*self.batch_size:(batch+1)*self.batch_size]
        return self.inputs(take), self.labels[take]


def predict_batches(model, batches):
    # Do not pass the full mmap to TensorFlow. Validation output is only N x 2.
    if not hasattr(model, '_bounded_predict_function'):
        model._bounded_predict_function = tf.function(
            lambda inputs: model(inputs, training=False), reduce_retracing=True)
    predictions = np.empty((len(batches.indices), 2), dtype=np.float32)
    for start in range(0, len(batches.indices), batches.batch_size):
        take = batches.indices[start:start+batches.batch_size]
        predictions[start:start+len(take)] = model._bounded_predict_function(batches.inputs(take)).numpy()
    assert np.isfinite(predictions).all() and ((predictions >= 0) & (predictions <= 1)).all()
    return predictions


def weights_sha256(model):
    h = hashlib.sha256()
    for w in model.get_weights():
        h.update(str(w.shape).encode()); h.update(w.tobytes())
    return h.hexdigest()


class MemoryMonitor:
    """Sample current kernel RSS and system available memory, not GPU/true peak."""
    def __init__(self, interval=.2):
        self.interval = interval; self.samples = []; self.done = threading.Event()
    def start(self):
        self.started = time.perf_counter(); self.process = psutil.Process()
        def sample():
            while not self.done.is_set():
                self.samples.append((time.perf_counter()-self.started, self.process.memory_info().rss,
                                     psutil.virtual_memory().available))
                self.done.wait(self.interval)
        self.thread = threading.Thread(target=sample, daemon=True); self.thread.start()
        return self
    def stop(self):
        self.done.set(); self.thread.join()
        return {'sample_interval_seconds': self.interval, 'samples': len(self.samples),
                'sampled_max_kernel_rss_bytes': max(x[1] for x in self.samples),
                'minimum_available_system_memory_bytes': min(x[2] for x in self.samples),
                'note': 'Sampled RSS includes mmap resident pages, data/framework/kernel. Not guaranteed instantaneous peak. GPU memory not measured.'}


def patience_replay(records, patience):
    best = -np.inf; selected = None; wait = 0; stopped = False
    for row in records:
        if row['uplift_at_30'] > best:
            best = row['uplift_at_30']; selected = row['epoch']; wait = 0
        else:
            wait += 1
        if wait >= patience:
            stopped = True; break
    stop_epoch = row['epoch']
    total = sum(r['epoch_wall_seconds'] for r in records)
    consumed = sum(r['epoch_wall_seconds'] for r in records if r['epoch'] <= stop_epoch)
    return {'patience': patience, 'stop_epoch': stop_epoch, 'stopping_trigger_observed': stopped,
            'selected_epoch': selected, 'uplift_at_30': best, 'consumed_seconds': consumed,
            'saved_seconds_vs_observed': total-consumed,
            'missed_observed_uplift': max(r['uplift_at_30'] for r in records)-best}
'''

# ===== 원문: .local/restart_v1_smoke_20261105/code/build_inputs.py =====
SOURCES['.local/restart_v1_smoke_20261105/code/build_inputs.py'] = '''"""Reduced baseline v1. Defaults to a small development-only execution check."""
import argparse
import hashlib
import json
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

REF = pd.Timestamp('2019-03-19 00:00:00')
SPLIT_SHA = 'e2a813ca3d73902f656aca44c9e6a548d7f783c2758ea0e6f0d12e972963d26e'
POINTS = ['regular_points_received', 'express_points_received',
          'regular_points_spent', 'express_points_spent']
COLS = ['client_id', 'transaction_id', 'transaction_datetime', 'store_id',
        'product_id', 'purchase_sum'] + POINTS


def source(directory, name):
    for suffix in ['.csv', '.csv.gz']:
        p = directory / (name + suffix)
        if p.exists():
            return p
    raise FileNotFoundError(f'Missing {name}.csv or .csv.gz in {directory}')


def choose(ids, limit):
    ordered = sorted(ids, key=lambda x: (hashlib.sha256(('IV-smoke-v1:' + x).encode()).hexdigest(), x))
    return ordered[:limit] if limit else ordered


def tie_key(cid):
    return hashlib.sha256(('IncrementalValue-tie-v1:' + cid).encode()).hexdigest()


def product_features(d, cat_count):
    n = len(d)
    assert n > 0
    brands = d['_brand'].dropna().value_counts()
    known = int(brands.sum())
    values = [n, d.product_id.nunique(), float(d['_own'].mean()), len(brands),
              float(brands.max() / known) if known else 0.,
              1. - known / n, float(known == 0)]
    shares = np.bincount(d['_cat'].to_numpy(), minlength=cat_count) / n
    return values + shares.tolist()


def product_names(categories):
    return ['product_rows', 'unique_products', 'own_share', 'known_brands',
            'top_known_brand_share', 'unknown_brand_share', 'all_brands_unknown'] + categories


def point_values(r):
    v = r[POINTS].sum().to_numpy(dtype=float)
    v[2:] *= -1
    return v.tolist() + [float(v[2] > 0), float(v[3] > 0)]


def customer(d, categories):
    unique = d.groupby('transaction_id', sort=False)[['purchase_sum', 'transaction_datetime', 'store_id'] + POINTS].nunique(dropna=False)
    if unique.gt(1).any().any():
        raise ValueError('Conflicting receipt fields')
    r = d.drop_duplicates('transaction_id').sort_values(['transaction_datetime', 'transaction_id'])
    assert r.purchase_sum.notna().all() and np.isfinite(r.purchase_sum).all()
    assert r[POINTS].notna().all().all() and np.isfinite(r[POINTS]).all().all()
    assert r[POINTS[2:]].le(0).all().all()
    assert d.store_id.notna().all() and r.transaction_datetime.lt(REF).all()
    groups = list(d.groupby('transaction_datetime', sort=True))
    seq = []; seen_stores = set(); previous_time = None; previous_store = None
    for t, p in groups:
        rr = p.drop_duplicates('transaction_id')
        stores = set(rr.store_id)
        # Current audited source has no multi-store timestamp groups. Fail explicitly.
        if len(stores) != 1:
            raise ValueError('Multi-store timestamp group requires an explicit new policy')
        store = next(iter(stores))
        gap = (t - previous_time).total_seconds() / 86400 if previous_time is not None else 0.
        seq.append([float(rr.purchase_sum.sum()), len(rr)] + point_values(rr) +
                   product_features(p, len(categories)) +
                   [float(previous_store is not None and store == previous_store),
                    float(previous_store is None), float(store not in seen_stores),
                    gap, float(previous_time is None), (REF - t).total_seconds() / 86400])
        seen_stores.update(stores); previous_store = store; previous_time = t
    seq = np.asarray(seq, dtype=np.float32)
    cutoff = r.transaction_datetime.iloc[max(0, len(r) - 60)]
    take = np.array([t >= cutoff for t, _ in groups])
    kept = seq[take]
    assert 0 < len(kept) <= 60
    times = pd.DatetimeIndex([t for t, _ in groups])
    gaps = np.array([(times[i]-times[i-1]).total_seconds()/86400 for i in range(1,len(times))])
    counts = r.groupby('transaction_datetime').transaction_id.transform('size')
    comparable = counts.eq(1) & counts.shift().eq(1) & r.store_id.shift().notna()
    switches = (r.store_id.ne(r.store_id.shift()) & comparable).sum()
    pvals = point_values(r)
    used_counts = [int(r[POINTS[2]].lt(0).sum()), int(r[POINTS[3]].lt(0).sum())]
    static = [len(r), float(r.purchase_sum.sum()), float(r.purchase_sum.mean()),
              float(r.purchase_sum.max()), float(r.purchase_sum.std(ddof=0)),
              (REF - times[-1]).total_seconds() / 86400,
              (REF - times[0]).total_seconds() / 86400,
              (times[-1] - times[0]).total_seconds() / 86400,
              float(gaps.mean()) if len(gaps) else 0.,
              float(np.median(gaps)) if len(gaps) else 0.,
              float(gaps.std(ddof=0)) if len(gaps) else 0., len(gaps), float(len(gaps) == 0)]
    static += pvals[:4] + used_counts + [x / len(r) for x in used_counts] + [float(x == 0) for x in used_counts]
    static += product_features(d, len(categories))
    static += [r.store_id.nunique(), float(r.store_id.value_counts().max() / len(r)),
               float(switches / comparable.sum()) if comparable.any() else 0., float(not comparable.any())]
    windows = []
    for lo, hi in [(REF-pd.Timedelta(days=30), REF), (REF-pd.Timedelta(days=60), REF-pd.Timedelta(days=30))]:
        sub = r[r.transaction_datetime.ge(lo) & r.transaction_datetime.lt(hi)]
        windows += [len(sub), float(sub.purchase_sum.sum()), float(sub.empty)]
    static += windows + [windows[0]-windows[3], windows[1]-windows[4]]
    return kept, np.asarray(static, dtype=np.float32), set(d['_cat'])


def scalable(name):
    return not (name.startswith('category_share_') or name.startswith('gender_') or
                name.endswith('_flag') or name.endswith('_unknown') or name.endswith('_none') or
                name.endswith('_share') or name in {'first_observed', 'new_store', 'same_store'})


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data-dir', type=Path, required=True)
    p.add_argument('--split', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--train-limit', type=int, default=2000)
    p.add_argument('--validation-limit', type=int, default=500)
    a = p.parse_args()
    if a.output.exists():
        raise FileExistsError('Choose a fresh output directory; inputs are never overwritten')
    assert hashlib.sha256(a.split.read_bytes()).hexdigest() == SPLIT_SHA
    splits = pd.read_csv(a.split, dtype=str)
    assert splits.client_id.is_unique and len(splits) == 200039
    train = choose(splits.loc[splits.split.eq('train'), 'client_id'], a.train_limit)
    valid = choose(splits.loc[splits.split.eq('validation'), 'client_id'], a.validation_limit)
    ids = sorted(train + valid); selected = set(ids); train_set = set(train)
    assert not train_set.intersection(valid)
    pos = {x: i for i, x in enumerate(ids)}; is_train = np.array([x in train_set for x in ids])
    assert is_train.any() and (~is_train).any()
    clients = pd.read_csv(source(a.data_dir, 'clients'), usecols=['client_id', 'age', 'gender'], dtype={'client_id':str}).set_index('client_id').reindex(ids)
    assert clients.gender.isin(['F','M','U']).all()
    ages = pd.to_numeric(clients.age, errors='coerce'); good = ages.between(1,110)
    median = float(ages[good & is_train].median()); assert np.isfinite(median)
    demo = np.column_stack([ages.where(good, median), (~good).astype(float)] + [clients.gender.eq(g).astype(float) for g in ['F','M','U']]).astype(np.float32)
    meta = pd.read_csv(source(a.data_dir, 'products'), usecols=['product_id','level_2','brand_id','is_own_trademark'], dtype={'product_id':str,'level_2':str,'brand_id':str}).set_index('product_id')
    assert meta.index.is_unique
    catalog = sorted(meta.level_2.dropna().unique()); lookup = {x:i for i,x in enumerate(catalog)}
    cats = ['category_share_'+x for x in catalog] + ['category_share_MISSING','category_share_UNSEEN']
    seq_names = ['amount','receipt_count','regular_received','express_received','regular_used','express_used','regular_used_flag','express_used_flag'] + product_names(cats) + ['same_store','store_comparison_unknown','new_store','gap_days','first_observed','event_age_days']
    static_names = ['receipt_count','amount_total','amount_mean','amount_max','amount_std','recency_days','first_observed_age_days','history_span_days','gap_mean','gap_median','gap_std','gap_count','gap_none','regular_received','express_received','regular_used','express_used','regular_use_count','express_use_count','regular_use_share','express_use_share','regular_use_none','express_use_none'] + product_names(cats) + ['unique_stores','dominant_store_share','store_switch_share','store_switch_unknown','recent30_receipts','recent30_amount','recent30_none','previous30_receipts','previous30_amount','previous30_none','delta30_receipts','delta30_amount']
    a.output.mkdir(parents=True)
    raw = np.lib.format.open_memmap(a.output/'sequence_raw.npy', mode='w+', dtype='float32', shape=(len(ids),60,len(seq_names))); raw[:]=0
    stat = np.zeros((len(ids),len(static_names)), dtype=np.float32)
    lengths = np.zeros(len(ids), dtype=np.int16); observed_train = set(); seen=set(); rows=0; kept_rows=0; started=time.time()
    def process(d):
        nonlocal kept_rows
        d = d[d.client_id.isin(selected)].copy()
        if d.empty:return
        kept_rows += len(d)
        assert d.product_id.isin(meta.index).all()
        d['transaction_datetime'] = pd.to_datetime(d.transaction_datetime, errors='raise')
        d['_cat'] = d.product_id.map(meta.level_2).map(lookup).fillna(len(catalog)).astype(int)
        d['_brand'] = d.product_id.map(meta.brand_id)
        d['_own'] = d.product_id.map(meta.is_own_trademark)
        assert d['_own'].isin([0,1]).all()
        for cid, group in d.groupby('client_id', sort=False):
            assert cid not in seen; seen.add(cid)
            sequence, summary, codes = customer(group, cats)
            j=pos[cid]; raw[j,:len(sequence)]=sequence;stat[j]=summary;lengths[j]=len(sequence)
            if cid in train_set:observed_train.update(codes)
    carry=None; previous=None
    for chunk in pd.read_csv(source(a.data_dir,'purchases'),usecols=COLS,dtype={x:str for x in ['client_id','transaction_id','transaction_datetime','store_id','product_id']},chunksize=500000):
        rows += len(chunk)
        assert chunk.client_id.is_monotonic_increasing
        if previous is not None:assert previous <= chunk.client_id.iloc[0]
        previous=chunk.client_id.iloc[-1]
        if carry is not None:chunk=pd.concat([carry,chunk],ignore_index=True)
        last=chunk.client_id.iloc[-1]; mask=chunk.client_id.eq(last)
        carry=chunk.loc[mask].copy();process(chunk.loc[~mask])
        if rows % 5000000 == 0:print(json.dumps({'rows_scanned':rows,'selected_customers_done':len(seen)}),flush=True)
    process(carry);assert seen==selected and (lengths>0).all()
    # Remove catalog-only categories and map validation-only codes to UNSEEN.
    absent = [cats[i] for i in range(len(catalog)) if i not in observed_train]
    def finish_categories(x, names):
        names=list(names); unseen=names.index('category_share_UNSEEN')
        for name in absent:x[...,unseen]+=x[...,names.index(name)]
        take=[i for i,n in enumerate(names) if n not in absent]
        return x[...,take], [names[i] for i in take]
    stat, static_names=finish_categories(stat, static_names)
    full_static=np.column_stack([demo,stat]);static_names=['age','age_unknown','gender_F','gender_M','gender_U']+static_names
    smask=np.array([scalable(n) for n in static_names]); scaler=StandardScaler().fit(full_static[is_train][:,smask])
    full_static[:,smask]=scaler.transform(full_static[:,smask])
    final_seq_names=[n for n in seq_names if n not in absent]
    qmask=np.array([scalable(n) for n in final_seq_names])
    qscaler=StandardScaler()
    for start in range(0,len(ids),512):
        block,names=finish_categories(np.array(raw[start:start+512]),seq_names)
        local_train=is_train[start:start+len(block)]; lens=lengths[start:start+len(block)]
        real=np.arange(60)[None,:]<lens[:,None]
        v=block[real & local_train[:,None]]
        if len(v):qscaler.partial_fit(v[:,qmask])
    out=np.lib.format.open_memmap(a.output/'sequence.npy',mode='w+',dtype='float32',shape=(len(ids),60,len(final_seq_names)))
    for start in range(0,len(ids),512):
        block,_=finish_categories(np.array(raw[start:start+512]),seq_names)
        real=np.arange(60)[None,:]<lengths[start:start+len(block),None]
        v=block[real];v[:,qmask]=qscaler.transform(v[:,qmask]);block[real]=v;block[~real]=0
        assert np.isfinite(block).all();out[start:start+len(block)]=block
    out.flush();assert np.isfinite(full_static).all()
    labels=pd.read_csv(source(a.data_dir,'uplift_train'),dtype={'client_id':str}).set_index('client_id').reindex(ids)
    assert labels.index.is_unique and labels[['target','treatment_flg']].isin([0,1]).all().all()
    np.savez(a.output/'customers.npz',client_id=np.array(ids),is_train=is_train,static=full_static.astype(np.float32),lengths=lengths,target=labels.target.to_numpy(dtype='float32'),treatment=labels.treatment_flg.to_numpy(dtype='float32'))
    manifest={'version':'reduced-v1','purpose':'development smoke check' if a.train_limit or a.validation_limit else 'full development inputs','final_test_included':False,'reference':str(REF),'split_sha256':SPLIT_SHA,'train_customers':int(is_train.sum()),'validation_customers':int((~is_train).sum()),'raw_rows_scanned':rows,'selected_product_rows':kept_rows,'sequence_features':final_seq_names,'static_features':static_names,'training_observed_level2':[catalog[i] for i in sorted(observed_train) if i<len(catalog)],'age_median':median,'scaler_fit_population':'selected training customers; sequence scaler uses all retained valid training steps','static_scaled_columns':[n for n,b in zip(static_names,smask) if b],'sequence_scaled_columns':[n for n,b in zip(final_seq_names,qmask) if b],'static_scaler_mean':scaler.mean_.tolist(),'static_scaler_scale':scaler.scale_.tolist(),'sequence_scaler_mean':qscaler.mean_.tolist(),'sequence_scaler_scale':qscaler.scale_.tolist(),'seconds':time.time()-started,'python':platform.python_version()}
    (a.output/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
    del raw; (a.output/'sequence_raw.npy').unlink()
    print(json.dumps({k:manifest[k] for k in ['purpose','train_customers','validation_customers','seconds']}),flush=True)


if __name__=='__main__':main()

'''

# ===== 원문: .local/restart_v1_smoke_20261105/code/check_preprocessing.py =====
SOURCES['.local/restart_v1_smoke_20261105/code/check_preprocessing.py'] = '''"""Small synthetic checks. They do not measure real customer/model performance."""
import argparse
import io
import json
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from build_inputs import choose, customer, REF
from metrics import evaluate


def main():
    p=argparse.ArgumentParser();p.add_argument('--split',type=Path,required=True);a=p.parse_args()
    split=pd.read_csv(a.split,dtype=str)
    train=choose(split.loc[split.split.eq('train'),'client_id'],2)
    valid=choose(split.loc[split.split.eq('validation'),'client_id'],2)
    with tempfile.TemporaryDirectory() as temp:
        root=Path(temp);data=root/'raw';data.mkdir()
        ids=train+valid
        pd.DataFrame({'client_id':ids,'age':[-1,40,99,20],'gender':['F','M','U','F'],
                      'first_issue_date':['2099-01-01']*4,'first_redeem_date':['2099-01-01']*4}).to_csv(data/'clients.csv',index=False)
        pd.DataFrame({'product_id':['p1','p2','p3'],'level_2':['A','B',None],'brand_id':['known',None,None],
                      'is_own_trademark':[1,0,0]}).to_csv(data/'products.csv',index=False)
        records=[]
        for j,cid in enumerate(ids):
            for k,days in enumerate([10,10,40]):
                for product in [('p1' if cid in train else 'p2'),'p3']:
                    records.append({'client_id':cid,'transaction_id':f'{cid}-{k}',
                                    'transaction_datetime':str(REF-pd.Timedelta(days=days)),
                                    'store_id':'s1','product_id':product,'purchase_sum':100.,
                                    'regular_points_received':2.,'express_points_received':0.,
                                    'regular_points_spent':-10. if k<2 else 0.,'express_points_spent':0.,
                                    'product_quantity':999999})
        pd.DataFrame(records).sort_values('client_id').to_csv(data/'purchases.csv',index=False)
        pd.DataFrame({'client_id':ids,'treatment_flg':[0,1,0,1],'target':[0,1,1,0]}).to_csv(data/'uplift_train.csv',index=False)
        output=root/'inputs'
        subprocess.run([sys.executable,str(Path(__file__).with_name('build_inputs.py')),'--data-dir',str(data),
                        '--split',str(a.split),'--output',str(output),'--train-limit','2','--validation-limit','2'],check=True)
        manifest=json.loads((output/'manifest.json').read_text())
        arrays=np.load(output/'customers.npz');q=np.load(output/'sequence.npy')
        assert manifest['age_median']==40.
        assert manifest['training_observed_level2']==['A']
        assert 'category_share_B' not in manifest['sequence_features']
        assert arrays['lengths'].tolist()==[2]*4
        cats=[i for i,x in enumerate(manifest['sequence_features']) if x.startswith('category_share_')]
        assert np.allclose(q[:,:2,cats].sum(axis=-1),1.)
        assert (q[:,2:]==0).all()
        forbidden=['first_issue','first_redeem','quantity','netto','vendor','segment','alcohol','recent7','recent90']
        assert not any(x in n for x in forbidden for n in manifest['sequence_features']+manifest['static_features'])
        assert not manifest['final_test_included']
        amount_index=manifest['static_features'].index('amount_total')
        scaled_index=manifest['static_scaled_columns'].index('amount_total')
        restored_amount=arrays['static'][:,amount_index]*manifest['static_scaler_scale'][scaled_index]+manifest['static_scaler_mean'][scaled_index]
        assert np.allclose(restored_amount,300.)  # Three receipts, each repeated on two product rows.
        unseen_index=manifest['sequence_features'].index('category_share_UNSEEN')
        assert np.allclose(q[~arrays['is_train'],:2,unseen_index],.5)
        arrays.close()  # Windows keeps the NPZ open until explicitly closed.
        # Changing validation-only numeric values must not change any fitted state.
        c=pd.read_csv(data/'clients.csv',dtype={'client_id':str})
        c.loc[c.client_id.isin(valid),'age']=110
        c.to_csv(data/'clients.csv',index=False)
        v=pd.read_csv(data/'purchases.csv',dtype={'client_id':str})
        v.loc[v.client_id.isin(valid),'purchase_sum']=1000000.
        v.loc[v.client_id.isin(valid),'regular_points_received']=9999.
        v.to_csv(data/'purchases.csv',index=False)
        output2=root/'validation_changed'
        subprocess.run([sys.executable,str(Path(__file__).with_name('build_inputs.py')),'--data-dir',str(data),
                        '--split',str(a.split),'--output',str(output2),'--train-limit','2','--validation-limit','2'],check=True)
        second=json.loads((output2/'manifest.json').read_text())
        for field in ['age_median','training_observed_level2','static_scaler_mean','static_scaler_scale',
                      'sequence_scaler_mean','sequence_scaler_scale']:
            assert manifest[field]==second[field],field
    # Exercise a cutoff splitting a tie: 59 more-recent receipts plus 3 boundary receipts.
    rows=[]
    for i in range(63):
        t=REF-pd.Timedelta(hours=(i+1 if i<59 else 60 if i<62 else 100))
        rows.append({'client_id':'fixture','transaction_id':str(i),'transaction_datetime':t,
                     'store_id':'s','product_id':'p','purchase_sum':1.,'regular_points_received':0.,
                     'express_points_received':0.,'regular_points_spent':0.,'express_points_spent':0.,
                     '_cat':0,'_brand':'b','_own':1})
    frame=pd.DataFrame(rows)
    x,s,_=customer(frame,['category_share_A'])
    x2,s2,_=customer(frame.sample(frac=1,random_state=7),['category_share_A'])
    assert len(x)==60 and x[:,1].sum()==62 and s[0]==63
    assert np.isclose(x[0,-3],40/24) and x[0,-2]==0  # Gap from the truncated older receipt survives.
    assert np.allclose(x,x2) and np.allclose(s,s2)
    boundary=frame.iloc[:3].copy()
    boundary['transaction_datetime']=[REF-pd.Timedelta(days=n) for n in [29,30,60]]
    _,boundary_static,_=customer(boundary,['category_share_A'])
    assert np.allclose(boundary_static[-8:],[2,2,0,1,1,0,1,1])  # Start included: day 30 is recent; day 60 is previous.
    assert np.allclose([(REF-(REF-pd.Timedelta(hours=h))).total_seconds()/86400 for h in [12,24,36]],[.5,1,1.5])
    result=evaluate([str(i) for i in range(10)],[1,0,1,0,1,0,1,0,1,0],
                    [1,0,0,0,0,0,0,0,0,0],np.arange(10,0,-1))
    assert result['selected']==3 and result['uplift_at_30']==.5
    print(json.dumps({'status':'passed','scope':'synthetic preprocessing and metric checks only',
                      'checks':['train-only age/vocabulary/scalers (validation perturbation)','excluded inputs absent','receipt amount counted once through aggregation',
                                'timestamp ties retained and order invariant','padding zeros','60th-receipt boundary inclusion',
                                'fractional days','overall uplift calculation'],
                      'tensorflow_training_executed':False}))


if __name__=='__main__':main()

'''

# ===== 원문: .local/restart_v1_smoke_20261105/code/metrics.py =====
SOURCES['.local/restart_v1_smoke_20261105/code/metrics.py'] = '''"""Evaluation helpers; no model predictions are treated as observed effects."""
import hashlib
import numpy as np


def evaluate(ids, treatment, target, uplift):
    ids=np.asarray(ids);t=np.asarray(treatment);y=np.asarray(target);u=np.asarray(uplift)
    assert len(ids)==len(t)==len(y)==len(u) and len(set(ids))==len(ids)
    assert np.isfinite(u).all() and np.isin(t,[0,1]).all() and np.isin(y,[0,1]).all()
    k=int(np.floor(.30*len(ids)))
    keys=[hashlib.sha256(('IncrementalValue-tie-v1:'+str(cid)).encode()).hexdigest() for cid in ids]
    order=sorted(range(len(ids)),key=lambda i:(-float(u[i]),keys[i],str(ids[i])))
    selected=np.asarray(order[:k],dtype=int)
    def effect(index):
        tt=t[index];yy=y[index];n1=int((tt==1).sum());n0=int((tt==0).sum())
        if not n1 or not n0:return None,n1,n0
        return float(yy[tt==1].mean()-yy[tt==0].mean()),n1,n0
    tau,n1,n0=effect(selected);overall,_,_=effect(np.arange(len(ids)))
    return {'selected':k,'selected_treated':n1,'selected_control':n0,'uplift_at_30':tau,
            'whole_population_uplift':overall,'selection_gain':tau-overall if tau is not None and overall is not None else None,
            'estimated_additional_buyers':k*tau if tau is not None else None}

'''

# ===== 원문: .local/restart_v1_smoke_20261105/code/train_smoke.py =====
SOURCES['.local/restart_v1_smoke_20261105/code/train_smoke.py'] = '''"""GRU/MLP execution check. Requires TensorFlow; never reads final test data."""
import argparse
import json
import time
import tracemalloc
from pathlib import Path

import numpy as np
import tensorflow as tf
from metrics import evaluate


@tf.keras.utils.register_keras_serializable(package='IncrementalValue')
def factual_bce(y_true,y_pred):
    t=y_true[:,0];y=y_true[:,1]
    observed=(1.-t)*y_pred[:,0]+t*y_pred[:,1]
    return tf.keras.backend.binary_crossentropy(y,observed)


@tf.keras.utils.register_keras_serializable(package='IncrementalValue')
class LengthMask(tf.keras.layers.Layer):
    def call(self,inputs):
        x,l=inputs
        return tf.sequence_mask(tf.cast(l,tf.int32),maxlen=tf.shape(x)[1])
    def compute_output_shape(self,input_shape):return input_shape[0][:2]


def load_checkpoint(path):
    """Import this module before loading, or call this helper in a fresh process."""
    return tf.keras.models.load_model(path, custom_objects={
        'LengthMask':LengthMask, 'factual_bce':factual_bce,
        'IncrementalValue>LengthMask':LengthMask,
        'IncrementalValue>factual_bce':factual_bce})


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--inputs',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--epochs',type=int,default=3)
    p.add_argument('--patience',type=int,default=10)
    p.add_argument('--batch-size',type=int,default=64)
    p.add_argument('--seed',type=int,default=42)
    a=p.parse_args()
    if a.output.exists():raise FileExistsError('Choose a new output directory')
    try:import tensorflow as tf
    except ImportError:raise SystemExit('TensorFlow is missing. Use the existing DL training environment; no training was run.')
    try:import psutil;process=psutil.Process()
    except ImportError:process=None
    tf.keras.utils.set_random_seed(a.seed)
    try:tf.config.experimental.enable_op_determinism()
    except (AttributeError,RuntimeError):pass
    data=np.load(a.inputs/'customers.npz',allow_pickle=False)
    seq=np.load(a.inputs/'sequence.npy',mmap_mode='r')
    meta=json.loads((a.inputs/'manifest.json').read_text(encoding='utf-8'))
    assert meta['final_test_included'] is False
    tr=data['is_train'];va=~tr;st=data['static'];lengths=data['lengths']
    target=data['target'];treat=data['treatment'];ids=data['client_id']
    assert seq.shape[:2]==(len(st),60) and (lengths>0).all()
    assert set(treat[tr])=={0.,1.} and set(treat[va])=={0.,1.}
    packed=np.column_stack([treat,target]).astype('float32')
    a.output.mkdir(parents=True)

    # Only the factual output receives direct loss for this example.
    for condition in [0,1]:
        pred=tf.Variable([[.2,.8]],dtype=tf.float32)
        with tf.GradientTape() as tape:loss=tf.reduce_mean(factual_bce(tf.constant([[float(condition),1.]]),pred))
        grad=tape.gradient(loss,pred).numpy()
        assert grad[0,1-condition]==0 and grad[0,condition]!=0
    for name in ['mlp','gru']:
        tf.keras.backend.clear_session();tf.keras.utils.set_random_seed(a.seed)
        si=tf.keras.Input(shape=(st.shape[1],),name='customer')
        if name=='gru':
            qi=tf.keras.Input(shape=(None,seq.shape[2]),name='sequence')
            li=tf.keras.Input(shape=(),dtype='int32',name='length')
            mask=LengthMask()([qi,li])
            encoded=tf.keras.layers.GRU(32,name='history_gru')(qi,mask=mask)
            static_encoded=tf.keras.layers.Dense(16,activation='relu')(si)
            h=tf.keras.layers.Concatenate()([encoded,static_encoded])
            inputs=[qi,li,si]
            xtr=[np.asarray(seq[tr]),lengths[tr],st[tr]]
            xva=[np.asarray(seq[va]),lengths[va],st[va]]
        else:
            h=tf.keras.layers.Dense(64,activation='relu')(si)
            inputs=si;xtr=st[tr];xva=st[va]
        h=tf.keras.layers.Dense(32,activation='relu',name='shared_representation')(h)
        heads=[]
        for condition in ['p0','p1']:
            branch=tf.keras.layers.Dense(16,activation='relu',name=condition+'_hidden')(h)
            heads.append(tf.keras.layers.Dense(1,activation='sigmoid',name=condition)(branch))
        model=tf.keras.Model(inputs,tf.keras.layers.Concatenate(name='probabilities')(heads))
        model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=.001),loss=factual_bce)
        factual_branch_checks=[]
        single=[v[:1] for v in xtr] if name=='gru' else xtr[:1]
        for condition in [0,1]:
            with tf.GradientTape() as tape:
                probs=model(single,training=False)
                loss=tf.reduce_mean(factual_bce(tf.constant([[float(condition),1.]]),probs))
            variables=model.trainable_variables
            grads=tape.gradient(loss,variables)
            for head in [0,1]:
                bias=model.get_layer('p'+str(head)).bias
                g=next(g for v,g in zip(variables,grads) if v is bias)
                magnitude=float(tf.reduce_max(tf.abs(g))) if g is not None else 0.
                assert (magnitude>0) if head==condition else (magnitude==0)
            factual_branch_checks.append({'condition':condition,'observed_head_bias_gradient_nonzero':True,
                                           'opposite_head_bias_gradient_zero':True})
        def padding_check():
            if name!='gru':return None
            count=min(16,len(xva[0]));x=xva[0][:count].copy();l=xva[1][:count];s=xva[2][:count]
            original=model([x,l,s],training=False).numpy()
            masked=np.arange(x.shape[1])[None,:]>=l[:,None]
            rng=np.random.default_rng(123);x[masked]=rng.normal(size=x[masked].shape)*100
            changed=model([x,l,s],training=False).numpy()
            extended=np.concatenate([x,np.full((count,7,x.shape[2]),999,dtype='float32')],axis=1)
            longer=model([extended,l,s],training=False).numpy()
            err=float(max(np.abs(original-changed).max(),np.abs(original-longer).max()))
            if err>1e-5:raise ValueError(f'Padding invariance failed: {err}')
            return err
        pre_padding=padding_check()
        folder=a.output/name;folder.mkdir();records=[];memory=[]
        def sample_memory():
            if process is not None:memory.append(int(process.memory_info().rss))
        class Validation(tf.keras.callbacks.Callback):
            def on_epoch_begin(self,epoch,logs=None):self.started=time.perf_counter()
            def on_train_batch_end(self,batch,logs=None):sample_memory()
            def on_epoch_end(self,epoch,logs=None):
                predictions=self.model.predict(xva,batch_size=a.batch_size,verbose=0)
                assert predictions.shape==(int(va.sum()),2) and np.isfinite(predictions).all()
                assert ((predictions>=0)&(predictions<=1)).all()
                score=evaluate(ids[va],treat[va],target[va],predictions[:,1]-predictions[:,0])
                if score['uplift_at_30'] is None:raise ValueError('Selected group lacks treated/control customers; increase smoke validation sample')
                logs['val_uplift30']=score['uplift_at_30']
                row={'epoch':epoch+1,'epoch_including_custom_validation_seconds':time.perf_counter()-self.started,
                     'loss':float(logs['loss']),'val_loss':float(logs['val_loss']),**score}
                records.append(row);sample_memory()
                (folder/'history.json').write_text(json.dumps(records,indent=2),encoding='utf-8')
                print(json.dumps({'model':name,**row}),flush=True)
        checkpoint=tf.keras.callbacks.ModelCheckpoint(str(folder/'best.keras'),monitor='val_uplift30',mode='max',save_best_only=True)
        stop=tf.keras.callbacks.EarlyStopping(monitor='val_uplift30',mode='max',patience=a.patience,min_delta=0,restore_best_weights=True)
        tracemalloc.start();sample_memory();started=time.perf_counter()
        model.fit(xtr,packed[tr],validation_data=(xva,packed[va]),epochs=a.epochs,batch_size=a.batch_size,
                  callbacks=[Validation(),checkpoint,stop],verbose=0,shuffle=True)
        elapsed=time.perf_counter()-started
        _,python_peak=tracemalloc.get_traced_memory();tracemalloc.stop()
        post_padding=padding_check()
        best=min(range(len(records)),key=lambda i:(-records[i]['uplift_at_30'],i))
        in_memory=model.predict(xva,batch_size=a.batch_size,verbose=0)
        model=load_checkpoint(folder/'best.keras')
        restored=model.predict(xva,batch_size=a.batch_size,verbose=0)
        reload_error=float(np.abs(in_memory-restored).max())
        assert np.allclose(in_memory,restored,atol=1e-6,rtol=1e-6)
        reloaded_padding=padding_check()
        reloaded_score=evaluate(ids[va],treat[va],target[va],restored[:,1]-restored[:,0])
        assert np.isclose(reloaded_score['uplift_at_30'],records[best]['uplift_at_30'])
        np.savez(folder/'validation_predictions.npz',client_id=ids[va],p0=restored[:,0],p1=restored[:,1],target=target[va],treatment=treat[va])
        summary={'purpose':'execution check only; not a model selection result','model':name,'seed':a.seed,'tensorflow':tf.__version__,
                 'devices':[str(x) for x in tf.config.list_physical_devices()],
                 'parameters':model.count_params(),'train_customers':int(tr.sum()),'validation_customers':int(va.sum()),
                 'max_epochs':a.epochs,'patience':a.patience,'epochs_run':len(records),'best_epoch':records[best]['epoch'],
                 'total_fit_seconds':elapsed,'sampled_max_process_rss_bytes':max(memory) if memory else None,
                 'python_tracemalloc_peak_bytes':python_peak,'memory_note':'RSS is sampled, not guaranteed peak; tracemalloc excludes most framework/device allocations. GPU memory not measured.',
                 'batch_size':a.batch_size,'checkpoint_reload_max_abs_error':reload_error,'checkpoint_reload_check':'passed',
                 'padding_error_before':pre_padding,'padding_error_after':post_padding,'padding_error_reloaded':reloaded_padding,
                 'factual_gradient_check':'passed for treatment 0 and 1',
                 'factual_branch_checks':factual_branch_checks,
                 'best_validation':records[best],'input_manifest':meta}
        (folder/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    print('Execution checks finished. Do not use these short sampled runs to eliminate other candidates.')


if __name__=='__main__':main()

'''

# ===== 원문: .local/restart_v1_smoke_20261105/notebooks/notebook_config.json =====
SOURCES['.local/restart_v1_smoke_20261105/notebooks/notebook_config.json'] = '''{
  "inputs": "../notebook_sessions/session_001/inputs",
  "runs": "../notebook_sessions/session_001/runs"
}
'''

# ===== 원문: .local/restart_v1_tune1_20261105/comparison_config.json =====
SOURCES['.local/restart_v1_tune1_20261105/comparison_config.json'] = '''{\r
  "status": "authorized_first_factorial_tuning_six_new_fits_only",\r
  "experiment_id": "tune1_seed42",\r
  "source_commit": "ffce1f3f650f4384f785c8b89570408c34a9e802",\r
  "inputs": "../restart_v1_full_20261105/inputs",\r
  "previous_run": "../restart_v1_full_20261105",\r
  "seeds": [\r
    42\r
  ],\r
  "models": [\r
    "mlp",\r
    "gru"\r
  ],\r
  "patience": 5,\r
  "max_epochs": 50,\r
  "batch_size": 64,\r
  "min_delta": 0.0,\r
  "learning_rate": 0.001,\r
  "intra_threads": 2,\r
  "inter_threads": 1,\r
  "recurrent_units": 32,\r
  "mlp_units": 64,\r
  "static_units": 16,\r
  "shared_units": 32,\r
  "branch_units": 16,\r
  "conv_filters": 32,\r
  "conv_kernel": 3,\r
  "cnn_layers": 2,\r
  "tcn_dilations": [\r
    1,\r
    2,\r
    4\r
  ],\r
  "tcn_convs_per_block": 2,\r
  "normalization": "none",\r
  "checkpoint_metric": "overall_uplift_at_30",\r
  "selected_validation_customers": 12002,\r
  "baseline_run": "../restart_v1_seed42_20261105",\r
  "variants": {\r
    "A": {\r
      "reduce_encoder": true,\r
      "shared_dropout": 0.0\r
    },\r
    "B": {\r
      "reduce_encoder": false,\r
      "shared_dropout": 0.2\r
    },\r
    "AB": {\r
      "reduce_encoder": true,\r
      "shared_dropout": 0.2\r
    }\r
  },\r
  "reduced_gru_units": 16,\r
  "reduced_mlp_units": 32,\r
  "task_start_utc": "2026-11-05T11:31:16+00:00"\r
}'''

# ===== 원문: .local/restart_v1_tune1_20261105/support/execute_notebook.py =====
SOURCES['.local/restart_v1_tune1_20261105/support/execute_notebook.py'] = '''"""Execute visible notebook cells in a real Jupyter kernel; no ML code here.\r
\r
Retains partial executed notebooks and cell-level execution logs on failure.\r
"""\r
import argparse\r
import hashlib\r
import importlib.metadata\r
import json\r
import os\r
from pathlib import Path\r
import platform\r
import subprocess\r
import sys\r
import threading\r
import time\r
import asyncio\r
\r
import nbformat\r
from nbclient import NotebookClient\r
import psutil\r
\r
if sys.platform == 'win32':\r
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())\r
\r
\r
class StreamingNotebookClient(NotebookClient):\r
    def process_message(self, msg, cell, cell_index):\r
        result = super().process_message(msg, cell, cell_index)\r
        if msg.get('msg_type') == 'stream':\r
            message = msg.get('content', {}).get('text', '')\r
            print(message, end='', flush=True)\r
            nbformat.write(self.nb, output)\r
        return result\r
\r
parser = argparse.ArgumentParser()\r
parser.add_argument('notebook')\r
parser.add_argument('--attempt', default='001')\r
args = parser.parse_args()\r
base = Path(__file__).resolve().parents[1]\r
source = base/'notebooks'/args.notebook\r
output = base/'executed'/(source.stem+'.attempt_'+args.attempt+'.ipynb')\r
output.parent.mkdir(exist_ok=True)\r
log_path = base/'logs'/(source.stem+'_attempt_'+args.attempt+'_execution.json')\r
assert not output.exists() and not log_path.exists(), 'Preserve existing executions; use a new notebook/version.'\r
os.environ['JUPYTER_PATH'] = str(base/'jupyter/share/jupyter')\r
os.environ['JUPYTER_RUNTIME_DIR'] = str(base/'jupyter/runtime')\r
os.environ['IPYTHONDIR'] = str(base/'jupyter/ipython')\r
os.environ['PYTHONIOENCODING'] = 'utf-8'\r
os.environ['MPLCONFIGDIR'] = str(base/'jupyter/matplotlib')\r
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'\r
for key in ['JUPYTER_RUNTIME_DIR', 'IPYTHONDIR', 'MPLCONFIGDIR']:\r
    Path(os.environ[key]).mkdir(parents=True, exist_ok=True)\r
nb = nbformat.read(source, as_version=4)\r
nbformat.validate(nb)\r
source_hash_at_start = hashlib.sha256(source.read_bytes()).hexdigest()\r
support_hashes_at_start = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()\r
                           for p in (base/'support').glob('*.py')}\r
started = time.perf_counter()\r
cell_started = {}\r
cell_logs = []\r
samples = []\r
done = threading.Event()\r
\r
\r
def monitor():\r
    process = psutil.Process()\r
    while not done.is_set():\r
        rss = process.memory_info().rss\r
        for child in process.children(recursive=True):\r
            try:\r
                rss += child.memory_info().rss\r
            except psutil.Error:\r
                pass\r
        samples.append((time.perf_counter()-started, rss, psutil.virtual_memory().available))\r
        done.wait(.2)\r
\r
\r
def on_start(cell, cell_index, **kwargs):\r
    if cell.cell_type == 'code':\r
        cell_started[cell_index] = time.perf_counter()\r
        print(json.dumps({'event': 'cell_start', 'index': cell_index, 'id': cell.id}), flush=True)\r
\r
\r
def on_executed(cell, cell_index, **kwargs):\r
    cell_logs.append({'index': cell_index, 'id': cell.id, 'execution_count': cell.execution_count,\r
                      'seconds': time.perf_counter()-cell_started[cell_index],\r
                      'error': any(o.output_type == 'error' for o in cell.outputs)})\r
    nbformat.write(nb, output)\r
    print(json.dumps({'event': 'cell_complete', **cell_logs[-1]}), flush=True)\r
\r
\r
thread = threading.Thread(target=monitor, daemon=True)\r
thread.start()\r
success = False\r
failure = None\r
try:\r
    client = StreamingNotebookClient(nb, timeout=None, kernel_name='incrementalvalue-comparison',\r
                            resources={'metadata': {'path': str(base)}},\r
                            record_timing=True, on_cell_execute=on_start,\r
                            on_cell_executed=on_executed)\r
    client.execute()\r
    success = True\r
except Exception as exc:\r
    failure = repr(exc)\r
    raise\r
finally:\r
    done.set(); thread.join()\r
    nbformat.write(nb, output)\r
    record = {'status': 'passed' if success else 'failed', 'failure': failure,\r
              'source_notebook': str(source), 'executed_notebook': str(output),\r
              'source_sha256': source_hash_at_start,\r
              'source_sha256_at_end': hashlib.sha256(source.read_bytes()).hexdigest(),\r
              'support_sha256_at_start': support_hashes_at_start,\r
              'command': [sys.executable, str(Path(__file__).resolve()), args.notebook, '--attempt', args.attempt],\r
              'command_windows': subprocess.list2cmdline([sys.executable, str(Path(__file__).resolve()), args.notebook, '--attempt', args.attempt]),\r
              'cwd': str(Path.cwd()), 'python': sys.version, 'executable': sys.executable,\r
              'platform': platform.platform(), 'wall_seconds': time.perf_counter()-started,\r
              'packages': {p: importlib.metadata.version(p) for p in ['numpy', 'pandas', 'tensorflow', 'keras', 'scikit-learn', 'psutil', 'nbclient', 'nbformat', 'ipykernel']},\r
              'sampled_max_runner_and_kernel_tree_rss_bytes': max(s[1] for s in samples),\r
              'minimum_available_system_memory_bytes': min(s[2] for s in samples),\r
              'memory_note': '0.2 second sampling. Includes execution runner and kernel/process descendants, mmap pages and framework. Shared pages may be counted multiple times. Not true peak or GPU memory.',\r
              'cells': cell_logs, 'source_commit': json.loads((base/'comparison_config.json').read_text())['source_commit']}\r
    log_path.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding='utf-8')\r
    ledger = []\r
    for file in sorted((base/'logs').glob('*execution.json')):\r
        item = json.loads(file.read_text(encoding='utf-8'))\r
        excluded = False\r
        ledger.append({'log': file.name, 'notebook': Path(item['source_notebook']).name,\r
                       'status': 'excluded' if excluded else item['status'],\r
                       'wall_seconds': item['wall_seconds']})\r
    (base/'execution_cost_ledger.json').write_text(json.dumps({\r
        'total_notebook_wall_seconds_including_failed_and_excluded': sum(x['wall_seconds'] for x in ledger),\r
        'note': 'Sum of actual notebook execution wall time including kernels, checks, reload, failed/excluded attempts. Excludes authoring, package install and publication time.',\r
        'runs': ledger}, ensure_ascii=False, indent=2), encoding='utf-8')\r
    print(json.dumps({'status': record['status'], 'wall_seconds': record['wall_seconds'], 'executed': str(output)}), flush=True)\r
'''

# ===== 원문: .local/restart_v1_tune1_20261105/support/metrics.py =====
SOURCES['.local/restart_v1_tune1_20261105/support/metrics.py'] = '''"""Evaluation helpers; no model predictions are treated as observed effects."""
import hashlib
import numpy as np


def evaluate(ids, treatment, target, uplift):
    ids=np.asarray(ids);t=np.asarray(treatment);y=np.asarray(target);u=np.asarray(uplift)
    assert len(ids)==len(t)==len(y)==len(u) and len(set(ids))==len(ids)
    assert np.isfinite(u).all() and np.isin(t,[0,1]).all() and np.isin(y,[0,1]).all()
    k=int(np.floor(.30*len(ids)))
    keys=[hashlib.sha256(('IncrementalValue-tie-v1:'+str(cid)).encode()).hexdigest() for cid in ids]
    order=sorted(range(len(ids)),key=lambda i:(-float(u[i]),keys[i],str(ids[i])))
    selected=np.asarray(order[:k],dtype=int)
    def effect(index):
        tt=t[index];yy=y[index];n1=int((tt==1).sum());n0=int((tt==0).sum())
        if not n1 or not n0:return None,n1,n0
        return float(yy[tt==1].mean()-yy[tt==0].mean()),n1,n0
    tau,n1,n0=effect(selected);overall,_,_=effect(np.arange(len(ids)))
    return {'selected':k,'selected_treated':n1,'selected_control':n0,'uplift_at_30':tau,
            'whole_population_uplift':overall,'selection_gain':tau-overall if tau is not None and overall is not None else None,
            'estimated_additional_buyers':k*tau if tau is not None else None}
'''

# ===== 원문: .local/restart_v1_tune1_20261105/support/model_objects.py =====
SOURCES['.local/restart_v1_tune1_20261105/support/model_objects.py'] = '''"""Serialization objects; the same definitions are shown in each training notebook."""
import tensorflow as tf


@tf.keras.utils.register_keras_serializable(package='IncrementalValueComparison')
def factual_bce(y_true, y_pred):
    t = y_true[:, 0]; y = y_true[:, 1]
    observed = (1-t)*y_pred[:, 0]+t*y_pred[:, 1]
    return tf.keras.backend.binary_crossentropy(y, observed)


@tf.keras.utils.register_keras_serializable(package='IncrementalValueComparison')
class LengthMask(tf.keras.layers.Layer):
    def call(self, inputs):
        sequence, lengths = inputs
        return tf.sequence_mask(tf.cast(lengths, tf.int32), maxlen=tf.shape(sequence)[1])
    def compute_output_shape(self, input_shape):
        return input_shape[0][:2]


@tf.keras.utils.register_keras_serializable(package='IncrementalValueComparison')
class ApplyLengthMask(tf.keras.layers.Layer):
    def call(self, inputs):
        sequence, lengths = inputs
        mask = tf.sequence_mask(tf.cast(lengths, tf.int32), maxlen=tf.shape(sequence)[1])
        return tf.where(mask[:, :, None], sequence, tf.zeros_like(sequence))
    def compute_output_shape(self, input_shape):
        return input_shape[0]


@tf.keras.utils.register_keras_serializable(package='IncrementalValueComparison')
class MaskedMean(tf.keras.layers.Layer):
    def call(self, inputs):
        sequence, lengths = inputs
        mask = tf.sequence_mask(tf.cast(lengths, tf.int32), maxlen=tf.shape(sequence)[1])
        clean = tf.where(mask[:, :, None], sequence, tf.zeros_like(sequence))
        return tf.reduce_sum(clean, axis=1)/tf.cast(lengths[:, None], sequence.dtype)
    def compute_output_shape(self, input_shape):
        return (input_shape[0][0], input_shape[0][2])


def load_checkpoint(path):
    objects = {'factual_bce': factual_bce, 'LengthMask': LengthMask,
               'ApplyLengthMask': ApplyLengthMask, 'MaskedMean': MaskedMean}
    objects.update({'IncrementalValueComparison>'+k: v for k, v in list(objects.items())})
    return tf.keras.models.load_model(path, custom_objects=objects)
'''

# ===== 원문: .local/restart_v1_tune1_20261105/support/protocol.py =====
SOURCES['.local/restart_v1_tune1_20261105/support/protocol.py'] = '''"""Input/protocol identity only; model and training code remain in notebooks."""
import hashlib
import json
from pathlib import Path
import nbformat


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8*1024**2), b''):
            h.update(block)
    return h.hexdigest()


def input_identity(inputs):
    return {p.name: {'sha256': sha256(p), 'bytes': p.stat().st_size,
                     'mtime_ns': p.stat().st_mtime_ns}
            for p in [inputs/'manifest.json', inputs/'customers.npz', inputs/'sequence.npy']}


def verify_lock(root, inputs):
    lock = json.loads((root/'readiness/input_lock.json').read_text())
    assert lock['status'] == 'passed'
    for name, expected in lock['files'].items():
        path = inputs/name
        assert path.stat().st_size == expected['bytes'], name
        assert path.stat().st_mtime_ns == expected['mtime_ns'], name+' changed; rerun input check'
        if name != 'sequence.npy':
            assert sha256(path) == expected['sha256'], name
    # The large read-only mmap was hashed by 01_input_check. Detect changes by size/mtime here.
    return lock


def protocol_identity(root):
    config = json.loads((root/'comparison_config.json').read_text())
    files = {p.name: sha256(p) for p in (root/'support').glob('*.py')
             if p.name not in ['build_notebooks.py', 'execute_notebook.py']}
    notebooks = {}
    for p in sorted((root/'notebooks').glob('1*_train_*.ipynb')):
        nb = nbformat.read(p, 4)
        source = '\\n'.join(c.source for c in nb.cells if c.cell_type == 'code'
                           and 'run-selector' not in c.metadata.get('tags', []))
        notebooks[p.name] = hashlib.sha256(source.encode()).hexdigest()
    lock = json.loads((root/'readiness/input_lock.json').read_text())
    payload = {'config': config, 'support_sha256': files, 'notebook_code_sha256': notebooks,
               'input_sha256': {k: v['sha256'] for k, v in lock['files'].items()}}
    payload['sha256'] = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
    return payload
'''

# ===== 원문: .local/restart_v1_tune1_20261105/support/runtime.py =====
SOURCES['.local/restart_v1_tune1_20261105/support/runtime.py'] = '''"""Bounded batch loading and memory monitoring; model/loss/fit live in notebooks."""
import hashlib
import json
import threading
import time
from pathlib import Path
import numpy as np
import psutil
import tensorflow as tf


class Batches(tf.keras.utils.PyDataset):
    def __init__(self, sequence, static, lengths, labels, indices, model_name, batch_size=64, shuffle=False, seed=42):
        super().__init__(workers=2, use_multiprocessing=False, max_queue_size=2)
        self.sequence = sequence
        self.static = static
        self.lengths = lengths
        self.labels = labels
        self.indices = np.asarray(indices, dtype=np.int64)
        self.order = self.indices.copy()
        self.model_name = model_name
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.seed = seed
        self.epoch = 0
        self._epoch_active = False
        self._set_order()
    def _set_order(self):
        self.order = self.indices.copy()
        if self.shuffle:
            np.random.default_rng(self.seed+self.epoch).shuffle(self.order)
    def __len__(self):
        return (len(self.indices)+self.batch_size-1)//self.batch_size
    def on_epoch_begin(self):
        # Keras starts its enqueuer before this hook. Never mutate order here.
        self._epoch_active = True
    def on_epoch_end(self):
        if self._epoch_active:
            self.epoch += 1
            self._epoch_active = False
            # Keras stops the enqueuer before this hook: safe for next epoch.
            self._set_order()
    def inputs(self, indices):
        if self.model_name == 'mlp':
            return {'customer': self.static[indices]}
        if isinstance(self.sequence, np.memmap):
            # Each worker owns its mapping. Closing it releases resident mappings
            # without touching another prefetch worker or copying the whole file.
            mapping = np.load(self.sequence.filename, mmap_mode='r')
            try:
                values = np.asarray(mapping[indices])
                assert not np.shares_memory(values, mapping)
            finally:
                mapping._mmap.close()
        else:
            values = np.asarray(self.sequence[indices])
        return {'sequence': values,
                'length': self.lengths[indices].astype('int32'), 'customer': self.static[indices]}
    def __getitem__(self, batch):
        take = self.order[batch*self.batch_size:(batch+1)*self.batch_size]
        return self.inputs(take), self.labels[take]


def predict_batches(model, batches):
    # Do not pass the full mmap to TensorFlow. Validation output is only N x 2.
    if not hasattr(model, '_bounded_predict_function'):
        model._bounded_predict_function = tf.function(
            lambda inputs: model(inputs, training=False), reduce_retracing=True)
    predictions = np.empty((len(batches.indices), 2), dtype=np.float32)
    for start in range(0, len(batches.indices), batches.batch_size):
        take = batches.indices[start:start+batches.batch_size]
        predictions[start:start+len(take)] = model._bounded_predict_function(batches.inputs(take)).numpy()
    assert np.isfinite(predictions).all() and ((predictions >= 0) & (predictions <= 1)).all()
    return predictions


def weights_sha256(model):
    h = hashlib.sha256()
    for w in model.get_weights():
        h.update(str(w.shape).encode()); h.update(w.tobytes())
    return h.hexdigest()


class MemoryMonitor:
    """Sample current kernel RSS and system available memory, not GPU/true peak."""
    def __init__(self, interval=.2):
        self.interval = interval; self.samples = []; self.done = threading.Event()
    def start(self):
        self.started = time.perf_counter(); self.process = psutil.Process()
        def sample():
            while not self.done.is_set():
                self.samples.append((time.perf_counter()-self.started, self.process.memory_info().rss,
                                     psutil.virtual_memory().available))
                self.done.wait(self.interval)
        self.thread = threading.Thread(target=sample, daemon=True); self.thread.start()
        return self
    def stop(self):
        self.done.set(); self.thread.join()
        return {'sample_interval_seconds': self.interval, 'samples': len(self.samples),
                'sampled_max_kernel_rss_bytes': max(x[1] for x in self.samples),
                'minimum_available_system_memory_bytes': min(x[2] for x in self.samples),
                'note': 'Sampled RSS includes mmap resident pages, data/framework/kernel. Not guaranteed instantaneous peak. GPU memory not measured.'}


def patience_replay(records, patience):
    best = -np.inf; selected = None; wait = 0; stopped = False
    for row in records:
        if row['uplift_at_30'] > best:
            best = row['uplift_at_30']; selected = row['epoch']; wait = 0
        else:
            wait += 1
        if wait >= patience:
            stopped = True; break
    stop_epoch = row['epoch']
    total = sum(r['epoch_wall_seconds'] for r in records)
    consumed = sum(r['epoch_wall_seconds'] for r in records if r['epoch'] <= stop_epoch)
    return {'patience': patience, 'stop_epoch': stop_epoch, 'stopping_trigger_observed': stopped,
            'selected_epoch': selected, 'uplift_at_30': best, 'consumed_seconds': consumed,
            'saved_seconds_vs_observed': total-consumed,
            'missed_observed_uplift': max(r['uplift_at_30'] for r in records)-best}
'''

SOURCE_SHA256 = {'.local/restart_v1_compare_20261105/comparison_config.json': 'ba8329fa79063ed2d03cdd95aa3f134e577e9f55c262bbb17ab244608def4667', '.local/restart_v1_compare_20261105/support/build_notebooks.py': '85f1c57ebc43f0c91f75d76f6162e0a51365cde1377d08d0d8db7cbe2a9aff54', '.local/restart_v1_compare_20261105/support/execute_notebook.py': '6ec32d8db281a81886486ab406ea2f0ce712e1ec2f76cc487c5718be0a2c777e', '.local/restart_v1_compare_20261105/support/metrics.py': '9df0031eab2601689e6a14590203ce22bf9e66239dcf697d0be584f2be75d470', '.local/restart_v1_compare_20261105/support/model_objects.py': '4bfbda32559bb0b2287fe67810e3735d965305e73dfeb32e65230051d44a5001', '.local/restart_v1_compare_20261105/support/protocol.py': '194a034743d3a58cdc72d7e543e96c19145bfa54bb0f77863d9a0364e3d16816', '.local/restart_v1_compare_20261105/support/runtime.py': 'a1a544f9501bbe7b76aa5f705f54d2be7e7f68d14953861c02557bb354a49335', '.local/restart_v1_final_20261105/comparison_config.json': '9ff9164b9a5579eb0671bc7810dd255150e5172ce610e184d6c8e055befbd3ac', '.local/restart_v1_final_20261105/ml/ml_config.json': 'd7f39593c475e5a17bee156396611d2e1e96fe9a32fa6d9aa41bc38f6147a208', '.local/restart_v1_final_20261105/protocol.json': 'e45a9b9a3951a712e2ef0d936ce91fe0905734aa0b0b630dcee579a9980032cc', '.local/restart_v1_final_20261105/support/execute_notebook.py': 'a48d20a6842762aa777218fce120da98a347872f3e5336e1640d7d6f909bf9b1', '.local/restart_v1_final_20261105/support/metrics.py': '9df0031eab2601689e6a14590203ce22bf9e66239dcf697d0be584f2be75d470', '.local/restart_v1_final_20261105/support/model_objects.py': '4bfbda32559bb0b2287fe67810e3735d965305e73dfeb32e65230051d44a5001', '.local/restart_v1_final_20261105/support/protocol.py': '194a034743d3a58cdc72d7e543e96c19145bfa54bb0f77863d9a0364e3d16816', '.local/restart_v1_final_20261105/support/runtime.py': 'a1a544f9501bbe7b76aa5f705f54d2be7e7f68d14953861c02557bb354a49335', '.local/restart_v1_final_20261105/support/training_budget.py': '054d8e774431076fac262e29d204bcd5f0b9846eadd9cbf888f9bff0e4274ecc', '.local/restart_v1_final_20261105/test_support/author_report_notebooks.py': 'bdae48f85fcf191ecdf2ba80d1f10b512a64d21eb033e66dd75de0fe4e37b913', '.local/restart_v1_final_20261105/test_support/author_test_notebooks.py': 'bdea5d958e54cbff130019d177ef512386c0b37837cb78b8fa50b984b02c2e69', '.local/restart_v1_final_20261105/test_support/original_build_inputs.py': '076a2518781d55bf017b1e1f4886b5c91fd93aab00425d37f652aa67755de12b', '.local/restart_v1_final_20261105/test_support/preprocessing.py': 'e401f1518c572482dde3b646a61e8a5a31a4f32e72c619777e9fe27d315a4b72', '.local/restart_v1_final_20261105/test_support/test_preprocessing.py': '087283e927c06fcff71d4f8175b8d63f77624d89e0f8bae499995d2d77feff3f', '.local/restart_v1_full_20261105/source/baseline_v1/build_inputs.py': '076a2518781d55bf017b1e1f4886b5c91fd93aab00425d37f652aa67755de12b', '.local/restart_v1_full_20261105/source/baseline_v1/check_preprocessing.py': '2aae9ee362abc556f888257bc22c0604c27d6cd2a2aca994b82a04b906a85993', '.local/restart_v1_full_20261105/source/baseline_v1/metrics.py': '9df0031eab2601689e6a14590203ce22bf9e66239dcf697d0be584f2be75d470', '.local/restart_v1_full_20261105/source/baseline_v1/train_smoke.py': 'e0c61f174718263a04d6499ee822179dcb03a2dbc4a81b9929f59e774a99f655', '.local/restart_v1_full_20261105/source/smoke_20261105/run_stage.py': 'e0c5916da0a78bcf87d174bb039a3e3c135167198809dc792877cebbce71d64d', '.local/restart_v1_full_20261105/source/smoke_20261105/summarize.py': 'c961409ac175c61df12a32d50f47bcd784258ebfd3cbfc78c7c29236f2ae02c3', '.local/restart_v1_full_20261105/source/smoke_20261105/verify_results.py': 'd7b10d77ff5a8f741e8cf000bff2b776cf9d06145ffe3c8a04cf0adedbcc86f3', '.local/restart_v1_full_20261105/support/execute_notebook.py': '52ba53ef5533e35b2ceb383e09c4dd0702cb1fb235ba663f6a26f84239391cf0', '.local/restart_v1_full_20261105/support/metrics.py': '9df0031eab2601689e6a14590203ce22bf9e66239dcf697d0be584f2be75d470', '.local/restart_v1_full_20261105/support/model_objects.py': '1d5ad5a166b7b416e22f49cab55f499f6449910fedf779ee6c9331c5ebb43057', '.local/restart_v1_full_20261105/support/preprocessing.py': 'e401f1518c572482dde3b646a61e8a5a31a4f32e72c619777e9fe27d315a4b72', '.local/restart_v1_full_20261105/support/runtime.py': 'a1a544f9501bbe7b76aa5f705f54d2be7e7f68d14953861c02557bb354a49335', '.local/restart_v1_mlp_seedcheck_20261105/comparison_config.json': 'f27a2e9aa4680e1406b0ccadd09b9407fc73db9a904b81d5144c271b5cac0137', '.local/restart_v1_mlp_seedcheck_20261105/support/execute_notebook.py': 'a48d20a6842762aa777218fce120da98a347872f3e5336e1640d7d6f909bf9b1', '.local/restart_v1_mlp_seedcheck_20261105/support/metrics.py': '9df0031eab2601689e6a14590203ce22bf9e66239dcf697d0be584f2be75d470', '.local/restart_v1_mlp_seedcheck_20261105/support/model_objects.py': 'a0d63f081c26d2d768cc1b87570f3190e039bf738fba98cdcfafc84c91e31745', '.local/restart_v1_mlp_seedcheck_20261105/support/protocol.py': '194a034743d3a58cdc72d7e543e96c19145bfa54bb0f77863d9a0364e3d16816', '.local/restart_v1_mlp_seedcheck_20261105/support/runtime.py': 'a1a544f9501bbe7b76aa5f705f54d2be7e7f68d14953861c02557bb354a49335', '.local/restart_v1_seed42_20261105/comparison_config.json': '891a98ab60d61b4addf203574b4e4a5379f2832183dcf76c24b47cdbcaebb9f1', '.local/restart_v1_seed42_20261105/support/execute_notebook.py': 'a48d20a6842762aa777218fce120da98a347872f3e5336e1640d7d6f909bf9b1', '.local/restart_v1_seed42_20261105/support/metrics.py': '9df0031eab2601689e6a14590203ce22bf9e66239dcf697d0be584f2be75d470', '.local/restart_v1_seed42_20261105/support/model_objects.py': '4bfbda32559bb0b2287fe67810e3735d965305e73dfeb32e65230051d44a5001', '.local/restart_v1_seed42_20261105/support/protocol.py': '194a034743d3a58cdc72d7e543e96c19145bfa54bb0f77863d9a0364e3d16816', '.local/restart_v1_seed42_20261105/support/runtime.py': 'a1a544f9501bbe7b76aa5f705f54d2be7e7f68d14953861c02557bb354a49335', '.local/restart_v1_smoke_20261105/code/build_inputs.py': '63913869e7b2b93ce01389ed504ec4d727cafbb2c28258c95d7832ee2da2eec7', '.local/restart_v1_smoke_20261105/code/check_preprocessing.py': '2aae9ee362abc556f888257bc22c0604c27d6cd2a2aca994b82a04b906a85993', '.local/restart_v1_smoke_20261105/code/metrics.py': '694eec4f6708f23960e3bad619982d660881981a0fd2486fb8b81e373955c897', '.local/restart_v1_smoke_20261105/code/train_smoke.py': 'e0c61f174718263a04d6499ee822179dcb03a2dbc4a81b9929f59e774a99f655', '.local/restart_v1_smoke_20261105/notebooks/notebook_config.json': 'c226f178348f3a2bd68aad59cd2137f6fe4ad5234adedc80624f763d0a059ee9', '.local/restart_v1_tune1_20261105/comparison_config.json': '90c000cb9191dbf51bbab7b6a639f7ea7320aabc1c7192e189b80c3143e9c2db', '.local/restart_v1_tune1_20261105/support/execute_notebook.py': 'a48d20a6842762aa777218fce120da98a347872f3e5336e1640d7d6f909bf9b1', '.local/restart_v1_tune1_20261105/support/metrics.py': '9df0031eab2601689e6a14590203ce22bf9e66239dcf697d0be584f2be75d470', '.local/restart_v1_tune1_20261105/support/model_objects.py': '4bfbda32559bb0b2287fe67810e3735d965305e73dfeb32e65230051d44a5001', '.local/restart_v1_tune1_20261105/support/protocol.py': '194a034743d3a58cdc72d7e543e96c19145bfa54bb0f77863d9a0364e3d16816', '.local/restart_v1_tune1_20261105/support/runtime.py': 'a1a544f9501bbe7b76aa5f705f54d2be7e7f68d14953861c02557bb354a49335'}


def list_sources() -> list[str]:
    """보존한 원래 보조 파일의 경로만 반환한다."""
    return sorted(SOURCES)


def get_source(relative_path: str) -> str:
    """모듈을 실행하지 않고 원문을 확인한다."""
    return SOURCES[relative_path]


def restore_sources(notebook_path: str | Path, output_dir: str | Path) -> Path:
    """통합 Notebook과 보조 원문을 새 디렉터리로 복원한다.

    기존 디렉터리를 거부하며 원래 프로젝트를 덮어쓰지 않는다.
    복원은 파일 쓰기만 수행하며 모델/학습/평가 코드를 실행하지 않는다.
    입력 데이터와 과거 실행 산출물은 별도로 필요하다.
    """
    notebook = Path(notebook_path).resolve(strict=True)
    destination = Path(output_dir).resolve()
    if destination.exists():
        raise FileExistsError('기존 폴더를 덮어쓰지 않습니다: '+str(destination))
    if not destination.parent.is_dir():
        raise FileNotFoundError('출력의 상위 디렉터리를 먼저 만드세요.')
    nb = json.loads(notebook.read_text(encoding='utf-8'))
    collection = nb['metadata']['source_collection']
    if collection['format_version'] != 1:
        raise ValueError('지원하지 않는 소스 형식')
    payload = {}
    for relative, source in SOURCES.items():
        data = source.encode('utf-8')
        if hashlib.sha256(data).hexdigest() != SOURCE_SHA256[relative]:
            raise ValueError('보조 원문 SHA가 다릅니다: '+relative)
        payload[relative] = data
    for entry in collection['notebooks']:
        restored = dict(entry['template'])
        cells = []
        for index, cell_id in zip(entry['cell_indices'], entry['original_cell_ids'], strict=True):
            cell = dict(nb['cells'][index])
            cell['metadata'] = {k:v for k,v in cell.get('metadata',{}).items() if k!='source_origin'}
            if cell_id is None:
                cell.pop('id', None)
            else:
                cell['id'] = cell_id
            if cell['cell_type']=='code':
                cell['outputs'] = []
                cell['execution_count'] = None
            cell['source'] = cell.get('source',[])
            if isinstance(cell['source'], str):
                cell['source'] = cell['source'].splitlines(keepends=True)
            cells.append(cell)
        restored['cells'] = cells
        payload[entry['path']] = (json.dumps(restored,ensure_ascii=False,indent=1)+'\n').encode('utf-8')
    for relative in payload:
        path = PurePosixPath(relative)
        if path.is_absolute() or '..' in path.parts or '\\' in relative:
            raise ValueError('허용되지 않는 상대 경로: '+relative)
        if not (destination / relative).resolve().is_relative_to(destination):
            raise ValueError('출력 경로 이탈: '+relative)
    staging = Path(tempfile.mkdtemp(prefix='iv-source-',dir=destination.parent))
    try:
        for relative, data in payload.items():
            path = staging / relative
            path.parent.mkdir(parents=True,exist_ok=True)
            path.write_bytes(data)
            if hashlib.sha256(path.read_bytes()).digest() != hashlib.sha256(data).digest():
                raise OSError('복원 내용 불일치: '+relative)
        # Windows rename refuses an existing destination; no overwrite is used.
        staging.rename(destination)
    except BaseException:
        shutil.rmtree(staging)
        raise
    return destination


if __name__ == '__main__':
    print('Incremental Value 보조 소스 '+str(len(SOURCES))+'개')
    print('핵심 모델/학습/평가는 함께 제출한 Notebook의 셀을 확인하세요.')
    for source_path in list_sources():
        print(source_path)
