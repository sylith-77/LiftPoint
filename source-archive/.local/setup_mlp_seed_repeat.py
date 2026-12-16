"""Author four stepwise notebooks; never fits a model itself."""
from pathlib import Path
import json,shutil,ast
import nbformat as nf
base=Path(__file__).resolve().parent;old=base/'restart_v1_tune1_20261105';root=base/'restart_v1_mlp_seedcheck_20261105'
for name in ['support','notebooks','logs','readiness','source','publication']:(root/name).mkdir(parents=True,exist_ok=True)
for name in ['runtime.py','metrics.py','protocol.py','execute_notebook.py']:shutil.copy2(old/'support'/name,root/'support'/name)
shutil.copytree(old/'jupyter/share',root/'jupyter/share',dirs_exist_ok=True)
shutil.copy2(old/'readiness/input_lock.json',root/'readiness/input_lock.json')
objects='''import tensorflow as tf
@tf.keras.utils.register_keras_serializable(package='IncrementalValueComparison')
def factual_bce(y_true,y_pred):
    t=y_true[:,0];y=y_true[:,1]
    observed=(1.-t)*y_pred[:,0]+t*y_pred[:,1]
    return tf.keras.backend.binary_crossentropy(y,observed)
def load_checkpoint(path):
    return tf.keras.models.load_model(path,custom_objects={'factual_bce':factual_bce,'IncrementalValueComparison>factual_bce':factual_bce})
'''
(root/'support/model_objects.py').write_text(objects,encoding='utf-8')
cfg={'status':'authorized_mlp_additional_seed_repeat_only','experiment_id':'mlp_seed_repeat','source_commit':'4d665c3384ffb41fdd917de233742433bb3702af',
     'inputs':'../restart_v1_full_20261105/inputs','previous_run':'../restart_v1_full_20261105','first_tuning_run':'../restart_v1_tune1_20261105',
     'baseline_run':'../restart_v1_seed42_20261105','seeds':[2026,3407],'exploratory_seed':42,'models':['mlp'],
     'variants':{'baseline':{'shared_dropout':0.0},'B':{'shared_dropout':0.2}},'mlp_units':64,'shared_units':32,'branch_units':16,
     'batch_size':64,'max_epochs':50,'patience':5,'min_delta':0.0,'learning_rate':.001,'intra_threads':2,'inter_threads':1,
     'selected_validation_customers':12002,'task_start_utc':'2026-11-05T12:39:59+00:00','is_second_tuning':False,'valid_runs_required':4}
(root/'comparison_config.json').write_text(json.dumps(cfg,indent=2),encoding='utf-8')
template=nf.read(old/'notebooks/14_train_mlp_B.ipynb',4)
reload_code='''import sys,json,hashlib
from pathlib import Path
import numpy as np
base=Path(sys.argv[1]);folder=Path(sys.argv[2]);sys.path.insert(0,str(base/'support'))
import tensorflow as tf
tf.config.threading.set_intra_op_parallelism_threads(2);tf.config.threading.set_inter_op_parallelism_threads(1)
from runtime import Batches,predict_batches
from model_objects import load_checkpoint
from metrics import evaluate
inputs=(base/json.loads((base/'comparison_config.json').read_text())['inputs']).resolve()
with np.load(inputs/'customers.npz',allow_pickle=False) as d:
    ids=d['client_id'];tr=d['is_train'];static=d['static'];lengths=d['lengths'];t=d['treatment'];y=d['target']
valid=np.flatnonzero(~tr);packed=np.column_stack([t,y]).astype('float32')
batches=Batches(None,static,lengths,packed,valid,'mlp',batch_size=64)
model=load_checkpoint(folder/'best.keras');p=predict_batches(model,batches)
with np.load(folder/'validation_predictions.npz',allow_pickle=False) as expected:
    np.testing.assert_array_equal(expected['client_id'],ids[valid]);np.testing.assert_array_equal(expected['target'],y[valid]);np.testing.assert_array_equal(expected['treatment'],t[valid])
    saved=np.column_stack([expected['p0'],expected['p1']]);error=float(np.abs(p-saved).max());np.testing.assert_allclose(p,saved,atol=1e-6,rtol=1e-6)
u=p[:,1]-p[:,0];score=evaluate(ids[valid],t[valid],y[valid],u)
order=sorted(range(len(valid)),key=lambda i:(-float(u[i]),hashlib.sha256(('IncrementalValue-tie-v1:'+str(ids[valid][i])).encode()).hexdigest(),str(ids[valid][i])))[:12002]
tt=t[valid][order];yy=y[valid][order];manual=float(yy[tt==1].mean()-yy[tt==0].mean())
assert score['selected']==12002 and score['uplift_at_30']==manual
result={'status':'passed','model':'mlp','max_abs_prediction_error':error,'manual_metric_check':'passed','training':False,**score}
print('FRESH_RELOAD_RESULT='+json.dumps(result))
'''
for number,(seed,variant) in enumerate([(2026,'baseline'),(2026,'B'),(3407,'baseline'),(3407,'B')],10):
    nb=nf.from_dict(json.loads(json.dumps(template)))
    # from_dict preserves source strings of the already parsed template.
    for c in nb.cells:
        if c.cell_type=='code':c.execution_count=None;c.outputs=[]
        c.source=c.source.replace('restart_v1_tune1_20261105','restart_v1_mlp_seedcheck_20261105')
    nb.cells[0].source=f'# MLP 추가 시드 반복 확인 — seed{seed} / {variant}\n\n이번 실행은 두 번째 튜닝이 아닙니다. 첫Dense64·공통Dense32·분기Dense16→sigmoid를 유지하고, 두 구성 차이는 공통 표현 뒤 Dropout0 또는0.2 한 곳뿐입니다. 이 노트북은 한 조합·한 새 커널로 실행합니다. 낮은 점수도 정상 완료라면 유효하며 다시 뽑지 않습니다.'
    nb.cells[1].source='## 1. 환경·설정 준비\n기존 전체 학습 적합 입력을 재사용합니다. 원자료 재집계·입력 생성·전처리 재적합을 하지 않습니다. 확인: Python·패키지·읽은 원격SHA·입력 경로. 이번에는 MLP에 쓰지 않는 시퀀스 배열을 열거나 패딩 검사를 하지 않습니다. 기존 로더는 원문 그대로입니다.'
    nb.cells[3].source='## 2. 이번 조합과 시도 식별\nSEED와VARIANT는 이번 조합으로 고정합니다. ATTEMPT는 실행 오류로 동일 조건을 처음부터 재시도할 때만002처럼 바꿉니다. 이전 실패/제외 기록과폴더를 지우지 않습니다. 점수가 낮다는 이유로 재시도하지 않습니다. seed42는 재사용 감사가 통과해야 하며 새 기준 재학습은 금지합니다.'
    nb.cells[4].source=f'''MODEL_NAME='mlp';MODE='seed_repeat';SEED={seed};VARIANT={variant!r};ATTEMPT='001'
assert SEED in [2026,3407] and VARIANT in ['baseline','B']
assert CFG['mlp_units']==64 and CFG['shared_units']==32 and CFG['branch_units']==16
ENCODER_UNITS=64;DROPOUT_RATE=CFG['variants'][VARIANT]['shared_dropout']
BATCH_SIZE=CFG['batch_size'];PATIENCE=CFG['patience'];MIN_DELTA=CFG['min_delta'];MAX_EPOCHS=CFG['max_epochs']
LEARNING_RATE=CFG['learning_rate'];INTRA_THREADS=CFG['intra_threads'];INTER_THREADS=CFG['inter_threads']
FOLDER=RUN_ROOT/'runs'/CFG['experiment_id']/VARIANT/f'seed_{{SEED}}'/f'attempt_{{ATTEMPT}}'
assert not FOLDER.exists(),'기존 시도를 보존하세요. 오류 재시도만 새 attempt를 사용합니다.'
from protocol import verify_lock,protocol_identity
input_lock=verify_lock(RUN_ROOT,INPUTS);protocol=protocol_identity(RUN_ROOT)
audit=json.loads((RUN_ROOT/'seed42_reuse_check.json').read_text())
assert audit['status']=='passed','seed42 재사용 불일치를 해결하기 전 실행 금지'
assert BATCH_SIZE==64 and PATIENCE==5 and MAX_EPOCHS==50 and MIN_DELTA==0 and LEARNING_RATE==.001
print('고정 조합:',SEED,VARIANT,'first Dense64, shared32, branch16; Dropout:',DROPOUT_RATE)
print('시도:',ATTEMPT,'출력:',FOLDER,'프로토콜:',protocol['sha256'])'''
    nb.cells[6].source=nb.cells[6].source.replace("seq=np.load(INPUTS/'sequence.npy',mmap_mode='r')","seq=None  # MLP는 기존 static91 입력만 사용")
    nb.cells[6].source=nb.cells[6].source.replace("assert seq.shape==(160031,60,len(meta['sequence_features']))","assert st.shape==(160031,91) and np.isfinite(st).all()")
    nb.cells[6].source=nb.cells[6].source.replace("print('고객/시퀀스 shape:',st.shape,seq.shape,'선정 인원:'","print('MLP 고객 shape:',st.shape,'선정 인원:'")
    nb.cells[7].source='## 4. 모델과 관측 조건 BCE\n실제 발송 조건에 해당하는 p0/p1 하나의 BCE만 계산합니다. 반대 조건 정답을 학습자료로 만들지 않습니다. 아래 손실 원문은support/model_objects.py와 같으며 새 프로세스 재로딩에 사용합니다.'
    nb.cells[8].source=objects.split('import tensorflow as tf\n',1)[1]
    nb.cells[9].source='## 5. MLP 구조 직접 정의\n첫Dense64→공통Dense32→각분기Dense16→sigmoid입니다. B에만 공통 표현 뒤·두 분기 직전에 Dropout0.2를 한 곳 추가합니다. 두 구성 모두 해당 seed로 새 초기화하며 기존 checkpoint를 불러오지 않습니다. 확인:model.summary·초기weight SHA·optimizer0.'
    nb.cells[13].source='## 7. 구조·손실·Dropout 검사\n첫Dense64와 공통/분기 크기, 단일Dropout 위치, 관측 분기 gradient를 확인합니다. 별도probe로Dropout의 학습 모드 동작을 확인하며 실제 모델의 난수 상태를 학습 전에 소비하지 않습니다. 반복 추론과 검증은training=False입니다.'
    # Remove unused GRU-specific checks; all actual MLP checks stay identical.
    nb.cells[14].source=nb.cells[14].source.replace("encoder=model.get_layer('history_gru' if MODEL_NAME=='gru' else 'aggregate_mlp')","encoder=model.get_layer('aggregate_mlp')")
    nb.cells[14].source=nb.cells[14].source.replace("if MODEL_NAME=='gru':assert encoder.dropout==0 and encoder.recurrent_dropout==0\n",'')
    nb.cells[15].source='## 8. 실제 학습 순서 기록 준비\n기존Batches는 생성 시 및안전한epoch 종료 후에만seed+epoch로shuffle합니다. 코드를 바꾸거나 순서를 강제 재설정하지 않습니다. 매epoch 시작의실제order를기록하고 기존규칙이생성한예상order와대조합니다. 고객ID/전체순서는 출력하지 않고 SHA만남깁니다. 같은seed두구성의공통epoch기록은마지막집계에서비교합니다.'
    nb.cells[16].source='''def capture_training_order(epoch_index):
    assert train_batches.epoch==epoch_index, (train_batches.epoch,epoch_index)
    expected=train_indices.copy();np.random.default_rng(SEED+epoch_index).shuffle(expected)
    np.testing.assert_array_equal(train_batches.order,expected)
    assert len(np.unique(train_batches.order))==120023
    return {'train_order_epoch_index':int(train_batches.epoch),
            'train_order_sha256':hashlib.sha256(train_batches.order.tobytes()).hexdigest(),
            'train_customer_order_sha256':hashlib.sha256(ids[train_batches.order].tobytes()).hexdigest(),
            'train_order_matches_original_rule':True}
print('첫epoch 순서 확인:',capture_training_order(0))
print('로더 변경/상태진행/강제셔플 없음; MLP 시퀀스 패딩 검사 없음')'''
    nb.cells[18].source=nb.cells[18].source.replace('self.epoch_started=time.perf_counter()','self.epoch_started=time.perf_counter()\n        self.order_record=capture_training_order(epoch)')
    nb.cells[18].source=nb.cells[18].source.replace("'manual_val_bce':manual_bce,**score","'manual_val_bce':manual_bce,**self.order_record,**score")
    nb.cells[18].source=nb.cells[18].source.replace("'variant':VARIANT,**records[-1]","'variant':VARIANT,'seed':SEED,**records[-1]")
    nb.cells[21].source='## 11. 曲線·효과·비용 해석\n학습BCE와검증BCE를따로읽습니다. B의학습BCE는Dropout활성화과정,검증BCE는Dropout비활성화경로입니다. 기록BCE를위해전체학습자료를다시평가하지않습니다. 선정군효과/전체검증효과/선정이득/epoch시간을구분합니다.'
    nb.cells[23].source='## 12. 최고모델복원·전체검증평가\n엄격한최고효과epoch를복원합니다. 전체40008명 예측을모아기존SHA동점규칙으로12002명을선정합니다. 배치별효과평균/처치군별선정은하지않습니다.'
    nb.cells[24].source='''best=min(range(len(records)),key=lambda i:(-records[i]['uplift_at_30'],i))
in_memory=predict_batches(model,valid_batches)
model=load_checkpoint(FOLDER/'best.keras');restored=predict_batches(model,valid_batches)
reload_error=float(np.abs(in_memory-restored).max());np.testing.assert_allclose(in_memory,restored,atol=1e-6,rtol=1e-6)
score=evaluate(ids[validation_indices],treat[validation_indices],target[validation_indices],restored[:,1]-restored[:,0])
assert score['selected']==12002 and np.isclose(score['uplift_at_30'],records[best]['uplift_at_30'])
print('PASS: 최고epoch',records[best]['epoch'],'복원 예측 오차',reload_error);display(score)'''
    s=nb.cells[26].source.replace('first factorial tuning, single seed42; six new fits only','MLP additional seed repeat check; not second tuning')
    s=s.replace("'model':MODEL_NAME,","'attempt':ATTEMPT,'is_second_tuning':False,'model':MODEL_NAME,")
    s=s.replace("'padding_error_before':padding_before,'padding_error_after':padding_after,'padding_error_reloaded':padding_reloaded,",'')
    s=s.replace('model cost and observation separately initialized.','each prescribed seed/configuration starts from scratch; no warm start.')
    nb.cells[26].source=s
    nb.cells[28].source='''import subprocess,os
FRESH_RELOAD_CODE='''+repr(reload_code)+'''
env=os.environ.copy();env['PYTHONIOENCODING']='utf-8'
completed=subprocess.run([sys.executable,'-c',FRESH_RELOAD_CODE,str(RUN_ROOT),str(FOLDER)],capture_output=True,text=True,encoding='utf-8',errors='replace',env=env)
if completed.returncode:print(completed.stdout,completed.stderr)
completed.check_returncode()
fresh_result=json.loads(next(line for line in completed.stdout.splitlines() if line.startswith('FRESH_RELOAD_RESULT=')).split('=',1)[1])
(FOLDER/'fresh_reload_verification.json').write_text(json.dumps(fresh_result,indent=2),encoding='utf-8')
display(fresh_result);print('PASS: 별도프로세스 최고파일 전체검증재로딩·training=False')'''
    for c in nb.cells:
        if c.cell_type=='code':ast.parse(c.source)
    nf.validate(nb);nf.write(nb,root/'notebooks'/f'{number}_train_mlp_{variant}_{seed}.ipynb')
print(root,'four notebooks ready; runtime loader unchanged')
