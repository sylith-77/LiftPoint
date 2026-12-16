from pathlib import Path
import shutil,json,ast
import nbformat as nf
base=Path(__file__).resolve().parent
old=base/'restart_v1_seed42_20261105';root=base/'restart_v1_tune1_20261105'
for folder in ['support','notebooks','logs','readiness','source']:(root/folder).mkdir(parents=True,exist_ok=True)
for name in ['runtime.py','metrics.py','model_objects.py','protocol.py','execute_notebook.py']:
    shutil.copy2(old/'support'/name,root/'support'/name)
shutil.copytree(old/'jupyter/share',root/'jupyter/share',dirs_exist_ok=True)
shutil.copy2(old/'readiness/input_lock.json',root/'readiness/input_lock.json')
cfg=json.loads((old/'comparison_config.json').read_text())
cfg.update(status='authorized_first_factorial_tuning_six_new_fits_only',experiment_id='tune1_seed42',models=['mlp','gru'],
           baseline_run='../restart_v1_seed42_20261105',variants={'A':{'reduce_encoder':True,'shared_dropout':0.0},'B':{'reduce_encoder':False,'shared_dropout':0.2},'AB':{'reduce_encoder':True,'shared_dropout':0.2}},
           reduced_gru_units=16,reduced_mlp_units=32,task_start_utc='2026-11-05T11:31:16+00:00')
cfg.pop('cost_epochs',None)
(root/'comparison_config.json').write_text(json.dumps(cfg,indent=2),encoding='utf-8')
for number,(name,variant) in enumerate([(m,v) for m in ['gru','mlp'] for v in ['A','B','AB']],10):
    p=old/'notebooks'/('13_train_gru.ipynb' if name=='gru' else '10_train_mlp.ipynb')
    nb=nf.read(p,4)
    for c in nb.cells:
        c.source=c.source.replace('restart_v1_seed42_20261105','restart_v1_tune1_20261105')
        if c.cell_type=='code':c.execution_count=None;c.outputs=[]
    nb.cells[0].source=f'# 첫 튜닝 — {name.upper()} / {variant}\n\n이번 구성 한 개를 seed42로 새로 초기화해 학습합니다. 기준은 기존 감사 결과로 재사용하며 기준 학습·별도 비용 측정을 추가하지 않습니다. 최종 테스트는 사용하지 않습니다. 각 셀의 설명과 PASS 출력을 확인하세요.'
    nb.cells[1].source='## 1. 환경과 고정 입력 준비\n기존 전체 학습120,023명에서 적합한 입력과 검증40,008명을 그대로 불러옵니다. 원자료 재검사나 전처리 재적합은 하지 않습니다. 이전 원문은 `../restart_v1_full_20261105/notebooks/01_build_full_inputs.ipynb`와 `support/preprocessing.py`입니다. 확인: Python·환경·원격 기준SHA·입력 경로.'
    nb.cells[3].source='## 2. 한 구성의 설정\n이번 튜닝은 A(주 인코더만 축소), B(공통 표현 뒤 Dropout0.2 한 곳), A+B를 비교합니다. seed42·Adam0.001·batch64·최대50·patience5는 고정합니다. 모든 신규 구성은 이전 checkpoint에서 이어 학습하지 않습니다. 기준 감사가 PASS가 아니면 이 셀에서 중단합니다. 확인: 새 출력 경로·변경한 두 요인·공통 프로토콜.'
    nb.cells[4].source=f'''MODEL_NAME={name!r};VARIANT={variant!r};MODE='tuning1';SEED=42
assert SEED==42 and CFG['seeds']==[42] and VARIANT in CFG['variants']
spec=CFG['variants'][VARIANT]
ENCODER_UNITS=(CFG['reduced_gru_units'] if MODEL_NAME=='gru' else CFG['reduced_mlp_units']) if spec['reduce_encoder'] else (CFG['recurrent_units'] if MODEL_NAME=='gru' else CFG['mlp_units'])
DROPOUT_RATE=spec['shared_dropout']
BATCH_SIZE=CFG['batch_size'];PATIENCE=CFG['patience'];MIN_DELTA=CFG['min_delta'];MAX_EPOCHS=CFG['max_epochs']
LEARNING_RATE=CFG['learning_rate'];INTRA_THREADS=CFG['intra_threads'];INTER_THREADS=CFG['inter_threads']
FOLDER=RUN_ROOT/'runs'/CFG['experiment_id']/MODEL_NAME/VARIANT/'seed_42'
assert not FOLDER.exists(),'기존 결과를 보존합니다. 새 버전 경로를 사용하세요.'
from protocol import verify_lock,protocol_identity
input_lock=verify_lock(RUN_ROOT,INPUTS);protocol=protocol_identity(RUN_ROOT)
baseline_audit=json.loads((RUN_ROOT/'baseline_reuse_check.json').read_text())
assert baseline_audit['status']=='passed','기준 재사용 불일치를 해결하기 전 신규 학습 금지'
assert BATCH_SIZE==64 and PATIENCE==5 and MAX_EPOCHS==50 and MIN_DELTA==0 and LEARNING_RATE==.001
print('설정:',MODEL_NAME,VARIANT,'인코더 유닛:',ENCODER_UNITS,'공통 Dropout:',DROPOUT_RATE)
print('새 출력:',FOLDER,'프로토콜:',protocol['sha256'])'''
    nb.cells[7].source='## 4. 관측 조건 손실과 마스크\n실제 SMS 조건에 해당하는 출력만 BCE에 들어갑니다. 반대 조건 정답은 만들지 않습니다. 직렬화 보조 원문은 `support/model_objects.py`이며 같은 정의가 아래에 있습니다. 검증·패딩·재로딩 예측은 모두 training=False입니다.'
    nb.cells[9].source='## 5. 이번 모델 구조 직접 정의\nA는 GRU32→16 또는 MLP첫Dense64→32 한 곳만 바꿉니다. 공통Dense32와 각 출력분기의 Dense16→sigmoid는 유지합니다. B는 공통표현의 활성화 뒤, p0/p1로 갈라지기 직전에 Dropout0.2를 한 곳만 추가합니다. GRU 내부 dropout/recurrent_dropout은0 그대로입니다. 확인: model.summary·새 초기 가중치 SHA·optimizer step0.'
    s=nb.cells[10].source.replace("CFG['recurrent_units']","ENCODER_UNITS").replace("CFG['mlp_units']","ENCODER_UNITS")
    s=s.replace("heads=[]","if DROPOUT_RATE:\n    h=tf.keras.layers.Dropout(DROPOUT_RATE,seed=SEED,name='shared_dropout')(h)\nheads=[]")
    nb.cells[10].source=s
    nb.cells[13].source='## 7. 구조·Dropout·손실 방향 검사\n확인: 변경 위치와 개수, 고정된 나머지 유닛, 두 관측 조건의 해당 분기 gradient, optimizer0·가중치 불변. Dropout의 학습 작동은 별도 동일 설정 probe로 확인하여 실제 학습 모델의 난수 상태를 소비하지 않습니다. 실제 모델의 검증 경로는 training=False에서 반복 예측과 Dropout 입력/출력이 같습니다.'
    structural='''\n# 구조 차이가 지정한 A/B만인지 검사합니다.
assert model.get_layer('shared_representation').units==32
assert all(model.get_layer(p+'_hidden').units==16 for p in ['p0','p1'])
assert all(model.get_layer(p).units==1 for p in ['p0','p1'])
encoder=model.get_layer('history_gru' if MODEL_NAME=='gru' else 'aggregate_mlp')
assert encoder.units==ENCODER_UNITS
if MODEL_NAME=='gru':assert encoder.dropout==0 and encoder.recurrent_dropout==0
drops=[layer for layer in model.layers if isinstance(layer,tf.keras.layers.Dropout)]
assert len(drops)==int(DROPOUT_RATE>0)
if drops:
    assert drops[0].name=='shared_dropout' and drops[0].rate==.2
    probe=tf.keras.layers.Dropout(.2,seed=42)
    ones=tf.ones((64,32));np.testing.assert_array_equal(probe(ones,training=False).numpy(),ones.numpy())
    train_probe=probe(ones,training=True).numpy();assert (train_probe==0).any() and (train_probe>0).any()
    shared_probe=tf.keras.Model(model.inputs,[model.get_layer('shared_representation').output,model.get_layer('shared_dropout').output])
    a,b=shared_probe(train_batches.inputs(train_indices[:4]),training=False)
    np.testing.assert_array_equal(a.numpy(),b.numpy())
check_input=train_batches.inputs(train_indices[:4])
np.testing.assert_array_equal(model(check_input,training=False).numpy(),model(check_input,training=False).numpy())
assert int(model.optimizer.iterations.numpy())==0 and weights_sha256(model)==initial_weights_hash
print('PASS: 지정된 A/B 구조만 변경·Dropout 검증경로 비활성·새 초기상태 유지')
'''
    nb.cells[14].source+=structural
    # Extra synthetic boundaries test, not a customer-input modification for fit.
    nb.cells[16].source += '''\nif MODEL_NAME=='gru':
    fixture=valid_batches.inputs(validation_indices[:2]);fixture['length']=np.array([1,60],dtype='int32')
    pad=np.arange(60)[None,:]>=fixture['length'][:,None];fixture['sequence'][pad]=0
    original=model(fixture,training=False).numpy();fixture['sequence'][pad]=1234
    changed=model(fixture,training=False).numpy()
    fixture['sequence']=np.concatenate([fixture['sequence'],np.full((2,7,seq.shape[2]),999,dtype='float32')],axis=1)
    longer=model(fixture,training=False).numpy()
    assert max(np.abs(original-changed).max(),np.abs(original-longer).max())<=1e-5
    print('PASS: 합성 길이1·60 경계의 마스킹/패딩 길이 불변성')
'''
    nb.cells[17].source='## 9. 공통 학습·최고 저장 설정\n각 epoch 전체 검증40,008명을 training=False로 예측한 뒤 p1−p0와 기존 SHA 동점 규칙으로 정확히12,002명을 선정합니다. 발송/미발송에서 따로 상위30%를 뽑지 않습니다. 엄격한 최고 Uplift@30%에만 저장하고 동점은 앞 epoch 유지. 관측 학습 BCE(loss)는 학습 중 Dropout과 갱신 과정을 포함하며, val_loss는 검증 경로의 기록입니다. manual_val_bce는 같은 epoch 검증 예측의 별도 수동 계산이며 학습 BCE 재평가는 하지 않습니다.'
    nb.cells[18].source=nb.cells[18].source.replace("'mode':MODE,**records[-1]","'mode':MODE,'variant':VARIANT,**records[-1]")
    nb.cells[26].source=nb.cells[26].source.replace('three-seed development comparison; no final test or automatic winner','first factorial tuning, single seed42; six new fits only').replace("'model':MODEL_NAME,'mode':MODE,","'model':MODEL_NAME,'variant':VARIANT,'encoder_units':ENCODER_UNITS,'shared_dropout':DROPOUT_RATE,'mode':MODE,")
    for c in nb.cells:
        if c.cell_type=='code':ast.parse(c.source)
    nf.validate(nb);nf.write(nb,root/'notebooks'/f'{number}_train_{name}_{variant}.ipynb')
print('Prepared six visible training notebooks at',root)
