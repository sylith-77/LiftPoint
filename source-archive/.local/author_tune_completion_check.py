from pathlib import Path
import nbformat as nf
import ast
root=Path(__file__).resolve().parent/'restart_v1_tune1_20261105'
md=nf.v4.new_markdown_cell;code=nf.v4.new_code_cell
cells=[md('# 95. 첫 튜닝 완료·구조·기록·출력 검사\n90번 결과 집계가 끝난 뒤 실행합니다. 이 노트북은 파일을 읽어 확인하는 감사이며 TensorFlow를 불러오거나 모델 추론·학습을 하지 않습니다. 원자료 검사·전처리 재적합·학습자료 손실 재평가도 하지 않습니다.\n\n기준2개 재사용과 신규6개 실제 학습을 구분하고, A/B 변경 위치·최초patience5 종료·최고 저장·BCE 원기록·반올림 전 상호작용·출력 개인정보를 확인합니다. 실패하면 완료 판정을 만들지 않습니다.'),
md('## 1. 공통 조건과 완료 성적표\n확인: 기준2+신규6=8행, 신규 학습 정확히6회, seed42·batch64·최대50·patience5·Adam0.001, 최종 테스트0. 입력 파일은 기존 감사를 재사용해 작은 파일 SHA와 대용량 파일 크기/mtime를 확인합니다.'),
code('''from pathlib import Path
import sys,json,hashlib,re,ast,zipfile,io
import numpy as np
import pandas as pd
import nbformat
import h5py
from IPython.display import display
ROOT=next(p for p in [Path.cwd(),*Path.cwd().parents] if (p/'comparison_config.json').is_file())
sys.path.insert(0,str(ROOT/'support'))
from protocol import verify_lock,protocol_identity
def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
CFG=read(ROOT/'comparison_config.json');INPUTS=(ROOT/CFG['inputs']).resolve();FULL=(ROOT/CFG['previous_run']).resolve()
BASE=(ROOT/CFG['baseline_run']).resolve()
assert CFG['seeds']==[42] and CFG['patience']==5 and CFG['max_epochs']==50 and CFG['batch_size']==64
assert CFG['learning_rate']==.001 and CFG['min_delta']==0 and CFG['shared_units']==32 and CFG['branch_units']==16
lock=verify_lock(ROOT,INPUTS);protocol=protocol_identity(ROOT)
result=read(ROOT/'tuning_results.json');baseline=read(ROOT/'baseline_reuse_check.json')
assert result['status']=='complete_first_tuning_seed42_only' and baseline['status']=='passed'
assert result['seed']==42 and result['patience']==5 and result['max_epochs']==50 and result['batch_size']==64
assert result['learning_rate']==.001 and result['min_delta']==0
assert result['baseline_reused']==2 and result['new_training_runs']==6 and result['separate_cost_fits']==0
assert result['additional_seeds_run']==[] and result['second_tuning_run'] is False and result['ml_comparison_run'] is False
assert result['train_customers']==120023 and result['validation_customers']==40008 and result['selected_customers']==12002 and result['final_test_customers']==0
assert result['protocol_sha256']==protocol['sha256']
assert result['input_sha256']==baseline['input_sha256']=={k:v['sha256'] for k,v in lock['files'].items()}
assert result['baseline_reuse_check_sha256']==sha(ROOT/'baseline_reuse_check.json')
rows={(r['model'],r['variant']):r for r in result['rows']}
expected={(m,v) for m in ['gru','mlp'] for v in ['baseline','A','B','AB']}
assert len(rows)==len(result['rows'])==8 and set(rows)==expected
assert all(r['seed']==42 and 1<=r['best_epoch']<=r['stop_epoch']<=50 for r in rows.values())
with np.load(INPUTS/'customers.npz',allow_pickle=False) as d:
    ids=d['client_id'];train=d['is_train'];target=d['target'];treatment=d['treatment']
valid=np.flatnonzero(~train)
assert len(ids)==160031 and int(train.sum())==120023 and len(valid)==40008
assert sha(ROOT/'support/metrics.py')==baseline['metrics_sha256']==sha(BASE/'support/metrics.py')
assert sha(ROOT/'support/runtime.py')==baseline['runtime_sha256']==sha(BASE/'support/runtime.py')
checks={'settings_counts_input_and_protocol':'passed'}
print('PASS: 기준2+신규6, 설정·입력·평가·배치 로더 동일, 최종 테스트0')'''),
md('## 2. 기준 재사용·기록 손실·비용 범위\nMLP8/3·GRU10/5의 p5 최초 종료와 최고 모델 증거를 유지합니다. best/end BCE는 원래 history에서 읽고, 기준 시간은 p5 구간 epoch 누적시간·메모리는 원래 p10 전체 실행 RSS로 표시했는지 확인합니다.'),
code('''old_reuse=read(BASE/'reuse/reuse_summary.json');steps=read(BASE/'reuse/checkpoint_step_evidence.json')
assert old_reuse['status']==steps['status']=='passed' and baseline['new_training_runs']==baseline['new_predictions']==baseline['final_test_evaluations']==0
def first_p5(history):
    best=-np.inf;selected=None;wait=0
    for r in history:
        if r['uplift_at_30']>best:best=r['uplift_at_30'];selected=r['epoch'];wait=0
        else:wait+=1
        if wait>=5:return r['epoch'],selected
    return None,selected
def check_recorded_rows(row,history):
    best=history[row['best_epoch']-1];last=history[-1]
    mapping={'best_train_bce_logged':best['loss'],'best_validation_bce_logged':best['val_loss'],
             'terminal_train_bce_logged':last['loss'],'terminal_validation_bce_logged':last['val_loss'],
             'best_validation_bce_manual_during_epoch':best['manual_val_bce'],
             'terminal_validation_bce_manual_during_epoch':last['manual_val_bce'],
             'selected_effect_pp':100*best['uplift_at_30'],'whole_effect_pp':100*best['whole_population_uplift'],
             'selection_gain_pp':100*best['selection_gain']}
    assert all(np.isclose(row[k],v,atol=1e-12,rtol=0) for k,v in mapping.items())
    assert np.isclose(row['epoch_recorded_seconds_sum'],sum(r['epoch_wall_seconds'] for r in history),atol=1e-9,rtol=0)
    assert row['max_epochs_reached']==(len(history)==50)
    assert [r['epoch'] for r in history]==list(range(1,len(history)+1)) and all(r['selected']==12002 for r in history)
    assert np.isclose(row['selection_gain_pp'],row['selected_effect_pp']-row['whole_effect_pp'],atol=1e-12,rtol=0)
baseline_evidence=[]
for name,wanted in [('mlp',(8,3)),('gru',(10,5))]:
    a=baseline['models'][name];old=old_reuse['models'][name];row=rows[(name,'baseline')]
    assert a['status']=='passed' and a['reused_valid'] and old['reused_valid']
    assert a['saved_predictions_customer_order_matches'] and a['new_training_runs']==a['new_predictions']==0
    folder=Path(a['source_folder']);summary=read(folder/'summary.json');history=read(folder/'history.json')
    assert first_p5(history)==wanted==(a['p5_stop_epoch'],a['best_epoch'])
    assert summary['patience']==10 and summary['best_epoch']==wanted[1] and summary['final_test_customers']==0
    for f in ['best.keras','history.json','summary.json','validation_predictions.npz']:
        assert sha(folder/f)==a['source_files_sha256'][f]==old['source_files_sha256'][f]
    prefix=history[:wanted[0]];check_recorded_rows(row,prefix)
    assert row['result_type']=='audited_p5_first_stop_replay_of_original_p10' and row['fit_seconds_this_task']==0
    assert row['best_epoch']==wanted[1] and row['stop_epoch']==wanted[0]
    assert np.isclose(row['time_seconds'],sum(r['epoch_wall_seconds'] for r in prefix),atol=1e-9,rtol=0)
    assert row['time_measurement']=='p5 first-stop prefix: sum of originally recorded epoch wall seconds'
    assert row['rss_measurement']=='original p10 entire fit sampled RSS; not p5-prefix peak'
    assert row['sampled_kernel_rss_GiB']==summary['memory']['sampled_max_kernel_rss_bytes']/1024**3
    assert row['original_source_fit_seconds']==summary['fit_seconds']
    assert row['encoder_units']==(32 if name=='gru' else 64) and row['shared_dropout_rate']==0
    step=next(x for x in steps['checks'] if x['model']==name)
    assert step['model_sha256']==sha(folder/'best.keras') and step['checkpoint_epoch']==wanted[1] and step['stored_optimizer_iterations']==1876*wanted[1]
    baseline_evidence.append({'model':name,'best_epoch':wanted[1],'p5_stop_epoch':wanted[0],'method':'audited replay, no new fit','status':'passed'})
checks['baseline_reuse_logged_losses_and_cost_scopes']='passed'
print('PASS: 두 기준 p5 최초 종료·최고 저장·best/end BCE·시간/RSS 범위')'''),
md('## 3. 신규6회 실제 실행·저장 구조·재로딩\nA는 주 인코더 유닛 한 곳, B는 공통 표현 뒤 Dropout0.2 한 곳만 바뀌었는지 저장한 Keras ZIP 설정을 확인합니다. 모델을 로딩하거나 실행하지 않습니다. 실제 노트북14개 셀·초기optimizer0·저장best epoch의 optimizer step·별도 프로세스 예측/패딩 검사 결과를 확인합니다. 저장 예측의 검증 고객 순서도 배열을 출력하지 않고 대조합니다.'),
code('''source_stems={('gru','A'):'10_train_gru_A',('gru','B'):'11_train_gru_B',('gru','AB'):'12_train_gru_AB',
              ('mlp','A'):'13_train_mlp_A',('mlp','B'):'14_train_mlp_B',('mlp','AB'):'15_train_mlp_AB'}
execution_evidence=[]
def inbound_names(layer):
    names=[]
    def walk(value):
        if isinstance(value,dict):
            if 'keras_history' in value:names.append(value['keras_history'][0])
            for v in value.values():walk(v)
        elif isinstance(value,list):
            for v in value:walk(v)
    walk(layer.get('inbound_nodes',[]));return set(names)
for (name,variant),stem in source_stems.items():
    folder=ROOT/'runs'/CFG['experiment_id']/name/variant/'seed_42'
    summary=read(folder/'summary.json');history=read(folder/'history.json');reload=read(folder/'fresh_reload_verification.json');saved_protocol=read(folder/'protocol.json')
    row=rows[(name,variant)]
    assert summary['model']==name and summary['variant']==variant and summary['mode']=='tuning1'
    assert summary['seed']==42 and summary['batch_size']==64 and summary['max_epochs']==50 and summary['patience']==5
    assert summary['learning_rate']==.001 and summary['min_delta']==0
    assert summary['initial_optimizer_iterations']==0 and summary['warm_started'] is False
    assert summary['train_customers']==120023 and summary['validation_customers']==40008 and summary['final_test_customers']==0
    assert summary['protocol_sha256']==saved_protocol['sha256']==protocol['sha256'] and saved_protocol['input_sha256']==result['input_sha256']
    assert summary['best_epoch']==row['best_epoch'] and summary['stop_epoch']==row['stop_epoch']==len(history)==summary['epochs_run']
    first_stop,best=first_p5(history)
    assert best==summary['best_epoch'] and (first_stop==len(history) or (first_stop is None and len(history)==50))
    check_recorded_rows(row,history)
    assert row['result_type']=='new_seed42_tuning1_fit' and row['time_seconds']==row['fit_seconds_this_task']==summary['fit_seconds']
    assert row['time_measurement']=='this execution fit wall seconds, including validation and callbacks'
    assert row['rss_measurement']=='this execution sampled kernel RSS during fit'
    assert row['sampled_kernel_rss_GiB']==summary['memory']['sampled_max_kernel_rss_bytes']/1024**3
    assert summary['memory']['sample_interval_seconds']==.2 and summary['memory']['samples']>0
    assert reload['status']=='passed' and reload['selected']==12002 and reload['max_abs_prediction_error']<=1e-6
    if name=='gru':assert reload['padding_error']<=1e-5 and all(summary[k]<=1e-5 for k in ['padding_error_before','padding_error_after','padding_error_reloaded'])
    else:assert reload['padding_error'] is None
    assert reload['manual_metric_check']=='passed'
    assert np.isclose(reload['uplift_at_30'],history[best-1]['uplift_at_30'],atol=1e-12,rtol=0)
    expected_units=(16 if name=='gru' else 32) if variant in ['A','AB'] else (32 if name=='gru' else 64)
    expected_dropout=.2 if variant in ['B','AB'] else 0.
    assert summary['encoder_units']==row['encoder_units']==expected_units and summary['shared_dropout']==row['shared_dropout_rate']==expected_dropout
    with zipfile.ZipFile(folder/'best.keras') as archive:
        model_config=json.loads(archive.read('config.json'))
        with h5py.File(io.BytesIO(archive.read('model.weights.h5')),'r') as weights:stored_step=int(weights['optimizer/vars/0'][()])
    assert stored_step==1876*best
    optimizer=model_config['compile_config']['optimizer']
    assert optimizer['class_name']=='Adam' and np.isclose(optimizer['config']['learning_rate'],.001,atol=1e-10)
    assert 'factual_bce' in str(model_config['compile_config']['loss'])
    layers=model_config['config']['layers'];by_name={x['config']['name']:x for x in layers}
    assert by_name['shared_representation']['class_name']=='Dense' and by_name['shared_representation']['config']['units']==32
    assert all(by_name[p+'_hidden']['config']['units']==16 and by_name[p]['config']['units']==1 for p in ['p0','p1'])
    assert sum(x['class_name']=='Dense' for x in layers)==6
    drops=[x for x in layers if x['class_name']=='Dropout'];assert len(drops)==int(expected_dropout>0)
    branch_input='shared_representation'
    if expected_dropout:
        drop=drops[0];assert drop['config']['name']=='shared_dropout' and drop['config']['rate']==.2 and inbound_names(drop)=={'shared_representation'}
        branch_input='shared_dropout'
    assert all(inbound_names(by_name[p+'_hidden'])=={branch_input} for p in ['p0','p1'])
    if name=='gru':
        encoder=by_name['history_gru'];assert encoder['class_name']=='GRU' and encoder['config']['units']==expected_units
        assert encoder['config']['dropout']==encoder['config']['recurrent_dropout']==0
        assert sum(x['class_name']=='GRU' for x in layers)==1 and by_name['static_encoded']['config']['units']==16
    else:assert by_name['aggregate_mlp']['class_name']=='Dense' and by_name['aggregate_mlp']['config']['units']==expected_units
    source=ROOT/'notebooks'/(stem+'.ipynb');original=nbformat.read(source,4);nbformat.validate(original)
    original_code=[c for c in original.cells if c.cell_type=='code']
    assert len(original_code)==14 and all(c.execution_count is None and c.outputs==[] for c in original_code)
    for c in original_code:
        tree=ast.parse(c.source)
        for call in ast.walk(tree):
            if isinstance(call,ast.Call) and isinstance(call.func,ast.Name) and call.func.id in ['model','shared_probe']:
                assert any(k.arg=='training' and isinstance(k.value,ast.Constant) and k.value.value is False for k in call.keywords)
    matches=[]
    for log_path in (ROOT/'logs').glob(stem+'_attempt_*_execution.json'):
        log=read(log_path)
        if log['status']=='passed':matches.append((log_path,log))
        else:assert False,'실패한 학습 시도는 별도 원인/제외 검토가 필요합니다.'
    assert len(matches)==1,'신규 구성당 정상 완료 실행은 정확히1개여야 합니다.'
    log_path,log=matches[0]
    assert log['source_sha256']==log['source_sha256_at_end']==sha(source) and log['packages']==summary['versions']
    executed=nbformat.read(Path(log['executed_notebook']),4);nbformat.validate(executed)
    executed_code=[c for c in executed.cells if c.cell_type=='code']
    assert len(executed_code)==14 and all(c.execution_count is not None for c in executed_code)
    assert len(set(c.execution_count for c in executed_code))==14 and [c.source for c in original_code]==[c.source for c in executed_code]
    assert all(o.output_type!='error' for c in executed_code for o in c.outputs) and len(log['cells'])==14 and all(not c['error'] for c in log['cells'])
    with np.load(folder/'validation_predictions.npz',allow_pickle=False) as p:
        np.testing.assert_array_equal(p['client_id'],ids[valid]);np.testing.assert_array_equal(p['target'],target[valid]);np.testing.assert_array_equal(p['treatment'],treatment[valid])
        assert p['p0'].shape==p['p1'].shape==(40008,) and np.isfinite(p['p0']).all() and np.isfinite(p['p1']).all()
    execution_evidence.append({'model':name,'variant':variant,'status':'passed','executed_code_cells':14,
                               'source_sha256':sha(source),'best_epoch':best,'stop_epoch':len(history),'stored_optimizer_steps':stored_step,
                               'encoder_units':expected_units,'shared_dropout':expected_dropout,'reload_error':reload['max_abs_prediction_error'],
                               'prediction_customer_order_matches':True})
assert len(execution_evidence)==6
summaries_on_disk=list((ROOT/'runs').glob('**/summary.json'))
assert len(summaries_on_disk)==6,'추가 또는 중복 summary가 있으면 실행 범위를 검토하세요.'
checks['six_new_fits_14_cells_structure_checkpoint_and_reload']='passed'
checks['saved_predictions_validation_customer_order']='passed'
print('PASS: 신규6회 실제14셀·A/B 지정 구조·저장epoch·검증Dropout 비활성·재로딩·예측 고객 순서')'''),
md('## 4. 반올림 전 변화량과 상호작용\nS0·SA·SB·SAB는 원래 history 최고점×100의 %p 값입니다. A/B/조합의 기준 대비 변화와 상호작용을 반올림 전에 다시 계산합니다. 상호작용 양수 여부와 A+B가 기준보다 좋은지는 별도로 검사합니다. 학습자료 손실이나 새 예측을 계산하지 않습니다.'),
code('''interaction_evidence=[]
for name in ['gru','mlp']:
    S={v:rows[(name,v)]['selected_effect_pp'] for v in ['baseline','A','B','AB']}
    S0,SA,SB,SAB=[S[v] for v in ['baseline','A','B','AB']]
    expected_i={'S0_pp':S0,'SA_pp':SA,'SB_pp':SB,'SAB_pp':SAB,
                'A_minus_baseline_pp':SA-S0,'B_minus_baseline_pp':SB-S0,'AB_minus_baseline_pp':SAB-S0,
                'interaction_pp':SAB-SA-SB+S0}
    stored=next(r for r in result['interactions'] if r['model']==name)
    assert all(np.isclose(stored[k],v,atol=1e-12,rtol=0) for k,v in expected_i.items())
    assert stored['interaction_positive']==(expected_i['interaction_pp']>0)
    assert stored['AB_better_than_baseline']==(SAB>S0)
    for v in ['baseline','A','B','AB']:
        assert np.isclose(rows[(name,v)]['delta_vs_baseline_pp'],S[v]-S0,atol=1e-12,rtol=0)
    interaction_evidence.append({'model':name,**expected_i,'interaction_positive':stored['interaction_positive'],'AB_better_than_baseline':stored['AB_better_than_baseline'],'status':'passed'})
assert len(result['interactions'])==2 and len(interaction_evidence)==2
assert np.isclose(result['new_fit_seconds_sum'],sum(r['fit_seconds_this_task'] for r in result['rows']),atol=1e-9,rtol=0)
assert result['new_fit_seconds_sum']>0 and result['elapsed_seconds_to_results']>0
csv=pd.read_csv(ROOT/'tuning_scorecard.csv')
assert len(csv)==8 and set(zip(csv.model,csv.variant))==expected
for _,r in csv.iterrows():
    j=rows[(r['model'],r['variant'])]
    for k in ['selected_effect_pp','selection_gain_pp','delta_vs_baseline_pp','best_train_bce_logged','best_validation_bce_logged','terminal_train_bce_logged','terminal_validation_bce_logged']:
        assert np.isclose(r[k],j[k],atol=1e-12,rtol=0)
checks['unrounded_factorial_math_separate_judgments_and_logged_bce']='passed'
print('PASS: SA−S0·SB−S0·SAB−S0·SAB−SA−SB+S0, 별도판정·CSV·기록BCE 동일')
display(pd.DataFrame(interaction_evidence))'''),
md('## 5. 실제 실행 여부·개인정보·대용량 출력\n원문 학습 노트북은 출력 없는 상태로 보존하고 executed 사본만 실제 실행 결과로 인정합니다. 고객ID는 메모리 안의 대조 집합으로만 사용하며 출력하지 않습니다. PNG 학습곡선은 허용하되 고객 행·ID·대형 배열 텍스트 출력은 금지합니다.'),
code(r'''customer_ids=set(map(str,ids));text_outputs=0;text_bytes=0;notebook_evidence=[]
def strings(value):
    if isinstance(value,str):return [value]
    if isinstance(value,list):return [s for v in value for s in strings(v)]
    if isinstance(value,dict):return [s for v in value.values() for s in strings(v)]
    return []
for path in sorted((ROOT/'executed').glob('*.ipynb')):
    if path.stem.startswith('95_completion_checks.'):continue
    nb=nbformat.read(path,4);nbformat.validate(nb)
    source=ROOT/'notebooks'/(path.name.split('.attempt_')[0]+'.ipynb');assert source.is_file()
    code_cells=[c for c in nb.cells if c.cell_type=='code']
    assert all(c.execution_count is not None for c in code_cells),path.name+' has unexecuted cells'
    assert all(o.output_type!='error' for c in code_cells for o in c.outputs),path.name+' has error outputs'
    for c in code_cells:
        ast.parse(c.source)
        for output in c.outputs:
            text=[]
            if 'text' in output:text.extend(strings(output['text']))
            for mime,value in output.get('data',{}).items():
                if mime.startswith('text/') or mime=='application/json':text.extend(strings(value))
                assert not any(token in mime for token in ['npy','ndarray','dataframe']),path.name+' has binary array/table output'
            for s in text:
                tokens=set(re.findall(r'(?<![0-9a-f])[0-9a-f]{10}(?![0-9a-f])',s))
                assert not tokens.intersection(customer_ids),path.name+' actual customer ID output; suppressed'
                assert not re.search(r'(?i)<th[^>]*>\s*client_id\s*</th>',s),path.name+' has customer table'
                assert not re.search(r'(?i)\b(?:array|ndarray)\s*\(\s*\[',s),path.name+' has ndarray dump'
                size=len(s.encode('utf-8'));assert size<250000,path.name+' has large textual output'
                text_outputs+=1;text_bytes+=size
    notebook_evidence.append({'name':path.name,'executed_code_cells':len(code_cells),'status':'passed'})
for path in (ROOT/'notebooks').glob('*.ipynb'):
    nb=nbformat.read(path,4);nbformat.validate(nb)
    for c in nb.cells:
        if c.cell_type=='code':ast.parse(c.source)
    if '_train_' in path.name:assert all(c.execution_count is None and c.outputs==[] for c in nb.cells if c.cell_type=='code')
assert text_bytes<5000000
checks['notebook_format_syntax_actual_execution_and_output_privacy']='passed'
print('PASS: 실행/미실행 구분·Notebook문법·고객ID/행/큰배열 출력 없음')
print('확인 텍스트 출력 수:',text_outputs,'bytes:',text_bytes)'''),
md('## 6. 완료 판정 저장\n아래 결과는 파일 감사이며 새 학습·추론·학습자료 손실 재계산을 추가하지 않았습니다. 첫 튜닝이 완료된 뒤 멈추고 두 번째 튜닝·추가 시드·ML 비교·최종 테스트를 실행하지 않습니다.'),
code('''assert len(execution_evidence)==6 and len(baseline_evidence)==2 and all(v=='passed' for v in checks.values())
audit={'status':'passed','scope':'first tuning only: six new fits plus two audited reused baselines; file-only completion audit',
       'source_commit':CFG['source_commit'],'protocol_sha256':protocol['sha256'],'seed':42,'patience':5,'max_epochs':50,'batch_size':64,
       'baseline_reused':2,'new_training_runs_in_experiment':6,'new_training_runs_in_this_audit':0,'new_predictions_in_this_audit':0,
       'posthoc_training_loss_evaluations':0,'final_test_customers':0,'additional_seeds_run':[],'second_tuning_run':False,'ml_comparison_run':False,
       'input_sha256':result['input_sha256'],'result_json_sha256':sha(ROOT/'tuning_results.json'),'baseline_reuse_check_sha256':sha(ROOT/'baseline_reuse_check.json'),
       'checks':checks,'baseline_evidence':baseline_evidence,'new_execution_evidence':execution_evidence,'factorial_evidence':interaction_evidence,
       'executed_notebooks_checked':notebook_evidence,'text_outputs_checked':text_outputs,'text_output_bytes':text_bytes,
       'models_at_max_epochs':[{'model':r['model'],'variant':r['variant']} for r in result['rows'] if r['max_epochs_reached']],
       'notes':['BCE checked against existing history only. No loss reevaluation.',
                'Existing baseline checkpoint audit was reused; p5 prefix time and original p10 memory scopes remain distinct.',
                'New saved Keras ZIP config/HDF5 read without TensorFlow loading or inference.',
                'Current 95 notebook is saved incrementally and its completion is evidenced by its runner log.']}
(ROOT/'completion_checks.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2),encoding='utf-8')
print('완료 검사 PASS: 기준2+신규6, 추가 학습/추론/사후 학습손실 평가0')
print('상한50 도달 구성:',audit['models_at_max_epochs'])
print('완료 판정 파일:',ROOT/'completion_checks.json')''')]
n=nf.v4.new_notebook(cells=cells,metadata={'kernelspec':{'name':'incrementalvalue-comparison','display_name':'Incremental Value comparison (Python 3.12.6)','language':'python'},'language_info':{'name':'python','version':'3.12.6'}})
nf.validate(n)
for c in n.cells:
    if c.cell_type=='code':ast.parse(c.source)
nf.write(n,root/'notebooks/95_completion_checks.ipynb')
print('Prepared without execution:',root/'notebooks/95_completion_checks.ipynb')
