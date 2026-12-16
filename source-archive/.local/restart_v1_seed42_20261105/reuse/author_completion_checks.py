"""Author the final non-training audit notebook; do not execute it here."""
from pathlib import Path
import nbformat as nf

root=Path(__file__).resolve().parents[1]
def md(s):return nf.v4.new_markdown_cell(s)
def code(s):return nf.v4.new_code_cell(s)
cells=[md('# 95. 최종 완료·실행 여부·출력 개인정보 검사\n\n7개 seed42 기본 결과와90_results 실행이 끝난 뒤 실행합니다. 이 노트북은 기존 JSON·Notebook·기록을 읽는 감사만 하며 TensorFlow 모델 로딩·예측·학습·추가 시드·최종 테스트를 수행하지 않습니다. 검사 실패 시 완료 판정을 만들지 않습니다.'),
md('## 1. 완료 성적표와 고정 설정\n확인: complete_seed42_baseline_only·모델7개·seed42·patience5·최대50·batch64·학습120,023/검증40,008/최종테스트0. 입력 SHA와 현재 프로토콜이 일치해야 합니다.'),
code('''from pathlib import Path
import sys,json,hashlib,re,ast,time
import numpy as np
import nbformat
from IPython.display import display
ROOT=next(p for p in [Path.cwd(),*Path.cwd().parents] if (p/'comparison_config.json').is_file())
sys.path.insert(0,str(ROOT/'support'))
from protocol import verify_lock,protocol_identity
def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
CFG=read(ROOT/'comparison_config.json');INPUTS=(ROOT/CFG['inputs']).resolve();PREVIOUS=(ROOT/CFG['previous_run']).resolve()
assert CFG['seeds']==[42] and CFG['patience']==5 and CFG['max_epochs']==50 and CFG['batch_size']==64
assert CFG['min_delta']==0 and CFG['learning_rate']==.001
lock=verify_lock(ROOT,INPUTS);protocol=protocol_identity(ROOT)
result=read(ROOT/'seed42_results.json')
assert result['status']=='complete_seed42_baseline_only'
assert result['seed']==42 and result['patience']==5 and result['max_epochs']==50 and result['batch_size']==64
assert result['train_customers']==120023 and result['validation_customers']==40008 and result['final_test_customers']==0
assert result['selected_customers']==12002 and result['additional_seeds_run']==[]
assert result['tuning_run'] is False and result['ml_comparison_run'] is False
assert result['protocol_sha256']==protocol['sha256']
assert result['input_sha256']=={k:v['sha256'] for k,v in lock['files'].items()}
rows={row['model']:row for row in result['rows']}
assert len(rows)==len(result['rows'])==7 and set(rows)==set(CFG['models'])
assert all(r['seed']==42 and 1<=r['best_epoch']<=r['stop_epoch']<=50 for r in rows.values())
checks={'fixed_settings_and_complete_scorecard':'passed','protocol_and_input_identity':'passed'}
print('PASS: 7/7·seed42·patience5·max50·batch64·test0·입력/프로토콜 동일')'''),
md('## 2. 새로운5종 학습과 저장·재로딩 확인\n각 모델의 summary·history·fresh_reload PASS와 현재 입력/프로토콜을 대조합니다. 원문14개 코드 셀은 미실행 템플릿으로 보존되고, 실제 실행 사본14개 셀은 모두 실행되어 오류가 없어야 합니다. 실제 명령/환경 로그의 소스 해시도 확인합니다.'),
code('''new_models=['simplernn','lstm','bilstm','cnn1d','tcn']
notebook_files={'simplernn':'11_train_simplernn','lstm':'12_train_lstm','bilstm':'14_train_bilstm','cnn1d':'15_train_cnn1d','tcn':'16_train_tcn'}
execution_evidence=[]
for name in new_models:
    folder=ROOT/'runs'/CFG['experiment_id']/'comparison'/name/'seed_42'
    s=read(folder/'summary.json');h=read(folder/'history.json');reload=read(folder/'fresh_reload_verification.json');p=read(folder/'protocol.json')
    assert s['model']==name and s['mode']=='comparison' and s['seed']==42
    assert s['patience']==5 and s['max_epochs']==50 and s['batch_size']==64 and s['min_delta']==0
    assert s['learning_rate']==CFG['learning_rate'] and s['initial_optimizer_iterations']==0 and s['warm_started'] is False
    assert s['train_customers']==120023 and s['validation_customers']==40008 and s['final_test_customers']==0
    assert s['protocol_sha256']==p['sha256']==protocol['sha256']
    assert p['input_sha256']==result['input_sha256']
    assert reload['status']=='passed' and reload['selected']==12002 and reload['max_abs_prediction_error']<=1e-6
    assert reload['padding_error']<=1e-5
    assert len(h)==s['epochs_run']==s['stop_epoch']==rows[name]['stop_epoch']
    assert [x['epoch'] for x in h]==list(range(1,len(h)+1))
    best=-float('inf');selected=None;wait=0;first_stop=None
    for record in h:
        assert record['selected']==12002 and all(np.isfinite(record[k]) for k in ['loss','val_loss','uplift_at_30','whole_population_uplift','selection_gain','epoch_wall_seconds'])
        if record['uplift_at_30']>best:best=record['uplift_at_30'];selected=record['epoch'];wait=0
        else:wait+=1
        if wait>=5:first_stop=record['epoch'];break
    assert selected==s['best_epoch']==rows[name]['best_epoch']
    assert first_stop==len(h) or (first_stop is None and len(h)==50)
    assert rows[name]['max_epochs_reached']==(len(h)==50)
    assert np.isclose(h[selected-1]['uplift_at_30'],s['best_validation']['uplift_at_30'],atol=1e-12)
    assert np.isclose(100*s['best_validation']['uplift_at_30'],rows[name]['selected_effect_pp'],atol=1e-10)
    source=ROOT/'notebooks'/(notebook_files[name]+'.ipynb')
    original=nbformat.read(source,4);nbformat.validate(original)
    original_code=[c for c in original.cells if c.cell_type=='code']
    assert len(original_code)==14 and all(c.execution_count is None and c.outputs==[] for c in original_code)
    for c in original_code:ast.parse(c.source)
    successful=[]
    for path in (ROOT/'logs').glob(notebook_files[name]+'_attempt_*_execution.json'):
        log=read(path)
        if log['status']=='passed':successful.append((path,log))
    assert len(successful)==1,'정상 완료 실행은 모델당 정확히1개여야 합니다.'
    logpath,log=successful[0]
    assert log['source_sha256']==log['source_sha256_at_end']==sha(source)
    assert log['packages']==s['versions']
    executed_path=Path(log['executed_notebook']);executed=nbformat.read(executed_path,4);nbformat.validate(executed)
    executed_code=[c for c in executed.cells if c.cell_type=='code']
    assert len(executed_code)==14 and all(c.execution_count is not None for c in executed_code)
    assert len(set(c.execution_count for c in executed_code))==14
    assert [c.source for c in original_code]==[c.source for c in executed_code]
    assert all(o.output_type!='error' for c in executed_code for o in c.outputs)
    assert len(log['cells'])==14 and all(not c['error'] for c in log['cells'])
    assert (folder/'best.keras').is_file() and (folder/'validation_predictions.npz').is_file()
    execution_evidence.append({'model':name,'source_notebook':str(source),'actual_executed_notebook':str(executed_path),'source_sha256':sha(source),'executed_code_cells':14,'stop_epoch':s['stop_epoch'],'best_epoch':s['best_epoch'],'max_epochs_reached':len(h)==50,'reload_max_error':reload['max_abs_prediction_error'],'status':'passed'})
checks['five_new_models_and_actual_14_cells']='passed'
print('PASS: 새5종 실제14개 코드셀·최초p5종료/최고저장·재로딩·테스트제외')'''),
md('## 3. MLP·GRU 기록 재생 재사용 확인\n새p5 fit으로 표현하지 않고 원p10 history의 첫p5 종료 시점과 실제 저장 최고 epoch가 같은지 확인합니다. 감사 JSON·별도 프로세스 결과·저장 optimizer step 증거가 모두 필요합니다. 원본 모델·기록 파일 해시가 현재도 같아야 합니다.'),
code('''reuse=read(ROOT/'reuse/reuse_summary.json');steps=read(ROOT/'reuse/checkpoint_step_evidence.json')
assert reuse['status']=='passed' and reuse['new_training_runs']==0 and reuse['final_test_evaluations']==0
assert steps['status']=='passed' and steps['new_optimizer_updates']==0
step_by_model={x['model']:x for x in steps['checks']}
reuse_evidence=[]
for name,expected in [('mlp',(8,3)),('gru',(10,5))]:
    audit=reuse['models'][name];row=rows[name]
    assert audit['reused_valid'] is True and audit['effective_patience']==5 and audit['actual_original_patience']==10
    assert (audit['p5_stop_epoch'],audit['best_epoch'])==expected
    assert row['result_type']=='audited_patience5_replay_from_patience10' and row['fit_seconds_this_task']==0
    assert row['stop_epoch']==expected[0] and row['best_epoch']==expected[1]
    folder=PREVIOUS/'runs/observation'/name;s=read(folder/'summary.json');history=read(folder/'history.json')
    assert s['patience']==10 and s['seed']==42 and s['batch_size']==64 and s['max_epochs']==50
    assert s['final_test_customers']==0 and s['best_epoch']==expected[1]
    best=-float('inf');wait=0;selected=None;stop=None
    for record in history:
        if record['uplift_at_30']>best:best=record['uplift_at_30'];selected=record['epoch'];wait=0
        else:wait+=1
        if wait>=5:stop=record['epoch'];break
    assert (stop,selected)==expected
    prefix=read(ROOT/'reuse'/f'{name}_p5_replayed_history.json')
    assert prefix==history[:stop] and np.isclose(sum(x['epoch_wall_seconds'] for x in prefix),audit['replayed_epoch_seconds'])
    fresh=read(ROOT/'reuse'/f'{name}_fresh_reload_audit.json')
    assert fresh['status']=='passed' and fresh['score']['selected']==12002
    assert fresh['max_abs_reload_prediction_error']<=1e-6 and fresh['new_definition_max_abs_prediction_error']<=1e-6
    assert fresh['new_definition_observed_loss_error']<=1e-6 and fresh['new_definition_gradient_error']<=1e-6
    assert fresh['initial_hash_matches'] and fresh['parameters_match']
    if name=='gru':assert fresh['padding_error']<=1e-5
    assert fresh['score']['uplift_at_30']==audit['best_validation']['uplift_at_30']==s['best_validation']['uplift_at_30']
    assert np.isclose(row['selected_effect_pp'],100*fresh['score']['uplift_at_30'],atol=1e-10)
    assert audit['input_sha256']==result['input_sha256']
    for key in ['best.keras','history.json','summary.json','validation_predictions.npz']:
        assert sha(folder/key)==audit['source_files_sha256'][key]
    step=step_by_model[name]
    assert step['status']=='passed' and step['checkpoint_epoch']==selected and step['stored_optimizer_iterations']==1876*selected
    assert step['model_sha256']==audit['source_files_sha256']['best.keras']
    reuse_evidence.append({'model':name,'method':'audited p5 first-stop replay of original p10; no new fit','p5_stop_epoch':stop,'stored_best_epoch':selected,'stored_optimizer_steps':step['stored_optimizer_iterations'],'status':'passed'})
checks['two_reused_models_and_recoverable_checkpoint']='passed'
print('PASS: MLP8/3·GRU10/5·원본해시/최고저장epoch·기록재생표기 일치')'''),
md('## 4. 실제 출력 개인정보·대용량 배열·Notebook 문법 확인\n고객ID 집합은 메모리에서 검사할 때만 읽고 절대 출력하지 않습니다. 텍스트/HTML/JSON 출력의 정확한10자리hex 토큰을 실제ID와 대조하고 client_id 표·ndarray 텍스트 덤프·대형 텍스트 출력을 금지합니다. 학습곡선 PNG는 허용하며 이미지 base64를 개인정보 텍스트로 취급하지 않습니다. 검사 실패 메시지에도 ID나 고객 행을 넣지 않습니다.'),
code(r'''with np.load(INPUTS/'customers.npz',allow_pickle=False) as data:
    customer_ids=set(map(str,data['client_id']))
    assert len(customer_ids)==160031
text_outputs=0;text_bytes=0;executed_notebooks=[]
def collect_strings(value):
    if isinstance(value,str):return [value]
    if isinstance(value,list):return [s for v in value for s in collect_strings(v)]
    if isinstance(value,dict):return [s for v in value.values() for s in collect_strings(v)]
    return []
for path in sorted((ROOT/'executed').glob('*.ipynb')):
    # This currently running audit is saved after each cell and has incomplete later cells by design.
    if path.stem.startswith('95_completion_checks.'):continue
    nb=nbformat.read(path,4);nbformat.validate(nb)
    source_path=ROOT/'notebooks'/(path.name.split('.attempt_')[0]+'.ipynb')
    assert source_path.is_file()
    code_cells=[c for c in nb.cells if c.cell_type=='code']
    assert all(c.execution_count is not None for c in code_cells),path.name+' has unexecuted cells'
    assert all(o.output_type!='error' for c in code_cells for o in c.outputs),path.name+' has error outputs'
    for c in code_cells:
        ast.parse(c.source)
        for output in c.outputs:
            strings=[]
            if 'text' in output:strings.extend(collect_strings(output['text']))
            for mime,value in output.get('data',{}).items():
                if mime.startswith('text/') or mime=='application/json':strings.extend(collect_strings(value))
                assert not any(token in mime for token in ['npy','ndarray','dataframe']),path.name+' has array/dataframe binary output'
            for text in strings:
                tokens=set(re.findall(r'(?<![0-9a-f])[0-9a-f]{10}(?![0-9a-f])',text))
                assert not tokens.intersection(customer_ids),path.name+' privacy check failed; values suppressed'
                assert not re.search(r'(?i)<th[^>]*>\s*client_id\s*</th>',text),path.name+' has customer table'
                assert not re.search(r'(?i)\b(?:array|ndarray)\s*\(\s*\[',text),path.name+' has ndarray dump'
                count=len(text.encode('utf-8'));assert count<250000,path.name+' has large textual output'
                text_outputs+=1;text_bytes+=count
    executed_notebooks.append({'name':path.name,'code_cells':len(code_cells),'status':'passed'})
for path in (ROOT/'notebooks').glob('*.ipynb'):
    nb=nbformat.read(path,4);nbformat.validate(nb)
    for c in nb.cells:
        if c.cell_type=='code':ast.parse(c.source)
    if '_train_' in path.name:
        assert all(c.execution_count is None and c.outputs==[] for c in nb.cells if c.cell_type=='code')
assert text_bytes<5000000,'Unexpectedly large combined textual output'
checks['notebook_format_syntax_and_execution_state']='passed'
checks['no_actual_customer_ids_customer_tables_or_large_array_text_outputs']='passed'
print('PASS: 출력 개인정보/배열·전체 형식/문법 검사; 텍스트 출력 수:',text_outputs,'총 bytes:',text_bytes)
print('고객ID·원본 행·대용량 입력 배열은 출력하지 않았습니다.')'''),
md('## 5. 완료 판정 저장\n검사가 모두 PASS인 경우에만 completion_checks.json을 기록합니다. 현재95감사 자체는 실제 실행 완료 후 runner의 실행 로그/사본으로 확인하며, 위 실행사본 검사에서는 실행 중인 자신만 제외했습니다. 7개 기본 결과 확보 이후 추가 학습을 시작하지 않습니다.'),
code('''assert len(execution_evidence)==5 and len(reuse_evidence)==2 and all(v=='passed' for v in checks.values())
audit={'status':'passed','scope':'seven models, seed42 only; completed result audit without fitting or prediction',
       'source_commit':CFG['source_commit'],'protocol_sha256':protocol['sha256'],
       'seed':42,'patience':5,'max_epochs':50,'batch_size':64,
       'train_customers':120023,'validation_customers':40008,'final_test_customers':0,
       'additional_seeds_run':[],'tuning_run':False,'ml_comparison_run':False,
       'result_json_sha256':sha(ROOT/'seed42_results.json'),'input_sha256':result['input_sha256'],
       'checks':checks,'five_new_model_executions':execution_evidence,'two_reuse_audits':reuse_evidence,
       'executed_notebooks_checked':executed_notebooks,'text_outputs_checked':text_outputs,'total_text_output_bytes':text_bytes,
       'models_at_max_epochs':[name for name,row in rows.items() if row['max_epochs_reached']],
       'privacy_notes':['Actual customer IDs used only as an in-memory equality set; no IDs are emitted.',
                        'PNG learning curves are allowed; textual ndarray/customer table dumps are rejected.',
                        'Currently running 95 execution is validated by its runner completion log after this cell.'],
       'new_fits_in_this_audit':0,'new_predictions_in_this_audit':0}
(ROOT/'completion_checks.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2),encoding='utf-8')
print('최종 완료 검사 PASS — 7/7·새5종 실제학습·기존2종 감사재사용, 추가실행0')
print('50epoch 상한 도달 모델:',audit['models_at_max_epochs'])
print('완료 판정 파일:',ROOT/'completion_checks.json')''')]
nb=nf.v4.new_notebook(cells=cells,metadata={'kernelspec':{'name':'incrementalvalue-comparison','display_name':'Incremental Value comparison (Python 3.12.6)','language':'python'},'language_info':{'name':'python','version':'3.12.6'}})
nf.validate(nb)
for c in nb.cells:
    if c.cell_type=='code':
        import ast
        ast.parse(c.source)
nf.write(nb,root/'notebooks/95_completion_checks.ipynb')
print('95 completion notebook prepared, not executed')
