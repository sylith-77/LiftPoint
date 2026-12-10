"""Author aggregate-only ML selection notebook; no estimator fits or predictions."""
from pathlib import Path
import ast,hashlib,json,textwrap
import nbformat as nbf

ROOT=Path(__file__).resolve().parents[1]
def md(s):return nbf.v4.new_markdown_cell(textwrap.dedent(s).strip())
def code(s):return nbf.v4.new_code_cell(textwrap.dedent(s).strip())

BOOT=r'''
from pathlib import Path
import sys,json,hashlib,math,platform,importlib.metadata,ast
from datetime import datetime,timezone
import numpy as np
import pandas as pd
import nbformat as nf
from IPython.display import display
PROJECT=next(p for p in [Path.cwd(),*Path.cwd().parents] if (p/'AGENTS.md').is_file() and (p/'.local').is_dir())
ROOT=PROJECT/'.local/restart_v1_final_20261105'
PROTOCOL=json.loads((ROOT/'protocol.json').read_text(encoding='utf-8'))
MLCFG=json.loads((ROOT/'ml/ml_config.json').read_text(encoding='utf-8'))
def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))
def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(8*1024**2),b''):h.update(b)
    return h.hexdigest()
def write(path,value):Path(path).write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
sources={'lr_C1':'20_ml_lr_C1','lr_C01':'21_ml_lr_C01','hgb_L15':'22_ml_hgb_L15','hgb_L31':'23_ml_hgb_L31'}
assert [s['id'] for s in MLCFG['settings']]==['lr_C1','lr_C01','hgb_L15','hgb_L31']
assert PROTOCOL['ml']['selection']=='largest validation selection_gain; exact tie original family/setting order'
assert (ROOT/'dl_representative.json').is_file(),'DL representative stage must precede ML comparison.'
DL=read(ROOT/'dl_representative.json')
assert DL.get('status')=='passed','No valid DL representative was selected.'
print('이번 단계는 저장된 네 ML 설정의 집계·작업 대표 선정뿐입니다. 새 학습·모델 로딩/추론·테스트 자료 읽기는 없습니다.')
print('ML 선택 규칙: 반올림 전 검증 선정 이득 최대, 완전히 동점이면 지정한 계열/설정 순서')
print('DL은세시드 평균, ML은고정random_state42 한 실행입니다. ML을3회 반복 확인했다고 표현하지 않습니다.')
'''

HELPERS=r'''
def current_code_without_selector(path):
    nb=nf.read(path,4)
    return '\n'.join(c.source for c in nb.cells if c.cell_type=='code' and 'run-selector' not in c.metadata.get('tags',[]))

def check_parameters(setting,summary,fit_attempts):
    trained={}
    for condition in [0,1]:
        key=f'p{condition}';params=summary['model_artifacts'][key]['parameters']
        assert params['random_state']==42 and params['warm_start'] is False and params['class_weight'] is None
        if setting['family']=='LogisticRegression':
            assert params['C']==setting['C'] and params['solver']=='lbfgs'
            assert params['l1_ratio']==0 and params['penalty']=='deprecated' and params['tol']==1e-4
            assert params['max_iter'] in [1000,3000]
            head=[a for a in fit_attempts if a['condition']==condition]
            assert head and head[0]['fit_label']=='initial' and head[0]['max_iter']==1000
            retries=[a for a in head if a['fit_label']=='authorized convergence retry']
            assert len(retries)<=1
            if params['max_iter']==3000:
                assert head[0]['status']=='convergence_warning' and len(retries)==1
                assert retries[0]['max_iter']==3000 and retries[0]['status']=='completed'
                assert not any(w['category']=='ConvergenceWarning' for w in retries[0]['warnings'])
            else:assert not retries and head[0]['status']=='completed'
        else:
            expected={'loss':'log_loss','learning_rate':.05,'max_iter':200,'max_leaf_nodes':setting['max_leaf_nodes'],
                'min_samples_leaf':50,'l2_regularization':1.0,'max_features':1.0,'categorical_features':None,
                'early_stopping':False,'random_state':42,'class_weight':None,'warm_start':False}
            assert all(params[k]==v for k,v in expected.items())
            assert summary['model_artifacts'][key]['n_iter']==200
        trained[key]=params
    return trained

def attempt_measurement(folder):
    path=folder/'fit_measurements.json'
    if not path.is_file():return {'seconds':0.,'actual_classifier_fit_attempts':0,'convergence_retries':0}
    data=read(path)
    return {'seconds':float(sum(h['seconds'] for h in data.get('head_measurements',{}).values())),
            'actual_classifier_fit_attempts':len(data.get('fit_attempts',[])),
            'convergence_retries':len([a for a in data.get('fit_attempts',[]) if a.get('fit_label')=='authorized convergence retry'])}

def validate_completed(setting,folder,execution,execution_path):
    # Each gate below is technical; no minimum score or preferred direction exists.
    assert execution['status']=='passed' and execution['source_sha256']==execution['source_sha256_at_end']
    executed=Path(execution['executed_notebook']);nb=nf.read(executed,4)
    cells=[c for c in nb.cells if c.cell_type=='code']
    assert len(cells)==10 and all(c.execution_count is not None for c in cells)
    assert not any(o.output_type=='error' for c in cells for o in c.outputs)
    assert current_code_without_selector(executed)==current_code_without_selector(ROOT/'notebooks'/(sources[setting['id']]+'.ipynb'))
    summary=read(folder/'summary.json');reload=read(folder/'fresh_reload_verification.json')
    checks=read(folder/'technical_checks.json');configuration=read(folder/'configuration.json');fit_attempts=read(folder/'fit_attempts.json')
    assert summary['status']=='passed' and summary['configuration_id']==setting['id'] and summary['family']==setting['family']
    assert summary['seed']==42 and summary['warm_started'] is False
    assert summary['train_customers']==120023 and summary['validation_customers']==40008 and summary['final_test_customers']==0
    assert summary['input_features']==91 and summary['feature_order_sha256']==MLCFG['input_feature_order_sha256']
    assert summary['ml_config_sha256']==sha(ROOT/'ml/ml_config.json') and configuration['ml_config_sha256']==summary['ml_config_sha256']
    assert summary['protocol_sha256']==sha(ROOT/'protocol.json') and configuration['protocol_sha256']==summary['protocol_sha256']
    assert summary['validity']['eligible'] is True and summary['validity']['excluded'] is False
    assert checks['observed_condition_only_training'] and checks['no_counterfactual_labels_created']
    assert checks['manual_global_metric_check']=='passed' and checks['global_selected']==12002 and checks['final_test_customers']==0
    assert checks['validation_customer_order_sha256']==summary['validation_customer_order_sha256']=='dbf1c148cc07ccf41b48631ef2e2b9222a3237701090e2c03d955adca34d9072'
    assert reload['status']=='passed' and reload['selected']==12002 and reload['max_abs_prediction_error']<=1e-12
    assert reload['predictions_same_customer_order'] and reload['manual_global_metric_check']=='passed' and reload['no_fit_called']
    metrics=summary['validation']
    assert metrics['selected']==12002 and metrics['selected_treated']+metrics['selected_control']==12002
    assert metrics['selected_treated']>0 and metrics['selected_control']>0
    assert all(np.isfinite(metrics[k]) for k in ['uplift_at_30','whole_population_uplift','selection_gain'])
    assert -1<=metrics['uplift_at_30']<=1 and -1<=metrics['whole_population_uplift']<=1
    assert np.isclose(metrics['selection_gain'],metrics['uplift_at_30']-metrics['whole_population_uplift'],rtol=0,atol=1e-15)
    for k in ['uplift_at_30','whole_population_uplift','selection_gain']:assert reload[k]==metrics[k]
    assert np.isfinite(summary['factual_validation_bce']) and summary['factual_validation_bce']>=0
    assert abs(reload['factual_validation_bce']-summary['factual_validation_bce'])<=1e-12
    for condition in [0,1]:
        file=folder/f'model_p{condition}.joblib';key=f'p{condition}'
        assert file.resolve()==Path(summary['model_artifacts'][key]['path']).resolve()
        assert sha(file)==summary['model_artifacts'][key]['sha256']
    trained=check_parameters(setting,summary,fit_attempts)
    admissions=[]
    for event_path in (ROOT/'events').glob('*.json'):
        event=read(event_path)
        if event['run_id']=='ml_'+setting['id'] and event['attempt']==folder.name.removeprefix('attempt_') and event.get('fit_label') and event.get('budget'):
            if event['status']=='running':admissions.append(event)
    assert len(admissions)==len(fit_attempts)==summary['actual_classifier_fit_attempts']
    for event in admissions:
        assert event['budget']['allowed'] is True and event['budget']['elapsed_seconds']<21600
        assert datetime.fromisoformat(event['budget']['checked_utc'])<datetime.fromisoformat(PROTOCOL['new_training_deadline_utc'])
        assert event['protocol_sha256']==summary['protocol_sha256']
    return summary,reload,trained,{'status':'passed','configuration_id':setting['id'],'folder':str(folder),
        'execution_log':str(execution_path),'executed_notebook':str(executed),'executed_code_cells':10,
        'initial_and_retry_admission_checks':len(admissions),'all_admissions_before_common_six_hour_deadline':True,
        'model_sha256':{key:summary['model_artifacts'][key]['sha256'] for key in ['p0','p1']},
        'low_score_filter_applied':False}
'''

COLLECT=r'''
attempt_records=[];eligible=[];excluded_configurations=[];candidate_evidence=[];score_rows=[]
for setting in MLCFG['settings']:
    cid=setting['id'];valid=[];folder_root=ROOT/'runs'/'ml'/cid
    logs={}
    for log_path in sorted((ROOT/'logs').glob(sources[cid]+'_attempt_*_execution.json')):
        log=read(log_path);attempt=log_path.stem.split('_attempt_',1)[1].split('_execution',1)[0]
        logs[attempt]=(log_path,log)
    folders={p.name.removeprefix('attempt_'):p for p in sorted(folder_root.glob('attempt_*')) if p.is_dir()}
    total_cost=0.;total_fits=0;total_conv=0;excluded_attempts=[]
    for attempt in sorted(set(logs)|set(folders)):
        folder=folders.get(attempt,folder_root/('attempt_'+attempt));measurement=attempt_measurement(folder)
        total_cost+=measurement['seconds'];total_fits+=measurement['actual_classifier_fit_attempts'];total_conv+=measurement['convergence_retries']
        execution_path,execution=logs.get(attempt,(None,None))
        record={'configuration_id':cid,'attempt':attempt,'folder':str(folder),'execution_status':execution['status'] if execution else 'no_finished_notebook_log',
                'execution_log':str(execution_path) if execution_path else None,**measurement,'valid_uplift_completion':False}
        if execution and execution['status']=='passed':
            try:
                summary,reload,trained,evidence=validate_completed(setting,folder,execution,execution_path)
                record.update({'status':'valid','valid_uplift_completion':True,'reason':'Required technical gates passed; score was not used for eligibility.'})
                valid.append((folder,summary,reload,trained,evidence,execution));candidate_evidence.append(evidence)
            except Exception as exc:
                record.update({'status':'technical_exclusion','reason':'Completed notebook failed the required saved-artifact/configuration/order/reload/admission checks.',
                               'technical_failure_type':type(exc).__name__,'local_details':'Original metadata and notebook preserved in folder/log; no customer content copied.'})
                excluded_attempts.append(record.copy())
        else:
            reason='Notebook did not complete its required checks; partial files do not constitute a valid T-learner.'
            category='incomplete_or_technical_failure'
            if execution and execution.get('failure'):
                reason='Notebook execution failed; original error is preserved in the local execution log.'
            for condition in [0,1]:
                failure_path=folder/f'p{condition}_failure.json'
                if failure_path.is_file():
                    failure=read(failure_path)
                    if failure.get('status')=='budget_skipped':reason='Common six-hour admission window ended before both models completed.';category='budget_incomplete'
                    elif 'Still not converged after authorized' in failure.get('message',''):
                        reason='Convergence check still failed after the single authorized max_iter3000 retry.';category='convergence_check_failure'
            record.update({'status':category,'reason':reason});excluded_attempts.append(record.copy())
        attempt_records.append(record)
    assert len(valid)<=1,'More than one valid completion for a setting requires investigation; do not select a better rerun.'
    if valid:
        folder,summary,reload,trained,evidence,execution=valid[0]
        item={'setting':setting,'folder':folder,'summary':summary,'reload':reload,'trained_parameters':trained,'evidence':evidence,'execution':execution}
        eligible.append(item)
        m=summary['validation']
        score_rows.append({'configuration_id':cid,'family':setting['family'],'C':setting['C'],'max_leaf_nodes':setting['max_leaf_nodes'],
            'tie_order':setting['tie_order'],'eligible':True,'status':'valid','selected_effect_pp':100*m['uplift_at_30'],
            'whole_population_effect_pp':100*m['whole_population_uplift'],'selection_gain_pp':100*m['selection_gain'],
            'factual_validation_bce':summary['factual_validation_bce'],'valid_fit_seconds':summary['fit_seconds'],
            'valid_notebook_wall_seconds':execution['wall_seconds'],
            'valid_fresh_reload_wall_seconds':reload['subprocess_wall_seconds'],
            'valid_sampled_kernel_rss_GiB':summary['memory']['sampled_max_kernel_rss_bytes']/1024**3,
            'actual_notebook_attempts':len(set(logs)|set(folders)),'all_attempt_classifier_fits':total_fits,
            'all_attempt_convergence_retries':total_conv,'all_attempt_fit_seconds':total_cost,
            'selected_attempt':folder.name,'exclusion_reason':None})
    else:
        reason='No attempt with complete required technical checks.' if excluded_attempts else 'No completed attempt was available (not a low-score exclusion).'
        excluded_configurations.append({'configuration_id':cid,'reason':reason,'attempts':excluded_attempts,'performance_based_exclusion':False})
        score_rows.append({'configuration_id':cid,'family':setting['family'],'C':setting['C'],'max_leaf_nodes':setting['max_leaf_nodes'],
            'tie_order':setting['tie_order'],'eligible':False,'status':'unavailable','selected_effect_pp':None,
            'whole_population_effect_pp':None,'selection_gain_pp':None,'factual_validation_bce':None,'valid_fit_seconds':None,
            'valid_notebook_wall_seconds':None,'valid_fresh_reload_wall_seconds':None,'valid_sampled_kernel_rss_GiB':None,
            'actual_notebook_attempts':len(set(logs)|set(folders)),'all_attempt_classifier_fits':total_fits,
            'all_attempt_convergence_retries':total_conv,'all_attempt_fit_seconds':total_cost,'selected_attempt':None,'exclusion_reason':reason})
scorecard=pd.DataFrame(score_rows).sort_values('tie_order').reset_index(drop=True)
scorecard.to_csv(ROOT/'ml_scorecard.csv',index=False)
display(scorecard)
print('유효 ML 구성:',len(eligible),'/4; 모든 정상 저점수도 유효성·대표 선정 후보에 포함했습니다.')
print('실제 분류모델 fit 시도:',sum(r['all_attempt_classifier_fits'] for r in score_rows),
      '허용 수렴 재시도:',sum(r['all_attempt_convergence_retries'] for r in score_rows))
'''

SELECT=r'''
chosen=sorted(eligible,key=lambda x:(-x['summary']['validation']['selection_gain'],x['setting']['tie_order']))[0] if eligible else None
selection_time=datetime.now(timezone.utc).isoformat()
if chosen:
    s=chosen['summary'];setting=chosen['setting'];folder=chosen['folder'];m=s['validation']
    representative={'status':'passed','configuration_id':setting['id'],'family':setting['family'],'learner':'T-learner','random_state':42,
        'selection_rule':'largest unrounded validation selection_gain; exact tie original family/setting order',
        'tie_order':setting['tie_order'],'selected_at_utc':selection_time,'source_commit':PROTOCOL['source_commit'],
        'protocol_sha256':sha(ROOT/'protocol.json'),'ml_config_sha256':sha(ROOT/'ml/ml_config.json'),
        'model_paths':{key:s['model_artifacts'][key]['path'] for key in ['p0','p1']},
        'model_sha256':{key:s['model_artifacts'][key]['sha256'] for key in ['p0','p1']},
        'settings':{'specified_setting':setting,'trained_parameters':chosen['trained_parameters'],'api_note':s['api_note'],
                    'factual_groups_only':True,'no_counterfactual_labels':True,'feature_order_sha256':MLCFG['input_feature_order_sha256']},
        'validation_metrics':{**m,'factual_bce':s['factual_validation_bce']},'time':{'fit_seconds':s['fit_seconds'],
            'notebook_wall_seconds':chosen['execution']['wall_seconds'],'fresh_reload_subprocess_seconds':chosen['reload']['subprocess_wall_seconds'],
            'note':'Concurrent resource load may be present; classifier and notebook times are different scopes.'},
        'memory':s['memory'],'attempts':[a for a in attempt_records if a['configuration_id']==setting['id']],
        'evidence':chosen['evidence'],'summary_path':str((folder/'summary.json').resolve()),
        'validation_predictions_path':str((folder/'validation_predictions.npz').resolve()),
        'all_eligible_configurations':[x['setting']['id'] for x in eligible],
        'unavailable_configurations':[x['configuration_id'] for x in excluded_configurations],
        'fixed_single_execution_not_three_seed_repeat':True,'final_test_evaluated':False}
    print('선정한 ML 작업 대표:',setting['id'],'검증 선정 이득:',100*m['selection_gain'],'%p')
    print('이는 네 설정 중의 작업 대표이며 통계적 우위나 테스트 승리를 뜻하지 않습니다.')
else:
    representative={'status':'unavailable','configuration_id':None,'family':None,'model_paths':None,'model_sha256':None,
        'selected_at_utc':selection_time,'source_commit':PROTOCOL['source_commit'],
        'reason':'No technically valid ML configuration completed. Final DL-ML comparison must not run.',
        'excluded_or_incomplete':excluded_configurations,'final_comparison_blocked':True,'final_test_evaluated':False}
    print('유효 ML 대표가 없으므로 두 대표 최종 비교를 수행할 수 없습니다. 복구 지점을 기록합니다.')
write(ROOT/'ml_representative.json',representative)
result={'status':'passed' if chosen else 'unavailable','task':'limited ML comparison and representative selection',
    'source_commit':PROTOCOL['source_commit'],'selected_at_utc':selection_time,'planned_configurations':4,
    'valid_configurations':len(eligible),'scorecard':score_rows,'representative':representative,
    'attempt_records':attempt_records,'excluded_configurations':excluded_configurations,'candidate_evidence':candidate_evidence,
    'actual_classifier_fit_attempts':sum(r['all_attempt_classifier_fits'] for r in score_rows),
    'actual_notebook_attempts':sum(r['actual_notebook_attempts'] for r in score_rows),
    'authorized_convergence_retries':sum(r['all_attempt_convergence_retries'] for r in score_rows),
    'all_attempt_fit_seconds_sum':sum(r['all_attempt_fit_seconds'] for r in score_rows),
    'valid_fit_seconds_sum':sum(x['summary']['fit_seconds'] for x in eligible),
    'no_low_score_exclusions':True,'new_fit_or_prediction_in_this_notebook':False,'test_data_read':False,
    'notes':['DL selection uses a three-seed mean; ML uses one fixed random_state42 run per setting, not three stability repetitions.',
             'All technically valid normal completions remain eligible including low or negative scores.',
             'Observed-condition BCE and uplift selection gain measure different properties.',
             'Only no-completion or documented technical-check failure can make a candidate unavailable.',
             'No DL or ML representative means the final comparison must not run.']}
write(ROOT/'ml_selection_results.json',result)
print('대표 파일과 전체 성적표/실패·제외 근거를 저장했습니다. 새 모델·추가 설정 탐색은 하지 않습니다.')
'''

PLOT=r'''
import matplotlib.pyplot as plt
plt.rcParams['svg.hashsalt']='IncrementalValue-limited-ML-20261105'
fig,axes=plt.subplots(1,4,figsize=(18,4.4))
fields=[('selected_effect_pp','Selected effect (%p)'),('selection_gain_pp','Selection gain (%p)'),
        ('factual_validation_bce','Factual validation BCE'),('valid_fit_seconds','Valid fit time (seconds)')]
labels=scorecard.configuration_id.tolist()
for ax,(field,label) in zip(axes,fields):
    values=pd.to_numeric(scorecard[field],errors='coerce').to_numpy(dtype=float)
    ax.bar(np.arange(4),values,color=['#0072B2' if row['eligible'] else '#999999' for row in score_rows])
    ax.set_xticks(np.arange(4),labels,rotation=30);ax.set_title(label);ax.grid(axis='y',alpha=.2)
    for i,value in enumerate(values):
        if np.isfinite(value):ax.annotate(f'{value:.4f}' if field!='valid_fit_seconds' else f'{value:.1f}',(i,value),ha='center',va='bottom',fontsize=8)
        else:ax.text(i,.02,'not valid',transform=ax.get_xaxis_transform(),rotation=90,ha='center',va='bottom',color='#666666')
fig.suptitle('Limited ML comparison: fixed single run per setting; no score-based exclusions')
fig.tight_layout()
fig.savefig(ROOT/'ml_comparison.svg',metadata={'Date':None});fig.savefig(ROOT/'ml_comparison.png',dpi=140)
plt.show();plt.close(fig)
print('ML 설정 비교 그림을 저장했습니다. epoch별 학습곡선은 기록된 것이 없으므로 만들어 넣지 않았습니다.')
'''

nb=nbf.v4.new_notebook(cells=[
    md('''# 제한 ML 비교 결과와 작업 대표 선정
    네 설정의 학습·저장/재로딩 검사가 끝난 뒤 실행하는 집계 노트북입니다. 학습이나 모델 추론을 추가하지 않습니다. 정상 완료한 낮은 점수도 후보로 유지하며, 기술적 미완료·검사 실패만 사유를 남겨 제외합니다.'''),
    md('## 1. 고정 규칙과 저장 파일 확인\n확인할 출력: 원래 네 설정의 순서, DL대표 선정 완료, ML고정1회와 DL세시드 평균의 차이입니다.'),code(BOOT),
    md('## 2. 기술적 유효성 검사 정의\n완료 실행노트북·설정·피처순서·관측조건·전역12002명·저장모델SHA·별도재로딩·6시간 admission을 확인합니다. 점수 기준은 검사에 없습니다.'),code(HELPERS),
    md('## 3. 네 설정의 실제 완료·실패·비용 집계\n각 설정은 유효 완료가 최대 한 건이어야 합니다. 실패/미완료 기록과 실제 분류모델fit 시도 수·수렴 재시도를 보존합니다.'),code(COLLECT),
    md('## 4. 반올림 전 검증 선정 이득으로 대표 고정\n가장 큰 선정 이득을 고릅니다. 수치상 완전히 같으면 지정한 계열/설정 순서로 결정합니다. 유효 결과가0이면 대표없음과 최종비교중단을 기록합니다.'),code(SELECT),
    md('## 5. 실제 집계 그림\n선정군 효과·전체효과 대비 선정 이득·관측조건BCE·시간을 구분합니다. DL반복 평균과 ML고정1회의 실험구조 차이를 유지합니다.'),code(PLOT)
],metadata={'kernelspec':{'display_name':'Python (IncrementalValue comparison)','language':'python','name':'incrementalvalue-comparison'},'language_info':{'name':'python','version':'3.12.6'}})
nbf.validate(nb)
for c in nb.cells:
    if c.cell_type=='code':ast.parse(c.source)
path=ROOT/'notebooks/31_ml_selection.ipynb';nbf.write(nb,path)
proof={'status':'prepared_unexecuted','code_cells':sum(c.cell_type=='code' for c in nb.cells),'source_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
       'syntax_and_nbformat':'passed','fits_executed':0,'predictions_executed':0}
(ROOT/'ml/selection_preparation_checks.json').write_text(json.dumps(proof,indent=2),encoding='utf-8')
print(json.dumps(proof))
