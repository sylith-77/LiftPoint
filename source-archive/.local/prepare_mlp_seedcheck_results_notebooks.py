"""Author result-only notebooks; never execute training or prediction."""
from pathlib import Path
import ast
import nbformat as nf

ROOT=Path(__file__).resolve().parent/'restart_v1_mlp_seedcheck_20261105'
(ROOT/'notebooks').mkdir(parents=True,exist_ok=True)
BOOT='''from pathlib import Path
import sys,json,hashlib,platform,importlib.metadata
import numpy as np
import pandas as pd
from IPython.display import display
candidates=[Path.cwd(),*Path.cwd().parents]
ROOT=next((p for p in candidates if (p/'comparison_config.json').is_file()),None)
if ROOT is None:
    ROOT=next(p/'.local/restart_v1_mlp_seedcheck_20261105' for p in candidates if (p/'.local/restart_v1_mlp_seedcheck_20261105/comparison_config.json').is_file())
sys.path.insert(0,str(ROOT/'support'))
from protocol import verify_lock,protocol_identity
def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
CFG=read(ROOT/'comparison_config.json');INPUTS=(ROOT/CFG['inputs']).resolve()
assert CFG['seeds']==[2026,3407] and CFG['patience']==5 and CFG['max_epochs']==50 and CFG['batch_size']==64
assert CFG['learning_rate']==.001 and CFG['min_delta']==0 and CFG['mlp_units']==64
assert CFG['shared_units']==32 and CFG['branch_units']==16
lock=verify_lock(ROOT,INPUTS);protocol=protocol_identity(ROOT)
reuse=read(ROOT/'seed42_reuse_check.json');assert reuse['status']=='passed'
assert reuse['input_sha256']=={k:v['sha256'] for k,v in lock['files'].items()}
versions={x:importlib.metadata.version(x) for x in ['numpy','pandas','matplotlib','nbformat']}
print('今回範囲: MLP 추가 시드 반복 확인 — 두 번째 튜닝 아님')
print('기준 원격 SHA:',CFG['source_commit'],'Python:',platform.python_version(),'환경:',versions)
print('입력/고정분할: 기존 학습120023·검증40008·최종테스트0')
print('새 시드:',CFG['seeds'],'첫Dense64 고정·공통Dropout0/0.2만 비교')
'''.replace('今回範囲','이번 범위')

HELPERS='''def first_p5(history):
    best=-np.inf;selected=None;wait=0
    for r in history:
        if r['uplift_at_30']>best:best=r['uplift_at_30'];selected=r['epoch'];wait=0
        else:wait+=1
        if wait>=5:return r['epoch'],selected
    return None,selected

def locate_source(seed,variant):
    import ast,nbformat
    matches=[]
    for path in (ROOT/'notebooks').glob('1*_train_*.ipynb'):
        nb=nbformat.read(path,4);values={}
        for cell in nb.cells:
            if cell.cell_type!='code':continue
            for node in ast.parse(cell.source).body:
                if isinstance(node,ast.Assign) and isinstance(node.value,ast.Constant):
                    for target in node.targets:
                        if isinstance(target,ast.Name):values[target.id]=node.value.value
        if values.get('SEED')==seed and values.get('VARIANT')==variant:matches.append(path)
    assert len(matches)==1,(seed,variant,'requires one visible source notebook')
    return matches[0]

def row_from_history(seed,variant,summary,history,folder,result_type):
    best=int(summary['best_epoch']);stop=len(history);selected=history[best-1];last=history[-1]
    assert [r['epoch'] for r in history]==list(range(1,stop+1))
    assert all(r['selected']==12002 for r in history)
    first_stop,selected_epoch=first_p5(history)
    assert selected_epoch==best and (first_stop==stop or (first_stop is None and stop==50))
    reused=seed==42
    return {'seed':seed,'variant':variant,'seed_role':'exploratory_selected_on_seed42' if reused else 'new_confirmation_seed',
            'result_type':result_type,'encoder_units':64,'shared_dropout_rate':.2 if variant=='B' else 0.,
            'selected_effect_pp':100*selected['uplift_at_30'],'whole_effect_pp':100*selected['whole_population_uplift'],
            'selection_gain_pp':100*selected['selection_gain'],'best_epoch':best,'stop_epoch':stop,
            'max_epochs_reached':stop==50,
            'best_train_bce_logged':selected['loss'],'best_validation_bce_logged':selected['val_loss'],
            'terminal_train_bce_logged':last['loss'],'terminal_validation_bce_logged':last['val_loss'],
            'best_validation_bce_manual_recorded':selected['manual_val_bce'],
            'terminal_validation_bce_manual_recorded':last['manual_val_bce'],
            'time_seconds':sum(r['epoch_wall_seconds'] for r in history) if reused and variant=='baseline' else summary['fit_seconds'],
            'time_measurement':'p5 first-stop prefix: recorded epoch sum' if reused and variant=='baseline' else ('original seed42 B fit wall' if reused else 'this execution fit wall'),
            'fit_seconds_this_task':0. if reused else summary['fit_seconds'],
            'notebook_wall_seconds_this_task':None,'fresh_reload_cell_seconds_this_task':None,
            'original_source_fit_seconds':summary['fit_seconds'],
            'sampled_kernel_rss_GiB':summary['memory']['sampled_max_kernel_rss_bytes']/1024**3,
            'rss_measurement':'original full p10 fit, not p5 prefix peak' if reused and variant=='baseline' else ('original seed42 B full fit' if reused else 'this execution fit sampled kernel RSS'),
            'parameters':summary['parameters'],'source_folder':str(folder)}
'''

COLLECT='''rows=[];histories={};evidence={};missing=[];attempts=[]
for variant,wanted in [('baseline',(3,8)),('B',(1,6))]:
    a=reuse['models'][variant];folder=Path(a['source_folder'])
    s=read(folder/'summary.json');h=read(folder/'history.json')[:wanted[1]]
    assert (s['best_epoch'],len(h))==wanted
    for file in ['best.keras','history.json','summary.json','validation_predictions.npz']:
        assert sha(folder/file)==a['source_files_sha256'][file]
    rows.append(row_from_history(42,variant,s,h,folder,'audited_seed42_reuse'))
    histories[(42,variant)]=h;evidence[f'42/{variant}']={'source_folder':str(folder),'reuse_audit':str(ROOT/'seed42_reuse_check.json')}

for seed in [2026,3407]:
    for variant in ['baseline','B']:
        source=locate_source(seed,variant);valid=[]
        runroot=ROOT/'runs'/CFG['experiment_id']/variant/f'seed_{seed}'
        logs=[]
        for log_path in (ROOT/'logs').glob(source.stem+'_attempt_*_execution.json'):
            log=read(log_path);logs.append((log_path,log))
            attempts.append({'seed':seed,'variant':variant,'attempt':log_path.stem.split('_attempt_')[1].split('_execution')[0],
                             'status':log['status'],'log':str(log_path),'fit_cell_started_or_completed':any(x.get('index')==20 for x in log.get('cells',[]))})
        for folder in sorted(runroot.glob('attempt_*')):
            required=['summary.json','history.json','fresh_reload_verification.json','protocol.json']
            if not all((folder/f).is_file() for f in required):continue
            attempt=folder.name.split('attempt_',1)[1]
            passed=[(lp,l) for lp,l in logs if l['status']=='passed' and lp.stem.endswith('_attempt_'+attempt+'_execution')]
            if not passed:continue
            s=read(folder/'summary.json');h=read(folder/'history.json');r=read(folder/'fresh_reload_verification.json')
            assert s['model']=='mlp' and s['mode']=='seed_repeat' and s['seed']==seed and s['variant']==variant
            assert s['encoder_units']==64 and s['shared_dropout']==(.2 if variant=='B' else 0)
            assert s['patience']==5 and s['batch_size']==64 and s['max_epochs']==50 and s['learning_rate']==.001 and s['min_delta']==0
            assert s['initial_optimizer_iterations']==0 and s['warm_started'] is False and s['final_test_customers']==0
            assert s['train_customers']==120023 and s['validation_customers']==40008
            assert s['protocol_sha256']==read(folder/'protocol.json')['sha256']==protocol['sha256']
            assert r['status']=='passed' and r['selected']==12002 and r['max_abs_prediction_error']<=1e-6
            assert np.isclose(r['uplift_at_30'],s['best_validation']['uplift_at_30'],atol=1e-12,rtol=0)
            valid.append((folder,s,h,r,passed[0]))
        assert len(valid)<=1,'A low valid score must not trigger another performance retry.'
        if not valid:missing.append({'seed':seed,'variant':variant,'reason':'one valid completed fit not yet available'});continue
        folder,s,h,r,(lp,l)=valid[0]
        row=row_from_history(seed,variant,s,h,folder,'new_seed_repeat_fit');rows.append(row)
        row['notebook_wall_seconds_this_task']=l['wall_seconds']
        row['fresh_reload_cell_seconds_this_task']=next(x['seconds'] for x in l['cells'] if x['index']==28)
        histories[(seed,variant)]=h
        evidence[f'{seed}/{variant}']={'source_folder':str(folder),'summary':str(folder/'summary.json'),'history':str(folder/'history.json'),
                                     'fresh_reload':str(folder/'fresh_reload_verification.json'),'source_notebook':str(source),'execution_log':str(lp),
                                     'source_sha256':l['source_sha256'],'attempt':folder.name}
complete=len(rows)==6 and not missing
print('유효 신규 완료:',sum(r['seed']!=42 for r in rows),'/4; seed42 재사용2; 실제 기록된 시도 수:',len(attempts))
if missing:display(pd.DataFrame(missing));print('미완료이므로 최종 성적표/개선 결론을 만들지 않습니다.')
(ROOT/'results_progress.json').write_text(json.dumps({'complete':complete,'valid_new_completed':sum(r['seed']!=42 for r in rows),
     'attempts_recorded':len(attempts),'missing':missing},ensure_ascii=False,indent=2),encoding='utf-8')
'''

ORDERS='''order_checks=[]
if complete:
    for seed in [2026,3407]:
        base=histories[(seed,'baseline')];b=histories[(seed,'B')];common=min(len(base),len(b));epochs=[]
        for left,right in zip(base[:common],b[:common]):
            epoch=left['epoch'];assert epoch==right['epoch']
            assert left['train_order_epoch_index']==right['train_order_epoch_index']==epoch-1
            assert left['train_order_sha256']==right['train_order_sha256']
            assert left['train_customer_order_sha256']==right['train_customer_order_sha256']
            epochs.append({'epoch':epoch,'train_order_epoch_index':epoch-1,'train_order_sha256':left['train_order_sha256'],
                           'train_customer_order_sha256':left['train_customer_order_sha256'],'status':'matched'})
        order_checks.append({'seed':seed,'common_epochs':common,'baseline_epochs':len(base),'B_epochs':len(b),'epochs':epochs,'status':'passed'})
    (ROOT/'order_pair_checks.json').write_text(json.dumps({'status':'passed','loader_changed_to_force_matching':False,'checks':order_checks},indent=2),encoding='utf-8')
    print('PASS: 두 새 시드 각각의 공통 epoch 범위에서 실제 학습 고객 순서 SHA 일치')
    display(pd.DataFrame([{k:v for k,v in r.items() if k!='epochs'} for r in order_checks]))
'''

PAIRS='''if complete:
    frame=pd.DataFrame(rows).sort_values(['seed','variant']).reset_index(drop=True)
    pairs=[]
    for seed in [2026,3407,42]:
        a=next(r for r in rows if r['seed']==seed and r['variant']=='baseline')
        b=next(r for r in rows if r['seed']==seed and r['variant']=='B')
        pairs.append({'seed':seed,'role':'exploratory' if seed==42 else 'primary_confirmation',
                      'baseline_effect_pp':a['selected_effect_pp'],'B_effect_pp':b['selected_effect_pp'],
                      'B_minus_baseline_pp':b['selected_effect_pp']-a['selected_effect_pp'],
                      'baseline_gain_pp':a['selection_gain_pp'],'B_gain_pp':b['selection_gain_pp']})
    paired=pd.DataFrame(pairs);primary=paired[paired.seed.isin([2026,3407])]
    primary_mean=float(primary.B_minus_baseline_pp.mean())
    differences=primary.B_minus_baseline_pp.to_numpy()
    if np.all(differences>0):interpretation='새 두 시드 모두에서 개선 방향이 관찰됐다.'
    elif np.all(differences<0):interpretation='새 두 시드 모두 하락해, 개선 방향을 재현하지 못했다.'
    elif np.any(differences>0) and np.any(differences<0):interpretation='새 시드에서 개선 방향이 일관되지 않았다.'
    else:interpretation='새 두 시드에서 일관된 양의 개선을 확인하지 못했다(동점 포함).'
    print('주 확인: 새 시드 두 개만 사용합니다. seed42는 후보 선택에 쓴 탐색 결과입니다.')
    display(primary);print('새 두 시드 평균 차이:',primary_mean,'%p;',interpretation)
    summaries=[]
    for variant in ['baseline','B']:
        values=frame[frame.variant.eq(variant)]
        summaries.append({'variant':variant,'runs':3,'effect_mean_pp':float(values.selected_effect_pp.mean()),
                          'effect_sample_std_pp':float(values.selected_effect_pp.std(ddof=1)),
                          'gain_mean_pp':float(values.selection_gain_pp.mean()),'gain_sample_std_pp':float(values.selection_gain_pp.std(ddof=1)),
                          'includes_exploratory_seed42':True})
    secondary=pd.DataFrame(summaries)
    print('보조 요약: seed42를 포함한 3회 평균·표본 표준편차(ddof=1). 독립 확인3회로 부르지 않습니다.')
    display(secondary);display(paired)
    display(frame[['seed','variant','seed_role','best_epoch','stop_epoch','max_epochs_reached','selected_effect_pp','selection_gain_pp',
                   'best_train_bce_logged','best_validation_bce_logged','terminal_train_bce_logged','terminal_validation_bce_logged']])
    display(frame[['seed','variant','time_seconds','time_measurement','sampled_kernel_rss_GiB','rss_measurement']])
    frame.to_csv(ROOT/'all_runs_scorecard.csv',index=False);paired.to_csv(ROOT/'paired_results.csv',index=False);secondary.to_csv(ROOT/'seed_summary.csv',index=False)
    pd.DataFrame([{'seed':seed,'variant':variant,**r} for (seed,variant),h in histories.items() for r in h]).to_csv(ROOT/'epoch_history.csv',index=False)
'''

PLOTS='''if complete:
    import matplotlib.pyplot as plt
    plt.rcParams['svg.hashsalt']='IncrementalValue-MLP-seed-repeat-v1'
    fig,axes=plt.subplots(3,3,figsize=(15,11))
    for row,seed in enumerate([2026,3407,42]):
        for variant,color in [('baseline','tab:blue'),('B','tab:orange')]:
            h=pd.DataFrame(histories[(seed,variant)]);chosen=h.loc[h.uplift_at_30.idxmax()]
            axes[row,0].plot(h.epoch,h.loss,color=color,label=variant+' train')
            axes[row,0].plot(h.epoch,h.val_loss,color=color,linestyle='--',label=variant+' validation')
            axes[row,1].plot(h.epoch,100*h.uplift_at_30,color=color,label=variant+' selected effect')
            axes[row,1].plot(h.epoch,100*h.whole_population_uplift,color=color,linestyle='--',label=variant+' whole effect')
            axes[row,1].plot(h.epoch,100*h.selection_gain,color=color,linestyle=':',label=variant+' selection gain')
            axes[row,1].scatter(chosen.epoch,100*chosen.uplift_at_30,color=color,marker='*',s=90)
            axes[row,2].plot(h.epoch,h.epoch_wall_seconds,color=color,label=variant)
        role='EXPLORATORY / reused' if seed==42 else 'NEW CONFIRMATION'
        axes[row,0].set(title=f'Seed {seed}: {role}',ylabel='Logged BCE',xlabel='epoch')
        axes[row,1].set(title='Selected effect; stars = saved best',ylabel='percentage points',xlabel='epoch')
        axes[row,2].set(title='Epoch wall including validation / checkpoint',ylabel='seconds',xlabel='epoch')
        for ax in axes[row]:ax.legend(fontsize=7);ax.grid(alpha=.2)
    fig.suptitle('MLP additional-seed repeat check, not second tuning | train Dropout active for B only',fontsize=12)
    fig.tight_layout();fig.savefig(ROOT/'seed_repeat_learning_curves.png',dpi=145)
    fig.savefig(ROOT/'seed_repeat_learning_curves.svg',metadata={'Date':None,'Creator':'IncrementalValue repeat-check notebook'})
    plt.show();plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(12,4.5))
    x=np.arange(2);width=.34
    axes[0].bar(x-width/2,primary.baseline_effect_pp,width,label='baseline')
    axes[0].bar(x+width/2,primary.B_effect_pp,width,label='B')
    axes[0].set(xticks=x,xticklabels=[str(s) for s in primary.seed],ylabel='percentage points',title='PRIMARY: new seeds only');axes[0].legend()
    colors=['tab:green' if v>0 else ('tab:red' if v<0 else 'gray') for v in primary.B_minus_baseline_pp]
    axes[1].bar(x,primary.B_minus_baseline_pp,color=colors)
    axes[1].axhline(0,color='black',linewidth=.8);axes[1].axhline(primary_mean,color='tab:purple',linestyle='--',label='new-seed mean difference')
    axes[1].set(xticks=x,xticklabels=[str(s) for s in primary.seed],ylabel='percentage points',title='B minus baseline; no best-seed selection');axes[1].legend(fontsize=8)
    fig.tight_layout();fig.savefig(ROOT/'paired_seed_differences.png',dpi=160)
    fig.savefig(ROOT/'paired_seed_differences.svg',metadata={'Date':None,'Creator':'IncrementalValue repeat-check notebook'})
    plt.show();plt.close(fig)
    print('학습곡선/짝지은 차이 PNG·SVG 저장. 추가 학습·추론·고객별 평가 없음.')
'''

SAVE=r'''if complete:
    from datetime import datetime,timezone
    end=datetime.now(timezone.utc);start=datetime.fromisoformat(CFG['task_start_utc'])
    prerequisite_audit_logs=[read(p) for p in sorted((ROOT/'logs').glob('00_seed42_reuse_check_attempt_*_execution.json'))]
    prerequisite_audit_counts={'attempts':len(prerequisite_audit_logs),'failed':sum(a['status']!='passed' for a in prerequisite_audit_logs),'training_attempts':0}
    result={'status':'complete_mlp_additional_seed_repeat_check','experiment_name':'MLP 추가 시드 반복 확인',
            'source_commit_read':CFG['source_commit'],'new_seeds':[2026,3407],'exploratory_reused_seed':42,
            'new_valid_completions':4,'actual_attempts_recorded':len(attempts),'attempts':attempts,
            'actual_training_attempts_recorded':len(attempts),'prerequisite_seed42_reuse_audit_counts':prerequisite_audit_counts,
            'reused_results':2,'second_tuning_run':False,'gru_repeat_run':False,'ml_comparison_run':False,'ensemble_run':False,
            'extra_seed_runs':[],'train_customers':120023,'validation_customers':40008,'selected_customers':12002,'final_test_customers':0,
            'batch_size':64,'max_epochs':50,'patience':5,'min_delta':0,'learning_rate':.001,'encoder_units':64,
            'protocol_sha256':protocol['sha256'],'input_sha256':{k:v['sha256'] for k,v in lock['files'].items()},
            'seed42_reuse_check_sha256':sha(ROOT/'seed42_reuse_check.json'),
            'rows':rows,'paired_results':pairs,'primary_new_seed_mean_difference_pp':primary_mean,'primary_interpretation':interpretation,
            'secondary_three_seed_summary':summaries,'order_pair_checks':order_checks,'evidence':evidence,'versions':versions,
            'task_start_utc':start.isoformat(),'results_completed_utc':end.isoformat(),'elapsed_seconds_to_results':(end-start).total_seconds(),
            'new_fit_seconds_sum':sum(r['fit_seconds_this_task'] for r in rows),
            'valid_new_notebook_wall_seconds_sum':sum(r['notebook_wall_seconds_this_task'] or 0 for r in rows),
            'notes':['Seed42 selected the candidate and is exploratory, not an independent confirmation.',
                     'B training BCE includes active Dropout and evolving weights; validation BCE uses training=False.',
                     'BCE is read from history; no full-training-data reevaluation.',
                     'Same validation customers; this checks initialization/training order variability, not new-customer generalization.',
                     'No MLP overall-seven-model winner, no GRU A elimination, no second tuning or final test.',
                     'Time includes concurrent resource load; sampled kernel RSS is not instantaneous peak or GPU memory.']}
    (ROOT/'seed_repeat_results.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    def table(headers,data):return ['|'+'|'.join(headers)+'|','|'+'|'.join('---' for _ in headers)+'|',*['|'+'|'.join(str(x) for x in row)+'|' for row in data]]
    lines=['# MLP 추가 시드 반복 확인','',
           '이번 작업은 두 번째 튜닝이 아니다. 첫Dense64를 고정하고 공통Dense32 뒤·출력분기 직전 Dropout 없음/0.2 한 곳만 비교했다.',
           'Adam0.001·batch64·최대50epochs·patience5·min_delta0, 전체 검증40,008명에서 기존 동점 규칙으로 정확히12,002명을 전역 선정했다.',
           'seed42 두 결과는 후보 선택에 사용한 탐색 결과로 감사 재사용했고 새학습은2026/3407×기준형/B 네 유효 조합이다.','',
           '## 주 확인: 새 두 시드','']
    lines+=table(['시드','기준형 효과(%p)','B 효과(%p)','B−기준형(%p)'],[[p['seed'],f"{p['baseline_effect_pp']:.4f}",f"{p['B_effect_pp']:.4f}",f"{p['B_minus_baseline_pp']:+.4f}"] for p in pairs if p['seed']!=42])
    lines+=['',f'새 두 시드 평균 차이: **{primary_mean:+.4f}%p**. {interpretation}',
            '반올림 전 효과로 차이를 계산했고 가장 좋은 시드만 골라 대표 성과로 쓰지 않았다.','',
            '## 보조 요약: 탐색 seed42 포함3회','']
    lines+=table(['구성','효과 평균(%p)','효과 표본std(ddof=1)','선정 이득 평균(%p)','선정 이득 표본std'],[[s['variant'],f"{s['effect_mean_pp']:.4f}",f"{s['effect_sample_std_pp']:.4f}",f"{s['gain_mean_pp']:.4f}",f"{s['gain_sample_std_pp']:.4f}"] for s in summaries])
    lines+=['','seed42는 탐색 결과이며 독립적인 확인3회라고 해석하지 않는다. 새 두 시드와3회 전체 요약을 분리한다.','',
            '## 구성별 기록','']
    lines+=table(['seed','구성','구분','선정군 효과(%p)','전체 고객 효과(%p)','선정 이득(%p)','최고/종료epoch','50상한'],[[r['seed'],r['variant'],r['seed_role'],f"{r['selected_effect_pp']:.4f}",f"{r['whole_effect_pp']:.4f}",f"{r['selection_gain_pp']:.4f}",f"{r['best_epoch']}/{r['stop_epoch']}",r['max_epochs_reached']] for r in rows])
    lines+=['','## 기록된 BCE','']
    lines+=table(['seed','구성','선택epoch 학습/검증BCE','종료epoch 학습/검증BCE','선택epoch 당시수동valBCE','종료epoch 당시수동valBCE'],[[r['seed'],r['variant'],f"{r['best_train_bce_logged']:.6f} / {r['best_validation_bce_logged']:.6f}",f"{r['terminal_train_bce_logged']:.6f} / {r['terminal_validation_bce_logged']:.6f}",f"{r['best_validation_bce_manual_recorded']:.6f}",f"{r['terminal_validation_bce_manual_recorded']:.6f}"] for r in rows])
    lines+=['','B 학습BCE는 Dropout이 활성화된 학습 과정의 기록이며 검증BCE는 Dropout이 비활성화된 경로다. loss/val_loss와 당시 callback의 manual_val_bce를 구분했다. 보고서 작성을 위한 추가 학습·예측·전체 학습자료 손실 재평가는 없다.','',
            '## 비용과 실제 시도','']
    lines+=table(['seed','구성','시간분','시간범위','RSS GiB','메모리범위'],[[r['seed'],r['variant'],f"{r['time_seconds']/60:.3f}",r['time_measurement'],f"{r['sampled_kernel_rss_GiB']:.3f}",r['rss_measurement']] for r in rows])
    lines+=['','신규 실행의 커널 준비·구조검사·학습·곡선·저장·별도프로세스 재로딩까지 포함한 시간은 다음과 같다. fit 시간과 구분하며 병렬 부하가 포함된다.','']
    lines+=table(['seed','구성','유효 노트북 벽시계분','별도 재로딩 셀분'],[[r['seed'],r['variant'],f"{r['notebook_wall_seconds_this_task']/60:.3f}",f"{r['fresh_reload_cell_seconds_this_task']/60:.3f}"] for r in rows if r['seed']!=42])
    lines+=['',f'신규 학습 실제 시도{len(attempts)}건·유효 완료4건·seed42 재사용2건이다. 실패·제외가 있으면 attempts와원래로그에 보존한다. 정상 완료 저점수는 재시도 이유가 아니다.',
            f'seed42 재사용 사전감사는{prerequisite_audit_counts["attempts"]}번 시도했고 그중 실패{prerequisite_audit_counts["failed"]}건이다. 이는 파일검사 오류/수정 기록이며 학습시도에는 포함하지 않는다. 실패 원인과 수정은 원래 로그·실행 노트북에 보존했다.',
            f'결과 집계까지 실제 경과{result["elapsed_seconds_to_results"]/60:.2f}분, 신규fit 합계{result["new_fit_seconds_sum"]/60:.2f}분이다. 병렬 시간이 겹치므로 서로 다르다. RSS는0.2초 샘플링이며 순간peak/GPU 메모리가 아니다.',
            f'유효 신규 노트북 벽시계 합계는{result["valid_new_notebook_wall_seconds_sum"]/60:.2f}분이다. 이 합계도 병렬시간을 중복 포함한다. 별도 재로딩 셀시간은 학습 fit시간에 포함되지 않는다. 감사 실패·결과 집계/검사 노트북 비용은 execution_cost_ledger.json에서 별도로 확인한다.',
            '', '## 같은 시드의 학습 순서','']
    lines+=table(['시드','공통 확인epoch수','기준형 전체epoch','B 전체epoch','판정'],[[x['seed'],x['common_epochs'],x['baseline_epochs'],x['B_epochs'],x['status']] for x in order_checks])
    lines+=['','실제 epoch 시작 시점에 캡처한 인덱스/고객 순서 SHA를 공통epoch마다 비교했다. 순서를 맞추려고 로더·초기화 규칙을 바꾸지 않았다. 자세한 해시는 order_pair_checks.json에 있다.',
            '', '## 그림','', '![새 시드 짝지은 효과](paired_seed_differences.svg)','', '![학습곡선](seed_repeat_learning_curves.svg)',
            '', '## 해석과 범위','',
            '이 비교는 초기화·학습 순서와 Dropout 난수에 대한 반복 확인이다. 같은 검증 고객을 사용하므로 새로운 고객에서의 일반화 검증이 아니다. 3회 표준편차가 고객 표본 불확실성이나 통계적 유의성을 증명하지 않는다.',
            'MLP의7개 모델 대비 우승이나 GRU A의 탈락으로 표현하지 않는다. 추가 시드·GRU 반복·두 번째 튜닝·ML 비교·앙상블·최종 테스트는 실행하지 않았다.',
            '', '## 파일과 로컬 보존','',f'읽은 원격 커밋: `{CFG["source_commit"]}`.',
            f'- 실행루트: `{ROOT}`',f'- 입력: `{INPUTS}`',
            '- 상세성적표 all_runs_scorecard.csv, 새/탐색 시드별차이 paired_results.csv, 보조요약 seed_summary.csv, 전체JSON seed_repeat_results.json, 순서근거 order_pair_checks.json.',
            '- notebooks/는 미실행 원문, executed/는 실제 셀 출력, logs/는 실제 명령·환경·셀 시간이다. 원본 고객·입력 배열·모델·고객별 예측은 로컬에만 보관한다.']
    for key,item in evidence.items():lines.append(f'- {key}: `{item["source_folder"]}` (모델best.keras·history·summary·validation_predictions.npz·재로딩 근거)')
    (ROOT/'RESULTS.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print('MLP 추가 시드 반복 확인 완료: 새4/4·기준seed42 재사용2. 추가 실행을 멈춥니다.')
else:print('미완료 결과만 기록했습니다. 최종 성적표·개선 판정을 만들지 않았습니다.')
'''

def md(s):return nf.v4.new_markdown_cell(s)
def code(s):return nf.v4.new_code_cell(s)
def save(name,cells):
    nb=nf.v4.new_notebook(cells=cells,metadata={'kernelspec':{'name':'incrementalvalue-comparison','display_name':'Incremental Value comparison','language':'python'},'language_info':{'name':'python','version':'3.12.6'}})
    for c in nb.cells:
        if c.cell_type=='code':ast.parse(c.source)
    nf.validate(nb);nf.write(nb,ROOT/'notebooks'/name)

save('90_results.ipynb',[
md('# 90. MLP 추가 시드 반복 확인\n새 학습·모델 추론·전체 학습자료 손실 재평가 없이 완료 기록만 집계합니다. 두 번째 튜닝으로 기록하지 않습니다. 주 확인은 새2026·3407의 짝지은 비교, 보조 요약은 탐색seed42 포함3회입니다.'),code(BOOT),
md('## 기록을 읽는 보조 함수\n최초patience5 종료와 엄격한 최고점·앞선 동점을 재현합니다. 코드셀에서 모든 집계 원문을 읽을 수 있습니다.'),code(HELPERS),
md('## 유효 실행 수집\n네 조합 각각 유효 완료1건만 허용합니다. 오류/제외 시도와 유효 완료 수를 분리합니다. 정상 저점수를 이유로 재시도하거나 가장 좋은 실행만 고르지 않습니다.'),code(COLLECT),
md('## 같은 시드의 실제 학습 고객 순서\n두 구성에 공통으로 존재하는 epoch 범위만 비교합니다. 실제시작시점 순서해시가 같아야 PASS이며, 로더나난수규칙을수정해맞추지않습니다.'),code(ORDERS),
md('## 주 확인과 보조 요약\n효과·차이는 %p이며 차이는 반올림 전 값으로 계산합니다. std는표본표준편차ddof=1입니다. seed42는탐색 결과로명시합니다.'),code(PAIRS),
md('## 학습곡선과 짝지은 변화\n위두행은 새확인시드, 마지막행은 탐색seed42재사용입니다. 별이선정효과최고epoch입니다. B의학습BCE는Dropout활성화값이며검증은비활성값입니다. PNG와UTF-8 SVG를함께로컬저장합니다.'),code(PLOTS),
md('## 저장·해석·종료\n실제시도/유효완료·BCE기록출처·비용측정범위·고객순서근거·로컬모델/예측경로를보존합니다. 결과좋고나쁨과관계없이네조합유효완료뒤멈춥니다.'),code(SAVE)])

AUDIT_BOOT=BOOT+'''\nimport ast,io,re,zipfile
import nbformat as nf
import h5py
from metrics import evaluate
RESULT=read(ROOT/'seed_repeat_results.json')
assert RESULT['status']=='complete_mlp_additional_seed_repeat_check'
assert RESULT['new_valid_completions']==4 and RESULT['reused_results']==2
assert RESULT['new_seeds']==[2026,3407] and RESULT['exploratory_reused_seed']==42
assert RESULT['second_tuning_run'] is False and RESULT['gru_repeat_run'] is False
assert RESULT['ml_comparison_run'] is False and RESULT['ensemble_run'] is False and not RESULT['extra_seed_runs']
assert RESULT['protocol_sha256']==protocol['sha256']
assert RESULT['source_commit_read']==CFG['source_commit']
assert RESULT['seed42_reuse_check_sha256']==sha(ROOT/'seed42_reuse_check.json')
assert len(RESULT['rows'])==6
with np.load(INPUTS/'customers.npz',allow_pickle=False) as d:
    ids=d['client_id'];is_train=d['is_train'];treatment=d['treatment'];target=d['target']
train_indices=np.flatnonzero(is_train);validation_indices=np.flatnonzero(~is_train)
assert len(ids)==160031 and len(train_indices)==120023 and len(validation_indices)==40008
assert len(np.unique(ids))==len(ids)
assert sha(ROOT/'support/runtime.py')=='a1a544f9501bbe7b76aa5f705f54d2be7e7f68d14953861c02557bb354a49335'
print('PASS: 기존 입력·수정된 로더·고정조건 재사용; 새4건+탐색seed42 재사용2건')
print('검사만 수행하며 TensorFlow·모델 추론·시퀀스 배열·최종 테스트는 열지 않습니다.')
'''

AUDIT_HISTORY='''history_checks=[];run_objects={};source_checks=[];attempt_records=[]
for seed in [2026,3407]:
    for variant in ['baseline','B']:
        key=f'{seed}/{variant}';ev=RESULT['evidence'][key];folder=Path(ev['source_folder'])
        source=Path(ev['source_notebook']);log=read(ev['execution_log'])
        summary=read(folder/'summary.json');history=read(folder/'history.json');fresh=read(folder/'fresh_reload_verification.json')
        run_objects[(seed,variant)]=(folder,summary,history,fresh,ev,log)
        assert log['status']=='passed' and log['source_sha256']==log['source_sha256_at_end']==sha(source)
        source_nb=nf.read(source,4);done_nb=nf.read(log['executed_notebook'],4)
        nf.validate(source_nb);nf.validate(done_nb)
        source_code=[c for c in source_nb.cells if c.cell_type=='code']
        done_code=[c for c in done_nb.cells if c.cell_type=='code']
        assert len(source_code)==len(done_code)==14
        assert len(log['cells'])==14 and [x['execution_count'] for x in log['cells']]==list(range(1,15))
        assert [c.execution_count for c in done_code]==list(range(1,15))
        assert all(not x['error'] for x in log['cells'])
        assert all(not any(o.output_type=='error' for o in c.outputs) for c in done_code)
        assert all(a.source==b.source for a,b in zip(source_nb.cells,done_nb.cells))
        for c in source_code:ast.parse(c.source)
        assert summary['initial_optimizer_iterations']==0 and summary['warm_started'] is False
        assert summary['model']=='mlp' and summary['mode']=='seed_repeat' and summary['seed']==seed and summary['variant']==variant
        assert summary['is_second_tuning'] is False and summary['encoder_units']==64
        assert summary['shared_dropout']==(.2 if variant=='B' else 0.) and summary['parameters']==9058
        assert summary['batch_size']==64 and summary['max_epochs']==50 and summary['patience']==5
        assert summary['learning_rate']==.001 and summary['min_delta']==0
        assert summary['train_customers']==120023 and summary['validation_customers']==40008 and summary['final_test_customers']==0
        assert summary['protocol_sha256']==read(folder/'protocol.json')['sha256']==protocol['sha256']
        assert summary['source_commit']==CFG['source_commit']
        assert all(x['observed_gradient_nonzero'] and x['opposite_direct_gradient_zero'] for x in summary['factual_branch_checks'])
        assert {x['condition'] for x in summary['factual_branch_checks']}=={0,1}
        assert summary['memory']['sample_interval_seconds']==.2 and summary['memory']['sampled_max_kernel_rss_bytes']>0
        assert summary['fit_seconds']>0 and summary['epochs_run']==summary['stop_epoch']==len(history)
        stop,best=first_p5(history)
        assert best==summary['best_epoch']
        assert (stop==len(history) and summary['stop_reason']=='patience') or (stop is None and len(history)==50 and summary['stop_reason']=='max_epochs')
        chosen=history[best-1];last=history[-1]
        assert summary['best_validation']==chosen
        row=next(r for r in RESULT['rows'] if r['seed']==seed and r['variant']==variant)
        for row_key,record,record_key in [('best_train_bce_logged',chosen,'loss'),('best_validation_bce_logged',chosen,'val_loss'),
                                         ('terminal_train_bce_logged',last,'loss'),('terminal_validation_bce_logged',last,'val_loss'),
                                         ('best_validation_bce_manual_recorded',chosen,'manual_val_bce'),('terminal_validation_bce_manual_recorded',last,'manual_val_bce')]:
            assert row[row_key]==record[record_key]
        assert row['time_seconds']==summary['fit_seconds']
        assert row['sampled_kernel_rss_GiB']==summary['memory']['sampled_max_kernel_rss_bytes']/1024**3
        assert all(np.isclose(h['manual_val_bce'],h['val_loss'],atol=1e-5,rtol=0) for h in history)
        history_checks.append({'seed':seed,'variant':variant,'epochs':len(history),'best_epoch':best,'first_patience5_stop':stop,
                               'max_epochs_reached':len(history)==50,'logged_bce_source':'history.json; no extra training evaluation','status':'passed'})
        source_checks.append({'seed':seed,'variant':variant,'actual_code_cells':14,'source_notebook':str(source),
                              'executed_notebook':log['executed_notebook'],'source_sha256':sha(source),'status':'passed'})
        for log_path in sorted((ROOT/'logs').glob(source.stem+'_attempt_*_execution.json')):
            a=read(log_path);attempt=log_path.stem.split('_attempt_')[1].split('_execution')[0]
            attempt_records.append({'seed':seed,'variant':variant,'attempt':attempt,'status':a['status'],
                                    'failure':a.get('failure'),'wall_seconds':a['wall_seconds'],'log':str(log_path),
                                    'executed_notebook':a['executed_notebook']})
assert len([x for x in attempt_records if x['status']=='passed'])==4
assert len(attempt_records)==RESULT['actual_attempts_recorded']
assert len({(x['seed'],x['variant']) for x in attempt_records if x['status']=='passed'})==4
for a in attempt_records:
    assert Path(a['log']).is_file() and Path(a['executed_notebook']).is_file()
    if a['status']!='passed':assert a['failure']
print('PASS: 새4건 각각 새 커널14개 셀 실제 실행·최초patience5·기록BCE·실패 시도 보존')
display(pd.DataFrame(history_checks));display(pd.DataFrame(attempt_records))
'''

AUDIT_ORDER='''order_checks=[]
for seed in [2026,3407]:
    left=run_objects[(seed,'baseline')][2];right=run_objects[(seed,'B')][2]
    for variant,history in [('baseline',left),('B',right)]:
        for h in history:
            epoch_index=h['epoch']-1;assert h['train_order_epoch_index']==epoch_index and h['train_order_matches_original_rule'] is True
            expected=train_indices.copy();np.random.default_rng(seed+epoch_index).shuffle(expected)
            assert h['train_order_sha256']==hashlib.sha256(expected.tobytes()).hexdigest()
            assert h['train_customer_order_sha256']==hashlib.sha256(ids[expected].tobytes()).hexdigest()
    common=min(len(left),len(right))
    for a,b in zip(left[:common],right[:common]):
        assert a['train_order_sha256']==b['train_order_sha256'] and a['train_customer_order_sha256']==b['train_customer_order_sha256']
    s0=run_objects[(seed,'baseline')][1];sB=run_objects[(seed,'B')][1]
    assert s0['initial_weights_sha256']==sB['initial_weights_sha256']
    order_checks.append({'seed':seed,'common_epochs':common,'all_existing_epochs_match_original_seed_plus_epoch_shuffle':True,
                         'same_seed_pair_common_order_matches':True,'same_seed_pair_initial_weights_match':True,'loader_modified_to_force_match':False,'status':'passed'})
initial_hashes={seed:run_objects[(seed,'baseline')][1]['initial_weights_sha256'] for seed in [2026,3407]}
initial_hashes[42]=read(reuse['models']['B']['source_summary'])['initial_weights_sha256']
assert len(set(initial_hashes.values()))==3
assert read(ROOT/'order_pair_checks.json')['status']=='passed'
print('PASS: 실제 순서 SHA를 기존 seed+epoch 규칙으로 독립 재생; 같은 시드 두 구성의 공통epoch 순서 일치')
display(pd.DataFrame(order_checks))
'''

AUDIT_MODEL='''def input_names(value):
    if isinstance(value,dict):
        if value.get('class_name')=='__keras_tensor__':return [value['config']['keras_history'][0]]
        return [v for item in value.values() for v in input_names(item)]
    if isinstance(value,list):return [v for item in value for v in input_names(item)]
    return []

structure_checks=[]
for (seed,variant),(folder,summary,history,fresh,ev,log) in run_objects.items():
    with zipfile.ZipFile(folder/'best.keras') as z:
        c=json.loads(z.read('config.json'));layers=c['config']['layers'];by_name={x['name']:x for x in layers}
        assert {x['name'] for x in layers if x['class_name']=='InputLayer'}=={'customer'}
        assert by_name['customer']['config']['batch_shape']==[None,91]
        assert {x['name']:x['config']['units'] for x in layers if x['class_name']=='Dense'}=={
            'aggregate_mlp':64,'shared_representation':32,'p0_hidden':16,'p1_hidden':16,'p0':1,'p1':1}
        drops=[x for x in layers if x['class_name']=='Dropout']
        assert len(drops)==int(variant=='B')
        branch_parent='shared_representation'
        if variant=='B':
            drop=drops[0];assert drop['name']=='shared_dropout' and drop['config']['rate']==.2 and drop['config']['seed']==seed
            assert input_names(drop['inbound_nodes'])==['shared_representation'];branch_parent='shared_dropout'
        assert input_names(by_name['shared_representation']['inbound_nodes'])==['aggregate_mlp']
        assert all(input_names(by_name[p+'_hidden']['inbound_nodes'])==[branch_parent] for p in ['p0','p1'])
        assert all(input_names(by_name[p]['inbound_nodes'])==[p+'_hidden'] for p in ['p0','p1'])
        assert all(by_name[p]['config']['activation']=='sigmoid' for p in ['p0','p1'])
        assert c['compile_config']['optimizer']['class_name']=='Adam'
        assert np.isclose(c['compile_config']['optimizer']['config']['learning_rate'],.001,atol=1e-10)
        assert 'factual_bce' in str(c['compile_config']['loss'])
        with h5py.File(io.BytesIO(z.read('model.weights.h5')),'r') as h:
            step=int(h['optimizer/vars/0'][()])
        assert step==int(np.ceil(120023/64))*summary['best_epoch']
    assert fresh['status']=='passed' and fresh['model']=='mlp' and fresh['training'] is False
    assert fresh['manual_metric_check']=='passed' and fresh['selected']==12002 and fresh['max_abs_prediction_error']<=1e-6
    assert summary['reload_max_abs_error']<=1e-6
    with np.load(folder/'validation_predictions.npz',allow_pickle=False) as p:
        assert p['p0'].shape==p['p1'].shape==(40008,)
        np.testing.assert_array_equal(p['client_id'],ids[validation_indices]);np.testing.assert_array_equal(p['target'],target[validation_indices])
        np.testing.assert_array_equal(p['treatment'],treatment[validation_indices])
        assert np.isfinite(p['p0']).all() and np.isfinite(p['p1']).all()
        assert all((p[name]>=0).all() and (p[name]<=1).all() for name in ['p0','p1'])
        metrics=evaluate(p['client_id'],p['treatment'],p['target'],p['p1']-p['p0'])
    assert metrics['selected']==12002
    for name in ['uplift_at_30','whole_population_uplift','selection_gain']:
        assert metrics[name]==fresh[name]==summary['best_validation'][name]
    structure_checks.append({'seed':seed,'variant':variant,'first_dense_units':64,'shared_units':32,'branch_units':16,
                             'shared_dropout':.2 if variant=='B' else 0.,'checkpoint_optimizer_step':step,
                             'best_epoch':summary['best_epoch'],'fresh_process_reload_max_abs_error':fresh['max_abs_prediction_error'],
                             'validation_customers':40008,'globally_selected':12002,'metric_recomputed_from_saved_validation_predictions':True,'status':'passed'})
print('PASS: 한 곳의 Dropout 차이·관측조건 손실·최고epoch 체크포인트·별도 프로세스 재로딩·전체 검증 전역선정')
display(pd.DataFrame(structure_checks))
'''

AUDIT_RESULTS='''scorecard=pd.read_csv(ROOT/'all_runs_scorecard.csv');paired=pd.read_csv(ROOT/'paired_results.csv');secondary=pd.read_csv(ROOT/'seed_summary.csv')
assert len(scorecard)==6 and len(paired)==3 and len(secondary)==2
for seed in [2026,3407,42]:
    a=next(r for r in RESULT['rows'] if r['seed']==seed and r['variant']=='baseline')
    b=next(r for r in RESULT['rows'] if r['seed']==seed and r['variant']=='B')
    p=next(r for r in RESULT['paired_results'] if r['seed']==seed)
    assert p['B_minus_baseline_pp']==b['selected_effect_pp']-a['selected_effect_pp']
    assert np.isclose(paired.loc[paired.seed.eq(seed),'B_minus_baseline_pp'].item(),p['B_minus_baseline_pp'],atol=1e-12,rtol=0)
    assert p['role']==('exploratory' if seed==42 else 'primary_confirmation')
new=[p['B_minus_baseline_pp'] for p in RESULT['paired_results'] if p['seed'] in [2026,3407]]
assert RESULT['primary_new_seed_mean_difference_pp']==float(np.mean(new))
for variant in ['baseline','B']:
    effect=[r['selected_effect_pp'] for r in RESULT['rows'] if r['variant']==variant]
    gain=[r['selection_gain_pp'] for r in RESULT['rows'] if r['variant']==variant]
    s=next(x for x in RESULT['secondary_three_seed_summary'] if x['variant']==variant)
    assert np.isclose(s['effect_mean_pp'],np.mean(effect),atol=1e-12,rtol=0)
    assert np.isclose(s['effect_sample_std_pp'],np.std(effect,ddof=1),atol=1e-12,rtol=0)
    assert np.isclose(s['gain_mean_pp'],np.mean(gain),atol=1e-12,rtol=0)
    assert np.isclose(s['gain_sample_std_pp'],np.std(gain,ddof=1),atol=1e-12,rtol=0)
    assert s['includes_exploratory_seed42'] is True
for variant in ['baseline','B']:
    r=next(x for x in RESULT['rows'] if x['seed']==42 and x['variant']==variant);a=reuse['models'][variant]
    assert (r['best_epoch'],r['stop_epoch'])==(a['best_epoch'],a['stop_epoch'])
    assert r['time_seconds']==a['time_seconds'] and r['sampled_kernel_rss_GiB']==a['memory_bytes']/1024**3
    assert r['best_train_bce_logged']==a['best_train_bce_from_history']
    assert r['best_validation_bce_logged']==a['best_validation_bce_from_history']
    assert r['terminal_train_bce_logged']==a['last_train_bce_from_history']
    assert r['terminal_validation_bce_logged']==a['last_validation_bce_from_history']
assert RESULT['new_fit_seconds_sum']==sum(x[1]['fit_seconds'] for x in run_objects.values())
for name in ['RESULTS.md','seed_repeat_learning_curves.svg','paired_seed_differences.svg','seed_repeat_learning_curves.png','paired_seed_differences.png']:
    assert (ROOT/name).is_file() and (ROOT/name).stat().st_size>0
print('PASS: 반올림 전 짝지은 차이·새2시드 평균·탐색42 포함3회 평균/표본std·BCE/비용 출처 분리')
'''

AUDIT_PRIVACY='''privacy_checks=[]
customer_tokens=set(map(str,ids))
def output_text(nb):
    texts=[]
    for cell in nb.cells:
        if cell.cell_type!='code':continue
        for out in cell.outputs:
            if out.output_type=='stream':texts.append(out.get('text',''))
            elif out.output_type in ['display_data','execute_result']:
                for mime,value in out.get('data',{}).items():
                    if mime in ['text/plain','text/html','application/json']:texts.append(value if isinstance(value,str) else json.dumps(value))
            elif out.output_type=='error':texts.extend(out.get('traceback',[]))
    return '\\n'.join(texts)
for path in sorted((ROOT/'executed').glob('*.ipynb')):
    nb=nf.read(path,4);text=output_text(nb)
    possible=set(re.findall(r'(?<![A-Za-z0-9])[A-Za-z0-9]{10}(?![A-Za-z0-9])',text))
    assert not possible.intersection(customer_tokens),path.name+' contains a customer identifier'
    assert not re.search(r'array\\(\\[\\[|client_id\\s+p0\\s+p1',text),path.name+' may contain row/array output'
    privacy_checks.append({'executed_notebook':str(path),'exact_customer_identifier_matches':0,'raw_array_or_customer_row_pattern_matches':0,'status':'passed'})
    for cell in nb.cells:
        if cell.cell_type=='code':assert 'np.set_printoptions(threshold=np.inf)' not in cell.source
print('PASS: 완료/실패 노트북의 텍스트 출력에서 실제 고객ID 및 원본행/대용량배열 패턴 없음')
print('고객·입력·모델 바이너리·고객별 예측은 로컬 보존. 공유 후보는 노트북·코드·설정·SVG·집계·검사뿐입니다.')
'''

AUDIT_SAVE='''audit_logs=[read(p) for p in sorted((ROOT/'logs').glob('00_seed42_reuse_check_attempt_*_execution.json'))]
audit_attempts=[{'attempt':Path(a['executed_notebook']).stem,'status':a['status'],'failure':a.get('failure'),
                'wall_seconds':a['wall_seconds'],'is_training_attempt':False} for a in audit_logs]
checks={'status':'passed','task':'MLP 추가 시드 반복 확인','is_second_tuning':False,
    'source_commit_read':CFG['source_commit'],'new_valid_completed':4,'new_training_attempts_recorded':len(attempt_records),
    'reused_exploratory_seed42_results':2,'train_customers':120023,'validation_customers':40008,'selected_customers':12002,'final_test_customers':0,
    'protocol_sha256':protocol['sha256'],'input_sha256':{k:v['sha256'] for k,v in lock['files'].items()},
    'history_checks':history_checks,'source_execution_checks':source_checks,'attempt_records':attempt_records,
    'seed42_reuse_prerequisite_audit_attempts':audit_attempts,'seed42_reuse_audit_failures_are_not_training_attempts':True,
    'new_seed_initial_weight_hashes_and_exploratory42':initial_hashes,
    'training_order_checks':order_checks,'structure_reload_and_evaluation_checks':structure_checks,'output_privacy_checks':privacy_checks,
    'no_tensorflow_imported':'tensorflow' not in sys.modules,'no_training_or_prediction_in_this_notebook':True,
    'no_mlp_sequence_padding_or_raw_source_audit_added':True,'no_extra_training_for_bce':True,
    'logged_bce_read_from_history':True,'B_training_bce_has_dropout_active':True,'validation_and_reload_training':False,
    'primary_new_seeds':[2026,3407],'secondary_seeds_include_exploratory42':[42,2026,3407],
    'standard_deviation_ddof':1,'same_validation_customers_not_new_customer_generalization':True,
    'additional_seed_or_gru_tuning_ml_ensemble_test_started':False,
    'result_files_sha256':{name:sha(ROOT/name) for name in ['RESULTS.md','seed_repeat_results.json','all_runs_scorecard.csv','paired_results.csv','seed_summary.csv','epoch_history.csv','order_pair_checks.json','seed_repeat_learning_curves.svg','paired_seed_differences.svg']}}
assert checks['no_tensorflow_imported']
(ROOT/'completion_checks.json').write_text(json.dumps(checks,ensure_ascii=False,indent=2),encoding='utf-8')
print('완료 검사 PASS: 새4건 유효 완료·탐색42 재사용2건. 추가 학습을 시작하지 않습니다.')
display(pd.DataFrame([{'item':'new valid fits','value':4},{'item':'recorded training attempts','value':len(attempt_records)},
                      {'item':'reused exploratory seed42','value':2},{'item':'test customers','value':0}]))
'''

save('95_completion_checks.ipynb',[
md('# 95. MLP 추가 시드 반복 확인 완료 검사\n90번 결과 집계 뒤 실행합니다. 파일만 읽으며 TensorFlow·모델 추론·학습을 실행하지 않습니다. 이전 입력 감사와 별도 프로세스 재로딩 결과를 재사용하고, 원자료 재집계나 MLP 시퀀스 패딩 검사를 추가하지 않습니다.'),
md('## 1. 범위·입력·로더 고정 확인\n확인: 새4건·탐색seed42 재사용2건, 고객 분할120023/40008·최종 테스트0, 입력 SHA와 기존 수정 로더 원문 일치.'),code(AUDIT_BOOT),
md('## 2. 실제 실행·학습 기록\n네 조합마다 새 커널14개 코드셀이 실제 실행됐는지, 최고 저장·최초patience5·BCE 원기록·실패 시도 보존을 확인합니다. 낮은 정상 점수도 유효 완료입니다.'),code(HELPERS),code(AUDIT_HISTORY),
md('## 3. 같은 시드 학습 순서\n실제 epoch 시작에 기록한 인덱스/고객 순서 SHA를 기존 seed+epoch 셔플 규칙으로 재생합니다. 두 구성의 공통epoch 범위를 확인하며 순서를 맞추기 위해 로더를 바꾸지 않습니다. 새 시드는 서로 다른 초기값인지도 확인합니다.'),code(AUDIT_ORDER),
md('## 4. 구조·최고 체크포인트·재로딩·전체 검증\n모델 ZIP의 설정/optimizer step만 읽어 첫Dense64·공통Dense32·분기Dense16과 Dropout 한 곳을 확인합니다. 모델을 불러 추론하지 않습니다. 이미 별도 프로세스에서 training=False로 재로딩한 결과와 저장 검증 예측의 전역 점수를 교차 확인합니다.'),code(AUDIT_MODEL),
md('## 5. 짝지은 차이·BCE·비용·표본 표준편차\n차이는 반올림 전 효과로 계산하고 주 확인은 새 두 시드만 사용합니다. seed42 포함3회 요약은 후보 선택에 쓴 탐색 결과임을 유지합니다. BCE는 기존 history만 읽고 추가 전체 학습자료 재평가를 하지 않습니다.'),code(AUDIT_RESULTS),
md('## 6. 노트북 출력 privacy\n고객별 자료는 로컬에서 비교만 하고 출력하지 않습니다. 실제/실패 노트북 텍스트 출력에서 원본 고객ID와 행/배열 덤프 패턴을 확인합니다. 공유 후보는 별도 allowlist로 검사합니다.'),code(AUDIT_PRIVACY),
md('## 7. 완료 기록과 종료\n모든 검사가 통과해야 completion_checks.json을 저장합니다. 이번 네 조합을 완료하면 점수와 관계없이 멈춥니다. 추가시드·GRU 반복·두 번째 튜닝·ML·앙상블·최종테스트는 다음 승인 전 실행하지 않습니다.'),code(AUDIT_SAVE)])

print('Authored 90_results.ipynb and95_completion_checks.ipynb; not executed')
