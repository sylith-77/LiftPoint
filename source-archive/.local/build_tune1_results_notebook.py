"""Author the visible first-tuning reporting notebook; never execute training."""
from pathlib import Path
import nbformat as nf

root=Path(__file__).resolve().parent/'restart_v1_tune1_20261105'
(root/'notebooks').mkdir(parents=True,exist_ok=True)
def md(s):return nf.v4.new_markdown_cell(s)
def code(s):return nf.v4.new_code_cell(s)

cells=[md('''# 90. GRU·MLP 첫 튜닝 — 네 구성의 성적표와 변경 효과

이 노트북은 **기존 기록만 읽어** 집계합니다. 학습, 새 예측, 전체 학습자료 손실 재평가를 하지 않습니다. 기준은 앞서 감사한 p10 기록의 첫 p5 종료 재생이고, A·B·A+B만 이번 신규 학습입니다.

- A: GRU32→16 또는 MLP 첫 Dense64→32 한 곳만 축소.
- B: 공통 Dense32 뒤·두 분기 직전 Dropout0.2 한 곳만 추가.
- 나머지 입력·seed42·Adam0.001·batch64·최대50·patience5·평가 규칙은 고정.
- 한 시드의 탐색 결과입니다. 상호작용이 양수인 것과 A+B가 기준보다 좋은 것을 따로 판단합니다.'''),
md('''## 1. 환경·경로·고정 설정 확인

확인: train120,023명·validation40,008명·최종 테스트0, seed42·batch64·patience5·max50. 기존 입력 lock과 신규 기준 재사용 사전감사 PASS를 확인합니다. 대규모 원자료를 다시 읽지 않습니다.'''),
code('''from pathlib import Path
import sys,json,hashlib,platform,importlib.metadata
from datetime import datetime,timezone,timedelta
import numpy as np
import pandas as pd
from IPython.display import display
candidates=[Path.cwd(),*Path.cwd().parents]
ROOT=next((p for p in candidates if (p/'comparison_config.json').is_file()),None)
if ROOT is None:
    ROOT=next(p/'.local/restart_v1_tune1_20261105' for p in candidates if (p/'.local/restart_v1_tune1_20261105/comparison_config.json').is_file())
sys.path.insert(0,str(ROOT/'support'))
from protocol import verify_lock,protocol_identity
def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
CFG=read(ROOT/'comparison_config.json')
assert CFG['patience']==5 and CFG['max_epochs']==50 and CFG['batch_size']==64
assert CFG['min_delta']==0 and CFG['learning_rate']==.001
assert CFG.get('seeds',[CFG.get('seed',42)])==[42]
INPUTS=(ROOT/CFG['inputs']).resolve()
BASELINE=ROOT.parent/'restart_v1_seed42_20261105'
FULL=ROOT.parent/'restart_v1_full_20261105'
lock=verify_lock(ROOT,INPUTS);protocol=protocol_identity(ROOT)
manifest=read(INPUTS/'manifest.json')
assert manifest['final_test_included'] is False
assert manifest['train_customers']==120023 and manifest['validation_customers']==40008
baseline_check=read(ROOT/'baseline_reuse_check.json')
assert baseline_check['status']=='passed','기준 불일치가 있으면 집계/추가 실행을 중단하세요.'
old_reuse=read(BASELINE/'reuse/reuse_summary.json')
assert old_reuse['status']=='passed'
baseline_complete=read(BASELINE/'completion_checks.json')
assert baseline_complete['status']=='passed'
assert baseline_complete['input_sha256']=={k:v['sha256'] for k,v in lock['files'].items()}
versions={p:importlib.metadata.version(p) for p in ['numpy','pandas','matplotlib','nbformat']}
print('Python:',platform.python_version(),sys.executable)
print('환경:',versions,'원격 기준 SHA:',CFG['source_commit'])
print('입력:',INPUTS,'학습/검증/최종테스트:',120023,40008,0)
print('프로토콜:',protocol['sha256'],'기준 사전감사:',baseline_check['status'])'''),
md('''## 2. 기준과 신규 실행의 이력 읽기

기준은 MLP의8/3·GRU의10/5(종료/최고)를 재현하는 **p5 첫 종료 구간만** 사용합니다. 기준 시간은 이 구간의 기록상 epoch 누적이며, 메모리는 원래 p10 전체 실행에서 측정한 값입니다.

신규6개는 이번 fit의 실제 시간·RSS입니다. 저장 기준은 전체 검증40,008명에서 정확히12,002명을 선정한 Uplift@30%이며, 최고 동점이면 먼저 나온 epoch입니다. 별도 프로세스 재로딩 PASS가 있어야 유효 결과로 읽습니다.'''),
code('''MODEL_ORDER=['gru','mlp']
VARIANTS=['baseline','A','B','AB']
histories={};summaries={};rows=[];missing=[];evidence={};new_complete=0
def first_p5(records):
    best=-np.inf;selected=None;wait=0
    for r in records:
        if r['uplift_at_30']>best:best=r['uplift_at_30'];selected=r['epoch'];wait=0
        else:wait+=1
        if wait>=5:return r['epoch'],selected
    return None,selected

for name in MODEL_ORDER:
    audit=old_reuse['models'][name]
    assert audit['reused_valid'] is True and audit['effective_patience']==5 and audit['actual_original_patience']==10
    folder=FULL/'runs/observation'/name
    original=read(folder/'summary.json');full_history=read(folder/'history.json')
    stop,best=first_p5(full_history)
    assert (stop,best)==({'gru':(10,5),'mlp':(8,3)}[name])
    assert stop==audit['p5_stop_epoch'] and best==audit['best_epoch']==original['best_epoch']
    for item in ['best.keras','summary.json','history.json','validation_predictions.npz']:
        assert sha(folder/item)==audit['source_files_sha256'][item],name+' baseline artifact changed'
    assert audit['input_sha256']=={k:v['sha256'] for k,v in lock['files'].items()}
    baseline_history=full_history[:stop]
    for variant in VARIANTS:
        reused=variant=='baseline'
        if reused:
            s=original;h=baseline_history;best_epoch=best;stop_epoch=stop
            result_type='audited_p5_first_stop_replay_of_original_p10'
            seconds=sum(r['epoch_wall_seconds'] for r in h)
            time_basis='p5 first-stop prefix: sum of originally recorded epoch wall seconds'
            rss_basis='original p10 entire fit sampled RSS; not p5-prefix peak'
            actual_new_fit=0.
            source_folder=folder
            rcheck=audit['fresh_audit']
            assert rcheck['status']=='passed' and rcheck['score']['selected']==12002
        else:
            source_folder=ROOT/'runs'/'tune1_seed42'/name/variant/'seed_42'
            expected=[source_folder/'summary.json',source_folder/'history.json',source_folder/'fresh_reload_verification.json']
            if not all(p.exists() for p in expected):
                missing.append({'model':name,'variant':variant,'reason':'successful summary/history/fresh reload not complete'})
                continue
            s=read(expected[0]);h=read(expected[1]);rcheck=read(expected[2])
            assert s['model']==name and s['variant']==variant and s['mode']=='tuning1'
            assert s['seed']==42 and s['batch_size']==64 and s['max_epochs']==50 and s['patience']==5
            assert s['min_delta']==0 and s['learning_rate']==.001
            assert s['protocol_sha256']==protocol['sha256']
            assert s['initial_optimizer_iterations']==0 and s['warm_started'] is False
            assert s['train_customers']==120023 and s['validation_customers']==40008 and s['final_test_customers']==0
            assert rcheck['status']=='passed' and rcheck['selected']==12002 and rcheck['max_abs_prediction_error']<=1e-6
            if name=='gru':assert rcheck['padding_error']<=1e-5
            best_epoch=s['best_epoch'];stop_epoch=s['stop_epoch']
            first_stop,chosen=first_p5(h)
            assert chosen==best_epoch and (first_stop==stop_epoch or (first_stop is None and stop_epoch==50))
            assert stop_epoch==len(h)==s['epochs_run']
            result_type='new_seed42_tuning1_fit'
            seconds=s['fit_seconds'];actual_new_fit=seconds
            time_basis='this execution fit wall seconds, including validation and callbacks'
            rss_basis='this execution sampled kernel RSS during fit'
            new_complete+=1
        assert [r['epoch'] for r in h]==list(range(1,stop_epoch+1))
        assert all(r['selected']==12002 for r in h)
        chosen=h[best_epoch-1];last=h[-1]
        assert all(np.isfinite(r[k]) for r in h for k in ['loss','val_loss','manual_val_bce','uplift_at_30','whole_population_uplift','selection_gain','epoch_wall_seconds'])
        assert np.isclose(chosen['uplift_at_30'],s['best_validation']['uplift_at_30'],atol=1e-12)
        assert np.isclose(chosen['selection_gain'],chosen['uplift_at_30']-chosen['whole_population_uplift'],atol=1e-12)
        expected_units=(16 if name=='gru' else 32) if variant in ['A','AB'] else (32 if name=='gru' else 64)
        dropout=.2 if variant in ['B','AB'] else 0.
        if not reused:
            assert s['encoder_units']==expected_units and s['shared_dropout']==dropout
        row={'model':name,'variant':variant,'seed':42,'result_type':result_type,'encoder_units':expected_units,
             'shared_dropout_rate':dropout,'selected_effect_pp':100*chosen['uplift_at_30'],
             'whole_effect_pp':100*chosen['whole_population_uplift'],'selection_gain_pp':100*chosen['selection_gain'],
             'best_epoch':best_epoch,'stop_epoch':stop_epoch,'max_epochs_reached':stop_epoch==50,
             'best_train_bce_logged':chosen['loss'],'best_validation_bce_logged':chosen['val_loss'],
             'terminal_train_bce_logged':last['loss'],'terminal_validation_bce_logged':last['val_loss'],
             'best_validation_bce_manual_during_epoch':chosen['manual_val_bce'],
             'terminal_validation_bce_manual_during_epoch':last['manual_val_bce'],
             'time_seconds':seconds,'time_measurement':time_basis,
             'epoch_recorded_seconds_sum':sum(r['epoch_wall_seconds'] for r in h),
             'fit_seconds_this_task':actual_new_fit,'original_source_fit_seconds':s['fit_seconds'],
             'sampled_kernel_rss_GiB':s['memory']['sampled_max_kernel_rss_bytes']/1024**3,
             'rss_measurement':rss_basis,'parameters':s['parameters'],'source_folder':str(source_folder)}
        rows.append(row);histories[(name,variant)]=h;summaries[(name,variant)]=s
        evidence[name+'/'+variant]={'summary':str(source_folder/'summary.json'),'history':str(source_folder/'history.json'),
                                  'saved_model_local':str(source_folder/'best.keras'),
                                  'predictions_local':str(source_folder/'validation_predictions.npz'),
                                  'audit_local':str(BASELINE/'reuse/reuse_summary.json') if reused else str(source_folder/'fresh_reload_verification.json')}
complete=new_complete==6 and len(rows)==8 and not missing
print('신규 학습 완료:',new_complete,'/6; 기준 재사용:',2,'; 유효 구성:',len(rows),'/8')
if missing:display(pd.DataFrame(missing));print('미완료이므로 최종 성적표·상호작용 결론을 만들지 않습니다.')
(ROOT/'results_progress.json').write_text(json.dumps({'complete':complete,'new_completed':new_complete,'expected_new_fits':6,'baseline_reused':2,'missing':missing},ensure_ascii=False,indent=2),encoding='utf-8')'''),
md('''## 3. 여덟 구성의 성적표·손실과 비용

`*_bce_logged`는 fit이 각 epoch에 남긴 값입니다. Dropout 구성의 학습 BCE에는 학습 중 Dropout이 활성화되어 있습니다. 검증은 비활성화 상태입니다. `manual_during_epoch`는 당시 전체 검증 예측으로 계산해 대조했던 값이며, 이번 집계에서 손실을 다시 평가한 값이 아닙니다. 전체 학습자료의 사후 추론 BCE는 계산하지 않습니다.

시간의 기준/신규 측정 방식을 열로 나누고, 기준 RSS가 원래 p10 전체 실행 값임을 표시합니다. 병렬 부하가 있는 신규 시간과 이전 단독 실행 속도를 직접 동일하게 해석하지 않습니다.'''),
code('''if complete:
    frame=pd.DataFrame(rows)
    for name in MODEL_ORDER:
        baseline_effect=float(frame[(frame.model==name)&(frame.variant=='baseline')].iloc[0].selected_effect_pp)
        frame.loc[frame.model==name,'delta_vs_baseline_pp']=frame.loc[frame.model==name,'selected_effect_pp']-baseline_effect
    columns=['model','variant','encoder_units','shared_dropout_rate','selected_effect_pp','whole_effect_pp','selection_gain_pp','delta_vs_baseline_pp','best_epoch','stop_epoch','max_epochs_reached']
    display(frame[columns])
    display(frame[['model','variant','best_train_bce_logged','best_validation_bce_logged','terminal_train_bce_logged','terminal_validation_bce_logged','best_validation_bce_manual_during_epoch','terminal_validation_bce_manual_during_epoch']])
    display(frame[['model','variant','time_seconds','time_measurement','sampled_kernel_rss_GiB','rss_measurement','parameters']])
    frame.to_csv(ROOT/'tuning_scorecard.csv',index=False)
    epoch_rows=[]
    for (name,variant),h in histories.items():
        for r in h:epoch_rows.append({'model':name,'variant':variant,**r})
    pd.DataFrame(epoch_rows).to_csv(ROOT/'tuning_epoch_history.csv',index=False)
    print('BCE 출처: 기존 history 기록. 새 학습/전체 학습자료 재평가/새 예측: 0회.')'''),
md('''## 4. 기준 대비 변화와 조합 효과

S0·SA·SB·SAB는 각 구성의 선정군 효과를 **%p 단위**로 둔 값입니다. 반올림하지 않은 원래 수치로 계산합니다.

- A 변화 = SA−S0, B 변화 = SB−S0.
- 함께 변경한 총변화 = SAB−S0.
- 가산 기대 대비 조합 효과 = SAB−SA−SB+S0.

상호작용이 양수여도 A+B가 기준보다 낮을 수 있습니다. 한 모델 안에서 비교하며 두 모델의 수치를 섞지 않습니다. 한 시드 탐색이므로 반복 안정성·고객 표본 불확실성을 확인한 결과가 아닙니다.'''),
code('''interactions=[]
if complete:
    for name in MODEL_ORDER:
        f=frame[frame.model==name].set_index('variant')
        S0=float(f.loc['baseline','selected_effect_pp']);SA=float(f.loc['A','selected_effect_pp'])
        SB=float(f.loc['B','selected_effect_pp']);SAB=float(f.loc['AB','selected_effect_pp'])
        interaction=SAB-SA-SB+S0
        interactions.append({'model':name,'S0_pp':S0,'SA_pp':SA,'SB_pp':SB,'SAB_pp':SAB,
                             'A_minus_baseline_pp':SA-S0,'B_minus_baseline_pp':SB-S0,
                             'AB_minus_baseline_pp':SAB-S0,'interaction_pp':interaction,
                             'interaction_positive':interaction>0,'AB_better_than_baseline':SAB>S0})
    interaction_frame=pd.DataFrame(interactions)
    display(interaction_frame)
    interaction_frame.to_csv(ROOT/'interactions.csv',index=False)
    for r in interactions:
        print(r['model'],'상호작용:',r['interaction_pp'],'%p; 상호작용 양수:',r['interaction_positive'],'; A+B 기준 향상:',r['AB_better_than_baseline'])'''),
md('''## 5. 학습곡선과 효과 비교

점선은 선정군 효과를 기준으로 고른 최고 epoch입니다. 학습·검증 BCE, 선정군/전체 효과/선정 이득, epoch 비용을 구분합니다. 기준 곡선은 p5 첫 종료까지 자른 재생 기록입니다. 상한50에 도달한 구성은 별도 표시합니다.'''),
code('''if complete:
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(8,3,figsize=(17,27))
    for index,(name,variant) in enumerate((m,v) for m in MODEL_ORDER for v in VARIANTS):
        h=pd.DataFrame(histories[(name,variant)])
        row=frame[(frame.model==name)&(frame.variant==variant)].iloc[0]
        suffix=' [p5 replay]' if variant=='baseline' else ' [new fit]'
        axes[index,0].plot(h.epoch,h.loss,label='train BCE (logged)')
        axes[index,0].plot(h.epoch,h.val_loss,label='validation BCE (logged)')
        axes[index,0].set(title=name+' '+variant+suffix,xlabel='epoch',ylabel='BCE');axes[index,0].legend(fontsize=7)
        for field,label in [('uplift_at_30','Selected effect'),('whole_population_uplift','Whole effect'),('selection_gain','Selection gain')]:
            axes[index,1].plot(h.epoch,100*h[field],label=label)
        axes[index,1].set(title='Validation observed effects',xlabel='epoch',ylabel='percentage points');axes[index,1].legend(fontsize=7)
        axes[index,2].plot(h.epoch,h.epoch_wall_seconds,marker='o',markersize=2)
        axes[index,2].set(title='Epoch with validation/checkpoint',xlabel='epoch',ylabel='seconds')
        for ax in axes[index]:ax.axvline(row.best_epoch,linestyle='--',color='gray',alpha=.7)
    fig.tight_layout();fig.savefig(ROOT/'tuning_learning_curves.png',dpi=145);plt.show();plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(12,5))
    for ax,name in zip(axes,MODEL_ORDER):
        f=frame[frame.model==name].set_index('variant').loc[VARIANTS]
        ax.plot(['No dropout','Dropout 0.2'],[f.loc['baseline','selected_effect_pp'],f.loc['B','selected_effect_pp']],marker='o',label='Original units')
        ax.plot(['No dropout','Dropout 0.2'],[f.loc['A','selected_effect_pp'],f.loc['AB','selected_effect_pp']],marker='o',label='Reduced units')
        ax.set(title=name+' single-seed factorial exploration',ylabel='Selected effect (percentage points)');ax.legend()
    fig.tight_layout();fig.savefig(ROOT/'factorial_effects.png',dpi=160);plt.show();plt.close(fig)
    fig,ax=plt.subplots(figsize=(11,5))
    interaction_frame.set_index('model')[['A_minus_baseline_pp','B_minus_baseline_pp','AB_minus_baseline_pp','interaction_pp']].plot.bar(ax=ax)
    ax.axhline(0,color='black',linewidth=.7);ax.set(title='Changes and interaction: separate meanings',ylabel='percentage points',xlabel='model')
    ax.legend(loc='upper center',bbox_to_anchor=(.5,-.22),ncol=2,frameon=False)
    fig.set_size_inches(11,6);fig.tight_layout();fig.savefig(ROOT/'factorial_changes.png',dpi=160);plt.show();plt.close(fig)
    print('그림 저장 완료. 상한50 도달:',frame.loc[frame.max_epochs_reached,['model','variant']].to_dict('records'))'''),
md('''## 6. 보고서·재현 근거·실제 경과 시간 저장

고객별 예측·모델 바이너리·입력 배열은 로컬 경로만 기록합니다. 보고서용 CSV/JSON/PNG에는 고객 행을 넣지 않습니다. 신규 학습 여섯 번의 fit 합계와 병렬 실행을 포함한 실제 시계 경과 시간을 구분합니다. 기준 학습 비용은 이번 새 비용에 더하지 않습니다.'''),
code('''if complete:
    rows_out=frame.to_dict(orient='records')
    start=datetime(2026,11,5,11,31,16,tzinfo=timezone.utc);end=datetime.now(timezone.utc)
    new_fit_seconds=float(frame.fit_seconds_this_task.sum())
    result={'status':'complete_first_tuning_seed42_only','source_commit_read':CFG['source_commit'],
            'seed':42,'patience':5,'max_epochs':50,'batch_size':64,'min_delta':0,'learning_rate':.001,
            'train_customers':120023,'validation_customers':40008,'selected_customers':12002,'final_test_customers':0,
            'baseline_reused':2,'new_training_runs':6,'separate_cost_fits':0,'additional_seeds_run':[],
            'baseline_reuse_check':str(ROOT/'baseline_reuse_check.json'),'baseline_reuse_check_sha256':sha(ROOT/'baseline_reuse_check.json'),
            'second_tuning_run':False,'ml_comparison_run':False,'protocol_sha256':protocol['sha256'],
            'input_sha256':{k:v['sha256'] for k,v in lock['files'].items()},'rows':rows_out,'interactions':interactions,
            'evidence':evidence,'versions':versions,'task_start_utc':start.isoformat(),'results_completed_utc':end.isoformat(),
            'results_completed_kst':end.astimezone(timezone(timedelta(hours=9))).isoformat(),
            'elapsed_seconds_to_results':(end-start).total_seconds(),'new_fit_seconds_sum':new_fit_seconds,
            'cost_notes':['Baseline time is the recorded sum up to first p5 stop; baseline RSS is original p10 entire fit measurement.',
                          'New variants use actual measured fit wall and 0.2s sampled kernel RSS; concurrent workload affects wall time.',
                          'Fit duration sum overlaps in real time; it differs from task elapsed time.',
                          'RSS includes framework/mmap pages and is not instantaneous peak or GPU memory.'],
            'loss_notes':['Train/validation BCE values are original history loss/val_loss logged during fitting.',
                          'manual_val_bce was computed during the original epoch validation callback; not a new reporting-time loss evaluation.',
                          'Dropout is active in new B/AB training BCE and inactive for validation/inference. No post-hoc full-training inference loss was computed.'],
            'interpretation_notes':['One-seed exploration, not stable causal attribution across seeds or customer uncertainty.',
                                    'Positive interaction and AB improvement over baseline are separate judgments.',
                                    'No second tuning, additional seeds, ML comparison, or final test was started.']}
    (ROOT/'tuning_results.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    lines=['# GRU·MLP 첫 튜닝 결과','',
           'seed42·Adam0.001·batch64·최대50·patience5·min_delta0, 학습120,023명·검증40,008명이다. 최종 테스트는 입력·예측·평가에서 제외했다.',
           '원격 기준 읽은 커밋: `'+CFG['source_commit']+'`. 로컬 기본 비교와 원본 감사 기록으로 기준 재사용을 확인했다.','',
           '기준2개는 원래p10 학습 기록의 첫p5 종료를 감사 재생했다. 새 학습은 A·B·A+B 각모델3개씩 총6개이며 기준 추가 학습·비용 전용 학습은 없다.',
           'A는 GRU32→16/MLP 첫Dense64→32, B는 공통Dense32 뒤·두 출력 분기 직전 Dropout0.2 한 곳이다. GRU 내부 dropout/recurrent_dropout, 공통/분기 유닛과 층 수는 유지했다.','',
           '## 성적표','',
           '|모델|구성|선정군 효과(%p)|선정 이득(%p)|기준 대비(%p)|최고/종료 epoch|50상한|',
           '|---|---|---:|---:|---:|---:|---|']
    labels={'baseline':'기준','A':'A','B':'B','AB':'A+B'}
    for r in rows_out:
        lines.append(f"|{r['model']}|{labels[r['variant']]}|{r['selected_effect_pp']:.4f}|{r['selection_gain_pp']:.4f}|{r['delta_vs_baseline_pp']:+.4f}|{r['best_epoch']}/{r['stop_epoch']}|{r['max_epochs_reached']}|")
    lines+=['','전체 검증 효과는 공통 '+f"{rows_out[0]['whole_effect_pp']:.4f}"+'%p다. 선정 이득은 선정군 효과−전체 효과다. 실제 발송군/미발송군 구매율 차이를 사용하며 개인의 반대 조건 정답을 만들지 않았다.','',
            '## 기록된 BCE','',
            '|모델|구성|최고epoch 학습/검증 BCE|종료epoch 학습/검증 BCE|최고epoch 당시 수동 검증BCE|종료epoch 당시 수동 검증BCE|',
            '|---|---|---|---|---:|---:|']
    for r in rows_out:
        lines.append(f"|{r['model']}|{labels[r['variant']]}|{r['best_train_bce_logged']:.6f} / {r['best_validation_bce_logged']:.6f}|{r['terminal_train_bce_logged']:.6f} / {r['terminal_validation_bce_logged']:.6f}|{r['best_validation_bce_manual_during_epoch']:.6f}|{r['terminal_validation_bce_manual_during_epoch']:.6f}|")
    lines+=['','loss/val_loss는 당시fit의 학습/검증 기록이다. B/AB 학습 BCE는 Dropout이 활성화된 손실이다. 수동 검증BCE는 당시epoch 전체 검증 예측으로 대조한 값이며 이번 집계에서 추가 평가하지 않았다. 전체 학습자료의 사후 추론 손실은 계산하지 않았다.','',
            '## 변경 효과와 상호작용','',
            '아래는 반올림 전 S0·SA·SB·SAB(%p)로 계산했다. 한 모델 안에서만 계산한 단일시드 탐색 차이다.','',
            '|모델|A−기준(%p)|B−기준(%p)|A+B−기준(%p)|상호작용(%p)|상호작용 양수|A+B가 기준 향상|',
            '|---|---:|---:|---:|---:|---|---|']
    for r in interactions:
        lines.append(f"|{r['model']}|{r['A_minus_baseline_pp']:+.4f}|{r['B_minus_baseline_pp']:+.4f}|{r['AB_minus_baseline_pp']:+.4f}|{r['interaction_pp']:+.4f}|{r['interaction_positive']}|{r['AB_better_than_baseline']}|")
    lines+=['','상호작용=SAB−SA−SB+S0이다. 양수는 두 변경의 조합이 단순 가산 기대보다 높다는 뜻이며, A+B가 기준보다 좋다는 뜻과 다르다. 하락한 결과도 그대로 보존한다. 한 시드 결과로 일반적인 요인 효과·우승 모델을 확정하지 않는다.','',
            '## 시간·메모리','',
            '|모델|구성|시간(분)|시간 측정 방식|RSS GiB|메모리 측정 범위|',
            '|---|---|---:|---|---:|---|']
    for r in rows_out:
        tb='p5 최초 종료 구간의 기록상 epoch 누적시간' if r['variant']=='baseline' else '이번 실행 fit 실제 경과시간'
        mb='원래 p10 전체 실행 측정값' if r['variant']=='baseline' else '이번 fit 중0.2초 샘플링 최고 커널RSS'
        lines.append(f"|{r['model']}|{labels[r['variant']]}|{r['time_seconds']/60:.2f}|{tb}|{r['sampled_kernel_rss_GiB']:.3f}|{mb}|")
    lines+=['',f"결과·곡선 완료 {result['results_completed_kst']}. 전체 경과 {(end-start).total_seconds()/60:.2f}분, 신규6개 fit 합계 {new_fit_seconds/60:.2f}분이다. 병렬 실행 시간이 겹치므로 합계와 실제 경과가 다르다. 기준 원래 학습 비용은 이번 신규 합계에서 제외했다.",
            '신규 시간에는 동시 작업 부하가 포함된다. 이전 단독 실행 속도와 동일하게 해석하지 않는다. RSS는mmap/프레임워크를 포함한 샘플링값이며 순간 peak/GPU 메모리가 아니다.','',
            '## 그림과 실행 근거','',
            '![학습곡선](tuning_learning_curves.png)','', '![요인별 효과](factorial_effects.png)','', '![변화와 상호작용](factorial_changes.png)','',
            '학습곡선의 기준은 p5 최초 종료까지만 표시한다. 실선의 끝 epoch와 저장된 최고 epoch는 다르며 점선이 최고 epoch다. 손실 감소와 선정군 효과 개선이 항상 일치하지 않는다.','',
            '- 상세 성적표: `'+str(ROOT/'tuning_scorecard.csv')+'`',
            '- 반올림 전 요인 효과: `'+str(ROOT/'interactions.csv')+'`',
            '- 전체 기록/입력SHA/실행근거: `'+str(ROOT/'tuning_results.json')+'`',
            '- 실제 셀 출력/명령·환경·메모리 로그: `'+str(ROOT/'executed')+'`, `'+str(ROOT/'logs')+'`',
            '- 입력: `'+str(INPUTS)+'`','']
    for key,paths in evidence.items():
        lines.append('- '+key+': 모델 `'+paths['saved_model_local']+'`, 고객별 예측 `'+paths['predictions_local']+'`, history `'+paths['history']+'`')
    lines+=['','모델 바이너리·원본 고객·입력 배열·고객별 예측은 로컬 보존한다. GitHub에는 재현 노트북·코드·설정·곡선·집계·감사만 게시한다.','',
            '첫 튜닝 결과를 정리한 뒤 멈춘다. 두 번째 튜닝·추가 시드·ML 비교·최종 테스트는 실행하지 않았다.']
    (ROOT/'RESULTS.md').write_text('\\n'.join(lines)+'\\n',encoding='utf-8')
    print('완료: 신규6/6 + 기준 재사용2. 추가 학습/예측/재평가를 시작하지 않습니다.')
    print('실제 경과 분:',round(result['elapsed_seconds_to_results']/60,2),'신규 fit 합계 분:',round(new_fit_seconds/60,2))
    print('보고서:',ROOT/'RESULTS.md')
else:
    print('미완료이므로 최종 보고서/상호작용 결론은 저장하지 않았습니다.')''')]

n=nf.v4.new_notebook(cells=cells,metadata={'kernelspec':{'name':'incrementalvalue-comparison','display_name':'Incremental Value (Python 3.12.6)','language':'python'},'language_info':{'name':'python','version':'3.12.6'}})
nf.validate(n)
nf.write(n,root/'notebooks/90_results.ipynb')
import ast
for c in n.cells:
    if c.cell_type=='code':ast.parse(c.source)
print('Prepared without execution:',root/'notebooks/90_results.ipynb')
