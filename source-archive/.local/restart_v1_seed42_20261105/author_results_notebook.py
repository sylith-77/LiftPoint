"""Author the review notebook; this script does not collect results or run training."""
from pathlib import Path
import nbformat as nf

root=Path(__file__).resolve().parent
def md(text):return nf.v4.new_markdown_cell(text)
def code(text):return nf.v4.new_code_cell(text)
cells=[
md('''# 90. 7개 모델 · seed42 기본 비교 성적표

이번 범위는 **최대50epochs·batch64·patience5·seed42의 기본 결과 7개 확보**까지입니다. 추가 시드·튜닝·ML 비교·최종 테스트는 실행하지 않습니다. 이 노트북은 저장 결과를 검증·집계하고 학습곡선을 만듭니다. 새 학습을 시작하지 않습니다.

MLP·GRU를 기존 관찰에서 재사용했다면, **patience10 실행 기록을 patience5의 최초 종료 시점에서 재생한 결과**로 표시합니다. 당시 최고 checkpoint가 실제 저장 모델과 같다는 감사 결과가 있어야 사용합니다. 새 patience5 학습을 수행한 것처럼 표현하지 않습니다.

확인할 출력: 완료7/7, 모든 검증 PASS, 최고/종료 epoch, 최대50 도달 여부, 선정군 효과·전체 효과·선정 이득, 계산 시간·RSS와 측정 범위.'''),
md('''## 1. 환경과 고정 입력 확인

기존 전체 개발 입력을 읽기 전용으로 확인합니다. 원본 고객 행·예측 배열은 출력하지 않습니다. 확인: 학습120,023명·검증40,008명·최종 테스트0명, 같은 입력 SHA·프로토콜.'''),
code('''from pathlib import Path
import sys,json,hashlib,platform,importlib.metadata
import numpy as np
import pandas as pd
from IPython.display import display
RUN_ROOT=next(p for p in [Path.cwd(),*Path.cwd().parents] if (p/'comparison_config.json').is_file())
sys.path.insert(0,str(RUN_ROOT/'support'))
from protocol import verify_lock,protocol_identity
CFG=json.loads((RUN_ROOT/'comparison_config.json').read_text())
INPUTS=(RUN_ROOT/CFG['inputs']).resolve()
PREVIOUS=(RUN_ROOT/CFG['previous_run']).resolve()
assert CFG['seeds']==[42] and CFG['patience']==5 and CFG['max_epochs']==50 and CFG['batch_size']==64
lock=verify_lock(RUN_ROOT,INPUTS);protocol=protocol_identity(RUN_ROOT)
manifest=json.loads((INPUTS/'manifest.json').read_text())
assert manifest['final_test_included'] is False and manifest['train_customers']==120023 and manifest['validation_customers']==40008
versions={n:importlib.metadata.version(n) for n in ['numpy','pandas','matplotlib','nbformat']}
print('Python:',platform.python_version(),sys.executable)
print('환경:',versions)
print('읽은 원격 커밋:',CFG['source_commit'])
print('고정 입력:',INPUTS,'학습/검증/테스트:',120023,40008,0)
print('프로토콜:',protocol['sha256'])'''),
md('''## 2. 새 학습 결과와 재사용 감사 결과 수집

학습용 원문은 `10~16_train_*.ipynb`입니다. 새 실행은 summary·history·별도 프로세스 재로딩 확인 파일이 모두 있어야 완료로 세며, 입력과 설정이 현재 프로토콜에 맞는지도 확인합니다. 재사용은 `80_reuse_mlp_gru_audit.ipynb`의 명시적 통과가 필요합니다.

확인: 완료7/7. 일부 결과가 없으면 누락 목록을 보여주고 성적표·순위·곡선을 완성된 것처럼 만들지 않습니다.'''),
code('''def read_json(path):return json.loads(Path(path).read_text(encoding='utf-8'))

reuse_path=RUN_ROOT/'reuse/reuse_summary.json'
reuse_report=read_json(reuse_path) if reuse_path.exists() else {}
reuse_models=reuse_report.get('models',{})
if isinstance(reuse_models,list):reuse_models={x['model']:x for x in reuse_models}
rows=[];missing=[];histories={};evidence={}
for name in CFG['models']:
    folder=RUN_ROOT/'runs'/CFG['experiment_id']/'comparison'/name/'seed_42'
    files=[folder/'summary.json',folder/'history.json',folder/'fresh_reload_verification.json']
    reused=False
    if all(p.exists() for p in files):
        summary=read_json(files[0]);records=read_json(files[1]);reload_check=read_json(files[2])
        assert summary['protocol_sha256']==protocol['sha256'],name+' protocol mismatch'
        assert summary['mode']=='comparison' and summary['patience']==5
        assert summary['seed']==42 and summary['batch_size']==64 and summary['max_epochs']==50
        assert summary['min_delta']==0 and summary['learning_rate']==CFG['learning_rate']
        assert summary['warm_started'] is False and summary['initial_optimizer_iterations']==0
        assert summary['train_customers']==120023 and summary['validation_customers']==40008 and summary['final_test_customers']==0
        assert reload_check['status']=='passed' and reload_check['selected']==12002
        assert reload_check['max_abs_prediction_error']<=1e-6
        assert reload_check.get('padding_error') is None or reload_check['padding_error']<=1e-5
        stop_epoch=summary['stop_epoch'];best_epoch=summary['best_epoch']
        mode='fresh_patience5_fit'
        task_fit_seconds=summary['fit_seconds']
    elif name in reuse_models:
        audit=reuse_models[name]
        assert audit.get('reused_valid',False),name+' reuse audit not passed'
        folder=PREVIOUS/'runs/observation'/name
        summary=read_json(folder/'summary.json');records=read_json(folder/'history.json')
        # Fields below are the audited replay rule; never infer reuse merely from the final score.
        stop_epoch=int(audit['p5_stop_epoch']);best_epoch=int(audit['best_epoch'])
        assert best_epoch==summary['best_epoch'] and best_epoch<=stop_epoch
        assert summary['seed']==42 and summary['batch_size']==64 and summary['max_epochs']==50
        assert summary['patience']==10 and summary['min_delta']==0
        assert summary['warm_started'] is False and summary['final_test_customers']==0
        reused=True;mode='audited_patience5_replay_from_patience10';task_fit_seconds=0.
    else:
        missing.append({'model':name,'reason':'valid fit result / audited reusable checkpoint not complete'})
        continue
    records=[r for r in records if r['epoch']<=stop_epoch]
    assert len(records)==stop_epoch and [r['epoch'] for r in records]==list(range(1,stop_epoch+1))
    assert all(r['selected']==12002 for r in records)
    # Strict improvement and earliest tie reproduce the checkpoint/stop rule.
    best=-np.inf;selected=None;wait=0;first_stop=None
    for record in records:
        if record['uplift_at_30']>best:best=record['uplift_at_30'];selected=record['epoch'];wait=0
        else:wait+=1
        if wait>=5:first_stop=record['epoch'];break
    assert selected==best_epoch and (first_stop==stop_epoch or stop_epoch==50)
    chosen=records[best_epoch-1]
    assert np.isclose(chosen['uplift_at_30'],summary['best_validation']['uplift_at_30'],atol=1e-12)
    assert np.isclose(chosen['selection_gain'],chosen['uplift_at_30']-chosen['whole_population_uplift'],atol=1e-12)
    epoch_seconds=sum(r['epoch_wall_seconds'] for r in records)
    row={'model':name,'seed':42,'result_type':mode,'best_epoch':best_epoch,'stop_epoch':stop_epoch,
         'max_epochs_reached':stop_epoch==50,'stop_reason':'max_epochs' if stop_epoch==50 else 'patience5',
         'selected_effect_pp':100*chosen['uplift_at_30'],'whole_effect_pp':100*chosen['whole_population_uplift'],
         'selection_gain_pp':100*chosen['selection_gain'],'best_train_bce':chosen['loss'],'best_validation_bce':chosen['val_loss'],
         'parameters':summary['parameters'],'effective_epoch_seconds':epoch_seconds,
         'actual_source_fit_seconds':summary['fit_seconds'],'fit_seconds_this_task':task_fit_seconds,
         'observed_source_rss_GiB':summary['memory']['sampled_max_kernel_rss_bytes']/1024**3,
         'rss_scope':'original entire patience10 fit; not replay-prefix peak' if reused else 'new patience5 fit, sampled kernel RSS',
         'source_folder':str(folder)}
    rows.append(row);histories[name]=records
    evidence[name]={'summary':str(folder/'summary.json'),'history':str(folder/'history.json'),
                    'model':str(folder/'best.keras'),'reuse_audit':str(reuse_path) if reused else None,
                    'fresh_reload':str(folder/'fresh_reload_verification.json')}
complete=len(rows)==7 and not missing
print('기본 결과 완료:',len(rows),'/7')
if missing:display(pd.DataFrame(missing));print('미완료: 전체 성적표와 학습곡선은 아직 생성하지 않습니다.')
snapshot={'complete':complete,'completed_models':[r['model'] for r in rows],'missing':missing,'seed':42,'patience':5,'final_test_used':False}
(RUN_ROOT/'results_progress_snapshot.json').write_text(json.dumps(snapshot,ensure_ascii=False,indent=2),encoding='utf-8')'''),
md('''## 3. 성적표 — 같은 검증 고객·선정 인원

**선정군 효과**는 상위12,002명 안에서 실제 발송군과 미발송군의 구매율 차이입니다. **전체 효과**는 검증40,008명 전체의 구매율 차이입니다. **선정 이득**은 선정군 효과−전체 효과로, 같은 수를 무작위 선정했을 때의 기대 기준과 구분합니다.

모델의 p1−p0 평균을 관측 효과로 쓰지 않습니다. 현재는 한 시드의 검증 최고점 비교로, 우승·탈락이나 일반화 우열을 확정하지 않습니다. 추가 시드·고객 표본 불확실성·검증셋 반복 선택의 낙관성을 구분해야 합니다.'''),
code('''if complete:
    frame=pd.DataFrame(rows).set_index('model').loc[CFG['models']].reset_index()
    display(frame[['model','result_type','best_epoch','stop_epoch','max_epochs_reached','selected_effect_pp','whole_effect_pp','selection_gain_pp','best_validation_bce','parameters']])
    display(frame[['model','effective_epoch_seconds','actual_source_fit_seconds','fit_seconds_this_task','observed_source_rss_GiB','rss_scope']])
    frame.to_csv(RUN_ROOT/'seed42_scorecard.csv',index=False)
    epochs=[]
    for name,records in histories.items():
        for r in records:epochs.append({'model':name,'result_type':frame.set_index('model').loc[name,'result_type'],**r})
    pd.DataFrame(epochs).to_csv(RUN_ROOT/'seed42_epoch_history.csv',index=False)
    print('기록 재생의 effective_epoch_seconds는 p5 시점까지 실제 관측 epoch 시간 합계입니다.')
    print('actual_source_fit_seconds/RSS는 원래 p10 전체 실행 측정이며, p5의 새 실측으로 바꾸어 표현하지 않습니다.')
    print('max_epochs_reached=True이면 상한50 도달입니다. 정상 patience 종료와 구분합니다.')'''),
md('''## 4. 학습곡선·효과·시간

각 행은 한 모델입니다. 왼쪽은 관측 조건 BCE(학습/검증), 가운데는 선정군 효과·전체 효과·선정 이득(%p), 오른쪽은 검증·저장을 포함한 epoch 시간입니다. 점선은 실제 선택 epoch입니다.

재사용 모델은 **p5 최초 종료 시점까지만** 표시하며 원래 p10의 이후 epoch를 섞지 않습니다. 정답이 없는 반대 조건 결과나 최종 테스트 성능은 만들지 않습니다.'''),
code('''if complete:
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(7,3,figsize=(17,24))
    for index,name in enumerate(CFG['models']):
        h=pd.DataFrame(histories[name]);row=frame.set_index('model').loc[name]
        suffix=' [p5 replay]' if row['result_type'].startswith('audited') else ' [fresh p5]'
        axes[index,0].plot(h.epoch,h.loss,label='train BCE');axes[index,0].plot(h.epoch,h.val_loss,label='validation BCE')
        axes[index,0].set(title=name+suffix,ylabel='BCE',xlabel='epoch');axes[index,0].legend(fontsize=8)
        for field,label in [('uplift_at_30','Selected effect'),('whole_population_uplift','Whole effect'),('selection_gain','Selection gain')]:
            axes[index,1].plot(h.epoch,100*h[field],label=label)
        axes[index,1].set(xlabel='epoch',ylabel='percentage points',title='Observed validation effects');axes[index,1].legend(fontsize=8)
        axes[index,2].plot(h.epoch,h.epoch_wall_seconds,marker='o',markersize=2)
        axes[index,2].set(xlabel='epoch',ylabel='seconds',title='Epoch including validation / checkpoint')
        for ax in axes[index]:ax.axvline(row['best_epoch'],linestyle='--',color='gray',alpha=.7)
    fig.tight_layout();fig.savefig(RUN_ROOT/'seed42_learning_curves.png',dpi=145)
    plt.show();plt.close(fig)
    fig,ax=plt.subplots(figsize=(11,5))
    frame.set_index('model')[['selected_effect_pp','whole_effect_pp','selection_gain_pp']].plot.bar(ax=ax)
    ax.set(ylabel='percentage points',xlabel='model',title='Single seed validation checkpoint results; no winner decision')
    fig.tight_layout();fig.savefig(RUN_ROOT/'seed42_effect_comparison.png',dpi=160)
    plt.show();plt.close(fig)'''),
md('''## 5. 결과·검증·해석 저장 후 종료

성적표·곡선·원본 경로·측정 범위를 보고서에 남깁니다. 이 셀 이후 다른 시드나 튜닝을 자동 실행하지 않습니다. 원본 모델과 고객별 예측은 로컬에 보존하며 보고서에는 경로만 기록합니다.'''),
code('''if complete:
    result={'status':'complete_seed42_baseline_only','source_commit_read':CFG['source_commit'],'seed':42,'patience':5,
            'max_epochs':50,'batch_size':64,'train_customers':120023,'validation_customers':40008,'selected_customers':12002,
            'final_test_customers':0,'additional_seeds_run':[],'tuning_run':False,'ml_comparison_run':False,
            'protocol_sha256':protocol['sha256'],'input_sha256':{k:v['sha256'] for k,v in lock['files'].items()},
            'rows':rows,'source_evidence':evidence,'versions':versions,
            'notes':['One seed, best validation checkpoints; no winner or elimination.',
                     'Reused models are audited patience5 replay of patience10; original fit time and RSS retain original scope.',
                     'Epoch wall includes training, built-in validation, full custom prediction and checkpoint; final reload/setup additional.',
                     'RSS is 0.2s sampled kernel resident memory including mmap/framework; not instantaneous peak or GPU memory.']}
    (RUN_ROOT/'seed42_results.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    lines=['# 7개 모델 · seed42 기본 비교 결과','',
           '전체 개발 입력의 학습120,023명·검증40,008명, batch64·최대50epochs·patience5·min_delta0이다. 최종 테스트는 사용하지 않았다.',
           '읽은 원격 기준 커밋: `'+CFG['source_commit']+'`.','',
           'MLP·GRU가 재사용된 경우 p10 관찰 기록에서 p5 최초 종료 시점을 재생하고 해당 시점의 최고 저장 모델을 감사한 결과다. 새 p5 학습으로 표시하지 않는다.','',
           '|모델|결과 출처|최고/종료 epoch|50 상한 도달|선정군 효과(%p)|전체 효과(%p)|선정 이득(%p)|유효 epoch 누적 분|원본 fit 분|RSS GiB|',
           '|---|---|---:|---|---:|---:|---:|---:|---:|---:|']
    for row in rows:
        source='p10 기록의 p5 감사 재생' if row['result_type'].startswith('audited') else '새 p5 학습'
        lines.append(f"|{row['model']}|{source}|{row['best_epoch']}/{row['stop_epoch']}|{row['max_epochs_reached']}|{row['selected_effect_pp']:.4f}|{row['whole_effect_pp']:.4f}|{row['selection_gain_pp']:.4f}|{row['effective_epoch_seconds']/60:.2f}|{row['actual_source_fit_seconds']/60:.2f}|{row['observed_source_rss_GiB']:.3f}|")
    lines += ['', '재생 결과의 원본 fit·RSS는 원래 p10 전체 실행 측정이다. p5 시점의 새 fit 실측 또는 해당 prefix만의 peak로 해석하지 않는다.',
              '선정군 효과는 실제 발송군−미발송군 구매율 차이, 전체 효과는 검증 전체의 구매율 차이, 선정 이득은 두 효과의 차이다. 한 시드의 최고 검증점으로 우승·탈락을 정하지 않는다.',
              '', '## 학습곡선', '', '![학습곡선](seed42_learning_curves.png)', '', '![효과 비교](seed42_effect_comparison.png)', '',
              '학습 BCE가 내려가면서 검증 BCE가 오르는 구간은 과적합 징후다. 손실 최저 epoch와 선정군 효과 최고 epoch는 다를 수 있다. 아래 실제 변화량은 우열 확정이 아닌 이번 궤적의 관측이다.','']
    for name,h in histories.items():
        first=h[0];last=h[-1]
        lines.append(f"- {name}: 학습 BCE {first['loss']:.5f}→{last['loss']:.5f}, 검증 BCE {first['val_loss']:.5f}→{last['val_loss']:.5f}; 선정군 효과 {100*first['uplift_at_30']:.4f}→{100*last['uplift_at_30']:.4f}%p(끝 값, 최고점과 구분).")
    lines += ['', '## 산출물과 실행 경로', '',
              '- 성적표: `'+str(RUN_ROOT/'seed42_scorecard.csv')+'`',
              '- epoch 기록: `'+str(RUN_ROOT/'seed42_epoch_history.csv')+'`',
              '- JSON·입력 SHA·근거 파일: `'+str(RUN_ROOT/'seed42_results.json')+'`',
              '- 실제 셀 출력: `'+str(RUN_ROOT/'executed')+'`',
              '- 실제 명령·환경·셀 시간: `'+str(RUN_ROOT/'logs')+'`',
              '- 기존 입력: `'+str(INPUTS)+'`','']
    for name,paths in evidence.items():lines.append('- '+name+': 모델 `'+paths['model']+'`, 기록 `'+paths['history']+'`')
    lines += ['', '추가 시드2026·3407, 튜닝, ML 비교, 최종 테스트는 실행하지 않았다. 기본 결과를 검토한 뒤 다음 작업을 정한다.']
    (RUN_ROOT/'RESULTS.md').write_text('\\n'.join(lines)+'\\n',encoding='utf-8')
    print('저장 완료:',RUN_ROOT/'RESULTS.md')
    print('완료7/7. 추가 실행을 시작하지 않습니다.')
else:
    print('미완료이므로 RESULTS.md를 완성본으로 만들지 않았습니다.')''')]
nb=nf.v4.new_notebook(cells=cells,metadata={'kernelspec':{'name':'incrementalvalue-comparison','display_name':'Incremental Value comparison (Python 3.12.6)','language':'python'},'language_info':{'name':'python','version':'3.12.6'}})
nf.validate(nb)
nf.write(nb,root/'notebooks/90_results.ipynb')
print('Authored:',root/'notebooks/90_results.ipynb')
