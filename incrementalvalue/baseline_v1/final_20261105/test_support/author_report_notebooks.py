"""Author aggregate-only report/completion notebooks; never execute them."""
from pathlib import Path
import sys
import nbformat as nb
ROOT=Path(__file__).resolve().parents[1]
def md(x):return nb.v4.new_markdown_cell(x)
def code(x):return nb.v4.new_code_cell(x.strip())
def save(name,cells):
    if len(sys.argv)>1 and name not in sys.argv[1:]:return
    b=nb.v4.new_notebook(cells=cells,metadata={'kernelspec':{'display_name':'IncrementalValue comparison','name':'incrementalvalue-comparison','language':'python'},'language_info':{'name':'python','version':'3.12.6'}})
    nb.validate(b);nb.write(b,ROOT/'notebooks'/name)

base=r'''
from pathlib import Path
from datetime import datetime,timezone
import sys,json,hashlib,platform,importlib.metadata,ast,re
import numpy as np
import pandas as pd
import nbformat as nf
from IPython.display import display
ROOT=next(p for p in [Path.cwd(),*Path.cwd().parents] if p.name=='restart_v1_final_20261105')
PROJECT=ROOT.parents[1]
def read(path,default=None):
    p=Path(path)
    return json.loads(p.read_text(encoding='utf-8')) if p.is_file() else default
def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as s:
        for block in iter(lambda:s.read(8*1024**2),b''):h.update(block)
    return h.hexdigest()
def write(path,value):Path(path).write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
P=read(ROOT/'protocol.json');DL=read(ROOT/'dl_selection_results.json',{});ML=read(ROOT/'ml_selection_results.json',{})
DLREP=read(ROOT/'dl_representative.json',{});MLREP=read(ROOT/'ml_representative.json',{})
FREEZE=read(ROOT/'freeze_manifest.json',{})
test_pointer=read(ROOT/'final_test_pointer.json',{});test=read(Path(test_pointer['folder'])/'results.json',{}) if test_pointer.get('status')=='passed' else {}
boot_pointer=read(ROOT/'bootstrap_pointer.json',{});bootstrap=read(Path(boot_pointer['folder'])/'bootstrap_results.json',{}) if boot_pointer.get('status')=='passed' else {}
evaluation_repair=read(ROOT/'evaluation_repairs/metadata.json',{})
versions={p:importlib.metadata.version(p) for p in ['numpy','pandas','tensorflow','keras','scikit-learn','psutil','nbformat','nbclient','ipykernel']}
print('집계/검사만 실행합니다. 추가 학습·모델 추론·원자료 스캔·전체 학습자료 손실 재평가0.')
print('시작/신규학습마감KST:',P['task_start_kst'],P['new_training_deadline_kst'])
'''

save('90_final_report.ipynb',[
md('# 90. DL 결선·제한 ML·고정 테스트 결과 정리\n이미 저장된 집계·history·실행 로그만 읽습니다. 새로운 fit·예측·전처리 적합·원자료 감사는 없습니다. 미완료·실패는 그대로 남기고 낮은 정상 점수도 포함합니다.'),
code(base),
md('## 1. 완료 범위와 비교 가능 여부\n확인 출력: DL·ML 대표, 최종 테스트/부트스트랩 완료 여부. 두 유효 대표가 없으면 최종 비교를 완료했다고 쓰지 않습니다.'),
code(r'''
representatives_valid=DLREP.get('status')=='passed' and MLREP.get('status')=='passed'
test_complete=representatives_valid and test.get('status')=='passed'
bootstrap_complete=test_complete and bootstrap.get('status')=='passed' and bootstrap.get('valid_replicates')==2000 and bootstrap.get('zero_denominator_replicates')==0
limitations=[]
if DL.get('new_valid_completed',0)<4:limitations.append('신규 DL 네 조합 중 일부가 기술적 실패/미완료이며, 유효한3시드 구성을 기준으로만 대표를 선정했다.')
if ML.get('valid_configurations',0)<4:limitations.append('ML 네 설정 중 일부가 기술적 실패/미완료이며 유효한 설정 안에서만 대표를 선정했다.')
if not representatives_valid:limitations.append('유효한 DL·ML 대표가 모두 준비되지 않아 두 대표의 최종 비교를 수행하지 않았다.')
elif not test_complete:limitations.append('대표는 있지만 최종 테스트의 필수 무결성/실행 검사가 완료되지 않아 비교 완료로 표시하지 않는다.')
elif not bootstrap_complete:limitations.append('최종 점 추정치는 있으나 요청한2000개 유효 paired bootstrap 구간이 완료되지 않았다.')
overall='completed' if bootstrap_complete and DL.get('new_valid_completed')==4 and ML.get('valid_configurations')==4 else 'completed_with_limitations'
print('현재 완료 상태:',overall,'대표/테스트/2000bootstrap:',representatives_valid,test_complete,bootstrap_complete)
for item in limitations:print('미완료/한계:',item)
'''),
md('## 2. 실행 시도·명령·환경·비용\n모델 학습시간 합계와 실제 전체 경과시간, 커널/재로딩을 포함한 노트북 시간을 구분합니다. 과거 재사용 비용은 신규 학습 합계에 넣지 않습니다. 실패 로그 원문은 로컬에 두고 집계에는 실패 유형과 복구 경로만 남깁니다.'),
code(r'''
execution=[]
for p in sorted((ROOT/'logs').glob('*_execution.json')):
    d=read(p);stem=Path(d['source_notebook']).stem
    is_dl=bool(re.fullmatch(r'1[0-3]_train_(gru_A|simplernn)_(2026|3407)',stem))
    is_ml=bool(re.fullmatch(r'2[0-3]_ml_(lr_C1|lr_C01|hgb_L15|hgb_L31)',stem))
    failure=d.get('failure');failure_type=(failure.get('exception_type') or failure.get('type')) if isinstance(failure,dict) else ('see local log' if failure else None)
    execution.append({k:v for k,v in d.items() if k!='failure'}|{'failure_type':failure_type,'failure_details_local_only':str(p) if failure else None,'log_sha256':sha(p),'is_DL_training_notebook':is_dl,'is_ML_training_notebook':is_ml,'is_metadata_only_audit':not(is_dl or is_ml)})
events=[read(p) for p in sorted((ROOT/'events').glob('*.json'))]
admissions=[e for e in events if e.get('status')=='running' and e.get('fit_label') is not None and 'budget' in e]
admission_summary=[{k:e.get(k) for k in ['run_id','attempt','at_utc','at_kst','fit_label','budget','protocol_sha256']} for e in admissions]
dl_attempts=[e for e in execution if e['is_DL_training_notebook']]
ml_attempts=[e for e in execution if e['is_ML_training_notebook']]
classifier_fits=[]
for p in sorted((ROOT/'runs/ml').glob('*/attempt_*/fit_attempts.json')):
    for fit in read(p,[]):classifier_fits.append({'configuration_id':p.parents[1].name,'attempt':p.parent.name,**fit})
dl_measurements=[]
for p in sorted((ROOT/'runs/dl').glob('*/seed_*/attempt_*/fit_measurements.json')):
    d=read(p);dl_measurements.append({'configuration_id':p.parents[2].name,'seed':p.parents[1].name,'attempt':p.parent.name,**d})
now=datetime.now(timezone.utc);elapsed=(now-datetime.fromisoformat(P['task_start_utc'])).total_seconds()
cost={'elapsed_seconds_to_report':elapsed,'new_DL_fit_seconds_sum_all_attempts':sum(d.get('seconds',0) for d in dl_measurements),
      'new_ML_classifier_fit_seconds_sum_all_attempts':sum(d.get('seconds',0) for d in classifier_fits),
      'training_notebook_wall_seconds_sum_including_reload':sum(e['wall_seconds'] for e in dl_attempts+ml_attempts),
      'all_finished_notebook_wall_seconds_sum':sum(e['wall_seconds'] for e in execution),
      'new_DL_notebook_attempts':len(dl_attempts),'new_DL_valid_completions':DL.get('new_valid_completed',0),'audited_DL_reused_results':len(read(ROOT/'reuse_audit.json',{}).get('results',[])),
      'ML_uplift_notebook_attempts':len(ml_attempts),'ML_valid_configurations':ML.get('valid_configurations',0),'ML_actual_classifier_fit_attempts':len(classifier_fits),
      'ML_authorized_convergence_retries':sum(f.get('fit_label')=='authorized convergence retry' for f in classifier_fits),
      'final_evaluation_notebook_attempts':sum(Path(e['source_notebook']).stem in ['45_final_test','46_final_test_repair'] for e in execution),'final_evaluation_successful_notebooks':sum(Path(e['source_notebook']).stem in ['45_final_test','46_final_test_repair'] and e['status']=='passed' for e in execution),
      'fit_admission_events':len(admissions),'failed_training_notebooks':sum(e['status']!='passed' for e in dl_attempts+ml_attempts),
      'failed_metadata_only_notebooks':sum(e['status']!='passed' for e in execution if e['is_metadata_only_audit']),
      'time_note':'Parallel intervals overlap. Fit sum, notebook sum and full elapsed have different scopes. New DL/ML only; reused historic costs excluded.',
      'memory_note':'Per-fit kernel RSS and runner+kernel tree sampling are recorded separately; sampled0.2s, shared pages may double count, not true peak/GPU.'}
manifest={'status':overall,'scope':P['scope'],'source_commit_read':P['source_commit'],'protocol_sha256':sha(ROOT/'protocol.json'),
          'task_start_kst':P['task_start_kst'],'new_training_deadline_kst':P['new_training_deadline_kst'],'environment':versions,'python':platform.python_version(),
          'records':execution,'fit_admission_records':admission_summary,'cost':cost,
          'source_files_sha256':{str(p.relative_to(ROOT)):sha(p) for folder,pattern in [('support','*.py'),('test_support','*.py'),('notebooks','*.ipynb')] for p in sorted((ROOT/folder).glob(pattern)) if not p.name.startswith('author_')},
          'data_and_binary_artifacts_local_only':True,'PPT_work':False}
write(ROOT/'execution_manifest.json',manifest);write(ROOT/'cost_summary.json',cost)
pd.DataFrame([{k:v for k,v in e.items() if k in ['status','source_notebook','executed_notebook','command_windows','wall_seconds','failure_type','is_DL_training_notebook','is_ML_training_notebook','sampled_max_runner_and_kernel_tree_rss_bytes','minimum_available_system_memory_bytes']} for e in execution]).to_csv(ROOT/'execution_attempts.csv',index=False)
display(pd.DataFrame([cost]));print('실제 명령·환경·각 셀 시간은 execution_manifest.json에 저장했습니다.')
'''),
md('## 3. 검증 성적표와 고정 대표\nDL은 네 구성의3시드 평균 선정 이득으로, ML은 네 설정의 고정1회 검증 선정 이득으로 정합니다. 두 반복 방식을 같은 안정성 검증으로 표현하지 않습니다.'),
code(r'''
dl_rows=DL.get('scorecard',[]);dl_summary=DL.get('configurations',[]);ml_rows=ML.get('scorecard',[])
if dl_summary:display(pd.DataFrame(dl_summary))
if dl_rows:display(pd.DataFrame(dl_rows)[['configuration','seed','result_type','selected_effect_pp','selection_gain_pp','best_epoch','stop_epoch','best_train_bce_logged','best_validation_bce_logged','terminal_train_bce_logged','terminal_validation_bce_logged','time_seconds','sampled_kernel_rss_GiB']])
if ml_rows:display(pd.DataFrame(ml_rows))
print('DL 대표:',DLREP.get('configuration_id'),'실제 최종 파일seed42; 최고시드 선택/앙상블/합산재학습 없음')
print('ML 대표:',MLREP.get('configuration_id'),'실제 관측조건별 p0/p1 모델만 학습')
'''),
md('## 4. 최종 테스트·부트스트랩 구간과 그림\n테스트 전체 효과를 다시 계산한 선정 이득을 사용합니다. 주 차이는 DL선정이득−ML선정이득입니다. 미완료 상태이면 수치를 만들지 않습니다.'),
code(r'''
if test_complete:display(pd.DataFrame([{k:v for k,v in row.items() if k!='memory'} for row in test['rows']]))
if bootstrap_complete:display(pd.DataFrame(bootstrap['intervals']));print(bootstrap['interpretation'])
if test_complete:
    import matplotlib.pyplot as plt
    plt.rcParams['svg.hashsalt']='IncrementalValue-final-report-20261105'
    fig,axes=plt.subplots(1,3,figsize=(13,4))
    for ax,(key,title) in zip(axes,[('selected_effect_pp','Selected effect (%p)'),('selection_gain_pp','Selection gain (%p)'),('factual_bce','Observed-treatment BCE')]):
        vals=[r[key] for r in test['rows']];ax.bar(['DL','ML'],vals,color=['#30679d','#d47b30']);ax.set_title(title);ax.grid(axis='y',alpha=.2)
        for i,v in enumerate(vals):ax.annotate(f'{v:.4f}',(i,v),ha='center',va='bottom')
    fig.suptitle('Frozen final test: DL seed42 checkpoint vs selected fixed ML T-learner')
    fig.tight_layout();fig.savefig(ROOT/'final_test_comparison.svg',metadata={'Date':None});fig.savefig(ROOT/'final_test_comparison.png',dpi=150);plt.show();plt.close(fig)
print('고정 정책 평가 표본 구간이며 학습·후보선택·배정편향 전체를 제거하지 않습니다.')
'''),
md('## 5. 상세 보고서·최종 요약·인계 데이터 저장\n확정 결과·미완료·실패·검증 평균과 실제 최종 단일 파일을 구분합니다. 기존 탐색의 MLP Dropout +0.4188%p를 반복 확인된 최종 개선치로 바꾸지 않습니다.'),
code(r'''
def table(headers,data):
    return '\n'.join(['|'+'|'.join(headers)+'|','|'+'|'.join('---' for _ in headers)+'|']+['|'+'|'.join(str(x) for x in row)+'|' for row in data])
def fmt(value,digits=4):return '미완료' if value is None or pd.isna(value) else f'{value:.{digits}f}'
lines=['# Incremental Value 최종 결과','',f'상태: **{overall}**. 작업 시작 `{P["task_start_kst"]}`, 신규 DL·ML 및 모든 재시도 공통 마감 `{P["new_training_deadline_kst"]}`.',
       f'원격 기준 `{P["source_commit"]}`. 핵심 코드는 단계별 Notebook에 있고 실제 실행은 executed/, 원문은 notebooks/로 분리한다.','',
       '## 문제와 데이터','',
       '같은 수의 고객에게 SMS를 보낼 때 추가 구매 효과가 큰 고객을 고르는 프로젝트다. 제공된 target을 쓰며 쿠폰 효과·발송일·결과 관찰기간을 임의로 만들지 않는다. 학습120023명·검증40008명·보관 테스트40008명의 기존 분할과 학습 고객 적합 전처리를 유지했다. 전체 EDA에 테스트가 포함된 이력은 있으나 모델 선택용 테스트 성능은 이번 freeze 전 사용하지 않았다.','',
       '## 7종 탐색 → 첫 튜닝 → MLP 반복 확인','',
       '기본7종은 seed42 한 번의 비교였다. 전부3회 비교한 것이 아니다. GRU·MLP의 첫2×2 튜닝은 기준2개 감사 재사용+신규6건이었다. GRU A는 단일seed42에서+0.1707%p, MLP B는+0.4188%p였으나 MLP B 새2026/3407 차이는+0.1419/−0.6965%p, 평균−0.2773%p로 개선 방향이 일관되지 않았다. 이번은 추가 튜닝이 아니라 승인한 DL 결선과 제한 ML 및 고정 테스트다.','',
       '## DL 결선과 대표 선정','',
       '세 시드42·2026·3407의 반올림 전 평균 선정 이득이 가장 높은 구성을 정한다. 완전 동점은 표본std(ddof1)·파라미터·구성ID 순이다. 정상 저점수도 포함하고 기술적 검사 실패/미완료만 제외한다.']
if dl_summary:lines+=['',table(['구성','유효시드수','평균효과(%p)','평균선정이득(%p)','선정이득표본std','파라미터'],[[r['configuration'],r['valid_seed_count'],fmt(r.get('mean_selected_effect_pp')),fmt(r.get('mean_selection_gain_pp')),fmt(r.get('sample_std_selection_gain_pp')),r.get('parameters')] for r in dl_summary])]
if dl_rows:lines+=['',table(['구성','seed','재사용/신규','효과(%p)','선정이득(%p)','최고/종료','최고 학습/검증BCE','종료 학습/검증BCE','시간분/RSS GiB'],[[r['configuration'],r['seed'],r['result_type'],fmt(r['selected_effect_pp']),fmt(r['selection_gain_pp']),f"{r['best_epoch']}/{r['stop_epoch']}",f"{r['best_train_bce_logged']:.6f}/{r['best_validation_bce_logged']:.6f}",f"{r['terminal_train_bce_logged']:.6f}/{r['terminal_validation_bce_logged']:.6f}",f"{r['time_seconds']/60:.2f}/{r['sampled_kernel_rss_GiB']:.3f}"] for r in dl_rows])]
lines+=['',f'DL 작업 대표: **{DLREP.get("configuration_id","미완료")}**. 검증은3시드 평균이며 실제 최종 평가는 사전 고정seed42 최고 파일이다. 통계적 보편 우위나7종 전부3회 수행을 뜻하지 않는다. B 학습 BCE는 Dropout 활성, 검증 BCE는 비활성의 history 기록이며 사후 전체 학습자료 재평가를 하지 않았다.','',
        '## 제한 ML 비교','',
        'LogisticRegression C1/0.1 및 HistGradientBoosting leaf15/31만 비교했다. 각 설정의 p0/p1은 실제 미발송/발송 학습 고객에서 따로 학습한 T-learner다. 관측하지 않은 반대 조건 정답은 만들지 않았다. DL의3시드 평균과 ML의 고정random_state42 한 번을 구분한다.']
if ml_rows:lines+=['',table(['구성','유효','효과(%p)','선정이득(%p)','관측BCE','fit초','RSS GiB','제외사유'],[[r['configuration_id'],r['eligible'],fmt(r.get('selected_effect_pp')),fmt(r.get('selection_gain_pp')),fmt(r.get('factual_validation_bce'),6),fmt(r.get('valid_fit_seconds'),2),fmt(r.get('valid_sampled_kernel_rss_GiB'),3),r.get('exclusion_reason') or '없음'] for r in ml_rows])]
lines+=['',f'ML 작업 대표: **{MLREP.get("configuration_id","미완료")}**. 검증 선정 이득 최고, 완전 동점이면 사전 지정 계열/설정 순서로 결정했다.','',
        '## 고정 대표 최종 테스트와 불확실성','',
        ('freeze_manifest.json에 대표 파일/SHA·전처리·피처/분할·선정/동점·코드·부트스트랩 규칙을 저장했다. 테스트 변환/평가 완료 여부는 다음 상태와 표를 따른다.' if FREEZE.get('status')=='frozen' else '유효한 두 대표와 파일·전처리·분할·코드를 freeze하는 조건이 아직 완료되지 않았다. 최종 비교 완료를 주장하지 않는다.')+' 학습+검증 합산 재학습·전처리 재적합·최고 시드 고르기·앙상블은 없다.']
if test_complete:
    lines+=['',table(['대표','구성','선정군효과(%p)','테스트전체효과(%p)','선정이득(%p)','관측BCE','추론초'],[[r['policy'],r['configuration_id'],fmt(r['selected_effect_pp']),fmt(r['whole_effect_pp']),fmt(r['selection_gain_pp']),fmt(r['factual_bce'],6),fmt(r['inference_seconds_excluding_loading'],3)] for r in test['rows']]),'',f'주 비교값 DL선정이득−ML선정이득: **{test["primary_difference_pp"]:+.4f}%p**. 테스트 자체의 전체 효과를 재계산했고 검증 기준을 가져오지 않았다.']
else:lines+=['','**최종 DL·ML 비교를 완료하지 않았다.** 아래 미완료 원인과 복구 지점을 따른다.']
if evaluation_repair.get('status')=='passed':
    lines+=['','### 고정 최종 평가의 기술 복구','',
            '45 attempt001은 원래 MLP seed42 파일의 compile 손실 등록명 IncrementalValue>factual_bce를 현재 모듈에서 찾지 못해 모델 로딩에서 실패했다. 테스트 예측·점수를 계산하기 전이었고 실패 원문·실행을 보존했다. 원래 freeze와 고정 코드24개·모델 가중치·seed·피처·전처리·선정비율·동점 정책은 변경하지 않았다.',
            f'새46_final_test_repair의 attempt002에서 기존 관측조건 BCE 함수에 과거 등록명 별칭만 추가했다. 먼저 저장된 전체 검증40008명 예측과 비교한 최대오차는{evaluation_repair["full_validation_max_abs_error"]}였고 training=False·가중치 불변을 확인한 뒤 같은 테스트 평가를 수행했다. 추가 학습0, 성능에 따른 재선정0이다. 첫 성공 테스트 예측은 이 복구 실행이다.',
            f'복구 source SHA `{evaluation_repair["repair_source_sha256"]}`, 변경 없는 freeze SHA `{evaluation_repair["freeze_sha256"]}`. 자세한 근거는 evaluation_repairs/metadata.json과실제46실행로그다.']
if bootstrap_complete:
    lines+=['',table(['95% percentile 지표','점추정(%p)','하한','상한'],[[r['metric'],fmt(r['point_pp']),fmt(r['lower_95_pp']),fmt(r['upper_95_pp'])] for r in bootstrap['intervals']]),'',f'고객 paired2000회·seed20261105·95% percentile. 같은 재표집 인덱스에서 각 정책의 상위30%와 전체 효과를 다시 계산했다. 고객 중복을 허용하고 원래 고객 SHA 동점 순서를 보존했다. {bootstrap["interpretation"]}']
lines+=['','고정 정책의 평가 고객 표본 불확실성이다. 학습·후보선택·배정편향 전체를 제거한 구간이 아니며 인과 해석에는 발송 배정의 비교가능성·미측정 교란 부재·일관성 등 가정이 필요하다. 개인의 실제 반대 상황이나 실제 매출 증가를 검증한 것이 아니다. 무작위 기준은 전체 고객 효과로 계산한 기대 기준이다.','',
        '## 비용·시도·실패·실행 범위','',
        f'신규 DL 노트북 시도{cost["new_DL_notebook_attempts"]}·유효{cost["new_DL_valid_completions"]}, 감사 재사용{cost["audited_DL_reused_results"]}건. ML uplift 노트북 시도{cost["ML_uplift_notebook_attempts"]}·유효설정{cost["ML_valid_configurations"]}, 실제 분류모델 fit{cost["ML_actual_classifier_fit_attempts"]}건(허용 수렴 재시도{cost["ML_authorized_convergence_retries"]}). 학습 노트북 실패{cost["failed_training_notebooks"]}, 별도 메타데이터 감사/결과 노트북 실패{cost["failed_metadata_only_notebooks"]}건을 구분한다.',
        f'신규 DL fit합계{cost["new_DL_fit_seconds_sum_all_attempts"]/60:.2f}분, ML fit합계{cost["new_ML_classifier_fit_seconds_sum_all_attempts"]/60:.2f}분, 학습 노트북(재로딩 포함)합계{cost["training_notebook_wall_seconds_sum_including_reload"]/60:.2f}분, 보고서 시점 실제 경과{elapsed/60:.2f}분이다. 병렬 시간은 겹치며 각 값의 범위가 다르다. 메모리는0.2초 RSS 샘플링이며 순간최대/GPU 메모리가 아니다.',
        '모든 신규 fit과 재시도는 동일 시작시각 기준6시간 admission gate를 사용한다. 마감 후 새 학습을 시작하지 않으며 정상 진행 학습은 정해진 종료를 따른다. 실패·경고 원문은 로컬 로그에 보존하고 집계에는 원인/복구 위치만 기록한다.','',
        '## 미완료·복구 지점','']
lines+=['- '+x for x in limitations] if limitations else ['요청한 비교 범위의 필수 단계가 완료됐다. 추가 모델·튜닝·시드·PPT는 실행하지 않는다.']
for e in DL.get('technical_exclusions_or_incomplete',[]):lines.append('- DL 기술/미완료: '+str(e.get('configuration'))+'/'+str(e.get('seed'))+'; '+e.get('reason','')+'; 복구 '+e.get('recovery_folder',''))
for e in ML.get('excluded_configurations',[]):lines.append('- ML 기술/미완료: '+str(e.get('configuration_id'))+'; '+e.get('reason','')+'; 상세 ml_selection_results.json')
lines+=['','## 산출물과 로컬 보존','',f'실행 루트: `{ROOT}`. 노트북 `{ROOT/"notebooks"}`, 실제 실행 `{ROOT/"executed"}`, 전체 로그 `{ROOT/"logs"}`.',
        f'개발 입력 `{(ROOT/P["inputs"]).resolve()}`. 원본 고객·입력 배열·모델 바이너리·고객별 예측은 로컬만 보존한다. GitHub에는 코드/노트북/설정/SVG/집계/검사만 게시한다.',
        '실제 명령·환경/버전/소스SHA·각 셀 시간은 execution_manifest.json, 전체 비용은 cost_summary.json, 기술적 제외 근거는 dl_selection_results.json과ml_selection_results.json이다.']
if representatives_valid:lines+=['',f'DL 모델 `{DLREP["checkpoint_path"]}`.',f'ML p0 `{MLREP["model_paths"]["p0"]}`, p1 `{MLREP["model_paths"]["p1"]}`.']
if test_complete:lines+=['',f'테스트 예측 `{test["prediction_path"]}`. 테스트 집계·구간 `{test_pointer["folder"]}`.']
lines+=['','![DL 학습곡선](dl_learning_curves.svg)','','![ML 비교](ml_comparison.svg)']
if test_complete:lines+=['','![고정 최종 테스트](final_test_comparison.svg)']
if bootstrap_complete:lines+=['',f'![paired bootstrap]({Path(boot_pointer["folder"]).relative_to(ROOT).as_posix()}/bootstrap_difference.svg)']
body='\n'.join(lines)+'\n'
(ROOT/'RESULTS.md').write_text(body,encoding='utf-8');(ROOT/'FINAL_RESULTS.md').write_text(body,encoding='utf-8')
handoff={'status':overall,'representatives_valid':representatives_valid,'test_complete':test_complete,'bootstrap_complete':bootstrap_complete,
         'limitations':limitations,'evaluation_repair':evaluation_repair,'dl_representative':DLREP,'ml_representative':MLREP,'test':test,'bootstrap':bootstrap,'cost':cost,
         'local_root':str(ROOT),'reports':[str(ROOT/'RESULTS.md'),str(ROOT/'FINAL_RESULTS.md')],'source_commit':P['source_commit'],
         'publication_status':'not asserted here; root must append verified remote proof or exact blocker','PPT_excluded':True}
write(ROOT/'HANDOFF_DATA.json',handoff)
assert 'tensorflow' not in sys.modules
print('로컬 결과/인계데이터 저장:',overall,'원격 게시 완료 여부는 별도 검증 후 기록합니다.')
''')])

save('95_completion_checks.ipynb',[
md('# 95. 최종 범위·기술 검증·개인정보 출력 검사\n저장 기록만 검사합니다. 신규 학습·추론·원자료 감사·사후 전체 학습자료 손실 계산은 없습니다. 미완료를 성공으로 꾸미지 않고 기술적으로 유효한 낮은 점수는 포함합니다.'),
code(base),
md('## 1. 공통6시간 예산과 모든 실제 fit/재시도\nadmission 사건의 실제시각·단조시각 경과·허용 판정·공통 deadline을 확인합니다. 정상 진행 학습의 종료가 마감 이후인 것은 허용하며 새 시작만 제한합니다.'),
code(r'''
assert P['training_budget_seconds']==21600
start=datetime.fromisoformat(P['task_start_utc']);deadline=datetime.fromisoformat(P['new_training_deadline_utc'])
assert (deadline-start).total_seconds()==21600
assert P['bootstrap']['replicates']==2000 and P['bootstrap']['seed']==20261105 and P['bootstrap']['confidence']==.95 and P['bootstrap']['interval']=='percentile'
assert P['bootstrap']['primary_contrast']=='DL selection_gain minus ML selection_gain'
events=[read(p) for p in sorted((ROOT/'events').glob('*.json'))]
admissions=[e for e in events if e.get('status')=='running' and e.get('fit_label') is not None and 'budget' in e]
for event in admissions:
    b=event['budget'];at=datetime.fromisoformat(event['at_utc']);checked=datetime.fromisoformat(b['checked_utc'])
    assert at<deadline and checked<deadline and b['allowed'] is True
    assert b['elapsed_seconds']<21600 and b['remaining_seconds']>0
    assert b['deadline_utc']==P['new_training_deadline_utc'] and b['deadline_kst']==P['new_training_deadline_kst']
    assert event['protocol_sha256']==sha(ROOT/'protocol.json')
all_logs=[(p,read(p)) for p in sorted((ROOT/'logs').glob('*_execution.json'))]
print('PASS: 공통6시간 시작/마감 및 fit admission',len(admissions),'건. 마감 후 정상 학습 종료는 위반으로 보지 않습니다.')
'''),
md('## 2. DL 네 신규 조합·8개 재사용·낮은 점수 포함\n새 학습의 시드/구성/설정·최고 저장·관측 손실·순서/패딩·재로딩을 확인합니다. 결선3시드 미완료 구성은 이유를 기록한 뒤 제외할 수 있지만 정상 점수의 크기로 제외하지 않습니다.'),
code(r'''
reuse=read(ROOT/'reuse_audit.json',{})
expected_reuse={(c,s) for c in ['mlp_baseline','mlp_B'] for s in [42,2026,3407]}|{('gru_A',42),('simple_rnn',42)}
assert reuse.get('status')=='passed' and {(r['configuration'],r['seed']) for r in reuse['results']}==expected_reuse
assert len(reuse['results'])==8
allowed={(c,s) for c in ['gru_A','simple_rnn'] for s in [2026,3407]}
valid_dl=[];dl_attempts=[]
for p in sorted((ROOT/'runs/dl').glob('*/seed_*/attempt_*/summary.json')):
    s=read(p);combo=(s.get('configuration'),s.get('seed'))
    # Audit exactly the authoritative valid attempt, never another preserved failed attempt of the same seed/configuration.
    selected=next((r for r in DL.get('scorecard',[]) if r['configuration']==combo[0] and r['seed']==combo[1] and r['result_type']=='new_DL_finalist' and Path(r['source_folder']).resolve()==p.parent.resolve()),None)
    if selected is None:continue
    assert combo in allowed
    assert s['batch_size']==64 and s['max_epochs']==50 and s['patience']==5 and s['min_delta']==0 and s['learning_rate']==.001
    assert s['initial_optimizer_iterations']==0 and s['warm_started'] is False and s['final_test_customers']==0
    h=read(p.parent/'history.json');fresh=read(p.parent/'fresh_reload_verification.json',{})
    assert fresh['status']=='passed' and fresh['max_abs_prediction_error']<=1e-6 and fresh['selected']==12002
    assert all(r['selected']==12002 and r.get('train_order_matches_original_rule') is True for r in h)
    best=min(range(len(h)),key=lambda i:(-h[i]['uplift_at_30'],i))+1;assert best==s['best_epoch']
    for name in ['padding_error_before','padding_error_after','padding_error_reloaded']:assert s[name]<=1e-5
    assert fresh['padding_error']<=1e-5
    running_best=-np.inf;wait=0;first_stop=None
    for epoch in h:
        if epoch['uplift_at_30']>running_best:running_best=epoch['uplift_at_30'];wait=0
        else:wait+=1
        if wait>=5:first_stop=epoch['epoch'];break
    assert first_stop==len(h) or(first_stop is None and len(h)==50)
    import zipfile,io,h5py
    with zipfile.ZipFile(p.parent/'best.keras') as archive:
        layers=json.loads(archive.read('config.json'))['config']['layers']
        configs={x['config']['name']:x['config'] for x in layers}
        assert configs['shared_representation']['units']==32
        assert all(configs[name+'_hidden']['units']==16 for name in ['p0','p1'])
        assert not any(x['class_name']=='Dropout' for x in layers)
        encoder='history_gru' if combo[0]=='gru_A' else 'history_simplernn'
        if encoder not in configs:encoder=next(x['config']['name'] for x in layers if x['class_name']=='SimpleRNN')
        assert configs[encoder]['units']==(16 if combo[0]=='gru_A' else 32)
        assert configs[encoder]['dropout']==0 and configs[encoder]['recurrent_dropout']==0
        with h5py.File(io.BytesIO(archive.read('model.weights.h5')),'r') as weights:
            assert int(weights['optimizer']['vars']['0'][()])==1876*best
    assert all(x['observed_gradient_nonzero'] and x['opposite_direct_gradient_zero'] for x in s['factual_branch_checks'])
    assert sha(p.parent/'best.keras')==selected['checkpoint_sha256']
    assert selected['status']=='valid';valid_dl.append(combo)
assert len(valid_dl)==len(set(valid_dl))<=4
for configuration,seed in allowed:
    stem=('10_train_gru_A_2026' if(configuration,seed)==('gru_A',2026) else '11_train_gru_A_3407' if configuration=='gru_A' else f'{12 if seed==2026 else 13}_train_simplernn_{seed}')
    logs=[l for p,l in all_logs if Path(l['source_notebook']).stem==stem]
    assert len(logs)<=3,'Initial attempt plus maximum two technical retries only'
    dl_attempts.extend(logs)
    for l in logs:
        if l['status']=='passed':assert len(l['cells'])==14 and all(not c.get('error') for c in l['cells'])
        assert l['source_sha256']==l['source_sha256_at_end']
if DL:
    assert DL['normal_low_scores_excluded'] is False
    assert DL['new_valid_completed']==len(valid_dl)
    for row in DL.get('scorecard',[]):assert row['status']=='valid'
    elig=[r for r in DL.get('configurations',[]) if r['eligible_three_seeds']]
    for group in elig:
        values=[r for r in DL['scorecard'] if r['configuration']==group['configuration']]
        assert sorted(r['seed'] for r in values)==[42,2026,3407]
        gains=np.asarray([r['selection_gain'] for r in values],dtype=float)
        assert np.isclose(gains.mean(),group['mean_selection_gain'],atol=1e-15,rtol=0)
        assert np.isclose(gains.std(ddof=1),group['sample_std_selection_gain'],atol=1e-15,rtol=0)
    expected_winner=sorted(elig,key=lambda r:(-r['mean_selection_gain'],r['sample_std_selection_gain'],r['parameters'],r['configuration']))
    if expected_winner:assert DLREP['configuration_id']==expected_winner[0]['configuration'] and DLREP['seed']==42 and DLREP['no_ensemble'] and DLREP['no_train_plus_validation_refit']
print('PASS: DL 제한 조합·8개 감사재사용·유효 신규',len(valid_dl),'건; 낮은 정상 점수 제외 없음')
'''),
md('## 3. ML 네 설정·실제 관측 집단·설정/수렴 재시도\n조건별 모델8개가 기본이며 실제 시도 수와 수렴/기술 재시도를 분리합니다. 기술 검사를 통과한 모든 설정이 대표 선정에 남아 있어야 합니다.'),
code(r'''
allowed_ml=['lr_C1','lr_C01','hgb_L15','hgb_L31'];classifier_count=0;valid_ml=[]
if ML:
    assert ML['no_low_score_exclusions'] is True
    assert [r['configuration_id'] for r in ML['scorecard']]==allowed_ml
for cid in allowed_ml:
    folders=list((ROOT/'runs/ml'/cid).glob('attempt_*'));assert len(folders)<=3
    for folder in folders:
        fits=read(folder/'fit_attempts.json',[]);classifier_count+=len(fits)
        for condition in [0,1]:
            local=[r for r in fits if r['condition']==condition]
            assert len(local)<=2
            if local:
                assert local[0]['fit_label']=='initial'
                assert local[0]['max_iter']==(1000 if cid.startswith('lr') else 200)
            if len(local)==2:
                assert cid.startswith('lr') and local[0]['status']=='convergence_warning'
                assert local[1]['fit_label']=='authorized convergence retry' and local[1]['max_iter']==3000
        s=read(folder/'summary.json',{});checks=read(folder/'technical_checks.json',{});reload=read(folder/'fresh_reload_verification.json',{})
        if s.get('status')!='passed':continue
        selected=next((r for r in ML.get('scorecard',[]) if r['configuration_id']==cid and r['eligible'] and r['selected_attempt']==folder.name),None)
        if selected is None:continue
        stem={'lr_C1':'20_ml_lr_C1','lr_C01':'21_ml_lr_C01','hgb_L15':'22_ml_hgb_L15','hgb_L31':'23_ml_hgb_L31'}[cid]
        matching_logs=[l for lp,l in all_logs if Path(l['source_notebook']).stem==stem and Path(l['executed_notebook']).name==stem+'.'+folder.name+'.ipynb' and l['status']=='passed']
        assert len(matching_logs)==1 and len(matching_logs[0]['cells'])==10
        assert all(not c.get('error') for c in matching_logs[0]['cells'])
        assert s['configuration_id']==cid and s['seed']==42 and s['input_features']==91 and s['final_test_customers']==0
        assert checks['observed_condition_only_training'] and checks['no_counterfactual_labels_created'] and checks['no_preprocessing_refit_or_new_features']
        assert checks['global_selected']==12002 and checks['technical_validity_not_score_threshold']
        assert s['validity']['eligible'] is True and s['validity']['excluded'] is False
        assert set(s['head_measurements'])=={'0','1'} and sum(h['training_customers'] for h in s['head_measurements'].values())==120023
        assert reload['status']=='passed' and reload['max_abs_prediction_error']<=1e-12 and reload['no_fit_called'] is True
        for head,a in s['model_artifacts'].items():
            assert head in ['p0','p1'] and sha(a['path'])==a['sha256']
            params=a['parameters'];assert params['random_state']==42 and params['class_weight'] is None and params['warm_start'] is False
            if cid.startswith('lr'):
                assert params['C']==(1. if cid=='lr_C1' else .1) and params['solver']=='lbfgs' and params['l1_ratio']==0
                assert params['tol']==1e-4 and params['max_iter'] in [1000,3000]
                if params['max_iter']==3000:assert any(f['condition']==int(head[-1]) and f['fit_label']=='authorized convergence retry' for f in fits)
            else:
                assert params['max_leaf_nodes']==(15 if cid=='hgb_L15' else 31)
                for name,expected in {'loss':'log_loss','learning_rate':.05,'max_iter':200,'min_samples_leaf':50,'l2_regularization':1.,'max_features':1.,'categorical_features':None,'early_stopping':False}.items():assert params[name]==expected
                assert a['n_iter']==200
        valid_ml.append(cid)
        assert any(r['configuration_id']==cid and r['eligible'] for r in ML.get('scorecard',[]))
assert len(valid_ml)==len(set(valid_ml))<=4
if ML:
    assert ML['actual_classifier_fit_attempts']==classifier_count
    eligible=[r for r in ML['scorecard'] if r['eligible']]
    if eligible:assert MLREP['configuration_id']==sorted(eligible,key=lambda r:(-r['selection_gain_pp'],r['tie_order']))[0]['configuration_id']
assert len(admissions)>=len(valid_dl)+classifier_count
if classifier_count:
    assert DLREP.get('status')=='passed'
    selected_time=datetime.fromisoformat(DLREP['selected_utc'])
    for event in admissions:
        if str(event['fit_label']).startswith('p'):assert datetime.fromisoformat(event['at_utc'])>=selected_time
print('PASS: ML 유효설정',len(valid_ml),'실제 분류모델 fit',classifier_count,'건; 관측조건/설정/저장 재로딩 확인')
'''),
md('## 4. freeze 선행·테스트·부트스트랩\n모델·전처리·분할·코드·seed/구간/주차이가 평가 전에 고정됐는지 확인합니다. 대표가 없거나 필수 검사가 실패했다면 비교 미수행으로 남깁니다.'),
code(r'''
both=DLREP.get('status')=='passed' and MLREP.get('status')=='passed'
comparison_performed=test.get('status')=='passed'
assert not comparison_performed or both
test_checks={'both_valid_representatives':both,'final_comparison_performed':comparison_performed,'bootstrap_complete':False}
if comparison_performed:
    assert FREEZE['status']=='frozen' and FREEZE['dl']['seed']==42
    assert FREEZE['bootstrap']['seed']==20261105 and FREEZE['bootstrap']['replicates']==2000 and FREEZE['bootstrap']['confidence']==.95 and FREEZE['bootstrap']['interval']=='percentile'
    assert FREEZE['bootstrap']['primary_contrast']=='DL selection_gain minus ML selection_gain'
    assert FREEZE['test_inputs_prepared_before_freeze'] is False and FREEZE['test_evaluated_before_freeze'] is False
    freeze_sha=sha(ROOT/'freeze_manifest.json');assert test['freeze_sha256']==freeze_sha
    assert freeze_sha==(ROOT/'freeze_manifest.sha256').read_text(encoding='ascii').strip()
    assert sha(ROOT/'protocol.json')==FREEZE['protocol_sha256']
    for name,expected in FREEZE['representative_evidence'].items():assert sha(ROOT/name)==expected
    frozen_at=datetime.fromisoformat(FREEZE['frozen_at_utc'])
    assert all(datetime.fromisoformat(e['at_utc'])<=frozen_at for e in admissions)
    for relative,expected in FREEZE['code_version']['files_sha256'].items():assert sha(ROOT/relative)==expected
    assert sha(FREEZE['dl']['checkpoint_path'])==FREEZE['dl']['checkpoint_sha256']
    for head in ['p0','p1']:assert sha(FREEZE['ml']['model_paths'][head])==FREEZE['ml']['model_sha256'][head]
    successful_source=Path(test.get('source_notebook',ROOT/'notebooks/45_final_test.ipynb'))
    assert successful_source.stem in ['45_final_test','46_final_test_repair']
    if test.get('source_sha256'):assert sha(successful_source)==test['source_sha256']
    actual_attempt=str(test.get('attempt','001'))
    matching_evaluation_logs=[l for lp,l in all_logs if Path(l['source_notebook']).resolve()==successful_source.resolve() and Path(l['executed_notebook']).name==successful_source.stem+'.attempt_'+actual_attempt+'.ipynb' and l['status']=='passed']
    assert len(matching_evaluation_logs)==1 and len(matching_evaluation_logs[0]['cells'])==6
    if successful_source.stem=='46_final_test_repair':
        assert actual_attempt=='002' and evaluation_repair['status']=='passed'
        assert sha(test['repair_metadata_path'])==test['repair_metadata_sha256']
        assert sha(successful_source)==evaluation_repair['repair_source_sha256']
        assert evaluation_repair['freeze_sha256']==freeze_sha and evaluation_repair['original_frozen_code_files_unchanged'] is True
        assert evaluation_repair['legacy_registered_name']=='IncrementalValue>factual_bce'
        assert evaluation_repair['full_validation_max_abs_error']<=1e-6 and test['validation_reload_max_abs_error_before_test']<=1e-6
        assert evaluation_repair['new_fit_calls']==0 and evaluation_repair['no_model_weight_or_feature_or_seed_or_selection_policy_change'] is True
        assert evaluation_repair['first_failure_before_any_test_prediction_or_score'] is True
        assert evaluation_repair['frozen_DL_checkpoint_sha256']==FREEZE['dl']['checkpoint_sha256']
        failed=read(evaluation_repair['failed_original_execution_log'])
        assert failed['status']=='failed' and failed['cells'][-1]['index']==5 and failed['cells'][-1]['error'] is True
        assert not (ROOT/'final_evaluation/attempt_001/final_predictions.npz').exists()
        assert not (ROOT/'final_evaluation/attempt_001/results.json').exists()
        test_checks['technical_evaluation_repair']='legacy compile-loss alias only; original freeze24files preserved; cached validation agreement before first test prediction'
        test_checks['successful_evaluation_source']=successful_source.name
    assert test['test_customers']==40008 and test['selected_customers']==12002
    assert all(r['selected']==12002 for r in test['rows']) and len(test['rows'])==2
    assert all(np.isclose(r['selection_gain'],r['uplift_at_30']-r['whole_population_uplift'],atol=1e-12,rtol=0) for r in test['rows'])
    assert np.isclose(test['primary_difference'],test['rows'][0]['selection_gain']-test['rows'][1]['selection_gain'],atol=1e-12,rtol=0)
    assert FREEZE['evaluation']['overall_effect_source']=='actual fixed test cohort, recomputed on test'
    assert test['no_training_or_model_reselection'] and sha(test['prediction_path'])==test['prediction_sha256']
    assert datetime.fromisoformat(test['completed_kst'])>=datetime.fromisoformat(FREEZE['frozen_at_kst'])
    input_pointer=read(ROOT/'test_input_pointer.json');input_meta=read(Path(input_pointer['folder'])/'manifest.json')
    assert input_pointer['freeze_sha256']==freeze_sha and input_meta['test_customers']==40008 and input_meta['preprocessing_refit'] is False
    assert input_meta['development_customers_included']==0 and input_meta['preprocessing_fit_calls']==0
    assert input_meta['reference_comparison_max_abs_error']<=1e-6
    assert input_meta['raw_rows_scanned']==45786568
    if bootstrap.get('status')=='passed':
        assert bootstrap['freeze_sha256']==freeze_sha and bootstrap['bootstrap_seed']==20261105 and bootstrap['replicates_requested']==2000
        assert bootstrap['confidence']==.95 and bootstrap['interval']=='percentile' and bootstrap['primary_contrast']=='DL selection_gain minus ML selection_gain'
        assert bootstrap['valid_replicates']+bootstrap['zero_denominator_replicates']==2000
        assert bootstrap['no_new_training_or_model_selection'] is True
        sample=pd.read_csv(Path(boot_pointer['folder'])/'bootstrap_aggregate_samples.csv')
        assert len(sample)==bootstrap['valid_replicates']
        np.testing.assert_allclose(sample.DL_gain_minus_ML_gain,sample.DL_selection_gain-sample.ML_selection_gain,atol=1e-12,rtol=0)
        np.testing.assert_allclose(sample.DL_whole_effect,sample.ML_whole_effect,atol=1e-12,rtol=0)
        for row in bootstrap['intervals']:
            lo,hi=np.percentile(sample[row['metric']],[2.5,97.5])*100
            assert np.isclose(lo,row['lower_95_pp'],atol=1e-10) and np.isclose(hi,row['upper_95_pp'],atol=1e-10)
        test_checks['bootstrap_complete']=bootstrap['valid_replicates']==2000 and bootstrap['zero_denominator_replicates']==0
print('freeze·고정 테스트·paired bootstrap 검사:',test_checks)
'''),
md('## 5. 실제 실행 셀·출력 개인정보·허용 코드 검사\n완료/실패 노트북 출력에는 고객ID·원본 고객 행·대용량 배열이 없어야 합니다. 무제한 배열 출력은 실제 AST 호출을 검사하며 검사 자신의 문자열을 오탐하지 않습니다. 고객ID는 메모리에서 대조하고 출력하지 않습니다.'),
code(r'''
INPUTS=(ROOT/P['inputs']).resolve()
with np.load(INPUTS/'customers.npz',allow_pickle=False) as d:customer_ids=set(map(str,d['client_id']))
input_pointer=read(ROOT/'test_input_pointer.json',{})
if input_pointer.get('status')=='passed':
    assert FREEZE.get('status')=='frozen'
    with np.load(Path(input_pointer['folder'])/'customers.npz',allow_pickle=False) as d:customer_ids.update(map(str,d['client_id']))
privacy=[]
for path in sorted((ROOT/'executed').glob('*.ipynb')):
    book=nf.read(path,4);nf.validate(book);texts=[]
    for cell in book.cells:
        if cell.cell_type!='code':continue
        for node in ast.walk(ast.parse(cell.source)):
            if isinstance(node,ast.Call) and isinstance(node.func,ast.Attribute) and node.func.attr=='set_printoptions':
                assert not any(k.arg=='threshold' and isinstance(k.value,ast.Attribute) and k.value.attr=='inf' for k in node.keywords)
        for out in cell.outputs:
            if out.output_type=='stream':texts.append(out.get('text',''))
            elif out.output_type in ['display_data','execute_result']:
                texts.extend(v if isinstance(v,str) else json.dumps(v) for k,v in out.get('data',{}).items() if k in ['text/plain','text/html','application/json'])
            elif out.output_type=='error':texts.extend(out.get('traceback',[]))
    text='\n'.join(texts);tokens=set(re.findall(r'(?<![0-9a-f])[0-9a-f]{10}(?![0-9a-f])',text))
    assert not tokens.intersection(customer_ids),'Customer identifiers found in notebook output: '+path.name
    assert not re.search(r'array\(\[\[|client_id\s+p0\s+p1',text),'Raw-row/array output pattern: '+path.name
    privacy.append({'notebook':path.name,'status':'passed','exact_customer_identifier_matches':0,'raw_row_or_large_array_pattern_matches':0})
for path,log in all_logs:
    if log['status']!='passed':continue
    source=Path(log['source_notebook']);executed=nf.read(log['executed_notebook'],4)
    code_cells=[c for c in executed.cells if c.cell_type=='code']
    assert all(c.execution_count is not None and not any(o.output_type=='error' for o in c.outputs) for c in code_cells)
    assert len(code_cells)==len(log['cells']) and all(not c.get('error') for c in log['cells'])
    assert log['source_sha256']==log['source_sha256_at_end']
    # Older failed checker attempts may have a superseded source hash; successful final attempts must match current source.
    later_success=[l for p,l in all_logs if l['source_notebook']==log['source_notebook'] and l['status']=='passed']
    if log is later_success[-1]:assert sha(source)==log['source_sha256']
print('PASS: 실제 완료 셀·노트북 출력privacy·무제한 실제출력 호출 검사',len(privacy),'노트북')
'''),
md('## 6. 완료 판정과 인계\n요청 단계가 일부 기술적으로 미완료이면 completed_with_limitations로 기록합니다. 두 유효 대표가 없으면 최종 비교를 수행하지 않았음을 명시합니다. 추가 학습·PPT를 시작하지 않습니다.'),
code(r'''
scope_complete=len(valid_dl)==4 and len(valid_ml)==4 and comparison_performed and test_checks['bootstrap_complete']
status='passed' if scope_complete else 'completed_with_limitations'
checks={'status':status,'scope':'authorized DL finalist, limited ML, frozen final test and handoff','source_commit_read':P['source_commit'],
        'task_start_kst':P['task_start_kst'],'common_new_fit_deadline_kst':P['new_training_deadline_kst'],'common_six_hour_budget_seconds':21600,
        'all_admissions_before_common_deadline':True,'fit_admission_count':len(admissions),
        'new_DL_valid_completions':len(valid_dl),'DL_allowed_combinations':[list(x) for x in sorted(allowed)],'DL_audited_reused_results':8,
        'ML_valid_configurations':valid_ml,'ML_actual_classifier_fit_attempts':classifier_count,'normal_low_scores_excluded':False,
        'technical_or_incomplete_DL_exclusions':DL.get('technical_exclusions_or_incomplete',[]),'technical_or_incomplete_ML_exclusions':ML.get('excluded_configurations',[]),
        'final_test_checks':test_checks,'final_test_comparison_completed':comparison_performed,'final_comparison_blocked_reason':None if comparison_performed else ('Both valid representatives were not available' if not both else 'Final test technical gates/execution incomplete; inspect preserved pointer/logs'),'no_final_comparison_without_both_valid_representatives':True,
        'required_bootstrap_seed':20261105,'required_interval':'95% percentile','required_primary_contrast':'DL selection_gain minus ML selection_gain',
        'output_privacy_checks':privacy,'no_training_or_prediction_in_this_notebook':True,'no_tensorflow_imported':'tensorflow' not in sys.modules,
        'no_large_raw_reaudit_or_training_BCE_recomputation':True,'PPT_excluded':True,
        'metadata_failed_attempts':[{'source':Path(l['source_notebook']).name,'executed':Path(l['executed_notebook']).name,'status':l['status'],'local_log':str(p)} for p,l in all_logs if l['status']!='passed' and not re.match(r'(1[0-3]_train_|2[0-3]_ml_)',Path(l['source_notebook']).stem)],
        'result_files_sha256':{name:sha(ROOT/name) for name in ['RESULTS.md','FINAL_RESULTS.md','HANDOFF_DATA.json','execution_manifest.json','cost_summary.json'] if (ROOT/name).is_file()},
        'completed_utc':datetime.now(timezone.utc).isoformat()}
assert checks['no_tensorflow_imported']
write(ROOT/'completion_checks.json',checks)
print('완료 검사:',status,'신규DL',len(valid_dl),'/4; ML',len(valid_ml),'/4; 최종비교',comparison_performed,'bootstrap',test_checks['bootstrap_complete'])
print('추가 학습·후보 변경·PPT 없이 로컬/원격 보고서와 인계로 종료합니다.')
''')])
print('Prepared90_final_report and95_completion_checks sources only; no execution.')
