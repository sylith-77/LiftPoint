"""Author a record-only, deterministic SVG export notebook; do not execute it."""
from pathlib import Path
import ast
import nbformat as nf

root=Path(__file__).resolve().parent/'restart_v1_tune1_20261105'
def md(s):return nf.v4.new_markdown_cell(s)
def code(s):return nf.v4.new_code_cell(s)
cells=[md('''# 96. 공유용 벡터 학습곡선 — 기존 기록을 SVG로 추가 저장

기본 비교·첫 튜닝의 완료된 **집계JSON과 epoch 기록만** 읽습니다. Matplotlib으로 기존 PNG와 같은 내용의 SVG5개를 추가합니다. 모델·입력·전처리·지표 수치를 변경하지 않고, 학습·TensorFlow·새 예측·새 평가를 실행하지 않습니다.

기존 PNG·학습/집계 노트북 원문·README·수치 파일은 그대로 보존합니다. SVG는 UTF-8 XML 텍스트라 개별 바이너리 blob 대신 일괄 tree에 포함할 수 있습니다. Date 메타데이터를 제거하고 svg.hashsalt를 고정해 같은 기록·환경에서 내용이 결정적으로 재현되도록 합니다.'''),
md('''## 1. 완료 결과·환경·원본 파일 지문 확인

확인: 기본7개 결과·첫 튜닝8구성/신규6회 완료, final test0. 데이터는 기존 작은 JSON 기록만 읽으며 고객 행·예측 배열을 불러오지 않습니다. 이 단계의 SHA는 출력하지 않을 데이터나 비밀값이 아니라 공유 산출물의 파일 지문입니다.'''),
code('''from pathlib import Path
import sys,json,hashlib,platform,importlib.metadata
import xml.etree.ElementTree as ET
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
from IPython.display import display
candidates=[Path.cwd(),*Path.cwd().parents]
ROOT=next((p for p in candidates if (p/'comparison_config.json').is_file() and p.name=='restart_v1_tune1_20261105'),None)
if ROOT is None:
    ROOT=next(p/'.local/restart_v1_tune1_20261105' for p in candidates if (p/'.local/restart_v1_tune1_20261105/comparison_config.json').is_file())
BASE=ROOT.parent/'restart_v1_seed42_20261105'
def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
basic=read(BASE/'seed42_results.json');tuning=read(ROOT/'tuning_results.json')
assert basic['status']=='complete_seed42_baseline_only' and len(basic['rows'])==7
assert tuning['status']=='complete_first_tuning_seed42_only' and len(tuning['rows'])==8
assert tuning['new_training_runs']==6 and tuning['baseline_reused']==2
assert basic['seed']==tuning['seed']==42
assert basic['final_test_customers']==tuning['final_test_customers']==0
assert basic['input_sha256']==tuning['input_sha256']
protected=[BASE/p for p in ['seed42_learning_curves.png','seed42_effect_comparison.png','notebooks/90_results.ipynb','README.md','seed42_results.json','seed42_scorecard.csv','seed42_epoch_history.csv']]
protected += [ROOT/p for p in ['tuning_learning_curves.png','factorial_effects.png','factorial_changes.png','notebooks/90_results.ipynb','tuning_results.json','tuning_scorecard.csv','interactions.csv','tuning_epoch_history.csv']]
protected_before={str(p):sha(p) for p in protected}
matplotlib.rcParams['svg.hashsalt']='IncrementalValue-shareable-graphs-v1'
# Keep Matplotlib's vector font outlines for consistent viewing on other machines.
matplotlib.rcParams['svg.fonttype']='path'
exports=[]
def save_svg(fig,path):
    fig.savefig(path,format='svg',metadata={'Date':None,'Creator':'IncrementalValue deterministic SVG export'})
    plt.close(fig)
    data=path.read_text(encoding='utf-8')
    parsed=ET.fromstring(data)
    assert parsed.tag=='{http://www.w3.org/2000/svg}svg'
    assert '<dc:date>' not in data and 'data:image/' not in data
    assert 'IncrementalValue deterministic SVG export' in data
    row={'file':str(path),'bytes':path.stat().st_size,'sha256':sha(path),'format':'SVG UTF-8 XML','status':'passed'}
    exports.append(row);print(row)
print('Python:',platform.python_version(),'Matplotlib:',importlib.metadata.version('matplotlib'))
print('기본7개·튜닝8구성 기록 로드, 새 학습/예측/평가 0회')
print('SVG hashsalt:',matplotlib.rcParams['svg.hashsalt'],'Date metadata: None')'''),
md('''## 2. 기본 비교 학습곡선 7×3

기존 기본 비교90번과 같은 데이터·순서·축·범례를 사용합니다. MLP/GRU는 p5 최초 종료 구간만 자른 감사 재생이며, 그 뒤 p10 기록은 그리지 않습니다. 확인: seed42_learning_curves.svg 저장 PASS.'''),
code('''CFG=read(BASE/'comparison_config.json')
frame=pd.DataFrame(basic['rows']).set_index('model').loc[CFG['models']].reset_index()
histories={}
for name in CFG['models']:
    row=frame.set_index('model').loc[name]
    h=read(Path(basic['source_evidence'][name]['history']))
    h=[r for r in h if r['epoch']<=int(row.stop_epoch)]
    assert len(h)==int(row.stop_epoch) and all(r['selected']==12002 for r in h)
    assert h[int(row.best_epoch)-1]['uplift_at_30']*100==row.selected_effect_pp
    histories[name]=h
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
fig.tight_layout();save_svg(fig,BASE/'seed42_learning_curves.svg')'''),
md('''## 3. 기본 비교 효과 그림

선정군 효과·전체 검증 효과·선정 이득을 기존 성적표 값 그대로 구분합니다. 한 시드의 최고 검증점 그림이며 우승 선정이 아닙니다. 확인: seed42_effect_comparison.svg 저장 PASS.'''),
code('''fig,ax=plt.subplots(figsize=(11,5))
frame.set_index('model')[['selected_effect_pp','whole_effect_pp','selection_gain_pp']].plot.bar(ax=ax)
ax.set(ylabel='percentage points',xlabel='model',title='Single seed validation checkpoint results; no winner decision')
ax.legend(['Selected effect','Whole validation effect','Selection gain'],loc='upper center',bbox_to_anchor=(.5,-.32),ncol=3,frameon=False)
fig.set_size_inches(11,6.2)
fig.tight_layout();save_svg(fig,BASE/'seed42_effect_comparison.svg')'''),
md('''## 4. 첫 튜닝 학습곡선 8×3

기준·A·B·A+B 각각의 기록된 학습/검증 BCE·관측 효과·epoch 시간을 그대로 표시합니다. Dropout 구성의 학습 BCE는 당시 학습 모드의 값이고 검증은 Dropout 비활성화 상태입니다. 새로운 손실 재평가는 하지 않습니다. 확인: tuning_learning_curves.svg 저장 PASS.'''),
code('''MODEL_ORDER=['gru','mlp'];VARIANTS=['baseline','A','B','AB']
frame=pd.DataFrame(tuning['rows'])
histories={}
for name in MODEL_ORDER:
    for variant in VARIANTS:
        row=frame[(frame.model==name)&(frame.variant==variant)].iloc[0]
        h=read(Path(tuning['evidence'][name+'/'+variant]['history']))
        h=[r for r in h if r['epoch']<=int(row.stop_epoch)]
        assert len(h)==int(row.stop_epoch) and all(r['selected']==12002 for r in h)
        assert h[int(row.best_epoch)-1]['uplift_at_30']*100==row.selected_effect_pp
        histories[(name,variant)]=h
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
fig.tight_layout();save_svg(fig,ROOT/'tuning_learning_curves.svg')'''),
md('''## 5. 두 요인의 네 구성 효과

기존 반올림 전 선정군 효과(%p)를 그대로 사용합니다. 같은 모델 안에서 원래/축소 유닛과 Dropout없음/0.2의 조합을 구분합니다. 확인: factorial_effects.svg 저장 PASS.'''),
code('''fig,axes=plt.subplots(1,2,figsize=(12,5))
for ax,name in zip(axes,MODEL_ORDER):
    f=frame[frame.model==name].set_index('variant').loc[VARIANTS]
    ax.plot(['No dropout','Dropout 0.2'],[f.loc['baseline','selected_effect_pp'],f.loc['B','selected_effect_pp']],marker='o',label='Original units')
    ax.plot(['No dropout','Dropout 0.2'],[f.loc['A','selected_effect_pp'],f.loc['AB','selected_effect_pp']],marker='o',label='Reduced units')
    ax.set(title=name+' single-seed factorial exploration',ylabel='Selected effect (percentage points)');ax.legend()
fig.tight_layout();save_svg(fig,ROOT/'factorial_effects.svg')'''),
md('''## 6. 기준 대비 변화와 상호작용 그림

새 지표를 평가하지 않고 기존 집계의 A차이·B차이·A+B총변화·상호작용을 그대로 그립니다. 상호작용 양수와 A+B의 기준 향상은 다른 판단입니다. 확인: factorial_changes.svg 저장 PASS.'''),
code('''interaction_frame=pd.DataFrame(tuning['interactions'])
fig,ax=plt.subplots(figsize=(11,5))
interaction_frame.set_index('model')[['A_minus_baseline_pp','B_minus_baseline_pp','AB_minus_baseline_pp','interaction_pp']].plot.bar(ax=ax)
ax.axhline(0,color='black',linewidth=.7);ax.set(title='Changes and interaction: separate meanings',ylabel='percentage points',xlabel='model')
ax.legend(loc='upper center',bbox_to_anchor=(.5,-.22),ncol=2,frameon=False)
fig.set_size_inches(11,6);fig.tight_layout();save_svg(fig,ROOT/'factorial_changes.svg')'''),
md('''## 7. 원본 보존·SVG 개수·결정적 출력 확인

SVG5개는 원래 PNG/노트북/README/수치 파일을 수정하지 않은 추가 산출물입니다. SVG파일의 Date가 없고 hashsalt가 고정됐음을 확인했습니다. 이 노트북의 실행은 학습·예측·평가 횟수를 늘리지 않습니다.'''),
code('''assert len(exports)==5 and len({r['file'] for r in exports})==5
for path,expected in protected_before.items():assert sha(Path(path))==expected,'기존 파일 변경: '+path
assert all(r['status']=='passed' for r in exports)
display(pd.DataFrame(exports))
print('PASS: 기존 PNG·90번 원문·기본 README·수치 파일 보존; SVG UTF-8 XML5개 추가')
print('추가 학습0·TensorFlow0·새 예측0·새 평가0; 기존 집계 수치 변경0')''')]
n=nf.v4.new_notebook(cells=cells,metadata={'kernelspec':{'name':'incrementalvalue-comparison','display_name':'Incremental Value (Python 3.12.6)','language':'python'},'language_info':{'name':'python','version':'3.12.6'}})
nf.validate(n)
for c in n.cells:
    if c.cell_type=='code':ast.parse(c.source)
nf.write(n,root/'notebooks/96_shareable_graphs.ipynb')
print('Prepared without execution:',root/'notebooks/96_shareable_graphs.ipynb')
