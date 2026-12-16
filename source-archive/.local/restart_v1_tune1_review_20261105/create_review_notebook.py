"""Author and execute an explanation notebook from existing epoch logs only."""
from pathlib import Path
import os
import nbformat as nf
from nbclient import NotebookClient
root=Path(__file__).resolve().parent
(root/'notebooks').mkdir(parents=True,exist_ok=True)
(root/'executed').mkdir(exist_ok=True)
cells=[nf.v4.new_markdown_cell('''# 첫 튜닝 결과 읽기 — 기존 학습곡선과 BCE

새 학습·모델 로딩·추론·고객별 평가 없이 저장된 epoch 기록만 읽습니다. GRU 기준/A와 MLP 기준/B를 비교합니다. 기준은 감사된 p5 최초 종료까지만 표시합니다. 별은 선정 효과 최고 epoch입니다. 점선은 검증 BCE이며 낮을수록 좋습니다. Dropout이 있는 MLP B의 학습 BCE는 Dropout이 활성화된 기록이라 기준과 같은 추론 조건에서 재계산한 손실이 아닙니다.'''),nf.v4.new_code_cell('''from pathlib import Path
import json
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display
PROJECT=Path.home() / 'Documents' / 'ChatGPT' / 'DL'
ROOT=PROJECT/'.local/restart_v1_tune1_review_20261105'
FULL=PROJECT/'.local/restart_v1_full_20261105/runs/observation'
TUNE=PROJECT/'.local/restart_v1_tune1_20261105/runs/tune1_seed42'
specs=[('GRU original',FULL/'gru',10),('GRU A: 16 units',TUNE/'gru/A/seed_42',17),
       ('MLP original',FULL/'mlp',8),('MLP B: dropout 0.2',TUNE/'mlp/B/seed_42',6)]
histories={}
for name,folder,stop in specs:
    h=pd.DataFrame(json.loads((folder/'history.json').read_text()))
    histories[name]=h[h.epoch.le(stop)].copy()
print('기존 epoch 기록만 로드: 학습0·모델추론0·새 평가0')'''),nf.v4.new_markdown_cell('''## 손실과 선정 효과를 나란히 읽기

각 행에서 파랑은 원래 기준, 주황은 이번 후보입니다. 왼쪽 학습 BCE는 학습 중 기록, 가운데 검증 BCE는 Dropout이 꺼진 경로의 기록입니다. 오른쪽은 검증 전체에서 상위12,002명을 선정한 효과입니다. 아래 비교는 두 지표의 최적 epoch가 다를 수 있음을 보여 줍니다.'''),nf.v4.new_code_cell('''fig,axes=plt.subplots(2,3,figsize=(15,7.2))
for row,names in enumerate([['GRU original','GRU A: 16 units'],['MLP original','MLP B: dropout 0.2']]):
    for name,color in zip(names,['tab:blue','tab:orange']):
        h=histories[name]
        axes[row,0].plot(h.epoch,h.loss,marker='o',markersize=3,color=color,label=name)
        axes[row,1].plot(h.epoch,h.val_loss,marker='o',markersize=3,color=color,label=name)
        axes[row,2].plot(h.epoch,100*h.uplift_at_30,marker='o',markersize=3,color=color,label=name)
        best=h.loc[h.uplift_at_30.idxmax()]
        axes[row,2].scatter(best.epoch,100*best.uplift_at_30,marker='*',s=170,color=color,zorder=5)
    for col,title in enumerate(['Logged training BCE (lower is better)','Validation BCE (lower is better)','Selected effect (higher is better)']):
        axes[row,col].set(xlabel='epoch',title=title)
        axes[row,col].legend(fontsize=8)
        axes[row,col].grid(alpha=.2)
    axes[row,0].set_ylabel('GRU' if row==0 else 'MLP: train dropout differs')
    axes[row,2].set_ylabel('percentage points')
fig.suptitle('Existing logs only | stars = saved uplift checkpoints | no new training or prediction',fontsize=12)
fig.tight_layout()
fig.savefig(ROOT/'focused_curves.png',dpi=160)
plt.show();plt.close(fig)
rows=[]
for name,h in histories.items():
    b=h.loc[h.uplift_at_30.idxmax()];v=h.loc[h.val_loss.idxmin()];last=h.iloc[-1]
    rows.append({'model':name,'best_effect_epoch':int(b.epoch),'effect_pp':100*b.uplift_at_30,
                 'best_train_bce':b.loss,'best_validation_bce':b.val_loss,
                 'minimum_val_bce_epoch':int(v.epoch),'minimum_val_bce':v.val_loss,
                 'stop_epoch':int(last.epoch),'end_train_bce':last.loss,'end_validation_bce':last.val_loss})
frame=pd.DataFrame(rows);display(frame)
frame.to_csv(ROOT/'curve_review.csv',index=False)
print('추가 시드와 두 번째 튜닝은 미실행. 추천은 아직 확정 실행 지시가 아닙니다.')''')]
nb=nf.v4.new_notebook(cells=cells,metadata={'kernelspec':{'name':'incrementalvalue-comparison','display_name':'Incremental Value comparison','language':'python'},'language_info':{'name':'python','version':'3.12.6'}})
nf.validate(nb);nf.write(nb,root/'notebooks/00_curve_review.ipynb')
os.environ['JUPYTER_PATH']=str(root.parent/'restart_v1_tune1_20261105/jupyter/share/jupyter')
os.environ['JUPYTER_RUNTIME_DIR']=str(root/'jupyter/runtime')
os.environ['IPYTHONDIR']=str(root/'jupyter/ipython')
os.environ['MPLCONFIGDIR']=str(root/'jupyter/matplotlib')
for key in ['JUPYTER_RUNTIME_DIR','IPYTHONDIR','MPLCONFIGDIR']:Path(os.environ[key]).mkdir(parents=True,exist_ok=True)
NotebookClient(nb,kernel_name='incrementalvalue-comparison',timeout=120,resources={'metadata':{'path':str(root)}}).execute()
nf.write(nb,root/'executed/00_curve_review.ipynb')
assert all(c.execution_count is not None and all(o.output_type!='error' for o in c.outputs) for c in nb.cells if c.cell_type=='code')
print('PASS: saved log explanation only:',root/'focused_curves.png')
