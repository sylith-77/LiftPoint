from pathlib import Path
import nbformat as nf
root=Path(__file__).resolve().parents[1]
cells=[nf.v4.new_markdown_cell('# 81. 저장 checkpoint의 실제 학습 epoch 확인\n\n모델을 추가로 학습하거나 재로딩하지 않고 .keras 아카이브에 저장된 Adam optimizer step을 읽습니다. 학습 고객120,023명·batch64이면 epoch당1,876 updates입니다. MLP3epoch=5,628, GRU5epoch=9,380인지 확인합니다. 이는 저장 파일이 p5 기록에서 선택한 실제 epoch의 파일이라는 추가 증거입니다.'),nf.v4.new_code_cell('''from pathlib import Path
import json,hashlib,zipfile,io
import h5py
import pandas as pd
from IPython.display import display
ROOT=next(p for p in [Path.cwd(),*Path.cwd().parents] if p.name=='restart_v1_seed42_20261105')
old=ROOT.parent/'restart_v1_full_20261105'
evidence=[]
for name,epoch in [('mlp',3),('gru',5)]:
    path=old/'runs/observation'/name/'best.keras'
    with zipfile.ZipFile(path) as archive:
        with h5py.File(io.BytesIO(archive.read('model.weights.h5')),'r') as weights:
            step=int(weights['optimizer/vars/0'][()])
    batches=(120023+64-1)//64
    assert batches==1876 and step==batches*epoch
    evidence.append({'model':name,'stored_optimizer_iterations':step,'batches_per_epoch':batches,'checkpoint_epoch':epoch,'model_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'status':'passed'})
(ROOT/'reuse/checkpoint_step_evidence.json').write_text(json.dumps({'status':'passed','new_optimizer_updates':0,'checks':evidence},indent=2),encoding='utf-8')
display(pd.DataFrame(evidence))
print('PASS: 기존 저장 checkpoint의 실제 epoch 일치; 새 업데이트0')''')]
nb=nf.v4.new_notebook(cells=cells,metadata={'kernelspec':{'name':'incrementalvalue-comparison','display_name':'Incremental Value comparison (Python 3.12.6)','language':'python'},'language_info':{'name':'python','version':'3.12.6'}})
nf.write(nb,root/'notebooks/81_checkpoint_epoch_evidence.ipynb')
