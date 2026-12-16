from pathlib import Path
import shutil,json
import nbformat as nf
base=Path(__file__).resolve().parent
old=base/'restart_v1_compare_20261105';root=base/'restart_v1_seed42_20261105'
for folder in ['support','notebooks','logs','readiness','source','reuse']:(root/folder).mkdir(parents=True,exist_ok=True)
for name in ['runtime.py','metrics.py','model_objects.py','protocol.py','execute_notebook.py']:
    shutil.copy2(old/'support'/name,root/'support'/name)
shutil.copytree(old/'jupyter/share',root/'jupyter/share',dirs_exist_ok=True)
shutil.copy2(old/'readiness/input_lock.json',root/'readiness/input_lock.json')
config=json.loads((old/'comparison_config.json').read_text())
config.update(status='authorized_seed42_baseline_only',experiment_id='baseline7_seed42_p5',seeds=[42],source_commit='ffce1f3f650f4384f785c8b89570408c34a9e802')
(root/'comparison_config.json').write_text(json.dumps(config,indent=2),encoding='utf-8')
for p in (old/'notebooks').glob('*.ipynb'):
    if not (p.name.startswith('1') or p.name=='00_model_readiness.ipynb'):continue
    nb=nf.read(p,4)
    for c in nb.cells:
        c.source=c.source.replace('restart_v1_compare_20261105','restart_v1_seed42_20261105')
        if c.cell_type=='markdown':
            c.source=c.source.replace('추천 patience=5는 아직 사용자 확정값이 아닙니다.','patience5·seed42 기본1회는 이번 사용자 확정 범위입니다. 추가 시드·별도 비용 측정은 실행하지 않습니다.')
            c.source=c.source.replace('`SEED`만 42 → 2026 → 3407로 바꾸고 **매번 커널을 재시작**하세요. 비용 확인은 PHASE="cost"·seed42·2epochs로 따로 실행합니다.','이번에는 SEED=42만 실행합니다. 비용은 기본 학습 중 함께 측정합니다.')
            c.source=c.source.replace('현재는 **실행 준비본**입니다.','이번 사용자 승인에 따라 seed42 기본 학습을 실행합니다.')
        else:
            c.execution_count=None;c.outputs=[]
    nf.write(nb,root/'notebooks'/p.name)
print(root)
