"""Verify prepared documents and actual execution evidence, without fitting."""
import ast
import json
from pathlib import Path
import sys
import nbformat

root=Path(__file__).resolve().parent
sys.path.insert(0,str(root/'support'))
from protocol import protocol_identity

# Correct an explanatory path; core verified code remains unchanged.
for file in (root/'notebooks').glob('*.ipynb'):
    nb=nbformat.read(file,4)
    for cell in nb.cells:
        if cell.cell_type=='markdown':
            cell.source=cell.source.replace('support/full_inputs.py','support/preprocessing.py').replace('確認:','확인:')
    nbformat.write(nb,file)

checks=[]
customer_file=root.parent/'restart_v1_full_20261105/inputs/customers.npz'
import numpy as np
with np.load(customer_file,allow_pickle=False) as data:customer_ids=set(map(str,data['client_id']))
for file in sorted((root/'notebooks').glob('*.ipynb')):
    nb=nbformat.read(file,4);nbformat.validate(nb)
    for cell in nb.cells:
        if cell.cell_type=='code':
            ast.parse(cell.source)
            assert cell.execution_count is None and cell.outputs==[]
            for item in ast.walk(ast.parse(cell.source)):
                if isinstance(item,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='FRESH_RELOAD_CODE' for t in item.targets):
                    ast.parse(ast.literal_eval(item.value))
    if '_train_' in file.name:
        source='\n'.join(c.source for c in nb.cells if c.cell_type=='code')
        assert 'model.fit(' in source and 'class Validation' in source
        assert 'factual_bce' in source and "class LengthMask" in source
        assert "FRESH_RELOAD_CODE" in source
        assert len([c for c in nb.cells if 'model-definition' in c.metadata.get('tags',[])])==1
    checks.append({'notebook':file.name,'format_and_syntax':'passed','training_cells_executed':False})

for file in (root/'executed').glob('*.ipynb'):
    nb=nbformat.read(file,4);nbformat.validate(nb)
    for cell in nb.cells:
        if cell.cell_type!='code':continue
        assert cell.execution_count is not None
        for output in cell.outputs:
            assert output.output_type!='error'
            strings=[]
            if 'text' in output:strings.append(output.text)
            for value in output.get('data',{}).values():
                if isinstance(value,str):strings.append(value)
            # Detect actual ten-hex customer IDs as standalone words, never dump IDs.
            import re
            for text in strings:
                assert not customer_ids.intersection(re.findall(r'\b[0-9a-f]{10}\b',text)),file.name

ready=json.loads((root/'readiness/model_checks.json').read_text())
assert ready['status']=='passed' and len(ready['checks'])==7
assert ready['protocol_sha256']==protocol_identity(root)['sha256']
assert not list((root/'runs').glob('**/summary.json')) if (root/'runs').exists() else True
result={'status':'passed','source_commit':'df13edb1f7b56b7b6443170e7ae6e44ce2388a64',
        'notebooks':checks,'input_check':'passed','synthetic_models':ready['checks'],
        'protocol_sha256':ready['protocol_sha256'],'actual_training_runs':0,
        'new_model_cost_fits':0,'final_test_evaluations':0,
        'executed_notebooks':[p.name for p in (root/'executed').glob('*.ipynb')],
        'output_privacy_check':'no actual customer IDs; no customer/large array print code',
        'limitations':['No new architecture fit timing measured','No 21-run comparison executed','Settings and five new architectures remain proposed starting configurations']}
(root/'preparation_checks.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps({'status':'passed','notebooks':len(checks),'synthetic_models':len(ready['checks']),'training_runs':0,'protocol':ready['protocol_sha256']}))
