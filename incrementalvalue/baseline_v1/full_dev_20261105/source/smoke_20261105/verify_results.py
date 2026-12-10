"""Fresh-process checkpoint reload and actual input/metric integrity checks."""
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd

base=Path(__file__).resolve().parent
root=base.parents[1]
sys.path.insert(0,str(base/'code'))
from train_smoke import load_checkpoint
from metrics import evaluate

data=np.load(base/'inputs/customers.npz',allow_pickle=False)
seq=np.load(base/'inputs/sequence.npy',mmap_mode='r')
meta=json.loads((base/'inputs/manifest.json').read_text(encoding='utf-8'))
split_path=root/'.local/incrementalvalue_inputs/project_inputs/customer_split.csv'
split=pd.read_csv(split_path,dtype=str).set_index('client_id').split
ids=data['client_id'];tr=data['is_train'];va=~tr
assert len(ids)==2500 and tr.sum()==2000 and va.sum()==500 and len(set(ids))==2500
assert (split.loc[ids[tr]]=='train').all() and (split.loc[ids[va]]=='validation').all()
assert not set(ids).intersection(split.index[split.eq('test')])
assert hashlib.sha256(split_path.read_bytes()).hexdigest()==meta['split_sha256']
names=meta['static_features']+meta['sequence_features']
forbidden=['first_issue','first_redeem','quantity','netto','trn_sum','recent7','recent90','level_3','level_4','vendor','segment']
assert not any(w in n for w in forbidden for n in names)
assert not any(n in ['target','treatment_flg','client_id','transaction_id','brand_id','store_id'] for n in names)
assert len(set(meta['static_features']))==len(meta['static_features'])
assert len(set(meta['sequence_features']))==len(meta['sequence_features'])
lengths=data['lengths'];real=np.arange(60)[None,:]<lengths[:,None]
assert np.isfinite(data['static']).all() and np.isfinite(seq).all()
assert (seq[~real]==0).all()
for x,ns in [(data['static'],meta['static_features']),(seq[real],meta['sequence_features'])]:
    idx=[i for i,n in enumerate(ns) if n.startswith('category_share_')]
    assert np.allclose(x[...,idx].sum(axis=-1),1.,atol=1e-6)
scaled=[meta['static_features'].index(n) for n in meta['static_scaled_columns']]
assert np.abs(data['static'][tr][:,scaled].mean(axis=0)).max()<1e-4
scaled_seq=[meta['sequence_features'].index(n) for n in meta['sequence_scaled_columns']]
assert np.abs(seq[real & tr[:,None]][:,scaled_seq].mean(axis=0)).max()<1e-4
model_results={}
for name in ['mlp','gru']:
    folder=base/'runs'/name
    model=load_checkpoint(folder/'best.keras')
    x=[np.asarray(seq[va]),lengths[va],data['static'][va]] if name=='gru' else data['static'][va]
    predictions=model.predict(x,batch_size=64,verbose=0)
    with np.load(folder/'validation_predictions.npz',allow_pickle=False) as saved:
        expected=np.column_stack([saved['p0'],saved['p1']])
        assert np.array_equal(saved['client_id'],ids[va])
        err=float(np.abs(predictions-expected).max())
        assert np.allclose(predictions,expected,atol=1e-6,rtol=1e-6)
    score=evaluate(ids[va],data['treatment'][va],data['target'][va],predictions[:,1]-predictions[:,0])
    # Independent reference calculation of overall selection and factual purchase rates.
    order=sorted(range(500),key=lambda i:(-float(predictions[i,1]-predictions[i,0]),hashlib.sha256(('IncrementalValue-tie-v1:'+str(ids[va][i])).encode()).hexdigest(),str(ids[va][i])))[:150]
    t=data['treatment'][va][order];y=data['target'][va][order]
    manual=float(y[t==1].mean()-y[t==0].mean())
    assert score['selected']==150 and score['uplift_at_30']==manual
    model_results[name]={'fresh_process_reload_max_abs_error':err,'overall_metric_manual_check':'passed',
                         'selected_treated_buyers':int(y[t==1].sum()),'selected_control_buyers':int(y[t==0].sum()),**score}
out={'status':'passed','input_checks':['fixed split hash','2000 train and 500 validation','zero final test customers','forbidden variables absent','unique feature names','finite arrays','zero padded inputs','category shares sum to one','training scaled means near zero'],
     'models':model_results,'sequence_shape':list(seq.shape),'static_shape':list(data['static'].shape),
     'selected_train_ids_sha256':hashlib.sha256('\n'.join(ids[tr]).encode()).hexdigest(),
     'selected_validation_ids_sha256':hashlib.sha256('\n'.join(ids[va]).encode()).hexdigest()}
dest=base/'verification.json';assert not dest.exists()
dest.write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(out,ensure_ascii=False,indent=2))
