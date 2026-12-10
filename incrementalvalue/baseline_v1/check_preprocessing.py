"""Small synthetic checks. They do not measure real customer/model performance."""
import argparse
import io
import json
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from build_inputs import choose, customer, REF
from metrics import evaluate


def main():
    p=argparse.ArgumentParser();p.add_argument('--split',type=Path,required=True);a=p.parse_args()
    split=pd.read_csv(a.split,dtype=str)
    train=choose(split.loc[split.split.eq('train'),'client_id'],2)
    valid=choose(split.loc[split.split.eq('validation'),'client_id'],2)
    with tempfile.TemporaryDirectory() as temp:
        root=Path(temp);data=root/'raw';data.mkdir()
        ids=train+valid
        pd.DataFrame({'client_id':ids,'age':[-1,40,99,20],'gender':['F','M','U','F'],
                      'first_issue_date':['2099-01-01']*4,'first_redeem_date':['2099-01-01']*4}).to_csv(data/'clients.csv',index=False)
        pd.DataFrame({'product_id':['p1','p2','p3'],'level_2':['A','B',None],'brand_id':['known',None,None],
                      'is_own_trademark':[1,0,0]}).to_csv(data/'products.csv',index=False)
        records=[]
        for j,cid in enumerate(ids):
            for k,days in enumerate([10,10,40]):
                for product in [('p1' if cid in train else 'p2'),'p3']:
                    records.append({'client_id':cid,'transaction_id':f'{cid}-{k}',
                                    'transaction_datetime':str(REF-pd.Timedelta(days=days)),
                                    'store_id':'s1','product_id':product,'purchase_sum':100.,
                                    'regular_points_received':2.,'express_points_received':0.,
                                    'regular_points_spent':-10. if k<2 else 0.,'express_points_spent':0.,
                                    'product_quantity':999999})
        pd.DataFrame(records).sort_values('client_id').to_csv(data/'purchases.csv',index=False)
        pd.DataFrame({'client_id':ids,'treatment_flg':[0,1,0,1],'target':[0,1,1,0]}).to_csv(data/'uplift_train.csv',index=False)
        output=root/'inputs'
        subprocess.run([sys.executable,str(Path(__file__).with_name('build_inputs.py')),'--data-dir',str(data),
                        '--split',str(a.split),'--output',str(output),'--train-limit','2','--validation-limit','2'],check=True)
        manifest=json.loads((output/'manifest.json').read_text())
        arrays=np.load(output/'customers.npz');q=np.load(output/'sequence.npy')
        assert manifest['age_median']==40.
        assert manifest['training_observed_level2']==['A']
        assert 'category_share_B' not in manifest['sequence_features']
        assert arrays['lengths'].tolist()==[2]*4
        cats=[i for i,x in enumerate(manifest['sequence_features']) if x.startswith('category_share_')]
        assert np.allclose(q[:,:2,cats].sum(axis=-1),1.)
        assert (q[:,2:]==0).all()
        forbidden=['first_issue','first_redeem','quantity','netto','vendor','segment','alcohol','recent7','recent90']
        assert not any(x in n for x in forbidden for n in manifest['sequence_features']+manifest['static_features'])
        assert not manifest['final_test_included']
        amount_index=manifest['static_features'].index('amount_total')
        scaled_index=manifest['static_scaled_columns'].index('amount_total')
        restored_amount=arrays['static'][:,amount_index]*manifest['static_scaler_scale'][scaled_index]+manifest['static_scaler_mean'][scaled_index]
        assert np.allclose(restored_amount,300.)  # Three receipts, each repeated on two product rows.
        unseen_index=manifest['sequence_features'].index('category_share_UNSEEN')
        assert np.allclose(q[~arrays['is_train'],:2,unseen_index],.5)
        arrays.close()  # Windows keeps the NPZ open until explicitly closed.
        # Changing validation-only numeric values must not change any fitted state.
        c=pd.read_csv(data/'clients.csv',dtype={'client_id':str})
        c.loc[c.client_id.isin(valid),'age']=110
        c.to_csv(data/'clients.csv',index=False)
        v=pd.read_csv(data/'purchases.csv',dtype={'client_id':str})
        v.loc[v.client_id.isin(valid),'purchase_sum']=1000000.
        v.loc[v.client_id.isin(valid),'regular_points_received']=9999.
        v.to_csv(data/'purchases.csv',index=False)
        output2=root/'validation_changed'
        subprocess.run([sys.executable,str(Path(__file__).with_name('build_inputs.py')),'--data-dir',str(data),
                        '--split',str(a.split),'--output',str(output2),'--train-limit','2','--validation-limit','2'],check=True)
        second=json.loads((output2/'manifest.json').read_text())
        for field in ['age_median','training_observed_level2','static_scaler_mean','static_scaler_scale',
                      'sequence_scaler_mean','sequence_scaler_scale']:
            assert manifest[field]==second[field],field
    # Exercise a cutoff splitting a tie: 59 more-recent receipts plus 3 boundary receipts.
    rows=[]
    for i in range(63):
        t=REF-pd.Timedelta(hours=(i+1 if i<59 else 60 if i<62 else 100))
        rows.append({'client_id':'fixture','transaction_id':str(i),'transaction_datetime':t,
                     'store_id':'s','product_id':'p','purchase_sum':1.,'regular_points_received':0.,
                     'express_points_received':0.,'regular_points_spent':0.,'express_points_spent':0.,
                     '_cat':0,'_brand':'b','_own':1})
    frame=pd.DataFrame(rows)
    x,s,_=customer(frame,['category_share_A'])
    x2,s2,_=customer(frame.sample(frac=1,random_state=7),['category_share_A'])
    assert len(x)==60 and x[:,1].sum()==62 and s[0]==63
    assert np.isclose(x[0,-3],40/24) and x[0,-2]==0  # Gap from the truncated older receipt survives.
    assert np.allclose(x,x2) and np.allclose(s,s2)
    boundary=frame.iloc[:3].copy()
    boundary['transaction_datetime']=[REF-pd.Timedelta(days=n) for n in [29,30,60]]
    _,boundary_static,_=customer(boundary,['category_share_A'])
    assert np.allclose(boundary_static[-8:],[2,2,0,1,1,0,1,1])  # Start included: day 30 is recent; day 60 is previous.
    assert np.allclose([(REF-(REF-pd.Timedelta(hours=h))).total_seconds()/86400 for h in [12,24,36]],[.5,1,1.5])
    result=evaluate([str(i) for i in range(10)],[1,0,1,0,1,0,1,0,1,0],
                    [1,0,0,0,0,0,0,0,0,0],np.arange(10,0,-1))
    assert result['selected']==3 and result['uplift_at_30']==.5
    print(json.dumps({'status':'passed','scope':'synthetic preprocessing and metric checks only',
                      'checks':['train-only age/vocabulary/scalers (validation perturbation)','excluded inputs absent','receipt amount counted once through aggregation',
                                'timestamp ties retained and order invariant','padding zeros','60th-receipt boundary inclusion',
                                'fractional days','overall uplift calculation'],
                      'tensorflow_training_executed':False}))


if __name__=='__main__':main()

