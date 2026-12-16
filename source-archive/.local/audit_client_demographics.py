from pathlib import Path
import json
import numpy as np
import pandas as pd

root=Path(__file__).resolve().parents[1]
c=pd.read_csv(root/'data/raw/clients.csv',dtype=str)
labels=pd.read_csv(root/'data/raw/uplift_train.csv',usecols=['client_id'],dtype=str)
split=pd.read_csv(root/'.local/incrementalvalue_inputs/project_inputs/customer_split.csv',dtype=str)
assert not c.client_id.duplicated().any()
assert not split.client_id.duplicated().any()
out={'sources':['data/raw/clients.csv','data/raw/uplift_train.csv','.local/incrementalvalue_inputs/project_inputs/customer_split.csv'],'duplicate_client_ids':int(c.client_id.duplicated().sum()),'populations':{}}
for name, df in [('all_clients',c),('labeled_clients',c[c.client_id.isin(labels.client_id)]),('training_clients',c[c.client_id.isin(split.loc[split.split.eq('train'),'client_id'])])]:
    a=pd.to_numeric(df.age,errors='coerce')
    finite=a.notna() & np.isfinite(a)
    result={'customers':len(df),'age':{'missing_original':int(df.age.isna().sum()),'non_numeric':int((df.age.notna()&a.isna()).sum()),'non_finite':int((a.notna()&~np.isfinite(a)).sum()),'negative':int(a.lt(0).sum()),'zero':int(a.eq(0).sum()),'fractional':int((finite & a.sub(a.round()).abs().gt(1e-8)).sum()),'quantiles':a[finite].quantile([0,.01,.05,.25,.5,.75,.95,.99,1]).to_dict(),'counts_below_19':{str(k):int(v) for k,v in a[a.lt(19)].value_counts().sort_index().items()},'counts_above_89':{str(k):int(v) for k,v in a[a.gt(89)].value_counts().sort_index().items()},'range_candidates':{str(hi):{'outside_1_to_upper_or_missing':int((~finite|a.lt(1)|a.gt(hi)).sum()),'median_inside':float(a[finite&a.between(1,hi)].median())} for hi in [100,110,120]}},'gender':{'missing':int(df.gender.isna().sum()),'counts':df.gender.value_counts(dropna=False).to_dict(),'whitespace_affected':int((df.gender.notna()&df.gender.ne(df.gender.str.strip())).sum())}}
    out['populations'][name]=result
dest=root/'.local/client_demographics_audit_20261105.json'
dest.write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(out,ensure_ascii=False,indent=2))
