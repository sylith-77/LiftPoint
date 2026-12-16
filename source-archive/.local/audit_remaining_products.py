from pathlib import Path
from collections import Counter
import json
import pandas as pd
import numpy as np

root=Path(__file__).resolve().parents[1]
p=pd.read_csv(root/'data/raw/products.csv',dtype=str)
assert not p.product_id.duplicated().any()
freq=Counter()
vcustomers=Counter()
vreceipts=Counter()
mapping=p.set_index('product_id').vendor_id
carry=None
last=None
rows=0

def count_vendors(df):
    df=df.assign(vendor_id=df.product_id.map(mapping)).dropna(subset=['vendor_id'])
    vcustomers.update(df.drop_duplicates(['client_id','vendor_id']).vendor_id.value_counts().to_dict())
    vreceipts.update(df.drop_duplicates(['client_id','transaction_id','vendor_id']).vendor_id.value_counts().to_dict())

for i,df in enumerate(pd.read_csv(root/'data/raw/purchases.csv',usecols=['client_id','transaction_id','product_id'],dtype=str,chunksize=1_000_000)):
    assert df.client_id.is_monotonic_increasing
    assert last is None or df.client_id.iloc[0]>=last
    last=df.client_id.iloc[-1]
    rows+=len(df)
    freq.update(df.product_id.value_counts().to_dict())
    if carry is not None:
        df=pd.concat([carry,df],ignore_index=True)
    end=df.client_id.eq(df.client_id.iloc[-1])
    carry=df.loc[end].copy()
    count_vendors(df.loc[~end])
    if i%10==0:
        print(f'Checked {rows:,} rows',flush=True)
count_vendors(carry)
p['purchase_rows']=p.product_id.map(freq).fillna(0).astype('int64')
assert int(p.purchase_rows.sum())==rows
out=dict(product_count=len(p),purchase_rows=rows,unmatched_product_ids=len(set(freq)-set(p.product_id)),fields={},relationships={})
for field in ['is_own_trademark','is_alcohol','segment_id','vendor_id','netto']:
    grouped=p.groupby(field,dropna=True).purchase_rows.sum()
    info=dict(distinct_products=int(p[field].nunique()),distinct_observed=int(p.loc[p.purchase_rows.gt(0),field].nunique()),missing_products=int(p[field].isna().sum()),missing_purchase_rows=int(p.loc[p[field].isna(),'purchase_rows'].sum()))
    if field.startswith('is_'):
        info['values']={str(k):dict(products=int(p[field].eq(k).sum()),purchase_rows=int(p.loc[p[field].eq(k),'purchase_rows'].sum())) for k in p[field].dropna().unique()}
        info['mixed_level_2_groups']=int(p.dropna(subset=['level_2',field]).groupby('level_2')[field].nunique().gt(1).sum())
        info['mixed_level_4_groups']=int(p.dropna(subset=['level_4',field]).groupby('level_4')[field].nunique().gt(1).sum())
        info['mixed_brand_groups']=int(p.dropna(subset=['brand_id',field]).groupby('brand_id')[field].nunique().gt(1).sum())
    elif field in ['segment_id','vendor_id']:
        observed=grouped[grouped.gt(0)]
        info['purchase_row_quantiles']=observed.quantile([0,.25,.5,.75,.9,.99,1]).to_dict()
        info['rare_by_rows']={str(n):dict(codes=int(observed.lt(n).sum()),purchase_rows=int(observed[observed.lt(n)].sum())) for n in [100,1000]}
        if field=='vendor_id':
            cs=pd.Series(vcustomers,dtype='int64')
            info['customer_count_quantiles']=cs.quantile([0,.25,.5,.75,.9,.99,1]).to_dict()
            info['vendors_with_less_than_100_customers']=int(cs.lt(100).sum())
    else:
        s=pd.to_numeric(p[field],errors='coerce')
        info['non_numeric_products']=int((p[field].notna()&s.isna()).sum())
        info['zero_products']=int(s.eq(0).sum())
        info['negative_products']=int(s.lt(0).sum())
        info['zero_purchase_rows']=int(p.loc[s.eq(0),'purchase_rows'].sum())
        info['negative_purchase_rows']=int(p.loc[s.lt(0),'purchase_rows'].sum())
        info['product_quantiles']=s.quantile([0,.01,.25,.5,.75,.99,1]).to_dict()
        info['largest_examples']=p.assign(netto_numeric=s).nlargest(5,'netto_numeric')[['product_id','netto','level_2','purchase_rows']].to_dict('records')
        info['top_values_by_purchase_rows']=grouped.nlargest(10).to_dict()
    out['fields'][field]=info

for a,b in [('segment_id',x) for x in ['level_1','level_2','level_3','level_4','brand_id']]+[('vendor_id','brand_id'),('vendor_id','level_2')]:
    complete=p.dropna(subset=[a,b])
    ab=complete.groupby(a)[b].nunique()
    ba=complete.groupby(b)[a].nunique()
    out['relationships'][a+'__'+b]=dict(complete_products=len(complete),complete_purchase_rows=int(complete.purchase_rows.sum()),a_codes=len(ab),a_linked_to_multiple_b=int(ab.gt(1).sum()),max_b_per_a=int(ab.max()),b_codes=len(ba),b_linked_to_multiple_a=int(ba.gt(1).sum()),max_a_per_b=int(ba.max()))
dest=root/'.local/remaining_product_audit_20261105.json'
dest.write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(out,ensure_ascii=False,indent=2),flush=True)
