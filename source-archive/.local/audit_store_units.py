from pathlib import Path
from collections import Counter
import json
import pandas as pd

root = Path(__file__).resolve().parents[1]
store_receipts, store_customers = Counter(), Counter()
customer_store_hist = Counter()
stats = dict(rows=0, receipts=0, customers=0, missing_store_rows=0,
             missing_store_receipts=0, single_receipt_customers=0,
             tied_time_groups=0, tied_time_receipts=0,
             tied_time_multistore_groups=0, adjacent_pairs=0,
             unambiguous_adjacent_pairs=0, unambiguous_store_changes=0)
carry = None
last_client = None

def process(df):
    if df.empty:
        return
    r = df.drop_duplicates(['client_id', 'transaction_id']).copy()
    stats['receipts'] += len(r)
    stats['missing_store_receipts'] += int(r.store_id.isna().sum())
    customer_sizes = r.groupby('client_id', sort=False).size()
    stats['customers'] += len(customer_sizes)
    stats['single_receipt_customers'] += int(customer_sizes.eq(1).sum())
    store_receipts.update(r.store_id.value_counts().to_dict())
    cs = r.dropna(subset=['store_id']).drop_duplicates(['client_id', 'store_id'])
    store_customers.update(cs.store_id.value_counts().to_dict())
    ns = cs.groupby('client_id', sort=False).size().reindex(customer_sizes.index, fill_value=0)
    customer_store_hist.update(ns.value_counts().to_dict())
    r = r.sort_values(['client_id', 'transaction_datetime', 'transaction_id'])
    tg = r.groupby(['client_id', 'transaction_datetime'], sort=False)
    ts = tg.size()
    stats['tied_time_groups'] += int(ts.gt(1).sum())
    stats['tied_time_receipts'] += int(ts[ts.gt(1)].sum())
    stats['tied_time_multistore_groups'] += int(tg.store_id.nunique().gt(1).sum())
    tied = r.duplicated(['client_id', 'transaction_datetime'], keep=False)
    same_client = r.client_id.eq(r.client_id.shift())
    valid = same_client & ~tied & ~tied.shift(fill_value=False) & r.store_id.notna() & r.store_id.shift().notna()
    stats['adjacent_pairs'] += int(same_client.sum())
    stats['unambiguous_adjacent_pairs'] += int(valid.sum())
    stats['unambiguous_store_changes'] += int((valid & r.store_id.ne(r.store_id.shift())).sum())

for i, df in enumerate(pd.read_csv(root/'data/raw/purchases.csv', usecols=['client_id','transaction_id','transaction_datetime','store_id'], dtype=str, chunksize=1_000_000)):
    assert df.client_id.is_monotonic_increasing
    assert last_client is None or df.client_id.iloc[0] >= last_client
    last_client = df.client_id.iloc[-1]
    stats['rows'] += len(df)
    stats['missing_store_rows'] += int(df.store_id.isna().sum())
    if carry is not None:
        df = pd.concat([carry,df], ignore_index=True)
    at_end = df.client_id.eq(df.client_id.iloc[-1])
    carry = df.loc[at_end].copy()
    process(df.loc[~at_end])
    if i % 10 == 0:
        print(f'Checked {stats["rows"]:,} rows',flush=True)
process(carry)
rs = pd.Series(store_receipts, dtype='int64')
cs = pd.Series(store_customers, dtype='int64')
out = dict(source='data/raw/purchases.csv', observed_stores=len(rs), **stats)
out['receipt_count_quantiles'] = rs.quantile([0,.25,.5,.75,.9,.99,1]).to_dict()
out['customer_count_quantiles'] = cs.quantile([0,.25,.5,.75,.9,.99,1]).to_dict()
out['rare_stores_by_receipts'] = {str(n): dict(stores=int(rs.lt(n).sum()),receipts=int(rs[rs.lt(n)].sum()),share=float(rs[rs.lt(n)].sum()/stats['receipts'])) for n in [10,100,1000]}
out['rare_stores_by_customers'] = {str(n):int(cs.lt(n).sum()) for n in [10,100,1000]}
out['customer_distinct_store_histogram'] = {str(k):int(v) for k,v in sorted(customer_store_hist.items())}
out['per_store'] = {str(s):dict(receipts=int(rs[s]),customers=int(cs[s])) for s in rs.index}
dest=root/'.local/store_audit_20261105.json'
dest.write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding='utf-8')
del out['per_store']
print(json.dumps(out,ensure_ascii=False,indent=2),flush=True)
