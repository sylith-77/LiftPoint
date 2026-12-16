import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
source = ROOT / 'data/raw/purchases.csv'
split_path = ROOT / '.local/incrementalvalue_inputs/project_inputs/customer_split.csv'
split_hash = hashlib.sha256(split_path.read_bytes()).hexdigest()
assert split_hash == 'e2a813ca3d73902f656aca44c9e6a548d7f783c2758ea0e6f0d12e972963d26e'
splits = pd.read_csv(split_path, dtype=str)
assert not splits.client_id.duplicated().any()
counts = {}
carry = None
last = None
rows = 0
def process(frame):
    result = frame.drop_duplicates(['client_id', 'transaction_id']).groupby('client_id').size()
    assert not any(k in counts for k in result.index)
    counts.update({k: int(v) for k, v in result.items()})

for i, frame in enumerate(pd.read_csv(source, usecols=['client_id', 'transaction_id'], dtype=str, chunksize=500_000)):
    assert not frame.isna().any().any()
    assert frame.client_id.is_monotonic_increasing
    assert last is None or frame.client_id.iloc[0] >= last
    last = frame.client_id.iloc[-1]
    rows += len(frame)
    if carry is not None:
        frame = pd.concat([carry, frame], ignore_index=True)
    final_client = frame.client_id.iloc[-1]
    carry = frame.loc[frame.client_id.eq(final_client)].copy()
    process(frame.loc[frame.client_id.ne(final_client)])
    if i % 20 == 0:
        print(f'Read {rows:,} product rows', flush=True)
process(carry)
all_counts = pd.Series(counts, name='receipts', dtype='int64')
train_ids = splits.loc[splits.split.eq('train'), 'client_id']
train = all_counts.reindex(train_ids, fill_value=0)
def summarize(s):
    n = len(s)
    total = int(s.sum())
    return {
        'customers': n, 'receipts': total, 'zero_receipt_customers': int(s.eq(0).sum()),
        'mean': float(s.mean()), 'quantiles_higher_interpolation': {str(q): int(s.quantile(q, interpolation='higher')) for q in [0, .25, .5, .75, .9, .95, .99, .999, 1]},
        'counts_at_least': {str(k): int(s.ge(k).sum()) for k in [30, 50, 60, 75, 100, 150, 200, 300, 500, 1000, int(s.max())]},
        'max_count_customers': int(s.eq(s.max()).sum()),
        'caps': {str(k): {'customers_truncated': int(s.gt(k).sum()), 'customers_truncated_pct': float(s.gt(k).mean()*100), 'receipts_retained': int(s.clip(upper=k).sum()), 'receipts_retained_pct': float(s.clip(upper=k).sum()/total*100), 'padding_pct_fixed_length': float((n*k-s.clip(upper=k).sum())/(n*k)*100)} for k in [30, 50, 60, 75, 100, 150, 200]},
        'histogram': {f'{lo}-{hi}': int(s.between(lo, hi).sum()) for lo, hi in [(0,0),(1,10),(11,20),(21,30),(31,50),(51,75),(76,100),(101,150),(151,200),(201,300),(301,500),(501,1000),(1001,int(max(1001,s.max())))]}
    }
out = {'source': str(source), 'source_bytes': source.stat().st_size, 'split_sha256': split_hash, 'receipt_key': ['client_id','transaction_id'], 'product_rows': rows, 'method': 'Full raw CSV scan; customer ordering verified; last customer carried across chunks. No treatment or target read. Training subset alone used to recommend cap.', 'all_observed_purchase_customers': summarize(all_counts), 'training_customers': summarize(train)}
dest = ROOT / '.local/receipt_lengths_audit_20261105.json'
assert not dest.exists(), 'Preserve prior audit output'
dest.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding='utf-8')
print(json.dumps(out, ensure_ascii=False, indent=2), flush=True)
