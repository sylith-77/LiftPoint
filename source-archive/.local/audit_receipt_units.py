import json
from pathlib import Path
import numpy as np
import pandas as pd

root = Path(__file__).resolve().parents[1]
cols = ['purchase_sum', 'regular_points_received', 'express_points_received', 'regular_points_spent', 'express_points_spent', 'product_quantity', 'trn_sum_from_iss', 'trn_sum_from_red']
fixed = cols[:5]
out = {'source': 'data/raw/purchases.csv', 'rows': 0, 'receipts': 0, 'multirow_receipts': 0, 'client_order_verified': True, 'columns': {}, 'receipt_checks': {}, 'relations': {}}
for c in cols:
    out['columns'][c] = dict(missing=0, negative=0, zero=0, fractional=0, minimum=None, maximum=None)
for c in fixed + ['store_id', 'transaction_datetime']:
    out['receipt_checks'][c] = dict(conflicts=0, partial_missing=0, multirow_nonzero=0)
carry = None
last_client = None

def process(df):
    g = df.groupby(['client_id', 'transaction_id'], sort=False)
    sizes = g.size()
    out['receipts'] += len(sizes)
    out['multirow_receipts'] += int((sizes > 1).sum())
    for c in fixed + ['store_id', 'transaction_datetime']:
        if c not in fixed:
            distinct = g[c].nunique(dropna=True)
            counts = g[c].count()
            out['receipt_checks'][c]['conflicts'] += int((distinct > 1).sum())
            out['receipt_checks'][c]['partial_missing'] += int(((counts > 0) & (counts < sizes)).sum())
            continue
        a = g[c].agg(['min', 'max', 'count'])
        out['receipt_checks'][c]['conflicts'] += int((a['min'] != a['max']).fillna(False).sum()) if a['count'].gt(0).all() else int(((a['min'] != a['max']) & a['count'].gt(0)).sum())
        out['receipt_checks'][c]['partial_missing'] += int(((a['count'] > 0) & (a['count'] < sizes)).sum())
        if c in fixed:
            out['receipt_checks'][c]['multirow_nonzero'] += int(((sizes > 1) & ((a['min'].fillna(0) != 0) | (a['max'].fillna(0) != 0))).sum())
    base = g['purchase_sum'].first()
    for c in ['trn_sum_from_iss', 'trn_sum_from_red']:
        summed = g[c].sum(min_count=1)
        mask = base.notna() & summed.notna()
        r = out['relations'].setdefault(c, dict(comparable=0, sum_matches_purchase_to_cent=0))
        r['comparable'] += int(mask.sum())
        r['sum_matches_purchase_to_cent'] += int(np.isclose(base[mask], summed[mask], atol=.011, rtol=0).sum())

for i, df in enumerate(pd.read_csv(root / out['source'], chunksize=500_000, dtype={'client_id':str, 'transaction_id':str, 'store_id':str, 'product_id':str})):
    if not df.client_id.is_monotonic_increasing or (last_client is not None and df.client_id.iloc[0] < last_client):
        raise RuntimeError('Customer ordering assumption failed; no complete audit result produced')
    last_client = df.client_id.iloc[-1]
    out['rows'] += len(df)
    for c in cols:
        s = df[c]
        r = out['columns'][c]
        r['missing'] += int(s.isna().sum())
        r['negative'] += int(s.lt(0).sum())
        r['zero'] += int(s.eq(0).sum())
        r['fractional'] += int((s.notna() & (s.sub(s.round()).abs() > 1e-8)).sum())
        if s.notna().any():
            lo, hi = float(s.min()), float(s.max())
            r['minimum'] = lo if r['minimum'] is None else min(lo, r['minimum'])
            r['maximum'] = hi if r['maximum'] is None else max(hi, r['maximum'])
    if carry is not None:
        df = pd.concat([carry, df], ignore_index=True)
    end = df.client_id.iloc[-1]
    carry = df.loc[df.client_id.eq(end)].copy()
    process(df.loc[df.client_id.ne(end)])
    if i % 20 == 0:
        print(f'Checked {out["rows"]:,} rows', flush=True)
if carry is not None:
    process(carry)
dest = root / '.local/receipt_units_audit_20261105.json'
dest.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding='utf-8')
print(json.dumps(out, ensure_ascii=False, indent=2), flush=True)
