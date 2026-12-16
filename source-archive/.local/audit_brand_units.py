from pathlib import Path
import json
from collections import Counter
import pandas as pd

root = Path(__file__).resolve().parents[1]
products = pd.read_csv(root/'data/raw/products.csv', dtype=str)
assert not products.product_id.duplicated().any()
mapping = products.set_index('product_id').brand_id
counts = Counter()
customers = Counter()
receipts = Counter()
totals = dict(rows=0, missing_brand_rows=0, unmatched_product_rows=0, receipts=0, all_unknown_receipts=0, known_brand_receipts=0)
carry = None
last_client = None

def process(df):
    if df.empty:
        return
    brand = df.product_id.map(mapping)
    totals['unmatched_product_rows'] += int((~df.product_id.isin(mapping.index)).sum())
    totals['missing_brand_rows'] += int(brand.isna().sum())
    df = df.assign(brand_id=brand)
    counts.update(brand.value_counts().to_dict())
    known = df.dropna(subset=['brand_id'])
    customers.update(known.drop_duplicates(['client_id','brand_id']).brand_id.value_counts().to_dict())
    unique_receipts = known.drop_duplicates(['client_id','transaction_id','brand_id'])
    receipts.update(unique_receipts.brand_id.value_counts().to_dict())
    all_r = df.drop_duplicates(['client_id','transaction_id']).shape[0]
    known_r = unique_receipts.drop_duplicates(['client_id','transaction_id']).shape[0]
    totals['receipts'] += all_r
    totals['known_brand_receipts'] += known_r
    totals['all_unknown_receipts'] += all_r-known_r

for i, df in enumerate(pd.read_csv(root/'data/raw/purchases.csv', usecols=['client_id','transaction_id','product_id'], dtype=str, chunksize=1_000_000)):
    assert df.client_id.is_monotonic_increasing
    assert last_client is None or df.client_id.iloc[0] >= last_client
    last_client = df.client_id.iloc[-1]
    totals['rows'] += len(df)
    if carry is not None:
        df = pd.concat([carry, df], ignore_index=True)
    at_end = df.client_id.eq(df.client_id.iloc[-1])
    carry = df.loc[at_end].copy()
    process(df.loc[~at_end])
    if i % 10 == 0:
        print(f'Checked {totals["rows"]:,} rows', flush=True)
process(carry)
s = pd.Series(counts, dtype='int64')
c = pd.Series(customers, dtype='int64')
r = pd.Series(receipts, dtype='int64')
out = dict(source_products='data/raw/products.csv', source_purchases='data/raw/purchases.csv', products=len(products), product_missing_brand=int(products.brand_id.isna().sum()), product_brand_count=int(products.brand_id.nunique()), observed_brand_count=len(s), **totals)
out['row_frequency_quantiles'] = s.quantile([0,.25,.5,.75,.9,.99,1]).to_dict()
out['customer_frequency_quantiles'] = c.quantile([0,.25,.5,.75,.9,.99,1]).to_dict()
out['rare_brands'] = {str(n): dict(brand_count=int((s<n).sum()), rows=int(s[s<n].sum()), fraction_all_rows=float(s[s<n].sum()/totals['rows'])) for n in [10,100,1000]}
out['brands_by_customer_count'] = {str(n): int((c<n).sum()) for n in [10,100,1000]}
out['top_brand_row_shares'] = {str(n):float(s.nlargest(n).sum()/totals['rows']) for n in [1,10,50,100]}
out['missing_brand_row_fraction'] = totals['missing_brand_rows']/totals['rows']
out['all_unknown_receipt_fraction'] = totals['all_unknown_receipts']/totals['receipts']
out['per_brand_frequencies'] = {str(b): dict(rows=int(s[b]),customers=int(c[b]),receipts=int(r[b])) for b in s.index}
dest = root/'.local/brand_audit_20261105.json'
dest.write_text(json.dumps(out, ensure_ascii=False, indent=2),encoding='utf-8')
del out['per_brand_frequencies']
print(json.dumps(out,ensure_ascii=False,indent=2),flush=True)
