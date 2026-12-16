import hashlib
import json
from pathlib import Path
import pandas as pd

root = Path(__file__).resolve().parents[1]
source = root / 'data/raw/purchases.csv'
split_file = root / '.local/incrementalvalue_inputs/project_inputs/customer_split.csv'
split_hash = hashlib.sha256(split_file.read_bytes()).hexdigest()
assert split_hash == 'e2a813ca3d73902f656aca44c9e6a548d7f783c2758ea0e6f0d12e972963d26e'
split = pd.read_csv(split_file, dtype=str)
assert not split.client_id.duplicated().any()
train_ids = set(split.loc[split.split.eq('train'), 'client_id'])
stats = []
ties = []
rows = receipts = 0
carry = None
last = None
def process(frame):
    global receipts
    # Every customer's full product rows stay together, including chunk boundaries.
    unique = frame.drop_duplicates(['client_id', 'transaction_id', 'transaction_datetime', 'store_id'])
    assert not unique.duplicated(['client_id', 'transaction_id']).any(), 'Receipt timestamp/store conflict'
    receipts += len(unique)
    r = unique.loc[unique.client_id.isin(train_ids)].copy()
    if r.empty:
        return
    r['time'] = pd.to_datetime(r.transaction_datetime, errors='raise')
    groups = r.groupby(['client_id', 'time']).agg(n=('transaction_id','size'), stores=('store_id','nunique')).reset_index()
    groups = groups.sort_values(['client_id', 'time'], ascending=[True, False])
    groups['through'] = groups.groupby('client_id').n.cumsum()
    groups['before'] = groups.through - groups.n
    groups['selected'] = groups.before.lt(60)
    groups['crosses_boundary'] = groups.before.lt(60) & groups.through.gt(60) & groups.n.gt(1)
    groups['retained_receipts'] = groups.n.where(groups.selected, 0)
    groups['retained_steps'] = groups.selected.astype(int)
    groups['tie_group'] = groups.n.gt(1).astype(int)
    groups['multi_store'] = groups.stores.gt(1).astype(int)
    summary = groups.groupby('client_id').agg(total=('n','sum'), kept=('retained_receipts','sum'), steps=('retained_steps','sum'), crossing=('crosses_boundary','sum'), ties=('tie_group','sum'), multi_store=('multi_store','sum'))
    assert summary.steps.le(60).all()
    assert summary.kept.ge(summary.total.clip(upper=60)).all()
    stats.append(summary)
    ties.extend(groups.loc[groups.n.gt(1), ['client_id','time','n','stores','selected','crosses_boundary']].assign(time=lambda x:x.time.astype(str)).to_dict('records'))

for i, frame in enumerate(pd.read_csv(source, usecols=['client_id','transaction_id','transaction_datetime','store_id'], dtype=str, chunksize=500_000)):
    assert not frame.isna().any().any()
    assert frame.client_id.is_monotonic_increasing
    assert last is None or frame.client_id.iloc[0] >= last
    last = frame.client_id.iloc[-1]
    rows += len(frame)
    if carry is not None:
        frame = pd.concat([carry,frame],ignore_index=True)
    final = frame.client_id.iloc[-1]
    carry = frame.loc[frame.client_id.eq(final)].copy()
    process(frame.loc[frame.client_id.ne(final)])
    if i % 20 == 0:
        print(f'Checked {rows:,} product rows', flush=True)
process(carry)
s = pd.concat(stats)
assert not s.index.duplicated().any()
s = s.reindex(sorted(train_ids), fill_value=0)
previous = json.loads((root / '.local/receipt_lengths_audit_20261105.json').read_text(encoding='utf-8'))
assert rows == previous['product_rows']
assert receipts == previous['all_observed_purchase_customers']['receipts']
assert int(s.total.sum()) == previous['training_customers']['receipts']
out = {'source':str(source), 'source_bytes':source.stat().st_size, 'split_sha256':split_hash, 'report_commit':'bf9c46064c0289b5d562a2e55bc79ea6dd50dcb7', 'product_rows_scanned':rows, 'all_receipts_checked':receipts, 'receipt_timestamp_or_store_conflicts':0, 'method':'Independent full CSV scan with complete-customer carry; distinct customer+receipt; descending timestamp groups retained while preceding receipt count <60. No target/treatment loaded.', 'training':{'customers':len(s),'total_receipts':int(s.total.sum()),'same_time_multiple_receipt_groups':len(ties),'same_time_affected_customers':int(s.ties.gt(0).sum()),'max_timestamp_group_receipts':int(max([x['n'] for x in ties],default=1)),'boundary_crossing_groups':int(s.crossing.sum()),'boundary_affected_customers':int(s.crossing.gt(0).sum()),'extra_receipts_vs_strict_60':int((s.kept-s.total.clip(upper=60)).sum()),'retained_receipts':int(s.kept.sum()),'receipt_retention_pct':float(s.kept.sum()/s.total.sum()*100),'retained_timestamp_steps':int(s.steps.sum()),'max_input_steps':int(s.steps.max()),'empty_sequences':int(s.steps.eq(0).sum()),'multi_store_timestamp_groups':int(s.multi_store.sum()),'padding_slots_pct':float((60*len(s)-s.steps.sum())/(60*len(s))*100),'tie_details':ties}}
dest = root / '.local/time_boundary_independent_audit_20261105.json'
assert not dest.exists(), 'Do not overwrite prior audit'
dest.write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(out,ensure_ascii=False,indent=2),flush=True)
