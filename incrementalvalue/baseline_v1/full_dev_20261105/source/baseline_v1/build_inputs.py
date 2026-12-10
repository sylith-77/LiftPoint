"""Reduced baseline v1. Defaults to a small development-only execution check."""
import argparse
import hashlib
import json
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

REF = pd.Timestamp('2019-03-19 00:00:00')
SPLIT_SHA = 'e2a813ca3d73902f656aca44c9e6a548d7f783c2758ea0e6f0d12e972963d26e'
POINTS = ['regular_points_received', 'express_points_received',
          'regular_points_spent', 'express_points_spent']
COLS = ['client_id', 'transaction_id', 'transaction_datetime', 'store_id',
        'product_id', 'purchase_sum'] + POINTS


def source(directory, name):
    for suffix in ['.csv', '.csv.gz']:
        p = directory / (name + suffix)
        if p.exists():
            return p
    raise FileNotFoundError(f'Missing {name}.csv or .csv.gz in {directory}')


def choose(ids, limit):
    ordered = sorted(ids, key=lambda x: (hashlib.sha256(('IV-smoke-v1:' + x).encode()).hexdigest(), x))
    return ordered[:limit] if limit else ordered


def tie_key(cid):
    return hashlib.sha256(('IncrementalValue-tie-v1:' + cid).encode()).hexdigest()


def product_features(d, cat_count):
    n = len(d)
    assert n > 0
    brands = d['_brand'].dropna().value_counts()
    known = int(brands.sum())
    values = [n, d.product_id.nunique(), float(d['_own'].mean()), len(brands),
              float(brands.max() / known) if known else 0.,
              1. - known / n, float(known == 0)]
    shares = np.bincount(d['_cat'].to_numpy(), minlength=cat_count) / n
    return values + shares.tolist()


def product_names(categories):
    return ['product_rows', 'unique_products', 'own_share', 'known_brands',
            'top_known_brand_share', 'unknown_brand_share', 'all_brands_unknown'] + categories


def point_values(r):
    v = r[POINTS].sum().to_numpy(dtype=float)
    v[2:] *= -1
    return v.tolist() + [float(v[2] > 0), float(v[3] > 0)]


def customer(d, categories):
    unique = d.groupby('transaction_id', sort=False)[['purchase_sum', 'transaction_datetime', 'store_id'] + POINTS].nunique(dropna=False)
    if unique.gt(1).any().any():
        raise ValueError('Conflicting receipt fields')
    r = d.drop_duplicates('transaction_id').sort_values(['transaction_datetime', 'transaction_id'])
    assert r.purchase_sum.notna().all() and np.isfinite(r.purchase_sum).all()
    assert r[POINTS].notna().all().all() and np.isfinite(r[POINTS]).all().all()
    assert r[POINTS[2:]].le(0).all().all()
    assert d.store_id.notna().all() and r.transaction_datetime.lt(REF).all()
    groups = list(d.groupby('transaction_datetime', sort=True))
    seq = []; seen_stores = set(); previous_time = None; previous_store = None
    for t, p in groups:
        rr = p.drop_duplicates('transaction_id')
        stores = set(rr.store_id)
        # Current audited source has no multi-store timestamp groups. Fail explicitly.
        if len(stores) != 1:
            raise ValueError('Multi-store timestamp group requires an explicit new policy')
        store = next(iter(stores))
        gap = (t - previous_time).total_seconds() / 86400 if previous_time is not None else 0.
        seq.append([float(rr.purchase_sum.sum()), len(rr)] + point_values(rr) +
                   product_features(p, len(categories)) +
                   [float(previous_store is not None and store == previous_store),
                    float(previous_store is None), float(store not in seen_stores),
                    gap, float(previous_time is None), (REF - t).total_seconds() / 86400])
        seen_stores.update(stores); previous_store = store; previous_time = t
    seq = np.asarray(seq, dtype=np.float32)
    cutoff = r.transaction_datetime.iloc[max(0, len(r) - 60)]
    take = np.array([t >= cutoff for t, _ in groups])
    kept = seq[take]
    assert 0 < len(kept) <= 60
    times = pd.DatetimeIndex([t for t, _ in groups])
    gaps = np.array([(times[i]-times[i-1]).total_seconds()/86400 for i in range(1,len(times))])
    counts = r.groupby('transaction_datetime').transaction_id.transform('size')
    comparable = counts.eq(1) & counts.shift().eq(1) & r.store_id.shift().notna()
    switches = (r.store_id.ne(r.store_id.shift()) & comparable).sum()
    pvals = point_values(r)
    used_counts = [int(r[POINTS[2]].lt(0).sum()), int(r[POINTS[3]].lt(0).sum())]
    static = [len(r), float(r.purchase_sum.sum()), float(r.purchase_sum.mean()),
              float(r.purchase_sum.max()), float(r.purchase_sum.std(ddof=0)),
              (REF - times[-1]).total_seconds() / 86400,
              (REF - times[0]).total_seconds() / 86400,
              (times[-1] - times[0]).total_seconds() / 86400,
              float(gaps.mean()) if len(gaps) else 0.,
              float(np.median(gaps)) if len(gaps) else 0.,
              float(gaps.std(ddof=0)) if len(gaps) else 0., len(gaps), float(len(gaps) == 0)]
    static += pvals[:4] + used_counts + [x / len(r) for x in used_counts] + [float(x == 0) for x in used_counts]
    static += product_features(d, len(categories))
    static += [r.store_id.nunique(), float(r.store_id.value_counts().max() / len(r)),
               float(switches / comparable.sum()) if comparable.any() else 0., float(not comparable.any())]
    windows = []
    for lo, hi in [(REF-pd.Timedelta(days=30), REF), (REF-pd.Timedelta(days=60), REF-pd.Timedelta(days=30))]:
        sub = r[r.transaction_datetime.ge(lo) & r.transaction_datetime.lt(hi)]
        windows += [len(sub), float(sub.purchase_sum.sum()), float(sub.empty)]
    static += windows + [windows[0]-windows[3], windows[1]-windows[4]]
    return kept, np.asarray(static, dtype=np.float32), set(d['_cat'])


def scalable(name):
    return not (name.startswith('category_share_') or name.startswith('gender_') or
                name.endswith('_flag') or name.endswith('_unknown') or name.endswith('_none') or
                name.endswith('_share') or name in {'first_observed', 'new_store', 'same_store'})


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data-dir', type=Path, required=True)
    p.add_argument('--split', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--train-limit', type=int, default=2000)
    p.add_argument('--validation-limit', type=int, default=500)
    a = p.parse_args()
    if a.output.exists():
        raise FileExistsError('Choose a fresh output directory; inputs are never overwritten')
    assert hashlib.sha256(a.split.read_bytes()).hexdigest() == SPLIT_SHA
    splits = pd.read_csv(a.split, dtype=str)
    assert splits.client_id.is_unique and len(splits) == 200039
    train = choose(splits.loc[splits.split.eq('train'), 'client_id'], a.train_limit)
    valid = choose(splits.loc[splits.split.eq('validation'), 'client_id'], a.validation_limit)
    ids = sorted(train + valid); selected = set(ids); train_set = set(train)
    assert not train_set.intersection(valid)
    pos = {x: i for i, x in enumerate(ids)}; is_train = np.array([x in train_set for x in ids])
    assert is_train.any() and (~is_train).any()
    clients = pd.read_csv(source(a.data_dir, 'clients'), usecols=['client_id', 'age', 'gender'], dtype={'client_id':str}).set_index('client_id').reindex(ids)
    assert clients.gender.isin(['F','M','U']).all()
    ages = pd.to_numeric(clients.age, errors='coerce'); good = ages.between(1,110)
    median = float(ages[good & is_train].median()); assert np.isfinite(median)
    demo = np.column_stack([ages.where(good, median), (~good).astype(float)] + [clients.gender.eq(g).astype(float) for g in ['F','M','U']]).astype(np.float32)
    meta = pd.read_csv(source(a.data_dir, 'products'), usecols=['product_id','level_2','brand_id','is_own_trademark'], dtype={'product_id':str,'level_2':str,'brand_id':str}).set_index('product_id')
    assert meta.index.is_unique
    catalog = sorted(meta.level_2.dropna().unique()); lookup = {x:i for i,x in enumerate(catalog)}
    cats = ['category_share_'+x for x in catalog] + ['category_share_MISSING','category_share_UNSEEN']
    seq_names = ['amount','receipt_count','regular_received','express_received','regular_used','express_used','regular_used_flag','express_used_flag'] + product_names(cats) + ['same_store','store_comparison_unknown','new_store','gap_days','first_observed','event_age_days']
    static_names = ['receipt_count','amount_total','amount_mean','amount_max','amount_std','recency_days','first_observed_age_days','history_span_days','gap_mean','gap_median','gap_std','gap_count','gap_none','regular_received','express_received','regular_used','express_used','regular_use_count','express_use_count','regular_use_share','express_use_share','regular_use_none','express_use_none'] + product_names(cats) + ['unique_stores','dominant_store_share','store_switch_share','store_switch_unknown','recent30_receipts','recent30_amount','recent30_none','previous30_receipts','previous30_amount','previous30_none','delta30_receipts','delta30_amount']
    a.output.mkdir(parents=True)
    raw = np.lib.format.open_memmap(a.output/'sequence_raw.npy', mode='w+', dtype='float32', shape=(len(ids),60,len(seq_names))); raw[:]=0
    stat = np.zeros((len(ids),len(static_names)), dtype=np.float32)
    lengths = np.zeros(len(ids), dtype=np.int16); observed_train = set(); seen=set(); rows=0; kept_rows=0; started=time.time()
    def process(d):
        nonlocal kept_rows
        d = d[d.client_id.isin(selected)].copy()
        if d.empty:return
        kept_rows += len(d)
        assert d.product_id.isin(meta.index).all()
        d['transaction_datetime'] = pd.to_datetime(d.transaction_datetime, errors='raise')
        d['_cat'] = d.product_id.map(meta.level_2).map(lookup).fillna(len(catalog)).astype(int)
        d['_brand'] = d.product_id.map(meta.brand_id)
        d['_own'] = d.product_id.map(meta.is_own_trademark)
        assert d['_own'].isin([0,1]).all()
        for cid, group in d.groupby('client_id', sort=False):
            assert cid not in seen; seen.add(cid)
            sequence, summary, codes = customer(group, cats)
            j=pos[cid]; raw[j,:len(sequence)]=sequence;stat[j]=summary;lengths[j]=len(sequence)
            if cid in train_set:observed_train.update(codes)
    carry=None; previous=None
    for chunk in pd.read_csv(source(a.data_dir,'purchases'),usecols=COLS,dtype={x:str for x in ['client_id','transaction_id','transaction_datetime','store_id','product_id']},chunksize=500000):
        rows += len(chunk)
        assert chunk.client_id.is_monotonic_increasing
        if previous is not None:assert previous <= chunk.client_id.iloc[0]
        previous=chunk.client_id.iloc[-1]
        if carry is not None:chunk=pd.concat([carry,chunk],ignore_index=True)
        last=chunk.client_id.iloc[-1]; mask=chunk.client_id.eq(last)
        carry=chunk.loc[mask].copy();process(chunk.loc[~mask])
        if rows % 5000000 == 0:print(json.dumps({'rows_scanned':rows,'selected_customers_done':len(seen)}),flush=True)
    process(carry);assert seen==selected and (lengths>0).all()
    # Remove catalog-only categories and map validation-only codes to UNSEEN.
    absent = [cats[i] for i in range(len(catalog)) if i not in observed_train]
    def finish_categories(x, names):
        names=list(names); unseen=names.index('category_share_UNSEEN')
        for name in absent:x[...,unseen]+=x[...,names.index(name)]
        take=[i for i,n in enumerate(names) if n not in absent]
        return x[...,take], [names[i] for i in take]
    stat, static_names=finish_categories(stat, static_names)
    full_static=np.column_stack([demo,stat]);static_names=['age','age_unknown','gender_F','gender_M','gender_U']+static_names
    smask=np.array([scalable(n) for n in static_names]); scaler=StandardScaler().fit(full_static[is_train][:,smask])
    full_static[:,smask]=scaler.transform(full_static[:,smask])
    final_seq_names=[n for n in seq_names if n not in absent]
    qmask=np.array([scalable(n) for n in final_seq_names])
    qscaler=StandardScaler()
    for start in range(0,len(ids),512):
        block,names=finish_categories(np.array(raw[start:start+512]),seq_names)
        local_train=is_train[start:start+len(block)]; lens=lengths[start:start+len(block)]
        real=np.arange(60)[None,:]<lens[:,None]
        v=block[real & local_train[:,None]]
        if len(v):qscaler.partial_fit(v[:,qmask])
    out=np.lib.format.open_memmap(a.output/'sequence.npy',mode='w+',dtype='float32',shape=(len(ids),60,len(final_seq_names)))
    for start in range(0,len(ids),512):
        block,_=finish_categories(np.array(raw[start:start+512]),seq_names)
        real=np.arange(60)[None,:]<lengths[start:start+len(block),None]
        v=block[real];v[:,qmask]=qscaler.transform(v[:,qmask]);block[real]=v;block[~real]=0
        assert np.isfinite(block).all();out[start:start+len(block)]=block
    out.flush();assert np.isfinite(full_static).all()
    labels=pd.read_csv(source(a.data_dir,'uplift_train'),dtype={'client_id':str}).set_index('client_id').reindex(ids)
    assert labels.index.is_unique and labels[['target','treatment_flg']].isin([0,1]).all().all()
    np.savez(a.output/'customers.npz',client_id=np.array(ids),is_train=is_train,static=full_static.astype(np.float32),lengths=lengths,target=labels.target.to_numpy(dtype='float32'),treatment=labels.treatment_flg.to_numpy(dtype='float32'))
    manifest={'version':'reduced-v1','purpose':'development smoke check' if a.train_limit or a.validation_limit else 'full development inputs','final_test_included':False,'reference':str(REF),'split_sha256':SPLIT_SHA,'train_customers':int(is_train.sum()),'validation_customers':int((~is_train).sum()),'raw_rows_scanned':rows,'selected_product_rows':kept_rows,'sequence_features':final_seq_names,'static_features':static_names,'training_observed_level2':[catalog[i] for i in sorted(observed_train) if i<len(catalog)],'age_median':median,'scaler_fit_population':'selected training customers; sequence scaler uses all retained valid training steps','static_scaled_columns':[n for n,b in zip(static_names,smask) if b],'sequence_scaled_columns':[n for n,b in zip(final_seq_names,qmask) if b],'static_scaler_mean':scaler.mean_.tolist(),'static_scaler_scale':scaler.scale_.tolist(),'sequence_scaler_mean':qscaler.mean_.tolist(),'sequence_scaler_scale':qscaler.scale_.tolist(),'seconds':time.time()-started,'python':platform.python_version()}
    (a.output/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
    del raw; (a.output/'sequence_raw.npy').unlink()
    print(json.dumps({k:manifest[k] for k in ['purpose','train_customers','validation_customers','seconds']}),flush=True)


if __name__=='__main__':main()
