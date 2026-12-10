"""NumPy implementation of baseline_v1.customer; same feature definitions, no new inputs.

The notebooks compare this implementation against the pinned original pandas function.
Integer product/brand/store codes are temporary aggregation keys, never model inputs.
"""
import numpy as np
from pathlib import Path

DAY_NS = 86_400_000_000_000
REF_NS = np.datetime64('2019-03-19T00:00:00', 'ns').astype(np.int64)


def recycle_memmaps(raw, out):
    """Release resident mappings after owned block copies; reopen the same files.

    Call only when no live views into raw/out will be used after this call.
    This changes mapping lifetime, not array values or fitted statistics.
    """
    raw_path = Path(raw.filename); out_path = Path(out.filename)
    raw.flush(); out.flush()
    raw._mmap.close(); out._mmap.close()
    return np.load(raw_path, mmap_mode='r'), np.load(out_path, mmap_mode='r+')


def product_summary(groups, product, brand, own, category, group_count, category_count):
    n = np.bincount(groups, minlength=group_count).astype(float)
    assert (n > 0).all()
    def distinct(values, valid):
        keys = np.column_stack((groups[valid], values[valid]))
        if not len(keys):
            return np.zeros(group_count), np.zeros(group_count)
        unique, counts = np.unique(keys, axis=0, return_counts=True)
        number = np.bincount(unique[:, 0], minlength=group_count)
        top = np.zeros(group_count)
        np.maximum.at(top, unique[:, 0], counts)
        return number, top
    products, _ = distinct(product, np.ones(len(product), dtype=bool))
    brands, top = distinct(brand, brand >= 0)
    known = np.bincount(groups[brand >= 0], minlength=group_count)
    concentration = np.divide(top, known, out=np.zeros(group_count), where=known > 0)
    shares = np.bincount(groups*category_count+category,
                         minlength=group_count*category_count).reshape(group_count, category_count)/n[:, None]
    return np.column_stack((n, products, np.bincount(groups, weights=own, minlength=group_count)/n,
                            brands, concentration, 1-known/n, known == 0, shares))


def customer_arrays(transaction, timestamp, store, amount, points, product, brand, own, category, category_count):
    """Return retained sequence, all-history summary, observed categories, audit counters.

    All arrays refer to one customer's complete observed product rows. timestamp is ns.
    points has the baseline POINTS column order, spent values still negative.
    """
    assert len(transaction) and np.isfinite(amount).all() and np.isfinite(points).all()
    assert (points[:, 2:] <= 0).all() and (timestamp < REF_NS).all()
    assert (store >= 0).all() and np.isin(own, [0, 1]).all()
    _, first, inv = np.unique(transaction, return_index=True, return_inverse=True)
    for values in [timestamp, store, amount, *points.T]:
        assert np.array_equal(values, values[first][inv]), 'Conflicting receipt fields'
    # np.unique orders transaction IDs; stable time sorting retains that tie order.
    receipt = first[np.argsort(timestamp[first], kind='stable')]
    rt = timestamp[receipt]; rs = store[receipt]; ra = amount[receipt]
    rp = points[receipt].astype(float, copy=True); rp[:, 2:] *= -1
    times, group = np.unique(timestamp, return_inverse=True)
    receipt_group = np.searchsorted(times, rt)
    nt = len(times); nr = len(receipt)
    nreceipt = np.bincount(receipt_group, minlength=nt)
    store_min = np.full(nt, np.iinfo(np.int64).max, dtype=np.int64)
    store_max = np.full(nt, -1, dtype=np.int64)
    np.minimum.at(store_min, receipt_group, rs); np.maximum.at(store_max, receipt_group, rs)
    assert np.array_equal(store_min, store_max), 'Multi-store timestamp group requires explicit new policy'
    stores = store_min
    time_points = np.column_stack([np.bincount(receipt_group, weights=rp[:, i], minlength=nt) for i in range(4)])
    time_products = product_summary(group, product, brand, own, category, nt, category_count)
    same = np.r_[False, stores[1:] == stores[:-1]]
    first_flag = np.arange(nt) == 0
    new_store = np.zeros(nt); new_store[np.unique(stores, return_index=True)[1]] = 1
    gaps = np.diff(times).astype(float)/DAY_NS
    assert (gaps > 0).all()
    seq = np.column_stack((np.bincount(receipt_group, weights=ra, minlength=nt), nreceipt,
                           time_points, time_points[:, 2:] > 0, time_products,
                           same, first_flag, new_store, np.r_[0., gaps], first_flag,
                           (REF_NS-times).astype(float)/DAY_NS)).astype(np.float32)
    cutoff = rt[max(0, nr-60)]
    take = times >= cutoff
    kept = seq[take]
    assert 0 < len(kept) <= 60
    receipt_counts = nreceipt[receipt_group]
    comparable = (receipt_counts[1:] == 1) & (receipt_counts[:-1] == 1)
    switches = ((rs[1:] != rs[:-1]) & comparable).sum()
    pvals = rp.sum(axis=0)
    used = (rp[:, 2:] > 0).sum(axis=0)
    all_products = product_summary(np.zeros(len(product), dtype=int), product, brand, own, category, 1, category_count)[0]
    _, store_counts = np.unique(rs, return_counts=True)
    static = [nr, ra.sum(), ra.mean(), ra.max(), ra.std(ddof=0),
              (REF_NS-times[-1])/DAY_NS, (REF_NS-times[0])/DAY_NS, (times[-1]-times[0])/DAY_NS,
              gaps.mean() if len(gaps) else 0., np.median(gaps) if len(gaps) else 0.,
              gaps.std(ddof=0) if len(gaps) else 0., len(gaps), len(gaps) == 0]
    static = np.r_[static, pvals, used, used/nr, used == 0, all_products,
                   len(store_counts), store_counts.max()/nr,
                   switches/comparable.sum() if comparable.any() else 0., not comparable.any()]
    windows = []
    for lo, hi in [(REF_NS-30*DAY_NS, REF_NS), (REF_NS-60*DAY_NS, REF_NS-30*DAY_NS)]:
        mask = (rt >= lo) & (rt < hi)
        windows += [mask.sum(), ra[mask].sum(), not mask.any()]
    static = np.r_[static, windows, windows[0]-windows[3], windows[1]-windows[4]].astype(np.float32)
    audit = {'receipts': nr, 'retained_receipts': int(nreceipt[take].sum()), 'valid_steps': len(kept),
             'tie_groups': int((nreceipt > 1).sum()), 'boundary_extra_receipts': int(nreceipt[take].sum()-min(nr, 60))}
    return kept, static, set(category.tolist()), audit
