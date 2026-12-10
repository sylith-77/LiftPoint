"""Frozen train-state application only. Never fits preprocessing or a model.

The notebook owns the freeze gate and visible single raw-file scan. This module
reuses the already-verified receipt/customer aggregation and original reference.
"""
from pathlib import Path
import hashlib,json,time,threading,io
import numpy as np
import pandas as pd
import psutil
from sklearn.preprocessing import StandardScaler
from preprocessing import customer_arrays
from original_build_inputs import source,product_names,customer,POINTS,COLS


class HashingReader(io.RawIOBase):
    """Hash original CSV bytes while pandas performs the sole required scan."""
    def __init__(self,stream):
        self.stream=stream;self.digest=hashlib.sha256();self.bytes_read=0
    def readable(self):return True
    def readinto(self,buffer):
        n=self.stream.readinto(buffer)
        if n:self.digest.update(memoryview(buffer)[:n]);self.bytes_read+=n
        return n
    def hexdigest(self):return self.digest.hexdigest()


def sha256(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as s:
        for block in iter(lambda:s.read(8*1024**2),b''):h.update(block)
    return h.hexdigest()


def frozen_scaler(mean,scale):
    """Restore only transform attributes; no fit or partial_fit call."""
    obj=StandardScaler()
    obj.mean_=np.asarray(mean,dtype=np.float64)
    obj.scale_=np.asarray(scale,dtype=np.float64)
    obj.var_=obj.scale_**2
    obj.n_features_in_=len(obj.mean_)
    assert np.isfinite(obj.mean_).all() and (obj.scale_>0).all()
    return obj


class MemoryMonitor:
    def __init__(self,interval=.2):
        self.interval=interval;self.samples=[];self.done=threading.Event()
    def start(self):
        self.process=psutil.Process();self.started=time.perf_counter()
        def sample():
            while not self.done.is_set():
                self.samples.append((self.process.memory_info().rss,psutil.virtual_memory().available))
                self.done.wait(self.interval)
        self.thread=threading.Thread(target=sample,daemon=True);self.thread.start();return self
    def stop(self):
        self.done.set();self.thread.join()
        return {'sample_interval_seconds':self.interval,'samples':len(self.samples),
                'sampled_max_kernel_rss_bytes':max(x[0] for x in self.samples),
                'minimum_available_system_memory_bytes':min(x[1] for x in self.samples),
                'note':'sampled kernel RSS; includes mmap resident pages, not instantaneous peak or GPU memory'}


class TestInputBuilder:
    def __init__(self,raw_folder,folder,test_ids,manifest):
        self.raw_folder=Path(raw_folder);self.folder=Path(folder)
        self.ids=np.asarray(sorted(test_ids));self.selected=set(self.ids.tolist())
        assert len(self.ids)==40008 and len(self.selected)==40008
        self.pos={x:i for i,x in enumerate(self.ids)};self.meta_train=manifest
        self.folder.mkdir(parents=True,exist_ok=False)
        self.seq_names=list(manifest['sequence_features']);self.static_names=list(manifest['static_features'])
        assert len(self.seq_names)==65 and len(self.static_names)==91
        self.catalog=list(manifest['training_observed_level2'])
        self.cats=['category_share_'+x for x in self.catalog]+['category_share_MISSING','category_share_UNSEEN']
        self.lookup={x:i for i,x in enumerate(self.catalog)}
        self.meta=pd.read_csv(source(self.raw_folder,'products'),usecols=['product_id','level_2','brand_id','is_own_trademark'],dtype={'product_id':str,'level_2':str,'brand_id':str}).set_index('product_id')
        assert self.meta.index.is_unique
        self.brand_codes=pd.factorize(self.meta.brand_id,sort=True)[0]
        cat=self.meta.level_2.map(self.lookup)
        cat=cat.where(self.meta.level_2.notna(),len(self.catalog))
        self.cat_codes=cat.fillna(len(self.catalog)+1).to_numpy(dtype=int)
        self.own_codes=self.meta.is_own_trademark.to_numpy()
        seq_names=['amount','receipt_count','regular_received','express_received','regular_used','express_used','regular_used_flag','express_used_flag']+product_names(self.cats)+['same_store','store_comparison_unknown','new_store','gap_days','first_observed','event_age_days']
        assert seq_names==self.seq_names
        self.static_raw_names=['receipt_count','amount_total','amount_mean','amount_max','amount_std','recency_days','first_observed_age_days','history_span_days','gap_mean','gap_median','gap_std','gap_count','gap_none','regular_received','express_received','regular_used','express_used','regular_use_count','express_use_count','regular_use_share','express_use_share','regular_use_none','express_use_none']+product_names(self.cats)+['unique_stores','dominant_store_share','store_switch_share','store_switch_unknown','recent30_receipts','recent30_amount','recent30_none','previous30_receipts','previous30_amount','previous30_none','delta30_receipts','delta30_amount']
        assert ['age','age_unknown','gender_F','gender_M','gender_U']+self.static_raw_names==self.static_names
        clients=pd.read_csv(source(self.raw_folder,'clients'),usecols=['client_id','age','gender'],dtype={'client_id':str}).set_index('client_id').reindex(self.ids)
        assert clients.gender.isin(['F','M','U']).all()
        ages=pd.to_numeric(clients.age,errors='coerce');good=ages.between(1,110)
        self.demo=np.column_stack([ages.where(good,manifest['age_median']),(~good).astype(float)]+[clients.gender.eq(x).astype(float) for x in ['F','M','U']]).astype(np.float32)
        self.stat=np.zeros((len(self.ids),len(self.static_raw_names)),dtype=np.float32)
        self.lengths=np.zeros(len(self.ids),dtype=np.int16)
        self.seq_path=self.folder/'sequence.npy'
        self.seq=np.lib.format.open_memmap(self.seq_path,mode='w+',dtype='float32',shape=(len(self.ids),60,65))
        self.qmask=np.array([x in manifest['sequence_scaled_columns'] for x in self.seq_names])
        self.smask=np.array([x in manifest['static_scaled_columns'] for x in self.static_names])
        assert [x for x,b in zip(self.seq_names,self.qmask) if b]==manifest['sequence_scaled_columns']
        assert [x for x,b in zip(self.static_names,self.smask) if b]==manifest['static_scaled_columns']
        self.qscaler=frozen_scaler(manifest['sequence_scaler_mean'],manifest['sequence_scaler_scale'])
        self.sscaler=frozen_scaler(manifest['static_scaler_mean'],manifest['static_scaler_scale'])
        self.seen=set();self.selected_product_rows=0;self.comparison_count=0;self.comparison_max_error=0.
        self.audit={n:0 for n in ['customers','receipts','retained_receipts','valid_steps','tie_groups','boundary_extra_receipts']}

    def process(self,d):
        d=d[d.client_id.isin(self.selected)].copy()
        if d.empty:return
        self.selected_product_rows+=len(d)
        pi=self.meta.index.get_indexer(d.product_id);assert (pi>=0).all(),'Unlinked product'
        assert d.store_id.notna().all() and d.transaction_id.notna().all()
        dt=pd.to_datetime(d.transaction_datetime,errors='raise');assert dt.notna().all()
        times=dt.to_numpy(dtype='datetime64[ns]').astype('int64')
        transactions=pd.factorize(d.transaction_id,sort=True)[0];stores=pd.factorize(d.store_id,sort=True)[0]
        amounts=d.purchase_sum.to_numpy(dtype=float);points=d[POINTS].to_numpy(dtype=float)
        brands=self.brand_codes[pi];own=self.own_codes[pi];category=self.cat_codes[pi]
        cids=d.client_id.to_numpy();starts=np.r_[0,np.flatnonzero(cids[1:]!=cids[:-1])+1,len(cids)]
        for left,right in zip(starts[:-1],starts[1:]):
            cid=cids[left];assert cid not in self.seen,'Customer split across processing calls';self.seen.add(cid)
            sl=slice(left,right)
            sequence,summary,codes,counts=customer_arrays(transactions[sl],times[sl],stores[sl],amounts[sl],points[sl],pi[sl],brands[sl],own[sl],category[sl],len(self.cats))
            if self.comparison_count<32 or counts['tie_groups'] or counts['boundary_extra_receipts']:
                original=d.iloc[left:right].copy();original['transaction_datetime']=dt.iloc[left:right]
                original['_cat']=category[sl];original['_brand']=original.product_id.map(self.meta.brand_id);original['_own']=own[sl]
                expected=customer(original,self.cats)
                assert np.allclose(sequence,expected[0],atol=1e-6,rtol=1e-6),'Reference sequence mismatch; raw values suppressed'
                assert np.allclose(summary,expected[1],atol=1e-6,rtol=1e-6),'Reference summary mismatch; raw values suppressed'
                assert codes==expected[2]
                self.comparison_max_error=max(self.comparison_max_error,float(np.abs(sequence-expected[0]).max()),float(np.abs(summary-expected[1]).max()))
                self.comparison_count+=1
            j=self.pos[cid]
            transformed=sequence.copy();transformed[:,self.qmask]=self.qscaler.transform(transformed[:,self.qmask])
            assert np.isfinite(transformed).all()
            self.seq[j]=0;self.seq[j,:len(sequence)]=transformed;self.stat[j]=summary;self.lengths[j]=len(sequence)
            self.audit['customers']+=1
            for name,value in counts.items():self.audit[name]+=value

    def recycle_mapping(self):
        self.seq.flush();self.seq._mmap.close();self.seq=np.load(self.seq_path,mmap_mode='r+')

    def finish(self):
        assert self.seen==self.selected and (self.lengths>0).all() and (self.lengths<=60).all()
        full_static=np.column_stack([self.demo,self.stat])
        full_static[:,self.smask]=self.sscaler.transform(full_static[:,self.smask])
        assert full_static.shape==(40008,91) and np.isfinite(full_static).all()
        # Labels are accessed only after the parent notebook's immutable freeze gate.
        labels=pd.read_csv(source(self.raw_folder,'uplift_train'),dtype={'client_id':str}).set_index('client_id').reindex(self.ids)
        assert labels.index.is_unique and labels[['target','treatment_flg']].isin([0,1]).all().all()
        np.savez(self.folder/'customers.npz',client_id=self.ids,static=full_static.astype(np.float32),lengths=self.lengths,
                 target=labels.target.to_numpy(dtype='float32'),treatment=labels.treatment_flg.to_numpy(dtype='float32'))
        self.seq.flush();self.seq._mmap.close();self.seq=None
        return {'customers':40008,'static_shape':[40008,91],'sequence_shape':[40008,60,65],
                'selected_product_rows':self.selected_product_rows,'aggregation_audit':self.audit,
                'reference_comparison_customers':self.comparison_count,'reference_comparison_max_abs_error':self.comparison_max_error,
                'customer_order_sha256':hashlib.sha256(self.ids.tobytes()).hexdigest(),
                'preprocessing_fit_calls':0,'sequence_padding':'transformed real rows then zero right padding; explicit lengths',
                'training_state_reused_without_refit':True}
