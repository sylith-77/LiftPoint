"""Evaluation helpers; no model predictions are treated as observed effects."""
import hashlib
import numpy as np


def evaluate(ids, treatment, target, uplift):
    ids=np.asarray(ids);t=np.asarray(treatment);y=np.asarray(target);u=np.asarray(uplift)
    assert len(ids)==len(t)==len(y)==len(u) and len(set(ids))==len(ids)
    assert np.isfinite(u).all() and np.isin(t,[0,1]).all() and np.isin(y,[0,1]).all()
    k=int(np.floor(.30*len(ids)))
    keys=[hashlib.sha256(('IncrementalValue-tie-v1:'+str(cid)).encode()).hexdigest() for cid in ids]
    order=sorted(range(len(ids)),key=lambda i:(-float(u[i]),keys[i],str(ids[i])))
    selected=np.asarray(order[:k],dtype=int)
    def effect(index):
        tt=t[index];yy=y[index];n1=int((tt==1).sum());n0=int((tt==0).sum())
        if not n1 or not n0:return None,n1,n0
        return float(yy[tt==1].mean()-yy[tt==0].mean()),n1,n0
    tau,n1,n0=effect(selected);overall,_,_=effect(np.arange(len(ids)))
    return {'selected':k,'selected_treated':n1,'selected_control':n0,'uplift_at_30':tau,
            'whole_population_uplift':overall,'selection_gain':tau-overall if tau is not None and overall is not None else None,
            'estimated_additional_buyers':k*tau if tau is not None else None}
