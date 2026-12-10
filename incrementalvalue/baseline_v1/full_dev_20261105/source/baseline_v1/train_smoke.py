"""GRU/MLP execution check. Requires TensorFlow; never reads final test data."""
import argparse
import json
import time
import tracemalloc
from pathlib import Path

import numpy as np
import tensorflow as tf
from metrics import evaluate


@tf.keras.utils.register_keras_serializable(package='IncrementalValue')
def factual_bce(y_true,y_pred):
    t=y_true[:,0];y=y_true[:,1]
    observed=(1.-t)*y_pred[:,0]+t*y_pred[:,1]
    return tf.keras.backend.binary_crossentropy(y,observed)


@tf.keras.utils.register_keras_serializable(package='IncrementalValue')
class LengthMask(tf.keras.layers.Layer):
    def call(self,inputs):
        x,l=inputs
        return tf.sequence_mask(tf.cast(l,tf.int32),maxlen=tf.shape(x)[1])
    def compute_output_shape(self,input_shape):return input_shape[0][:2]


def load_checkpoint(path):
    """Import this module before loading, or call this helper in a fresh process."""
    return tf.keras.models.load_model(path, custom_objects={
        'LengthMask':LengthMask, 'factual_bce':factual_bce,
        'IncrementalValue>LengthMask':LengthMask,
        'IncrementalValue>factual_bce':factual_bce})


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--inputs',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--epochs',type=int,default=3)
    p.add_argument('--patience',type=int,default=10)
    p.add_argument('--batch-size',type=int,default=64)
    p.add_argument('--seed',type=int,default=42)
    a=p.parse_args()
    if a.output.exists():raise FileExistsError('Choose a new output directory')
    try:import tensorflow as tf
    except ImportError:raise SystemExit('TensorFlow is missing. Use the existing DL training environment; no training was run.')
    try:import psutil;process=psutil.Process()
    except ImportError:process=None
    tf.keras.utils.set_random_seed(a.seed)
    try:tf.config.experimental.enable_op_determinism()
    except (AttributeError,RuntimeError):pass
    data=np.load(a.inputs/'customers.npz',allow_pickle=False)
    seq=np.load(a.inputs/'sequence.npy',mmap_mode='r')
    meta=json.loads((a.inputs/'manifest.json').read_text(encoding='utf-8'))
    assert meta['final_test_included'] is False
    tr=data['is_train'];va=~tr;st=data['static'];lengths=data['lengths']
    target=data['target'];treat=data['treatment'];ids=data['client_id']
    assert seq.shape[:2]==(len(st),60) and (lengths>0).all()
    assert set(treat[tr])=={0.,1.} and set(treat[va])=={0.,1.}
    packed=np.column_stack([treat,target]).astype('float32')
    a.output.mkdir(parents=True)

    # Only the factual output receives direct loss for this example.
    for condition in [0,1]:
        pred=tf.Variable([[.2,.8]],dtype=tf.float32)
        with tf.GradientTape() as tape:loss=tf.reduce_mean(factual_bce(tf.constant([[float(condition),1.]]),pred))
        grad=tape.gradient(loss,pred).numpy()
        assert grad[0,1-condition]==0 and grad[0,condition]!=0
    for name in ['mlp','gru']:
        tf.keras.backend.clear_session();tf.keras.utils.set_random_seed(a.seed)
        si=tf.keras.Input(shape=(st.shape[1],),name='customer')
        if name=='gru':
            qi=tf.keras.Input(shape=(None,seq.shape[2]),name='sequence')
            li=tf.keras.Input(shape=(),dtype='int32',name='length')
            mask=LengthMask()([qi,li])
            encoded=tf.keras.layers.GRU(32,name='history_gru')(qi,mask=mask)
            static_encoded=tf.keras.layers.Dense(16,activation='relu')(si)
            h=tf.keras.layers.Concatenate()([encoded,static_encoded])
            inputs=[qi,li,si]
            xtr=[np.asarray(seq[tr]),lengths[tr],st[tr]]
            xva=[np.asarray(seq[va]),lengths[va],st[va]]
        else:
            h=tf.keras.layers.Dense(64,activation='relu')(si)
            inputs=si;xtr=st[tr];xva=st[va]
        h=tf.keras.layers.Dense(32,activation='relu',name='shared_representation')(h)
        heads=[]
        for condition in ['p0','p1']:
            branch=tf.keras.layers.Dense(16,activation='relu',name=condition+'_hidden')(h)
            heads.append(tf.keras.layers.Dense(1,activation='sigmoid',name=condition)(branch))
        model=tf.keras.Model(inputs,tf.keras.layers.Concatenate(name='probabilities')(heads))
        model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=.001),loss=factual_bce)
        factual_branch_checks=[]
        single=[v[:1] for v in xtr] if name=='gru' else xtr[:1]
        for condition in [0,1]:
            with tf.GradientTape() as tape:
                probs=model(single,training=False)
                loss=tf.reduce_mean(factual_bce(tf.constant([[float(condition),1.]]),probs))
            variables=model.trainable_variables
            grads=tape.gradient(loss,variables)
            for head in [0,1]:
                bias=model.get_layer('p'+str(head)).bias
                g=next(g for v,g in zip(variables,grads) if v is bias)
                magnitude=float(tf.reduce_max(tf.abs(g))) if g is not None else 0.
                assert (magnitude>0) if head==condition else (magnitude==0)
            factual_branch_checks.append({'condition':condition,'observed_head_bias_gradient_nonzero':True,
                                           'opposite_head_bias_gradient_zero':True})
        def padding_check():
            if name!='gru':return None
            count=min(16,len(xva[0]));x=xva[0][:count].copy();l=xva[1][:count];s=xva[2][:count]
            original=model([x,l,s],training=False).numpy()
            masked=np.arange(x.shape[1])[None,:]>=l[:,None]
            rng=np.random.default_rng(123);x[masked]=rng.normal(size=x[masked].shape)*100
            changed=model([x,l,s],training=False).numpy()
            extended=np.concatenate([x,np.full((count,7,x.shape[2]),999,dtype='float32')],axis=1)
            longer=model([extended,l,s],training=False).numpy()
            err=float(max(np.abs(original-changed).max(),np.abs(original-longer).max()))
            if err>1e-5:raise ValueError(f'Padding invariance failed: {err}')
            return err
        pre_padding=padding_check()
        folder=a.output/name;folder.mkdir();records=[];memory=[]
        def sample_memory():
            if process is not None:memory.append(int(process.memory_info().rss))
        class Validation(tf.keras.callbacks.Callback):
            def on_epoch_begin(self,epoch,logs=None):self.started=time.perf_counter()
            def on_train_batch_end(self,batch,logs=None):sample_memory()
            def on_epoch_end(self,epoch,logs=None):
                predictions=self.model.predict(xva,batch_size=a.batch_size,verbose=0)
                assert predictions.shape==(int(va.sum()),2) and np.isfinite(predictions).all()
                assert ((predictions>=0)&(predictions<=1)).all()
                score=evaluate(ids[va],treat[va],target[va],predictions[:,1]-predictions[:,0])
                if score['uplift_at_30'] is None:raise ValueError('Selected group lacks treated/control customers; increase smoke validation sample')
                logs['val_uplift30']=score['uplift_at_30']
                row={'epoch':epoch+1,'epoch_including_custom_validation_seconds':time.perf_counter()-self.started,
                     'loss':float(logs['loss']),'val_loss':float(logs['val_loss']),**score}
                records.append(row);sample_memory()
                (folder/'history.json').write_text(json.dumps(records,indent=2),encoding='utf-8')
                print(json.dumps({'model':name,**row}),flush=True)
        checkpoint=tf.keras.callbacks.ModelCheckpoint(str(folder/'best.keras'),monitor='val_uplift30',mode='max',save_best_only=True)
        stop=tf.keras.callbacks.EarlyStopping(monitor='val_uplift30',mode='max',patience=a.patience,min_delta=0,restore_best_weights=True)
        tracemalloc.start();sample_memory();started=time.perf_counter()
        model.fit(xtr,packed[tr],validation_data=(xva,packed[va]),epochs=a.epochs,batch_size=a.batch_size,
                  callbacks=[Validation(),checkpoint,stop],verbose=0,shuffle=True)
        elapsed=time.perf_counter()-started
        _,python_peak=tracemalloc.get_traced_memory();tracemalloc.stop()
        post_padding=padding_check()
        best=min(range(len(records)),key=lambda i:(-records[i]['uplift_at_30'],i))
        in_memory=model.predict(xva,batch_size=a.batch_size,verbose=0)
        model=load_checkpoint(folder/'best.keras')
        restored=model.predict(xva,batch_size=a.batch_size,verbose=0)
        reload_error=float(np.abs(in_memory-restored).max())
        assert np.allclose(in_memory,restored,atol=1e-6,rtol=1e-6)
        reloaded_padding=padding_check()
        reloaded_score=evaluate(ids[va],treat[va],target[va],restored[:,1]-restored[:,0])
        assert np.isclose(reloaded_score['uplift_at_30'],records[best]['uplift_at_30'])
        np.savez(folder/'validation_predictions.npz',client_id=ids[va],p0=restored[:,0],p1=restored[:,1],target=target[va],treatment=treat[va])
        summary={'purpose':'execution check only; not a model selection result','model':name,'seed':a.seed,'tensorflow':tf.__version__,
                 'devices':[str(x) for x in tf.config.list_physical_devices()],
                 'parameters':model.count_params(),'train_customers':int(tr.sum()),'validation_customers':int(va.sum()),
                 'max_epochs':a.epochs,'patience':a.patience,'epochs_run':len(records),'best_epoch':records[best]['epoch'],
                 'total_fit_seconds':elapsed,'sampled_max_process_rss_bytes':max(memory) if memory else None,
                 'python_tracemalloc_peak_bytes':python_peak,'memory_note':'RSS is sampled, not guaranteed peak; tracemalloc excludes most framework/device allocations. GPU memory not measured.',
                 'batch_size':a.batch_size,'checkpoint_reload_max_abs_error':reload_error,'checkpoint_reload_check':'passed',
                 'padding_error_before':pre_padding,'padding_error_after':post_padding,'padding_error_reloaded':reloaded_padding,
                 'factual_gradient_check':'passed for treatment 0 and 1',
                 'factual_branch_checks':factual_branch_checks,
                 'best_validation':records[best],'input_manifest':meta}
        (folder/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    print('Execution checks finished. Do not use these short sampled runs to eliminate other candidates.')


if __name__=='__main__':main()

