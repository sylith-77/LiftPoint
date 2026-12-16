from pathlib import Path
import json, hashlib
import pandas as pd
import numpy as np
import sklearn
from sklearn.model_selection import train_test_split

root=Path(__file__).resolve().parents[1]
folder=root/'.local/incrementalvalue_inputs/project_inputs'
sp=pd.read_csv(folder/'customer_split.csv',dtype=str)
labels=pd.read_csv(root/'data/raw/uplift_train.csv',dtype={'client_id':str})
manifest=json.loads((folder/'split_manifest.json').read_text(encoding='utf-8'))
out={'split_path':str(folder/'customer_split.csv'),'sklearn_version':sklearn.__version__,
     'split_rows':len(sp),'label_rows':len(labels),
     'duplicate_split_client_ids':int(sp.client_id.duplicated().sum()),
     'duplicate_label_client_ids':int(labels.client_id.duplicated().sum()),
     'missing_labeled_clients':len(set(labels.client_id)-set(sp.client_id)),
     'extra_clients':len(set(sp.client_id)-set(labels.client_id)),
     'missing_split_ids':int(sp.client_id.isna().sum()),
     'missing_split_names':int(sp.split.isna().sum()),
     'unexpected_split_names':sorted(set(sp.split.dropna())-{'train','validation','test'}),
     'split_sha256':hashlib.sha256((folder/'customer_split.csv').read_bytes()).hexdigest(),
     'label_sha256':hashlib.sha256((root/'data/raw/uplift_train.csv').read_bytes()).hexdigest()}
out['split_hash_matches_manifest']=out['split_sha256']==manifest['split_csv_sha256']
out['raw_csv_hash_equals_manifest_input_hash']=out['label_sha256']==manifest['input_sha256']
input_meta=json.loads((root/'.local/incrementalvalue_inputs/processed_inputs/input_manifest.json').read_text(encoding='utf-8'))
out['manifest_input_hash_matches_declared_gzip_source']=manifest['input_sha256']==input_meta['input_sources_sha256']['uplift_train.csv.gz']
out['source_hash_note']='The manifest input hash names uplift_train.csv.gz, whereas the local source is uncompressed uplift_train.csv. Their byte hashes are not comparable as a content-integrity check. Original gzip was not available for direct verification.'
out['overlap']={a+'__'+b:len(set(sp.loc[sp.split.eq(a),'client_id'])&set(sp.loc[sp.split.eq(b),'client_id'])) for a,b in [('train','validation'),('train','test'),('validation','test')]}
assert not sp.client_id.duplicated().any() and not labels.client_id.duplicated().any()
joined=sp.merge(labels,on='client_id',how='left',validate='one_to_one')
out['split_counts']=sp.split.value_counts().to_dict()
out['strata']=joined.groupby(['split','treatment_flg','target']).size().rename('customers').reset_index().to_dict('records')
ordered=labels.sort_values('client_id').reset_index(drop=True)
remaining,test=train_test_split(ordered,test_size=.2,random_state=42,stratify=ordered[['treatment_flg','target']])
train,validation=train_test_split(remaining,test_size=.25,random_state=42,stratify=remaining[['treatment_flg','target']])
out['reconstructed_id_sets_match']={name:set(frame.client_id)==set(sp.loc[sp.split.eq(name),'client_id']) for name,frame in [('train',train),('validation',validation),('test',test)]}
out['reconstruction_note']='Reconstructed from documented recipe; original split-generation source was not found in inspected workspace.'
preds=[]
for path in sorted((root/'step8_results/runs').glob('*/validation_predictions.csv')):
    ids=pd.read_csv(path,usecols=['client_id'],dtype=str).client_id
    preds.append({'path':str(path.relative_to(root)),'rows':len(ids),'duplicates':int(ids.duplicated().sum()),'matches_validation':set(ids)==set(sp.loc[sp.split.eq('validation'),'client_id']),'overlap_test':len(set(ids)&set(sp.loc[sp.split.eq('test'),'client_id']))})
out['saved_prediction_id_audit']=preds
out['saved_training_validation_labels_match_current_csv']={}
label_index=labels.set_index('client_id')
for name in ['train','validation']:
    f=root/'.local/incrementalvalue_inputs/processed_inputs'
    ids=np.load(f/f'{name}_client_ids.npy',allow_pickle=False).astype(str)
    out['saved_training_validation_labels_match_current_csv'][name]={
        key:bool(np.array_equal(np.load(f/f'{name}_{key}.npy',allow_pickle=False),label_index.loc[ids,col].to_numpy()))
        for key,col in [('target','target'),('treatment','treatment_flg')]}
out['history_scope']='Inspected local step8-10 code, reports and saved validation prediction IDs. This is not a complete external execution or access log.'
dest=root/'.local/existing_split_audit_20261105.json'
dest.write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(out,ensure_ascii=False,indent=2))
