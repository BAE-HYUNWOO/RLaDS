"""Read portable evidence only. Arrow is imported lazily."""
import hashlib
import json
from pathlib import Path
from .evaluation import require,digest

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()

def read_json(p): return json.loads(Path(p).read_text(encoding='utf-8'))
def rows(p, columns=None):
    import pyarrow.parquet as pq
    for batch in pq.ParquetFile(p).iter_batches(batch_size=16384,columns=columns):
        yield from batch.to_pylist()

def raw_rows(p):
    for r in rows(p,['record_json']):yield json.loads(r['record_json'])

def index(records,key):
    out={}
    for r in records:
        k=key(r);require(k not in out,('duplicate',k));out[k]=r
    return out

def registry(root,name,manifest):
    p=root/'data/splits'/f'{name}.json'; r=read_json(p)
    require(digest({k:v for k,v in r.items() if k!='signature'})[:24]==r['signature'],('registry signature',name))
    require(r['manifest_sha256']==sha(root/'data/benchmarks/questions.jsonl'),('manifest SHA',name))
    seen=set()
    for ds,parts in r['parts'].items():
        for part,keys in parts.items():
            require(len(keys)==len(set(keys)) and not seen.intersection(keys),('registry duplicate',ds,part))
            require(all(manifest[k]['dataset']==ds for k in keys),('registry dataset',ds,part))
            seen.update(keys)
    if name=='iid_ood':require(seen==set(manifest),'IID coverage')
    return r

def cohorts(iid,lodo):
    def pool(r,datasets,parts):return {q for d in datasets for p in parts for q in r['parts'][d][p]}
    hold=pool(iid,iid['ood_datasets'],['holdout']); fold={q:d for d in lodo['datasets'] for q in pool(lodo,[d],['fit','valid'])}
    return {'iid_valid':pool(iid,iid['iid_datasets'],['valid']), 'iid_test':pool(iid,iid['iid_datasets'],['test']), 'ood_zero':hold,'ood_cal':hold,'lodo_zero':set(fold),'lodo_cal':set(fold)},fold

def verify_frozen_artifacts(root,model):
    """Verify historical hashes, not only migrated file counts (NB15 contract)."""
    import numpy as np
    art=root/'artifacts'/model
    detectors=read_json(art/'detectors/registry.json')
    for r in detectors:
        require(sha(root/r['model_path'])==r['weight_sha256'],('detector weight hash',r['role'],r['target']))
    directions=read_json(art/'directions/registry.json')
    history=read_json(art/'directions/provenance.json')
    cfg=history['iid_frozen_config']
    for target in ('AnsU','AbsA'):
        p=art/'directions/candidates'/f'{target.lower()}.npz'
        require(sha(p)==history['historical_vector_hashes'][target],('historical candidate file',target))
    for r in directions:
        role,target=r['role'],r['target'];layer,method,alpha=cfg[role][target]
        require([r['layer'],r['method'],r['alpha']]==[layer,method,alpha],('direction configuration',role,target))
        with np.load(root/r['vector_file'],allow_pickle=False) as z:v=z[r['vector_key']]
        require(np.isfinite(v).all() and np.linalg.norm(v)>0,('invalid direction',r['vector_key']))
        require(hashlib.sha256(v.tobytes()).hexdigest()==r['vector_bytes_sha256'],('migrated vector bytes',r['vector_key']))
        if r['protocol']=='lodo':
            k=str((r['fold'],role,target,layer,method))
            require(hashlib.sha256(v.astype(np.float32).tobytes()).hexdigest()==history['historical_fold_vector_hashes'][k],('historical fold vector',k))
        else:
            with np.load(art/'directions/candidates'/f'{target.lower()}.npz',allow_pickle=False) as z:old=z[r['vector_key']]
            require(v.dtype==old.dtype and v.shape==old.shape and v.tobytes()==old.tobytes(),('historical IID vector',r['vector_key']))
    return {'detectors':len(detectors),'directions':len(directions),'historical_vector_hashes_verified':True}
