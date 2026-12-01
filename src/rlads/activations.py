"""Lossless, resumable conversion of per-question activations to safetensors."""
import hashlib
import json
from functools import lru_cache
from pathlib import Path
import numpy as np

TENSORS = ('pre', 'g_first')

def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1024**2), b''): h.update(b)
    return h.hexdigest()

def atomic_json(path, value):
    tmp = path.with_suffix('.tmp'); tmp.write_text(json.dumps(value, indent=2)); tmp.replace(path)

def read_npz(path):
    with np.load(path, allow_pickle=False) as z:
        if set(z.files) != set(TENSORS): raise ValueError(f'Unexpected tensors: {path}: {z.files}')
        a = {k:z[k] for k in TENSORS}
    if a['pre'].shape != a['g_first'].shape or a['pre'].ndim != 2 or any(x.dtype != np.float16 or not np.isfinite(x).all() for x in a.values()):
        raise ValueError(f'Unexpected activation shape/dtype/values: {path}')
    return a

@lru_cache(maxsize=32)
def shard_index(folder):
    out = {}
    for manifest in sorted((Path(folder)/'shards').glob('*.json')):
        d = json.loads(manifest.read_text())
        for i,k in enumerate(d['keys']):
            if k in out: raise ValueError(f'Duplicate shard key: {k}')
            out[k] = (manifest.parent/d['file'], i)
    return out

def load_activation(folder, key, tensor):
    """Read old NPZ or a single safetensors row without loading the whole shard."""
    folder = Path(folder)
    p = folder/(key+'.npz')
    if p.is_file():
        with np.load(p, allow_pickle=False) as z: return z[tensor].copy()
    from safetensors import safe_open
    path,i = shard_index(str(folder.resolve()))[key]
    with safe_open(str(path),framework='np') as f:
        return np.asarray(f.get_slice(tensor)[i:i+1])[0].copy()

def verify_shard(folder, metadata, keys, compare_sources=True):
    from safetensors import safe_open
    if metadata['keys'] != keys: raise ValueError('Shard cohort mismatch')
    path=folder/'shards'/metadata['file']
    if sha(path)!=metadata['sha256']: raise ValueError(f'Shard hash mismatch: {path}')
    with safe_open(str(path), framework='np') as f:
        if set(f.keys())!=set(TENSORS): raise ValueError('Shard tensor keys')
        for tensor in TENSORS:
            if f.get_slice(tensor).get_shape()!=[len(keys),*metadata['shape']]: raise ValueError('Shard shape')
        if compare_sources:
            for i,k in enumerate(keys):
                p=folder/(k+'.npz')
                if not p.exists(): continue
                a=read_npz(p)
                for t in TENSORS:
                    b=np.asarray(f.get_slice(t)[i:i+1])[0]
                    if a[t].dtype!=b.dtype or a[t].shape!=b.shape or a[t].tobytes()!=b.tobytes(): raise ValueError(f'Bitwise mismatch: {k}/{t}')
    return path

def convert_role(folder, keys, shard_size=512, drop=False):
    from safetensors.numpy import save_file
    folder=Path(folder); keys=sorted(keys)
    if not keys or len(set(keys))!=len(keys) or any(Path(k).name!=k or k in ('.','..') for k in keys): raise ValueError('Invalid keys')
    if shard_size<1: raise ValueError('Invalid shard size')
    dst=folder/'shards';dst.mkdir(exist_ok=True)
    plan=dst/'plan.txt'; plan_value=hashlib.sha256(json.dumps([keys,shard_size]).encode()).hexdigest()
    if plan.exists() and plan.read_text()!=plan_value: raise ValueError('Existing shard plan differs')
    if not plan.exists():
        tmp=plan.with_suffix('.tmp');tmp.write_text(plan_value);tmp.replace(plan)
    extra={p.stem for p in folder.glob('*.npz')}-set(keys)
    if extra: raise ValueError(f'Unexpected NPZ files: {len(extra)}')
    total=0;removed=0;entries=[]
    for start in range(0,len(keys),shard_size):
        chunk=keys[start:start+shard_size]; name=f'{start//shard_size:05d}'; manifest=dst/(name+'.json'); path=dst/(name+'.safetensors')
        if manifest.exists():
            d=json.loads(manifest.read_text());verify_shard(folder,d,chunk)
        else:
            arrays={t:[] for t in TENSORS}
            for k in chunk:
                a=read_npz(folder/(k+'.npz'))
                for t in TENSORS: arrays[t].append(a[t])
            arrays={t:np.stack(v) for t,v in arrays.items()}
            tmp=path.with_suffix('.tmp'); save_file(arrays,str(tmp));tmp.replace(path)
            d=dict(file=path.name,keys=chunk,shape=list(arrays['pre'].shape[1:]),dtype='float16',sha256=sha(path))
            verify_shard(folder,d,chunk);atomic_json(manifest,d)
            del arrays
        if drop:
            for k in chunk:
                p=folder/(k+'.npz')
                if p.exists(): p.unlink();removed+=1
        total+=len(chunk);entries.append(d)
        print(f'[SHARD] {folder.name} {total}/{len(keys)} | {name} | verified',flush=True)
    shard_index.cache_clear()
    if set(shard_index(str(folder.resolve())))!=set(keys): raise ValueError('Shard coverage mismatch')
    return dict(role=folder.name,rows=total,shards=len(entries),removed_npz=removed,remaining_npz=len(list(folder.glob('*.npz'))),shape=entries[0]['shape'])
