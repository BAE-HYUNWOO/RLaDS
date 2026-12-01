import pyarrow.parquet as pq
#!/usr/bin/env python3
import argparse,json,sys,fcntl
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from rlads.activations import convert_role,atomic_json

def main():
    p=argparse.ArgumentParser();p.add_argument('--model',default='qwen3_8b');p.add_argument('--role',default='all');p.add_argument('--shard-size',type=int,default=512);p.add_argument('--execute',action='store_true');p.add_argument('--drop-npz',action='store_true');a=p.parse_args()
    base=ROOT/'cache/activations'/a.model
    roles=['direct','evidence','sufficiency','multihop','counterfactual','skeptical'] if a.role=='all' else [a.role]
    keys=pq.read_table(ROOT/'data/benchmarks/questions.parquet', columns=['key']).column('key').to_pylist()
    for r in roles:
        if not (base/r).is_dir(): raise ValueError(f'Missing role {r}')
    print(json.dumps(dict(model=a.model,roles=roles,questions=len(keys),shard_size=a.shard_size,execute=a.execute,drop_npz=a.drop_npz),indent=2))
    if not a.execute:return
    with (base/'.sharding.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        results=[convert_role(base/r,keys,a.shard_size,a.drop_npz) for r in roles]
    audit=dict(status='VERIFIED_SHARDS',model=a.model,roles=results,rows=sum(r['rows'] for r in results),shards=sum(r['shards'] for r in results),gpu=False,api=False)
    out=ROOT/'reports'/a.model;out.mkdir(parents=True,exist_ok=True);atomic_json(out/'activation_sharding.json',audit);print(json.dumps(audit,indent=2))
if __name__=='__main__':main()
