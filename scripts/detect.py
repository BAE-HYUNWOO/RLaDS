#!/usr/bin/env python3
"""Inspect/replay frozen detectors or explicitly fit fresh Binary ERM candidates."""
import argparse,json,re,sys,fcntl
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from rlads.evaluation import ROLES
from rlads.detection import replay,train

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('stage',choices=['inspect','replay','train']);p.add_argument('--model',default='qwen3_8b');p.add_argument('--role',choices=[*ROLES,'all'],default='all');p.add_argument('--family',choices=['iid','lodo'],default='iid');p.add_argument('--layers',nargs='+',type=int);p.add_argument('--run',default='detector_refit');p.add_argument('--collection-run');p.add_argument('--workers',type=int,default=4);p.add_argument('--execute',action='store_true');a=p.parse_args()
    if not all(re.fullmatch(r'[A-Za-z0-9_-]+',x) for x in (a.model,a.run,*([a.collection_run] if a.collection_run else []))):p.error('Invalid path identifier')
    if a.workers<1:p.error('workers must be positive')
    roles=list(ROLES) if a.role=='all' else [a.role];cfg=json.loads((ROOT/'configs/detection.json').read_text());layers=a.layers or cfg[a.family+'_layers'];layers=sorted(set(layers))
    if not layers or min(layers)<1:p.error('one-based layer indices required')
    if a.stage=='inspect' or (a.stage=='train' and not a.execute):
        print(json.dumps(dict(mode='READ_ONLY',stage=a.stage,model=a.model,roles=roles,family=a.family,layers=layers,frozen_registry=(ROOT/'artifacts'/a.model/'detectors/registry.json').is_file(),gpu=False,api=False,training=False),indent=2));return
    if a.stage=='replay':result=replay(ROOT,a.model,roles,a.workers)
    else:
        path=ROOT/'runs'/a.model/a.run/'detectors'/a.family;path.mkdir(parents=True,exist_ok=True)
        with (path/'run.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);result=train(ROOT,a.model,roles,a.family,layers,a.run,a.collection_run,a.workers)
    print(json.dumps(result,indent=2))
if __name__=='__main__':main()
