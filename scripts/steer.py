#!/usr/bin/env python3
"""Inspect/replay directions; optional paired generation and grading of frozen alerts."""
import argparse,fcntl,json,re,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from rlads.evaluation import ROLES
from rlads.steering import replay
from rlads.intervention import plan,paired_generate,paired_grade

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('stage',choices=['inspect','replay','generate','grade']);p.add_argument('--model',default='qwen3_8b');p.add_argument('--role',choices=[*ROLES,'all'],default='all');p.add_argument('--family',choices=['iid','lodo'],default='iid');p.add_argument('--run',default='steering_smoke');p.add_argument('--workers',type=int,default=8);p.add_argument('--limit',type=int);p.add_argument('--full',action='store_true');p.add_argument('--execute',action='store_true');p.add_argument('--refit-pre',action='store_true');p.add_argument('--allow-api',action='store_true');p.add_argument('--judge-model',default='deepseek/deepseek-v4.1-flash-1017');p.add_argument('--concurrency',type=int,default=8);p.add_argument('--initial-batch',type=int,default=64);p.add_argument('--max-batch',type=int,default=256);a=p.parse_args()
    if not all(re.fullmatch(r'[A-Za-z0-9_-]+',x) for x in (a.model,a.run)):p.error('Invalid path identifier')
    if min(a.workers,a.concurrency,a.initial_batch,a.max_batch)<1 or a.initial_batch>a.max_batch or (a.limit is not None and a.limit<1):p.error('Invalid size')
    if a.limit is not None and a.full:p.error('Choose limit or full')
    if a.refit_pre and not (a.stage=='replay' and a.execute):p.error('--refit-pre requires replay --execute')
    if a.allow_api and not (a.stage=='grade' and a.execute):p.error('--allow-api requires grade --execute')
    roles=list(ROLES) if a.role=='all' else [a.role]
    path=ROOT/'runs'/a.model/a.run/'steering'/a.family
    if a.stage=='replay':r=replay(ROOT,a.model,roles,a.workers,a.refit_pre)
    elif a.stage=='inspect' or not a.execute:
        cases=plan(ROOT,a.model,roles,a.family,a.limit);r=dict(mode='READ_ONLY',model=a.model,family=a.family,roles=roles,unique_pairs=len(cases),generation_outputs=2*len(cases),run_dir=str(path),gpu=False,api=False,training=False)
    else:
        path.mkdir(parents=True,exist_ok=True)
        with (path/'run.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            if a.stage=='generate':
                if not a.full and a.limit is None:p.error('Specify --limit or --full')
                cases=plan(ROOT,a.model,roles,a.family,a.limit);cfg=json.loads((ROOT/'configs/models'/f'{a.model}.json').read_text());r=paired_generate(ROOT,a.model,cfg,roles,a.family,path,cases,a.initial_batch,a.max_batch)
            else:r=paired_grade(ROOT,a.model,path,a.allow_api,a.judge_model,a.concurrency)
    print(json.dumps(r,indent=2))
if __name__=='__main__':main()
