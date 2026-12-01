#!/usr/bin/env python3
"""Collect new runs only. Existing frozen results are read-only."""
import argparse
import fcntl
import json
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from rlads.collection import ROLES,read_json,read_questions,generate,grade

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=['generate','grade','inspect'])
    p.add_argument('--model',default='qwen3_8b')
    p.add_argument('--role',choices=ROLES,default='direct')
    p.add_argument('--run',default='smoke')
    p.add_argument('--limit',type=int)
    p.add_argument('--full',action='store_true',help='Explicitly use all frozen benchmark questions')
    p.add_argument('--model-path')
    p.add_argument('--execute',action='store_true',help='Explicitly enable generation or grading writes')
    p.add_argument('--allow-api',action='store_true',help='Explicitly enable paid judge requests')
    p.add_argument('--judge-model',default=None)
    p.add_argument('--judge-max-tokens',type=int,default=512)
    p.add_argument('--concurrency',type=int,default=8)
    p.add_argument('--api-key-file')
    a=p.parse_args()
    import re
    if not all(re.fullmatch(r'[a-zA-Z0-9_-]+',x) for x in (a.model,a.run)):p.error('Invalid model/run name')
    if a.limit is not None and a.limit<1:p.error('Limit must be positive')
    if a.full and a.limit is not None:p.error('Choose --full or --limit, not both')
    if a.execute and a.stage!='inspect' and not a.full and a.limit is None:p.error('Choose --limit N or --full explicitly')
    if a.concurrency<1 or a.judge_max_tokens<1:p.error('Positive judge parameters required')
    manifest=ROOT/'data/benchmarks/questions.jsonl'
    questions=read_questions(manifest,a.limit)
    path=ROOT/'runs'/a.model/a.run/a.role
    cfg=read_json(ROOT/'configs/models'/f'{a.model}.json')
    if a.model_path:cfg['model_path']=a.model_path
    frozen=ROOT/'results'/a.model/'original'
    if a.stage=='inspect' or not a.execute:
        print(json.dumps({'mode':'READ_ONLY','stage':a.stage,'model':a.model,'role':a.role,'questions':len(questions),'run_dir':str(path),'model_path':cfg['model_path'],'frozen_generations_exists':(frozen/'generations.parquet').is_file(),'frozen_grades_exists':(frozen/'grades.parquet').is_file(),'gpu':False,'api':False},indent=2));return
    if a.allow_api and a.stage!='grade':p.error('--allow-api is only valid for grade')
    if a.stage=='grade' and not a.judge_model:p.error('Specify --judge-model explicitly, even for deterministic-only grading, to pin resume protocol')
    path.mkdir(parents=True,exist_ok=True)
    with (path/'run.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if a.stage=='generate':generate(ROOT,a.model,cfg,a.role,questions,manifest,path)
        else:grade(ROOT,a.model,a.role,questions,path,a.judge_model,a.allow_api,a.concurrency,a.judge_max_tokens,a.api_key_file)
if __name__=='__main__':main()
