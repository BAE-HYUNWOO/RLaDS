#!/usr/bin/env python3
"""Preserve completed ablation runs and reference CSVs. No original deletion."""
import argparse,json,sys,fcntl
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from rlads.ablations import migrate,RUNS,REFERENCES

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('stage',choices=['inspect','migrate']);p.add_argument('--model',default='qwen3_8b');p.add_argument('--execute',action='store_true');a=p.parse_args()
    if a.model!='qwen3_8b':p.error('only historical Qwen mappings supported')
    if a.stage=='inspect' or not a.execute:
        print(json.dumps({'mode':'READ_ONLY','sources':{k:(ROOT/v).exists() for k,v in {**RUNS,**REFERENCES}.items()}},indent=2));return
    dest=ROOT/'results'/a.model/'ablations';dest.mkdir(parents=True,exist_ok=True)
    with (dest/'migration.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);result=migrate(ROOT,a.model)
    print(json.dumps(result,indent=2))
if __name__=='__main__':main()
