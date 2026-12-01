#!/usr/bin/env python3
"""Replay all historical controls, including target-specific policies. CPU only."""
import argparse,json,re,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from rlads.baselines import replay
from rlads.collection import atomic_json
from rlads.storage import sha
from rlads.evaluation import require

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('stage',choices=['replay']);p.add_argument('--model',default='qwen3_8b');a=p.parse_args()
    if not re.fullmatch(r'[A-Za-z0-9_-]+',a.model):p.error('invalid model')
    status,metrics,traces=replay(ROOT,a.model)
    import pandas as pd
    out=ROOT/'reports'/a.model/'baselines';out.mkdir(parents=True,exist_ok=True)
    frame=pd.DataFrame(metrics)
    aggregate=frame.groupby(['split','policy','condition'],as_index=False)[['n','correct','original_correct','repair','harm']].sum()
    aggregate['accuracy']=aggregate.correct/aggregate.n;aggregate['gain_pp']=100*(aggregate.correct-aggregate.original_correct)/aggregate.n
    refs=ROOT/'results'/a.model/'references';manifest=json.loads((refs/'manifest.json').read_text());checks=0
    actual=aggregate.set_index(['split','policy','condition'])
    for family in ('iid_ood','lodo'):
        label=f'baselines/{family}.csv';path=refs/label;require(sha(path)==manifest[label]['sha256'],('reference hash',label))
        for r in pd.read_csv(path).to_dict('records'):
            z=actual.loc[(r['split'],r['policy'],r['condition'])]
            require(all(int(z[k])==int(r[k]) for k in ('n','correct')),('baseline aggregate',family,r['split'],r['policy'],r['condition']));require(int(z.repair)==int(r['correction']) and int(z.harm)==int(r['damage']),'repair/harm reference');checks+=1
    require(checks==len(aggregate),'baseline reference coverage')
    status['historical_csv_checks']=checks
    frame.to_csv(out/'all_policy_role_metrics.csv',index=False)
    aggregate.to_csv(out/'all_policy_metrics.csv',index=False)
    pd.DataFrame(traces).to_parquet(out/'control_trace_index.parquet',index=False,compression='zstd')
    fixed=json.loads((ROOT/'results'/a.model/'validation/fixed_role_selection.json').read_text());assert fixed['selection_finalized'];best=fixed['best_post'];d=pd.DataFrame(metrics);print(d[(d.role==best)&(d.policy=='joint')].pivot(index='split',columns='condition',values='accuracy').mul(100).round(3).to_string())
    atomic_json(out/'audit.json',status);print(json.dumps(status,indent=2))
if __name__=='__main__':main()
