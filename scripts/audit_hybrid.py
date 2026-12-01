#!/usr/bin/env python3
import argparse,json
from pathlib import Path
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
def main():
    p=argparse.ArgumentParser();p.add_argument('--model',default='qwen3_8b');a=p.parse_args();out=ROOT/'reports'/a.model
    e=pd.read_parquet(out/'policy_evidence.parquet');e=e[(e.policy=='joint') & e.method.isin(['rlads','hybrid','hard_abstention'])];key=['protocol','role','sample_id'];r=e[e.method=='rlads'];h=e[e.method=='hybrid'];b=e[e.method=='hard_abstention'];x=r.merge(h,on=key,suffixes=('_r','_h'),validate='one_to_one').merge(b[key+['final_correct','final_state']],on=key,validate='one_to_one');assert len(x)==len(r)==len(h)==len(b)
    alert=x.target_r.eq('AnsU');assert (x.final_correct_h==x.final_correct.where(alert,x.final_correct_r)).all();assert (x.final_state_h==x.final_state.where(alert,x.final_state_r)).all()
    x['correctness_diff']=x.final_correct_r.ne(x.final_correct_h);x['state_diff']=x.final_state_r.ne(x.final_state_h);x['ansu_alert']=alert
    z=x.groupby(['protocol','role']).agg(n=('sample_id','size'),ansu_alerts=('ansu_alert','sum'),correctness_diff=('correctness_diff','sum'),state_diff=('state_diff','sum')).reset_index();z.to_csv(out/'tables/hybrid_equivalence.csv',index=False);print(z.to_string(index=False));print('[PASS] Hybrid policy reconstruction; exact response text equivalence not tested')
if __name__=='__main__':main()
