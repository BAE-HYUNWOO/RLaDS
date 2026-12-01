#!/usr/bin/env python3
"""Build additional paper outputs from verified CPU reproduction; never load a model."""
import argparse,json,sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from rlads.evaluation import STATES,ROLES,require
PROTOCOLS=['iid_test','ood_zero','ood_cal','lodo_zero','lodo_cal']
METHODS=['original','restart','prompt','random_42','reversed','hard_abstention','rlads','hybrid']

def fixed_table(metrics,role):
    d=metrics[(metrics.policy=='joint')&(metrics.role==role)&metrics.method.isin(METHODS)]
    require(not d.duplicated(['protocol','method']).any(),'duplicate fixed results')
    t=d.pivot(index='method',columns='protocol',values='accuracy').reindex(index=METHODS,columns=PROTOCOLS)*100
    require(t.notna().all().all(),'incomplete fixed comparison')
    return t

def errors(e):
    d=e[e.method.eq('original') & e.policy.eq('joint')].copy()
    require(not d.duplicated(['protocol','role','sample_id']).any(),'duplicate original')
    out=[]
    for (sp,r),g in d.groupby(['protocol','role']):
        a=g.gold_answerability.eq('A'); u=g.gold_answerability.eq('U')
        out.append(dict(protocol=sp,role=r,n=len(g),n_a=int(a.sum()),n_u=int(u.sum()),absa=int(g.original_state.eq('AbsA').sum()),ansu=int(g.original_state.eq('AnsU').sum()),absa_rate=g.original_state.eq('AbsA').sum()/a.sum() if a.any() else np.nan,ansu_rate=g.original_state.eq('AnsU').sum()/u.sum() if u.any() else np.nan))
    return pd.DataFrame(out)

def latency_table(e):
    d=e[(e.policy=='joint')&e.method.isin(METHODS)]
    result=[]
    for (sp,r,m),g in d.groupby(['protocol','role','method']):
        row=dict(protocol=sp,role=r,method=m,n=len(g),acted=int(g.acted.sum()),accuracy=g.final_correct.mean())
        # These are final-response traces, not total pipeline cost; hard/hybrid can lack traces.
        for k in ('input_tokens','output_tokens','amortized_latency_ms'):
            v=g[k].dropna();row[k+'_observed_n']=len(v);row[k+'_observed_mean']=float(v.mean()) if len(v) else np.nan
        result.append(row)
    return pd.DataFrame(result)

def main():
    p=argparse.ArgumentParser();p.add_argument('--model',default='qwen3_8b');p.add_argument('--root',type=Path,default=ROOT);a=p.parse_args()
    out=a.root/'reports'/a.model;tables=out/'tables';figs=out/'figures';audit=json.loads((out/'audit.json').read_text());require(audit['status']=='VERIFIED_CORE','core reproduction required');require(audit['bootstrap_reps']>0,'run reproduction with bootstrap first');best=audit['selected_role']
    def read(n):return pd.read_csv(tables/(n+'.csv'))
    def save(n,d,index=False):d.to_csv(tables/(n+'.csv'),index=index);print('[SAVE]',n,flush=True)
    def plot(n,fig):fig.tight_layout();fig.savefig(figs/(n+'.pdf'));fig.savefig(figs/(n+'.png'),dpi=300);plt.close(fig);print('[FIG]',n,flush=True)
    e=pd.read_parquet(out/'policy_evidence.parquet');require(len(e)==audit['evidence_rows'],'evidence count');require(e.final_state.notna().all(),'missing states');m=read('role_metrics');t=fixed_table(m,best);save('fixed_role_baselines_wide',t,True)
    err=errors(e);save('role_error_rates',err);z=err[err.protocol.eq('iid_test')].set_index('role').reindex(ROLES);ax=(100*z[['absa_rate','ansu_rate']]).plot.bar(figsize=(8,4));ax.set_ylabel('Conditional error rate (%)');ax.set_xlabel('');plot('role_error_rates',ax.figure)
    z=read('detector_summary');o=read('oracle_repairability');o=o.groupby(['protocol','target'])[['n','repair']].sum().reset_index();o['repair_rate']=o.repair/o.n;d=z.merge(o,on=['protocol','target'],suffixes=('_detector','_oracle'),validate='one_to_one');save('detectability_repairability',d)
    fig,ax=plt.subplots(figsize=(6,4));q=d[d.protocol.eq('iid_test')];
    for r in q.itertuples():ax.scatter(r.auroc,r.repair_rate,label=r.target);ax.annotate(r.target,(r.auroc,r.repair_rate),xytext=(5,3),textcoords='offset points')
    ax.set(xlabel='Macro AUROC',ylabel='Oracle repair rate',xlim=(0.5,1.02),ylim=(0,1.05));plot('detectability_repairability',fig)
    tr=read('state_transitions');tr=tr[(tr.protocol=='iid_test')&(tr.policy=='joint')&(tr.method=='rlads')&(tr.scope=='all')];mat=tr.pivot(index='original_state',columns='final_state',values='n').reindex(index=STATES,columns=STATES);require(mat.notna().all().all(),'transition coverage');fig,ax=plt.subplots(figsize=(6,5));im=ax.imshow(mat,cmap='Blues');ax.set_xticks(range(len(STATES)),STATES,rotation=45,ha='right');ax.set_yticks(range(len(STATES)),STATES);ax.set(xlabel='Final state',ylabel='Original state');
    for i in range(len(STATES)):
        for j in range(len(STATES)):ax.text(j,i,str(int(mat.iloc[i,j])),ha='center',va='center',fontsize=8,color='white' if mat.iloc[i,j]>mat.to_numpy().max()/2 else 'black')
    fig.colorbar(im,ax=ax);plot('state_transitions_iid',fig)
    b=read('paired_bootstrap');q=b[(b.scope=='fixed_role')&(b.method=='rlads')&(b.cluster=='sample_id')].copy();require(q.lower_pp.notna().all() and q.upper_pp.notna().all(),'missing confidence intervals');fig,ax=plt.subplots(figsize=(7,4));
    for i,c in enumerate(['original','hard_abstention']):
        v=q[q.comparison.eq(c)].set_index('protocol').reindex(PROTOCOLS);x=np.arange(len(v))+(i-.5)*.18;ax.errorbar(x,v.gain_pp,yerr=[np.maximum(0,v.gain_pp-v.lower_pp),np.maximum(0,v.upper_pp-v.gain_pp)],fmt='o',capsize=3,label=c)
    ax.axhline(0,color='gray',linewidth=1);ax.set_xticks(range(len(PROTOCOLS)),PROTOCOLS,rotation=25,ha='right');ax.set_ylabel('Paired gain (pp), 95% CI');ax.legend();plot('fixed_role_gain_ci',fig)
    q=m[(m.policy=='joint')&(m.role==best)&(m.protocol=='iid_test')&m.method.isin(METHODS)].set_index('method').reindex(METHODS);ax=(100*q[['acc_a','acc_u','coverage']]).plot.bar(figsize=(9,4));ax.set_ylabel('Rate (%)');ax.set_xlabel('');plot('answerability_coverage_iid',ax.figure)
    q=read('target_repair_harm');q=q[q.protocol.eq('iid_test')].copy();q['label']=q.target+' / '+q.detection_type;ax=q.set_index('label')[['repair','harm']].plot.bar(figsize=(7,4));ax.set_ylabel('Number of role-question cases');ax.set_xlabel('');plot('target_repair_harm_iid',ax.figure)
    save('recorded_trace_efficiency',latency_table(e));status={'status':'VERIFIED_SUPPLEMENTS','model':a.model,'selected_role':best,'bootstrap_reps':audit['bootstrap_reps'],'limitations':['Trace means describe observed final-response records only; not end-to-end compute or early-stop savings.','No LODO oracle.','No new inference or training.','No new external answerability baselines.']};(out/'supplement_audit.json').write_text(json.dumps(status,indent=2));print(json.dumps(status,indent=2))
if __name__=='__main__':main()
