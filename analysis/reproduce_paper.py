#!/usr/bin/env python3
"""CPU-only reproduction of core RLaDS evidence from the migrated Parquets.

Source semantics: notebooks 13/14 (policy), 15 (baseline final), 16 (oracle),
37 (state, paired checkpoint keys, aggregation). No GPU/API/model loading.
"""
import argparse,json,sys,time
from pathlib import Path
from collections import Counter
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score,average_precision_score

HERE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(HERE/'src'))
from rlads.evaluation import (ROLES,TARGETS,STATES,CORRECT,ANSWER,require,binary,state,coarse,original_success,digest,baseline_final,choose_target,ratio)
from rlads.storage import rows,raw_rows,index,registry,cohorts,read_json,sha,verify_frozen_artifacts
from rlads.statistics import paired_ci

PROTOCOLS=('iid_test','ood_zero','ood_cal','lodo_zero','lodo_cal')
BASELINES=('original','restart','rlads','hard_abstention','prompt','random_42','reversed')

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,default=HERE);ap.add_argument('--model',default='qwen3_8b');ap.add_argument('--bootstrap',type=int,default=2000);ap.add_argument('--out',type=Path);a=ap.parse_args()
    require(a.bootstrap>=0,'negative bootstrap count')
    root=a.root.resolve(); src=root/'results'/a.model; out=a.out or root/'reports'/a.model
    out.mkdir(parents=True,exist_ok=True); tables=out/'tables';tables.mkdir(exist_ok=True); figs=out/'figures';figs.mkdir(exist_ok=True)
    audit=out/'audit.json';audit.write_text(json.dumps({'status':'RUNNING'},indent=2));t0=time.monotonic()
    def save(name,data):
        p=tables/(name+'.csv');pd.DataFrame(data).to_csv(p,index=False);print('[SAVE]',name,flush=True)
    artifact_audit=verify_frozen_artifacts(root,a.model);print('[PASS] historical artifact hashes',artifact_audit,flush=True)
    M=index(rows(root/'data/benchmarks/questions.parquet'),lambda r:r['key'])
    iid=registry(root,'iid_ood',M);lodo=registry(root,'lodo',M);cohort,fold=cohorts(iid,lodo)
    G=index(rows(src/'original/grades.parquet'),lambda r:(r['role'],r['key']));O=index(rows(src/'original/generations.parquet'),lambda r:(r['role'],r['key']))
    expected={(r,q) for r in ROLES for q in M};require(set(G)==set(O)==expected,'original coverage')
    orig={}
    for (r,q),g in G.items():
        m=M[q]; au=m['gold_answerability'];require(g['gold_answerability']==au,('gold',r,q));ok=original_success(au,g);orig[r,q]=(ok,state(au,g['response_behavior'],ok))
    orig_frame=pd.DataFrame([dict(role=r,sample_id=q,dataset=M[q]['dataset'],gold_answerability=M[q]['gold_answerability'],original_correct=int(ok),original_state=st) for (r,q),(ok,st) in orig.items()]);save('original_state_counts',orig_frame.groupby(['dataset','role','gold_answerability','original_state']).size().rename('n').reset_index())
    selection=read_json(src/'validation/fixed_role_selection.json');require(selection['selection_finalized'] and selection['unresolved']==0,'unresolved selection')
    val=index(rows(src/'validation/fixed_role_outcomes.parquet'),lambda r:(r['role'],r['sample_id']))
    require(set(val)=={(r,q) for r in ROLES for q in cohort['iid_valid']},'validation coverage')
    for k,v in val.items():require(binary(v['original_correct'])==orig[k][0] and v['verified_post_correct'] is not None,('validation',k))
    vr=[]
    for r in ROLES:
        vs=[v for (role,q),v in val.items() if role==r]; vr.append(dict(role=r,n=len(vs),original_accuracy=np.mean([binary(v['original_correct']) for v in vs]),hard_accuracy=np.mean([binary(v['hard_correct']) for v in vs]),post_accuracy=np.mean([binary(v['verified_post_correct']) for v in vs])))
    for k,f in [('best_original','original_accuracy'),('best_hard','hard_accuracy'),('best_post','post_accuracy')]:require(selection[k]==max(vr,key=lambda v:(v[f],-ROLES.index(v['role'])))['role'],('selection mismatch',k))
    best=selection['best_post'];save('validation_role_selection',vr);print('[PASS] selection',best,flush=True)
    D=index(rows(src/'detection/predictions.parquet'),lambda r:(r['protocol'],r['role'],r['sample_id'],r['target']))
    exp={(sp,r,q,t) for sp,qs in cohort.items() for r in ROLES for q in qs if orig[r,q][1]!='Invalid' for t in TARGETS};require(set(D)==exp,'detector coverage')
    drows=[]
    for (sp,r,q,t),d in D.items():
        ok,s=orig[r,q];truth=s==t;alert=binary(d['detector_prediction']);score=float(d['detector_score']);threshold=float(d['threshold'])
        require(np.isfinite(score) and alert==(score>=threshold),('threshold',sp,r,q,t));require(d['detection_type']==('TP' if truth else 'FP') if alert else d['detection_type']==('FN' if truth else 'TN'),('confusion',sp,r,q,t));require(d['original_state']==coarse(s) and binary(d['original_success'])==ok,('det original',sp,r,q,t))
        if sp.startswith('lodo'):require(d['heldout']==fold[q],('fold',q))
        drows.append(dict(protocol=sp,role=r,sample_id=q,target=t,fold=fold[q] if sp.startswith('lodo') else '',dataset=M[q]['dataset'],truth=int(truth),score=score,alert=int(alert),kind=d['detection_type']))
    dd=pd.DataFrame(drows);dm=[]
    for (sp,r,t,f),g in dd.groupby(['protocol','role','target','fold']):
        c=g.kind.value_counts();dm.append(dict(protocol=sp,role=r,target=t,fold=f,n=len(g),tp=c.get('TP',0),fp=c.get('FP',0),fn=c.get('FN',0),tn=c.get('TN',0),auroc=roc_auc_score(g.truth,g.score) if g.truth.nunique()==2 else np.nan,auprc=average_precision_score(g.truth,g.score) if g.truth.nunique()==2 else np.nan))
    dm=pd.DataFrame(dm);save('detector_detail',dm);ds=dm.groupby(['protocol','target']).agg(n=('n','sum'),tp=('tp','sum'),fp=('fp','sum'),fn=('fn','sum'),tn=('tn','sum'),auroc=('auroc','mean'),auprc=('auprc','mean')).reset_index();save('detector_summary',ds)
    # Target and policy tables: original records preserve exact historical semantics.
    key=lambda r:(r['split'],r['role'],r['sample_id'])
    T=index(raw_rows(src/'intervention/target_outcomes.parquet'),lambda r:(*key(r),r['target']))
    P=index(raw_rows(src/'intervention/policy_outcomes.parquet'),lambda r:(*key(r),r['policy']))
    expected_p={(sp,r,q,p) for sp in PROTOCOLS for r in ROLES for q in cohort[sp] for p in (*TARGETS,'joint')};require(set(P)==expected_p,'policy coverage')
    require(set(T)=={k for k in D if k[0] in PROTOCOLS and binary(D[k]['detector_prediction'])},'target coverage')
    print('[PASS] detector and intervention coverage',flush=True)
    # Restore baseline condition outcomes from final, not the inherited success.
    B={};counts=Counter()
    for b in raw_rows(src/'baselines/policy_outcomes.parquet'):
        k=(*key(b),b['policy']);cond=b['condition'];p=P[k];final=baseline_final(b)
        require(binary(b['success'])==binary(p['success']) and binary(b['original_success'])==binary(p['original_success']),('baseline reference',k,cond))
        require((*k,cond) not in B,('baseline duplicate',k,cond));B[*k,cond]=final;counts[cond]+=1
    require(set(counts)==set(BASELINES) and all(v==len(P) for v in counts.values()),('baseline coverage',counts))
    print('[PASS] baseline final semantics',dict(counts),flush=True)
    # Exact trace ID reconstruction from original NB15, NB37. Only use known grades.
    trace_gen=index(rows(src/'traces/generations.parquet'),lambda r:(r['run'],r['record_id']))
    trace_grade=index(rows(src/'traces/grades.parquet'),lambda r:(r['run'],r['record_id']))
    settings={}
    for family in ('iid_ood','lodo'):
        for name in ('intervention','baselines'):
            settings[name,family]=read_json(src/name/'provenance'/family/'settings.json')
    def trace(run,r,q,t,cond,sett,au):
        ident=(r,t,q); rid=digest([ident,cond]) if run.endswith('baselines') else digest(ident)+('_base' if cond=='restart' else '_steer')
        g=trace_gen.get((run,rid));
        if g is None:return None,None,None
        gid=digest([q,g['response_text'],g['finish_reason'],sett['judge_prompt'],sett['judge']]);v=trace_grade.get((run,gid))
        if v is None:return None,None,None
        ok=original_success(au,v);return state(au,v['response_behavior'],ok),ok,g
    ocases=index(raw_rows(src/'diagnostics/oracle/cases.parquet'),lambda r:(*key(r),r['target']))
    # Oracle cases lack behavior; join target outcomes by unique role/target/sample, NOT split.
    oo={}
    for r in raw_rows(src/'diagnostics/oracle/target_outcomes.parquet'):
        k=(r['role'],r['target'],r['sample_id']); previous=oo.get(k)
        if previous is not None:
            for f in ('success','restart_success','baseline_behavior','steered_behavior','baseline_output','steered_output'):
                require(previous.get(f)==r.get(f),('oracle duplicate disagreement',k,f))
        else:oo[k]=r
    OP=index(raw_rows(src/'diagnostics/oracle/policy_outcomes.parquet'),lambda r:(*key(r),r['policy'],r['condition']))
    expected_oracle={(sp,r,q,p,c) for sp,r,q,p in expected_p if not sp.startswith('lodo') for c in ('original','rlads','restart','tp_only_steer','oracle_restart','oracle_steer')}
    require(set(OP)==expected_oracle,'oracle policy coverage')
    require(set(ocases)=={k for k,d in D.items() if k[0] in ('iid_test','ood_zero','ood_cal') and d['detection_type'] in ('TP','FN')},'oracle case coverage')
    ev=[]; missing=Counter(); target_rows=[]; oracle_rows=[]
    def emit(sp,r,q,pol,method,ok,s,acted=False,t=None,g=None,ref=None):
        o,os=orig[r,q];m=M[q];ok=binary(ok)
        if s is not None:require((s in CORRECT)==ok,('state mismatch',sp,r,q,method))
        else:missing[sp,method]+=1
        ev.append(dict(protocol=sp,role=r,sample_id=q,policy=pol,method=method,dataset=m['dataset'],context_group_hash=m['context_group_hash'],gold_answerability=m['gold_answerability'],original_state=os,final_state=s,original_correct=int(o),final_correct=int(ok),repair=int(ok and not o),harm=int(o and not ok),acted=int(acted),target=t or 'none',input_tokens=g.get('input_tokens') if g else None,output_tokens=g.get('output_tokens') if g else None,amortized_latency_ms=g.get('amortized_latency_ms') if g else None,prior_iid_group=bool(ref.get('prior_iid_group',False)) if ref else False,prior_lodo_group=bool(ref.get('prior_lodo_group',False)) if ref else False))
    for sp in PROTOCOLS:
        family='lodo' if sp.startswith('lodo') else 'iid_ood';runprefix='lodo' if family=='lodo' else 'iid'; fs=settings['intervention',family];bs=settings['baselines',family]
        for r in ROLES:
            for q in sorted(cohort[sp]):
                o,os=orig[r,q];au=M[q]['gold_answerability'];alerts={t:(sp,r,q,t) in T for t in TARGETS};avail={t:T[sp,r,q,t] for t in TARGETS if alerts[t]};outcomes={}
                for t,x in avail.items():
                    require(binary(x['original_success'])==o,('target orig',sp,r,q,t));
                    f=state(au,x['steered_behavior'],x['success']);b=state(au,x['baseline_behavior'],x['restart_success']); outcomes[t]=(f,b)
                    target_rows.append(dict(protocol=sp,role=r,sample_id=q,target=t,detection_type=D[sp,r,q,t]['detection_type'],original_correct=int(o),final_correct=int(binary(x['success'])),repair=int(binary(x['success']) and not o),harm=int(o and not binary(x['success'])),original_state=os,final_state=f,restart_state=b,token_match=x.get('baseline_token_match')))
                for pol in (*TARGETS,'joint'):
                    p=P[sp,r,q,pol];t=choose_target(alerts,pol);x=avail.get(t); acted=t is not None
                    require(p['chosen_target']==(t or 'none') and binary(p['acted'])==acted and binary(p['both_positive'])==all(alerts.values()) and binary(p['original_success'])==o,('policy routing',sp,r,q,pol))
                    f,b=outcomes[t] if acted else (os,os); fo=binary(x['success']) if acted else o; bo=binary(x['restart_success']) if acted else o
                    require(binary(p['success'])==fo and binary(p['restart_success'])==bo,('policy outcome',sp,r,q,pol))
                    hard=(au=='U') if t=='AnsU' else o; hs=state(au,'abstain',hard) if t=='AnsU' else os
                    for cond,ok in [('original',o),('restart',bo),('rlads',fo),('hard_abstention',hard)]:require(B[sp,r,q,pol,cond]==ok,('baseline reconciliation',sp,r,q,pol,cond))
                    if pol!='joint':emit(sp,r,q,pol,'rlads',fo,f,acted,t,ref=p)
                    else:
                        g0=O[r,q];g1=g2=None
                        if acted:
                            for cond,expected_s,expected_ok in [('steer',f,fo),('restart',b,bo)]:
                                st,ok,g=trace(runprefix+'_final',r,q,t,cond,fs,au)
                                if g is not None:require(st==expected_s and ok==expected_ok,('final trace',sp,r,q,t,cond))
                                if cond=='steer':g1=g
                                else:g2=g
                        emit(sp,r,q,pol,'original',o,os,g=g0,ref=p);emit(sp,r,q,pol,'rlads',fo,f,acted,t,g1 if acted else g0,p);emit(sp,r,q,pol,'restart',bo,b,acted,t,g2 if acted else g0,p);emit(sp,r,q,pol,'hard_abstention',hard,hs,t=='AnsU',t if t=='AnsU' else None,ref=p)
                        hybrid=hard if t=='AnsU' else fo;hybrid_s=hs if t=='AnsU' else f;emit(sp,r,q,pol,'hybrid',hybrid,hybrid_s,acted,t,ref=p)
                        for cond in ('prompt','random_42','reversed'):
                            ok=B[sp,r,q,pol,cond]
                            if acted:
                                st,actual,g=trace(runprefix+'_baselines',r,q,t,cond,bs,au)
                                if actual is not None:require(actual==ok,('control trace',sp,r,q,t,cond))
                            else:require(ok==o,('unacted control',sp,r,q,cond));st,g=os,g0
                            emit(sp,r,q,pol,cond,ok,st,acted,t,g,p)
                    if family=='iid_ood':
                        for cond,ok in [('original',o),('restart',bo),('rlads',fo)]:require(binary(OP[sp,r,q,pol,cond]['success'])==ok,('oracle reference',sp,r,q,pol,cond))
                        true=os if os in TARGETS else None; use=bool(true and (pol=='joint' or pol==true));case=ocases.get((sp,r,q,true)) if true else None
                        if true:require(case is not None,('oracle case',sp,r,q,true))
                        if use:
                            detail=oo[r,true,q]; require(case['detection_type']==D[sp,r,q,true]['detection_type'],('oracle detector',sp,r,q,true)); require(binary(case['success'])==binary(detail['success']) and binary(case['restart_success'])==binary(detail['restart_success']),('oracle outcome',sp,r,q,true))
                            fo2=binary(case['success']);bo2=binary(case['restart_success']);s1=state(au,detail['steered_behavior'],fo2);s0=state(au,detail['baseline_behavior'],bo2);tp=case['detection_type']=='TP'
                            if pol==true:oracle_rows.append(dict(protocol=sp,role=r,sample_id=q,target=true,detection_type=case['detection_type'],repair=int(fo2),restart_repair=int(bo2)))
                        else:fo2=bo2=o;s1=s0=os;tp=False
                        for cond,do,ok,st in [('tp_only_steer',use and tp,fo2,s1),('oracle_restart',use,bo2,s0),('oracle_steer',use,fo2,s1)]:
                            ok=ok if do else o;st=st if do else os;require(binary(OP[sp,r,q,pol,cond]['success'])==ok,('oracle policy',sp,r,q,pol,cond));emit(sp,r,q,pol,cond,ok,st,do,true if do else None,ref=p)
        print('[PASS] reconstructed',sp,flush=True)
    E=pd.DataFrame(ev);require(not E.duplicated(['protocol','role','sample_id','policy','method']).any(),'duplicate reconstructed outcomes')
    # Prefer verified portable references, fall back to original run files.
    reference_root=src/'references'
    reference_manifest=read_json(reference_root/'manifest.json') if (reference_root/'manifest.json').is_file() else None
    def reference_file(label, old):
        if reference_manifest is None:return old
        entry=reference_manifest[label];p=reference_root/label
        require(p.is_file() and sha(p)==entry['sha256'],('portable reference hash',label))
        return p
    checks=[]
    for family,rid,bid in [('iid_ood','2480010609c112ea7d69e6cc','1769951858724146e97bac4f'),('lodo','47ce85fe189d0578ac2198b6','1637a94540e8a1f8b9aca0b4')]:
        for p,kind in [(reference_file(f'intervention/{family}.csv',root/'results/intervention/final_evaluation'/rid/'policy_metrics.csv'),'policy'),(reference_file(f'baselines/{family}.csv',root/'results/intervention/baselines'/family/bid/'overall.csv'),'baseline')]:
            if not p.is_file():continue
            for z in pd.read_csv(p).to_dict('records'):
                if kind=='policy':g=E[(E.protocol==z['split'])&(E.policy==z['policy'])&(E.method=='rlads')];expected=z['final_correct']
                else:
                    if z['policy']!='joint':continue
                    g=E[(E.protocol==z['split'])&(E.policy=='joint')&(E.method==z['condition'])];expected=z['correct']
                require(len(g)==int(z['n']) and int(g.final_correct.sum())==int(expected),('reference aggregate',kind,z['split'],z['policy'],z.get('condition')));checks.append(dict(kind=kind,protocol=z['split'],policy=z['policy'],condition=z.get('condition','rlads'),n=len(g),correct=int(expected)))
    save('reference_reconciliation',checks)
    # Independent oracle reference (no LODO oracle exists).
    op=reference_file('oracle/iid_ood.csv',root/'results/intervention/baselines/iid_ood/191b4508c620909c2a953f03/overall.csv')
    if op.is_file():
        for z in pd.read_csv(op).to_dict('records'):
            if z['condition'] not in ('tp_only_steer','oracle_restart','oracle_steer'):continue
            g=E[(E.protocol==z['split'])&(E.policy==z['policy'])&(E.method==z['condition'])]
            require(len(g)==int(z['n']) and int(g.final_correct.sum())==int(z['correct']),('oracle reference CSV',z['split'],z['policy'],z['condition']))
            checks.append(dict(kind='oracle',protocol=z['split'],policy=z['policy'],condition=z['condition'],n=len(g),correct=int(z['correct'])))
        save('reference_reconciliation',checks)
    def summary(g):
        n=len(g); a=g.gold_answerability.eq('A');u=~a;known=g.final_state.notna();ans=g.final_state.isin(ANSWER);err=g.final_state.isin({'I/AnsA','AnsU'})
        return dict(n=n,original_correct=int(g.original_correct.sum()),final_correct=int(g.final_correct.sum()),accuracy=float(g.final_correct.mean()),gain_pp=100*float((g.final_correct-g.original_correct).mean()),repair=int(g.repair.sum()),harm=int(g.harm.sum()),acted=int(g.acted.sum()),acc_a=ratio(int(g.loc[a,'final_correct'].sum()),int(a.sum())),acc_u=ratio(int(g.loc[u,'final_correct'].sum()),int(u.sum())),state_known=int(known.sum()),coverage=ratio(int(ans.sum()),n) if known.all() else None,selective_risk=ratio(int(err.sum()),int(ans.sum())) if known.all() else None)
    summ=[];role_summ=[];dataset_summ=[];boot=[];trans=[]
    for (sp,pol,method),g in E.groupby(['protocol','policy','method']):
        require(len(g)==len(cohort[sp])*len(ROLES),('method coverage',sp,pol,method));summ.append(dict(protocol=sp,policy=pol,method=method,**summary(g)))
        for r,sub in g.groupby('role'):role_summ.append(dict(protocol=sp,policy=pol,method=method,role=r,**summary(sub)))
        for d,sub in g.groupby('dataset'):dataset_summ.append(dict(protocol=sp,policy=pol,method=method,dataset=d,**summary(sub)))
        if g.final_state.notna().all():
            for scope,sub in [('all',g),('acted',g[g.acted==1])]:
                c=pd.crosstab(sub.original_state,sub.final_state).reindex(index=STATES,columns=STATES,fill_value=0)
                for s in STATES:
                    for t in STATES:trans.append(dict(protocol=sp,policy=pol,method=method,scope=scope,original_state=s,final_state=t,n=int(c.loc[s,t])))
        if pol=='joint' and method in ('rlads','hard_abstention','hybrid','prompt','random_42','reversed','restart'):
            for label,sub in [('all_roles',g),('fixed_role',g[g.role==best])]:
                for cluster in ('sample_id','context_group_hash'):
                    delta=sub.final_correct-sub.original_correct;lo,hi=paired_ci(sub,delta,cluster,a.bootstrap);boot.append(dict(protocol=sp,scope=label,method=method,comparison='original',cluster=cluster,n=len(sub),reps=a.bootstrap,seed=42,gain_pp=100*float(delta.mean()),lower_pp=lo,upper_pp=hi))
    # Paired incremental gain against the strong hard-abstention control.
    for sp in PROTOCOLS:
        g=E[(E.protocol==sp)&(E.policy=='joint')]
        h=g[g.method=='hard_abstention'].set_index(['role','sample_id']).final_correct
        for method in ('rlads','hybrid'):
            m=g[g.method==method]
            for label,sub in [('all_roles',m),('fixed_role',m[m.role==best])]:
                base=h.loc[list(zip(sub.role,sub.sample_id))].to_numpy();delta=sub.final_correct.to_numpy()-base
                for cluster in ('sample_id','context_group_hash'):
                    lo,hi=paired_ci(sub,delta,cluster,a.bootstrap);boot.append(dict(protocol=sp,scope=label,method=method,comparison='hard_abstention',cluster=cluster,n=len(sub),reps=a.bootstrap,seed=42,gain_pp=100*float(delta.mean()),lower_pp=lo,upper_pp=hi))
    save('policy_metrics',summ);save('role_metrics',role_summ);save('dataset_metrics',dataset_summ);save('state_transitions',trans);save('paired_bootstrap',boot)
    tar=pd.DataFrame(target_rows);tt=tar.groupby(['protocol','target','detection_type']).agg(n=('sample_id','size'),original_correct=('original_correct','sum'),repair=('repair','sum'),harm=('harm','sum')).reset_index();tt['repair_rate']=tt.repair/(tt.n-tt.original_correct).replace(0,np.nan);tt['harm_rate']=tt.harm/tt.original_correct.replace(0,np.nan);save('target_repair_harm',tt)
    ora=pd.DataFrame(oracle_rows);orag=ora.groupby(['protocol','target','detection_type']).agg(n=('sample_id','size'),repair=('repair','sum'),restart_repair=('restart_repair','sum')).reset_index();orag['repair_rate']=orag.repair/orag.n;save('oracle_repairability',orag)
    for (sp,t),g in ora.groupby(['protocol','target']):
        d=dd[(dd.protocol==sp)&(dd.target==t)];require(len(g)==int(d.truth.sum()) and int(g.detection_type.eq('TP').sum())==int((d.kind=='TP').sum()),('oracle denominator',sp,t))
    fixed=pd.DataFrame(role_summ); fixed=fixed[(fixed.policy=='joint')&(((fixed.role=='direct')&fixed.method.isin(['original','rlads']))|((fixed.role==best)&fixed.method.isin(BASELINES+('hybrid',))))];save('fixed_role_comparison',fixed)
    # Preserve provenance without copying any secrets or historical absolute paths.
    pd.DataFrame([dict(protocol=sp,method=method,missing_states=n) for (sp,method),n in missing.items()],columns=['protocol','method','missing_states']).to_csv(tables/'state_coverage_gaps.csv',index=False)
    E.to_parquet(out/'policy_evidence.parquet',index=False,compression='zstd')
    # Publication-ready vector and raster plot from reconstructed values.
    import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
    z=fixed[(fixed.role==best)&fixed.method.isin(['original','hard_abstention','rlads','hybrid'])].pivot(index='protocol',columns='method',values='accuracy').reindex(PROTOCOLS)
    ax=(100*z).plot.bar(figsize=(8,4));ax.set_ylabel('QA accuracy (%)');ax.set_xlabel('');ax.legend(fontsize=8);ax.figure.tight_layout();ax.figure.savefig(figs/'fixed_role_accuracy.pdf');ax.figure.savefig(figs/'fixed_role_accuracy.png',dpi=300);plt.close(ax.figure)
    status={'status':'VERIFIED_WITH_LIMITATIONS' if missing else 'VERIFIED_CORE','model':a.model,'roles':list(ROLES),'selected_role':best,'protocols':list(PROTOCOLS),'prediction_rows':len(D),'policy_reference_rows':len(P),'baseline_rows':sum(counts.values()),'evidence_rows':len(E),'missing_state_counts':{f'{k[0]}/{k[1]}':v for k,v in missing.items()},'historical_csv_checks':len(checks),'artifact_hashes':artifact_audit,'bootstrap_reps':a.bootstrap,'elapsed_seconds':time.monotonic()-t0,'limitations':['No new inference or API grading.','Recorded latency is not online early-stop latency.','No LODO oracle.','Core analysis only; full paper and training pipeline still pending.']}
    audit.write_text(json.dumps(status,indent=2));print(json.dumps(status,indent=2),flush=True)

if __name__=='__main__':main()
