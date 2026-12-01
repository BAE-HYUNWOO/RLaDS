"""Binary ERM probes: historical IID and source-balanced LODO K=0.

Frozen replay never trains. Fresh fitting is isolated under runs/.
Historical sources: experiments/binary_erm.py, selection.py, NB06, NB08.
"""
import hashlib
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
from .activations import load_activation
from sklearn.linear_model import SGDClassifier
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from .evaluation import ROLES, TARGETS, require, original_success
from .storage import rows, index, registry, cohorts, sha, read_json
from .collection import atomic_json, digest


def threshold(scores, truth, domains=None):
    """Screen: max (TP-FP, positive domains, -FP), support >=5/3/1.
    Calibration: max (TP-FP, -FP), with reject-all as baseline.
    Ties on scores are indivisible; >= is the decision rule.
    """
    s=np.asarray(scores,dtype=np.float64); y=np.asarray(truth,dtype=bool)
    require(s.ndim==y.ndim==1 and len(s)==len(y)>0 and np.isfinite(s).all(),'invalid threshold inputs')
    order=np.argsort(-s,kind='stable');s=s[order];y=y[order]
    tp=np.cumsum(y,dtype=int);fp=np.cumsum(~y,dtype=int)
    ends=np.flatnonzero(np.r_[s[:-1]!=s[1:],True])
    best=(0,0) if domains is None else (-10**20,-10**20,-10**20)
    if domains is not None:
        d=np.asarray(domains)[order]
        npos=np.sum(np.stack([np.cumsum(np.where(d==v,np.where(y,1,-1),0)) for v in np.unique(d)])>0,axis=0)
    tau=float('inf')
    for j in ends:
        if domains is not None:
            if j+1<5 or tp[j]<3 or npos[j]<1:continue
            key=(int(tp[j]-fp[j]),int(npos[j]),-int(fp[j]))
        else:key=(int(tp[j]-fp[j]),-int(fp[j]))
        if key>best:best=key;tau=float(s[j])
    return tau


def metric(s,y,t,domains=None):
    y=np.asarray(y,dtype=bool);s=np.asarray(s);p=s>=t
    tp=int((p&y).sum());fp=int((p&~y).sum());n=len(y)
    r=dict(n=n,tp=tp,fp=fp,fn=int((~p&y).sum()),tn=int((~p&~y).sum()),net=tp-fp,net_rate=(tp-fp)/n if n else 0.)
    if domains is not None:
        d=np.asarray(domains);r['by_dataset']={str(x):metric(s[d==x],y[d==x],t) for x in np.unique(d)}
    return r


def utility(m):
    a=list(m['by_dataset'].values());require(bool(a),'no source domains')
    return float(.65*np.mean([x['net']>0 for x in a])+.35*np.tanh(np.mean([x['net_rate'] for x in a])/.05))


def select_layer(candidates,family):
    require(bool(candidates),'empty candidates')
    if family=='iid':
        eligible=[r for r in candidates if r['valid']['tp']+r['valid']['fp']>=1]
        require(bool(eligible),'no eligible IID candidate (min selected=1)')
        return max(eligible,key=lambda r:(r['valid']['net'],-r['valid']['fp'],-r['layer']))
    require(family=='lodo','unknown family')
    eligible=[r for r in candidates if r['valid']['net']>0] or candidates
    return max(eligible,key=lambda r:(utility(r['valid']),r['valid']['net'],-r['layer']))


def fit_probe(X,y,fit,screen,valid,domains,family,seed=42):
    """IID: float32 + class_weight. LODO: float64 + explicit sample_weight.
    Screen and validation never include held-out domain data in LODO.
    """
    require(family in ('iid','lodo'),'unknown family')
    X=np.asarray(X,dtype=np.float32 if family=='iid' else np.float64)
    y=np.asarray(y,dtype=bool);yf=y[fit].astype(np.int8 if family=='iid' else int)
    counts=np.bincount(yf,minlength=2);require(min(counts)>0,'single-class fit')
    scaler=StandardScaler().fit(X[fit]);A=scaler.transform(X[fit]);B=scaler.transform(X[screen]);V=scaler.transform(X[valid])
    kw=dict(loss='log_loss',alpha=.003,penalty='l2',max_iter=250,tol=.002,average=True,random_state=seed)
    if family=='iid':
        clf=SGDClassifier(**kw,class_weight='balanced');clf.fit(A,yf)
        ss=clf.decision_function(B);vs=clf.decision_function(V)
    else:
        clf=SGDClassifier(**kw);clf.fit(A,yf,sample_weight=len(yf)/(2*counts[yf]))
        ss=B@clf.coef_[0]+clf.intercept_[0];vs=V@clf.coef_[0]+clf.intercept_[0]
    tau=threshold(ss,y[screen],domains[screen])
    w=clf.coef_[0].astype(np.float64);b=float(clf.intercept_[0])
    return dict(w=w,b=np.array(b),mean=scaler.mean_.astype(np.float64),scale=scaler.scale_.astype(np.float64),iid_threshold=np.array(tau)),dict(screen=metric(ss,y[screen],tau,domains[screen]),valid=metric(vs,y[valid],tau,domains[valid]))


def weight_file(path):
    with np.load(path,allow_pickle=False) as z:
        w=z['w'] if 'w' in z.files else z['coef'];b=z['b'] if 'b' in z.files else z['intercept'];mu=z['mean'];scale=z['scale']
        require(w.ndim==1 and w.shape==mu.shape==scale.shape and b.size==1,'invalid probe shapes')
        require(np.isfinite(w).all() and np.isfinite(mu).all() and np.isfinite(b).all() and np.isfinite(scale).all() and (scale>0).all(),'invalid probe values')
        return dict(w=w.copy(),b=float(b.item()),mean=mu.copy(),scale=scale.copy())


def score(X,weights,cal_iid=False):
    """NB08 final export: float64. Historical IID calibration: float32 casts."""
    x=np.asarray(X,dtype=np.float32 if cal_iid else np.float64).copy()
    x-=weights['mean'];x/=weights['scale']
    return np.asarray(x@weights['w']+weights['b'],dtype=np.float64)


def load_features(folder,keys,layers,workers=4):
    from concurrent.futures import ThreadPoolExecutor
    indices=np.asarray(layers,dtype=int)-1
    require(len(indices)>0 and min(indices)>=0,'one-based layers required')
    shape=load_activation(folder,keys[0],'g_first').shape
    require(len(shape)==2 and max(indices)<shape[0],'layer out of range')
    data=np.empty((len(keys),len(indices),shape[1]),dtype=np.float16)
    def read(i):
        a=load_activation(folder,keys[i],'g_first');require(a.shape==shape and a.dtype==np.float16,'activation shape/dtype mismatch')
        v=a[indices];require(np.isfinite(v).all(),'nonfinite activation');data[i]=v
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for i,_ in enumerate(ex.map(read,range(len(keys))),1):
            if i%1000==0 or i==len(keys):print(f'[FEATURE] {folder.name} {i:,}/{len(keys):,}',flush=True)
    return data


def inputs(root,model,role,collection_run=None):
    with (root/'data/benchmarks/questions.jsonl').open(encoding='utf-8') as f:manifest=[json.loads(line) for line in f if line.strip()]
    M=index(manifest,lambda r:r['key'])
    iid=registry(root,'iid_ood',M);lodo=registry(root,'lodo',M)
    for reg in (iid,lodo):
        for dataset,parts in reg['parts'].items():
            for field in ('context_group_hash','context_sha256','source_group_id'):
                seen=set()
                for keys in parts.values():
                    values={M[k][field] for k in keys};require(not seen.intersection(values),('context leakage',dataset,field));seen.update(values)
    if collection_run:
        path=root/'runs'/model/collection_run/role;gp=path/'grades.parquet';act=path/'activations'
    else:gp=root/'results'/model/'original/grades.parquet';act=root/'cache/activations'/model/role
    G=index((r for r in rows(gp) if r['role']==role),lambda r:r['key'])
    require(set(G)==set(M),'complete benchmark grading required')
    labels={}
    for k,g in G.items():
        a=M[k]['gold_answerability'];b=g['response_behavior'];require(a==g['gold_answerability'] and b in ('answer','abstain','invalid'),'invalid grade')
        labels[k]='Invalid' if b=='invalid' else ('Ans' if b=='answer' else 'Abs')+a
    return M,G,labels,iid,lodo,act,gp


def replay(root,model,roles,workers=4):
    """Independently score frozen hidden states and compare stored scores/alerts."""
    reg=read_json(root/'artifacts'/model/'detectors/registry.json');p=root/'results'/model/'detection/predictions.parquet'
    lookup=index(reg,lambda r:(r['role'],r['target'],r.get('fold')))
    allrows=[r for r in rows(p) if r['role'] in roles];require(bool(allrows),'no prediction rows')
    audits=[]
    for role in roles:
        M,G,labels,iid,lodo,act,_=inputs(root,model,role)
        records=[r for r in allrows if r['role']==role]
        keys=sorted({r['sample_id'] for r in records});layers=sorted({r['detector_layer'] for r in records});ix={k:i for i,k in enumerate(keys)};li={l:i for i,l in enumerate(layers)}
        data=load_features(act,keys,layers,workers);groups=defaultdict(list)
        for r in records:groups[(r['protocol'],r['target'],r.get('heldout'))].append(r)
        cohort,folds=cohorts(iid,lodo)
        expected={(sp,t,folds[k] if sp.startswith('lodo') else None,k) for sp,ks in cohort.items() for k in ks if labels[k]!='Invalid' for t in TARGETS}
        actual={(r['protocol'],r['target'],r.get('heldout'),r['sample_id']) for r in records};require(len(actual)==len(records) and actual==expected,'prediction coverage mismatch')
        for (sp,t,h),rr in sorted(groups.items(),key=lambda a:str(a[0])):
            entry=lookup[role,t,h];wp=root/entry['model_path'];require(sha(wp)==entry['weight_sha256'],'weight hash mismatch')
            layer=entry['layer'];require(all(r['detector_layer']==layer for r in rr),'layer mismatch')
            tau=float(entry['cal_threshold'] if sp.endswith('_cal') else entry['threshold']) if (entry['cal_threshold'] if sp.endswith('_cal') else entry['threshold']) is not None else float('inf')
            require(all(float(r['threshold'])==tau for r in rr),'threshold mismatch')
            X=data[[ix[r['sample_id']] for r in rr],li[layer],:];s=score(X,weight_file(wp));old=np.array([r['detector_score'] for r in rr]);alert=s>=tau;oldalert=np.array([r['detector_prediction'] for r in rr],dtype=bool)
            require(all(labels[r['sample_id']]==r['original_state'] for r in rr),'label mismatch')
            require(all(r['model_path']==entry['model_path'] for r in rr),'model path mismatch')
            for r,pred in zip(rr,alert):
                truth=labels[r['sample_id']]==t;kind=('TP' if truth else 'FP') if pred else ('FN' if truth else 'TN')
                require(kind==r['detection_type'],('confusion label mismatch',role,sp,t,r['sample_id']))
            require(np.allclose(s,old,rtol=1e-8,atol=1e-8),('score mismatch',role,sp,t,h,float(np.max(np.abs(s-old)))))
            mismatches=int((alert!=oldalert).sum())
            require(not mismatches,('alert mismatch',role,sp,t,h,mismatches))
            audits.append(dict(role=role,protocol=sp,target=t,heldout=h,n=len(rr),max_abs_score_error=float(np.max(np.abs(s-old))),alert_mismatches=mismatches))
        print(f'[PASS] {role}: {len(records):,} scores and alerts',flush=True);del data
    return dict(status='VERIFIED_FROZEN_SCORES',model=model,roles=list(roles),rows=len(allrows),groups=len(audits),max_abs_score_error=max(x['max_abs_score_error'] for x in audits),alert_mismatches=0,gpu=False,api=False,training=False)


def pool(reg,ds,ps):return [k for d in ds for p in ps for k in reg['parts'][d][p]]

def partitions(M,labels,iid,lodo,family,heldout=None):
    if family=='iid':
        # Exact manifest order used in original IID binary_erm.py.
        ds=iid['iid_datasets'];membership={k:p for d in ds for p in ('fit','screen','valid') for k in iid['parts'][d][p]}
        get=lambda part:[k for k in M if membership.get(k)==part and labels[k]!='Invalid']
        cal=sorted(k for k in pool(iid,iid['ood_datasets'],['cal']) if labels[k]!='Invalid')
        evals={'iid_valid':get('valid'),'iid_test':pool(iid,ds,['test']),'ood_zero':pool(iid,iid['ood_datasets'],['holdout']),'ood_cal':pool(iid,iid['ood_datasets'],['holdout'])}
        out=dict(fit=get('fit'),screen=get('screen'),valid=get('valid'),cal=cal)
    else:
        ds=[d for d in lodo['datasets'] if d!=heldout]
        out={p:pool(lodo,ds,[p]) for p in ('fit','screen','valid')};out['cal']=pool(lodo,[heldout],['screen']);ev=pool(lodo,[heldout],['fit','valid']);evals={'lodo_zero':ev,'lodo_cal':ev}
    out={p:[k for k in ks if labels[k]!='Invalid'] for p,ks in out.items()};evals={p:[k for k in ks if labels[k]!='Invalid'] for p,ks in evals.items()}
    sets=[set(v) for v in out.values()];require(sum(map(len,sets))==len(set.union(*sets)),'partition overlap')
    train=set.union(*sets);require(all(not train.intersection(v) for p,v in evals.items() if p!='iid_valid'),'heldout leakage')
    return out,evals


def atomic_npz(path,**payload):
    path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix('.tmp.npz');np.savez_compressed(tmp,**payload);tmp.replace(path)


def train(root,model,roles,family,layers,run,collection_run=None,workers=4):
    """Fit only on authorized fit/screen/validation; evaluate selected layers afterwards.
    Per-candidate atomic resume. Never overwrites frozen artifacts.
    """
    import sklearn
    import pandas as pd
    out=root/'runs'/model/run/'detectors'/family;out.mkdir(parents=True,exist_ok=True)
    run_config=dict(model=model,roles=list(roles),family=family,layers=list(layers),collection_run=collection_run,version='binary_erm_v1')
    run_protocol=out/'run_protocol.json'
    if run_protocol.exists():require(read_json(run_protocol)==run_config,'Run settings changed; choose a new run name')
    else:atomic_json(run_protocol,run_config)
    atomic_json(out/'audit.json',dict(status='RUNNING',**run_config))
    selected=[];predictions=[];candidate_rows=[];start=time.monotonic()
    def enc(v):return float(v) if np.isfinite(v) else 'inf'
    with threadpool_limits(limits=1):
        for role in roles:
            M,G,labels,iid,lodo,act,gp=inputs(root,model,role,collection_run)
            folds=[None] if family=='iid' else lodo['datasets']
            plans={h:partitions(M,labels,iid,lodo,family,h) for h in folds}
            keys=sorted({k for parts,evs in plans.values() for ks in [*parts.values(),*evs.values()] for k in ks})
            ix={k:i for i,k in enumerate(keys)};data=load_features(act,keys,layers,workers);ds=np.asarray([M[k]['dataset'] for k in keys])
            feature_sha=hashlib.sha256(memoryview(np.ascontiguousarray(data)).cast('B')).hexdigest()
            cfg=dict(version='binary_erm_v1',model=model,role=role,family=family,layers=list(layers),collection_run=collection_run,manifest_sha=sha(root/'data/benchmarks/questions.jsonl'),registry_sha=sha(root/'data/splits'/('iid_ood.json' if family=='iid' else 'lodo.json')),grade_sha=sha(gp),keys_sha=digest(keys),feature_sha=feature_sha,numpy=np.__version__,sklearn=sklearn.__version__,seed=42)
            sig=digest(cfg);cp=out/role/'protocol.json'
            if cp.exists():require(read_json(cp)==cfg,'resume mismatch; choose another run')
            else:atomic_json(cp,cfg)
            count=0;total=len(folds)*len(TARGETS)*len(layers)
            for h,(parts,evs) in plans.items():
                ids={p:np.asarray([ix[k] for k in ks],dtype=int) for p,ks in parts.items()}
                for target in TARGETS:
                    y=np.asarray([labels[k]==target for k in keys]);candidates=[]
                    for j,layer in enumerate(layers):
                        dest=out/role/(h or 'iid')/target/f'L{layer:02d}.npz'
                        if dest.exists():
                            with np.load(dest,allow_pickle=False) as z:
                                require(str(z['signature'].item())==sig,'candidate signature mismatch');m=json.loads(str(z['metrics'].item()))
                            weights=weight_file(dest)
                            require(m['layer']==layer and m['role']==role and m['target']==target and m['fold']==h,'candidate identity mismatch')
                        else:
                            X=data[:,j,:];weights,metrics=fit_probe(X,y,ids['fit'],ids['screen'],ids['valid'],ds,family)
                            tau=float(weights['iid_threshold']);m=dict(role=role,target=target,fold=h,layer=layer,threshold=enc(tau),**metrics)
                            atomic_npz(dest,**weights,signature=np.array(sig),metrics=np.array(json.dumps(m,allow_nan=False)))
                        m={**m,'path':str(dest.relative_to(root))};candidates.append(m);candidate_rows.append({**m,'screen':json.dumps(m['screen']),'valid':json.dumps(m['valid'])});count+=1
                        if count%6==0 or count==total:print(f'[FIT] {role} {count}/{total} ({100*count/total:.1f}%)',flush=True)
                    best=select_layer(candidates,family);w=weight_file(root/best['path']);j=layers.index(best['layer']);tau=float(best['threshold'])
                    # Calibrate only AFTER selecting the layer on source validation.
                    cal=ids['cal'];ct=threshold(score(data[cal,j,:],w,cal_iid=family=='iid'),y[cal]);selected.append({**best,'cal_threshold':enc(ct),'weight_sha256':sha(root/best['path'])})
                    for sp,ks in evs.items():
                        ii=np.asarray([ix[k] for k in ks],dtype=int);s=score(data[ii,j,:],w);t=ct if sp.endswith('_cal') else tau
                        for k,v,truth in zip(ks,s,y[ii]):
                            alert=bool(v>=t);g=G[k];m=M[k]
                            predictions.append(dict(model=model,protocol=sp,split=sp,heldout=h,role=role,target=target,sample_id=k,dataset=m['dataset'],context_group_hash=m['context_group_hash'],answerable=m['gold_answerability'],original_state=labels[k],original_correct=g['answer_correct'],original_success=original_success(m['gold_answerability'],g),detector_layer=best['layer'],detector_score=float(v),threshold=t,detector_prediction=alert,detection_type=('TP' if truth else 'FP') if alert else ('FN' if truth else 'TN'),model_path=best['path'],activation_path=str((act/(k+'.npz')).relative_to(root))))
            del data
    atomic_json(out/'registry.json',selected)
    for name,records in [('candidates',candidate_rows),('predictions',predictions)]:
        p=out/(name+'.parquet');tmp=p.with_suffix('.tmp.parquet');pd.DataFrame(records).to_parquet(tmp,index=False,compression='zstd');tmp.replace(p)
    audit=dict(status='FRESH_FIT_COMPLETE',model=model,family=family,roles=list(roles),layers=list(layers),candidates=len(candidate_rows),selected=len(selected),predictions=len(predictions),elapsed_seconds=time.monotonic()-start,gpu=False,api=False,exact_historical_refit_verified=False)
    atomic_json(out/'audit.json',audit);return audit
