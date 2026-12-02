"""Notebook 02: frozen evidence audit and matched CPU probe experiments.
All new fitting is on signed IID fit; screen calibrates; validation is historical.
No generation, API, or backbone training in this module.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from .storage import rows, read_json, registry, sha, verify_frozen_artifacts
from .evaluation import ROLES, require
from .collection import atomic_json, digest
from .utility import save
from .activations import load_activation, shard_index
from .steering import direction_index

MODEL='qwen3_8b'
TARGETS=('AbsA','AnsU')

def freeze_offline(root, out):
    base=root/'results'/MODEL/'additional_experiments/01_utility'
    expected=dict(role='sufficiency',policy='hybrid',priority='AnsU',tau_absa='21.446746826171875',tau_ansu='43.19404602050781',penalty=0.,budget=1.,selection_split='iid_valid')
    matches=[]
    for p in [base/'bounds/3628f68b6669c1ac/recommended_policy.json']:
        r=read_json(p)
        if all(r.get(k)==v for k,v in expected.items()) and r.get('certified_no_better_candidate') is True and r.get('optimality_gap_upper')==0:
            s=pd.read_csv(p.parent/'bounds_summary.csv'); q=s[(s.scope=='all_roles')&(s.scope_policy=='hybrid')&(s.penalty==0)&(s.budget==1)]
            require(len(q)==1,'ambiguous bounds recommendation'); x=q.iloc[0]
            require(x.role==r['role'] and x.policy==r['policy'] and x.priority==r['priority'] and np.isclose(x.tau_absa,float(r['tau_absa']),rtol=0,atol=1e-10) and np.isclose(x.tau_ansu,float(r['tau_ansu']),rtol=0,atol=1e-10) and x.missing==0 and x.optimality_gap_upper<=1e-12 and np.isclose(x.accuracy,r['validation_accuracy']) and x.regen==r['regeneration_count'],'bounds evidence mismatch')
            matches.append((p,r))
    require(len(matches)==1,('expected exactly one matching bounds run',len(matches)))
    p,r=matches[0]; record=dict(r,status='frozen_offline_reference',source=str(p.relative_to(root)),source_sha256=sha(p),bounds_sha256=sha(p.parent/'bounds_summary.csv'),detector_registry_sha256=sha(root/'artifacts'/MODEL/'detectors/registry.json'),direction_registry_sha256=sha(root/'artifacts'/MODEL/'directions/registry.json'),online_policy_validated=False,independent_holdout_validated=False)
    dest=base/'frozen_offline_reference.json'
    if dest.exists():require(read_json(dest)==record,'existing freeze differs; refusing overwrite')
    else:atomic_json(dest,record)
    return record

def metrics(y,s,p):
    from sklearn.metrics import roc_auc_score, average_precision_score
    y=np.asarray(y,bool); s=np.asarray(s,float);p=np.asarray(p,bool)
    tp=int((y&p).sum());fp=int((~y&p).sum());fn=int((y&~p).sum());tn=int((~y&~p).sum())
    return dict(n=len(y),positive=int(y.sum()),tp=tp,fp=fp,fn=fn,tn=tn,auroc=float(roc_auc_score(y,s)) if y.any() and (~y).any() else np.nan,auprc=float(average_precision_score(y,s)) if y.any() and (~y).any() else np.nan,net=tp-fp,precision=tp/(tp+fp) if tp+fp else np.nan,recall=tp/(tp+fn) if tp+fn else np.nan)

def audit(root,roles):
    hashes=verify_frozen_artifacts(root,MODEL)
    M={r['key']:r for r in rows(root/'data/benchmarks/questions.parquet')}; iid=registry(root,'iid_ood',M)
    G={(r['role'],r['key']):r for r in rows(root/'results'/MODEL/'original/grades.parquet') if r['role'] in roles}
    counts=[]
    for role in roles:
        require(all((role,k) in G for k in M),'missing grades')
        idx=shard_index(str((root/'cache/activations'/MODEL/role).resolve()));require(set(idx)==set(M),'activation key mismatch')
        for part in ('fit','screen','valid'):
            keys=[k for d in iid['iid_datasets'] for k in iid['parts'][d][part]]
            labels=[label(M[k],G[role,k]) for k in keys];counts.append(dict(role=role,split=part,n=len(keys),**{x:labels.count(x) for x in ('AnsA','AbsA','AnsU','AbsU','Invalid')}))
    D=direction_index(root,MODEL); geometry=[]
    for t in TARGETS:
        for i,a in enumerate(roles):
            ra,va=D[None,a,t]
            for b in roles[i+1:]:
                rb,vb=D[None,b,t];same=ra['layer']==rb['layer'];geometry.append(dict(target=t,role_a=a,role_b=b,layer_a=ra['layer'],layer_b=rb['layer'],method_a=ra['method'],method_b=rb['method'],same_layer=same,cosine=float(np.dot(va.astype(float),vb.astype(float))/(np.linalg.norm(va.astype(float))*np.linalg.norm(vb.astype(float)))) if same else np.nan))
    pred=pd.DataFrame(r for r in rows(root/'results'/MODEL/'detection/predictions.parquet') if r['role'] in roles and r['protocol']=='iid_valid')
    results=[]
    for (role,t),g in pred.groupby(['role','target']):
        results.append(dict(role=role,target=t,split='iid_valid',**metrics(g.original_state==t,g.detector_score,g.detector_prediction)))
    # Existing oracle/steering evidence inventory only. No causal interpretation or test scores.
    src=root/'results'/MODEL; inventory=[]
    for rel in ('validation/graded_steering.parquet','validation/verified_pilot_evidence.parquet','intervention/target_outcomes.parquet','diagnostics/oracle/target_outcomes.parquet'):
        p=src/rel
        if p.is_file():
            import pyarrow.parquet as pq
            f=pq.ParquetFile(p);inventory.append(dict(path=rel,n=f.metadata.num_rows,columns=','.join(f.schema_arrow.names),sha256=sha(p)))
        else:inventory.append(dict(path=rel,n=0,columns='',sha256='missing'))
    return M,G,iid,dict(counts=pd.DataFrame(counts),frozen_detection=pd.DataFrame(results),direction_geometry=pd.DataFrame(geometry),inventory=pd.DataFrame(inventory)),hashes

def label(q,g):
    b=g['response_behavior'];a=q['gold_answerability'];require(a in ('A','U') and b in ('answer','abstain','invalid'),'bad label')
    return 'Invalid' if b=='invalid' else ('Ans' if b=='answer' else 'Abs')+a

def select_keys(M,iid,mode,seed,limits):
    rng=np.random.default_rng(seed); out={}
    for part in ('fit','screen','valid'):
        keys=[]
        for d in iid['iid_datasets']:
            for a in ('A','U'):
                k=sorted(k for k in iid['parts'][d][part] if M[k]['gold_answerability']==a)
                if mode!='full': k=list(rng.permutation(k)[:limits[part]])
                keys.extend(k)
        out[part]=sorted(keys)
    require(not(set(out['fit'])&set(out['screen']) or set(out['fit'])&set(out['valid']) or set(out['screen'])&set(out['valid'])),'split overlap')
    return out

def fit_scores(X,y,fit,seed):
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import SGDClassifier
    sc=StandardScaler().fit(X[fit]);Y=sc.transform(X)
    if len(np.unique(y[fit]))<2:return None
    clf=SGDClassifier(loss='log_loss',alpha=.003,penalty='l2',max_iter=250,tol=.002,average=True,random_state=seed,class_weight=None).fit(Y[fit],y[fit])
    return clf.predict_proba(Y),clf.classes_

def probe_families(X,labels,fit,seed):
    """Unweighted probability fits, product scores are an independence approximation."""
    U=np.isin(labels,['AnsU','AbsU']); B=np.isin(labels,['AbsA','AbsU']); out={}
    def binary(y):
        v=fit_scores(X,y,fit,seed)
        return None if v is None else v[0][:,list(v[1]).index(True)]
    pu=binary(U);pb=binary(B)
    for t in TARGETS:
        if pu is not None:out[t,'answerability_only']=1-pu if t=='AbsA' else pu
        if pb is not None:out[t,'behavior_only']=pb if t=='AbsA' else 1-pb
        if pu is not None and pb is not None:out[t,'factorized']=(1-pu)*pb if t=='AbsA' else pu*(1-pb)
        p=binary(labels==t)
        if p is not None:out[t,'error_specific']=p
    unified=binary(np.isin(labels,TARGETS))
    if unified is not None:
        for t in TARGETS:out[t,'unified_mismatch']=unified
    v=fit_scores(X,labels,fit,seed)
    if v is not None:
        for t in TARGETS:
            if t in v[1]:out[t,'four_state']=v[0][:,list(v[1]).index(t)]
    return out

def run_probes(root,M,G,iid,roles,layers,reps,mode,seed,limits,out):
    from .detection import threshold
    from threadpoolctl import threadpool_limits
    splits=select_keys(M,iid,mode,seed,limits); atomic_json(out/'split_keys.json',splits)
    frames=[];scores=[]; failures=[]
    for role in roles:
        keys=[k for p in ('fit','screen','valid') for k in splits[p] if label(M[k],G[role,k])!='Invalid']; y=np.array([label(M[k],G[role,k]) for k in keys]); domain=np.array([M[k]['dataset'] for k in keys]); masks={p:np.isin(keys,v) for p,v in splits.items()}
        for rep in reps:
            for layer in layers:
                dest=out/f'probe_{role}_{rep}_{layer}.csv'; sd=dest.with_name(dest.stem+'_scores.parquet'); fd=dest.with_name(dest.stem+'_skips.json')
                if dest.is_file() and sd.is_file() and fd.is_file():frames.append(pd.read_csv(dest));scores.append(pd.read_parquet(sd));failures.extend(read_json(fd)); print('[RESUME]',role,rep,layer,flush=True);continue
                X=np.stack([load_activation(root/'cache/activations'/MODEL/role,k,rep)[layer-1] for k in keys]).astype(np.float32); require(np.isfinite(X).all(),'nonfinite features')
                with threadpool_limits(limits=4):pred=probe_families(X,y,masks['fit'],seed)
                rec=[];sr=[];sk=[]
                for t in TARGETS:
                    for family in ('answerability_only','behavior_only','factorized','error_specific','unified_mismatch','four_state'):
                        if (t,family) not in pred:sk.append(dict(role=role,rep=rep,layer=layer,target=t,family=family,reason='single_class_fit'));continue
                        s=pred[t,family]; truth=y==t; screen=masks['screen'];val=masks['valid'];tau=threshold(s[screen],truth[screen]);p=s[val]>=tau
                        rec.append(dict(role=role,representation=rep,layer=layer,target=t,family=family,threshold=tau,**metrics(truth[val],s[val],p)))
                        sr.extend(dict(role=role,representation=rep,layer=layer,target=t,family=family,sample_id=k,truth=bool(z),score=float(a),alert=bool(b)) for k,z,a,b in zip(np.array(keys)[val],truth[val],s[val],p))
                f=pd.DataFrame(rec);sframe=pd.DataFrame(sr);require(not f.empty,'no trainable probes');save(sframe,sd);atomic_json(fd,sk);save(f,dest);frames.append(f);scores.append(sframe);failures.extend(sk);print('[PROBE]',role,rep,layer,'families',len(f),'valid',int(masks['valid'].sum()),flush=True)
    return pd.concat(frames,ignore_index=True),pd.concat(scores,ignore_index=True),failures

def random_gating(g,a,b,seed=42,repeats=200):
    """Match number of each action, randomly choose disjoint historically eligible rows.
    All missing outcomes stay bounded; no resampling to find known actions.
    """
    g=g.sort_values('sample_id').reset_index(drop=True); n=len(g)
    o=g.original.to_numpy(int); gold=g.gold.to_numpy(); eligible=np.flatnonzero(g.score_AbsA.notna().to_numpy() & g.score_AnsU.notna().to_numpy())
    bb=np.flatnonzero(g.score_AnsU.to_numpy()>=b); aa=np.flatnonzero((g.score_AbsA.to_numpy()>=a)&~np.isin(np.arange(n),bb))
    require(len(aa)+len(bb)<=len(eligible),'invalid action counts')
    steer=g.steer_AbsA.to_numpy(float)
    def compute(A,B,kind,i):
        f=o.astype(float);f[A]=steer[A];f[B]=(gold[B]=='U').astype(int);m=int(np.isnan(f).sum());lo=float(np.nansum(f)/n);hi=lo+m/n
        return dict(kind=kind,draw=i,n=n,hard=len(B),regen=len(A),missing=m,accuracy_lower=lo,accuracy_upper=hi,accuracy=lo if not m else np.nan)
    rec=[compute(aa,bb,'detector',-1)];rng=np.random.default_rng(seed)
    for i in range(repeats):
        x=rng.permutation(eligible);rec.append(compute(x[:len(aa)],x[len(aa):len(aa)+len(bb)],'random',i))
    return pd.DataFrame(rec)

def random_from_reference(root, frozen, roles, seed, repeats):
    require(frozen is not None,'freeze offline reference first')
    p=root/frozen['source']; data=pd.read_parquet(p.parent/'action_evidence.parquet');require(set(data.split)=={'iid_valid'},'unexpected evidence split')
    out=[]
    for role in roles:
        g=data[data.role==role];require(len(g)==1003 and g.sample_id.is_unique,'unexpected validation cohort')
        a=float(g.tau_AbsA.dropna().iloc[0]);b=float(g.tau_AnsU.dropna().iloc[0]);require(g.tau_AbsA.dropna().nunique()==g.tau_AnsU.dropna().nunique()==1,'nonconstant thresholds')
        if role==frozen['role']:require(a==float(frozen['tau_absa']) and b==float(frozen['tau_ansu']),'reference threshold mismatch')
        r=random_gating(g,a,b,seed,repeats);r['role']=role;out.append(r)
        if role==frozen['role']:require(np.isclose(r.iloc[0].accuracy,frozen['validation_accuracy']) and r.iloc[0].regen==frozen['regeneration_count'],'reference replay mismatch')
    return pd.concat(out,ignore_index=True)
