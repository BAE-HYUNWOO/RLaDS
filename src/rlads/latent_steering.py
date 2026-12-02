"""Matched factorial intervention on a fixed historical validation diagnostic cohort."""
from pathlib import Path
import itertools, time, gc, hashlib, random
import numpy as np
import pandas as pd
from .latent import label, MODEL, TARGETS
from .storage import rows, read_json, sha
from .collection import capture_protocol, open_checkpoint, records, put, atomic_json, digest
from .evaluation import original_success, require
from .activations import load_activation
from .utility import save
from . import grading

METHODS=('marginal_mean','conditional_mean','error_erm')
def unit(v):
    v=np.asarray(v,dtype=np.float64); n=np.linalg.norm(v)
    require(np.isfinite(n) and n>0,'degenerate direction'); return (v/n).astype(np.float32)

def fit_vectors(X,y,target,seed):
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import SGDClassifier
    from threadpoolctl import threadpool_limits
    bad=y==target; good=y=={'AbsA':'AnsA','AnsU':'AbsU'}[target]
    answer=np.isin(y,['AnsA','AnsU']); desired=answer if target=='AbsA' else ~answer
    require(bad.any() and good.any() and desired.any() and (~desired).any(),'missing contrast class')
    with threadpool_limits(limits=4):
        sc=StandardScaler().fit(X); clf=SGDClassifier(loss='log_loss',alpha=.003,max_iter=1000,tol=.002,average=True,class_weight='balanced',random_state=seed).fit(sc.transform(X),bad)
    return {'marginal_mean':unit(X[desired].mean(0,dtype=np.float64)-X[~desired].mean(0,dtype=np.float64)), 'conditional_mean':unit(X[good].mean(0,dtype=np.float64)-X[bad].mean(0,dtype=np.float64)), 'error_erm':unit(-clf.coef_.ravel()/sc.scale_)}

def cohort(M,G,iid,roles,cap,seed):
    keys=sorted(k for d in iid['iid_datasets'] for k in iid['parts'][d]['valid']); result=[]
    for role in roles:
        for s in ('AnsA','AbsA','AnsU','AbsU'):
            pool=[k for k in keys if label(M[k],G[role,k])==s]
            rng=np.random.default_rng(seed); chosen=sorted(rng.permutation(pool)[:cap].tolist())
            result.extend(dict(role=role,sample_id=k,historical_state=s,stratum_n=len(pool),sample_n=len(chosen)) for k in chosen)
    return result

def directions(root,M,G,iid,roles,layer,seed,out):
    fit=sorted(k for d in iid['iid_datasets'] for k in iid['parts'][d]['fit']); V={}; norms={}; pooled={}
    for rep in ('pre','g_first'):
        # Role-level vectors are averaged with equal role weight.
        for role in roles:
            keys=[k for k in fit if label(M[k],G[role,k])!='Invalid']; y=np.array([label(M[k],G[role,k]) for k in keys]); X=np.stack([load_activation(root/'cache/activations'/MODEL/role,k,rep)[layer-1] for k in keys]).astype(np.float32)
            for t in TARGETS:
                for m,v in fit_vectors(X,y,t,seed).items():V[role,rep,t,m]=v
                good=y=={'AbsA':'AnsA','AnsU':'AbsU'}[t]; bad=y==t
                norms[role,rep,t]=float(np.linalg.norm(X[good].mean(0,dtype=np.float64)-X[bad].mean(0,dtype=np.float64)))
            print('[DIRECTION]',role,rep,flush=True)
        # Shared direction trained on equal role-level contributions: mean of unit role vectors.
        for t,m in itertools.product(TARGETS,METHODS):V['shared',rep,t,m]=unit(np.stack([V[r,rep,t,m] for r in roles]).mean(0))
    np.savez_compressed(out/'directions.npz',**{'__'.join(k):v for k,v in V.items()})
    atomic_json(out/'norms.json',{'__'.join(k):v for k,v in norms.items()});return V,norms

# Same left-padded decoding backend for all conditions, including control. First-token
# hook is attached only during the first decode forward (not during prefill).
def generate(model,tok,blocks,ids,layer,vector,scale,timing):
    import torch,inspect
    from .steering import apply_last
    B=len(ids); L=max(map(len,ids)); dev=model.device
    eos=model.generation_config.eos_token_id
    if eos is None:eos=tok.eos_token_id
    eos=set(eos if isinstance(eos,(list,tuple)) else [eos]); pad=tok.pad_token_id if tok.pad_token_id is not None else next(iter(eos))
    x=torch.tensor([[pad]*(L-len(a))+a for a in ids],device=dev);mask=torch.tensor([[0]*(L-len(a))+[1]*len(a) for a in ids],device=dev)
    extra={'logits_to_keep':1} if 'logits_to_keep' in inspect.signature(model.forward).parameters else ({'num_logits_to_keep':1} if 'num_logits_to_keep' in inspect.signature(model.forward).parameters else {})
    delta=torch.as_tensor(np.repeat((vector*scale)[None,:],B,axis=0),device=dev,dtype=torch.float32); seen=[]
    def hook(m,inp,out):
        h=out[0] if isinstance(out,(tuple,list)) else out;seen.append(1); h=apply_last(h,delta)
        return (h,*out[1:]) if isinstance(out,tuple) else [h,*out[1:]] if isinstance(out,list) else h
    def forward(edit,**kw):
        handle=blocks[layer-1].register_forward_hook(hook) if edit else None
        try:return model(use_cache=True,return_dict=True,**extra,**kw)
        finally:
            if handle:handle.remove()
    start=time.perf_counter();emitted=[[] for _ in ids];finished=[False]*B
    with torch.inference_mode():
        out=forward(scale!=0 and timing=='pre',input_ids=x,attention_mask=mask,position_ids=(mask.cumsum(1)-1).clamp_min(0))
        for step in range(64):
            nxt=out.logits[:,-1].argmax(-1)
            for i,v in enumerate(nxt.tolist()):
                if not finished[i]:emitted[i].append(v);finished[i]=v in eos
            if all(finished) or step==63:break
            past=out.past_key_values;del out
            mask=torch.cat([mask,torch.ones((B,1),device=dev,dtype=mask.dtype)],1)
            out=forward(scale!=0 and timing=='g_first' and step==0,input_ids=nxt[:,None],attention_mask=mask,position_ids=(mask.sum(1)-1)[:,None],past_key_values=past)
    require(len(seen)<=1 and (scale==0 or timing!='pre' or len(seen)==1),'hook count')
    if dev.type=='cuda':torch.cuda.synchronize()
    elapsed=(time.perf_counter()-start)*1000
    return [dict(response_text=tok.decode(a,skip_special_tokens=True),raw_output=tok.decode(a,skip_special_tokens=False),generated_token_ids=a,finish_reason='eos' if done else 'length',input_tokens=len(ids[i]),output_tokens=len(a),batch_size=B,amortized_latency_ms=elapsed/B,hook_executed=bool(seen) and (timing!='g_first' or a[0] not in eos)) for i,(a,done) in enumerate(zip(emitted,finished))]

def run(root,M,G,iid,roles,out,layer=24,cap=20,alphas=(1.,3.),batch=8,max_batch_tokens=8192,seed=42,concurrency=8,allow_gpu=True,allow_api=True):
    import torch, fcntl
    from concurrent.futures import ThreadPoolExecutor,as_completed
    from .generation import _create_model,_user_message
    require(batch>=1 and cap>=1 and all(a>0 for a in alphas),'bad config')
    out.mkdir(parents=True,exist_ok=True)
    C=cohort(M,G,iid,roles,cap,seed);require(C,'empty cohort'); atomic_json(out/'cohort.json',C)
    cfg=read_json(root/'configs/models/qwen3_8b.json');cfg['seed']=seed;require(cfg['max_new_tokens']==64,'token budget mismatch')
    p,_,mp=capture_protocol(root,MODEL,cfg,roles[0],list(M.values()),root/'data/benchmarks/questions.jsonl')
    settings=read_json(root/'results'/MODEL/'intervention/provenance/iid_ood/settings.json');prompt=(root/'prompts/deepseek_judge.txt').read_text().strip(); judge=settings['judge'];require(hashlib.sha256(prompt.encode()).hexdigest()==settings['judge_prompt'],'judge drift')
    protocol=dict(model=p,cohort=C,layer=layer,alphas=list(alphas),batch=batch,max_batch_tokens=max_batch_tokens,roles=roles,seed=seed,code=sha(Path(__file__)),grades=sha(root/'results'/MODEL/'original/grades.parquet'),registry=sha(root/'data/splits/iid_ood.json'),shards={str(f.relative_to(root)):sha(f) for r in roles for f in sorted((root/'cache/activations'/MODEL/r/'shards').glob('*.json'))},judge=judge,prompt=settings['judge_prompt'])
    # Bind every run to model, split, cohort and implementation before writing checkpoints.
    with (out/'run.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        db=open_checkpoint(out/'generation.sqlite',protocol); gd=open_checkpoint(out/'grading.sqlite',protocol)
        try:
            done=records(db); grades=records(gd); vp=out/'directions.npz'; npth=out/'norms.json'
            if vp.exists() and npth.exists():
                with np.load(vp,allow_pickle=False) as z:V={tuple(k.split('__')):z[k].copy() for k in z.files}
                norms={tuple(k.split('__')):v for k,v in read_json(npth).items()}
            else:V,norms=directions(root,M,G,iid,roles,layer,seed,out)
            systems=read_json(root/'prompts/roles.json'); original={(r['role'],r['key']):r for r in rows(root/'results'/MODEL/'original/generations.parquet')}; conds=[('control','none','none','none',0.)]+list(itertools.product(TARGETS,('shared','role_specific'),('pre','g_first'),METHODS,alphas)); total=len(C)*len(conds);start=time.monotonic();new=0
            print('[GENERATION]',len(done),'/',total,flush=True)
            if len(done)<total and allow_gpu:
                random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed);torch.backends.cuda.matmul.allow_tf32=False
                tok,net,blocks=_create_model(mp)
                try:
                    for role in roles:
                        items=[]
                        for r in C:
                            if r['role']!=role:continue
                            k=r['sample_id'];text=tok.apply_chat_template([{'role':'system','content':systems[role]['system_prompt']},{'role':'user','content':_user_message(M[k])}],tokenize=False,add_generation_prompt=True,enable_thinking=False);ids=tok(text,add_special_tokens=False,truncation=False)['input_ids'];require(len(ids)==original[role,k]['input_tokens'],'prompt length mismatch');items.append((k,ids))
                        items.sort(key=lambda a:(len(a[1]),a[0])); chunks=[]
                        while items:
                            n=min(batch,len(items))
                            while n>1 and n*len(items[n-1][1])>max_batch_tokens:n=max(1,n//2)
                            chunks.append(items[:n]);items=items[n:]
                        for chunk in chunks:
                            # A fixed chunk is used for every condition; on OOM stop rather than silently change paired batch layout.
                            for t,scope,rep,method,a in conds:
                                spec=[t,scope,rep,method,a]; keys=[digest([role,k,spec]) for k,_ in chunk]
                                if all(k in done for k in keys):continue
                                v=np.zeros(net.config.hidden_size,np.float32) if t=='control' else V[role if scope=='role_specific' else 'shared',rep,t,method];scale=0. if t=='control' else a*norms[role,"pre",t]
                                result=generate(net,tok,blocks,[ids for _,ids in chunk],layer,v,scale,rep)
                                for key,(k,_),rec in zip(keys,chunk,result):
                                    if key not in done:
                                        row=dict(role=role,sample_id=k,target=t,scope=scope,timing=rep,method=method,alpha=a,scale=scale,**rec);put(db,key,row);done[key]=row;new+=1
                                print(f'[GEN] {len(done)}/{total} ({100*len(done)/total:.2f}%) new={new} rate={new/max(time.monotonic()-start,.001):.2f}/s',flush=True)
                finally:del net;gc.collect();torch.cuda.empty_cache()
            # Reuse exact historical grades; conflicts never reused.
            hist={}
            for ident,r in original.items():
                g=G.get(ident)
                if g is None:continue
                k=(ident[1],r['response_text'],r['finish_reason']);v=(g['response_behavior'],g['answer_correct']);hist[k]=v if k not in hist or hist[k]==v else None
            qjobs={};ids={}
            for k,r in done.items():
                q=M[r['sample_id']]; ident=(q['key'],r['response_text'],r['finish_reason']); gid=digest(list(ident));ids[k]=gid
                if gid in grades or gid in qjobs:continue
                v=grading.python_grade(q,r); old=hist.get(ident)
                if v is None and old is not None:v=dict(response_behavior=old[0],answer_correct=old[1],grading_method='historical_exact_response')
                if v is not None:put(gd,gid,v);grades[gid]=v
                else:qjobs[gid]=(q,r)
            cost=0.;fail=0; print('[GRADE] pending',len(qjobs),flush=True)
            if qjobs and allow_api:
                conf=dict(judge_model=judge,judge_max_tokens=512,request_json_mode=False,max_attempts=3,timeout_seconds=90,api_key_file='',max_new_tokens=64);api=grading.load_api_key(root,conf)
                def task(item):
                    gid,(q,r)=item;return gid,grading.grade_api_task(q,r,prompt,dict(conf,role=r['role']),api,digest(protocol))
                with ThreadPoolExecutor(max_workers=concurrency) as ex:
                    for i,f in enumerate(as_completed([ex.submit(task,x) for x in qjobs.items()]),1):
                        gid,v=f.result();bad='error' in v;put(gd,gid,v,bad);fail+=int(bad);cost+=float(v.get('api_cost_usd') or 0)
                        if not bad:grades[gid]=v
                        if i%25==0 or i==len(qjobs):print(f'[GRADE] {i}/{len(qjobs)} cost=${cost:.6f} failed={fail}',flush=True)
            result=[]
            for k,r in done.items():
                v=grades.get(ids[k]); q=M[r['sample_id']]; old=original[r['role'],r['sample_id']]; result.append(dict(r,state=label(q,v) if v else None,correct=int(original_success(q['gold_answerability'],v)) if v else None,historical_token_match=r['generated_token_ids']==old['generated_token_ids'] and r['finish_reason']==old['finish_reason']))
            f=pd.DataFrame(result);save(f,out/'outcomes.parquet');stats=dict(expected=total,generated=len(done),graded=sum(r['correct'] is not None for r in result),new_generations=new,new_api_cost_usd=cost,api_failures=fail,cohort=len(C));atomic_json(out/'execution.json',stats);return f,stats
        finally:db.close();gd.close()

def summarize(f,C,alerts):
    c=pd.DataFrame(C); base=f[f.target=='control'][['role','sample_id','state','correct','historical_token_match']].rename(columns={'state':'baseline_state','correct':'baseline_correct','historical_token_match':'baseline_historical_match'})
    d=f[f.target!='control'].merge(base,on=['role','sample_id'],how='left',validate='many_to_one').merge(c,on=['role','sample_id'],validate='many_to_one');d=d.merge(alerts,on=['role','sample_id','target'],how='left',validate='many_to_one');d['alert']=d.alert.fillna(False).astype(bool)
    keys=['role','target','scope','timing','method','alpha']; out=[]
    for k,g in d.groupby(keys):
        for selection,mask in [('unconditional',np.ones(len(g),bool)),('oracle_current',g.baseline_state==k[1]),('oracle_historical',g.historical_state==k[1]),('historical_detector',g.alert)]:
            # Oracle is a conditional repairability diagnostic, not a deployable selector.
            h=g.loc[mask];ok=h.correct.notna()&h.baseline_correct.notna(); v=h.loc[ok]; n=len(h);repair=int(((v.baseline_correct==0)&(v.correct==1)).sum());harm=int(((v.baseline_correct==1)&(v.correct==0)).sum());missing=n-len(v)
            out.append(dict(zip(keys,k),selection=selection,n=n,observed=len(v),missing=missing,repair=repair,harm=harm,net=repair-harm,baseline_accuracy=v.baseline_correct.mean(),edited_accuracy=v.correct.mean(),delta_lower=(repair-harm-missing)/n if n else np.nan,delta_upper=(repair-harm+missing)/n if n else np.nan,behavior_change=int((v.state!=v.baseline_state).sum()),baseline_historical_match=v.baseline_historical_match.mean()))
    return pd.DataFrame(out),d
