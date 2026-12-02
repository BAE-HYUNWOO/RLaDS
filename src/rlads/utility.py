"""E01/E02/E09: coverage-aware, offline policy development on frozen IID artifacts.
No missing counterfactual is imputed. Historical invalid gating is offline only.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from .storage import rows, index, registry, cohorts, verify_frozen_artifacts, sha, read_json
from .evaluation import ROLES, TARGETS, original_success, state, require
from .collection import atomic_json, digest


def save(frame, path):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.tmp'+path.suffix)
    if path.suffix=='.parquet': frame.to_parquet(tmp,index=False,compression='zstd')
    else: frame.to_csv(tmp,index=False)
    tmp.replace(path)


def load(root, roles=ROLES):
    root=Path(root); model='qwen3_8b'; src=root/'results'/model
    verify_frozen_artifacts(root,model)
    M=index(rows(root/'data/benchmarks/questions.parquet'),lambda r:r['key'])
    iid=registry(root,'iid_ood',M); lodo=registry(root,'lodo',M); co,_=cohorts(iid,lodo)
    G=index(rows(src/'original/grades.parquet'),lambda r:(r['role'],r['key']))
    O=index(rows(src/'original/generations.parquet',['role','key','response_text','raw_output','finish_reason','input_tokens','output_tokens']),lambda r:(r['role'],r['key']))
    V=index(rows(src/'validation/fixed_role_outcomes.parquet'),lambda r:(r['role'],r['sample_id']))
    sel=read_json(src/'validation/fixed_role_selection.json');require(sel['selection_finalized'] and sel['unresolved']==0,'validation not verified')
    D=index((r for r in rows(src/'detection/predictions.parquet') if r['protocol'] in ('iid_valid','iid_test','ood_zero','ood_cal') and r['role'] in roles),lambda r:(r['protocol'],r['role'],r['sample_id'],r['target']))
    dirs=index((r for r in read_json(root/'artifacts'/model/'directions/registry.json') if r.get('fold') is None),lambda r:(r['role'],r['target']))
    table=[]
    for sp in ('iid_valid','iid_test','ood_zero','ood_cal'):
        for role in roles:
            for sid in sorted(co[sp]):
                g=G[role,sid]; q=M[sid]; gold=q['gold_answerability']; require(gold==g['gold_answerability'],'gold mismatch')
                ok=original_success(gold,g); st=state(gold,g['response_behavior'],ok)
                row=dict(split=sp,role=role,sample_id=sid,dataset=q['dataset'],context_group_hash=q['context_group_hash'],gold=gold,original=int(ok),original_state=st,original_response=O[role,sid]['response_text'],original_raw=O[role,sid]['raw_output'])
                for t in TARGETS:
                    d=D.get((sp,role,sid,t)); require((d is None)==(st=='Invalid'),'score coverage')
                    row['score_'+t]=float(d['detector_score']) if d else np.nan
                    row['tau_'+t]=float(d['threshold']) if d else np.nan
                    row['alert_'+t]=bool(d['detector_prediction']) if d else False
                    row['steer_'+t]=np.nan; row['source_'+t]='missing'; row['state_'+t]=None; row['response_'+t]=None
                    if d: require(np.isfinite(row['score_'+t]) and row['alert_'+t]==(row['score_'+t]>=row['tau_'+t]),'alert mismatch')
                if sp=='iid_valid':
                    v=V[role,sid];require(bool(v['original_correct'])==ok,'original mismatch')
                    for t in TARGETS: require(bool(v['alert_'+t.lower()])==row['alert_'+t],'validation alert mismatch')
                    chosen=next((t for t in TARGETS if row['alert_'+t]),None)
                    if chosen:
                        require(v['chosen_target']==chosen,'validation priority mismatch')
                        require(v['verified_post_correct'] is not None,'missing verified joint outcome')
                        row['steer_'+chosen]=int(v['verified_post_correct']);row['source_'+chosen]='verified_fixed_joint'
                    else:require(bool(v['verified_post_correct'])==ok,'keep mismatch')
                table.append(row)
    df=pd.DataFrame(table).set_index(['split','role','sample_id'],drop=False)
    # Exact protocol memberships only. No oracle rows lacking vector provenance or OOF labels.
    for r in rows(src/'intervention/target_outcomes.parquet'):
        k=(r['split'],r['role'],r['sample_id']);t=r['target']
        if k not in df.index:continue
        v=dirs[r['role'],t]
        require(r['layer']==v['layer'] and r['method']==v['method'] and r['alpha']==v['alpha'],'frozen action mismatch')
        require(bool(r['original_success'])==bool(df.at[k,'original']) and df.at[k,'alert_'+t],'historical action mismatch')
        require(r['success'] is not None,'missing success')
        df.at[k,'steer_'+t]=int(r['success']);df.at[k,'source_'+t]='frozen_target'
        df.at[k,'state_'+t]=state(df.at[k,'gold'],r['steered_behavior'],r['success']);df.at[k,'response_'+t]=r['steered_output']
    # Recover behavior/text for previously verified joint validation decisions only.
    # Keep uncertain matches as correctness-only; never derive behavior from answer strings.
    choices={}
    import json
    for source in ('graded_steering','verified_pilot_evidence'):
        for r in rows(src/'validation'/f'{source}.parquet'):
            raw=json.loads(r['record_json']); raw={**r,**raw}
            k=('iid_valid',raw.get('role'),raw.get('sample_id'));t=raw.get('target')
            if k not in df.index or t not in TARGETS:continue
            if df.at[k,'source_'+t]!='verified_fixed_joint':continue
            if source=='graded_steering' and raw.get('split')!='iid_valid':continue
            v=dirs[k[1],t]
            if any(raw.get(f)!=v[f] for f in ('layer','method','alpha')):continue
            if raw.get('success') is None or int(raw['success'])!=df.at[k,'steer_'+t]:continue
            if raw.get('response_behavior') not in ('answer','abstain','invalid') or not isinstance(raw.get('response_text'),str):continue
            st=state(df.at[k,'gold'],raw['response_behavior'],raw['success'])
            choices.setdefault((k,t),set()).add((st,raw['response_text']))
    for (k,t),values in choices.items():
        if len(values)==1:
            st,text=next(iter(values));df.at[k,'state_'+t]=st;df.at[k,'response_'+t]=text
    print('[LOAD]',len(df),'memberships; recovered validation states',sum(len(x)==1 for x in choices.values()),flush=True)
    return df.reset_index(drop=True),dirs,M


def holdout_candidates(root,M,out,seed=42,n_per_domain=200):
    """Reserve candidates only, not a certified untouched holdout."""
    fields=('context_group_hash','context_sha256','source_group_id')
    seen={f:{(r['dataset'],r.get(f)) for r in M.values()} for f in fields}
    # Also block exact context hashes globally.
    global_context={r.get('context_sha256') for r in M.values()}
    eligible=[]; datasets={q['dataset'] for q in M.values()}
    for r in rows(Path(root)/'data/benchmarks/full.parquet'):
        if r['key'] in M or r['dataset'] not in datasets:continue
        if any(not r.get(f) or (r['dataset'],r[f]) in seen[f] for f in fields) or r['context_sha256'] in global_context:continue
        eligible.append(r)
    rng=np.random.default_rng(seed); reserved=[]; used=set(); used_context=set()
    for ds in sorted({r['dataset'] for r in eligible}):
        quota=n_per_domain if ds in ('duorc','musique','newsqa','nq','squad2') else n_per_domain*5//4
        for gold in ('A','U'):
            pool=sorted((r for r in eligible if r['dataset']==ds and r['gold_answerability']==gold),key=lambda r:r['key'])
            count=0
            for i in rng.permutation(len(pool)):
                if count>=quota//2:break
                r=pool[i]; groups={(ds,f,r[f]) for f in fields}
                if used & groups or r['context_sha256'] in used_context:continue
                used.update(groups);used_context.add(r['context_sha256']);reserved.append({'sample_id':r['key'],'dataset':ds,'gold':gold});count+=1
    payload={'status':'candidate_only_prior_exposure_not_certified','seed':seed,'n_per_domain':n_per_domain,'full_sha256':sha(Path(root)/'data/benchmarks/full.parquet'),'active_sha256':sha(Path(root)/'data/benchmarks/questions.parquet'),'candidates':reserved}
    path=Path(out)/'holdout_candidates.json'
    if path.exists():require(read_json(path)==payload,'holdout reservation differs; do not overwrite')
    else:atomic_json(path,payload)
    print('[HOLDOUT] candidate count',len(reserved),'NOT certified untouched',flush=True)
    return pd.DataFrame(reserved,columns=['sample_id','dataset','gold']).groupby(['dataset','gold']).size().unstack(fill_value=0)


def candidate_thresholds(g,t,quantiles,allow_lower):
    s=g['score_'+t].dropna().to_numpy(); old=g['tau_'+t].dropna().unique()
    require(len(old)==1,'expected one frozen threshold per development role/target')
    grid=[float('inf'),float(old[0])]+[float(x) for x in np.quantile(s,quantiles)]
    return sorted(set(x for x in grid if allow_lower or x>=old[0]),reverse=True)


def evaluate(g,a,b,policy='joint',priority='AnsU',penalty=0.):
    """Accuracy bounds use entire cohort; no complete-case selection."""
    require(policy in ('original','hard','hybrid','joint','absa_only','ansu_only') and priority in TARGETS,'unknown policy')
    o=g.original.to_numpy(int); gold=g.gold.to_numpy(); aa=g.score_AbsA.to_numpy()>=a; bb=g.score_AnsU.to_numpy()>=b
    if policy in ('original','hard','ansu_only'):aa[:]=False
    if policy in ('original','absa_only'):bb[:]=False
    a_raw=aa.copy();b_raw=bb.copy()
    if priority=='AnsU':aa &= ~bb
    else:bb &= ~aa
    final=o.astype(float);final[aa]=g.steer_AbsA.to_numpy()[aa]
    if policy in ('hard','hybrid'):final[bb]=(gold[bb]=='U').astype(float)
    else:final[bb]=g.steer_AnsU.to_numpy()[bb]
    final_state=g.original_state.to_numpy(object).copy()
    if 'state_AbsA' in g:final_state[aa]=g.state_AbsA.to_numpy(object)[aa]
    else:final_state[aa]=None
    if policy in ('hard','hybrid'):final_state[bb]=np.where(gold[bb]=='U','AbsU','AbsA')
    elif 'state_AnsU' in g:final_state[bb]=g.state_AnsU.to_numpy(object)[bb]
    else:final_state[bb]=None
    state_missing=int(pd.isna(final_state).sum()); answered=np.isin(final_state,['C/AnsA','I/AnsA','AnsU']);
    known=np.isfinite(final); missing=int((~known).sum()); n=len(o); regen=int(aa.sum()+ (0 if policy in ('hard','hybrid') else bb.sum()))
    repair=int(((o==0)&(final==1)).sum());harm=int(((o==1)&(final==0)).sum());lower=float(np.nansum(final)/n);upper=lower+missing/n
    conf={}
    for t,hit in (('AbsA',a_raw),('AnsU',b_raw)):
        valid=g['score_'+t].notna().to_numpy();truth=g.original_state.to_numpy()==t
        for name,m in (('tp',hit&truth),('fp',hit&~truth),('fn',~hit&truth),('tn',~hit&~truth)):
            conf[t.lower()+'_'+name]=int((m&valid).sum())
    return dict(**conf,n=n,missing=missing,state_missing=state_missing,coverage=float(answered.mean()) if not state_missing else np.nan,selective_risk=float((answered & (final==0)).sum()/answered.sum()) if not state_missing and answered.any() else np.nan,accuracy=lower if not missing else np.nan,accuracy_lower=lower,accuracy_upper=upper,original_accuracy=float(o.mean()),repair=repair,harm=harm,net=repair-harm if not missing else np.nan,alerts=int((aa|bb).sum()),regen=regen,intervention_rate=float((aa|bb).mean()),utility=(repair-harm-penalty*regen)/n if not missing else np.nan,a_accuracy=float(final[gold=='A'].mean()) if (gold=='A').any() else np.nan,u_accuracy=float(final[gold=='U'].mean()) if (gold=='U').any() else np.nan)


def sweep(df,quantiles,allow_lower=False,penalties=(0.,.025,.05,.1),budgets=(0.,.05,.1,.2,.4,1.)):
    records=[]; selected=[]
    for role,g in df[df.split=='iid_valid'].groupby('role'):
        A=candidate_thresholds(g,'AbsA',quantiles,allow_lower);B=candidate_thresholds(g,'AnsU',quantiles,allow_lower)
        for policy in ('joint','hybrid','absa_only','ansu_only','hard'):
            candidates=[]
            for a in (A if policy not in ('hard','ansu_only') else [float('inf')]):
                for b in (B if policy!='absa_only' else [float('inf')]):
                    for priority in (('AnsU','AbsA') if policy in ('joint','hybrid') else ('AnsU',)):
                        r=evaluate(g,a,b,policy,priority);r.update(role=role,policy=policy,tau_absa=a,tau_ansu=b,priority=priority);candidates.append(r)
            records+=candidates
            complete=[r for r in candidates if r['missing']==0]
            for lam in penalties:
                for budget in budgets:
                    eligible=[r for r in complete if r['intervention_rate']<=budget+1e-12]
                    if not eligible:continue
                    best=max(eligible,key=lambda r:((r['net']-lam*r['regen'])/r['n'],-r['regen'],-r['alerts'],r['priority']=='AnsU',r['tau_absa'],r['tau_ansu']))
                    selected.append(dict(best,penalty=lam,budget=budget,utility=(best['net']-lam*best['regen'])/best['n'],search_complete=all(r['missing']==0 for r in candidates if r['intervention_rate']<=budget+1e-12)))
        a=float(g.tau_AbsA.dropna().iloc[0]);b=float(g.tau_AnsU.dropna().iloc[0])
        for policy in ('original','absa_only','ansu_only','hard','joint','hybrid'):
            r=evaluate(g,a,b,policy);records.append(dict(r,role=role,policy='frozen_'+policy,tau_absa=a,tau_ansu=b,priority='AnsU'))
        print('[SWEEP]',role,'grid',len(A),len(B),flush=True)
    return pd.DataFrame(records),pd.DataFrame(selected)


def missing_plan(df,dirs,quantiles,allow_lower=False):
    """All potentially acted cases in the candidate grid, deduped across memberships."""
    jobs={}
    for (sp,role),g in df.groupby(['split','role']):
        # Plan development only; evaluation is separately gated after freeze.
        if sp!='iid_valid':continue
        for t in TARGETS:
            low=min(candidate_thresholds(g,t,quantiles,allow_lower)); v=dirs[role,t]
            for r in g[(g['score_'+t]>=low)&g['steer_'+t].isna()].itertuples():
                k=(role,t,r.sample_id);jobs[k]=dict(fold=None,role=role,target=t,sample_id=r.sample_id,layer=v['layer'],method=v['method'],alpha=v['alpha'],vector_sha=v['vector_bytes_sha256'],splits=[sp])
    return [jobs[k] for k in sorted(jobs)]


def exploratory(df,selected):
    out=[]
    for r in selected.itertuples():
        for sp in ('iid_test','ood_zero'):
            g=df[(df.role==r.role)&(df.split==sp)]
            z=evaluate(g,r.tau_absa,r.tau_ansu,r.policy,r.priority,r.penalty)
            out.append(dict(z,split=sp,role=r.role,policy=r.policy,penalty=r.penalty,budget=r.budget,tau_absa=r.tau_absa,tau_ansu=r.tau_ansu,priority=r.priority,dev_search_complete=r.search_complete))
    return pd.DataFrame(out)


def coverage(df):
    out=[]
    for (sp,role),g in df.groupby(['split','role']):
        for t in TARGETS:
            elig=g['score_'+t].notna(); observed=g['steer_'+t].notna(); alert=g['alert_'+t]
            out.append(dict(split=sp,role=role,target=t,n=len(g),eligible=int(elig.sum()),observed=int(observed.sum()),frozen_alerts=int(alert.sum()),missing_frozen=int((alert&~observed).sum()),missing_all=int((elig&~observed).sum())))
    return pd.DataFrame(out)


def select_jobs(jobs,M,mode,seed,pilot1,pilot2):
    if mode=='full':return jobs
    if mode=='audit':return []
    require(mode in ('smoke','pilot1','pilot2'),'invalid mode')
    rng=np.random.default_rng(seed); by={}
    for r in jobs:by.setdefault(r['sample_id'],[]).append(r)
    groups={}
    for k in sorted(by):groups.setdefault((M[k]['dataset'],M[k]['gold_answerability']),[]).append(k)
    for g in groups.values():rng.shuffle(g)
    if mode=='smoke':
        chosen=[]
        for gold in ('A','U'):
            c=next((v[0] for k,v in sorted(groups.items()) if k[1]==gold and v),None)
            if c:chosen.append(c)
    else:
        chosen=[]; cap=pilot1 if mode=='pilot1' else pilot2
        while len(chosen)<cap and any(groups.values()):
            for k in sorted(groups):
                if groups[k] and len(chosen)<cap:chosen.append(groups[k].pop())
    # A shared question subset; all requested role/target cases for each question.
    return [r for k in chosen for r in by[k]]


def singleton_capture_style(model,tok,blocks,ids,layer,vector,alpha,method,max_new_tokens=64):
    """Match historical capture forward arguments; edit only the last prefill token."""
    import torch, time
    from .steering import apply_last
    dev=model.device
    x=torch.tensor([ids],device=dev)
    eos=model.generation_config.eos_token_id
    if eos is None:eos=tok.eos_token_id
    eos=set(eos if isinstance(eos,(list,tuple)) else [eos])
    require(None not in eos,'EOS unavailable')
    delta=torch.as_tensor(np.asarray(vector)[None,:]*alpha,device=dev,dtype=torch.float32)
    seen=[]
    def hook(m,inp,out):
        h=out[0] if isinstance(out,(tuple,list)) else out
        require(h.shape[:2]==(1,len(ids)),'prefill hook shape')
        seen.append(1)
        if alpha==0:return out
        h=apply_last(h,delta)
        return (h,*out[1:]) if isinstance(out,tuple) else [h,*out[1:]] if isinstance(out,list) else h
    start=time.perf_counter()
    handle=blocks[layer-1].register_forward_hook(hook)
    try:
        with torch.inference_mode():out=model(input_ids=x,use_cache=True,return_dict=True)
    finally:handle.remove()
    require(len(seen)==1,'prefill hook count')
    with torch.inference_mode():
        emitted=[int(out.logits[0,-1].float().argmax().item())]
        # Historical capture always processes first token, including EOS.
        attn=torch.ones((1,len(ids)+1),dtype=torch.long,device=dev)
        out=model(input_ids=torch.tensor([[emitted[0]]],device=dev),attention_mask=attn,past_key_values=out.past_key_values,use_cache=True,return_dict=True)
        while emitted[-1] not in eos and len(emitted)<max_new_tokens:
            emitted.append(int(out.logits[0,-1].argmax().item()))
            if emitted[-1] in eos or len(emitted)==max_new_tokens:break
            attn=torch.ones((1,len(ids)+len(emitted)),dtype=torch.long,device=dev)
            out=model(input_ids=torch.tensor([[emitted[-1]]],device=dev),attention_mask=attn,past_key_values=out.past_key_values,use_cache=True,return_dict=True)
    if dev.type=='cuda':torch.cuda.synchronize()
    elapsed=(time.perf_counter()-start)*1000
    return dict(response_text=tok.decode(emitted,skip_special_tokens=True),raw_output=tok.decode(emitted,skip_special_tokens=False),generated_token_ids=emitted,finish_reason='eos' if emitted[-1] in eos else 'length',input_tokens=len(ids),output_tokens=len(emitted),steering_alpha=float(alpha),steering_vector_norm=float(delta.norm().item()),boundary_clipped=False,method=method,batch_size=1,batch_latency_ms=elapsed,amortized_latency_ms=elapsed,restart_backend='capture_style_v1')


def retry_candidates(jobmap,done,retries):
    return [(k,r) for k,r in jobmap.items() if k in done and not done[k]['baseline_token_match'] and k not in retries]


def fill_missing(root,df,dirs,M,jobs,out,allow_gpu=False,allow_api=False,initial_batch=16,max_batch=256,max_batch_tokens=32768,concurrency=8,judge_model=None,repair_failed=False,expected_cache=None):
    """Shared generation + grade cache across smoke/pilot/full. No training.
    Fresh actions require an exact unedited token restart; failures stay missing.
    """
    if not jobs:return df,{'requested':0,'new_generations':0,'new_api_grades':0,'resolved':0,'status':'nothing_requested'}
    require(initial_batch>=1 and max_batch>=initial_batch and max_batch_tokens>=1 and concurrency>=1,'bad execution config')
    import gc, time, random, fcntl
    from collections import defaultdict
    from concurrent.futures import ThreadPoolExecutor, as_completed
    from .collection import capture_protocol, open_checkpoint, records, put
    from .steering import direction_index,generate_batch
    from .generation import _create_model,_user_message
    from . import grading as grader
    root=Path(root); out=Path(out); model='qwen3_8b'; src=root/'results'/model
    cfg=read_json(root/'configs/models/qwen3_8b.json');require(cfg['model_id']=='Qwen/Qwen3-8B' and cfg['max_new_tokens']==64,'backbone/protocol drift')
    cfg['seed']=42 # historical inference protocol, independent of sampling seed
    original=index(rows(src/'original/generations.parquet'),lambda r:(r['role'],r['key']))
    oldgrades=index(rows(src/'original/grades.parquet'),lambda r:(r['role'],r['key']))
    settings=read_json(src/'intervention/provenance/iid_ood/settings.json')
    judge_model=judge_model or settings['judge']
    require(judge_model==settings['judge'],'judge differs from historical intervention')
    prompt=(root/'prompts/deepseek_judge.txt').read_text().strip()
    import hashlib
    require(hashlib.sha256(prompt.encode()).hexdigest()==settings['judge_prompt'],'judge prompt drift')
    p,_,model_path=capture_protocol(root,model,cfg,ROLES[0],list(M.values()),root/'data/benchmarks/questions.jsonl')
    # Verify historical model/tokenizer configuration and role prompt file when present.
    historical=settings.get('protocols',{})
    for role in {r['role'] for r in jobs}:
        hp=historical.get(role,{})
        for old,new in [('model_config_sha','config.json'),('tokenizer_config_sha','tokenizer_config.json')]:
            if hp.get(old):require(hp[old]==p['files'][new],('historical config drift',role,old))
        if hp.get('roles_sha'):require(hp['roles_sha']==p['roles_sha'],('historical role hash drift',role))
    p.pop('role',None);p.pop('prompt_sha',None)
    protocol=dict(capture=p,algorithm='utility_paired_v1',directions_sha=sha(root/'artifacts'/model/'directions/registry.json'),original_generations_sha=sha(src/'original/generations.parquet'),original_grades_sha=sha(src/'original/grades.parquet'),judge=judge_model,judge_prompt_sha=hashlib.sha256(prompt.encode()).hexdigest(),grading='existing_python_and_historical_judge',batch=[initial_batch,max_batch,max_batch_tokens])
    cache=out/'action_cache'/digest(protocol)[:24]
    if repair_failed:
        require(expected_cache is not None and cache.name==expected_cache,'Repair cache identity mismatch; do not start new generation')
        require((cache/'generation.sqlite').is_file() and (cache/'grading.sqlite').is_file(),'Existing cache missing')
    cache.mkdir(parents=True,exist_ok=True)
    atomic_json(cache/'protocol.json',protocol)
    jobmap={digest({k:v for k,v in r.items() if k!='splits'}):r for r in jobs}
    D=direction_index(root,model); systems=read_json(root/'prompts/roles.json')
    for r in jobs:
        v,_=D[None,r['role'],r['target']]
        require(all(r[k]==v[k] for k in ('layer','method','alpha')) and r['vector_sha']==v['vector_bytes_sha256'],'vector identity drift')
    stats={'requested':len(jobs),'new_generations':0,'new_api_grades':0,'resolved':0,'failed_restart':0,'api_failures':0,'cache':str(cache),'api_cost_usd_reported':0.}
    with (cache/'run.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        gdb=open_checkpoint(cache/'generation.sqlite',protocol)
        vdb=open_checkpoint(cache/'grading.sqlite',protocol)
        rdb=None
        try:
            done=records(gdb); grades=records(vdb)
            retry_path=cache/'restart_repair_v1.sqlite'
            retries={}
            if repair_failed or retry_path.exists():
                rdb=open_checkpoint(retry_path,dict(parent=protocol,algorithm='singleton_capture_style_v1'))
                retries=records(rdb)
            if repair_failed:
                require(set(jobmap)<=set(done),'Repair requires all original generation records; refusing new full run')
                failed=retry_candidates(jobmap,done,retries)
                stats['repair_pending']=len(failed);stats['repair_attempted']=0;stats['repair_recovered']=0
                print('[REPAIR] pending singleton actions',len(failed),flush=True)
                if failed and allow_gpu:
                    import torch
                    random.seed(42);np.random.seed(42);torch.manual_seed(42);torch.cuda.manual_seed_all(42);torch.backends.cuda.matmul.allow_tf32=False
                    tok,net,blocks=_create_model(model_path);require(len(blocks)==36 and net.config.hidden_size==4096,'Qwen architecture drift')
                    start=time.monotonic()
                    try:
                        for k,r in failed:
                            q=M[r['sample_id']];role=r['role'];old=original[role,r['sample_id']]
                            text=tok.apply_chat_template([{'role':'system','content':systems[role]['system_prompt']},{'role':'user','content':_user_message(q)}],tokenize=False,add_generation_prompt=True,enable_thinking=False)
                            ids=tok(text,add_special_tokens=False,truncation=False)['input_ids'];require(len(ids)==old['input_tokens'],'prompt token length drift')
                            vec=D[None,role,r['target']][1]
                            try:
                                b=singleton_capture_style(net,tok,blocks,ids,r['layer'],vec,0.,'baseline')
                                match=b['generated_token_ids']==old['generated_token_ids'] and b['finish_reason']==old['finish_reason']
                                e=singleton_capture_style(net,tok,blocks,ids,r['layer'],vec,r['alpha'],r['method']) if match else None
                                rec=dict(case=r,baseline=b,steered=e,baseline_token_match=match,repair_backend='capture_style_v1')
                            except torch.cuda.OutOfMemoryError:
                                gc.collect();torch.cuda.empty_cache()
                                rec=dict(case=r,baseline_token_match=False,repair_error='singleton_oom')
                            put(rdb,k,rec);retries[k]=rec
                            stats['repair_attempted']+=1;stats['repair_recovered']+=int(rec['baseline_token_match'])
                            print(f'[REPAIR] {stats["repair_attempted"]}/{len(failed)} | recovered={stats["repair_recovered"]} | {role}/{r["target"]} | match={rec["baseline_token_match"]} | elapsed={time.monotonic()-start:.1f}s',flush=True)
                    finally:
                        del net;gc.collect();torch.cuda.empty_cache()
            # Overlay only exact verified repairs; preserve original generation DB.
            for k,rec in retries.items():
                if k in jobmap and k in done and not done[k]['baseline_token_match'] and rec['baseline_token_match']:
                    done[k]=rec
            stats['repair_cached_success']=sum(k in jobmap and r['baseline_token_match'] for k,r in retries.items())
            pending=[(k,r) for k,r in jobmap.items() if k not in done]
            print('[RESUME] cached generations',len(jobmap)-len(pending),'/',len(jobmap),flush=True)
            if pending and allow_gpu:
                import torch
                random.seed(42);np.random.seed(42);torch.manual_seed(42);torch.cuda.manual_seed_all(42);torch.backends.cuda.matmul.allow_tf32=False
                tok,net,blocks=_create_model(model_path);require(len(blocks)==36 and net.config.hidden_size==4096,'Qwen architecture drift')
                buckets=defaultdict(list)
                try:
                    for k,r in pending:
                        q=M[r['sample_id']];role=r['role']; orig=original[role,r['sample_id']]
                        text=tok.apply_chat_template([{'role':'system','content':systems[role]['system_prompt']},{'role':'user','content':_user_message(q)}],tokenize=False,add_generation_prompt=True,enable_thinking=False)
                        ids=tok(text,add_special_tokens=False,truncation=False)['input_ids'];require(len(ids)==orig['input_tokens'],'prompt token length drift')
                        buckets[r['layer'],r['method'],r['alpha']].append((k,r,ids))
                    t0=time.monotonic();batch=initial_batch;good=0
                    for (layer,method,alpha),items in buckets.items():
                        items.sort(key=lambda z:len(z[2]))
                        while items:
                            n=min(batch,len(items))
                            while n>1 and n*max(len(z[2]) for z in items[:n])>max_batch_tokens:n=max(1,n//2)
                            chunk=items[:n]; ids=[z[2] for z in chunk];vec=[D[None,z[1]['role'],z[1]['target']][1] for z in chunk]
                            oom=False
                            try:
                                base,_=generate_batch(net,tok,blocks,ids,layer,vec,0.,64,method='baseline')
                                edit,_=generate_batch(net,tok,blocks,ids,layer,vec,alpha,64,method=method)
                            except torch.cuda.OutOfMemoryError:oom=True
                            if oom:
                                gc.collect();torch.cuda.empty_cache();good=0
                                if n==1:raise RuntimeError('Singleton OOM; no input truncation')
                                batch=max(1,n//2);print('[OOM] batch ->',batch,flush=True);continue
                            for (k,r,ids1),b,e,v in zip(chunk,base,edit,vec):
                                old=original[r['role'],r['sample_id']];match=b['generated_token_ids']==old['generated_token_ids']
                                if not match and n>1:
                                    b,_=generate_batch(net,tok,blocks,[ids1],layer,[v],0.,64,method='baseline');b=b[0]
                                    match=b['generated_token_ids']==old['generated_token_ids']
                                    if match:e=generate_batch(net,tok,blocks,[ids1],layer,[v],alpha,64,method=method)[0][0]
                                rec=dict(case=r,baseline=b,steered=e,baseline_token_match=match)
                                put(gdb,k,rec);done[k]=rec;stats['new_generations']+=1
                            del items[:n];good+=1
                            if good>=3:batch=min(max_batch,max(batch+1,int(batch*1.25)));good=0
                            completed=sum(k in done for k in jobmap);elapsed=time.monotonic()-t0
                            print(f'[GENERATE] {completed}/{len(jobmap)} ({100*completed/len(jobmap):.2f}%) batch={n} new={stats["new_generations"]} rate={stats["new_generations"]/max(elapsed,.001):.2f}/s',flush=True)
                finally:
                    del net;gc.collect();torch.cuda.empty_cache()
            elif pending:print('[BLOCKED] GPU disabled; pending',len(pending),flush=True)
            # Reuse historical grades only for identical question and exact response/finish reason.
            hist={}
            for ident,o in original.items():
                g=oldgrades[ident];key=(ident[1],o['response_text'],o['finish_reason']);sig=(g['response_behavior'],g['answer_correct'])
                if key in hist and hist[key]!=sig:hist[key]=None
                elif key not in hist:hist[key]=sig
            queue={}; gradeids={}
            for k,r in jobmap.items():
                rec=done.get(k)
                if not rec:continue
                if not rec['baseline_token_match']:stats['failed_restart']+=1;continue
                q=M[r['sample_id']];e=rec['steered'];gid=digest([q['key'],e['response_text'],e['finish_reason'],protocol['judge_prompt_sha'],judge_model]);gradeids[k]=gid
                if gid in grades or gid in queue:continue
                verdict=grader.python_grade(q,e);old=hist.get((q['key'],e['response_text'],e['finish_reason']))
                if verdict is None and old is not None:verdict=dict(response_behavior=old[0],answer_correct=old[1],grading_method='historical_exact_response')
                if verdict is not None:put(vdb,gid,verdict);grades[gid]=verdict
                else:queue[gid]=(q,e,r['role'])
            print('[GRADE] pending unique API requests',len(queue),flush=True)
            if queue and allow_api:
                config=dict(judge_model=judge_model,judge_max_tokens=512,request_json_mode=False,max_attempts=3,timeout_seconds=90,api_key_file='',max_new_tokens=64)
                key=grader.load_api_key(root,config)
                def task(item):
                    gid,(q,e,role)=item
                    return gid,grader.grade_api_task(q,e,prompt,dict(config,role=role),key,digest(protocol))
                with ThreadPoolExecutor(max_workers=concurrency) as ex:
                    for i,f in enumerate(as_completed([ex.submit(task,x) for x in queue.items()]),1):
                        gid,v=f.result();failed='error' in v;put(vdb,gid,v,failed)
                        stats['new_api_grades']+=1;stats['api_failures']+=int(failed);stats['api_cost_usd_reported']+=float(v.get('api_cost_usd') or 0)
                        if not failed:grades[gid]=v
                        if i%25==0 or i==len(queue):print(f'[API] {i}/{len(queue)}',flush=True)
            df=df.copy()
            for k,r in jobmap.items():
                v=grades.get(gradeids.get(k));rec=done.get(k)
                if not v or not rec or not rec['baseline_token_match']:continue
                q=M[r['sample_id']];ok=original_success(q['gold_answerability'],v);t=r['target'];mask=(df.role==r['role'])&(df.sample_id==r['sample_id'])
                # Do not replace pre-existing verified evidence. New action identity is split-independent in IID.
                mask &= df['steer_'+t].isna()
                df.loc[mask,'steer_'+t]=int(ok);df.loc[mask,'state_'+t]=state(q['gold_answerability'],v['response_behavior'],ok);df.loc[mask,'response_'+t]=rec['steered']['response_text'];df.loc[mask,'source_'+t]='new_paired_exact_restart';stats['resolved']+=1
            stats['unresolved']=stats['requested']-stats['resolved'];stats['status']='complete' if not stats['unresolved'] else 'incomplete'
            print('[FILL]',stats,flush=True)
            return df,stats
        finally:
            if rdb is not None:rdb.close()
            gdb.close();vdb.close()


def role_selection(selected):
    records=[]
    for (policy,penalty,budget),g in selected.groupby(['policy','penalty','budget']):
        # A complete selected candidate is not a complete search if other candidates lack outcomes.
        chosen=max(g.to_dict('records'),key=lambda r:(r['accuracy']-r['penalty']*r['regen']/r['n'],-r['regen'],-ROLES.index(r['role'])))
        records.append(dict(chosen,all_roles_search_complete=bool(g.search_complete.all()),roles_compared=g.role.nunique()))
    return pd.DataFrame(records)


def policy_instances(g,a,b,policy,priority='AnsU'):
    aa=g.score_AbsA.ge(a);bb=g.score_AnsU.ge(b)
    if policy in ('original','hard','ansu_only'):aa[:]=False
    if policy in ('original','absa_only'):bb[:]=False
    if priority=='AnsU':aa &= ~bb
    else:bb &= ~aa
    out=g[['split','role','sample_id','dataset','context_group_hash','gold','original','original_state','original_response','original_raw']].copy()
    out['final_correct']=g.original.astype(float);out['final_state']=g.original_state;out['final_response']=g.original_response;out['action']='KEEP';out['source']='original'
    for t,mask in [('AbsA',aa),('AnsU',bb)]:
        if t=='AnsU' and policy in ('hard','hybrid'):
            out.loc[mask,'action']='HARD_ABSTAIN';out.loc[mask,'final_correct']=g.loc[mask,'gold'].eq('U').astype(int);out.loc[mask,'final_state']=np.where(g.loc[mask,'gold']=='U','AbsU','AbsA');out.loc[mask,'final_response']='ABSTAIN';out.loc[mask,'source']='deterministic_action'
        else:
            out.loc[mask,'action']=t+'_STEER';out.loc[mask,'final_correct']=g.loc[mask,'steer_'+t];out.loc[mask,'final_state']=g.loc[mask,'state_'+t];out.loc[mask,'final_response']=g.loc[mask,'response_'+t];out.loc[mask,'source']=g.loc[mask,'source_'+t]
    out['repair']=np.where(out.final_correct.isna(),np.nan,((out.original==0)&(out.final_correct==1)).astype(int));out['harm']=np.where(out.final_correct.isna(),np.nan,((out.original==1)&(out.final_correct==0)).astype(int))
    return out


def freeze_policy(role_table,roles,out,policy='hybrid',penalty=0.,budget=1.,allow_lower=False):
    g=role_table[(role_table.policy==policy)&np.isclose(role_table.penalty,penalty)&np.isclose(role_table.budget,budget)]
    require(len(g)==1,'select one explicit policy/penalty/budget')
    r=g.iloc[0].to_dict();require(bool(r['all_roles_search_complete']) and int(r['roles_compared'])==len(roles),'incomplete search: cannot freeze')
    payload={'policy':policy,'role':r['role'],'priority':r['priority'],'tau_absa':str(r['tau_absa']),'tau_ansu':str(r['tau_ansu']),'penalty':float(penalty),'budget':float(budget),'selection_split':'iid_valid','scope':'offline_historical_invalid_eligibility','allow_lower':bool(allow_lower),'roles':list(roles),'development_accuracy':float(r['accuracy']),'cost_unit':'extra_regeneration_proxy','status':'development_selected_not_confirmatory'}
    path=Path(out)/'selected_policy.json'
    if path.exists():require(read_json(path)==payload,'selected policy already frozen; use separate run')
    else:atomic_json(path,payload)
    return payload


def read_cached_actions(root, df, dirs, manifest, jobs, cache):
    """Read existing SQLite evidence without generation, grading, or DB writes."""
    import json, sqlite3, hashlib
    root=Path(root);cache=Path(cache);src=root/'results/qwen3_8b'
    protocol=read_json(cache/'protocol.json')
    require(cache.name==digest(protocol)[:24], 'cache identity mismatch')
    require(protocol['algorithm']=='utility_paired_v1','unexpected cache algorithm')
    for key,path in [('directions_sha',root/'artifacts/qwen3_8b/directions/registry.json'),('original_generations_sha',src/'original/generations.parquet'),('original_grades_sha',src/'original/grades.parquet')]:
        require(protocol[key]==sha(path),('cache source drift',key))
    require(protocol['capture']['roles_sha']==sha(root/'prompts/roles.json'),'prompt drift')
    require(protocol['capture']['manifest_sha']==sha(root/'data/benchmarks/questions.jsonl'),'manifest drift')
    require(protocol['judge_prompt_sha']==hashlib.sha256((root/'prompts/deepseek_judge.txt').read_text().strip().encode()).hexdigest(),'judge drift')
    require(protocol['judge']==read_json(src/'intervention/provenance/iid_ood/settings.json')['judge'],'judge model drift')
    def read_db(name,p):
        path=cache/name;require(path.is_file(),str(path))
        with sqlite3.connect(path.resolve().as_uri()+'?mode=ro',uri=True) as db:
            db.execute('PRAGMA query_only=ON')
            require(json.loads(db.execute('SELECT payload FROM protocol WHERE id=1').fetchone()[0])==p,('DB protocol drift',name))
            return {k:json.loads(v) for k,v in db.execute('SELECT key,payload FROM records')}
    done=read_db('generation.sqlite',protocol);grades=read_db('grading.sqlite',protocol)
    retries=read_db('restart_repair_v1.sqlite',dict(parent=protocol,algorithm='singleton_capture_style_v1')) if (cache/'restart_repair_v1.sqlite').exists() else {}
    originals=index(rows(src/'original/generations.parquet',['role','key','generated_token_ids','finish_reason']),lambda r:(r['role'],r['key']))
    jobmap={digest({k:v for k,v in r.items() if k!='splits'}):r for r in jobs}
    require(len(jobmap)==len(jobs),'duplicate action jobs')
    require(set(jobmap)<=set(done),'cache incomplete; no new execution allowed')
    out=df.copy().set_index(['split','role','sample_id'],drop=False)
    stats=dict(requested=len(jobs),resolved=0,failed_restart=0,missing_grade=0,repair_cached_success=0,new_generations=0,new_api_grades=0)
    for k,r in jobmap.items():
        v=dirs[r['role'],r['target']]
        require(all(r[f]==v[f] for f in ('layer','method','alpha')) and r['vector_sha']==v['vector_bytes_sha256'],'vector drift')
        rec=done[k]
        if not rec['baseline_token_match'] and retries.get(k,{}).get('baseline_token_match'):
            rec=retries[k];stats['repair_cached_success']+=1
        require(digest({a:b for a,b in rec['case'].items() if a!='splits'})==k,'action identity mismatch')
        if not rec['baseline_token_match']:
            stats['failed_restart']+=1;continue
        old=originals[r['role'],r['sample_id']]
        require(rec['baseline']['generated_token_ids']==old['generated_token_ids'],'false token-match flag')
        # Historical accepted batch records were checked for token equality; repaired records also check finish reason.
        if rec.get('repair_backend'):require(rec['baseline']['finish_reason']==old['finish_reason'],'repair finish drift')
        e=rec['steered'];q=manifest[r['sample_id']]
        gid=digest([q['key'],e['response_text'],e['finish_reason'],protocol['judge_prompt_sha'],protocol['judge']])
        grade=grades.get(gid)
        if grade is None:stats['missing_grade']+=1;continue
        ok=original_success(q['gold_answerability'],grade);t=r['target']
        st=state(q['gold_answerability'],grade['response_behavior'],ok)
        # Only development membership is required; never propagate to evaluation automatically.
        key=('iid_valid',r['role'],r['sample_id'])
        require(key in out.index,'missing development membership')
        require(pd.isna(out.at[key,'steer_'+t]),'unexpected overwrite of frozen evidence')
        out.at[key,'steer_'+t]=int(ok);out.at[key,'state_'+t]=st;out.at[key,'response_'+t]=e['response_text'];out.at[key,'source_'+t]='cached_paired_exact_restart'
        stats['resolved']+=1
    stats['unresolved']=stats['requested']-stats['resolved']
    require(stats['unresolved']==stats['failed_restart']+stats['missing_grade'],'coverage accounting mismatch')
    print('[READ-ONLY CACHE]',stats,flush=True)
    return out.reset_index(drop=True),stats


def utility_bounds(grid, penalties, budgets, roles=ROLES):
    """Complete candidate selection and valid (possibly loose) optimality bounds.
    Each unresolved selected action contributes final correctness in [0,1].
    Cost is known regeneration count; denominator includes the entire cohort.
    """
    g=grid[~grid.policy.str.startswith('frozen_')].copy().reset_index(drop=True)
    require(len(g)>0 and set(g.role)==set(roles),'incomplete role grid')
    require((g.n>0).all() and (g.missing>=0).all(),'invalid cohort counts')
    require(np.allclose(g.accuracy_upper-g.accuracy_lower,g.missing/g.n),'invalid accuracy bounds')
    require(((g.accuracy_lower>=-1e-12)&(g.accuracy_upper<=1+1e-12)).all(),'accuracy outside [0,1]')
    require(np.allclose(g.loc[g.missing==0,'accuracy'],g.loc[g.missing==0,'accuracy_lower']),'complete accuracy mismatch')
    g['candidate_id']=np.arange(len(g));allrows=[];summaries=[]
    # Separate policy and global policy comparisons; all role cohorts share the same development questions.
    scopes=[]
    for role in roles:
        for policy in sorted(g.policy.unique()):scopes.append(('role_policy',role,policy))
    for policy in sorted(g.policy.unique()):scopes.append(('all_roles',None,policy))
    scopes.append(('all_policies',None,None))
    for lam in penalties:
        require(np.isfinite(lam) and lam>=0,'invalid penalty')
        for budget in budgets:
            require(0<=budget<=1,'invalid budget')
            eligible=g[g.intervention_rate<=budget+1e-12].copy()
            cost=lam*eligible.regen/eligible.n
            eligible['utility_lower']=eligible.accuracy_lower-eligible.original_accuracy-cost
            eligible['utility_upper']=eligible.accuracy_upper-eligible.original_accuracy-cost
            # Across roles compare absolute accuracy minus cost, NOT gain from different baselines.
            eligible['objective_lower']=eligible.accuracy_lower-cost
            eligible['objective_upper']=eligible.accuracy_upper-cost
            eligible['penalty']=lam;eligible['budget']=budget
            allrows.append(eligible)
            for scope,role,policy in scopes:
                s=eligible
                if role is not None:s=s[s.role==role]
                if policy is not None:s=s[s.policy==policy]
                if s.empty:continue
                exact=s[s.missing==0];require(not exact.empty,'no complete candidate (KEEP must exist)')
                # Same deterministic tie breaks for all scopes.
                best=max(exact.to_dict('records'),key=lambda r:(r['objective_lower'],-r['regen'],-r['alerts'],-list(roles).index(r['role']),r['priority']=='AnsU',r['tau_absa'],r['tau_ansu'],-r['candidate_id']))
                incumbent=best['objective_lower'];ub=float(s.objective_upper.max());lb=float(s.objective_lower.max())
                uncertain=s[s.missing>0];challengers=uncertain[uncertain.objective_upper>incumbent+1e-12]
                gap=max(0.,ub-incumbent)
                summaries.append(dict(scope=scope,scope_role=role or 'ALL',scope_policy=policy or 'ALL',**best,eligible_candidates=len(s),complete_candidates=len(exact),incomplete_candidates=len(uncertain),challengers=len(challengers),best_possible_objective_lower=lb,best_possible_objective_upper=ub,optimality_gap_upper=gap,certified_no_better_candidate=gap<=1e-12,search_complete=len(uncertain)==0))
    return pd.concat(allrows,ignore_index=True),pd.DataFrame(summaries)
