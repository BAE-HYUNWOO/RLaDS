"""Finalize completed QA baselines without running sampling or ensemble stages."""
from .qa_baselines import *
from .qa_baselines import _user_message
from . import qa_baselines as B

def _quick_experiment(root,out,cfg,protocol,R,M,keys,membership,old,oldgrades,systems,demo,hist):
    cache_out=out
    out=cache_out/'quick_completed_baselines_v1'
    out.mkdir(exist_ok=True)
    P=load_prompts(root);cand={};deps={};scores={};fallback={};format_fail={};ks=sorted(cfg['SAMPLE_COUNTS']);K=max(ks)
    def add(k,method,r,js=(),base=False):
        i=(*k,method);cand[i]=r;deps[i]=(base,[jid(j) if isinstance(j,dict) else j for j in js]);return i
    def stage(name,mapper):
        jobs={k:mapper(k,M[k[1]],old[k]['response_text']) for k in keys};R.execute(jobs.values(),name);return jobs
    def prompt(k):return systems[k[0]]['system_prompt']
    for k in keys:add(k,'direct_original',old[k],base=True)
    d1,d2=demo
    few=stage('FEWSHOT',lambda k,q,o:job(prompt(k),render(P,'fewshot','user',**fields(q,example_answerable_context=d1['context'],example_answerable_question=d1['question'],example_gold_answer=d1['answer'],example_unanswerable_context=d2['context'],example_unanswerable_question=d2['question']))))
    cot=stage('COT',lambda k,q,o:job(P['cot']['system'],render(P,'cot','user',**fields(q)),512))
    ac=stage('ANSWERABILITY',lambda k,q,o:job(P['answerability_first']['classification_system'],render(P,'answerability_first','classification_user',**fields(q)),1,label=('ANSWERABLE','UNANSWERABLE')))
    aa={k:job(P['answerability_first']['answer_system'],render(P,'answerability_first','answer_user',**fields(M[k[1]]))) for k in keys if R.get(ac[k])['prob_a']>=.5};R.execute(aa.values(),'ANSWER_GENERATION')
    fb=stage('FEEDBACK',lambda k,q,o:job(P['self_refine']['feedback_system'],render(P,'self_refine','feedback_user',**fields(q,initial_response=o)),256))
    rev=stage('SELF_REFINE',lambda k,q,o:job(P['self_refine']['revision_system'],render(P,'self_refine','revision_user',**fields(q,initial_response=o,feedback=R.get(fb[k])['response_text']))))
    pt=stage('PTRUE',lambda k,q,o:job(P['ptrue']['system'],render(P,'ptrue','user',**fields(q,original_response=o)),1,label=('A','B')))
    def ptr_job(k):return job(P['ptrue']['refine_system'],render(P,'ptrue','refine_user',**fields(M[k[1]],initial_response=old[k]['response_text'])))
    cal_splits=['iid_valid']+(['ood_calibration'] if 'ood_calibration' in membership.values() else [])
    ptr={k:ptr_job(k) for k in keys if membership[k[1]] in cal_splits};R.execute(ptr.values(),'PTRUE_REFINE_VALIDATION')
    dev_candidates={(*k,'ptrue_revision_candidate'):R.get(j) for k,j in ptr.items()}
    dev_grades,dev_api=grade_all(root,cache_out,protocol,M,dev_candidates,old,oldgrades,cfg)
    ptrue_frozen={}
    for r in cfg['ROLES']:
        for calibration in cal_splits:
            items=[]
            for k in ptr:
                if k[0]!=r or membership[k[1]]!=calibration:continue
                gold=M[k[1]]['gold_answerability'];v=dev_grades.get((*k,'ptrue_revision_candidate'))
                items.append((R.get(pt[k])['prob_a'],int(original_success(gold,oldgrades[k])),None if v is None else int(original_success(gold,v))))
            ptrue_frozen[r,calibration]=select_threshold(items,'low')
    def should_refine(k):
        if membership[k[1]] in cal_splits:return False
        options=cal_splits if membership[k[1]]=='ood_zero' else ['iid_valid']
        return any(ptrue_frozen[k[0],c] is not None and R.get(pt[k])['prob_a']<ptrue_frozen[k[0],c] for c in options)
    ptr_eval={k:ptr_job(k) for k in keys if should_refine(k)}
    R.execute(ptr_eval.values(),'PTRUE_REFINE_SELECTED_EVAL');ptr.update(ptr_eval)
    plans=stage('COVE_PLAN',lambda k,q,o:job(P['cove']['plan_system'],render(P,'cove','plan_user',question=q['question'],initial_response=o),128))
    questions={k:plan_questions(R.get(plans[k])['response_text']) for k in keys}
    checks={k:[job(P['cove']['check_system'],render(P,'cove','check_user',context=M[k[1]]['context'],verification_question=v),128) for v in questions[k]] for k in keys};R.execute([j for js in checks.values() for j in js],'COVE_CHECK')
    cr={k:job(P['cove']['revision_system'],render(P,'cove','revision_user',**fields(M[k[1]],initial_response=old[k]['response_text'],verification_results='\n\n'.join(v+'\n'+R.get(j)['response_text'] for v,j in zip(questions[k],checks[k]))))) for k in keys if checks[k]};R.execute(cr.values(),'COVE_REVISE')
    allroles=cfg['ROLES'];ekeys=sorted(membership)
    tokenjobs={(r,s):job(systems[r]['system_prompt'],_user_message(M[s]),64,score_tokens=old[r,s]['generated_token_ids'] or []) for r in allroles for s in ekeys}
    R.execute(tokenjobs.values(),'HISTORICAL_TOKEN_SCORES')
    for k in keys:
        add(k,'fewshot_2',R.get(few[k]),[few[k]])
        c=R.get(cot[k]);text,bad=extract(c['response_text'],c.get('output_tokens'));i=add(k,'cot',cap(text,c['finish_reason'],grade_limit=64),[cot[k]]);format_fail[i]=bad
        # Answerability-first stage 2 is a new answer-only generation, never historical reuse.
        add(k,'answerability_first',R.get(aa[k]) if k in aa else cap('ABSTAIN'),[ac[k]]+([aa[k]] if k in aa else []))
        add(k,'self_refine',R.get(rev[k]),[fb[k],rev[k]],True)
        add(k,'factored_cove',R.get(cr[k]) if k in cr else old[k],[plans[k],*checks[k],*([cr[k]] if k in cr else [])],True);format_fail[(*k,'factored_cove')]=k not in cr
        if k in ptr:add(k,'ptrue_revision_candidate',R.get(ptr[k]),[pt[k],ptr[k]],True)
        for m,v in [('ptrue_abstention',R.get(pt[k])['prob_a']),('ptrue_refine',R.get(pt[k])['prob_a']),('token_logprob',old[k].get('first_token_logprob')),('token_entropy',old[k].get('first_token_entropy')),('token_mean_logprob',R.get(tokenjobs[k])['mean_logprob']),('token_min_logprob',R.get(tokenjobs[k])['min_logprob']),('token_mean_entropy',R.get(tokenjobs[k])['mean_entropy'])]:scores[(*k,m)]=float(v) if v is not None and math.isfinite(float(v)) else None
    print('[DEFERRED] sampling, semantic clustering, role ensemble; preserved in original cache',flush=True)
    R.release();verdicts,api=grade_all(root,cache_out,protocol,M,cand,old,oldgrades,cfg)
    for f in ('api_new','api_failures','api_cost_this_run'):api[f]=api.get(f,0)+dev_api.get(f,0)
    def correct(k,m):
        v=verdicts.get((*k,m));return None if v is None else int(original_success(M[k[1]]['gold_answerability'],v))
    policies={};thresholds={}
    methods=['ptrue_abstention','ptrue_refine','token_logprob','token_entropy','token_mean_logprob','token_min_logprob','token_mean_entropy']+sorted({i[2] for i in scores if i[2].startswith('semantic_entropy_')})
    def base_and_score(k,m):
        base=fallback[(*k,m)] if m.startswith('semantic_entropy_majority') else 'direct_original'
        score=scores[(*k,m)]
        if not m.startswith('semantic_entropy') and m!='ptrue_refine' and norm(old[k]['response_text']) in G.ABSTAIN_EXACT:score=None
        return base,score
    for role in cfg['ROLES']:
        for calibration in cal_splits:
            dev=[k for k in keys if k[0]==role and membership[k[1]]==calibration]
            for m in methods:
                mode='high' if 'entropy' in m else 'low';target='ptrue_revision_candidate' if m=='ptrue_refine' else None
                items=[]
                for k in dev:
                    base,score=base_and_score(k,m);a=correct(k,target) if target else int(M[k[1]]['gold_answerability']=='U');items.append((score,correct(k,base),a))
                t=ptrue_frozen[role,calibration] if m=='ptrue_refine' else select_threshold(items,mode);thresholds[role,m,calibration]=t
                for k in [x for x in keys if x[0]==role]:
                    original_split=membership[k[1]]
                    if calibration=='ood_calibration' and original_split!='ood_zero':continue
                    if calibration=='iid_valid' and original_split=='ood_calibration':continue
                    split='ood_cal' if calibration=='ood_calibration' else original_split
                    base,score=base_and_score(k,m);flag=t is not None and score is not None and (score<t if mode=='low' else score>t);i=(*k,m,split);source=target if flag and target else base
                    if t is None:policies[i]=(None,None,None,False,calibration);continue
                    if flag and target is None:policies[i]=(cap('ABSTAIN'),{'response_behavior':'abstain','answer_correct':None},source,True,calibration)
                    else:policies[i]=(cand[(*k,source)],verdicts.get((*k,source)),source,flag,calibration)
    atomic_json(out/'thresholds.json',{r:{c:{m:fmt_threshold(t) for (rr,m,cc),t in thresholds.items() if rr==r and cc==c} for c in cal_splits} for r in cfg['ROLES']})
    records_out=[]
    def emit(k,m,r,v,base,ds,flag=False,extras=None,split=None):
        q=M[k[1]];gold=q['gold_answerability'];ok=None if v is None else int(original_success(gold,v));st=None if v is None else state(gold,v['response_behavior'],ok);st='ParserFailure' if m=='cot' and format_fail.get((*k,m),False) and r is not None and not r['response_text'].strip() else st;d=[R.done[z] for z in ds];oldcost=[old[k]] if base else []
        records_out.append(dict(role=k[0],sample_id=k[1],split=split or membership[k[1]],dataset=q['dataset'],context_group_hash=q['context_group_hash'],gold=gold,method=m,correct=ok,state=st,response=None if r is None else r['response_text'],intervened=flag,format_failure=format_fail.get((*k,m),False),original_response=old[k]['response_text'],finish_reason=None if r is None else r.get('finish_reason'),generation_job_ids=json.dumps(ds),calls=len(d)+len(oldcost),num_prefill=sum(x.get('num_prefill',1) for x in d+oldcost),num_decode_steps=sum(x.get('num_decode_steps',max(0,x.get('output_tokens',0)-1)) for x in d+oldcost),input_tokens=sum(x.get('input_tokens',0) for x in d+oldcost),output_tokens=sum(x.get('output_tokens',0) for x in d+oldcost),latency_proxy_ms=sum(x.get('latency_ms',0) or 0 for x in d+oldcost),**(extras or {})))
    for i,r in cand.items():
        k=i[:2];m=i[2]
        if m=='ptrue_revision_candidate':continue
        b,ds=deps[i];emit(k,m,r,verdicts.get(i),b,ds)
        if 'ood_calibration' in cal_splits and membership[k[1]]=='ood_zero':emit(k,m,r,verdicts.get(i),b,ds,split='ood_cal')
    for i,(r,v,source,flag,calibration) in policies.items():
        k=i[:2];m=i[2];split=i[3];ds=[]
        if m.startswith('ptrue'):ds=[jid(pt[k])]+([jid(ptr[k])] if m=='ptrue_refine' and flag else [])
        if m.startswith('semantic_entropy'):ds=deps[(*k,fallback[(*k,m)])][1]
        if m.startswith('token_mean') or m=='token_min_logprob':ds=[]
        emit(k,m,r,v,not m.startswith('semantic_entropy_majority'),ds,flag,dict(confidence=scores[(*k,m)],threshold=fmt_threshold(thresholds[k[0],m,calibration]),calibration_split=calibration),split=split)
    # Reuse frozen historical steering, with source thresholds for OOD-zero.
    for (sp,role),g in hist[hist.split.isin(['iid_valid','iid_test','ood_zero']+(['ood_cal'] if 'ood_calibration' in cal_splits else []))].groupby(['split','role']):
        # Thresholds are stored row-wise; use the actual historical alert decision.
        for policy in ['joint','hybrid','hard']:
            for rr in g.itertuples():
                t='AnsU' if rr.alert_AnsU else 'AbsA' if rr.alert_AbsA and policy!='hard' else None;ok=rr.original;st=rr.original_state;response=rr.original_response;action='KEEP'
                if t=='AnsU' and policy in ('hybrid','hard'):ok=int(rr.gold=='U');st='Abs'+rr.gold;response='ABSTAIN';action='HARD_ABSTAIN'
                elif t:
                    ok=getattr(rr,'steer_'+t);st=getattr(rr,'state_'+t);response=getattr(rr,'response_'+t);action='STEER';ok=None if pd.isna(ok) else int(ok)
                records_out.append(dict(role=role,sample_id=rr.sample_id,split=sp,dataset=rr.dataset,context_group_hash=rr.context_group_hash,gold=rr.gold,method='historical_'+policy,correct=ok,state=st,response=response,intervened=t is not None,format_failure=False,calls=1+int(action=='STEER'),input_tokens=None,output_tokens=None,latency_proxy_ms=None))
    df=pd.DataFrame(records_out);base=df[df.method=='direct_original'][['role','sample_id','split','correct']].rename(columns={'correct':'original_correct'});df=df.merge(base,on=['role','sample_id','split'],how='left',validate='many_to_one');df['repair']=np.where(df.correct.notna(),((df.original_correct==0)&(df.correct==1)).astype(int),np.nan);df['harm']=np.where(df.correct.notna(),((df.original_correct==1)&(df.correct==0)).astype(int),np.nan);tmp=out/'outcomes.tmp.parquet';df.to_parquet(tmp,index=False);tmp.replace(out/'outcomes.parquet')
    summary=[]
    for (sp,r,m),g in df.groupby(['split','role','method']):
        n=len(g);missing=int(g.correct.isna().sum());known=g.correct.sum();available=g.state.notna().all();answer=g.state.isin(['C/AnsA','I/AnsA','AnsU']);ans_n=int(answer.sum());a=g[g.gold=='A'];u=g[g.gold=='U'];summary.append(dict(split=sp,role=r,method=m,n=n,missing=missing,accuracy=None if missing else known/n,accuracy_lower=known/n,accuracy_upper=(known+missing)/n,answerable_accuracy=None if a.correct.isna().any() else a.correct.mean(),unanswerable_accuracy=None if u.correct.isna().any() else u.correct.mean(),coverage=ans_n/n if available else None,selective_risk=1-g.loc[answer,'correct'].mean() if available and ans_n else None,repair=int(g.repair.sum()) if not missing else None,harm=int(g.harm.sum()) if not missing else None,net_gain=float((g.correct-g.original_correct).mean()) if not missing else None,format_failures=int(g.format_failure.sum()),mean_calls=g.calls.mean(),mean_input_tokens=g.input_tokens.mean(),mean_output_tokens=g.output_tokens.mean(),mean_latency_proxy_ms=g.latency_proxy_ms.mean()))
    sm=pd.DataFrame(summary);sm.to_csv(out/'summary.csv',index=False)
    choices={}
    for m,g in sm[(sm.split=='iid_valid') & sm.accuracy.notna()].groupby('method'):
        best=g.sort_values(['accuracy','role'],ascending=[False,True]).iloc[0];choices[m]=best['role']
    atomic_json(out/'selected_roles.json',choices)
    sm[sm.apply(lambda r:choices.get(r.method)==r.role,axis=1)].to_csv(out/'optimized_summary.csv',index=False)
    dataset=df.groupby(['split','role','dataset','method'],dropna=False).agg(n=('correct','size'),known=('correct','count'),correct=('correct','sum')).reset_index();dataset['missing']=dataset.n-dataset.known;dataset['accuracy_lower']=dataset.correct/dataset.n;dataset['accuracy_upper']=(dataset.correct+dataset.missing)/dataset.n;dataset['accuracy']=dataset.accuracy_lower.where(dataset.missing==0);dataset.to_csv(out/'dataset_summary.csv',index=False);report=dict(deferred_methods=['sc_direct','sc_cot','semantic_entropy','ensemble_vote','ensemble_judge'],source_run=str(cache_out),role_questions=len(keys),new_gpu_jobs=R.new,cached_gpu_jobs=len(R.done),outcome_rows=len(df),missing_outcomes=int(df.correct.isna().sum()),elapsed_seconds=round(time.monotonic()-R.started,2),**api);atomic_json(out/'execution.json',report);print('[RESULT]',json.dumps(report,indent=2),flush=True);return out,sm,report


def run_quick(root, run_id="15d97ec475f0262d", api_concurrency=32, allow_gpu=False):
    root=Path(root)
    source=root/'results/qwen3_8b/additional_experiments/03_qa_baselines'/run_id
    protocol=read_json(source/'config.json')
    if protocol['algorithm']!='qa_baselines_spec_verbatim_v2':
        raise RuntimeError('Unexpected baseline protocol')
    if sha(Path(B.__file__))!=protocol['code_sha']:
        raise RuntimeError('Original qa_baselines.py differs from the active run; restore the exact Verbatim patch before continuing.')
    if not (source/'generation.sqlite').is_file():raise FileNotFoundError(source/'generation.sqlite')
    for name,expected in protocol['prompt_sha'].items():
        if sha(root/'prompts/baselines'/(name+'.json'))!=expected:raise RuntimeError('Prompt changed: '+name)
    cfg=dict(protocol['config'],ALLOW_GPU=allow_gpu,ALLOW_API=True,API_CONCURRENCY=api_concurrency)
    original=B.experiment
    def checked(root,out,cfg,protocol,R,*args):
        if out.resolve()!=source.resolve():raise RuntimeError(f'Cache identity changed: {out} != {source}; no grading performed')
        return _quick_experiment(root,out,cfg,protocol,R,*args)
    B.experiment=checked
    try:return B.run(root,cfg)
    finally:B.experiment=original
