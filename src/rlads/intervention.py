"""Execute paired restarts on frozen alerts; new runs never overwrite evidence."""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import gc
import random
import time
import numpy as np
from .collection import (atomic_json, capture_protocol, digest, dump, export,
                         open_checkpoint, put, records, sha, read_questions, read_json)
from .evaluation import require, original_success, choose_target
from .storage import rows, index, registry, cohorts
from .steering import direction_index, generate_batch


def plan(root,model,roles,family,limit=None):
    D=direction_index(root,model); result=root/'results'/model
    splits=('iid_test','ood_zero','ood_cal') if family=='iid' else ('lodo_zero','lodo_cal')
    cases={}
    for r in rows(result/'detection/predictions.parquet'):
        if r['protocol'] not in splits or r['role'] not in roles or not r['detector_prediction']:continue
        fold=r['heldout'] if family=='lodo' else None
        k=(fold,r['role'],r['target'],r['sample_id']); c,v=D[k[:3]]
        if k not in cases:
            cases[k]={'fold':fold,'role':k[1],'target':k[2],'sample_id':k[3],'layer':c['layer'],'method':c['method'],'alpha':c['alpha'],'vector_sha':c['vector_bytes_sha256'],'splits':[]}
        cases[k]['splits'].append(r['protocol'])
    out=[cases[k] for k in sorted(cases,key=lambda k:tuple('' if x is None else x for x in k))]
    for r in out:r['splits'].sort()
    return out[:limit] if limit is not None else out


def paired_generate(root,model,cfg,roles,family,run_dir,cases,initial_batch=64,max_batch=256,max_batch_tokens=65536):
    import torch
    from .generation import _create_model,_user_message
    manifest=root/'data/benchmarks/questions.jsonl';questions=read_questions(manifest);M={r['key']:r for r in questions}
    require(bool(cases),'No positive cases in selection')
    D=direction_index(root,model); originals=index(rows(root/'results'/model/'original/generations.parquet'),lambda r:(r['role'],r['key']))
    protocols={}; systems={};model_path=None
    for role in roles:
        p,system,model_path=capture_protocol(root,model,cfg,role,questions,manifest);protocols[role]=p;systems[role]=system
    protocol=dict(model=model,family=family,cases_sha=digest(cases),capture=protocols,batch=[initial_batch,max_batch,max_batch_tokens],algorithm='paired_prefill_v1')
    db=open_checkpoint(run_dir/'generation.sqlite',protocol); start=time.monotonic()
    try:
        done=records(db);keys={digest(r):r for r in cases};require(set(done)<=set(keys),'unexpected generation keys')
        pending=[(k,r) for k,r in keys.items() if k not in done]
        print(f'[RESUME] paired generation {len(done)}/{len(keys)}',flush=True)
        if pending:
            random.seed(cfg['seed']);np.random.seed(cfg['seed']);torch.manual_seed(cfg['seed']);torch.cuda.manual_seed_all(cfg['seed']);torch.backends.cuda.matmul.allow_tf32=False
            tok,net,blocks=_create_model(model_path)
            TOK={}
            for _,r in pending:
                k=(r['role'],r['sample_id'])
                if k in TOK:continue
                msg=[{'role':'system','content':systems[k[0]]},{'role':'user','content':_user_message(M[k[1]])}]
                text=tok.apply_chat_template(msg,tokenize=False,add_generation_prompt=True,enable_thinking=False)
                TOK[k]=tok(text,add_special_tokens=False,truncation=False)['input_ids']
                require(len(TOK[k])==originals[k]['input_tokens'],('token length drift',k))
            buckets=defaultdict(list)
            for k,r in pending:buckets[r['layer'],r['method'],r['alpha']].append((k,r))
            batchsize=initial_batch;good=0
            for (layer,method,alpha),items in buckets.items():
                items.sort(key=lambda p:len(TOK[p[1]['role'],p[1]['sample_id']]))
                while items:
                    n=min(batchsize,len(items))
                    while n>1 and n*max(len(TOK[r['role'],r['sample_id']]) for _,r in items[:n])>max_batch_tokens:n=max(1,n//2)
                    chosen=items[:n];ids=[TOK[r['role'],r['sample_id']] for _,r in chosen];vectors=[D[r['fold'],r['role'],r['target']][1] for _,r in chosen]
                    oom=False
                    try:
                        baseline,_=generate_batch(net,tok,blocks,ids,layer,vectors,0.,cfg['max_new_tokens'],method='baseline')
                        edited,_=generate_batch(net,tok,blocks,ids,layer,vectors,alpha,cfg['max_new_tokens'],method=method)
                    except torch.cuda.OutOfMemoryError:oom=True
                    if oom:
                        gc.collect();torch.cuda.empty_cache();good=0
                        if n==1:raise RuntimeError('Singleton OOM; no truncation')
                        batchsize=max(1,n//2);print('[OOM]',batchsize,flush=True);continue
                    # Both outputs in one transaction, one record per pair.
                    values=[]
                    for (k,r),b,e in zip(chosen,baseline,edited):
                        rec={**r,'case_id':k,'baseline':b,'steered':e,'baseline_token_match':b['generated_token_ids']==originals[r['role'],r['sample_id']]['generated_token_ids']}
                        values.append((k,rec));done[k]=rec
                    with db:db.executemany('INSERT INTO records VALUES(?,?)',[(k,dump(v)) for k,v in values])
                    del items[:n];good+=1
                    if good>=3:batchsize=min(max_batch,max(batchsize+1,int(batchsize*1.25)));good=0
                    print(f'[PAIR] {len(done)}/{len(keys)} ({100*len(done)/len(keys):.2f}%) L{layer} {method} alpha={alpha} batch={n} elapsed={time.monotonic()-start:.1f}s',flush=True)
            del net;gc.collect();torch.cuda.empty_cache()
        require(set(done)==set(keys),'generation incomplete');export(db,run_dir/'paired_generations.parquet')
        result={'status':'complete','pairs':len(done),'model':model,'family':family,'elapsed_seconds':time.monotonic()-start,'baseline_token_matches':sum(r['baseline_token_match'] for r in done.values())}
        atomic_json(run_dir/'generation_audit.json',result);return result
    finally:db.close()


def paired_grade(root,model,run_dir,allow_api=False,judge_model='deepseek/deepseek-v4.1-flash-1017',concurrency=8):
    import sqlite3
    from . import grading as g
    path=run_dir/'generation.sqlite';require(path.is_file(),'generation checkpoint missing')
    with sqlite3.connect(path.resolve().as_uri()+'?mode=ro',uri=True) as db:
        cp=read_json_value(db.execute('SELECT payload FROM protocol WHERE id=1').fetchone()[0]);caps=records(db)
    require(cp['model']==model and caps,'capture protocol mismatch')
    audit=read_json(run_dir/'generation_audit.json')
    require(audit['status']=='complete' and audit['pairs']==len(caps),'complete generation required')
    require(all(p['manifest_sha']==sha(root/'data/benchmarks/questions.jsonl') for p in cp['capture'].values()),'benchmark mismatch')
    M={r['key']:r for r in read_questions(root/'data/benchmarks/questions.jsonl')}
    prompt=(root/'prompts/deepseek_judge.txt').read_text().strip()
    protocol=dict(model=model,generation_sha=digest(caps),judge_model=judge_model,prompt_sha=digest(prompt),rule='paired_python_api_v1',judge_max_tokens=128,request_json_mode=False)
    ph=digest(protocol);db=open_checkpoint(run_dir/'grading.sqlite',protocol)
    try:
        done=records(db);jobs={};mapping={}
        for k,r in caps.items():
            q=M[r['sample_id']]
            for condition in ('baseline','steered'):
                c=r[condition];gid=digest([q['key'],c['response_text'],c['finish_reason'],ph]);mapping[k,condition]=gid
                if gid in done or gid in jobs:continue
                v=g.python_grade(q,c)
                if v is None:jobs[gid]=(q,c,r['role'])
                else:put(db,gid,v);done[gid]=v
        print('[GRADE] cached/python',len(done),'pending API',len(jobs),flush=True)
        if jobs and allow_api:
            config=dict(judge_model=judge_model,judge_max_tokens=128,request_json_mode=False,max_attempts=3,timeout_seconds=90,api_key_file='',max_new_tokens=64)
            key=g.load_api_key(root,config)
            def task(item):
                gid,(q,c,role)=item;return gid,g.grade_api_task(q,c,prompt,dict(config,role=role),key,ph)
            with ThreadPoolExecutor(max_workers=concurrency) as ex:
                for i,f in enumerate(as_completed([ex.submit(task,item) for item in jobs.items()]),1):
                    gid,v=f.result();failed='error' in v;put(db,gid,v,failed)
                    if not failed:done[gid]=v
                    if i%25==0 or i==len(jobs):print('[API]',i,'/',len(jobs),flush=True)
        # Never infer missing outcomes. Preserve both responses and verdicts.
        import pyarrow as pa
        import pyarrow.parquet as pq
        original=index(rows(root/'results'/model/'original/grades.parquet'),lambda r:(r['role'],r['key']))
        out=[]
        for k,r in caps.items():
            b=done.get(mapping[k,'baseline']);e=done.get(mapping[k,'steered']);q=M[r['sample_id']];o=original_success(q['gold_answerability'],original[r['role'],r['sample_id']])
            for sp in r['splits']:
                out.append(dict(case_id=k,split=sp,heldout=r['fold'],role=r['role'],sample_id=r['sample_id'],target=r['target'],layer=r['layer'],method=r['method'],alpha=r['alpha'],original_success=o,restart_success=original_success(q['gold_answerability'],b) if b else None,success=original_success(q['gold_answerability'],e) if e else None,baseline_behavior=b['response_behavior'] if b else None,steered_behavior=e['response_behavior'] if e else None,baseline_output=r['baseline']['response_text'],steered_output=r['steered']['response_text'],baseline_grade_id=mapping[k,'baseline'],steered_grade_id=mapping[k,'steered']))
        tmp=run_dir/'target_outcomes.tmp.parquet';pq.write_table(pa.Table.from_pylist(out),tmp,compression='zstd');tmp.replace(run_dir/'target_outcomes.parquet')
        policy_rows=compose_policies(root,model,cp,out,M,original)
        tmp=run_dir/'policy_outcomes.tmp.parquet';pq.write_table(pa.Table.from_pylist(policy_rows),tmp,compression='zstd');tmp.replace(run_dir/'policy_outcomes.parquet')
        audit={'policy_rows':len(policy_rows),'missing_policy_outcomes':sum(r['rlads_success'] is None or r['restart_success'] is None for r in policy_rows),'status':'complete' if set(mapping.values())<=set(done) else 'incomplete','pairs':len(caps),'grade_keys':len(set(mapping.values())),'graded':len(set(mapping.values())&set(done)),'api_enabled':allow_api,'target_memberships':len(out),'missing_memberships':sum(r['success'] is None or r['restart_success'] is None for r in out)}
        atomic_json(run_dir/'grading_audit.json',audit);return audit
    finally:db.close()


def read_json_value(s):
    import json
    return json.loads(s)


def policy_values(gold,original,alerts,observed,policy):
    target=choose_target(alerts,policy)
    row=observed.get(target) if target else None
    steered=original if target is None else row.get('success') if row else None
    restart=original if target is None else row.get('restart_success') if row else None
    hard=(gold=='U') if target=='AnsU' else original
    hybrid=hard if target=='AnsU' else steered
    return dict(chosen_target=target or 'none',acted=target is not None,both_positive=all(alerts.get(t,False) for t in ('AnsU','AbsA')),original_success=original,restart_success=restart,rlads_success=steered,hard_success=hard,hybrid_success=hybrid)

def compose_policies(root,model,cp,out,M,original):
    iid=registry(root,'iid_ood',M);lodo=registry(root,'lodo',M);cohort,folds=cohorts(iid,lodo)
    splits=('iid_test','ood_zero','ood_cal') if cp['family']=='iid' else ('lodo_zero','lodo_cal')
    roles=set(cp['capture']);D={}
    for r in rows(root/'results'/model/'detection/predictions.parquet'):
        if r['protocol'] in splits and r['role'] in roles:
            k=(r['protocol'],r['role'],r['sample_id'],r['target']);require(k not in D,'duplicate detector membership');D[k]=r['detector_prediction']
    outcomes=index(out,lambda r:(r['split'],r['role'],r['sample_id'],r['target']))
    result=[]
    for sp in splits:
        for role in sorted(roles):
            for sid in sorted(cohort[sp]):
                k=(sp,role,sid);q=M[sid];g=original[role,sid];o=original_success(q['gold_answerability'],g)
                if g['response_behavior']=='invalid':require(not any((*k,t) in D for t in ('AnsU','AbsA')),'invalid has detector')
                else:require(all((*k,t) in D for t in ('AnsU','AbsA')),'detector missing')
                alerts={t:bool(D.get((*k,t),False)) for t in ('AnsU','AbsA')}
                observed={t:outcomes[(*k,t)] for t in alerts if (*k,t) in outcomes}
                for policy in ('AnsU','AbsA','joint'):
                    result.append(dict(split=sp,role=role,sample_id=sid,heldout=folds[sid] if sp.startswith('lodo') else None,policy=policy,**policy_values(q['gold_answerability'],o,alerts,observed,policy)))
    return result
