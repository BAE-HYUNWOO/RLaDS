"""Context-grounded QA baseline adaptations. No training or latent ablation."""
from pathlib import Path
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib, json, math, random, time, re, gc, inspect
import numpy as np
import pandas as pd
from .collection import capture_protocol, open_checkpoint, records, put, atomic_json, digest
from .storage import rows, registry, cohorts, read_json, sha
from .generation import _create_model, _user_message
from .evaluation import original_success, state
from . import grading as G

PROMPT_FILES = ('fewshot','cot','answerability_first','self_refine','cove','semantic_equivalence','ptrue','ensemble_judge','answer_only','common')

def load_prompts(root):
    folder=Path(root)/'prompts/baselines'
    return {name:read_json(folder/(name+'.json')) for name in PROMPT_FILES}

def render(P,name,field,**values):
    return P[name][field].format(**values)

def fields(q,**kw):return dict(context=q['context'],question=q['question'],**kw)

def ensemble_user(P,q,responses):
    vals=fields(q,**{f'response_{i+1}':v for i,v in enumerate(responses)})
    return P['ensemble_judge']['user_6' if len(responses)==6 else 'user'].format(**vals)

def norm(s):return G.normalize_answer(s)
def extract(s, token_count=None):
    m=re.findall(r'^\s*FINAL\s*:\s*(.*)$',s,re.I|re.M)
    if m and m[-1].strip():return m[-1].strip(),False
    alt=re.search(r'^\s*(?:Final answer|Answer)\s*:\s*([^\n]+)\s*\Z',s,re.I|re.M)
    if alt and alt.group(1).strip():return alt.group(1).strip(),True
    # A short single-line completion can be an actual answer despite a missing delimiter.
    if token_count is not None and token_count<=64 and s.strip() and len(s.strip().splitlines())==1:return s.strip(),True
    return '',True
def plan_questions(s):
    try:
        start=s.index('[');end=s.rindex(']');v=json.loads(s[start:end+1]);return list(dict.fromkeys(x.strip() for x in v if isinstance(x,str) and x.strip()))[:3] if isinstance(v,list) else []
    except (ValueError,TypeError):return []
def entropy(counts):
    n=sum(counts);return -sum(c/n*math.log(c/n) for c in counts if c) if n else None

def select_threshold(items, mode):
    # items: (score, keep_correct, action_correct). Never tune on test/OOD.
    if not items or any(x[1] is None or x[2] is None for x in items):return None
    usable=[x for x in items if x[0] is not None and math.isfinite(x[0])]
    grid=[float('-inf'),float('inf')]+(np.quantile([x[0] for x in usable],np.linspace(0,1,101)).tolist() if usable else [])
    best=None
    for t in grid:
        flags=[x[0] is not None and math.isfinite(x[0]) and (x[0]<t if mode=='low' else x[0]>t) for x in items]
        acc=sum(x[2] if f else x[1] for x,f in zip(items,flags));key=(acc,-sum(flags))
        if best is None or key>best[0]:best=(key,t)
    return best[1]

def fmt_threshold(t):return None if t is None else str(t)

def job(sys,user,n=64,sample=False,salt='',label=False,temperature=None,score_tokens=None):
    return dict(system=sys,user=user,max_tokens=n,sample=sample,salt=salt,label=list(label) if label else None,temperature=temperature,score_tokens=score_tokens)

def jid(j):return digest(j)

def cap(response,finish='eos',**kw):return dict(response_text=response,finish_reason=finish,**kw)

class Runner:
    def __init__(self,root,out,protocol,cfg,model_path):
        self.root=root;self.out=out;self.cfg=cfg;self.model_path=model_path;self.protocol=protocol
        self.db=open_checkpoint(out/'generation.sqlite',protocol);self.done=records(self.db);self.net=None;self.tok=None;self.new=0;self.started=time.monotonic()
        self.batch=cfg['INITIAL_BATCH'];self.good=0
    def close(self):
        self.db.close();self.release()
    def release(self):
        if self.net is not None:
            import torch
            self.net=None;self.tok=None;gc.collect();torch.cuda.empty_cache()
    def load(self):
        if self.net is not None:return
        import torch
        if not self.cfg['ALLOW_GPU']:raise RuntimeError('GPU disabled for pending generation')
        torch.backends.cuda.matmul.allow_tf32=False
        self.tok,self.net,_=_create_model(self.model_path)
        sig=inspect.signature(self.net.forward).parameters
        self.extra={'logits_to_keep':1} if 'logits_to_keep' in sig else ({'num_logits_to_keep':1} if 'num_logits_to_keep' in sig else {})
    def execute(self,jobs,tag):
        import torch
        unique={jid(j):j for j in jobs};pending={k:j for k,j in unique.items() if k not in self.done};total=len(unique);cached=total-len(pending)
        print(f'[{tag}] cached={cached}/{total} pending={len(pending)}',flush=True)
        if not pending:return
        self.load();buckets=defaultdict(list)
        for k,j in pending.items():
            text=self.tok.apply_chat_template([{'role':'system','content':j['system']},{'role':'user','content':j['user']}],tokenize=False,add_generation_prompt=True,enable_thinking=False)
            ids=self.tok.encode(text,add_special_tokens=False);buckets[j['max_tokens'],j['sample'],tuple(j['label'] or ()),j['temperature'],j['score_tokens'] is not None].append((k,j,ids))
        processed=0;t0=time.monotonic()
        for (limit,sample,label,temp,score),items in buckets.items():
            items.sort(key=lambda x:(len(x[2]),x[0]));pos=0
            while pos<len(items):
                n=min(self.batch,len(items)-pos)
                while n>1 and (n*(len(items[pos+n-1][2])+limit)>self.cfg['MAX_BATCH_TOKENS'] or (score and n*max(1,max(len(x[1]['score_tokens']) for x in items[pos:pos+n]))>512)):n=max(1,n//2)
                chunk=items[pos:pos+n];failed=False
                try:res=self.score(chunk,label) if label or score else self.forward(chunk,limit,sample,temp)
                except torch.cuda.OutOfMemoryError:failed=True
                if failed:
                    gc.collect();torch.cuda.empty_cache();self.good=0
                    if n==1:raise RuntimeError('Singleton OOM; context not truncated')
                    self.batch=max(1,n//2);print('[OOM] batch ->',self.batch,flush=True);continue
                for (k,j,ids),r in zip(chunk,res):
                    r['job_id']=k; r['job_salt']=j['salt']; r['label_candidates']=j['label']; r['system_prompt']=j['system']; r['user_prompt_sha256']=hashlib.sha256(j['user'].encode()).hexdigest(); put(self.db,k,r);self.done[k]=r;self.new+=1
                pos+=n;processed+=n;self.good+=1
                if self.good>=3:self.batch=min(self.cfg['MAX_BATCH'],max(self.batch+1,int(self.batch*1.25)));self.good=0
                print(f'[{tag}] {cached+processed}/{total} ({100*(cached+processed)/max(total,1):.2f}%) batch={n} next={self.batch} rate={processed/max(time.monotonic()-t0,.001):.2f}/s',flush=True)
    def forward(self,chunk,limit,sample,temp):
        import torch
        net,tok=self.net,self.tok;dev='cuda';n=len(chunk);width=max(len(x[2]) for x in chunk)
        pad=tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
        ids=torch.tensor([[pad]*(width-len(x[2]))+x[2] for x in chunk],device=dev);mask=torch.tensor([[0]*(width-len(x[2]))+[1]*len(x[2]) for x in chunk],device=dev,dtype=torch.long)
        pos=mask.cumsum(-1)-1;pos.masked_fill_(mask==0,0)
        eos=net.generation_config.eos_token_id; eos=set(eos if isinstance(eos,(list,tuple)) else [eos if eos is not None else tok.eos_token_id]);em=[[] for _ in chunk];lps=[[] for _ in chunk];ents=[[] for _ in chunk];ended=[False]*n
        rng=[np.random.default_rng((int(x[0][:15],16)+self.cfg['SEED'])%(2**63-1)) for x in chunk] if sample else []
        torch.cuda.synchronize();start=time.perf_counter()
        with torch.inference_mode():
            out=net(input_ids=ids,attention_mask=mask,position_ids=pos,use_cache=True,return_dict=True,**self.extra)
            for step in range(limit):
                z=out.logits[:,-1].float();lp=torch.log_softmax(z,-1);chosen=[]
                if sample:
                    vals,ix=torch.topk(z,min(self.cfg['TOP_K'],z.shape[-1]),dim=-1);probs=torch.softmax(vals/(temp or self.cfg['TEMPERATURE']),-1);cut=probs.cumsum(-1)-probs>self.cfg['TOP_P'];probs=probs.masked_fill(cut,0)
                    u=torch.tensor([r.random() for r in rng],device=dev,dtype=probs.dtype)
                    cdf=probs.cumsum(-1);idx=(cdf < u[:,None]*cdf[:,-1:]).sum(-1).clamp(max=probs.shape[-1]-1)
                    nxt=ix.gather(1,idx[:,None]).squeeze(1);chosen=nxt.tolist()
                else:nxt=z.argmax(-1);chosen=nxt.tolist()
                selected=lp.gather(1,nxt[:,None]).squeeze(1).tolist(); ent=-(lp.exp()*lp).sum(-1); ent=ent.tolist();active=[not x for x in ended]
                for i,t in enumerate(chosen):
                    if active[i]:em[i].append(t);lps[i].append(selected[i]);ents[i].append(ent[i]);ended[i]=t in eos
                if all(ended) or step+1==limit:break
                mask=torch.cat([mask,torch.tensor(active,device=dev,dtype=torch.long)[:,None]],1);pos=(mask.sum(-1)-1).clamp(min=0)[:,None]
                out=net(input_ids=nxt[:,None],attention_mask=mask,position_ids=pos,past_key_values=out.past_key_values,use_cache=True,return_dict=True,**self.extra)
        torch.cuda.synchronize();ms=(time.perf_counter()-start)*1000/n
        return [cap(tok.decode(t,skip_special_tokens=True).strip(),'eos' if e else 'length',generated_token_ids=t,raw_output=tok.decode(t,skip_special_tokens=False),input_tokens=len(x[2]),output_tokens=len(t),mean_logprob=float(np.mean(l)),min_logprob=float(np.min(l)),mean_entropy=float(np.mean(en)),token_logprobs=l,num_prefill=1,num_decode_steps=max(0,len(t)-1),latency_ms=ms,batch_size=n) for x,t,l,e,en in zip(chunk,em,lps,ended,ents)]
    def score(self,chunk,labels):
        # Teacher-forced sequence log probabilities, not first-token proxies.
        import torch
        tok,net=self.tok,self.net
        pad=tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
        scores=[[] for _ in chunk]; lengths=[0]*len(chunk); start=time.perf_counter()
        for label in (labels if labels else [None]):
            targets=[tok.encode(label,add_special_tokens=False) if label is not None else x[1]['score_tokens'] for x in chunk]
            if label is not None and (any(not t for t in targets) or tok.decode(targets[0],skip_special_tokens=False)!=label):raise ValueError('label tokenization mismatch: '+label)
            seq=[x[2]+t[:-1] if t else x[2] for x,t in zip(chunk,targets)]
            width=max(map(len,seq));keep=max(1,max(map(len,targets)))
            ids=torch.tensor([[pad]*(width-len(t))+t for t in seq],device='cuda')
            mask=torch.tensor([[0]*(width-len(t))+[1]*len(t) for t in seq],device='cuda',dtype=torch.long)
            pos=(mask.cumsum(-1)-1).clamp_min(0)
            extra={k:keep for k in self.extra}
            with torch.inference_mode():
                o=net(input_ids=ids,attention_mask=mask,position_ids=pos,use_cache=False,return_dict=True,**extra)
                for i,t in enumerate(targets):
                    if not t:scores[i].append(([],[]));continue
                    lp=torch.log_softmax(o.logits[i,-len(t):].float(),-1)
                    tt=torch.tensor(t,device='cuda');ls=lp.gather(1,tt[:,None]).squeeze(1).tolist()
                    en=-(lp.exp()*lp).sum(-1);scores[i].append((ls,en.tolist()));lengths[i]+=len(t)
            del o
        torch.cuda.synchronize();ms=(time.perf_counter()-start)*1000/len(chunk)
        ans=[]
        for x,ss,n in zip(chunk,scores,lengths):
            if labels:
                a,b=[sum(t[0]) for t in ss];prob=float(np.exp(a-np.logaddexp(a,b)))
                ans.append(cap(labels[0] if prob>=.5 else labels[1],prob_a=prob,label_logprobs={str(l):sum(t[0]) for l,t in zip(labels,ss)},input_tokens=sum(len(x[2])+len(t[0])-1 for t in ss),output_tokens=0,latency_ms=ms,batch_size=len(chunk),generated_token_ids=[],num_prefill=len(labels),num_decode_steps=0))
            else:
                ls,en=ss[0];ans.append(cap('',mean_logprob=float(np.mean(ls)) if ls else None,min_logprob=float(np.min(ls)) if ls else None,mean_entropy=float(np.mean(en)) if en else None,input_tokens=len(x[2])+max(0,n-1),output_tokens=0,latency_ms=ms,batch_size=len(chunk),generated_token_ids=[],num_prefill=1,num_decode_steps=0))
        return ans
    def get(self,j):return self.done[jid(j)]

# Per-item semantic clusters: exact normalization first, then same-backbone A/B judgments.
# Sequential representative assignment avoids transitive closure over contradictory judgments.
def semantic_clusters(runner,groups,ks,P):
    assignments={k:[] for k in groups};deps={k:[] for k in groups};snap={}
    for i in range(max(ks)):
        waiting={}; jobs=[]
        for k,(q,samples) in groups.items():
            s=samples[i];t=s['response_text'];cs=assignments[k]
            if not t.strip():continue
            ab=norm(t) in G.ABSTAIN_EXACT
            exact=next((c for c in cs if norm(samples[c[0]]['response_text'])==norm(t) or (ab and norm(samples[c[0]]['response_text']) in G.ABSTAIN_EXACT)),None)
            if exact is not None:exact.append(i);continue
            candidates=[c for c in cs if not ab and norm(samples[c[0]]['response_text']) not in G.ABSTAIN_EXACT]
            if not candidates:cs.append([i]);continue
            waiting[k]=candidates
        # One representative per item per round; batch across questions.
        while waiting:
            queue={}
            for k,candidates in waiting.items():
                q,s=groups[k];j=job(P['semantic_equivalence']['system'],render(P,'semantic_equivalence','user',question=q['question'],response_a=s[candidates[0][0]]['response_text'],response_b=s[i]['response_text']),1,label=('EQUIVALENT','DIFFERENT'));queue[k]=j
            runner.execute(queue.values(),f'SEMANTIC {i+1}');next_wait={}
            for k,j in queue.items():
                deps[k].append(jid(j));c=waiting[k]
                if runner.get(j)['prob_a']>=.5:c[0].append(i)
                elif len(c)>1:next_wait[k]=c[1:]
                else:assignments[k].append([i])
            waiting=next_wait
        if i+1 in ks:
            for k,cs in assignments.items():
                s=groups[k][1];best=max(cs,key=lambda c:(len(c),max(s[z]['mean_logprob'] for z in c),-c[0])) if cs else []
                winner=max(best,key=lambda z:(s[z]['mean_logprob'],-z)) if best else None
                # Invalid samples are a distinct uncertainty mass, but not a voting class.
                counts=[len(c) for c in cs];invalid=i+1-sum(counts)
                if invalid:counts.append(invalid)
                snap[k,i+1]=(winner,entropy(counts),list(deps[k]))
    return snap

def grade_all(root,out,protocol,manifest,candidates,old,oldgrades,cfg):
    judge=protocol['judge'];prompt=(root/'prompts/deepseek_judge.txt').read_text().strip();db=open_checkpoint(out/'grading.sqlite',{'judge':judge,'prompt':protocol['judge_prompt_sha'],'algorithm':'qa_final_v2','manifest':protocol['capture']['manifest_sha']});done=records(db)
    hist={}
    for k,r in old.items():
        sig=(k[1],r['response_text'],r['finish_reason']);g=oldgrades[k];v={x:g[x] for x in ('response_behavior','answer_correct')}
        if sig not in hist:hist[sig]=v
        elif hist[sig]!=v:hist[sig]=None
    queue={};mapping={};cost=0.;new=0;fail=0
    for ident,r in candidates.items():
        sid=ident[1];q=manifest[sid];gid=digest([sid,r['response_text'],r['finish_reason'],r.get('grade_limit',64)]);mapping[ident]=gid
        if ident[2]=='direct_original' or (ident[2]=='factored_cove' and r is old[ident[:2]]):continue
        if gid in done or gid in queue:continue
        v=G.python_grade(q,r) or (hist.get((sid,r['response_text'],r['finish_reason'])) if r.get('grade_limit',64)==64 else None)
        if v is not None:put(db,gid,v);done[gid]=v
        else:queue[gid]=(q,r,ident[0])
    print('[GRADING] unique pending API',len(queue),flush=True)
    try:
        if queue and cfg['ALLOW_API']:
            conf=dict(judge_model=judge,judge_max_tokens=512,request_json_mode=False,max_attempts=3,timeout_seconds=90,api_key_file='',max_new_tokens=64);key=G.load_api_key(root,conf)
            def task(item):
                gid,(q,r,role)=item;return gid,G.grade_api_task(q,r,prompt,dict(conf,role=role,max_new_tokens=r.get('grade_limit',64)),key,digest(protocol))
            with ThreadPoolExecutor(max_workers=cfg['API_CONCURRENCY']) as ex:
                futures=[ex.submit(task,it) for it in queue.items()]
                for i,f in enumerate(as_completed(futures),1):
                    gid,v=f.result();bad='error' in v;put(db,gid,v,bad);new+=1;fail+=int(bad);cost+=float(v.get('api_cost_usd') or 0)
                    if not bad:done[gid]=v
                    if i%50==0 or i==len(futures):print(f'[API] {i}/{len(futures)} failures={fail} cost=${cost:.6f}',flush=True)
        return {k:(oldgrades[k[:2]] if k[2]=='direct_original' or (k[2]=='factored_cove' and candidates[k] is old[k[:2]]) else done.get(gid)) for k,gid in mapping.items()},dict(api_new=new,api_failures=fail,api_cost_this_run=cost,api_cost_cached_total=sum(float(v.get('api_cost_usd') or 0) for v in done.values()))
    finally:db.close()

def run(root,cfg):
    root=Path(root);src=root/'results/qwen3_8b';M={r['key']:r for r in rows(root/'data/benchmarks/questions.parquet')};iid=registry(root,'iid_ood',M);lodo=registry(root,'lodo',M);co,_=cohorts(iid,lodo)
    splits=['iid_valid','iid_test','ood_zero']; membership={sid:s for s in splits for sid in co[s]}
    if cfg.get('RUN_OOD_CALIBRATION',False):
        cal={sid for d in iid['ood_datasets'] for sid in iid['parts'][d]['cal']};assert not cal.intersection(membership);membership.update({sid:'ood_calibration' for sid in cal})
    roles=cfg['ROLES'];keys=[(r,sid) for r in roles for sid in sorted(membership)]
    if any(M[sid].get('options') for sid in membership):raise ValueError('This free-form baseline protocol requires free-form questions')
    old={(r['role'],r['key']):r for r in rows(src/'original/generations.parquet')};oldgrades={(r['role'],r['key']):r for r in rows(src/'original/grades.parquet')};systems=read_json(root/'prompts/roles.json')
    fit=sorted(sid for d in iid['iid_datasets'] for sid in iid['parts'][d]['fit']);rng=random.Random(cfg['SEED']);demo=[]
    for a in ['A','U']:
        pool=[M[s] for s in fit if M[s]['gold_answerability']==a and (a=='U' or M[s]['gold_answers'])];pool=sorted(pool,key=lambda x:(len(x['context']),x['key']))[:max(1,len(pool)//4)];q=rng.choice(pool);g=q['gold_answers'];ans=(g[0] if isinstance(g,list) else g) if a=='A' else 'ABSTAIN';demo.append(dict(sample_id=q['key'],context=q['context'],question=q['question'],answer=ans))
    modelcfg=read_json(root/'configs/models/qwen3_8b.json');modelcfg['seed']=cfg['SEED'];capture,_,mp=capture_protocol(root,'qwen3_8b',modelcfg,roles[0],list(M.values()),root/'data/benchmarks/questions.jsonl');capture.pop('role');capture.pop('prompt_sha')
    settings=read_json(src/'intervention/provenance/iid_ood/settings.json');judgeprompt=(root/'prompts/deepseek_judge.txt').read_text().strip();judge_sha=hashlib.sha256(judgeprompt.encode()).hexdigest();assert judge_sha==settings['judge_prompt']
    protocol=dict(capture=capture,judge=settings['judge'],judge_prompt_sha=judge_sha,config={k:v for k,v in cfg.items() if k not in ('ALLOW_GPU','ALLOW_API','API_CONCURRENCY')},algorithm='qa_baselines_spec_verbatim_v2',original_generations_sha=sha(src/'original/generations.parquet'),original_grades_sha=sha(src/'original/grades.parquet'),code_sha=sha(Path(__file__)),demo=demo,prompt_sha={n:sha(root/'prompts/baselines'/(n+'.json')) for n in PROMPT_FILES});out=src/'additional_experiments/03_qa_baselines'/digest(protocol)[:16];out.mkdir(parents=True,exist_ok=True);atomic_json(out/'config.json',protocol);atomic_json(out/'fewshot_examples.json',demo);atomic_json(out/'prompt_snapshot.json',load_prompts(root));atomic_json(out/'role_prompt_snapshot.json',systems)
    print('[RUN]',out,'role-question count',len(keys),flush=True)
    from . import utility as U
    hist,_,_=U.load(root,roles)
    import fcntl
    with (out/'run.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);runner=Runner(root,out,protocol,cfg,mp)
        try:
            return experiment(root,out,cfg,protocol,runner,M,keys,membership,old,oldgrades,systems,demo,hist)
        finally:runner.close()

def experiment(root,out,cfg,protocol,R,M,keys,membership,old,oldgrades,systems,demo,hist):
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
    dev_grades,dev_api=grade_all(root,out,protocol,M,dev_candidates,old,oldgrades,cfg)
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
    allroles=['direct','evidence','sufficiency','multihop','counterfactual','skeptical'];ekeys=sorted(membership)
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
    for style,temp in [('direct',cfg['TEMPERATURE']),('cot',cfg['TEMPERATURE'])]+[('direct',t) for t in cfg.get('SEMANTIC_TEMPERATURES',[]) if t!=cfg['TEMPERATURE']]:
        js={k:[job(prompt(k) if style=='direct' else P['cot']['system'],_user_message(M[k[1]]) if style=='direct' else render(P,'cot','user',**fields(M[k[1]])),64 if style=='direct' else 512,True,salt=f'{k[0] if style=="direct" else "independent"}:{k[1]}:{i}',temperature=temp) for i in range(K)] for k in keys}
        R.execute([j for group in js.values() for j in group],f'SAMPLE_{style}')
        groups={}
        for k in keys:
            ss=[R.get(j).copy() for j in js[k]]
            if style=='cot':
                for s in ss:s['response_text'],s['parse_failure']=extract(s['response_text'],s.get('output_tokens'));s['grade_limit']=64
            groups[k]=(M[k[1]],ss)
        snaps=semantic_clusters(R,groups,ks,P)
        for k in keys:
            for n in ks:
                idx,h,ds=snaps[k,n];m=f'sc_{style}_{n}'+('' if temp==cfg['TEMPERATURE'] else f'_t{temp:g}');add(k,m,groups[k][1][idx] if idx is not None else cap(''),js[k][:n]+ds);format_fail[(*k,m)]=idx is None or bool(groups[k][1][idx].get('parse_failure',False)) if idx is not None else True
                if style=='direct' and n in cfg.get('ENTROPY_COUNTS',[5,10]):
                    for variant in ('original','majority'):
                        sem=f'semantic_entropy_{variant}_{n}_t{temp:g}';scores[(*k,sem)]=h;fallback[(*k,sem)]=m
    # Role-3 composition fixed by original validation accuracy, not test or OOD.
    valid=[sid for sid in ekeys if membership[sid]=='iid_valid']
    best3=sorted(allroles,key=lambda r:(-sum(original_success(M[s]['gold_answerability'],oldgrades[r,s]) for s in valid),allroles.index(r)))[:3]
    atomic_json(out/'ensemble_roles.json',{'three':best3,'six':allroles,'selection':'top three original IID validation accuracy'})
    for count,rr in [(3,best3),(6,allroles)]:
        ensemble={sid:[dict(old[r,sid],mean_logprob=R.get(tokenjobs[r,sid])['mean_logprob'] if R.get(tokenjobs[r,sid])['mean_logprob'] is not None else -1e9) for r in rr] for sid in ekeys}
        es=semantic_clusters(R,{sid:(M[sid],ss) for sid,ss in ensemble.items()},[count],P)
        ej={sid:job(P['ensemble_judge']['system'],ensemble_user(P,M[sid],[s['response_text'] for s in ensemble[sid]])) for sid in ekeys};R.execute(ej.values(),f'ENSEMBLE_JUDGE_{count}')
        for k in keys:
            sid=k[1];idx,h,ds=es[sid,count];add(k,f'ensemble_vote_{count}',ensemble[sid][idx] if idx is not None else cap(''),ds);add(k,f'ensemble_judge_{count}',R.get(ej[sid]),[ej[sid]])
    R.release();verdicts,api=grade_all(root,out,protocol,M,cand,old,oldgrades,cfg)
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
        if m.startswith('ensemble_'):oldcost=[old[r,k[1]] for r in (best3 if m.endswith('_3') else allroles)]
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
    dataset=df.groupby(['split','role','dataset','method'],dropna=False).agg(n=('correct','size'),known=('correct','count'),correct=('correct','sum')).reset_index();dataset['missing']=dataset.n-dataset.known;dataset['accuracy_lower']=dataset.correct/dataset.n;dataset['accuracy_upper']=(dataset.correct+dataset.missing)/dataset.n;dataset['accuracy']=dataset.accuracy_lower.where(dataset.missing==0);dataset.to_csv(out/'dataset_summary.csv',index=False);report=dict(role_questions=len(keys),new_gpu_jobs=R.new,cached_gpu_jobs=len(R.done),outcome_rows=len(df),missing_outcomes=int(df.correct.isna().sum()),elapsed_seconds=round(time.monotonic()-R.started,2),**api);atomic_json(out/'execution.json',report);print('[RESULT]',json.dumps(report,indent=2),flush=True);return out,sm,report
