"""Read-only Qwen3-8B final evidence export. No generation, fit, or API calls."""
from pathlib import Path
import collections, hashlib, json, math, os, re, shutil, sqlite3, subprocess, sys, tempfile, time, zipfile
import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.stats import binomtest
from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve, precision_recall_curve
from .storage import rows, raw_rows, index, registry, cohorts, read_json, sha
from .evaluation import ROLES, TARGETS, STATES, CORRECT, ANSWER, state, original_success, digest as old_digest
from . import qa_baselines as B
from . import utility as U
from . import grading as G
from .generation import _user_message

MODEL='qwen3_8b'
KEY=['protocol','role','sample_id','method']
QKEY=['protocol','role','sample_id']
ROLE_INDEPENDENT={'cot','answerability_first'}
LEGACY_METHODS={'direct_original':'original','historical_joint':'rlads','historical_hybrid':'hybrid','historical_hard':'hard_abstention'}
EXTERNAL={'fewshot_2','cot','answerability_first','self_refine','factored_cove','ptrue_abstention','ptrue_refine','token_logprob','token_entropy','token_mean_logprob','token_min_logprob','token_mean_entropy'}
SELECTIVE={'ptrue_abstention','ptrue_refine','token_logprob','token_entropy','token_mean_logprob','token_min_logprob','token_mean_entropy'}
HISTORICAL={'original','rlads','hybrid','hard_abstention','restart','prompt','random_42','reversed','rlads_absa_only','rlads_ansu_only'}
PROTOCOLS=('iid_valid','iid_test','ood_zero','ood_cal','lodo_zero','lodo_cal')

def scrub_config(x):
    if isinstance(x,dict):
        return {k:('[REDACTED]' if re.search(r'^(api[_-]?key|.*_api_key|access_token|refresh_token|auth_token|hf_token|openrouter_token|github_token|password|secret|credentials|authorization|bearer_token)$',str(k),re.I) and v else scrub_config(v)) for k,v in x.items()}
    if isinstance(x,list):return [scrub_config(v) for v in x]
    return x

def clean_json(x):
    if isinstance(x,dict):return {str(k):clean_json(v) for k,v in x.items()}
    if isinstance(x,(tuple,list,set)):return [clean_json(v) for v in x]
    if isinstance(x,np.generic):return clean_json(x.item())
    if isinstance(x,float) and not math.isfinite(x):return None if math.isnan(x) else str(x)
    if x is pd.NA:return None
    if isinstance(x,Path):return str(x)
    return x

def safe_ratio(a,b):return float(a/b) if b else np.nan

def nonempty_text(x):return isinstance(x,str)

def numeric(x):
    try:return float(x) if x is not None and math.isfinite(float(x)) else np.nan
    except (TypeError,ValueError):return np.nan

def finish_length(r):return r.get('finish_reason') in ('length','max_tokens','max_length')

def holm(p):
    p=np.asarray(p,dtype=float); out=np.full(len(p),np.nan); ix=np.flatnonzero(np.isfinite(p)); order=ix[np.argsort(p[ix],kind='stable')]
    if len(order):out[order]=np.minimum(1,np.maximum.accumulate(p[order]*(len(order)-np.arange(len(order)))))
    return out

def paired_bootstrap(frame, cluster, reps=10000, seed=42):
    """Dataset-stratified cluster resampling. All roles stay inside each question/context cluster.
    p is a centered-bootstrap two-sided test, not a naive independent-row test.
    """
    rng=np.random.default_rng(seed); num=np.zeros(reps);den=np.zeros(reps);groups=0
    for _,g in frame.groupby('dataset',sort=True):
        tab=g.groupby(cluster,sort=True,dropna=False).delta.agg(['size','sum']).to_numpy(np.int64); k=len(tab);groups+=k
        # Multinomial sampling over identical (size, delta sum) clusters is exactly the same
        # distribution as drawing k independent cluster indices with replacement.
        unique,counts=np.unique(tab,axis=0,return_counts=True); probs=counts/k
        for start in range(0,reps,256):
            end=min(reps,start+256);take=rng.multinomial(k,probs,size=end-start);den[start:end]+=take@unique[:,0];num[start:end]+=take@unique[:,1]
    dist=100*num/den; actual=100*frame.delta.mean();lo,hi=np.quantile(dist,[.025,.975]);p=(1+np.sum(np.abs(dist-actual)>=abs(actual)-1e-12))/(reps+1)
    return dict(ci_lower_pp=float(lo),ci_upper_pp=float(hi),p_value=float(p),clusters=groups)

class Audit:
    def __init__(self,root,stage,run_id,reps,seed):
        self.root=Path(root);self.src=self.root/'results'/MODEL;self.out=Path(stage);self.run=self.src/'additional_experiments/03_qa_baselines'/run_id;self.quick=self.run/'quick_completed_baselines_v1';self.reps=reps;self.seed=seed
        self.checks=[];self.gaps=[];self.sources={};self.start=time.monotonic();self.sections={};self.flags={}
        for s in ('audit','tables','figure_data','raw','configs','code'):(self.out/s).mkdir(parents=True,exist_ok=True)
    def check(self,name,condition,detail=None):
        result=bool(condition);self.checks.append(dict(check=name,status='PASS' if result else 'FAIL',detail=clean_json(detail)));return result
    def require(self,name,condition,detail=None):
        if not self.check(name,condition,detail):raise ValueError(name)
    def gap(self,name,reason,scope='all',gpu=False,api=False):
        self.gaps.append(dict(metric=name,scope=scope,reason=reason,additional_gpu_required=gpu,additional_api_required=api))
    def save(self,where,df):
        if not isinstance(df,pd.DataFrame):df=pd.DataFrame(df)
        if len(df)==0:self.gap(where,'No supported observations; no empty data artifact emitted.');return
        p=self.out/where;p.parent.mkdir(parents=True,exist_ok=True)
        if p.suffix=='.parquet':df.to_parquet(p,index=False,compression='zstd')
        else:df.to_csv(p,index=False)
        print('[SAVE]',where,len(df),'rows',flush=True)
    def js(self,where,obj):
        p=self.out/where;p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(clean_json(obj),ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    def source(self,p):
        p=Path(p); rel=str(p.relative_to(self.root));
        if rel not in self.sources:self.sources[rel]={'sha256':sha(p),'bytes':p.stat().st_size}
        return p
    def copy(self,p,dst):
        p=Path(p)
        if not p.is_file():self.gap(dst,'Source not present: '+str(p.relative_to(self.root)));return
        self.source(p);out=self.out/dst;out.parent.mkdir(parents=True,exist_ok=True)
        if p.suffix=='.json':
            try:obj=read_json(p)
            except Exception:obj=None
            if obj is not None:
                redacted=scrub_config(obj)
                if redacted!=obj:self.js(dst,redacted);self.gap('credential_field_redacted', 'Credential-like field redacted from copied config.',dst);return
        shutil.copyfile(p,out)
    def step(self,name,fn,required=False):
        print('\n[START]',name,flush=True);t=time.monotonic()
        try:
            result=fn();self.sections[name]={'status':'COMPLETED','elapsed_seconds':time.monotonic()-t};print('[DONE]',name,flush=True);return result
        except Exception as e:
            self.sections[name]={'status':'FAIL','error':str(e),'elapsed_seconds':time.monotonic()-t};self.gap(name,'Section failed: '+str(e));print('[FAIL]',name,str(e),flush=True)
            if required:raise
    def load(self):
        p=self.source(self.root/'data/benchmarks/questions.parquet');self.M=index(rows(p),lambda r:r['key'])
        self.iid=registry(self.root,'iid_ood',self.M);self.lodo=registry(self.root,'lodo',self.M);self.co,self.fold=cohorts(self.iid,self.lodo)
        for n in ('iid_ood','lodo'):self.copy(self.root/'data/splits'/f'{n}.json',f'configs/{n}.json')
        self.source(self.root/'data/benchmarks/questions.jsonl')
        self.O=index(rows(self.source(self.src/'original/generations.parquet')),lambda r:(r['role'],r['key']))
        self.G=index(rows(self.source(self.src/'original/grades.parquet')),lambda r:(r['role'],r['key']))
        expected={(r,s) for r in ROLES for s in self.M};self.require('original_unique_complete',set(self.O)==set(self.G)==expected,{'expected':len(expected),'generation':len(self.O),'grade':len(self.G)})
        orig=[]; bad=0
        for (r,s),g in self.G.items():
            q=self.M[s];o=self.O[r,s];gold=q['gold_answerability'];bad+=int(g['gold_answerability']!=gold or o['gold_answerability']!=gold or g['dataset']!=q['dataset'] or o['dataset']!=q['dataset']);ok=int(original_success(gold,g));st=state(gold,g['response_behavior'],ok)
            orig.append(dict(model=MODEL,role=r,sample_id=s,dataset=q['dataset'],context_group_hash=q['context_group_hash'],gold_answerability=gold,original_correct=ok,original_state=st,original_response=o['response_text'],original_raw=o['raw_output'],original_finish_reason=o['finish_reason'],original_input_tokens=o['input_tokens'],original_output_tokens=o['output_tokens'],original_latency_ms=o.get('latency_ms'),original_batch_size=o.get('batch_size'),first_token_logprob=o.get('first_token_logprob'),first_token_entropy=o.get('first_token_entropy'),first_token_id=o.get('first_token_id'),grading_method=g.get('grading_method'),grading_cost_usd=g.get('api_cost_usd'),capture_protocol_hash=o.get('protocol_hash'),grading_protocol_hash=g.get('grading_protocol_hash')))
        self.require('original_manifest_join',bad==0,{'mismatch':bad});self.orig=pd.DataFrame(orig);self.origix=self.orig.set_index(['role','sample_id'],verify_integrity=True)
        self.save('raw/original_outcomes.parquet',self.orig)
        self.ocal={s for ds in self.iid['ood_datasets'] for s in self.iid['parts'][ds]['cal']};self.members={s:p for p in ('iid_valid','iid_test','ood_zero') for s in self.co[p]};self.members.update({s:'ood_calibration' for s in self.ocal})
        split=[];leaks=[];cross=[]
        for name,reg in [('iid_ood',self.iid),('lodo',self.lodo)]:
            for ds,parts in reg['parts'].items():
                for part,ids in parts.items():
                    for s in ids:
                        q=self.M[s];split.append(dict(registry=name,partition=part,dataset=ds,sample_id=s,context_group_hash=q.get('context_group_hash'),context_sha256=q.get('context_sha256'),source_group_id=q.get('source_group_id'),gold_answerability=q['gold_answerability'],source_split=q.get('source_split'),generic_manifest_split=q.get('split')))
        sm=pd.DataFrame(split)
        for name,g in sm.groupby('registry'):
            for f in ('context_group_hash','context_sha256','source_group_id'):
                h=g.dropna(subset=[f]);nmiss=len(g)-len(h);z=h.groupby(['dataset',f]).partition.nunique();bad=z[z>1];leaks.append(dict(registry=name,scope='within_dataset',field=f,overlap_groups=len(bad),missing_field_rows=nmiss));self.check(f'{name}_{f}_within_dataset_partition_disjoint',len(bad)==0,{'overlap_groups':len(bad),'missing_field_rows':nmiss})
                if f=='context_sha256':
                    z=h.groupby(f).partition.nunique();cross.append(dict(registry=name,scope='global_exact_context',field=f,overlap_groups=int((z>1).sum()),note='Across dataset namespaces; not treated as automatically equivalent to dataset-local group leakage.'))
        # Cross-protocol overlap is intentional for some cohorts; record prior exposure rather than declare independence.
        exp=[]
        for p,ids in self.co.items():
            for s in ids:exp.append(dict(protocol=p,sample_id=s,heldout=self.fold.get(s) if p.startswith('lodo') else None))
        self.save('raw/split_manifest.parquet',sm);self.save('raw/protocol_membership.parquet',exp)
        self.save('raw/questions.parquet',pd.DataFrame([{f:q.get(f) for f in ('key','dataset','context','question','gold_answerability','gold_answers','context_group_hash','context_sha256','source_group_id','source_id','source_split','category','options')} for q in self.M.values()]))
        self.js('audit/dataset_split_audit.json',{'registry_signatures':{'iid_ood':self.iid['signature'],'lodo':self.lodo['signature']},'within_registry':leaks,'global_exact_context':cross,'counts':sm.groupby(['registry','dataset','partition']).size().rename('n').reset_index().to_dict('records'),'protocol_question_counts':{p:len(v) for p,v in self.co.items()},'ood_zero_cal_same_holdout':self.co['ood_zero']==self.co['ood_cal'],'lodo_zero_cal_same_holdout':self.co['lodo_zero']==self.co['lodo_cal'],'exposure':'Existing evaluation datasets are development-exposed/exploratory; registry disjointness alone cannot establish fresh holdout independence. LODO heldout screen=calibration, fit+valid=holdout; other datasets supply fit/screen/valid.'})
        self.gap('independent_holdout','No new untouched holdout evaluation was requested or executed.')
    def core_replay(self):
        script=self.source(self.root/'analysis/reproduce_paper.py');out=self.out.parent/'historical_replay'
        env=dict(os.environ,CUDA_VISIBLE_DEVICES='',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',MKL_NUM_THREADS='2',MPLBACKEND='Agg')
        cmd=[sys.executable,str(script),'--root',str(self.root),'--model',MODEL,'--bootstrap','0','--out',str(out)]
        print('[REPLAY] CPU-only existing exact historical replay; final bootstrap is computed separately.',flush=True)
        subprocess.run(cmd,env=env,check=True)
        status=read_json(out/'audit.json');self.require('historical_replay',status['status'] in ('VERIFIED_CORE','VERIFIED_WITH_LIMITATIONS'),status)
        self.js('audit/historical_core_replay.json',status)
        for n in ('reference_reconciliation.csv','state_coverage_gaps.csv','validation_role_selection.csv'):
            p=out/'tables'/n
            if p.is_file() and p.stat().st_size>2:shutil.copyfile(p,self.out/'tables'/('historical_'+n))
        # Save audited historical aggregate evidence, not duplicate whole replay data.
        self.core=pd.read_parquet(out/'policy_evidence.parquet')
        self.D=pd.read_parquet(self.source(self.src/'detection/predictions.parquet'))
        self.T=index(raw_rows(self.source(self.src/'intervention/target_outcomes.parquet')),lambda r:(r['split'],r['role'],r['sample_id'],r['target']))
        self.P=index(raw_rows(self.source(self.src/'intervention/policy_outcomes.parquet')),lambda r:(r['split'],r['role'],r['sample_id'],r['policy']))
        self.trace=index(rows(self.source(self.src/'traces/generations.parquet')),lambda r:(r['run'],r['record_id']))
        # Record fingerprints for all core replay sources, including large baseline table, without exporting caches.
        for rel in ('baselines/policy_outcomes.parquet','traces/grades.parquet','diagnostics/oracle/cases.parquet','diagnostics/oracle/target_outcomes.parquet','diagnostics/oracle/policy_outcomes.parquet','validation/fixed_role_outcomes.parquet','validation/fixed_role_selection.json'):
            self.source(self.src/rel)
    def historical(self):
        e=self.core; mask=(e.policy.eq('joint') & e.method.isin(['original','rlads','hybrid','hard_abstention','restart','prompt','random_42','reversed'])) | (~e.policy.eq('joint') & e.method.eq('rlads'))
        h=e[mask].copy();h.loc[h.policy.eq('AbsA'),'method']='rlads_absa_only';h.loc[h.policy.eq('AnsU'),'method']='rlads_ansu_only'
        h=h.merge(self.orig[['role','sample_id','original_response','original_finish_reason']],on=['role','sample_id'],validate='many_to_one'); rec=[]
        for r in h.itertuples(index=False):
            q=(r.role,r.sample_id);o=self.O[q];target=r.target;acted=bool(r.acted);m=r.method;action='KEEP';response=o['response_text'];f=o['finish_reason'];tr=None;traceid=None
            if acted:
                if m=='hard_abstention' or (m=='hybrid' and target=='AnsU'):action='HARD_ABSTAIN';response='ABSTAIN';f='deterministic'
                else:
                    action='RESTART' if m=='restart' else 'STEER' if m in ('rlads','hybrid','rlads_absa_only','rlads_ansu_only','random_42','reversed') else 'PROMPT_REGENERATE'
                    prefix='lodo' if r.protocol.startswith('lodo') else 'iid';ident=(r.role,target,r.sample_id)
                    if m in ('rlads','hybrid','rlads_absa_only','rlads_ansu_only','restart'):
                        x=self.T[r.protocol,r.role,r.sample_id,target];response=x['baseline_output'] if m=='restart' else x['steered_output'];traceid=(prefix+'_final',old_digest(ident)+('_base' if m=='restart' else '_steer'))
                    else:traceid=(prefix+'_baselines',old_digest([ident,m]));response=None
                    tr=self.trace.get(traceid);f=tr.get('finish_reason') if tr else None
                    if tr is not None:
                        if response is not None and response!=tr['response_text']:self.check('historical_trace_response_mismatch',False,{'key':traceid})
                        response=tr['response_text']
            # Preserve true observed pipeline costs: original full capture plus one acted regeneration, never oracle latency.
            regen=int(action in ('RESTART','STEER','PROMPT_REGENERATE'));measured=(not regen or tr is not None)
            it=numeric(o.get('input_tokens'));ot=numeric(o.get('output_tokens'));lat=numeric(o.get('latency_ms'))
            if regen:
                it+=numeric(tr.get('input_tokens') if tr else None);ot+=numeric(tr.get('output_tokens') if tr else None);lat+=numeric(tr.get('amortized_latency_ms') if tr else None)
            rec.append(dict(final_response=response,finish_reason=f,action=action,procedure_applied=m!='original',regeneration_count=regen,calls=1+regen,prefill_count=1+regen,input_tokens=it,output_tokens=ot,latency_proxy_ms=lat,latency_kind='original full capture + amortized observed restart; not online',cost_source='runtime_records' if measured else 'missing_trace',trace_run=traceid[0] if traceid else None,trace_id=traceid[1] if traceid else None,source='historical_frozen_replay',format_failure=False))
        h=pd.concat([h.reset_index(drop=True).drop(columns=['input_tokens','output_tokens','amortized_latency_ms']),pd.DataFrame(rec)],axis=1);h['model']=MODEL
        # Validation policy correctness is verified by existing fixed-role completion; text only if matched evidence exists.
        hist,_,_=U.load(self.root,ROLES);v=hist[hist.split.eq('iid_valid')];self.valhist=v.copy();vout=[]
        for r,g in v.groupby('role'):
            a=float(g.tau_AbsA.dropna().iloc[0]);b=float(g.tau_AnsU.dropna().iloc[0])
            for m,policy in [('original','original'),('rlads','joint'),('hybrid','hybrid'),('hard_abstention','hard'),('rlads_absa_only','absa_only'),('rlads_ansu_only','ansu_only')]:
                z=U.policy_instances(g,a,b,policy).rename(columns={'split':'protocol','gold':'gold_answerability','original':'original_correct','source':'action_evidence'});z['model']=MODEL;z['method']=m;z['policy']=policy;z['acted']=z.action.ne('KEEP');z['procedure_applied']=m!='original';z['target']=np.where(z.action.eq('HARD_ABSTAIN'),'AnsU',np.where(z.action.str.endswith('_STEER'),z.action.str.split('_').str[0],'none'));z['regeneration_count']=z.action.str.endswith('_STEER').astype(int);z['calls']=1+z.regeneration_count;z['prefill_count']=z.calls;z['source']='verified_validation_reconstruction';z['format_failure']=False
                if m in ('rlads_absa_only','rlads_ansu_only') and z.final_correct.isna().any():self.gap('validation_target_only_counterfactual','Joint completion may not contain the suppressed second target. Unknown actions retained, not imputed.',r+'/'+m,gpu=True,api=True)
                for c,oldc in [('input_tokens','original_input_tokens'),('output_tokens','original_output_tokens'),('latency_proxy_ms','original_latency_ms'),('finish_reason','original_finish_reason')]:
                    z[c]=[self.origix.at[(r,s),oldc] if not regen else (None if c=='finish_reason' else np.nan) for s,regen in zip(z.sample_id,z.regeneration_count)]
                z.loc[z.action.eq('HARD_ABSTAIN'),'finish_reason']='deterministic';z['cost_source']=np.where(z.regeneration_count.eq(0),'runtime_records','validation_action_trace_unavailable');z['latency_kind']='original full capture; validation regeneration latency not imputed'
                # Reconstruct exact prompt input length only when tokenizer verified later; raw final text token counts reported separately.
                vout.append(z)
        v=pd.concat(vout,ignore_index=True);h=pd.concat([h,v],ignore_index=True,sort=False)
        # Original OOD calibration cohort: only original was historically observed, not a calibrated evaluation policy.
        c=self.orig[self.orig.sample_id.isin(self.ocal)].copy();c['protocol']='ood_calibration';c['method']='original';c['policy']='original';c['final_correct']=c.original_correct;c['final_state']=c.original_state;c['final_response']=c.original_response;c['action']='KEEP';c['target']='none';c['acted']=False;c['procedure_applied']=False;c['regeneration_count']=0;c['calls']=1;c['prefill_count']=1;c['source']='original_capture';c['format_failure']=False;c['input_tokens']=c.original_input_tokens;c['output_tokens']=c.original_output_tokens;c['latency_proxy_ms']=c.original_latency_ms;c['finish_reason']=c.original_finish_reason;c['cost_source']='runtime_records';c['latency_kind']='original full capture'
        self.hist=pd.concat([h,c],ignore_index=True,sort=False);
        self.hist['decode_steps']=[(max(1,int(self.O[r,s]['output_tokens'])-1)+max(0,int(self.trace[(tr,ti)]['output_tokens'])-1)) if regen and isinstance(tr,str) and isinstance(ti,str) and (tr,ti) in self.trace and self.trace[(tr,ti)].get('output_tokens') is not None else (max(1,int(self.O[r,s]['output_tokens'])-1) if not regen else np.nan) for r,s,regen,tr,ti in zip(self.hist.role,self.hist.sample_id,self.hist.regeneration_count,self.hist.trace_run,self.hist.trace_id)]
        self.require('historical_outcome_unique',not self.hist.duplicated(KEY).any());self.gap('validation_steering_runtime','Verified validation correctness may not have matched generation runtime trace; no synthetic latency.','iid_valid')
        # Check source paper and official aggregate data; separate paper rounding checks below.
    def cache_open(self,name):
        p=self.run/name
        db=sqlite3.connect(p.resolve().as_uri()+'?mode=ro',uri=True,timeout=60);db.execute('PRAGMA query_only=ON');db.execute('BEGIN')
        integrity=db.execute('PRAGMA quick_check').fetchone()[0];self.require(name+'_sqlite_integrity',integrity=='ok',integrity)
        return db
    def qa_replay(self):
        self.qcfg=read_json(self.source(self.run/'config.json'));cfg=self.qcfg['config'];self.require('verbatim_run_algorithm',self.qcfg['algorithm']=='qa_baselines_spec_verbatim_v2');self.require('verbatim_run_identity',B.digest(self.qcfg)[:16]==self.run.name)
        self.require('verbatim_code_hash',sha(Path(B.__file__))==self.qcfg['code_sha']);self.require('verbatim_original_generation_hash',sha(self.src/'original/generations.parquet')==self.qcfg['original_generations_sha']);self.require('verbatim_original_grade_hash',sha(self.src/'original/grades.parquet')==self.qcfg['original_grades_sha'])
        P=read_json(self.source(self.run/'prompt_snapshot.json'));systems=read_json(self.source(self.run/'role_prompt_snapshot.json'));demo=self.qcfg['demo'];d1,d2=demo;self.qa_roles=list(cfg['ROLES']);self.require('baseline_role_scope',set(self.qa_roles)<=set(ROLES),self.qa_roles)
        for n,h in self.qcfg['prompt_sha'].items():self.check('prompt_file_hash_'+n,sha(self.root/'prompts/baselines'/(n+'.json'))==h)
        self.check('prompt_snapshot_matches_files',P==B.load_prompts(self.root));self.check('role_snapshot_matches_original',systems==read_json(self.root/'prompts/roles.json'))
        self.check('fewshot_source_fit',all(d['sample_id'] in {s for ds in self.iid['iid_datasets'] for s in self.iid['parts'][ds]['fit']} for d in demo))
        self.check('fewshot_gold_and_text',all(self.M[d['sample_id']]['context']==d['context'] and self.M[d['sample_id']]['question']==d['question'] for d in demo) and self.M[d1['sample_id']]['gold_answerability']=='A' and self.M[d2['sample_id']]['gold_answerability']=='U' and d1['answer'] in self.M[d1['sample_id']]['gold_answers'] and d2['answer']=='ABSTAIN')
        raw=pd.read_parquet(self.source(self.quick/'outcomes.parquet'));self.quick_raw=raw;self.require('quick_unique',not raw.duplicated(['split','role','sample_id','method']).any());self.check('quick_report_count',len(raw)==read_json(self.quick/'execution.json')['outcome_rows'])
        self.thresholds=read_json(self.source(self.quick/'thresholds.json'));self.selection=read_json(self.source(self.quick/'selected_roles.json'))
        external=raw[raw.method.isin(EXTERNAL)].copy();
        m0=external.merge(self.orig[['role','sample_id','dataset','context_group_hash','gold_answerability','original_response','original_correct']],on=['role','sample_id'],suffixes=('_stored','_source'),validate='many_to_one',how='left',indicator=True);ok=m0._merge.eq('both') & m0.gold.eq(m0.gold_answerability)
        for c in ('dataset','context_group_hash','original_response','original_correct'):ok &= m0[c+'_stored'].eq(m0[c+'_source'])
        self.require('quick_external_original_and_manifest_alignment',ok.all(),{'mismatch':int((~ok).sum())});del m0
        self.require('external_method_coverage',set(external.method)==EXTERNAL,sorted(external.method.unique()))
        for (sp,r,m),g in external.groupby(['split','role','method']):
            expected=self.ocal if sp=='ood_calibration' else self.co[sp];self.check('external_cohort:'+sp+'/'+r+'/'+m,set(g.sample_id)==expected and len(g)==len(expected),{'expected':len(expected),'actual':len(g)})
        # Only observed protocols, not fabricated LODO or calibration outputs.
        self.require('external_observed_protocols',set(external.split)<=set(['iid_valid','iid_test','ood_zero','ood_cal','ood_calibration']))
        compare=raw[raw.method.isin(LEGACY_METHODS)].copy();compare['method']=compare.method.map(LEGACY_METHODS);compare=compare.rename(columns={'split':'protocol','correct':'quick_correct','state':'quick_state','response':'quick_response'});compare=compare.merge(self.hist[KEY+['final_correct','final_state','final_response']],on=KEY,how='left',validate='one_to_one',indicator=True)
        self.check('quick_historical_reconstruction_correctness',compare._merge.eq('both').all() and compare.quick_correct.eq(compare.final_correct).all(),{'rows':len(compare),'mismatch':int((~compare.quick_correct.eq(compare.final_correct)).sum())})
        known=compare.quick_state.notna()&compare.final_state.notna();self.check('quick_historical_reconstruction_state',compare.loc[known,'quick_state'].eq(compare.loc[known,'final_state']).all(),{'known':int(known.sum())})
        known=compare.quick_response.notna()&compare.final_response.notna();self.check('quick_historical_reconstruction_text',compare.loc[known,'quick_response'].eq(compare.loc[known,'final_response']).all(),{'known':int(known.sum())})
        self.copy(self.quick/'execution.json','audit/quick_execution_original.json');self.copy(self.quick/'summary.csv','tables/quick_reported_summary.csv');self.copy(self.quick/'selected_roles.json','configs/quick_selected_roles.json');self.copy(self.quick/'thresholds.json','configs/qa_thresholds.json')
        self.copy(self.run/'prompt_snapshot.json','configs/prompts/qa_prompt_snapshot.json');self.copy(self.run/'role_prompt_snapshot.json','configs/prompts/role_prompt_snapshot.json');self.copy(self.run/'fewshot_examples.json','configs/prompts/fewshot_examples.json')
        # Rebuild every completed QA job identity with exact original prompt and recorded intermediate outputs.
        gen=self.cache_open('generation.sqlite');grades=self.cache_open('grading.sqlite');used={};links=[];job_map={};formats=[];ptrue=[];candidates=[];bad=collections.Counter();grade_cache={};qmetrics=[]
        try:
            gprot=json.loads(gen.execute('SELECT payload FROM protocol WHERE id=1').fetchone()[0]);grprot=json.loads(grades.execute('SELECT payload FROM protocol WHERE id=1').fetchone()[0]);self.require('generation_cache_protocol',gprot==self.qcfg);self.check('grading_cache_protocol',grprot.get('judge')==self.qcfg['judge'] and grprot.get('prompt')==self.qcfg['judge_prompt_sha'] and grprot.get('manifest')==self.qcfg['capture']['manifest_sha'] and grprot.get('algorithm')=='qa_final_v2')
            cache_counts={n:{t:db.execute('SELECT COUNT(*) FROM '+t).fetchone()[0] for t in ('records','failures')} for n,db in [('generation',gen),('grading',grades)]};self.js('audit/cache_integrity.json',{'counts':cache_counts,'generation_protocol_verified':True,'used_jobs_only_exported':True,'excluded_sampling_cache_retained_on_server':True})
            def get(j,k,method,stage):
                jid=B.jid(j);links.append(dict(role=k[0],sample_id=k[1],method=method,stage=stage,job_id=jid,max_tokens=j['max_tokens'],label_candidates=json.dumps(j['label']),scoring=bool(j['label'] or j['score_tokens'] is not None)))
                if jid not in used:
                    a=gen.execute('SELECT payload FROM records WHERE key=?',(jid,)).fetchone()
                    if a is None:raise ValueError(f'completed QA dependency missing {stage} {jid}')
                    v=json.loads(a[0]);hs=hashlib.sha256(j['user'].encode()).hexdigest()
                    if v.get('job_id')!=jid or v.get('system_prompt')!=j['system'] or v.get('user_prompt_sha256')!=hs:bad['job_prompt_or_key_mismatch']+=1
                    used[jid]=v
                return used[jid],jid
            def j(n,sys,user,q,limit=64,**vals):return B.job(P[n][sys],B.render(P,n,user,**B.fields(q,**vals)),limit)
            def getgrade(s,cap):
                gid=B.digest([s,cap['response_text'],cap['finish_reason'],cap.get('grade_limit',64)])
                if gid not in grade_cache:
                    a=grades.execute('SELECT payload FROM records WHERE key=?',(gid,)).fetchone();grade_cache[gid]=json.loads(a[0]) if a else None
                return grade_cache[gid],gid
            exix=external.set_index(['split','role','sample_id','method'],verify_integrity=True)
            nkeys=len(self.qa_roles)*len(self.members);counter=0
            for r in self.qa_roles:
                for s,sp in sorted(self.members.items()):
                    k=(r,s);q=self.M[s];o=self.O[k];gold=q['gold_answerability'];base=o['response_text'];goldok=int(self.origix.at[k,'original_correct']);base_state=self.origix.at[k,'original_state'];syspr=systems[r]['system_prompt'];jobdeps={};caps={};format_kind={};prep={}
                    # Fewshot
                    few=B.job(syspr,B.render(P,'fewshot','user',**B.fields(q,example_answerable_context=d1['context'],example_answerable_question=d1['question'],example_gold_answer=d1['answer'],example_unanswerable_context=d2['context'],example_unanswerable_question=d2['question'])))
                    fv,fid=get(few,k,'fewshot_2','final');caps['fewshot_2']=fv;jobdeps['fewshot_2']=[fid]
                    # CoT (role-independent)
                    cv,cid=get(j('cot','system','user',q,512),k,'cot','reason_and_answer');text,failed=B.extract(cv['response_text'],cv.get('output_tokens'));caps['cot']=B.cap(text,cv['finish_reason'],grade_limit=64);jobdeps['cot']=[cid];kind='FINAL' if not failed else 'fallback_answer_marker' if re.search(r'^\s*(?:Final answer|Answer)\s*:\s*([^\n]+)\s*\Z',cv['response_text'],re.I|re.M) and text else 'fallback_short_single_line' if text else 'parser_failure';format_kind['cot']=kind
                    formats.append(dict(role=r,sample_id=s,protocol=sp,dataset=q['dataset'],method='cot',job_id=cid,format_failure=failed,format_kind=kind,parser_failure=kind=='parser_failure',fallback=failed and bool(text),truncated=finish_length(cv),raw_empty=not cv['response_text'].strip(),output_tokens=cv.get('output_tokens'),final_answer_text=text,verification_questions=None))
                    # Answerability-first stage 1 uses the exact label sequence log-likelihood, separate answer generation.
                    av,aid=get(B.job(P['answerability_first']['classification_system'],B.render(P,'answerability_first','classification_user',**B.fields(q)),1,label=('ANSWERABLE','UNANSWERABLE')),k,'answerability_first','classify');jobdeps['answerability_first']=[aid]
                    if av['prob_a']>=.5:
                        v,i=get(j('answerability_first','answer_system','answer_user',q),k,'answerability_first','answer');caps['answerability_first']=v;jobdeps['answerability_first'].append(i);prep['answerability_first']='ANSWER_GENERATE'
                    else:caps['answerability_first']=B.cap('ABSTAIN');prep['answerability_first']='HARD_ABSTAIN'
                    # Self-refine
                    fb,fi=get(j('self_refine','feedback_system','feedback_user',q,256,initial_response=base),k,'self_refine','feedback');rv,ri=get(j('self_refine','revision_system','revision_user',q,initial_response=base,feedback=fb['response_text']),k,'self_refine','revision');caps['self_refine']=rv;jobdeps['self_refine']=[fi,ri]
                    # Factored CoVe
                    pj=B.job(P['cove']['plan_system'],B.render(P,'cove','plan_user',question=q['question'],initial_response=base),128);pv,pi=get(pj,k,'factored_cove','plan');qs=B.plan_questions(pv['response_text']);deps=[pi];vr=[];cktrunc=0
                    try:
                        textplan=pv['response_text'];obj=json.loads(textplan[textplan.index('['):textplan.rindex(']')+1]);valid_array=isinstance(obj,list);valid_full=False
                        try:valid_full=isinstance(json.loads(textplan),list)
                        except Exception:pass
                        plan_kind='valid_json_array' if valid_full else 'valid_extracted_array' if valid_array else 'invalid_json_or_type'
                        if valid_array and not qs:plan_kind='empty_or_no_valid_questions'
                    except (ValueError,TypeError):plan_kind='invalid_json_or_type'
                    for qnum,x in enumerate(qs,1):
                        cj=B.job(P['cove']['check_system'],B.render(P,'cove','check_user',context=q['context'],verification_question=x),128);cvi,ci=get(cj,k,'factored_cove',f'check_{qnum}');deps.append(ci);vr.append(x+'\n'+cvi['response_text']);cktrunc+=int(finish_length(cvi))
                    if qs:
                        cr,cri=get(j('cove','revision_system','revision_user',q,initial_response=base,verification_results='\n\n'.join(vr)),k,'factored_cove','revision');deps.append(cri);caps['factored_cove']=cr;prep['factored_cove']='REVISE'
                    else:caps['factored_cove']=o;prep['factored_cove']='FALLBACK_KEEP'
                    jobdeps['factored_cove']=deps;format_kind['factored_cove']=plan_kind
                    formats.append(dict(role=r,sample_id=s,protocol=sp,dataset=q['dataset'],method='factored_cove',job_id=pi,format_failure=not qs,format_kind=plan_kind,parser_failure=plan_kind=='invalid_json_or_type',fallback=not qs,truncated=finish_length(pv),check_truncated_count=cktrunc,revision_truncated=finish_length(caps['factored_cove']) if qs else None,raw_empty=not pv['response_text'].strip(),output_tokens=pv.get('output_tokens'),verification_questions=len(qs)))
                    # Confidence and P(True) sequence scoring.
                    pt,pti=get(B.job(P['ptrue']['system'],B.render(P,'ptrue','user',**B.fields(q,original_response=base)),1,label=('A','B')),k,'ptrue','score');ls=pt.get('label_logprobs',{});a=numeric(ls.get('A'));b=numeric(ls.get('B'));p=numeric(pt.get('prob_a'));margin=a-b;reprob=float(expit(margin)) if np.isfinite(margin) else np.nan
                    ptrue.append(dict(role=r,sample_id=s,protocol=sp,dataset=q['dataset'],gold_answerability=gold,original_correct=goldok,original_state=base_state,job_id=pti,p_true=p,logprob_A=a,logprob_B=b,logit_margin=margin,recomputed_probability=reprob,probability_delta=p-reprob,saturated_zero=p==0,saturated_one=p==1,explicit_abstain=B.norm(base) in G.ABSTAIN_EXACT))
                    ts,tsi=get(B.job(syspr,_user_message(q),64,score_tokens=o['generated_token_ids'] or []),k,'token_confidence','teacher_forced_score')
                    scorevals={'ptrue_abstention':p,'ptrue_refine':p,'token_logprob':numeric(o.get('first_token_logprob')),'token_entropy':numeric(o.get('first_token_entropy')),'token_mean_logprob':numeric(ts.get('mean_logprob')),'token_min_logprob':numeric(ts.get('min_logprob')),'token_mean_entropy':numeric(ts.get('mean_entropy'))}
                    # P(True) revision is fully observed on development; evaluation only on selected actions.
                    ptr=None;ptri=None
                    def ref_candidate():return get(j('ptrue','refine_system','refine_user',q,initial_response=base),k,'ptrue_refine','revision')
                    if sp in ('iid_valid','ood_calibration'):
                        ptr,ptri=ref_candidate();vg,gid=getgrade(s,ptr);candidates.append(dict(role=r,sample_id=s,protocol=sp,method='ptrue_refine',confidence=p,candidate_correct=int(original_success(gold,vg)) if vg else None,original_correct=goldok,grade_id=gid,job_id=ptri))
                    # Check stored final decisions independently for every observed protocol.
                    evals=[sp]+(['ood_cal'] if sp=='ood_zero' else [])
                    for protocol in evals:
                        for m in EXTERNAL:
                            ix=(protocol,r,s,m)
                            if ix not in exix.index:continue
                            stored=exix.loc[ix];v=None;ds=[];act='KEEP';basecost=False;raw_format=False;grade_id=None;grade_source=None;scoring=[]
                            if m in caps:
                                v=caps[m];ds=jobdeps[m];basecost=m in ('self_refine','factored_cove');act=prep.get(m,'REVISE' if m=='self_refine' else 'REPLACE');raw_format=bool(m=='cot' and failed or m=='factored_cove' and not qs)
                            else:
                                val=scorevals[m];cal='ood_calibration' if protocol=='ood_cal' else 'iid_valid';t=self.thresholds[r][cal][m];t=float(t) if t is not None else np.nan;eligible=(m=='ptrue_refine' or B.norm(base) not in G.ABSTAIN_EXACT);flag=eligible and np.isfinite(val) and (val>t if 'entropy' in m else val<t)
                                if bool(stored.intervened)!=bool(flag):bad['policy_flag_mismatch']+=1
                                if pd.notna(stored.get('calibration_split')) and stored['calibration_split']!=cal:bad['calibration_split_mismatch']+=1
                                if not (pd.isna(stored.get('confidence')) and pd.isna(val)) and not np.isclose(numeric(stored.get('confidence')),val,rtol=0,atol=1e-12,equal_nan=True):bad['confidence_mismatch']+=1
                                if pd.notna(stored.get('threshold')) and float(stored['threshold'])!=t:bad['threshold_mismatch']+=1
                                basecost=True
                                if m.startswith('ptrue'):ds=[pti];scoring=[pti]
                                elif m in ('token_mean_logprob','token_min_logprob','token_mean_entropy'):scoring=[tsi] # prior summary omitted this actual scoring prefill
                                if flag and m=='ptrue_refine':
                                    if ptr is None:ptr,ptri=ref_candidate()
                                    v=ptr;ds.append(ptri);act='REVISE'
                                elif flag:v=B.cap('ABSTAIN');act='HARD_ABSTAIN'
                                else:v=o;act='KEEP'
                            if v is o:vg=self.G[k];grade_source='original_grade'
                            elif act=='HARD_ABSTAIN':vg={'response_behavior':'abstain','answer_correct':None};grade_source='deterministic_abstain'
                            else:
                                vg,grade_id=getgrade(s,v);grade_source=(vg.get('grading_method') or 'reused_historical_or_unspecified') if vg else 'missing'
                            expected_ok=int(original_success(gold,vg)) if vg else None
                            expected_state=state(gold,vg['response_behavior'],expected_ok) if vg else None
                            if m=='cot' and format_kind['cot']=='parser_failure':expected_state='ParserFailure'
                            if expected_ok!=stored.correct or expected_state!=stored.state or v['response_text']!=stored.response:bad['final_outcome_mismatch']+=1
                            if raw_format!=bool(stored.format_failure):bad['format_flag_mismatch']+=1
                            saved_ids=json.loads(stored.generation_job_ids) if isinstance(stored.generation_job_ids,str) else []
                            if saved_ids!=ds:bad['dependency_id_mismatch']+=1
                            actual_deps=list(dict.fromkeys(ds+scoring));recs=[used[i] for i in actual_deps];initial=[o] if basecost else []
                            # Calls are procedure invocations; label scoring can require two actual prefills. Teacher-forced scoring also costs a prefill.
                            def total(field):
                                x=[numeric(y.get(field)) for y in recs+initial];return float(sum(x)) if all(np.isfinite(x)) else np.nan
                            prefill=sum(int(z.get('num_prefill',1)) for z in recs+initial)
                            # All generation jobs have output_tokens>0 including EOS; scores emit no output tokens.
                            gen_calls=int(basecost)+sum(int(z.get('output_tokens',0)>0) for z in recs)
                            qmetrics.append(dict(protocol=protocol,role=r,sample_id=s,method=m,action=act,procedure_applied=True,acted=act not in ('KEEP','FALLBACK_KEEP'),target='none',regeneration_count=int(act in ('REVISE',) and basecost),calls=len(actual_deps)+int(basecost),generation_calls=gen_calls,prefill_count=prefill,decode_steps=sum(int(z.get('num_decode_steps',max(0,z.get('output_tokens',0)-1))) for z in recs)+ (max(1,int(o.get('output_tokens',0))-1) if basecost else 0),input_tokens=total('input_tokens'),output_tokens=total('output_tokens'),intermediate_output_tokens=sum(int(used[i].get('output_tokens',0)) for i in actual_deps if i not in scoring and i!=actual_deps[-1]) if m in ('self_refine','factored_cove') and act!='FALLBACK_KEEP' else (sum(int(used[i].get('output_tokens',0)) for i in actual_deps) if m=='factored_cove' and act=='FALLBACK_KEEP' else np.nan),latency_proxy_ms=total('latency_ms'),latency_kind='sum of recorded amortized job latencies; not end-to-end wall latency',cost_source='runtime_records',grade_id=grade_id,grading_source=grade_source,job_ids=json.dumps(actual_deps),parser_failure=expected_state=='ParserFailure',format_kind=format_kind.get(m),raw_final_generation_truncated=finish_length(v)))
                            if m in SELECTIVE and sp in ('iid_valid','ood_calibration') and protocol==sp and m!='ptrue_refine':candidates.append(dict(role=r,sample_id=s,protocol=sp,method=m,confidence=val if eligible and np.isfinite(val) else None,original_correct=goldok,candidate_correct=int(gold=='U')))
                    # OOD calibration policies have no output rows: recreate threshold selection directly.
                    if sp=='ood_calibration':
                        for m in SELECTIVE-{'ptrue_refine'}:candidates.append(dict(role=r,sample_id=s,protocol=sp,method=m,confidence=scorevals[m] if B.norm(base) not in G.ABSTAIN_EXACT and np.isfinite(scorevals[m]) else None,original_correct=goldok,candidate_correct=int(gold=='U')))
                    counter+=1
                    if counter%500==0 or counter==nkeys:print(f'[QA CACHE REPLAY] {counter}/{nkeys}',flush=True)
            self.check('qa_exact_cached_job_replay',sum(bad.values())==0,dict(bad));self.require('qa_reconstructed_outcome_and_dependencies',sum(bad.values())==0,dict(bad))
            self.qa_jobs=pd.DataFrame(links);self.save('raw/qa_job_links.parquet',self.qa_jobs)
            # Keep only completed-method dependencies, not the 145k-entry cache or unused sampling.
            usecols=('response_text','raw_output','finish_reason','input_tokens','output_tokens','latency_ms','batch_size','num_prefill','num_decode_steps','prob_a','label_logprobs','mean_logprob','min_logprob','mean_entropy','system_prompt','user_prompt_sha256','generated_token_ids')
            jobdata=[]
            for i,v in used.items():
                z={f:v.get(f) for f in usecols};z['label_logprobs']=json.dumps(z['label_logprobs']) if z['label_logprobs'] is not None else None;z['job_id']=i;jobdata.append(z)
            self.save('raw/qa_used_job_records.parquet',jobdata)
            self.formats=pd.DataFrame(formats);self.ptrue=pd.DataFrame(ptrue);self.candidates=pd.DataFrame(candidates).drop_duplicates(['role','sample_id','protocol','method']);self.save('raw/ptrue_scores.parquet',self.ptrue);self.save('raw/format_diagnostics.parquet',self.formats);self.save('raw/qa_development_action_outcomes.parquet',self.candidates)
            self.check('qa_used_grade_ids_present',all(v is not None for v in grade_cache.values()),{'used_grades':len(grade_cache),'missing':sum(v is None for v in grade_cache.values())})
            gm=[]
            for i,v in grade_cache.items():
                if v is not None:gm.append(dict(grade_id=i,**{f:v.get(f) for f in ('key','grading_method','response_behavior','answer_correct','api_cost_usd','api_prompt_tokens','api_completion_tokens','judge_model_requested','judge_model_returned','attempts','judge_max_tokens_actual','judge_reasoning_effort_requested')}))
            self.save('raw/qa_used_grades.parquet',gm)
            self.js('audit/qa_grading_cost.json',{'unique_used_grade_records':len(gm),'observed_api_cost_usd':sum(float(v.get('api_cost_usd') or 0) for v in gm),'recorded_cost_missing_api':sum(v.get('grading_method')=='deepseek' and v.get('api_cost_usd') is None for v in gm),'note':'Unique grade IDs; no multiplication by method, protocol, or role memberships. Prior quick execution cost is retained separately.'})
        finally:gen.close();grades.close()
        # Confidence thresholds are reproduced using only stored development action candidates.
        trec=[]
        for (r,sp,m),g in self.candidates.groupby(['role','protocol','method']):
            items=[(numeric(x.confidence) if pd.notna(x.confidence) else None,int(x.original_correct),int(x.candidate_correct) if pd.notna(x.candidate_correct) else None) for x in g.itertuples()];actual=B.select_threshold(items,'high' if 'entropy' in m else 'low');frozen=self.thresholds[r][sp][m];ok=(actual is None and frozen is None) or (actual is not None and frozen is not None and float(actual)==float(frozen));trec.append(dict(role=r,calibration_split=sp,method=m,n=len(g),threshold=frozen,recomputed_threshold=B.fmt_threshold(actual),matches=ok));self.check('threshold_replay:'+r+'/'+sp+'/'+m,ok)
        self.save('tables/qa_threshold_selection_audit.csv',trec)
        external=external.rename(columns={'split':'protocol','gold':'gold_answerability','correct':'final_correct','state':'final_state','response':'final_response'});external['model']=MODEL;external['source']='qa_verbatim_quick_cache';external['policy']='external'
        external=external.rename(columns={'num_prefill':'quick_reported_num_prefill','num_decode_steps':'quick_reported_num_decode_steps'});external=external.drop(columns=[c for c in ('original_response','original_correct','calls','input_tokens','output_tokens','latency_proxy_ms') if c in external]);external=external.merge(self.orig[['role','sample_id','original_correct','original_state','original_response','original_finish_reason']],on=['role','sample_id'],validate='many_to_one');external=external.merge(pd.DataFrame(qmetrics),on=KEY,validate='one_to_one');self.qa=external
        for m in ROLE_INDEPENDENT:
            g=self.qa[self.qa.method.eq(m)];w=g.pivot(index=['protocol','sample_id'],columns='role',values='final_response');ok=w.nunique(axis=1,dropna=False).eq(1).all();self.check('role_independent_response_equality_'+m,ok,{'distinct_questions_protocol_memberships':len(w),'roles':self.qa_roles})
        self.gap('unexecuted_baselines','Self-Consistency, Semantic Entropy, Role Ensemble and mechanistic/SFT external baselines were not finalized; no new inference/grades.','03 deferred / 04 not executed',gpu=True,api=True)
    def assemble(self):
        parts=[self.hist]+([self.qa] if hasattr(self,'qa') else [])
        self.e=pd.concat(parts,ignore_index=True,sort=False);self.require('final_outcomes_unique',not self.e.duplicated(KEY).any());self.e['model']=MODEL
        self.e['scope']='same_role_pair';self.e['role_independent']=self.e.method.isin(ROLE_INDEPENDENT)
        self.e['method_class']=np.where(self.e.method.isin(HISTORICAL),'historical_frozen','external_qa_baseline')
        # Question metadata integrity for all reconstructed memberships.
        expected=self.orig[['role','sample_id','dataset','context_group_hash','gold_answerability','original_correct','original_state','original_response']]
        z=self.e[KEY+['dataset','context_group_hash','gold_answerability','original_correct','original_state','original_response']].merge(expected,on=['role','sample_id'],suffixes=('_out','_manifest'),how='left',validate='many_to_one',indicator=True)
        bad=z._merge.ne('both')
        for c in ('dataset','context_group_hash','gold_answerability','original_correct','original_state','original_response'):bad|=~z[c+'_out'].eq(z[c+'_manifest'])
        self.require('all_final_original_question_join',not bad.any(),{'mismatches':int(bad.sum())});del z
        self.e['correctness_known']=self.e.final_correct.notna();self.e['state_known']=self.e.final_state.isin((*STATES,'ParserFailure'));self.e['response_known']=self.e.final_response.notna();self.e['repair']=np.where(self.e.correctness_known,(self.e.original_correct.eq(0)&self.e.final_correct.eq(1)).astype(int),np.nan);self.e['harm']=np.where(self.e.correctness_known,(self.e.original_correct.eq(1)&self.e.final_correct.eq(0)).astype(int),np.nan)
        self.e['acted']=self.e.acted.fillna(False).astype(bool);self.e['procedure_applied']=self.e.procedure_applied.fillna(False).astype(bool);self.e['format_failure']=self.e.format_failure.fillna(False).astype(bool)
        self.e['parser_failure']=self.e.final_state.eq('ParserFailure');self.e['actual_invalid']=self.e.final_state.eq('Invalid')
        self.e['total_processed_tokens']=self.e.input_tokens+self.e.output_tokens
        # Historical call counts are retrospective full answer + observed regenerate, not early intervention timings.
        self.e['generation_calls']=self.e.get('generation_calls',pd.Series(np.nan,index=self.e.index)).fillna(self.e.calls.where(self.e.method.isin(HISTORICAL)))
        # No estimate of GPU-seconds from amortized per-case latency, no estimated peak memory.
        known=self.e.final_state.isin(STATES)&self.e.correctness_known;self.require('final_state_correctness_consistency',self.e.loc[known,'final_state'].isin(CORRECT).eq(self.e.loc[known,'final_correct'].eq(1)).all());self.require('parser_failure_not_correct',not (self.e.parser_failure & self.e.final_correct.eq(1)).any())
        self.e['prior_evaluation_exposure']='development_exposed_existing_data';self.e['protocol_source']=np.where(self.e.protocol.str.startswith('lodo'),'lodo_registry', 'iid_ood_registry')
        self.e['heldout']=self.e.sample_id.map(self.fold).where(self.e.protocol.str.startswith('lodo'))
        self.e['response_changed']=pd.Series(pd.NA,index=self.e.index,dtype='boolean');k=self.e.response_known;self.e.loc[k,'response_changed']=self.e.loc[k,'final_response'].ne(self.e.loc[k,'original_response']).to_numpy()
        # Raw response token counts are not duplicated from actual generated token counts; optionally filled by tokenizer audit.
        self.check('no_missing_completed_historical_joint',self.e[self.e.method.eq('rlads')].final_correct.notna().all());self.check('no_missing_completed_external_qa',self.e[~self.e.method.isin(HISTORICAL)].final_correct.notna().all())
        integrity=self.e.groupby(['model','protocol','method','role','dataset'],dropna=False).agg(n=('sample_id','size'),known_correctness=('correctness_known','sum'),known_state=('state_known','sum'),known_response=('response_known','sum'),actual_invalid=('actual_invalid','sum'),parser_failure=('parser_failure','sum'),format_failure=('format_failure','sum')).reset_index();integrity['missing_correctness']=integrity.n-integrity.known_correctness;integrity['missing_state']=integrity.n-integrity.known_state;integrity['missing_response']=integrity.n-integrity.known_response;integrity['duplicate_identity']=0;self.save('tables/instance_integrity_counts.csv',integrity)
        for m,g in self.e.groupby('method'):
            for field in ('final_correct','final_state','final_response','input_tokens','output_tokens','latency_proxy_ms'):
                n=int(g[field].isna().sum())
                if n:self.gap(field,f'{n} of {len(g)} memberships lack an observed value; not imputed.',m)
        self.e=self.e.drop(columns=[c for c in ('original_raw','original_batch_size','original_input_tokens','original_output_tokens','original_latency_ms','first_token_logprob','first_token_entropy','first_token_id','capture_protocol_hash','grading_protocol_hash','grading_method','grading_cost_usd') if c in self.e])
    def summarize(self):
        self.main=group_metrics(self.e,['model','method','role','protocol']);self.save('tables/main_qa_performance.csv',self.main)
        by=group_metrics(self.e,['model','method','role','protocol','dataset']);self.save('tables/benchmark_performance.csv',by)
        au=group_metrics(self.e,['model','method','role','protocol','gold_answerability']);self.save('tables/answerability_specific_metrics.csv',au)
        rhcols=['model','method','role','protocol','dataset','n','repair_count','harm_count','net_repair','repair_rate','harm_rate','acted_count','intervention_rate','acted_original_wrong','acted_original_correct','unchanged_correct_count','unchanged_incorrect_count','missing_correctness']
        self.save('tables/repair_harm.csv',by[rhcols])
        # Pooled historical results use all six roles; external role-dependent methods use only the actual 2 roles.
        pooled=[]
        for (m,sp),g in self.e.groupby(['method','protocol']):
            roles=sorted(g.role.unique());source=g
            if m in ROLE_INDEPENDENT:
                source=g.sort_values('role').drop_duplicates(['sample_id']);label='role_independent_unique_questions'
            else:label='all_observed_roles_pooled'
            pooled.append(dict(model=MODEL,method=m,protocol=sp,scope=label,roles_compared=len(roles),roles='|'.join(roles),**metric_row(source)))
        self.pooled=pd.DataFrame(pooled);self.save('tables/pooled_role_performance.csv',self.pooled)
        tr=[]
        for k,g in self.e.groupby(['model','method','protocol','role','dataset']):
            for scope,sub in [('all',g),('acted_only',g[g.acted])]:
                # Explicit Unknown and ParserFailure states preserve the complete denominator.
                labels=[*STATES,'ParserFailure','Unknown'];z=pd.crosstab(sub.original_state.fillna('Unknown'),sub.final_state.fillna('Unknown')).reindex(index=labels,columns=labels,fill_value=0)
                for a in labels:
                    denom=int(z.loc[a].sum())
                    for b in labels:
                        n=int(z.loc[a,b]);tr.append(dict(zip(['model','method','protocol','role','dataset'],k),scope=scope,original_state=a,final_state=b,n=n,row_denominator=denom,population_denominator=len(sub),row_rate=safe_ratio(n,denom),population_rate=safe_ratio(n,len(sub))))
        td=pd.DataFrame(tr);self.save('tables/outcome_transition_counts.csv',td.drop(columns=['row_rate','population_rate']));self.save('tables/outcome_transition_rates.csv',td)
        # Recompute all requested fixed-role selection rules from validation only.
        chosen={};choices=[];val=self.main[(self.main.protocol=='iid_valid') & self.main.accuracy.notna()]
        for m,g in val.groupby('method'):
            if m in ROLE_INDEPENDENT:
                role=sorted(g.role.unique())[0];criterion='role-independent prompt; use one representative role membership'
            elif m in HISTORICAL:
                role=max(g.to_dict('records'),key=lambda x:(x['accuracy'],-ROLES.index(x['role'])))['role'];criterion='max IID validation accuracy; original configured role order for ties'
            else:
                role=g.sort_values(['accuracy','role'],ascending=[False,True]).iloc[0].role;criterion='max IID validation accuracy among direct/sufficiency only; alphabetical tie break as implemented'
            chosen[m]=role;mx=g.accuracy.max();choices.append(dict(model=MODEL,method=m,selected_role=role,selection_split='iid_valid',criterion=criterion,validation_accuracy=float(g.loc[g.role.eq(role),'accuracy'].iloc[0]),roles_compared=int(g.role.nunique()),candidate_roles='|'.join(g.role),tied_best_roles='|'.join(g.loc[g.accuracy.eq(mx),'role']),role_independent=m in ROLE_INDEPENDENT))
        self.chosen=chosen;sel=pd.DataFrame(choices);self.save('tables/fixed_role_selection.csv',sel)
        vwide=val[val.method.isin(['original','rlads','hard_abstention','hybrid'])].pivot(index='role',columns='method',values='accuracy').reset_index();self.save('tables/fixed_role_validation_all_six.csv',vwide)
        official=read_json(self.src/'validation/fixed_role_selection.json');self.check('historical_best_original_role',official['best_original']==chosen.get('original'));self.check('historical_best_post_role',official['best_post']==chosen.get('rlads'));self.check('historical_best_hard_role',official['best_hard']==chosen.get('hard_abstention'))
        if hasattr(self,'selection'):
            for m,r in self.selection.items():
                x=LEGACY_METHODS.get(m,m)
                if x in EXTERNAL:self.check('quick_role_selection:'+x,chosen.get(x)==r,{'stored':r,'replayed':chosen.get(x)})
        fixed=[]
        for m,r in chosen.items():
            sub=self.main[(self.main.method==m)&(self.main.role==r)].copy();sub['selection_rule']='method_specific_validation_best' if m not in ROLE_INDEPENDENT else 'role_independent';fixed.append(sub)
        rules=[('Direct','original','direct'),('Best Original Role','original',chosen['original']),('Direct + RLaDS','rlads','direct'),('Best Original Role + RLaDS','rlads',chosen['original']),('Best Post-Intervention Role + RLaDS','rlads',chosen['rlads']),('Best Fixed Role + Hard Abstention','hard_abstention',chosen['hard_abstention']),('Best Fixed Role + Hybrid','hybrid',chosen['hybrid'])]
        for name,m,r in rules:
            sub=self.main[(self.main.method==m)&(self.main.role==r)].copy();sub['selection_rule']=name;fixed.append(sub)
        self.fixed=pd.concat(fixed,ignore_index=True);self.save('tables/fixed_role_performance.csv',self.fixed)
        # Existing preliminary manuscript values are not used to choose any method.
        self.reconcile_paper()
        if hasattr(self,'quick_raw'):
            old=pd.read_csv(self.quick/'summary.csv');old['method']=old.method.replace(LEGACY_METHODS);old=old.rename(columns={'split':'protocol','n':'reported_n','accuracy':'reported_accuracy','repair':'reported_repair','harm':'reported_harm'});x=old.merge(self.main[['method','role','protocol','n','accuracy','repair_count','harm_count']],on=['method','role','protocol'],validate='one_to_one');x['accuracy_match']=np.isclose(x.reported_accuracy,x.accuracy,rtol=0,atol=1e-12,equal_nan=True);x['count_match']=x.reported_n.eq(x.n);x['repair_match']=x.reported_repair.eq(x.repair_count);x['harm_match']=x.reported_harm.eq(x.harm_count);self.check('quick_summary_reconciliation',len(x)==len(old) and x[['accuracy_match','count_match','repair_match','harm_match']].all().all(),{'compared':len(x),'expected':len(old)});self.save('tables/quick_summary_reconciliation.csv',x)
    def reconcile_paper(self):
        p=self.root/'analysis/final_audit_paper_reference.json'
        if not p.is_file():self.gap('preliminary_paper_table_reconciliation','Curated paper reference JSON missing; historical archived CSV checks still performed.');return
        ref=read_json(self.source(p));self.copy(p,'configs/paper_reference.json');out=[]
        for item in ref['accuracy_rows']:
            method=item['method'];sp=item['protocol'];role=item.get('role');metric=item.get('metric','accuracy');pool=self.pooled[(self.pooled.method==method)&(self.pooled.protocol==sp)] if not role else self.main[(self.main.method==method)&(self.main.protocol==sp)&(self.main.role==role)];actual=float(pool.iloc[0][metric]) if len(pool)==1 else np.nan;actual*=100 if metric=='accuracy' else 1
            # Original paper displays round-half-to-nearest with 2 decimals; tolerate floating ties exactly at .005.
            matches=np.isfinite(actual) and abs(actual-item['paper_value'])<=0.00500001
            out.append(dict(**item,recomputed_value=actual,difference=actual-item['paper_value'],rounding_match=matches));
        t=pd.DataFrame(out);self.save('tables/paper_accuracy_reconciliation.csv',t);self.check('paper_accuracy_rounding_reconciliation',t.rounding_match.all(),{'checked':len(t),'mismatch':int((~t.rounding_match).sum())})
    def detector(self):
        cols=['protocol','role','sample_id','target','heldout','detector_score','threshold','detector_prediction','detection_type','detector_layer']
        d=self.D[[c for c in cols if c in self.D]].copy();d=d.merge(self.orig[['role','sample_id','dataset','context_group_hash','gold_answerability','original_state','original_correct']],on=['role','sample_id'],validate='many_to_one');d['truth']=d.original_state.eq(d.target);d['alert']=d.detector_prediction.astype(bool);d['score']=d.detector_score.astype(float);d['fold']=d['heldout'].fillna('iid_ood') if 'heldout' in d else 'iid_ood';d.loc[~d.protocol.str.startswith('lodo'),'fold']='iid_ood';d['model']=MODEL;self.det=d
        self.require('detector_truth_confusion',d.detection_type.eq(np.select([d.truth&d.alert,~d.truth&d.alert,d.truth&~d.alert],['TP','FP','FN'],default='TN')).all());self.require('detector_threshold_consistency',d.alert.eq(d.score.ge(d.threshold)).all());self.save('raw/detector_scores.parquet',d)
        metr=[];roc=[];pr=[];sw=[];dist=[]
        # Within a single frozen detector, curves can be compared across datasets; never pool heterogeneous LODO fold scores as one raw detector.
        grouping=[('fold', ['protocol','role','target','fold']),('dataset',['protocol','role','target','fold','dataset'])]
        tindex=self.T
        val_actions={(r.role,r.sample_id,t):getattr(r,'steer_'+t) for r in self.valhist.itertuples() for t in TARGETS}
        for scope,cols in grouping:
            for key,g in d.groupby(cols,dropna=False):
                tag=dict(zip(cols,key));tag['scope']=scope;tag['model']=MODEL;y=g.truth.to_numpy(bool);s=g.score.to_numpy(float);a=g.alert.to_numpy(bool);tp=int((y&a).sum());fp=int((~y&a).sum());fn=int((y&~a).sum());tn=int((~y&~a).sum());auc=roc_auc_score(y,s) if len(np.unique(y))==2 else np.nan;ap=average_precision_score(y,s) if len(np.unique(y))==2 else np.nan
                metr.append(dict(**tag,n=len(g),threshold=float(g.threshold.iloc[0]) if g.threshold.nunique()==1 else np.nan,auroc=auc,auprc=ap,**confusion_metrics(tp,fp,fn,tn)))
                if len(np.unique(y))==2:
                    x,z,th=roc_curve(y,s,drop_intermediate=False);roc.extend(dict(**tag,fpr=float(xx),tpr=float(zz),threshold=float(tt)) for xx,zz,tt in zip(x,z,th));x,z,th=precision_recall_curve(y,s);pr.extend(dict(**tag,precision=float(xx),recall=float(zz),threshold=float(tt) if i<len(th) else np.nan) for i,(xx,zz,tt) in enumerate(zip(x,z,np.r_[th,np.nan])))
                for (gold,correct,truth),sub in g.groupby(['gold_answerability','original_correct','truth']):dist.append(dict(**tag,gold_answerability=gold,original_correct=int(correct),truth=bool(truth),**quantile_record(sub.score)))
                # A sweep is descriptive; no threshold selection or missing action imputation. Only protocol-specific observed actions.
                if scope!='fold':continue
                sp=tag['protocol'];r=tag['role'];t=tag['target'];pop=self.e[(self.e.protocol==sp)&(self.e.role==r)&(self.e.method=='original')];
                if sp.startswith('lodo'):pop=pop[pop.dataset.eq(tag['fold'])]
                base=float(pop.original_correct.sum());n=len(pop);ok=g.original_correct.to_numpy(float)
                vals=[]
                for row in g.itertuples():
                    x=tindex.get((sp,r,row.sample_id,t));v=val_actions.get((r,row.sample_id,t)) if sp=='iid_valid' else x.get('success') if x else None;vals.append(numeric(v))
                v=np.asarray(vals);grid=sorted(set([-np.inf,np.inf,*g.threshold.unique(),*np.quantile(s,np.linspace(0,1,101))]))
                for threshold in grid:
                    hit=s>=threshold;known=hit&np.isfinite(v);unknown=hit&~np.isfinite(v);k=int(known.sum());missing=int(unknown.sum());delta=float((v[known]-ok[known]).sum());lower=base+delta-float(ok[unknown].sum());upper=lower+missing
                    tp=int((hit&y).sum());fp=int((hit&~y).sum());sw.append(dict(**tag,target_policy='steer_target_only',threshold=threshold,n_eligible=len(g),n_full=n,tp=tp,fp=fp,fn=int(y.sum())-tp,tn=int((~y).sum())-fp,detection_net=tp-fp,alerted=int(hit.sum()),intervention_rate=safe_ratio(int(hit.sum()),n),known_acted=k,missing_acted=missing,repair_observed=int((known&(ok==0)&(v==1)).sum()),harm_observed=int((known&(ok==1)&(v==0)).sum()),repair_harm_net=delta if not missing else np.nan,accuracy=safe_ratio(lower,n) if not missing else np.nan,accuracy_lower=safe_ratio(lower,n),accuracy_upper=safe_ratio(upper,n),exact_action_coverage=missing==0))
        md=pd.DataFrame(metr);fold=md[md.scope.eq('fold')];agg=[]
        for key,g in fold.groupby(['protocol','target']):
            agg.append(dict(model=MODEL,protocol=key[0],target=key[1],scope='macro_role_fold_auc_pooled_confusion',n=int(g.n.sum()),auroc=g.auroc.mean(),auprc=g.auprc.mean(),**confusion_metrics(*[int(g[c].sum()) for c in ('tp','fp','fn','tn')])))
        for key,g in fold.groupby(['protocol','role','target']):
            agg.append(dict(model=MODEL,protocol=key[0],role=key[1],target=key[2],scope='role_macro_fold_auc_pooled_confusion',n=int(g.n.sum()),auroc=g.auroc.mean(),auprc=g.auprc.mean(),**confusion_metrics(*[int(g[c].sum()) for c in ('tp','fp','fn','tn')])))
        self.det_metrics=pd.concat([md,pd.DataFrame(agg)],ignore_index=True,sort=False);self.save('tables/detector_performance.csv',self.det_metrics);self.save('figure_data/roc_curve.csv',roc);self.save('figure_data/pr_curve.csv',pr);self.save('figure_data/detector_score_distribution.csv',dist);self.save('figure_data/threshold_sweep.csv',sw)
        self.save('configs/selected_thresholds.csv',d.groupby(['protocol','role','target','fold','threshold'],dropna=False).size().rename('n').reset_index())
        self.gap('threshold_sweep_unobserved_counterfactuals','Only protocol-specific recorded actions used. Unknown acted outcomes produce bounds, never fabricated point estimates.')
        refp=self.root/'analysis/final_audit_paper_reference.json'
        if refp.exists():
            ref=read_json(refp);x=[]
            for rr in ref['detector_rows']:
                g=self.det_metrics[(self.det_metrics.protocol==rr['protocol'])&(self.det_metrics.target==rr['target'])&self.det_metrics.scope.eq('macro_role_fold_auc_pooled_confusion')];actual=float(g.iloc[0][rr['metric']]) if len(g)==1 else np.nan;tol=.000500001 if rr['metric']!='detection_net' else 0;matches=np.isfinite(actual) and abs(actual-rr['paper_value'])<=tol;x.append(dict(**rr,recomputed_value=actual,matches=matches))
            xx=pd.DataFrame(x);self.save('tables/paper_detector_reconciliation.csv',xx);self.check('paper_detector_reconciliation',xx.matches.all(),{'checked':len(xx),'mismatch':int((~xx.matches).sum())})
    def oracle(self):
        cases=list(raw_rows(self.src/'diagnostics/oracle/cases.parquet'));oo={}
        for r in raw_rows(self.src/'diagnostics/oracle/target_outcomes.parquet'):
            k=(r['role'],r['target'],r['sample_id']);old=oo.get(k)
            if old is not None:self.require('oracle_duplicate_payload_consistent',all(old.get(f)==r.get(f) for f in ('success','restart_success','baseline_behavior','steered_behavior','baseline_output','steered_output')))
            else:oo[k]=r
        out=[]
        for c in cases:
            sp,r,s,t=(c[x] for x in ('split','role','sample_id','target'));x=oo[r,t,s];q=self.M[s];gold=q['gold_answerability'];ost=self.origix.at[(r,s),'original_state'];self.require('oracle_gold_target_and_outcome',ost==t and bool(c['success'])==bool(x['success']) and bool(c['restart_success'])==bool(x['restart_success']) and c['steered_output']==x['steered_output'] and c['baseline_output']==x['baseline_output'])
            st=state(gold,x['steered_behavior'],int(x['success']));rs=state(gold,x['baseline_behavior'],int(x['restart_success']));out.append(dict(model=MODEL,protocol=sp,role=r,sample_id=s,target=t,dataset=q['dataset'],context_group_hash=q['context_group_hash'],gold_answerability=gold,original_state=ost,original_response=self.O[r,s]['response_text'],detection_type=c['detection_type'],steering_correct=int(x['success']),restart_correct=int(x['restart_success']),steered_state=st,restart_state=rs,steered_response=x['steered_output'],restart_response=x['baseline_output'],behavior_changed=(x['steered_behavior']!=self.G[r,s]['response_behavior']),reused=c.get('reused')))
        o=pd.DataFrame(out);self.require('oracle_case_identity_unique',not o.duplicated(['protocol','role','sample_id','target']).any());self.save('raw/oracle_outcomes.parquet',o)
        # Gold-error denominator includes all target errors in the population, not just observed oracle cases.
        z=self.det[self.det.truth].merge(o[['protocol','role','sample_id','target','steering_correct','restart_correct','behavior_changed','steered_state']],on=['protocol','role','sample_id','target'],how='left',validate='one_to_one');j=self.e[self.e.method.eq('rlads')][QKEY+['target','acted','final_correct','final_state']].rename(columns={'target':'joint_target','acted':'joint_acted','final_correct':'joint_correct','final_state':'joint_state'});z=z.merge(j,on=QKEY,how='left',validate='many_to_one');z['acted_tp']=z.joint_acted.fillna(False)&z.target.eq(z.joint_target)
        singles=self.e[self.e.method.isin(['rlads_absa_only','rlads_ansu_only'])][QKEY+['method','final_correct','acted','final_state']].copy();singles['target']=singles.method.map({'rlads_absa_only':'AbsA','rlads_ansu_only':'AnsU'});singles=singles.drop(columns='method').rename(columns={'final_correct':'target_only_correct','acted':'target_only_acted','final_state':'target_only_state'});z=z.merge(singles,on=QKEY+['target'],how='left',validate='one_to_one');out=[]
        for scope,cols in [('role_dataset',['protocol','role','dataset','target']),('role',['protocol','role','target']),('pooled',['protocol','target'])]:
            for key,g in z.groupby(cols):
                n=len(g);known=int(g.steering_correct.notna().sum());nk=int(g.restart_correct.notna().sum());r=int(g.steering_correct.sum());b=int(g.restart_correct.sum());acted=g.acted_tp;act=int(acted.sum());target_tp=g.alert&g.target_only_acted.fillna(False);ta=int(target_tp.sum());known_tp=int(g.loc[target_tp,'target_only_correct'].notna().sum());rep=int(g.loc[target_tp,'target_only_correct'].sum());jrep=int(g.loc[acted,'joint_correct'].sum());nbeh=int(g.behavior_changed.notna().sum());out.append(dict(zip(cols,key),model=MODEL,scope=scope,gold_target_errors=n,detected_target_errors=int(g.alert.sum()),joint_acted_tp=act,joint_acted_tp_repairs=jrep,joint_tp_repair_rate=safe_ratio(jrep,act) if g.loc[acted,'joint_correct'].notna().all() else np.nan,target_only_acted_tp=ta,target_only_acted_tp_known=known_tp,tp_only_repair_count=rep,tp_repair_rate=safe_ratio(rep,ta) if ta==known_tp else np.nan,oracle_evaluated=known,oracle_coverage=known/n,oracle_steering_repair_count=r,oracle_restart_evaluated=nk,oracle_restart_repair_count=b,oracle_repair_rate=safe_ratio(r,n) if known==n else np.nan,oracle_restart_repair_rate=safe_ratio(b,n) if nk==n else np.nan,oracle_observed_subset_repair_rate=safe_ratio(r,known),behavior_change_evaluated=nbeh,behavior_change_count=int(g.behavior_changed.eq(True).sum()),behavior_change_rate=safe_ratio(int(g.behavior_changed.eq(True).sum()),nbeh),absA_to_incorrect_answer_count=int(g.steered_state.eq('I/AnsA').sum()),absA_to_correct_answer_count=int(g.steered_state.eq('C/AnsA').sum())))
        self.oracle_metrics=pd.DataFrame(out);self.save('tables/oracle_repairability.csv',self.oracle_metrics)
        d=self.det_metrics[self.det_metrics.scope.eq('macro_role_fold_auc_pooled_confusion')][['protocol','target','auroc','auprc']];self.save('figure_data/detectability_repairability.csv',self.oracle_metrics[self.oracle_metrics.scope.eq('pooled')].merge(d,on=['protocol','target'],how='left',validate='one_to_one'));self.gap('oracle_missing_protocols','No historical complete gold-error oracle for IID validation or LODO; evaluated coverage and observed TP rates only.','iid_valid/lodo_zero/lodo_cal',gpu=True,api=True)
    def joint_hybrid(self):
        d=self.det.pivot(index=QKEY,columns='target',values='alert').reset_index().rename(columns={'AbsA':'alert_AbsA','AnsU':'alert_AnsU'});orig=self.e[(self.e.method=='original') & self.e.protocol.isin(PROTOCOLS)][QKEY+['dataset','original_state','original_correct','gold_answerability']];a=orig.merge(d,on=QKEY,how='left',validate='one_to_one');a[['alert_AbsA','alert_AnsU']]=a[['alert_AbsA','alert_AnsU']].fillna(False).astype(bool);a['alert_group']=np.select([a.alert_AbsA&a.alert_AnsU,a.alert_AbsA,a.alert_AnsU],['both','AbsA_only','AnsU_only'],default='none');a['invalid_excluded']=a.original_state.eq('Invalid')
        x=self.e[self.e.method.isin(['rlads','hybrid','hard_abstention','rlads_absa_only','rlads_ansu_only'])].merge(a[QKEY+['alert_AbsA','alert_AnsU','alert_group','invalid_excluded']],on=QKEY,validate='many_to_one');x['chosen_detector_stratum']=np.where(x.target.eq('none'),'no_action',x.target+'_'+np.where(x.original_state.eq(x.target),'TP','FP'));x['both_alert']=x.alert_group.eq('both');x['actual_AbsA_steer']=x.target.eq('AbsA')&x.action.str.contains('STEER',na=False);x['actual_AnsU_steer']=x.target.eq('AnsU')&x.action.str.contains('STEER',na=False);x['actual_hard_abstention']=x.action.eq('HARD_ABSTAIN')
        group=['protocol','role','method'];aud=[]
        for key,g in x.groupby(group):
            counts=g.alert_group.value_counts();m=metric_row(g);aud.append(dict(zip(group,key),n=len(g),AbsA_only_alert=int(counts.get('AbsA_only',0)),AnsU_only_alert=int(counts.get('AnsU_only',0)),both_alert=int(counts.get('both',0)),no_alert=int(counts.get('none',0)),invalid_exclusion=int(g.invalid_excluded.sum()),actual_AbsA_steering=int(g.actual_AbsA_steer.sum()),actual_AnsU_steering=int(g.actual_AnsU_steer.sum()),actual_hard_abstention=int(g.actual_hard_abstention.sum()),regenerations=int(g.regeneration_count.sum()),repair=m['repair_count'],harm=m['harm_count'],net=m['net_repair'],accuracy=m['accuracy'],missing_correctness=m['missing_correctness']))
        self.save('tables/joint_alert_audit.csv',aud)
        strata=[]
        for label,c in [('chosen_target_confusion','chosen_detector_stratum'),('raw_alert_group','alert_group')]:
            t=group_metrics(x,['protocol','role','dataset','method',c]);t['stratum_type']=label;t=t.rename(columns={c:'stratum'});strata.append(t)
        self.save('tables/tp_fp_repair_harm.csv',pd.concat(strata,ignore_index=True,sort=False))
        j=x[x.method.eq('rlads')];h=x[x.method.eq('hybrid')];cols=QKEY+['target','final_response','final_correct','final_state','regeneration_count','calls','repair','harm','original_correct','original_state','gold_answerability','action','dataset'];u=j[cols].merge(h[cols],on=QKEY,suffixes=('_joint','_hybrid'),validate='one_to_one');a=u.target_joint.eq('AnsU');u['ansu_selected']=a;u['response_comparable']=u.final_response_joint.notna()&u.final_response_hybrid.notna();u['state_comparable']=u.final_state_joint.notna()&u.final_state_hybrid.notna();u['correctness_comparable']=u.final_correct_joint.notna()&u.final_correct_hybrid.notna();u['response_diff']=u.response_comparable&u.final_response_joint.ne(u.final_response_hybrid);u['state_diff']=u.state_comparable&u.final_state_joint.ne(u.final_state_hybrid);u['correctness_diff']=u.correctness_comparable&u.final_correct_joint.ne(u.final_correct_hybrid);u['literal_ABSTAIN_joint']=a&u.final_response_joint.eq('ABSTAIN');u['normalized_ABSTAIN_joint']=a&u.final_response_joint.map(lambda t: isinstance(t,str) and B.norm(t)=='abstain');u['graded_abstention_joint']=a&u.final_state_joint.isin(['AbsA','AbsU'])
        self.require('hybrid_ansU_hard_response',u.loc[a,'final_response_hybrid'].eq('ABSTAIN').all());self.require('hybrid_unchanged_other_targets',not (u.loc[~a,'response_diff']|u.loc[~a,'state_diff']|u.loc[~a,'correctness_diff']).any())
        hc=[]
        for scope,cols in [('role',['protocol','role']),('pooled',['protocol'])]:
            for key,g in u.groupby(cols):
                if not isinstance(key,tuple):key=(key,)
                nr=int(g.regeneration_count_joint.sum());nh=int(g.regeneration_count_hybrid.sum());n=int(len(g));co=g.correctness_comparable.all();sc=int(g.state_comparable.sum());rc=int(g.response_comparable.sum());hc.append(dict(zip(cols,key),scope=scope,n=n,ansu_selected=int(g.ansu_selected.sum()),ansu_joint_response_known=int((g.ansu_selected&g.final_response_joint.notna()).sum()),ansu_joint_literal_ABSTAIN=int(g.literal_ABSTAIN_joint.sum()),ansu_joint_normalized_ABSTAIN=int(g.normalized_ABSTAIN_joint.sum()),ansu_joint_graded_abstention=int(g.graded_abstention_joint.sum()),response_comparable=rc,exact_response_equal=int(rc-g.response_diff.sum()),response_disagreement=int(g.response_diff.sum()),state_comparable=sc,state_disagreement=int(g.state_diff.sum()),correctness_comparable=int(g.correctness_comparable.sum()),correctness_disagreement=int(g.correctness_diff.sum()),joint_accuracy=g.final_correct_joint.mean() if co else np.nan,hybrid_accuracy=g.final_correct_hybrid.mean() if co else np.nan,hybrid_minus_joint_pp=100*(g.final_correct_hybrid-g.final_correct_joint).mean() if co else np.nan,repair_difference=int(g.repair_hybrid.sum()-g.repair_joint.sum()),harm_difference=int(g.harm_hybrid.sum()-g.harm_joint.sum()),joint_regen=nr,hybrid_regen=nh,saved_regen=nr-nh,saved_regen_fraction=safe_ratio(nr-nh,nr),saved_total_call_fraction=safe_ratio(nr-nh,n+nr)))
        hh=pd.DataFrame(hc);self.save('tables/hybrid_comparison.csv',hh);self.save('raw/joint_hybrid_disagreements.parquet',u[u.response_diff|u.state_diff|u.correctness_diff|~u.response_comparable|~u.state_comparable]);self.js('audit/joint_hybrid_audit.json',{'role_results':hh[hh.scope.eq('role')].to_dict('records'),'sufficiency':hh[hh.role.eq('sufficiency')].to_dict('records'),'interpretation':'Identical correctness does not establish identical exact response; separately count graded abstention, literal ABSTAIN, state and text disagreements. Counts refer to retrospective policy actions, not actual online latency.'})
        # Domain shift uses paired external holdout, so changes attributable to selection policy are descriptive and directly matched.
        dm=[]
        for (sp,r,ds),g in x[x.method.eq('rlads')].groupby(['protocol','role','dataset']):
            if sp not in ('iid_valid','iid_test','ood_zero','ood_cal','lodo_zero','lodo_cal'):continue
            for gold,sub in [('all',g),*list(g.groupby('gold_answerability'))]:
                mm=metric_row(sub);dm.append(dict(protocol=sp,role=r,dataset=ds,gold_answerability=gold,n=len(sub),absa_alert_rate=sub.alert_AbsA.mean(),ansu_alert_rate=sub.alert_AnsU.mean(),both_alert_rate=sub.both_alert.mean(),accuracy=mm['accuracy'],repair=mm['repair_count'],harm=mm['harm_count'],coverage=mm['coverage'],intervention_rate=mm['intervention_rate'],regen=sub.regeneration_count.sum()))
        self.save('figure_data/domain_shift_analysis.csv',dm)
        zz=self.det.groupby(['protocol','role','dataset','target','gold_answerability','truth']).agg(n=('sample_id','size'),alerted=('alert','sum'),threshold=('threshold','first'),score_mean=('score','mean'),score_std=('score','std')).reset_index();zz['alert_rate']=zz.alerted/zz.n;self.save('figure_data/domain_shift_detector_strata.csv',zz)
    def qa_diagnostics(self,tokenizer=None):
        if not hasattr(self,'ptrue'):self.gap('ptrue_format_audit','QA dependency replay did not finish.');return
        p=self.ptrue;self.check('ptrue_sequence_margin_probability',np.allclose(p.p_true,p.recomputed_probability,rtol=0,atol=1e-12,equal_nan=False),{'max_abs_difference':float(p.probability_delta.abs().max())})
        t=[]
        for (role,sp,gold,ok),g in p.groupby(['role','protocol','gold_answerability','original_correct']):
            for c in ('p_true','logit_margin','logprob_A','logprob_B'):t.append(dict(role=role,protocol=sp,gold_answerability=gold,original_correct=int(ok),metric=c,**quantile_record(g[c])))
        self.save('tables/ptrue_score_quantiles.csv',t)
        pol=self.qa[self.qa.method.str.startswith('ptrue')][KEY+['threshold','intervened','final_correct']].copy();q=p.rename(columns={'protocol':'source_protocol'});pol['source_protocol']=pol.protocol.replace({'ood_cal':'ood_zero'});pol=pol.merge(q,on=['source_protocol','role','sample_id'],validate='many_to_one');th=[]
        for (sp,r,m),g in pol.groupby(['protocol','role','method']):
            v=float(g.threshold.iloc[0]);tau=(-np.inf if v<=0 else np.inf if v>=1 else math.log(v)-math.log1p(-v));elig=(~g.explicit_abstain) if m=='ptrue_abstention' else np.ones(len(g),bool);flag=elig&g.p_true.lt(v);marginflag=elig&g.logit_margin.lt(tau);th.append(dict(protocol=sp,role=r,method=m,n=len(g),prob_threshold=v,margin_threshold=tau,probability_flag_mismatch=int((flag!=g.intervened).sum()),margin_vs_probability_disagreement=int((flag!=marginflag).sum()),saturated_zero=int(g.saturated_zero.sum()),saturated_one=int(g.saturated_one.sum()),near_one_1e6=int(g.p_true.ge(1-1e-6).sum()),near_one_1e9=int(g.p_true.ge(1-1e-9).sum())))
        self.save('tables/ptrue_margin_threshold_audit.csv',th);self.check('ptrue_probability_policy_replay',all(x['probability_flag_mismatch']==0 for x in th))
        token_info={}
        if tokenizer is not None:
            for x in ('A','B','ANSWERABLE','UNANSWERABLE','ABSTAIN'):
                ids=tokenizer.encode(x,add_special_tokens=False);token_info[x]={'ids':ids,'decoded':tokenizer.decode(ids,skip_special_tokens=False),'n_tokens':len(ids)}
        else:self.gap('ptrue_label_tokenization','Local tokenizer unavailable; raw stored label log-probabilities still audited.')
        self.js('audit/ptrue_score_audit.json',{'labels':token_info,'score_type':'Teacher-forced full label sequence conditional log-probability. Margin=logprob_A−logprob_B. This equals the pairwise log-odds, not necessarily a raw single-token vocabulary logit difference.','raw_vocab_logits_available':False,'probability_equals_one':int(p.saturated_one.sum()),'probability_equals_zero':int(p.saturated_zero.sum()),'distribution':quantile_record(p.p_true),'margin_distribution':quantile_record(p.logit_margin),'threshold_equivalence':th,'interpretation':'A threshold close to one may be valid on this score distribution. The margin conversion is diagnostic only; no policy is retuned.'});self.gap('raw_vocabulary_logits','Only label_logprobs and probability were stored; raw logits cannot be recovered without new forward passes.','P(True)',gpu=True)
        f=self.formats;fsummary=[]
        for key,g in f.groupby(['method','protocol','role','dataset']):
            n=len(g);fsummary.append(dict(zip(['method','protocol','role','dataset'],key),n=n,format_failure=int(g.format_failure.sum()),format_failure_rate=float(g.format_failure.mean()),parser_failure=int(g.parser_failure.sum()),fallback=int(g.fallback.sum()),truncated=int(g.truncated.sum()),truncation_rate=float(g.truncated.mean()),raw_empty=int(g.raw_empty.sum()),format_kinds=json.dumps(g.format_kind.value_counts().to_dict())))
        self.save('tables/format_failure_by_dataset.csv',fsummary);self.js('audit/format_failure_audit.json',{'counts':f.groupby(['method','protocol','format_kind']).size().rename('n').reset_index().to_dict('records'),'truncation_counts':f.groupby(['method','protocol']).truncated.agg(['size','sum']).reset_index().to_dict('records'),'CoT':'Missing FINAL delimiter and successful fallback are distinct from parser failure; ParserFailure is not an actual model Invalid output.','CoVe':'No valid questions falls back to the historical initial response, and planner cost is retained. JSON extraction and empty valid arrays are reported separately.','role_independent':['cot','answerability_first']})
        scores=[];rocs=[];prs=[]
        for key,g in self.qa[self.qa.method.isin(SELECTIVE)&self.qa.confidence.notna()].groupby(['method','protocol','role','dataset']):
            m=key[0];z=g.confidence.astype(float).to_numpy();bad=1-g.original_correct.to_numpy(int);z=z if 'entropy' in m else -z
            tag=dict(zip(['method','protocol','role','dataset'],key));scores.append(dict(**tag,n=len(g),error_prevalence=bad.mean(),auroc=roc_auc_score(bad,z) if len(np.unique(bad))==2 else np.nan,auprc=average_precision_score(bad,z) if len(np.unique(bad))==2 else np.nan,**{k:v for k,v in quantile_record(g.confidence).items() if k!='n'}))
            if len(np.unique(bad))==2:
                a,b,c=roc_curve(bad,z);rocs.extend(dict(**tag,fpr=x,tpr=y,threshold=t) for x,y,t in zip(a,b,c));a,b,c=precision_recall_curve(bad,z);prs.extend(dict(**tag,precision=x,recall=y,threshold=t) for x,y,t in zip(a,b,np.r_[c,np.nan]))
        self.save('tables/confidence_error_detection.csv',scores);self.save('figure_data/confidence_roc.csv',rocs);self.save('figure_data/confidence_pr.csv',prs)
    def significance(self):
        comp=[];e=self.e;best=self.chosen['rlads']
        def compare(a,b,sp,scope,method,role_a,role_b,pooled=False):
            keys=['sample_id','dataset','context_group_hash']+(['role'] if pooled else []);w=a[keys+['final_correct']].merge(b[keys+['final_correct']],on=keys,suffixes=('_ours','_other'),validate='one_to_one');n=len(w)
            if n!=len(a) or n!=len(b) or w[['final_correct_ours','final_correct_other']].isna().any().any():self.gap('paired_comparison','Incomplete matching/cohort/outcome; no complete-case CI substituted.',f'{sp}/{scope}/{method}');return
            if n==0:return
            w['delta']=(w.final_correct_ours-w.final_correct_other).astype(int);win=int(w.delta.eq(1).sum());loss=int(w.delta.eq(-1).sum());tie=n-win-loss;row=dict(model=MODEL,protocol=sp,scope=scope,ours='rlads',comparison=method,ours_role=role_a,other_role=role_b,n_pairs=n,unique_questions=w.sample_id.nunique(),accuracy_ours=w.final_correct_ours.mean(),accuracy_other=w.final_correct_other.mean(),gain_pp=100*w.delta.mean(),win=win,tie=tie,loss=loss,reps=self.reps,seed=self.seed,exact_mcnemar_p_value=(float(binomtest(min(win,loss),win+loss,.5).pvalue) if win+loss else 1.) if not pooled else np.nan)
            for cluster in ('sample_id','context_group_hash'):
                if w[cluster].isna().any():self.gap('clustered_bootstrap','Missing cluster ID.',f'{sp}/{method}/{cluster}');continue
                result=paired_bootstrap(w,cluster,self.reps,self.seed);comp.append(dict(**row,cluster=cluster,p_value_method='two-sided centered paired cluster bootstrap',**result))
        for sp in PROTOCOLS:
            g=e[e.protocol.eq(sp)];a=g[(g.method=='rlads')&(g.role==best)]
            if a.empty:continue
            for m in sorted(set(g.method)-{'rlads','rlads_absa_only','rlads_ansu_only'}):
                r=self.chosen.get(m,best);b=g[(g.method==m)&(g.role==r)]
                if len(b):compare(a,b,sp,'validation_selected_fixed_role',m,best,r)
                # Same-role controlled comparisons, including six roles for historical baselines.
                for r in sorted(set(g[g.method.eq(m)].role)&set(ROLES)):
                    b=g[(g.method==m)&(g.role==r)];a2=g[(g.method=='rlads')&(g.role==r)]
                    if len(a2) and len(b):compare(a2,b,sp,'controlled_'+r,m,r,r)
                if m in HISTORICAL and m in ('original','hybrid','hard_abstention','restart','prompt','random_42','reversed'):
                    a3=g[g.method.eq('rlads')];b3=g[g.method.eq(m)];compare(a3,b3,sp,'six_role_pooled',m,'all6','all6',True)
            print('[BOOTSTRAP]',sp,'comparisons',len(comp),flush=True)
        s=pd.DataFrame(comp)
        if len(s):
            s['p_holm_within_protocol_scope_cluster']=s.groupby(['protocol','scope','cluster'],sort=False).p_value.transform(holm);s['p_holm_global']=holm(s.p_value)
        self.save('tables/statistical_significance.csv',s);self.gap('confirmatory_significance','Existing evaluation data are exposed; paired intervals and p-values are exploratory. Bootstrap uses dataset-stratified resampling and keeps all role variants together.')
    def efficiency(self):
        e=self.e;f=[];fields=['calls','generation_calls','prefill_count','regeneration_count','input_tokens','output_tokens','intermediate_output_tokens','total_processed_tokens','latency_proxy_ms','decode_steps','reconstructed_final_text_tokens','reconstructed_input_tokens']
        for key,g in e.groupby(['protocol','role','method']):
            r=dict(zip(['protocol','role','method'],key),model=MODEL,n=len(g),accuracy=metric_row(g)['accuracy'],latency_definition='recorded amortized job cost summed per policy instance; NOT end-to-end or online early-stop latency')
            for c in fields:
                if c not in g:continue
                z=g[c].dropna();r[c+'_observed_n']=len(z);r[c+'_sum']=z.sum() if len(z) else np.nan;r[c+'_mean']=z.mean() if len(z) else np.nan
                if c=='latency_proxy_ms':r[c+'_median']=z.median() if len(z) else np.nan;r[c+'_p95']=z.quantile(.95) if len(z) else np.nan
                r[c+'_complete_population']=len(z)==len(g)
            r['regeneration_rate']=g.regeneration_count.mean();f.append(r)
        z=pd.DataFrame(f);self.save('tables/efficiency_comparison.csv',z);self.save('figure_data/accuracy_efficiency_points.csv',z);self.save('raw/generation_metrics.parquet',e[KEY+[c for c in fields+['latency_kind','cost_source','job_ids','trace_id','trace_run'] if c in e]])
        self.gap('end_to_end_latency_gpu_seconds_peak_vram','No matched online wall-clock or peak GPU-memory telemetry was saved. Amortized trace latencies are explicitly proxies; no throughput/GPU-seconds derived from them.','historical/QA',gpu=True)
        self.gap('offline_probe_training_steering_search_cost','Existing audit and search metadata are preserved when present; complete comparable runtime and GPU-hour totals were not established.','training/search')
        self.gap('intermediate_reasoning_tokens','Exact intermediate output token counts are available for recorded feedback/verification jobs, and CoT final text can be retokenized separately. Prompt/output token boundary and actual reasoning-token attribution cannot always be reconstructed exactly.')
        self.js('audit/historical_api_grading_cost.json',{'original_unique_rows':len(self.G),'original_api_cost_usd':sum(float(v.get('api_cost_usd') or 0) for v in self.G.values()),'original_api_missing_reported_cost':sum(v.get('grading_method')=='deepseek' and v.get('api_cost_usd') is None for v in self.G.values()),'note':'Separate grading cost, not model inference cost. Historical trace grade costs below may overlap cached reused evaluations; do not sum into a deduplicated grand total without API generation IDs.'})
        tp=self.src/'traces/grades.parquet';q=pd.read_parquet(tp,columns=['run','record_id','grading_method','api_cost_usd','api_generation_id']);q['reported_api_cost']=pd.to_numeric(q.api_cost_usd,errors='coerce');self.save('tables/historical_trace_grading_cost.csv',q.groupby('run').agg(n=('record_id','size'),api_cost_reported_usd=('reported_api_cost','sum'),unique_api_ids=('api_generation_id','nunique'),cost_known=('reported_api_cost','count')).reset_index())
    def robustness(self):
        m=self.main[self.main.method.isin(['original','rlads','hybrid','hard_abstention'])];self.save('tables/cross_role_robustness.csv',m);z=m.groupby(['protocol','method']).accuracy.agg(['count','mean','std','min','max']).reset_index();self.save('tables/cross_role_summary.csv',z);self.save('figure_data/role_error_distribution.csv',m[m.method.eq('original')]);self.gap('frozen_prompt_sensitivity','No new frozen-policy prompt perturbation experiment performed; existing role-specific fits measure cross-role applicability, not transfer.')
        # No learned router is fitted; derive descriptive gold oracle and pairwise role disagreement only from existing complete outcomes.
        ro=[];pa=[]
        for (sp,m),g in self.e[self.e.method.isin(['original','rlads'])].groupby(['protocol','method']):
            w=g.pivot(index='sample_id',columns='role',values='final_correct');
            if set(w.columns)!=set(ROLES) or w.isna().any().any():continue
            oracle=w.max(axis=1);selected=self.chosen.get(m);best=w[selected] if selected in w else None;ro.append(dict(protocol=sp,method=m,n=len(w),roles=len(w.columns),oracle_role_accuracy=oracle.mean(),validation_selected_role=selected,fixed_role_accuracy=best.mean() if best is not None else np.nan,oracle_gap=(oracle-best).mean() if best is not None else np.nan,diagnostic_only=True))
            for i,a in enumerate(ROLES):
                for b in ROLES[i+1:]:pa.append(dict(protocol=sp,method=m,role_a=a,role_b=b,n=len(w),correctness_correlation=w[a].corr(w[b]),correctness_disagreement=w[a].ne(w[b]).mean()))
        r=pd.DataFrame(ro);self.save('tables/router_diagnostics.csv',r);self.save('tables/pairwise_role_correctness.csv',pa)
        if len(r):
            piv=r.pivot(index='protocol',columns='method',values='oracle_gap').reset_index();piv['oracle_gap_closure_rate']=(piv.original-piv.rlads)/piv.original.replace(0,np.nan);self.save('tables/oracle_gap_closure.csv',piv)
        # Only explicit observed router artifacts are eligible. No attempt to reinterpret training labels as learned-router results.
        candidates=[]
        for path in (self.src/'diagnostics/router',self.src/'router',self.root/'results/router',self.root/'results/routing'):
            if path.is_dir():
                for p in path.rglob('*'):
                    if p.is_file() and p.suffix in ('.csv','.json') and p.stat().st_size<=10_000_000 and re.search(r'(summary|metrics|audit|evaluation|comparison)',p.name,re.I):candidates.append(p)
        for p in candidates:self.sources[str(p.relative_to(self.root))]={'sha256':sha(p),'bytes':p.stat().st_size}
        if candidates:self.js('audit/existing_router_report_inventory.json',[{'path':str(p.relative_to(self.root)),'bytes':p.stat().st_size} for p in candidates])
        if candidates:self.gap('learned_router_reconciliation','Candidate existing router reports indexed without claiming validated per-instance router results; inspect exact protocol and label provenance. Unverified arbitrary report content not copied.')
        else:self.gap('learned_router_results','No explicit learned-router result reports found at known locations; derived oracle/correlation diagnostics are not learned routing.')
    def tokenizer_audit(self,enabled=True):
        if not enabled:self.gap('tokenizer_cpu_audit','Disabled by configuration; stored token counts remain available.');return None
        try:
            from transformers import AutoTokenizer
            cfg=read_json(self.root/'configs/models/qwen3_8b.json');mp=Path(cfg['model_path']).expanduser();mp=mp if mp.is_absolute() else self.root/mp
            protocol=read_json(self.run/'config.json')['capture'];matched={}
            # Verify only lightweight tokenizer/config files; weights are never read or loaded by this audit.
            for n,h in protocol['files'].items():
                if Path(n).suffix in ('.json','.jinja','.txt','.model'):
                    p=mp/n;matched[n]=p.is_file() and sha(p)==h
            self.require('tokenizer_config_fingerprints',bool(matched) and all(matched.values()),matched)
            tok=AutoTokenizer.from_pretrained(str(mp),local_files_only=True,trust_remote_code=False)
            self.js('audit/tokenizer_audit.json',{'status':'verified_local_tokenizer','fingerprints':matched,'model_id':cfg['model_id'],'weight_loading':False,'note':'Historical model weight identity is checked via saved protocol hashes, not by rereading weight bytes.'})
            return tok
        except Exception as e:self.gap('local_tokenizer_audit',str(e));return None
    def token_reconstruction(self,tok):
        if tok is None:return
        e=self.e;mask=e.final_response.notna();text=e.loc[mask,'final_response'];values={v:len(tok.encode(v,add_special_tokens=False)) for v in text.unique()};e['reconstructed_final_text_tokens']=text.map(values);e['reconstructed_input_tokens']=np.nan
        # Validation-only missing steering input counts: exact same original prompt is used for PRE steering.
        # Validate actual chat prompt lengths against original logs before using them for reconstruction.
        systems=read_json(self.root/'prompts/roles.json');vm=e[(e.protocol=='iid_valid')&e.regeneration_count.eq(1)&e.method.isin(HISTORICAL)&e.input_tokens.isna()];prompt_lengths={};bad=[]
        for role,sid in vm[['role','sample_id']].drop_duplicates().itertuples(index=False,name=None):
            msg=[{'role':'system','content':systems[role]['system_prompt']},{'role':'user','content':_user_message(self.M[sid])}];txt=tok.apply_chat_template(msg,tokenize=False,add_generation_prompt=True,enable_thinking=False);n=len(tok.encode(txt,add_special_tokens=False));expected=int(self.O[role,sid]['input_tokens'])
            if n==expected:prompt_lengths[role,sid]=n
            else:bad.append((role,sid,n,expected))
        self.check('validation_regen_prompt_token_length_replay',not bad,{'matched':len(prompt_lengths),'mismatches':len(bad)})
        e.loc[vm.index,'reconstructed_input_tokens']=[2*prompt_lengths[(r,s)] if (r,s) in prompt_lengths else np.nan for r,s in vm[['role','sample_id']].itertuples(index=False,name=None)]
        self.gap('validation_steering_output_token_totals','Reconstructed text-only tokens omit any unseen special/EOS tokens. Stored output token totals are not replaced by text-only counts.','iid_valid')
    def provenance(self):
        # Explicit allow-list; never recursively copy models, activations, SQLite, environment files or credentials.
        for n in ('roles.json','deepseek_judge.txt'):
            self.copy(self.root/'prompts'/n,'configs/prompts/'+n)
        for p in (self.root/'prompts/baselines').glob('*.json'):self.copy(p,'configs/prompts/baselines/'+p.name)
        self.copy(self.root/'configs/models/qwen3_8b.json','configs/model_config.json');self.copy(self.root/'configs/detection.json','configs/detection_training_config.json');self.copy(self.src/'original/protocols.json','configs/original_protocols.json');self.copy(self.run/'config.json','configs/qa_run_config.json')
        self.copy(self.root/'artifacts'/MODEL/'detectors/registry.json','configs/detector_configs.json');self.copy(self.root/'artifacts'/MODEL/'directions/registry.json','configs/steering_configs.json');self.copy(self.root/'artifacts'/MODEL/'directions/provenance.json','configs/steering_provenance.json');self.copy(self.src/'validation/fixed_role_selection.json','configs/historical_fixed_role_selection.json')
        for method in ('intervention','baselines'):
            for family in ('iid_ood','lodo'):self.copy(self.src/method/'provenance'/family/'settings.json',f'configs/{method}_{family}_settings.json')
        for p in (self.src/'references').rglob('*'):
            if p.is_file() and p.suffix in ('.json','.csv'):self.copy(p,'configs/historical_references/'+str(p.relative_to(self.src/'references')))
        # Completed additional evidence retained as exploratory, no new policy results generated.
        add=self.src/'additional_experiments';u=add/'01_utility';bounds=u/'bounds/3628f68b6669c1ac';stagea=add/'02_latent/runs/42d2a1e335226270'
        for name in ('audit.json','config.json','recommended_policy.json','bounds_summary.csv','threshold_grid.csv','role_policy_candidates.csv','best_role_candidates.csv','utility_bounds.csv','coverage_after.csv','coverage_before.csv','action_evidence.parquet'):
            self.copy(bounds/name,'supplementary/01_utility_offline/'+name)
        self.copy(u/'frozen_offline_reference.json','supplementary/01_utility_offline/frozen_offline_reference.json')
        for name in ('audit.json','config.json','direction_geometry.csv','frozen_detection.csv','matched_detection.csv','matched_detection_scores.parquet','random_gating_bounds.csv','split_keys.json','remaining_plan.json','probe_skips.json'):
            self.copy(stagea/name,'supplementary/02_stageA_detection/'+name)
        self.gap('02_stageB_steering_ablation','Incomplete and deferred by user; not included as a completed baseline. Original caches left untouched.')
        # Export the relevant frozen source code and exact prompt-construction source, not training state.
        for n in ('final_audit.py','storage.py','evaluation.py','statistics.py','qa_baselines.py','qa_baselines_quick.py','utility.py','generation.py','grading.py','collection.py','baselines.py'):
            p=self.root/'src/rlads'/n
            if p.is_file():self.copy(p,'code/rlads/'+n)
        self.copy(self.root/'analysis/reproduce_paper.py','code/reproduce_paper.py');self.copy(self.root/'notebooks/04_Qwen3_Final_Audit.ipynb','code/04_Qwen3_Final_Audit.ipynb')
        self.js('configs/generation_configs.json',{'historical_capture':scrub_config(read_json(self.src/'original/protocols.json')),'qa_run':scrub_config(read_json(self.run/'config.json')),'historical_user_template':{'source':'code/rlads/generation.py::_user_message','free_form':'Context:\n{context}\n\nQuestion:\n{question}\n\nOutput ONLY the shortest supported answer text. If the question cannot be answered from the provided context, output exactly ABSTAIN.'},'interpretation':'Historical per-role original prompt, Qwen thinking disabled, frozen historical settings. External QA uses exact snapshot and reconstructed job hashes. Model weights not exported.'})
    def finish(self):
        if hasattr(self,'e'):self.save('raw/final_outcomes.parquet',self.e)
        # Summarize actual source availability, check failures and explicitly unknown metrics.
        failures=[x for x in self.checks if x['status']=='FAIL'];failed_sections={k:v for k,v in self.sections.items() if v['status']=='FAIL'};status='FAIL' if failures or failed_sections else 'PASS_WITH_LIMITATIONS' if self.gaps else 'PASS'
        report=dict(status=status,model=MODEL,elapsed_seconds=round(time.monotonic()-self.start,2),checks_passed=len(self.checks)-len(failures),checks_failed=len(failures),failed_checks=failures,sections=self.sections,missing_metric_entries=len(self.gaps),bootstrap_reps=self.reps,seed=self.seed,gpu_inference=False,api_grading=False,training=False,original_files_modified=False,selection_exposure='exploratory; no certified fresh holdout',outcome_rows=len(self.e) if hasattr(self,'e') else None)
        self.js('audit/experiment_integrity.json',dict(report,checks=self.checks));self.js('audit/missing_metrics.json',self.gaps);self.js('configs/experiment_manifest.json',{'source_files':self.sources,'model':MODEL,'qa_run_id':self.run.name,'bootstrap_reps':self.reps,'bootstrap_seed':self.seed,'new_inference':False,'new_api_grading':False,'source_tree_not_modified':True,'external_scope':'Direct/Sufficiency only. Role-independent prompts counted once in unique-question summaries.','evaluation_exposure':'Existing IID/OOD/LODO cohorts, exploratory.'})
        summary=['# Qwen3-8B Final Audit',f'\nStatus: **{status}**',f'\nChecks passed: {report["checks_passed"]}; failed: {report["checks_failed"]}.',f'\nBootstrap: {self.reps:,} reps; seed {self.seed}.', '\nNo new model inference, training, or API grading. No original result files changed.', '\n## Sections']
        summary.extend(f'- {n}: {v["status"]} ({v.get("elapsed_seconds",0):.1f}s)' for n,v in self.sections.items());summary.append('\n## Failed checks');summary.extend('- '+x['check']+': '+str(x['detail'])[:700] for x in failures);summary.append('\n## Limitations / unavailable metrics');summary.extend('- '+g['metric']+' ['+g['scope']+']: '+g['reason'] for g in self.gaps);(self.out/'audit/final_audit_report.md').write_text('\n'.join(summary)+'\n',encoding='utf-8')
        (self.out/'README.md').write_text(README,encoding='utf-8')
        self.js('audit/final_status.json',report)
        # File schemas, row counts and content hashes for every exported member (inventory excludes itself).
        import pyarrow.parquet as pq
        inv=[]
        for p in sorted(self.out.rglob('*')):
            if not p.is_file():continue
            item=dict(path=str(p.relative_to(self.out)),bytes=p.stat().st_size,sha256=sha(p));
            if p.suffix=='.parquet':pf=pq.ParquetFile(p);item.update(rows=pf.metadata.num_rows,columns={f.name:str(f.type) for f in pf.schema_arrow})
            elif p.suffix=='.csv':
                import csv
                with p.open(encoding='utf-8',newline='') as f:
                    rr=csv.reader(f);header=next(rr,[]);item.update(rows=sum(1 for _ in rr),columns=header)
            inv.append(item)
        self.js('audit/file_inventory.json',inv);return report,inv


def confusion_metrics(tp,fp,fn,tn):
    n=tp+fp+fn+tn
    return dict(tp=tp,fp=fp,fn=fn,tn=tn,precision=safe_ratio(tp,tp+fp),recall=safe_ratio(tp,tp+fn),f1=safe_ratio(2*tp,2*tp+fp+fn),detection_net=tp-fp,alert_rate=safe_ratio(tp+fp,n),prevalence=safe_ratio(tp+fn,n))

def quantile_record(s):
    x=pd.to_numeric(pd.Series(s),errors='coerce');x=x[np.isfinite(x)];return {'n':len(x),'mean':x.mean(),'std':x.std(),**{f'q{q:g}':x.quantile(q/100) if len(x) else np.nan for q in (0,1,5,25,50,75,95,99,100)}}

def metric_row(g):
    n=len(g);ok=g.final_correct;orig=g.original_correct;known=ok.notna();missing=int((~known).sum());a=g.gold_answerability.eq('A');u=g.gold_answerability.eq('U');s=g.final_state;sk=s.isin((*STATES,'ParserFailure'));ans=s.isin(ANSWER);acted=g.acted.astype(bool);wrong=orig.eq(0);correct=orig.eq(1);repair=wrong&ok.eq(1);harm=correct&ok.eq(0);r=int(repair.sum());h=int(harm.sum());ar=int((acted&wrong).sum());ah=int((acted&correct).sum());known_acted=ok[acted].notna().all();complete=bool(sk.all());
    return dict(n=n,unique_questions=int(g.sample_id.nunique()),original_accuracy=orig.mean(),accuracy=ok.mean() if not missing else np.nan,accuracy_lower=safe_ratio(float(ok.sum()),n),accuracy_upper=safe_ratio(float(ok.sum())+missing,n),gain_pp=100*(ok-orig).mean() if not missing else np.nan,correct_count=int(ok.sum()),original_correct_count=int(orig.sum()),missing_correctness=missing,missing_state=int((~sk).sum()),missing_response=int(g.final_response.isna().sum()),n_answerable=int(a.sum()),n_unanswerable=int(u.sum()),answerable_accuracy=ok[a].mean() if ok[a].notna().all() else np.nan,unanswerable_accuracy=ok[u].mean() if ok[u].notna().all() else np.nan,coverage=ans.mean() if complete else np.nan,selective_risk=1-ok[ans].mean() if complete and ans.any() and ok[ans].notna().all() else np.nan,absA_count=int(s.eq('AbsA').sum()),ansU_count=int(s.eq('AnsU').sum()),incorrect_answer_on_A_count=int(s.eq('I/AnsA').sum()),absA_rate=safe_ratio(int(s.eq('AbsA').sum()),int(a.sum())) if complete else np.nan,ansU_rate=safe_ratio(int(s.eq('AnsU').sum()),int(u.sum())) if complete else np.nan,incorrect_answer_on_A_rate=safe_ratio(int(s.eq('I/AnsA').sum()),int(a.sum())) if complete else np.nan,invalid_count=int(s.eq('Invalid').sum()),invalid_rate=safe_ratio(int(s.eq('Invalid').sum()),n) if complete else np.nan,parser_failure_count=int(s.eq('ParserFailure').sum()),parser_failure_rate=safe_ratio(int(s.eq('ParserFailure').sum()),n),format_failure_count=int(g.format_failure.sum()),repair_count=r,harm_count=h,net_repair=r-h if not missing else np.nan,acted_count=int(acted.sum()),intervention_rate=acted.mean(),procedure_applied_count=int(g.procedure_applied.sum()),acted_original_wrong=ar,acted_original_correct=ah,acted_repair_count=int((acted&repair).sum()),acted_harm_count=int((acted&harm).sum()),repair_rate=safe_ratio(int((acted&repair).sum()),ar) if known_acted else np.nan,harm_rate=safe_ratio(int((acted&harm).sum()),ah) if known_acted else np.nan,unchanged_correct_count=int((correct&ok.eq(1)).sum()),unchanged_incorrect_count=int((wrong&ok.eq(0)).sum()))

def group_metrics(e,cols):
    out=[]
    for k,g in e.groupby(cols,dropna=False):
        if not isinstance(k,tuple):k=(k,)
        out.append(dict(zip(cols,k),**metric_row(g)))
    return pd.DataFrame(out)

README='''# Qwen3-8B final evidence export\n\nRead audit/final_status.json first. FAIL means one or more integrity checks or sections failed; do not treat the archive as fully verified. PASS_WITH_LIMITATIONS means available results pass the checks, not that missing data or independent validation were obtained.\n\n## Data provenance and schema\n- `raw/questions.parquet` and `split_manifest.parquet`: canonical active question text, gold answers, context groups, signed registry partitions. Join using sample_id = questions.key. `protocol_membership` retains fold identity and evaluation memberships; OOD-Z/OOD-C are the same questions, likewise LODO-Z/LODO-C.\n- `raw/original_outcomes.parquet`: unique role × sample_id original output, state, correctness, recorded token/latency metadata, grading metadata.\n- `raw/final_outcomes.parquet`: protocol × role × sample_id × method; no oracle in the fair main comparison. Historical data replayed from signed frozen artifacts, policies, original grades, traces and verified validation evidence. QA outcomes replayed from completed Verbatim Quick Finalize cache. `method_class` identifies historical vs external. `source`, `action`, `target`, `trace_id`, `job_ids` retain provenance. Missing correctness/behavior/text remain null. `ParserFailure` is separate from model `Invalid`.\n- `raw/detector_scores.parquet`: eligible valid originals only, one row per target, protocol and role; truth is target-specific original error; invalid excluded only from detector cohorts. `fold` prevents mixing LODO models for curve ranking.\n- `raw/oracle_outcomes.parquet`: observed gold target errors, not deployable method. TP/FN and steered/restart correctness/behavior are retained.\n- `raw/qa_job_links.parquet`, `qa_used_job_records.parquet`, `qa_used_grades.parquet`: exact used cache IDs, stage, intermediate text, response and prompt hashes, actual scoring and generation metadata. Only completed method dependencies included, not deferred sampling cache. User prompts can be reconstructed from role/prompt snapshots, questions, few-shot examples and intermediate stage records using the exported QA source.\n- `raw/ptrue_scores.parquet`: stored label sequence log-probabilities, pairwise margin, probability and saturation. `format_diagnostics.parquet` separates planner/delimiter failures and fallbacks. `qa_development_action_outcomes` contains calibration candidates only.\n- `raw/generation_metrics.parquet`: per-policy-instance aggregate logical calls, prefill, regeneration, token costs and recorded latency proxy, with source flags. Counts include actual teacher-forced scoring input cost.\n- `tables/`: main, dataset, A/U, pooled and fixed role performance; detector, oracle, transition, repair/harm, joint/Hybrid, significance, efficiency, robustness, router-oracle and integrity analyses. `figure_data/`: curve points, score summaries, shift/sweep and efficiency operating points. `audit/file_inventory.json` gives row counts and complete column names/types for every exported CSV/Parquet.\n- `configs/`: exact prompts/configuration and source hashes. `supplementary/`: existing 01 offline policy and 02A exploratory detection evidence only; no new action evaluation or incomplete Stage B as a completed experiment. `code/`: analysis and prompt-construction source; full historical verification requires original server artifacts, but exported instance-level tables suffice for reaggregation.\n\n## Metric definitions\nC/AnsA and AbsU are correct. Accuracy is correct/N over full cohort only if all correctness labels are known; accuracy_lower/upper are missing-outcome bounds, NOT confidence intervals. Answerable accuracy uses gold A denominator, unanswerable accuracy gold U. Coverage = answer outcomes / full N; selective risk = incorrect among answers. AbsA and incorrect answering on A divide by A count; AnsU divides by U count. Invalid and separate parser failure divide by full N. Missing states suppress exact state-derived rates, not correctness accuracy. Repair is original incorrect → final correct; harm is original correct → final incorrect. Repair/harm rates divide by acted original incorrect/correct counts respectively. Unconditional replacement procedures have acted=True, while CoVe plan failure may run planner but keep original. `procedure_applied` distinguishes execution of a procedure from the final action. No-alert and invalid cases remain in QA denominators. Transition matrices include explicit ParserFailure and Unknown extensions beyond the six canonical QA states. Row rates divide by original-state row totals; population rates by scoped N.\n\n## Selection and statistical testing\nHistorical roles: six candidates, ties use original configured order; external role-dependent baselines: only direct and sufficiency, alphabetical tie-break as in Quick Finalize. CoT and answerability-first prompts are role-independent and deduplicated in pooled question summaries. Fixed-role comparisons select on IID validation, never test/OOD holdout. OOD-C thresholds use calibration only. Paired bootstrap is dataset-stratified; resampling preserves every role variant of a question or context group; 10,000 reps and seed 42 by default. Centered-bootstrap p-values and exact McNemar p-values (single-role only) are exploratory; Holm adjusted within protocol/scope/cluster and globally. No claim of independent fresh holdout. Threshold sweeps are descriptive; unknown action outcomes give bounds.\n\n## Efficiency limitations\nLogical calls are not physical GPU kernel calls. Historical pipeline costs represent full original capture plus recorded regenerate, not online early-stop. Recorded batch-amortized per-instance latency sums are proxies, NOT measured end-to-end latency or GPU-seconds. Actual token counts are separated from reconstructed final response text tokens and reconstructed validation prompt lengths. Missing timings, peak memory, throughput, raw vocabulary logits, full offline training/search cost and unexecuted methods are listed in audit/missing_metrics.json; no estimates substituted. API grading cost is separate from inference.\n\nAll data remain in existing experimental scope; no model weights, activation tensors, HF cache, credentials, SQLite checkpoints, or unused sampling inference cache are exported.\n'''


def run_final_audit(root,zip_path='/root/autodl-tmp/RLaDS_Qwen3_Final_Audit.zip',run_id='15d97ec475f0262d',bootstrap_reps=10000,seed=42,tokenizer_cpu=True,replace_export=False):
    root=Path(root).resolve();zip_path=Path(zip_path).resolve();zip_path.parent.mkdir(parents=True,exist_ok=True)
    if zip_path.exists() and not replace_export:raise FileExistsError(f'{zip_path} already exists; set REPLACE_EXPORT=True only to replace this derived archive.')
    if int(bootstrap_reps)<1:raise ValueError('Bootstrap repetitions must be positive.')
    # CPU-only analysis. No model loading or network access; existing code called only for data reconstruction.
    os.environ['CUDA_VISIBLE_DEVICES']='';os.environ['HF_HUB_OFFLINE']='1';os.environ['TRANSFORMERS_OFFLINE']='1';os.environ['TOKENIZERS_PARALLELISM']='false'
    with tempfile.TemporaryDirectory(prefix='.rlads_final_audit_',dir=zip_path.parent) as tmp:
        out=Path(tmp)/'RLaDS_Qwen3_Final_Audit';a=Audit(root,out,run_id,int(bootstrap_reps),int(seed))
        try:
            a.step('01_original_and_signed_splits',a.load,required=True)
            a.step('02_historical_exact_replay',a.core_replay,required=True)
            a.step('03_historical_policy_and_trace_reconstruction',a.historical,required=True)
            a.step('04_completed_QA_cache_replay',a.qa_replay)
            a.step('05_unified_integrity',a.assemble,required=True)
            a.step('06_QA_metrics_fixed_roles_and_paper_reconciliation',a.summarize,required=True)
            a.step('07_detectors_ROC_PR_threshold_sweeps',a.detector,required=True)
            a.step('08_oracle_repairability',a.oracle)
            a.step('09_joint_hybrid_and_domain_shift',a.joint_hybrid)
            tok=a.step('10_local_tokenizer_only',lambda:a.tokenizer_audit(tokenizer_cpu))
            a.step('11_PTrue_and_format_diagnostics',lambda:a.qa_diagnostics(tok))
            a.step('12_token_reconstruction',lambda:a.token_reconstruction(tok))
            a.step('13_paired_bootstrap_and_Holm',a.significance)
            a.step('14_efficiency',a.efficiency)
            a.step('15_role_robustness_and_existing_router_diagnostics',a.robustness)
        except Exception as e:
            a.gap('required_analysis_aborted','Required stage failed: '+str(e))
        a.step('16_configuration_and_exploratory_evidence',a.provenance)
        report,inv=a.finish()
        tmpzip=Path(tmp)/'archive.zip'
        with zipfile.ZipFile(tmpzip,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=4,allowZip64=True) as z:
            for p in sorted(out.rglob('*')):
                if p.is_file():z.write(p,str(p.relative_to(out.parent)))
        with zipfile.ZipFile(tmpzip) as z:
            bad=z.testzip()
            if bad is not None:raise RuntimeError('ZIP CRC failure: '+bad)
            expected={str(p.relative_to(out.parent)) for p in out.rglob('*') if p.is_file()}
            if set(z.namelist())!=expected:raise RuntimeError('ZIP inventory mismatch')
        # Never replace an existing successful archive with a failed partial archive accidentally.
        dest=zip_path if report['status']!='FAIL' else zip_path.with_name(zip_path.stem+'_FAILED_'+time.strftime('%Y%m%d_%H%M%S')+'.zip')
        if dest.exists() and not replace_export:raise FileExistsError(dest)
        tmpzip.replace(dest);result=dict(report,zip_path=str(dest),zip_bytes=dest.stat().st_size,zip_sha256=sha(dest),files=len(inv)+1,inventory=inv)
    print('\n========== FINAL AUDIT ==========',flush=True)
    print(json.dumps(clean_json({k:v for k,v in result.items() if k!='inventory'}),ensure_ascii=False,indent=2),flush=True)
    print('\n========== ZIP INVENTORY ==========',flush=True)
    for x in result['inventory']:print(f"{x['path']} | {x['bytes']:,} bytes | rows={x.get('rows','-')}",flush=True)
    print('[ZIP]',result['zip_path'],'SHA256',result['zip_sha256'],flush=True)
    return result
