"""Notebook-facing orchestration. Historical evidence is immutable.
Fresh runs are isolated; an incomplete method is never labeled as reproduced.
"""
import fcntl, json, subprocess, sys, time, shutil
from pathlib import Path
from .modeling import identifier,inspect,gpu_check
from .collection import ROLES,read_questions,read_json,atomic_json,sha

HISTORICAL='qwen3_8b'

def command(root,script,*args):
    subprocess.run([sys.executable,str(Path(root)/script),*map(str,args)],cwd=root,check=True)

def verify_source(root):
    root=Path(root); manifest=read_json(root/'analysis/release/source_manifest.json')
    mismatch=[k for k,v in manifest['preserved_files'].items() if not (root/k).is_file() or sha(root/k)!=v]
    if mismatch: raise RuntimeError('Historical source drift: '+', '.join(mismatch))
    return len(manifest['preserved_files'])

def collect(root,model,run,roles=ROLES,*,execute=False,allow_gpu=False,allow_api=False,concurrency=32,judge_model=None,compatibility_check=False):
    root=Path(root);identifier(model);identifier(run);verify_source(root)
    roles=list(roles)
    if not roles or len(set(roles))!=len(roles) or not set(roles)<=set(ROLES): raise ValueError('Invalid role set')
    if model==HISTORICAL:
        from .storage import rows,index,registry
        from .evaluation import original_success
        M=index(rows(root/'data/benchmarks/questions.parquet'),lambda r:r['key']);registry(root,'iid_ood',M);registry(root,'lodo',M)
        result={}
        for role in roles:
            g=index((r for r in rows(root/'results'/model/'original/grades.parquet') if r['role']==role),lambda r:r['key']);o=index((r for r in rows(root/'results'/model/'original/generations.parquet') if r['role']==role),lambda r:r['key'])
            if set(g)!=set(M) or set(o)!=set(M): raise ValueError('Historical question coverage mismatch')
            result[role]=dict(n=len(g),correct=sum(original_success(M[k]['gold_answerability'],r) for k,r in g.items()))
        return dict(status='FROZEN_COLLECTION_VERIFIED',roles=result,gpu=False,api=False)
    info=inspect(root,model);qs=read_questions(root/'data/benchmarks/questions.jsonl');n=len(qs)
    if not execute: return dict(status='PLAN_ONLY',questions=n,roles=roles,activation_bytes_lower_bound=n*len(roles)*2*info['layers']*info['hidden_size']*2,model=info)
    if not allow_gpu: raise ValueError('Fresh capture requires ALLOW_GPU=True')
    # Budget only missing NPZ rows; existing complete rows are validated by generate().
    missing=sum(max(0,n-len(list((root/'runs'/model/run/r/'activations').glob('*.npz')))) for r in roles)
    minimum=missing*2*info['layers']*info['hidden_size']*2
    if shutil.disk_usage(root).free < minimum+1024**3:raise RuntimeError(f'Insufficient free disk: at least {minimum+1024**3:,} bytes required, plus downstream results. Verify and archive old activations first.')
    if not judge_model: raise ValueError('Pin the actual judge model from the historical protocol before fresh grading')
    if compatibility_check: gpu_check(root,model)
    proof=root/'runs'/model/'compatibility.json'; cfg=info['config'];mp=Path(cfg['model_path'])
    if not proof.exists(): raise RuntimeError('Run explicit COMPATIBILITY_CHECK=True first')
    check=read_json(proof)
    if check.get('compatibility')!='GPU_SMOKE_PASS' or check.get('config_sha')!=sha(root/'configs/models'/f'{model}.json') or check.get('model_config_sha')!=sha(mp/'config.json') or check.get('tokenizer_config_sha')!=sha(mp/'tokenizer_config.json'): raise RuntimeError('Backbone compatibility proof missing or stale')
    base=root/'runs'/model/run;base.mkdir(parents=True,exist_ok=True)
    from .collection import generate,grade
    # Preserve one-example capture semantics and original checkpoint identity.
    with (base/'workflow.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        results={};manifest=root/'data/benchmarks/questions.jsonl';start=time.monotonic()
        for i,role in enumerate(roles,1):
            path=base/role;path.mkdir(exist_ok=True)
            print(f'[COLLECTION] role {i}/{len(roles)} {role}',flush=True)
            with (path/'run.lock').open('a') as rlock:
                fcntl.flock(rlock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                generate(root,model,cfg,role,qs,manifest,path)
                results[role]=grade(root,model,role,qs,path,judge_model,allow_api,concurrency,512)
            if results[role]['remaining']: raise RuntimeError(f'Grading incomplete for {role}; resume after resolving failures')
        result=dict(status='FRESH_COLLECTION_COMPLETE',roles=results,elapsed_seconds=time.monotonic()-start,run=str(base),gpu=True,api=allow_api)
        atomic_json(base/'collection_summary.json',result);return result

def detect(root,model,run,collection_run,roles=ROLES,*,execute=False,workers=8,layers=None,families=('iid','lodo')):
    root=Path(root);identifier(model);identifier(run);identifier(collection_run);verify_source(root)
    if model==HISTORICAL:
        if execute: command(root,'scripts/detect.py','replay','--model',model,'--role','all','--workers',workers)
        return dict(status='REPLAY_COMPLETE' if execute else 'PLAN_ONLY',model=model,report=str(root/'reports'/model/'detector_replay.json'))
    cfg=read_json(root/'configs/models'/f'{model}.json')
    if layers is None: raise ValueError('Explicit pre-registered one-based layer search grid required for a new model')
    layers=sorted(set(layers))
    if not layers or min(layers)<1 or max(layers)>cfg['expected_layers']: raise ValueError('Invalid layer grid')
    if not execute:return dict(status='PLAN_ONLY',model=model,layers=layers,families=list(families),collection_run=collection_run)
    if not set(roles)<=set(ROLES) or not roles:raise ValueError('Invalid roles')
    from .detection import train
    result={}
    for family in families:
        if family not in ('iid','lodo'): raise ValueError('Unknown detector family')
        path=root/'runs'/model/run/'detectors'/family;path.mkdir(parents=True,exist_ok=True)
        with (path/'run.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);result[family]=train(root,model,list(roles),family,layers,run,collection_run,workers)
    return dict(status='FRESH_DETECTOR_FIT_COMPLETE',results=result)

def historical_stage(root,model,stage,*,execute=False,workers=8,qa_run_id='15d97ec475f0262d',allow_api=False,allow_gpu=False,concurrency=32,export_path=None):
    root=Path(root);identifier(model);verify_source(root)
    if model!=HISTORICAL:
        return dict(status='BLOCKED_UNIMPLEMENTED',stage=stage,model=model,reason='Fresh backbone direction search, intervention evaluation, QA baseline adapter and final audit require independent validation. Historical Qwen artifacts must not be reused as fresh model outputs.')
    if stage=='steering':
        if execute:command(root,'scripts/steer.py','replay','--model',model,'--role','all','--workers',workers)
        return dict(status='REPLAY_COMPLETE' if execute else 'PLAN_ONLY',stage=stage)
    if stage=='intervention':
        if execute:
            command(root,'analysis/reproduce_paper.py','--model',model,'--bootstrap',10000)
            command(root,'scripts/baselines.py','replay','--model',model)
            command(root,'scripts/audit_hybrid.py','--model',model)
        return dict(status='REPLAY_COMPLETE' if execute else 'PLAN_ONLY',stage=stage)
    if stage=='baselines':
        p=root/'results'/model/'additional_experiments/03_qa_baselines'/identifier(qa_run_id)/'quick_completed_baselines_v1'
        if execute:
            if not allow_api: raise ValueError('Explicit ALLOW_API=True required for Quick Finalize; otherwise use existing summary')
            from .qa_baselines_quick import run_quick
            out,summary,report=run_quick(root,qa_run_id,concurrency,allow_gpu);return dict(status='QUICK_FINALIZE_RETURNED',output=str(out),report=report)
        if not (p/'summary.csv').is_file():raise FileNotFoundError(p/'summary.csv')
        return dict(status='CACHED_SUMMARY_AVAILABLE',output=str(p),gpu=False,api=False)
    if stage=='analysis':
        if not execute:return dict(status='PLAN_ONLY',stage=stage,export_path=str(export_path))
        from .final_audit import run_final_audit
        return run_final_audit(root,export_path or str(root.parent/'RLaDS_Qwen3_Final_Audit_Replay.zip'),qa_run_id,10000,42,True,False)
    raise ValueError('Unknown stage')
