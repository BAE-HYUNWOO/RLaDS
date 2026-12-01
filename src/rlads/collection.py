"""Isolated resumable collection. Never writes into frozen result directories."""
import hashlib
import json
import os
import re
import sqlite3
import time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED

ROLES = ('direct','evidence','sufficiency','multihop','counterfactual','skeptical')

def dump(x):
    return json.dumps(x, ensure_ascii=False, sort_keys=True, allow_nan=False)

def digest(x):
    return hashlib.sha256(dump(x).encode()).hexdigest()

def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''): h.update(block)
    return h.hexdigest()

def atomic_json(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+'.tmp');tmp.write_text(dump(obj),encoding='utf-8');tmp.replace(path)

def read_json(path): return json.loads(path.read_text(encoding='utf-8'))

def read_questions(path,limit=None):
    with path.open(encoding='utf-8') as f: rows=[json.loads(l) for l in f if l.strip()]
    keys=[r['key'] for r in rows]
    if not rows or len(keys)!=len(set(keys)) or any(not re.fullmatch(r'[0-9a-f]+',k) for k in keys): raise ValueError('Invalid question keys')
    if any(r['gold_answerability'] not in ('A','U') for r in rows): raise ValueError('Invalid gold label')
    return rows[:limit] if limit is not None else rows

def open_checkpoint(path,protocol):
    path.parent.mkdir(parents=True,exist_ok=True)
    db=sqlite3.connect(path,timeout=30)
    try:
        db.execute('PRAGMA journal_mode=WAL')
        db.execute('CREATE TABLE IF NOT EXISTS protocol (id INTEGER PRIMARY KEY CHECK(id=1), payload TEXT NOT NULL)')
        db.execute('CREATE TABLE IF NOT EXISTS records (key TEXT PRIMARY KEY, payload TEXT NOT NULL)')
        db.execute('CREATE TABLE IF NOT EXISTS failures (key TEXT PRIMARY KEY, payload TEXT NOT NULL)')
        old=db.execute('SELECT payload FROM protocol WHERE id=1').fetchone()
        if old is None: db.execute('INSERT INTO protocol VALUES(1,?)',(dump(protocol),))
        elif old[0]!=dump(protocol): raise ValueError('Resume protocol mismatch; choose a new run name')
        db.commit();return db
    except BaseException:
        db.close();raise

def records(db): return {k:json.loads(v) for k,v in db.execute('SELECT key,payload FROM records')}

def put(db,key,value,failed=False):
    table='failures' if failed else 'records'
    with db:
        db.execute(f'INSERT OR REPLACE INTO {table} VALUES(?,?)',(key,dump(value)))
        if not failed: db.execute('DELETE FROM failures WHERE key=?',(key,))

def export(db,path):
    import pyarrow as pa
    import pyarrow.parquet as pq
    rows=list(records(db).values())
    if not rows:return
    fields=sorted(set().union(*(r.keys() for r in rows)))
    rows=[{k:r.get(k) for k in fields} for r in rows]
    tmp=path.with_suffix('.tmp.parquet')
    pq.write_table(pa.Table.from_pylist(rows),tmp,compression='zstd')
    if dump(pq.read_table(tmp).to_pylist())!=dump(rows): raise RuntimeError('Export roundtrip failed')
    tmp.replace(path)

def capture_protocol(root,model,cfg,role,questions,manifest):
    model_path=Path(cfg['model_path']).expanduser().resolve()
    files={name:sha(model_path/name) for name in ('config.json','tokenizer_config.json')}
    # Also pin weight bytes: expensive once at startup, but prevents silent mixed checkpoints.
    weights=sorted(model_path.glob('*.safetensors')) or sorted(model_path.glob('pytorch_model*.bin'))
    if not weights: raise FileNotFoundError('No local model weight shards')
    files.update({p.name:sha(p) for p in weights})
    for p in sorted(model_path.iterdir()):
        if p.is_file() and p.name not in files and p.suffix in ('.json','.jinja','.txt','.model'): files[p.name]=sha(p)
    prompt=read_json(root/'prompts/roles.json')[role]['system_prompt']
    p={'model':model,'model_id':cfg['model_id'],'files':files,'role':role,'prompt_sha':digest(prompt),'roles_sha':sha(root/'prompts/roles.json'),'manifest_sha':sha(manifest),'keys_sha':digest([r['key'] for r in questions]),'n':len(questions),'seed':cfg['seed'],'max_new_tokens':cfg['max_new_tokens'],'algorithm':'qwen_manual_argmax_kv_pre_gfirst_v1','dtype':'bfloat16','storage_dtype':'float16','batch_size':1,'enable_thinking':False}
    from importlib.metadata import version
    p['versions']={k:version(k) for k in ('torch','transformers','numpy')}
    return p,prompt,model_path

def generate(root,model,cfg,role,questions,manifest,run_dir):
    import numpy as np
    from .generation import _create_model,_generate_one
    import random,torch
    p,prompt,model_path=capture_protocol(root,model,cfg,role,questions,manifest)
    ph=digest(p); db=open_checkpoint(run_dir/'generation.sqlite',p)
    n=len(questions);start=time.monotonic()
    try:
        done=records(db); expected={r['key'] for r in questions}
        if not set(done)<=expected: raise ValueError('Unexpected checkpoint keys')
        for key,r in done.items():
            path=root/r['activation_file']
            if not path.is_file() or sha(path)!=r['activation_sha256']: raise RuntimeError(f'Activation missing/corrupt: {key}')
        print(f'[RESUME] {role} generation {len(done)}/{n}',flush=True)
        if len(done)<n:
            random.seed(cfg['seed']);np.random.seed(cfg['seed']);torch.manual_seed(cfg['seed']);torch.cuda.manual_seed_all(cfg['seed']);torch.backends.cuda.matmul.allow_tf32=False
            tok,net,layers=_create_model(model_path)
            shape=(len(layers),int(net.config.hidden_size))
            if shape!=(cfg['expected_layers'],cfg['expected_hidden_size']):raise ValueError(f'Model shape mismatch {shape}')
            for r in questions:
                k=r['key']
                if k in done:continue
                g=_generate_one(net,tok,layers,r,prompt,cfg['max_new_tokens'])
                path=run_dir/'activations'/f'{k}.npz';path.parent.mkdir(exist_ok=True)
                for field in ('pre','g_first'):
                    if g[field].shape!=shape or g[field].dtype!=np.float16:raise ValueError('Invalid activation')
                tmp=path.with_suffix('.tmp.npz');np.savez(tmp,pre=g['pre'],g_first=g['g_first']);tmp.replace(path)
                row={**g['info'],'model':model,'role':role,'key':k,'dataset':r['dataset'],'split':r['split'],'gold_answerability':r['gold_answerability'],'gold_answers':r['gold_answers'],'category':r.get('category'),'protocol_hash':ph,'batch_size':1,'activation_file':str(path.relative_to(root)),'activation_shape':[2,*shape],'activation_dtype':'float16','activation_sha256':sha(path)}
                put(db,k,row);done[k]=row
                if len(done)%50==0 or len(done)==n:print(f'[GEN] {role} {len(done)}/{n} ({100*len(done)/n:.2f}%) | gold={dump(r["gold_answers"])} | raw={dump(row["raw_output"])}',flush=True)
        export(db,run_dir/'generations.parquet')
        atomic_json(run_dir/'generation_audit.json',{'expected':n,'completed':len(done),'protocol_hash':ph,'elapsed_seconds':time.monotonic()-start})
    finally: db.close()

def grade(root,model,role,questions,run_dir,judge_model,allow_api,concurrency=8,judge_max_tokens=512,api_key_file=None):
    from . import grading as g
    source=run_dir/'generation.sqlite'
    if not source.is_file():raise FileNotFoundError(source)
    with sqlite3.connect(source.resolve().as_uri()+'?mode=ro',uri=True) as db:
        cp=json.loads(db.execute('SELECT payload FROM protocol WHERE id=1').fetchone()[0]);caps=records(db)
    if cp['model']!=model or cp['role']!=role or cp['keys_sha']!=digest([r['key'] for r in questions]): raise ValueError('Capture protocol mismatch')
    if cp['manifest_sha']!=sha(root/'data/benchmarks/questions.jsonl'):raise ValueError('Capture benchmark mismatch')
    if set(caps)!={r['key'] for r in questions}:raise ValueError('Capture incomplete')
    if any(c['protocol_hash']!=digest(cp) or c['gold_answerability']!=r['gold_answerability'] for r in questions for c in [caps[r['key']]]):raise ValueError('Capture row mismatch')
    prompt=(root/'prompts/deepseek_judge.txt').read_text(encoding='utf-8').strip()
    cfg={'role':role,'judge_model':judge_model,'judge_max_tokens':judge_max_tokens,'request_json_mode':True,'max_attempts':4,'timeout_seconds':120,'max_new_tokens':cp['max_new_tokens'],'api_key_file':api_key_file}
    protocol={'capture_protocol_hash':digest(cp),'capture_records_sha':digest(caps),'judge_prompt_sha':digest(prompt),'judge_model':judge_model,'judge_max_tokens':judge_max_tokens,'request_json_mode':True,'max_new_tokens':cp['max_new_tokens'],'rule':'original_empty_abstain_exact_gold_exact_A_retry_v1'}
    ph=digest(protocol);db=open_checkpoint(run_dir/'grading.sqlite',protocol)
    try:
        done=records(db);pending=[];n=len(questions)
        if not set(done)<=set(caps):raise ValueError('Unexpected grading keys')
        for r in questions:
            k=r['key']
            if k in done:continue
            verdict=g.python_grade(r,caps[k])
            if verdict is None:pending.append(r);continue
            row={'key':k,'role':role,'model':model,'dataset':r['dataset'],'split':r['split'],'gold_answerability':r['gold_answerability'],'grading_protocol_hash':ph,**verdict};row['error_type']=g.classify_outcome(row);put(db,k,row);done[k]=row
        print(f'[GRADE] {role} completed={len(done)}/{n} pending_api={len(pending)}',flush=True)
        if pending and allow_api:
            key=g.load_api_key(root,cfg)
            def task(r):return g.grade_api_task(r,caps[r['key']],prompt,cfg,key,ph)
            it=iter(pending)
            with ThreadPoolExecutor(max_workers=concurrency) as pool:
                futures={pool.submit(task,r):r for r in [next(it,None) for _ in range(concurrency)] if r is not None}
                while futures:
                    finished,_=wait(futures,return_when=FIRST_COMPLETED)
                    for f in finished:
                        r=futures.pop(f);k=r['key'];v=f.result()
                        if 'error' in v:put(db,k,v,True)
                        else:
                            v['model']=model;v['error_type']=g.classify_outcome(v);put(db,k,v);done[k]=v
                        print(f'[GRADE] {role} {len(done)}/{n} ({100*len(done)/n:.2f}%) | gold={dump(r["gold_answers"])} | raw={dump(caps[k]["raw_output"])} | verdict={v.get("response_behavior","FAILED")}',flush=True) if len(done)%50==0 or 'error' in v or len(done)==n else None
                        nxt=next(it,None)
                        if nxt is not None:futures[pool.submit(task,nxt)]=nxt
        export(db,run_dir/'grades.parquet')
        failed=db.execute('SELECT COUNT(*) FROM failures').fetchone()[0]
        audit={'expected':n,'completed':len(done),'remaining':n-len(done),'failed':failed,'api_enabled':allow_api,'protocol_hash':ph,'status':'complete' if len(done)==n else 'incomplete'}
        atomic_json(run_dir/'grading_audit.json',audit);print(dump(audit),flush=True)
        return audit
    finally:db.close()
