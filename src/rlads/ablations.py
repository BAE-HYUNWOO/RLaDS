"""Lossless migration of historical ablation evidence; no fitting or GPU calls."""
import json,hashlib,shutil,sqlite3,zipfile
from pathlib import Path
from .storage import sha
from .evaluation import require
from .collection import atomic_json

# Exact historical completed runs, not incomplete smoke experiments.
RUNS={
 'steering/layer_screening':'results/intervention/layer_screening/bcb824ae75c94f72c6573588',
 'steering/lodo_search':'results/intervention/lodo_steering/8884033f0689c9493edf02c7',
 'steering/parameter_search':'results/intervention/parameter_optimization/3c81fc72bcfef36971732c38',
 'steering/absa_expansion':'results/intervention/absa_expansion/53513683ca93f8953ada10de',
 'transfer/steering':'results/intervention/cross_role_steering',
 'transfer/detection':'results/detector/cross_role_transfer',
}
REFERENCES={
 'intervention/iid_ood.csv':'results/intervention/final_evaluation/2480010609c112ea7d69e6cc/policy_metrics.csv',
 'intervention/lodo.csv':'results/intervention/final_evaluation/47ce85fe189d0578ac2198b6/policy_metrics.csv',
 'baselines/iid_ood.csv':'results/intervention/baselines/iid_ood/1769951858724146e97bac4f/overall.csv',
 'baselines/lodo.csv':'results/intervention/baselines/lodo/1637a94540e8a1f8b9aca0b4/overall.csv',
 'oracle/iid_ood.csv':'results/intervention/baselines/iid_ood/191b4508c620909c2a953f03/overall.csv',
}


def copy_verified(src,dst):
    dst.parent.mkdir(parents=True,exist_ok=True)
    h=sha(src)
    if dst.exists():require(sha(dst)==h,('destination conflict',dst));return h
    tmp=dst.with_name(dst.name+'.tmp');shutil.copyfile(src,tmp);require(sha(tmp)==h,('copy hash',src));tmp.replace(dst);return h


def snapshot_sqlite(src,dst):
    """SQLite backup includes committed WAL contents; verify logical rows."""
    dst.parent.mkdir(parents=True,exist_ok=True);tmp=dst.with_name(dst.name+'.tmp')
    if tmp.exists():tmp.unlink()
    def fingerprint(db):
        out={}
        for (t,) in db.execute("SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name"):
            q='"'+t.replace('"','""')+'"';h=hashlib.sha256();n=0
            # Current checkpoints have id,payload; verify every row, including other columns if present.
            for r in db.execute(f'SELECT * FROM {q} ORDER BY '+','.join(str(i+1) for i in range(len(db.execute(f'SELECT * FROM {q} LIMIT 0').description)))):
                h.update(repr(r).encode('utf-8'));h.update(b'\n');n+=1
            out[t]=[n,h.hexdigest()]
        return out
    with sqlite3.connect(src.resolve().as_uri()+'?mode=ro',uri=True) as a,sqlite3.connect(tmp) as b:
        a.execute('PRAGMA query_only=ON');a.execute('BEGIN');before=fingerprint(a);a.backup(b);require(b.execute('PRAGMA integrity_check').fetchone()[0]=='ok','sqlite integrity');require(fingerprint(b)==before,'sqlite logical mismatch')
    if dst.exists():
        with sqlite3.connect(dst.resolve().as_uri()+'?mode=ro',uri=True) as d:require(fingerprint(d)==before,('sqlite destination conflict',dst))
        tmp.unlink()
    else:tmp.replace(dst)
    return before


def bundle(src,dst,files):
    """Bundle many small transfer artifacts with an exact per-member SHA manifest."""
    dst.parent.mkdir(parents=True,exist_ok=True);tmp=dst.with_suffix('.tmp.zip');manifest={str(p.relative_to(src)):sha(p) for p in files}
    def verify(path):
        with zipfile.ZipFile(path) as z:
            require(set(z.namelist())==set(manifest),'zip inventory')
            for name,h in manifest.items():
                with z.open(name) as f:
                    d=hashlib.sha256()
                    for chunk in iter(lambda:f.read(1024*1024),b''):d.update(chunk)
                require(d.hexdigest()==h,('zip member mismatch',name))
    if dst.exists():verify(dst)
    else:
        with zipfile.ZipFile(tmp,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=3) as z:
            for p in files:z.write(p,str(p.relative_to(src)))
        verify(tmp);tmp.replace(dst)
    return manifest


def migrate(root,model):
    require(model=='qwen3_8b','historical run mappings are Qwen-specific')
    out=root/'results'/model/'ablations';ref=root/'results'/model/'references';audit={};refs={}
    for label,rel in REFERENCES.items():refs[label]={'source':rel,'sha256':copy_verified(root/rel,ref/label)}
    for label,rel in RUNS.items():
        src=root/rel;require(src.is_dir(),('missing run',src));dst=out/label
        files=sorted(p for p in src.rglob('*') if p.is_file() and not p.is_symlink() and p.name!='run.lock' and not p.name.endswith(('-wal','-shm')) and '__pycache__' not in p.parts)
        require(files,('empty run',src));entry={'source':rel,'files':{},'sqlite':{}}
        if label=='transfer/detection':
            # Keep CSVs directly readable; pack weights, scores and sidecars together.
            packed=[p for p in files if p.suffix!='.csv' and p.suffix!='.sqlite']
            if packed:entry['bundle_members']=bundle(src,dst/'transfer_artifacts.zip',packed)
            files=[p for p in files if p not in packed]
        for p in files:
            name=str(p.relative_to(src));target=dst/name
            if p.suffix=='.sqlite':entry['sqlite'][name]=snapshot_sqlite(p,target)
            else:entry['files'][name]=copy_verified(p,target)
        audit[label]=entry;print('[PRESERVED]',label,'files',len(entry['files']),'sqlite',len(entry['sqlite']),'bundled',len(entry.get('bundle_members',{})),flush=True)
    probe=root/RUNS['steering/absa_expansion']/'pre_probes.npz'
    probe_dest=root/'artifacts'/model/'directions/candidates/absa_pre_probes.npz'
    probe_hash=copy_verified(probe,probe_dest)
    atomic_json(ref/'manifest.json',refs);atomic_json(out/'migration_audit.json',{'runs':audit,'pre_probe_sha256':probe_hash,'original_files_deleted':False,'gpu':False,'api':False})
    return {'status':'VERIFIED_ABLATION_COPY','runs':len(audit),'references':len(refs),'original_files_deleted':False,'gpu':False,'api':False}
