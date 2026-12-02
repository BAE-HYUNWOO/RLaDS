#!/usr/bin/env python3
"""Read-only local/remote release inventory. No uploads or removals.
Remote comparisons use byte SHA256 (LFS) or Git blob SHA1, never size alone.
"""
import argparse, hashlib, json, os, sqlite3, sys, time, zipfile
from contextlib import closing
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from rlads.workflow import verify_source
from rlads.collection import atomic_json

EXCLUDED={'.git','.cache','__pycache__','.ipynb_checkpoints','.pytest_cache','raw','models'}
SECRET=('api_key','credential','secret','password','.env','private_key')

def eligible(p):
    return not any(x in EXCLUDED for x in p.parts) and not any(s in p.name.lower() for s in SECRET) and not p.name.endswith(('.lock','-wal','-shm','.tmp','.bak','.old')) and '.tmp.' not in p.name

def hashes(p):
    st=p.stat(); h=hashlib.sha256(); g=hashlib.sha1(f'blob {st.st_size}\0'.encode())
    with p.open('rb') as f:
        for b in iter(lambda:f.read(8*1024**2),b''):h.update(b);g.update(b)
    after=p.stat()
    if (st.st_size,st.st_mtime_ns)!=(after.st_size,after.st_mtime_ns):raise RuntimeError('File changed during hash: '+str(p))
    return dict(size=st.st_size,sha256=h.hexdigest(),git_blob_sha1=g.hexdigest())

def candidates(root,model):
    from rlads.modeling import identifier
    identifier(model)
    groups={'data':[root/'data/benchmarks',root/'data/splits',root/'data/provenance',root/'results'/model,root/'reports'/model], 'representations':[root/'artifacts'/model,root/'cache/activations'/model]}
    for group,dirs in groups.items():
        for base in dirs:
            if not base.exists():continue
            for dp,ds,fs in os.walk(base,followlinks=False):
                ds[:]=sorted(d for d in ds if d not in EXCLUDED and not (Path(dp)/d).is_symlink())
                for name in sorted(fs):
                    p=Path(dp)/name;rel=p.relative_to(root)
                    if not p.is_symlink() and p.is_file() and eligible(rel):yield group,p,str(rel)
    final=root.parent/'RLaDS_Qwen3_Final_Audit.zip'
    if model=='qwen3_8b' and final.is_file():yield 'data',final,'exports/qwen3_8b/RLaDS_Qwen3_Final_Audit.zip'

def snapshot_sqlite(src,dest):
    dest.parent.mkdir(parents=True,exist_ok=True)
    if dest.exists():raise FileExistsError(dest)
    with closing(sqlite3.connect(src.resolve().as_uri()+'?mode=ro',uri=True,timeout=30)) as a, closing(sqlite3.connect(dest)) as b:
        a.backup(b); check=b.execute('PRAGMA integrity_check').fetchone()[0]
        if check!='ok':raise RuntimeError('SQLite backup integrity failure')
    # Ensure standalone database, with no WAL dependency.
    with closing(sqlite3.connect(dest)) as db:db.execute('PRAGMA journal_mode=DELETE')
    return dest

def remote_index(api,repo):
    info=api.repo_info(repo_id=repo,repo_type='dataset',files_metadata=True)
    if not info.private:raise RuntimeError('Refusing to plan publication to a non-private dataset repository')
    result={}
    for x in info.siblings:
        lfs=getattr(x,'lfs',None)
        digest=(lfs.get('sha256') if isinstance(lfs,dict) else getattr(lfs,'sha256',None)) if lfs else None
        result[x.rfilename]=dict(size=x.size,sha256=digest,git_blob_sha1=getattr(x,'blob_id',None))
    return info.sha,result

def compare(local,remote):
    if remote is None:return 'NEW'
    if remote.get('size')!=local['size']:return 'DIFFERENT'
    if remote.get('sha256'):return 'MATCH' if remote['sha256']==local['sha256'] else 'DIFFERENT'
    if remote.get('git_blob_sha1'):return 'MATCH' if remote['git_blob_sha1']==local['git_blob_sha1'] else 'DIFFERENT'
    return 'UNVERIFIED'

def activation_prefix(remote,model):
    # Preserve a prior HF layout instead of uploading a second 23 GiB copy.
    choices=['cache/activations/','activations/','']
    counts={p:sum(k.startswith(p+model+'/') and '/shards/' in k for k in remote) for p in choices}
    existing=[p for p,n in counts.items() if n]
    if len(existing)>1:raise RuntimeError('Multiple remote activation layouts; resolve explicitly: '+str(counts))
    return existing[0] if existing else choices[0]

def final_status(root):
    p=root.parent/'RLaDS_Qwen3_Final_Audit.zip'
    if not p.is_file():return {'status':'MISSING'}
    with zipfile.ZipFile(p) as z:
        matches=[n for n in z.namelist() if n.endswith('/audit/final_status.json')]
        if len(matches)!=1:raise RuntimeError('Final audit status missing/ambiguous')
        data=json.loads(z.read(matches[0]))
    return {k:data.get(k) for k in ('status','checks_passed','checks_failed','missing_metric_entries','selection_exposure')}

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--model',default='qwen3_8b');p.add_argument('--remote',action='store_true');p.add_argument('--data-repo',default='BAEHYUNWOO/RLaDS-Data');p.add_argument('--representations-repo',default='BAEHYUNWOO/RLaDS-Representations');p.add_argument('--snapshot-sqlite',action='store_true');p.add_argument('--out',type=Path);a=p.parse_args()
    verify_source(ROOT);out=a.out or ROOT.parent/f'RLaDS_Release_Inventory_{time.strftime("%Y%m%d_%H%M%S")}.json';out=out.resolve()
    if out.exists():raise FileExistsError(out)
    repos={'data':a.data_repo,'representations':a.representations_repo};remote={};revisions={}
    if a.remote:
        from huggingface_hub import HfApi
        api=HfApi()
        for k,v in repos.items():revisions[k],remote[k]=remote_index(api,v)
    rows=[];skipped=[];snapshot_root=out.parent/(out.stem+'_sqlite');prefix=activation_prefix(remote.get('representations',{}),a.model)
    audit=final_status(ROOT) if a.model=='qwen3_8b' else {'status':'NOT_APPLICABLE'}
    print('FINAL AUDIT STATUS:',audit,flush=True)
    print('REMOTE ACTIVATION PREFIX:',repr(prefix),flush=True)
    for group,path,rel in candidates(ROOT,a.model):
        source=path
        if group=='representations' and rel.startswith('cache/activations/'):
            rel=prefix+rel.removeprefix('cache/activations/')
        if path.suffix in ('.sqlite','.sqlite3','.db'):
            if not a.snapshot_sqlite:
                skipped.append(dict(path=rel,reason='SQLite requires a standalone consistent backup; rerun with --snapshot-sqlite'));continue
            path=snapshot_sqlite(path,snapshot_root/rel)
        h=hashes(path);status=compare(h,remote[group].get(rel)) if a.remote else 'NOT_CHECKED'
        rows.append(dict(group=group,repo=repos[group],path_in_repo=rel,local_path=str(path),source_path=str(source),status=status,**h))
        print(f'[{status}] {group} {rel} {h["size"]:,}',flush=True)
    report=dict(model=a.model,final_audit_status=audit,activation_remote_prefix=prefix,repositories=repos,remote_revisions=revisions,files=rows,skipped=skipped,remote_only={k:sorted(set(remote[k])-{r['path_in_repo'] for r in rows if r['group']==k}) for k in remote},upload=False,delete=False)
    atomic_json(out,report);print('INVENTORY:',out,'files=',len(rows),'skipped=',len(skipped));print('Remote-only files are never deleted.')
if __name__=='__main__':main()
