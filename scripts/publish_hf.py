#!/usr/bin/env python3
"""Explicitly publish reviewed inventory to existing private HF repositories.
No remote deletions, no force-push. Verify content and revision before commit.
"""
import argparse,json,sys
from pathlib import Path
from collections import defaultdict
from release_inventory import hashes,remote_index,compare,eligible

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('inventory',type=Path);p.add_argument('--execute',action='store_true');p.add_argument('--confirm-private-data-rights',action='store_true');a=p.parse_args();m=json.loads(a.inventory.read_text());from huggingface_hub import HfApi,CommitOperationAdd
    api=HfApi();groups=defaultdict(list)
    if set(m['remote_revisions'])!=set(m['repositories']):raise ValueError('Remote-verified inventory required')
    for r in m['files']:
        rel=Path(r['path_in_repo']);path=Path(r['local_path'])
        if rel.is_absolute() or '..' in rel.parts or not eligible(rel):raise ValueError('Unsafe path')
        if r['repo']!=m['repositories'][r['group']]:raise ValueError('Repo mismatch')
        groups[r['group']].append(r)
    if a.execute and m.get('model')=='qwen3_8b' and m.get('final_audit_status',{}).get('status') not in ('PASS','PASS_WITH_LIMITATIONS'):raise ValueError('Resolve final audit failure/missing report before publication')
    if a.execute and (not a.confirm_private_data_rights or m.get('skipped')):raise ValueError('Explicit rights review and complete SQLite inventory required')
    for group,rows in groups.items():
        repo=m['repositories'][group];rev,remote=remote_index(api,repo)
        if rev!=m['remote_revisions'][group]:raise RuntimeError('Remote changed; regenerate inventory')
        pending=[]
        for r in rows:
            status=compare(r,remote.get(r['path_in_repo']))
            if status!=r['status']:raise RuntimeError('Inventory status mismatch')
            if status=='MATCH':continue
            if status=='UNVERIFIED':raise RuntimeError('Remote hash unknown; verify before publishing')
            h=hashes(Path(r['local_path']))
            if any(h[k]!=r[k] for k in h):raise RuntimeError('Local file changed: '+r['path_in_repo'])
            pending.append(r)
        print(repo,'changes:',len(pending),'bytes:',sum(x['size'] for x in pending),flush=True)
        if a.execute and pending:
            ops=[CommitOperationAdd(path_in_repo=r['path_in_repo'],path_or_fileobj=r['local_path']) for r in pending]
            result=api.create_commit(repo_id=repo,repo_type='dataset',operations=ops,commit_message='RLaDS frozen reference release',parent_commit=rev)
            print('COMMIT',result.oid,flush=True)
            newrev,new=remote_index(api,repo)
            if newrev!=result.oid or any(compare(r,new.get(r['path_in_repo']))!='MATCH' for r in rows):raise RuntimeError('Post-upload verification failed; retain local data')
            print('VERIFIED',repo,newrev,flush=True)
    if not a.execute:print('DRY RUN — no uploads')
if __name__=='__main__':main()
