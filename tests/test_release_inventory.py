import sqlite3,sys,hashlib
from pathlib import Path
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from release_inventory import compare,hashes,eligible,snapshot_sqlite,activation_prefix

def test_content_hash_comparison(tmp_path):
    p=tmp_path/'x';p.write_bytes(b'abc');h=hashes(p)
    assert h['sha256']==hashlib.sha256(b'abc').hexdigest()
    assert h['git_blob_sha1']==hashlib.sha1(b'blob 3\0abc').hexdigest()
    assert compare(h,h)=='MATCH'
    assert compare(h,{'size':3,'sha256':'x'})=='DIFFERENT'
    assert compare(h,{'size':3})=='UNVERIFIED'
    assert compare(h,None)=='NEW'
    assert not eligible(Path('results/file.sqlite-wal'))
    assert not eligible(Path('results/file.tmp.parquet'))
    assert not eligible(Path('results/.cache/a'))

def test_live_sqlite_backup(tmp_path):
    p=tmp_path/'s.sqlite';db=sqlite3.connect(p);db.execute('pragma journal_mode=WAL');db.execute('create table x(a int)');db.execute('insert into x values(7)');db.commit()
    q=snapshot_sqlite(p,tmp_path/'copy.sqlite')
    with sqlite3.connect(q) as c:assert c.execute('select * from x').fetchall()==[(7,)]
    db.close()

def test_remote_layout():
    assert activation_prefix({'qwen3_8b/direct/shards/00000.json':{}},'qwen3_8b')==''
    assert activation_prefix({'activations/qwen3_8b/direct/shards/00000.json':{}},'qwen3_8b')=='activations/'
    with pytest.raises(RuntimeError):activation_prefix({'qwen3_8b/direct/shards/a':{},'cache/activations/qwen3_8b/direct/shards/a':{}},'qwen3_8b')
