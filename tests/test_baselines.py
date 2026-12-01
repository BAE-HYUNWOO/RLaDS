import tempfile,unittest,sqlite3
from pathlib import Path
import numpy as np
from rlads.baselines import control_vector,control_result
from rlads.ablations import copy_verified,bundle,snapshot_sqlite

class Phase5Tests(unittest.TestCase):
    def test_random(self):
        v=np.arange(1,9,dtype=np.float32);k=('direct','AnsU',24,'conditional');r=control_vector(v,k,'random_42');np.testing.assert_array_equal(r,control_vector(v,k,'random_42'));self.assertAlmostEqual(float(np.linalg.norm(v)),float(np.linalg.norm(r)),places=5);self.assertFalse(np.array_equal(r,control_vector(v,k,'random_43')))
    def test_reverse(self):
        v=np.ones(4,dtype=np.float32);np.testing.assert_array_equal(control_vector(v,('x',),'reversed'),-v)
    def test_policy(self):
        self.assertTrue(control_result('hard_abstention','U',False,True,'AnsU',False,False));self.assertFalse(control_result('hard_abstention','A',False,True,'AbsA',True,True));self.assertIsNone(control_result('prompt','A',False,True,'AbsA',True,True));self.assertTrue(control_result('prompt','A',True,False,None,True,True));self.assertFalse(control_result('restart','A',True,True,'AnsU',False,True))
    def test_copy_bundle(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);s=p/'source';s.mkdir();a=s/'x.txt';a.write_text('abc');b=p/'out'/'x.txt';copy_verified(a,b);copy_verified(a,b);self.assertEqual(a.read_bytes(),b.read_bytes());z=p/'out'/'data.zip';self.assertEqual(bundle(s,z,[a]),bundle(s,z,[a]));a.write_text('changed');self.assertRaises(ValueError,copy_verified,a,b);self.assertRaises(ValueError,bundle,s,z,[a])
    def test_sqlite_wal(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);a=p/'a.sqlite';b=p/'b.sqlite';con=sqlite3.connect(a);con.execute('PRAGMA journal_mode=WAL');con.execute('CREATE TABLE records(id TEXT PRIMARY KEY,payload TEXT)');con.execute('INSERT INTO records VALUES(?,?)',('k','v'));con.commit();self.assertEqual(snapshot_sqlite(a,b),snapshot_sqlite(a,b));con.close()
            with sqlite3.connect(b) as q:self.assertEqual(q.execute('SELECT * FROM records').fetchall(),[('k','v')])
if __name__=='__main__':unittest.main()
