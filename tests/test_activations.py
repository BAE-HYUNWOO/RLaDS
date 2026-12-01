import tempfile,unittest
from pathlib import Path
import numpy as np
from rlads.activations import convert_role,load_activation,verify_shard
class TestShards(unittest.TestCase):
    def test_roundtrip_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp);keys=['a','b','c'];a=np.arange(12,dtype=np.float16).reshape(3,4)
            for i,k in enumerate(keys):np.savez(p/(k+'.npz'),pre=a+i,g_first=a-i)
            r=convert_role(p,keys,2,True);self.assertEqual(r['removed_npz'],3);self.assertEqual(r['shards'],2)
            for i,k in enumerate(keys):np.testing.assert_array_equal(load_activation(p,k,'pre'),a+i);np.testing.assert_array_equal(load_activation(p,k,'g_first'),a-i)
            self.assertEqual(convert_role(p,keys,2,True)['removed_npz'],0)
            with self.assertRaises(ValueError):convert_role(p,keys,3,True)
    def test_corruption(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp);a=np.ones((2,3),dtype=np.float16);np.savez(p/'a.npz',pre=a,g_first=a);convert_role(p,['a'],1,False);f=p/'shards/00000.safetensors';f.write_bytes(f.read_bytes()+b'x')
            with self.assertRaises(ValueError):convert_role(p,['a'],1,True)
            self.assertTrue((p/'a.npz').exists())
