import unittest,sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from rlads.detection import threshold,metric,select_layer,fit_probe,score,partitions,atomic_npz,weight_file

class DetectionTests(unittest.TestCase):
    def test_ties_and_reject_all(self):
        self.assertTrue(np.isposinf(threshold([3,2,1],[0,0,1])))
        self.assertEqual(threshold([3,3,2,1],[1,0,1,0]),2.)
        self.assertEqual(threshold([6,5,4,3,2,1],[1,1,0,1,1,0],['a']*6),2.)
    def test_selection(self):
        a=dict(layer=24,valid=metric([4,3,2,1],[1,1,0,0],3,['a','a','b','b']))
        b={**a,'layer':23};self.assertEqual(select_layer([a,b],'iid')['layer'],23);self.assertEqual(select_layer([a,b],'lodo')['layer'],23)
    def test_fit_both_precisions(self):
        rng=np.random.default_rng(42);x=rng.normal(size=(120,8));y=x[:,0]>0;d=np.array(['a','b']*60)
        for family in ['iid','lodo']:
            w,m=fit_probe(x,y,np.arange(60),np.arange(60,90),np.arange(90,120),d,family)
            self.assertTrue(np.isfinite(score(x,w)).all());self.assertEqual(w['w'].shape,(8,));self.assertEqual(m['valid']['n'],30)
    def test_npz_roundtrip(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'w.npz';atomic_npz(p,w=np.ones(3),b=np.array(0.),mean=np.zeros(3),scale=np.ones(3));np.testing.assert_allclose(score([[1,2,3]],weight_file(p)),[6])
    def test_lodo_partition_no_leak(self):
        reg={'datasets':['a','b'],'parts':{d:{p:[d+p] for p in ['fit','screen','valid']} for d in ['a','b']}}
        labels={d+p:'AnsU' for d in ['a','b'] for p in ['fit','screen','valid']}
        parts,evs=partitions({},labels,{},reg,'lodo','a');self.assertEqual(parts['fit'],['bfit']);self.assertEqual(parts['cal'],['ascreen']);self.assertEqual(evs['lodo_cal'],['afit','avalid'])
if __name__=='__main__':unittest.main()
