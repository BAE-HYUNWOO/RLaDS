import unittest
import numpy as np
from rlads.steering import contrast,pre_erm_direction,fit_pre_erm,fit_sets,apply_last,generate_batch
from rlads.evaluation import choose_target

class SteeringTests(unittest.TestCase):
    def test_conditional_includes_all_answered(self):
        X=np.array([[1,0],[3,0],[9,0],[4,0],[0,5]],np.float32)
        s=np.array(['AbsA','AnsA','AnsA','AnsU','AbsU'])
        np.testing.assert_array_equal(contrast(X,s,'AbsA'),[5,0]);np.testing.assert_array_equal(contrast(X,s,'AnsU'),[-4,5])
    def test_pre_normal(self):
        v=pre_erm_direction(np.array([3.,4.]),np.array([0.,10.],np.float32));np.testing.assert_allclose(v,[-6,-8]);self.assertEqual(v.dtype,np.float32)
    def test_refit(self):
        rng=np.random.default_rng(42);X=rng.normal(size=(50,4)).astype(np.float32);s=np.array(['AbsA']*25+['AnsA']*25);X[:25,0]+=3
        d=contrast(X,s,'AbsA');v=fit_pre_erm(X,s,d);self.assertAlmostEqual(float(np.linalg.norm(v)),float(np.linalg.norm(d)),places=5);self.assertLess(v[0],0)
    def test_fit_only(self):
        iid={'iid_datasets':['a'],'parts':{'a':{'fit':['1'],'screen':['2']}}};lodo={'datasets':['a','b'],'parts':{'a':{'fit':['1']},'b':{'fit':['3']}}}
        self.assertEqual(fit_sets(iid,lodo),{None:{'1'},'a':{'3'},'b':{'1'}})
    def test_joint_priority(self):
        self.assertEqual(choose_target({'AnsU':True,'AbsA':True}), 'AnsU');self.assertEqual(choose_target({'AbsA':True}),'AbsA');self.assertIsNone(choose_target({}))
    def test_policy_missing_not_imputed(self):
        from rlads.intervention import policy_values
        p=policy_values('U',False,{'AnsU':True,'AbsA':True},{},'joint')
        self.assertIsNone(p['rlads_success']);self.assertTrue(p['hard_success']);self.assertTrue(p['hybrid_success']);self.assertEqual(p['chosen_target'],'AnsU')
        p=policy_values('A',False,{'AbsA':True},{'AbsA':{'success':True,'restart_success':False}},'joint')
        self.assertTrue(p['rlads_success']);self.assertTrue(p['hybrid_success']);self.assertFalse(p['hard_success'])
    def test_last_only(self):
        try:import torch
        except ImportError:self.skipTest('torch unavailable')
        h=torch.arange(12,dtype=torch.float32).reshape(2,3,2);v=torch.tensor([[1.,2.],[-3.,4.]])
        z=apply_last(h,v);self.assertTrue(torch.equal(z[:,:-1],h[:,:-1]));self.assertTrue(torch.equal(z[:,-1],h[:,-1]+v))
    def test_prefill_hook_removed(self):
        try:import torch
        except ImportError:self.skipTest('torch unavailable')
        from types import SimpleNamespace
        class Toy(torch.nn.Module):
            def __init__(self):
                super().__init__();self.device=torch.device('cpu');self.block=torch.nn.Identity();self.generation_config=SimpleNamespace(eos_token_id=3);self.seen=[]
            def forward(self,input_ids,**kwargs):
                h=self.block(torch.zeros((*input_ids.shape,2)));self.seen.append(h.detach().clone());logits=torch.zeros((*input_ids.shape,4));logits[...,1]=1;return SimpleNamespace(logits=logits,past_key_values=())
        net=Toy();tok=SimpleNamespace(pad_token_id=0,eos_token_id=3,decode=lambda ids,skip_special_tokens: str(ids))
        out,pre=generate_batch(net,tok,[net.block],[[1,2],[2]],1,[np.array([1.,2.],np.float32)]*2,2.,2,True)
        self.assertTrue(torch.all(net.seen[0][:,:-1]==0));self.assertTrue(torch.all(net.seen[0][:,-1]==torch.tensor([2.,4.])));self.assertTrue(torch.all(net.seen[1]==0));self.assertEqual(len(net.block._forward_hooks),0);self.assertEqual(len(out[0]['generated_token_ids']),2)
if __name__=='__main__':unittest.main()
