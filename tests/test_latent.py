import numpy as np
from rlads.latent import metrics, label, probe_families, select_keys

def test_metrics():
    r=metrics([True,False,True,False],[.9,.8,.7,.1],[True,True,False,False])
    assert (r['tp'],r['fp'],r['fn'],r['tn'])==(1,1,1,1)
    assert r['auroc']==.75

def test_labels():
    assert label({'gold_answerability':'U'},{'response_behavior':'abstain'})=='AbsU'
    assert label({'gold_answerability':'A'},{'response_behavior':'invalid'})=='Invalid'

def test_probes():
    rng=np.random.default_rng(42); labels=np.tile(['AnsA','AbsA','AnsU','AbsU'],30)
    X=np.eye(4)[np.arange(120)%4]+rng.normal(0,.1,(120,4)); fit=np.arange(120)<80
    result=probe_families(X,labels,fit,42)
    assert len(result)==12
    for v in result.values(): assert v.shape==(120,) and np.all((v>=0)&(v<=1))
    assert np.allclose(result['AbsA','unified_mismatch'],result['AnsU','unified_mismatch'])

def test_split():
    M={str(i):{'gold_answerability':'A' if i%2 else 'U'} for i in range(30)}
    iid={'iid_datasets':['a'],'parts':{'a':{p:[str(i) for i in range(j,j+10)] for p,j in [('fit',0),('screen',10),('valid',20)]}}}
    a=select_keys(M,iid,'smoke',42,{'fit':2,'screen':2,'valid':2})
    assert all(len(v)==4 for v in a.values()) and a==select_keys(M,iid,'smoke',42,{'fit':2,'screen':2,'valid':2})

def test_random_bounds():
    import pandas as pd
    from rlads.latent import random_gating
    g=pd.DataFrame(dict(sample_id=list('abcd'),original=[1,0,1,0],gold=['A','U','U','A'],score_AbsA=[2,1,0,0],score_AnsU=[0,2,0,0],steer_AbsA=[1,np.nan,0,np.nan]))
    r=random_gating(g,2,2,42,20)
    assert len(r)==21 and (r.hard==1).all() and (r.regen==1).all()
    assert r.iloc[0].accuracy==.75 and (r.accuracy_upper>=r.accuracy_lower).all()
