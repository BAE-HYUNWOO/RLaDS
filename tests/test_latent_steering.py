import numpy as np
import pandas as pd
from rlads.latent_steering import unit,fit_vectors,summarize,cohort

def test_unit_and_methods():
    rng=np.random.default_rng(42); X=rng.normal(size=(80,8)); y=np.repeat(['AnsA','AbsA','AnsU','AbsU'],20)
    for target in ('AbsA','AnsU'):
        v=fit_vectors(X,y,target,42)
        assert len(v)==3 and all(np.isclose(np.linalg.norm(x),1) for x in v.values())

def test_paired_current_baseline():
    f=pd.DataFrame([dict(role='direct',sample_id='x',target='control',state='AnsU',correct=0,historical_token_match=False),dict(role='direct',sample_id='x',target='AnsU',state='AbsU',correct=1,historical_token_match=False,scope='shared',timing='pre',method='conditional_mean',alpha=1)])
    C=[dict(role='direct',sample_id='x',historical_state='AbsU')]
    a=pd.DataFrame([dict(role='direct',sample_id='x',target='AnsU',alert=True)])
    s,d=summarize(f,C,a)
    assert s.loc[s.selection=='oracle_current','repair'].iloc[0]==1
    assert s.loc[s.selection=='oracle_historical','n'].iloc[0]==0
    assert s.loc[s.selection=='historical_detector','net'].iloc[0]==1
