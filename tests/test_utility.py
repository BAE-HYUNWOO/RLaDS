import numpy as np
import pandas as pd
from rlads.utility import evaluate, sweep, missing_plan, select_jobs, role_selection, candidate_thresholds


def example():
    return pd.DataFrame(dict(split=['iid_valid']*4,role=['direct']*4,sample_id=['1','2','3','4'],gold=['A','U','A','U'],original=[0,0,1,0],original_state=['AbsA','AnsU','C/AnsA','Invalid'],score_AbsA=[3.,1.,2.,np.nan],score_AnsU=[3.,4.,0.,np.nan],tau_AbsA=[2.]*3+[np.nan],tau_AnsU=[2.]*3+[np.nan],steer_AbsA=[1.,np.nan,0.,np.nan],steer_AnsU=[np.nan,1.,np.nan,np.nan],state_AbsA=['C/AnsA',None,'AbsA',None],state_AnsU=[None,'AbsU',None,None],alert_AbsA=[True,False,True,False],alert_AnsU=[True,True,False,False]))


def test_missing_is_not_wrong_or_keep():
    r=evaluate(example(),2,2,'joint');assert r['missing']==1 and np.isnan(r['accuracy'])
    assert r['accuracy_lower']==.25 and r['accuracy_upper']==.5
    assert r['net']!=r['net']


def test_priority_and_hard_action():
    g=example();r=evaluate(g,2,2,'joint','AbsA');assert r['missing']==0 and r['accuracy']==.5
    r=evaluate(g,2,2,'hybrid','AnsU');assert r['missing']==0 and r['regen']==1 and r['accuracy']==.25
    assert r['coverage']==0 and r['state_missing']==0


def test_no_intervention_keeps_invalid_denominator():
    r=evaluate(example(),np.inf,np.inf);assert r['accuracy']==.25 and r['n']==4 and r['alerts']==0


def test_selection_marks_incomplete_grid():
    grid,selected=sweep(example(),[0.,.5,1.],True,penalties=[0.],budgets=[0.,1.])
    assert (selected.missing==0).all()
    r=selected[(selected.policy=='joint')&(selected.budget==1.)].iloc[0]
    assert not r.search_complete
    assert (selected[selected.budget==0.].alerts==0).all()
    assert not role_selection(selected).empty


def test_plan_and_smoke():
    dirs={('direct',t):dict(layer=24,method='conditional',alpha=2,vector_bytes_sha256='abc') for t in ('AbsA','AnsU')}
    jobs=missing_plan(example(),dirs,[0.,1.],True)
    assert {(r['target'],r['sample_id']) for r in jobs}=={('AbsA','2'),('AnsU','1'),('AnsU','3')}
    M={str(i):dict(dataset='nq',gold_answerability='A' if i%2 else 'U') for i in range(1,5)}
    smoke=select_jobs(jobs,M,'smoke',42,50,200)
    assert {M[r['sample_id']]['gold_answerability'] for r in smoke}=={'A','U'}


def test_retry_only_failed_unattempted():
    from rlads.utility import retry_candidates
    jobs={k:{'sample_id':k} for k in 'abcd'}
    done={'a':{'baseline_token_match':True},'b':{'baseline_token_match':False},'c':{'baseline_token_match':False}}
    assert retry_candidates(jobs,done,{'c':{'baseline_token_match':False}})==[('b',jobs['b'])]


def test_utility_bounds_complete_and_missing():
    from rlads.utility import utility_bounds
    grid,_=sweep(example(),[0.,.5,1.],True,[0.],[1.])
    b,s=utility_bounds(grid,[0.,.1],[0.,1.],['direct'])
    assert (s.missing==0).all()
    assert (s.optimality_gap_upper>=0).all()
    assert np.allclose(b.utility_upper-b.utility_lower,b.missing/b.n)
    assert (s[s.budget==0].optimality_gap_upper==0).all()
    assert (s[s.budget==0].alerts==0).all()


def test_bounds_cross_role_absolute_accuracy():
    from rlads.utility import utility_bounds
    g=example();h=g.copy();h['role']='evidence';h['original']=[1,1,1,1]
    grid,_=sweep(pd.concat([g,h]),[0.,1.],True,[0.],[0.])
    _,s=utility_bounds(grid,[0.],[0.],['direct','evidence'])
    assert s[s.scope=='all_policies'].iloc[0].role=='evidence'


def test_bounds_known_incumbent_and_challenger():
    from rlads.utility import utility_bounds
    # Incomplete candidate may beat complete incumbent by at most 1/4.
    base=dict(role='direct',policy='joint',n=4,original_accuracy=.5,priority='AnsU',tau_absa=2.,tau_ansu=2.)
    grid=pd.DataFrame([dict(base,accuracy=.5,accuracy_lower=.5,accuracy_upper=.5,missing=0,regen=0,alerts=0,intervention_rate=0.),dict(base,accuracy=np.nan,accuracy_lower=.5,accuracy_upper=.75,missing=1,regen=2,alerts=2,intervention_rate=.5)])
    _,s=utility_bounds(grid,[0.,.5],[1.],['direct'])
    g=s[s.scope=='all_policies'].set_index('penalty')
    assert g.loc[0.,'optimality_gap_upper']==.25
    assert g.loc[0.,'challengers']==1
    assert g.loc[.5,'optimality_gap_upper']==0
    assert bool(g.loc[.5,'certified_no_better_candidate'])
