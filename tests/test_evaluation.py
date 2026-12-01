import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import pytest
import pandas as pd
from rlads.evaluation import *
from rlads.statistics import paired_ci

def test_state_and_gold():
    assert state('A','answer',True)=='C/AnsA'
    assert state('A','answer',False)=='I/AnsA'
    assert state('U','abstain',True)=='AbsU'
    assert state('U','answer',False)=='AnsU'
    assert state('A','abstain',False)=='AbsA'
    assert state('A','invalid',False)=='Invalid'
    assert not original_success('U',{'response_behavior':'answer','answer_correct':True})
    with pytest.raises(ValueError):state('U','answer',True)

def test_baseline_uses_final_not_success():
    x={'original_success':True,'success':True,'final':False,'delta':-1,'vs_rlads':-1,'correction':False,'damage':True}
    assert baseline_final(x) is False
    with pytest.raises(ValueError):baseline_final(dict(x,delta=0))

def test_priority():
    assert choose_target({'AnsU':True,'AbsA':True})=='AnsU'
    assert choose_target({'AnsU':True,'AbsA':True},'AbsA')=='AbsA'
    assert choose_target({'AnsU':False,'AbsA':False}) is None

def test_bootstrap_constant():
    f=pd.DataFrame({'dataset':['a','a','b','b'],'sample_id':['x','x','y','y']})
    assert paired_ci(f,[1,1,1,1],reps=100)==(100.,100.)
    assert paired_ci(f,[0,0,0,0],reps=100)==(0.,0.)

def test_checkpoint_hash_serialization():
    import hashlib,json
    payload=[('direct','AnsU','id'),'prompt']
    assert digest(payload)==hashlib.sha256(json.dumps(payload,sort_keys=True,ensure_ascii=False).encode()).hexdigest()
