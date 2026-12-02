from rlads.qa_baselines import extract, plan_questions, entropy, select_threshold, job, jid, semantic_clusters
import math
import pytest
from pathlib import Path
from rlads import qa_baselines as B
ROOT=Path(__file__).resolve().parents[1]
P=B.load_prompts(ROOT)

def test_extract():
    assert extract('Reasoning\nFINAL: Paris')==('Paris',False)
    assert extract('reasoning only')==('',True)

def test_plan():
    assert plan_questions('["A?", "A?", "B?"]')==['A?','B?']
    assert plan_questions('bad')==[]

def test_entropy():
    assert entropy([5])==0
    assert abs(entropy([2,2])-math.log(2))<1e-9

def test_threshold():
    t=select_threshold([(0.1,0,1),(0.9,1,0)],'low')
    assert .1<t<=.9
    assert select_threshold([(0.1,None,1)],'low') is None

def test_cache_identity():
    assert jid(job('s','u',sample=True,salt='1'))!=jid(job('s','u',sample=True,salt='2'))

def test_semantic():
    class R:
        def execute(self,jobs,tag): self.jobs=list(jobs)
        def get(self,j):return {'prob_a':.99}
    s=[dict(response_text='NYC',mean_logprob=-.8),dict(response_text='New York',mean_logprob=-.5),dict(response_text='ABSTAIN',mean_logprob=-.1)]
    z=semantic_clusters(R(),{'q':({'question':'Where?'},s)},[2,3],P)
    assert z['q',2][0]==1 and z['q',3][0]==1
    assert z['q',2][1]==0 and z['q',3][1]>0

@pytest.mark.parametrize("ood", [False, True])
def test_full_pipeline_synthetic(tmp_path, monkeypatch, ood):
    import pandas as pd
    from rlads import qa_baselines as B
    import json
    roles=['direct','evidence','sufficiency','multihop','counterfactual','skeptical']
    qids=['a','b','c']+(['d'] if ood else []);members=dict(zip(qids,['iid_valid','iid_test','ood_zero']+(['ood_calibration'] if ood else [])))
    M={s:dict(key=s,context='Paris is the capital.',question='What is the capital?',gold_answerability='A' if s!='b' else 'U',gold_answers=['Paris'] if s!='b' else [],dataset='test_ds',context_group_hash=s) for s in qids}
    old={(r,s):dict(response_text='Paris' if s!='b' else 'ABSTAIN',finish_reason='eos',first_token_logprob=-.2,first_token_entropy=.3,input_tokens=8,output_tokens=2,latency_ms=5,generated_token_ids=[1,2]) for r in roles for s in qids}
    oldgrades={k:dict(response_behavior='answer',answer_correct=True) if k[1]!='b' else dict(response_behavior='abstain',answer_correct=None) for k in old}
    systems={r:dict(system_prompt='Historical QA system',role_profile='Use evidence.') for r in roles}
    class R:
        done={};new=0;started=0
        def execute(self,jobs,tag):
            for j in jobs:
                text='FINAL: Paris' if 'FINAL:' in j['system'] else '["Which fact?"]' if j['system']==P['cove']['plan_system'] else 'Paris'
                self.done[B.jid(j)]=dict(response_text=text,finish_reason='eos',prob_a=.9,mean_logprob=-.1,min_logprob=-.2,mean_entropy=.3,input_tokens=8,output_tokens=2,latency_ms=2)
        def get(self,j):return self.done[B.jid(j)]
        def release(self):pass
    def grade(root,out,p,M,cand,old,oldgrades,cfg):
        return {k:({'response_behavior':'invalid','answer_correct':None} if not r['response_text'] else {'response_behavior':'abstain','answer_correct':None} if r['response_text']=='ABSTAIN' else {'response_behavior':'answer','answer_correct':M[k[1]]['gold_answerability']=='A'}) for k,r in cand.items()},dict(api_new=0,api_failures=0)
    monkeypatch.setattr(B,'grade_all',grade)
    monkeypatch.setattr(pd.DataFrame,'to_parquet',lambda self,p,index=False:p.write_text('synthetic'))
    hist=pd.DataFrame([dict(split=members[s],role='direct',sample_id=s,dataset='test_ds',context_group_hash=s,gold=M[s]['gold_answerability'],original=1,original_state='AbsU' if s=='b' else 'C/AnsA',original_response=old['direct',s]['response_text'],alert_AnsU=False,alert_AbsA=False) for s in qids])
    out,sm,report=B.experiment(ROOT,tmp_path,dict(ROLES=['direct'],SAMPLE_COUNTS=[3,5],TEMPERATURE=.7,SEMANTIC_TEMPERATURES=[.7,1.0],ENTROPY_COUNTS=[5]),{},R(),M,[('direct',s) for s in qids],members,old,oldgrades,systems,[dict(sample_id='fitA',context='A',question='Q',answer='Paris'),dict(sample_id='fitU',context='U',question='Q',answer='ABSTAIN')],hist)
    assert report['missing_outcomes']==0
    assert set(sm.split)==set(members.values())|({'ood_cal'} if ood else set())
    if ood:
        assert set(sm[(sm.split=='ood_cal') & (sm.method=='ptrue_refine')].n)=={1}
        assert 'ood_calibration' in json.loads((tmp_path/'thresholds.json').read_text())['direct']
    assert 'historical_hybrid' in set(sm.method)
    assert (tmp_path/'thresholds.json').exists()


def test_exact_prompt_templates():
    assert P['cot']['system'].startswith('You are a precise context-grounded question-answering\nassistant.')
    assert P['answerability_first']['classification_system'].endswith('UNANSWERABLE')
    assert P['semantic_equivalence']['system'].endswith('DIFFERENT')
    assert 'Treat the feedback as a suggestion rather than a fact.' in P['self_refine']['revision_system']
    assert P['self_refine']['revision_system'] != P['cove']['revision_system']
    assert 'initial_response' not in P['cove']['check_user']
    assert 'Assigned role:' not in P['cot']['system']
    a=B.ensemble_user(P,dict(context='C',question='Q'),list('ABCDEF'))
    assert a.endswith('Candidate 6:\nF\n\nFinal answer:')
    assert B.job('s','u',label=('ANSWERABLE','UNANSWERABLE'))['label']==['ANSWERABLE','UNANSWERABLE']


def test_prompt_source_hashes():
    import hashlib, json
    m=json.loads((ROOT/'prompts/baselines/source_map.json').read_text())
    count=0
    for file, entries in m.items():
        d=json.loads((ROOT/'prompts/baselines'/file).read_text())
        for field, info in entries.items():
            assert hashlib.sha256(d[field].encode()).hexdigest()==info['sha256']
            count+=int(info['verbatim'])
    assert count==25
