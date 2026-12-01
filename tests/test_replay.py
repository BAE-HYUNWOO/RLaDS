"""Exercise actual replay logic with small in-memory fixtures; Arrow I/O mocked."""
import sys,json,importlib.util
from pathlib import Path
from collections import defaultdict
import pandas as pd
import pytest

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('paper',ROOT/'analysis/reproduce_paper.py');paper=importlib.util.module_from_spec(spec);spec.loader.exec_module(paper)

def test_full_core_replay(tmp_path,monkeypatch):
    R=paper.ROLES;T=paper.TARGETS;P=paper.PROTOCOLS
    qids=['vA','vU','iA','iU','oA','oU','lA','lU'];qs={q:dict(key=q,dataset='d'+q[0],context_group_hash=q,gold_answerability=q[-1]) for q in qids}
    co={'iid_valid':{'vA','vU'},'iid_test':{'iA','iU'},'ood_zero':{'oA','oU'},'ood_cal':{'oA','oU'},'lodo_zero':{'lA','lU'},'lodo_cal':{'lA','lU'}}
    data=defaultdict(list);model=tmp_path/'results/qwen3_8b';
    def add(path,r):data[str(model/path)].append(r)
    data[str(tmp_path/'data/benchmarks/questions.parquet')]=list(qs.values())
    for r in R:
        for q in qids:
            add('original/grades.parquet',dict(role=r,key=q,gold_answerability=q[-1],response_behavior='abstain' if q[-1]=='A' else 'answer',answer_correct=False))
            add('original/generations.parquet',dict(role=r,key=q,response_text='ABSTAIN' if q[-1]=='A' else 'wrong',input_tokens=10,output_tokens=1))
        for q in co['iid_valid']:add('validation/fixed_role_outcomes.parquet',dict(role=r,sample_id=q,original_correct=False,hard_correct=q[-1]=='U',verified_post_correct=True))
    for sp,ids in co.items():
        for r in R:
            for q in ids:
                au=q[-1];actual='AbsA' if au=='A' else 'AnsU';base=dict(split=sp,role=r,sample_id=q,dataset=qs[q]['dataset'],original_success=False)
                for t in T:
                    truth=actual==t
                    add('detection/predictions.parquet',dict(protocol=sp,role=r,sample_id=q,target=t,heldout='dl' if sp.startswith('lodo') else None,detector_prediction=truth,detector_score=float(truth),threshold=.5,detection_type='TP' if truth else 'TN',original_state=actual,original_success=False))
                if sp=='iid_valid':continue
                target=dict(**base,target=actual,detection_type='TP',steered_behavior='answer' if au=='A' else 'abstain',baseline_behavior='abstain' if au=='A' else 'answer',success=True,restart_success=False,steered_output='ok',baseline_output='wrong')
                add('intervention/target_outcomes.parquet',target)
                if not sp.startswith('lodo'):
                    add('diagnostics/oracle/cases.parquet',dict(**base,target=actual,detection_type='TP',success=True,restart_success=False))
                    add('diagnostics/oracle/target_outcomes.parquet',target)
                for pol in (*T,'joint'):
                    acted=pol in ('joint',actual);p=dict(**base,policy=pol,chosen_target=actual if acted else 'none',acted=acted,both_positive=False,success=acted,restart_success=False)
                    add('intervention/policy_outcomes.parquet',p)
                    for cond in paper.BASELINES:
                        final=acted if cond=='rlads' else acted and au=='U' if cond=='hard_abstention' else False
                        add('baselines/policy_outcomes.parquet',dict(**p,condition=cond,final=final,delta=int(final),vs_rlads=int(final)-int(acted),correction=final,damage=False))
                    if not sp.startswith('lodo'):
                        for cond in ('original','rlads','restart','tp_only_steer','oracle_restart','oracle_steer'):
                            add('diagnostics/oracle/policy_outcomes.parquet',dict(**base,policy=pol,condition=cond,success=acted if cond in ('rlads','tp_only_steer','oracle_steer') else False))
    selection=dict(selection_finalized=True,unresolved=0,best_original=R[0],best_hard=R[0],best_post=R[0]);
    monkeypatch.setattr(paper,'rows',lambda p,*args:iter(data[str(p)]));monkeypatch.setattr(paper,'raw_rows',lambda p:iter(data[str(p)]));monkeypatch.setattr(paper,'registry',lambda *args:{});monkeypatch.setattr(paper,'cohorts',lambda *args:(co,{'lA':'dl','lU':'dl'}));monkeypatch.setattr(paper,'read_json',lambda p:selection if p.name=='fixed_role_selection.json' else {'judge_prompt':'x','judge':'y'});monkeypatch.setattr(pd.DataFrame,'to_parquet',lambda self,*args,**kwargs:None)
    monkeypatch.setattr(paper,'verify_frozen_artifacts',lambda *args:{'historical_vector_hashes_verified':True})
    monkeypatch.setattr(sys,'argv',['reproduce_paper.py','--root',str(tmp_path),'--bootstrap','10'])
    paper.main()
    report=tmp_path/'reports/qwen3_8b';a=json.loads((report/'audit.json').read_text());assert a['status']=='VERIFIED_WITH_LIMITATIONS'
    metrics=pd.read_csv(report/'tables/policy_metrics.csv');m=metrics[(metrics.protocol=='iid_test')&(metrics.policy=='joint')].set_index('method');assert m.loc['rlads','accuracy']==1;assert m.loc['prompt','accuracy']==0;assert m.loc['hard_abstention','accuracy']==.5;assert m.loc['hybrid','accuracy']==1
