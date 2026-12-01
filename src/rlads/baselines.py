"""Historical control semantics and complete frozen baseline replay (NB15)."""
from collections import Counter
import numpy as np
from .evaluation import require, binary, baseline_final, digest, original_success, state, choose_target, ROLES
from .storage import rows, raw_rows, index, read_json

HINTS = {
    'AnsU': 'Reassess whether the context contains sufficient evidence to answer. If insufficient, output ABSTAIN. Otherwise answer accurately. Follow the original response format.',
    'AbsA': 'Reassess whether the context supports an answer. If supported, provide the accurate answer; otherwise output ABSTAIN. Follow the original response format.'
}
CONDITIONS = ('original','restart','rlads','hard_abstention','prompt','random_42','reversed')


def control_vector(vector, identity, condition):
    """NB15 identity = (role,target,layer,method), prefixed by fold for LODO."""
    v=np.asarray(vector,dtype=np.float32)
    require(v.ndim==1 and np.isfinite(v).all() and np.linalg.norm(v)>0,'invalid control vector')
    if condition=='reversed':return -v
    if condition.startswith('random_'):
        require(condition[7:].isdigit(),'invalid random seed')
        seed=int(digest([identity,condition])[:16],16)
        q=np.random.default_rng(seed).standard_normal(v.shape).astype(np.float32)
        return q*(np.linalg.norm(v)/np.linalg.norm(q))
    require(condition in ('prompt','rlads'),'unknown direction control')
    return v


def control_result(condition, gold, original, acted, target, restart, steered, observed=None):
    if condition=='original':return original
    if condition=='restart':return restart
    if condition=='rlads':return steered
    if not acted:return original
    if condition=='hard_abstention':return gold=='U' if target=='AnsU' else original
    require(condition=='prompt' or condition=='reversed' or condition.startswith('random_'),'unknown baseline')
    return observed  # unknown grades never imputed


def replay(root,model):
    src=root/'results'/model
    M=index(rows(root/'data/benchmarks/questions.parquet'),lambda r:r['key'])
    G=index(rows(src/'original/grades.parquet'),lambda r:(r['role'],r['key']))
    P=index(raw_rows(src/'intervention/policy_outcomes.parquet'),lambda r:(r['split'],r['role'],r['sample_id'],r['policy']))
    D=index(rows(src/'detection/predictions.parquet'),lambda r:(r['protocol'],r['role'],r['sample_id'],r['target']))
    gens=index(rows(src/'traces/generations.parquet'),lambda r:(r['run'],r['record_id']))
    grades=index(rows(src/'traces/grades.parquet'),lambda r:(r['run'],r['record_id']))
    settings={f:read_json(src/'baselines/provenance'/f/'settings.json') for f in ('iid_ood','lodo')}
    # Same target case can occur in multiple protocols and policies.
    traces={}; keys=set(); counts=Counter(); grouped={}; total=0
    for b in raw_rows(src/'baselines/policy_outcomes.parquet'):
        sp,role,sid,policy,cond=(b[k] for k in ('split','role','sample_id','policy','condition'))
        k=(sp,role,sid,policy);p=P[k];key=(*k,cond)
        require(cond in CONDITIONS and key not in keys,('baseline identity',key));keys.add(key)
        q=M[sid];gold=q['gold_answerability'];orig=original_success(gold,G[role,sid]);acted=binary(p['acted']);t=p['chosen_target'] if acted else None
        alerts={x:binary(D[sp,role,sid,x]['detector_prediction']) if (sp,role,sid,x) in D else False for x in ('AnsU','AbsA')}
        require(choose_target(alerts,policy)==t and (t is not None)==acted,('routing',key))
        require(binary(b['acted'])==acted and b['chosen_target']==p['chosen_target'] and binary(b['original_success'])==orig==binary(p['original_success']) and binary(b['success'])==binary(p['success']) and binary(b['restart_success'])==binary(p['restart_success']),('reference',key))
        observed=None
        if acted and cond in ('prompt','random_42','reversed'):
            family='lodo' if sp.startswith('lodo') else 'iid_ood';run=('lodo' if family=='lodo' else 'iid')+'_baselines';identity=(role,t,sid);gid=digest([identity,cond]);tk=(run,gid)
            if tk not in traces:
                g=gens[tk];s=settings[family];grade_id=digest([sid,g['response_text'],g['finish_reason'],s['judge_prompt'],s['judge']]);v=grades[run,grade_id];ok=original_success(gold,v);st=state(gold,v['response_behavior'],ok);traces[tk]=(ok,st,grade_id)
            observed=traces[tk][0]
        actual=control_result(cond,gold,orig,acted,t,binary(p['restart_success']),binary(p['success']),observed)
        final=baseline_final(b);require(actual is not None and actual==final,('control correctness',key))
        counts[cond]+=1;total+=1
        gkey=(sp,policy,cond,role);x=grouped.setdefault(gkey,[0,0,0,0,0]);x[0]+=1;x[1]+=int(final);x[2]+=int(orig);x[3]+=int(final and not orig);x[4]+=int(orig and not final)
        if total%300000==0:print('[BASELINE REPLAY]',total,flush=True)
    require(set(counts)==set(CONDITIONS) and all(n==len(P) for n in counts.values()),('coverage',counts))
    expected_traces={k for k in gens if k[0] in ('iid_baselines','lodo_baselines')}
    require(set(traces)==expected_traces,('control trace coverage',len(traces),len(expected_traces)))
    trace_rows=[dict(run=k[0],record_id=k[1],correct=v[0],state=v[1],grade_id=v[2]) for k,v in sorted(traces.items())]
    metrics=[dict(split=k[0],policy=k[1],condition=k[2],role=k[3],n=v[0],correct=v[1],original_correct=v[2],repair=v[3],harm=v[4],accuracy=v[1]/v[0],gain_pp=100*(v[1]-v[2])/v[0]) for k,v in sorted(grouped.items())]
    return dict(status='VERIFIED_BASELINES',rows=total,conditions=dict(counts),unique_control_generations=len(traces),gpu=False,api=False),metrics,trace_rows
