"""State and outcome definitions from the original RLaDS notebooks."""
import hashlib
import json
import math
from collections import Counter

ROLES = ('direct','evidence','sufficiency','multihop','counterfactual','skeptical')
TARGETS = ('AnsU','AbsA')
STATES = ('C/AnsA','I/AnsA','AbsA','AnsU','AbsU','Invalid')
CORRECT = {'C/AnsA','AbsU'}
ANSWER = {'C/AnsA','I/AnsA','AnsU'}

def require(condition, message):
    if not condition:
        raise ValueError(str(message))

def binary(v):
    if isinstance(v,(bool,int,float)) and v in (0,1):
        return bool(v)
    raise ValueError(f'Invalid binary value: {v!r}')

def state(a, behavior, ok):
    require(a in ('A','U'), ('answerability',a))
    ok = binary(ok)
    if behavior == 'invalid': s = 'Invalid'
    elif behavior == 'abstain': s = 'Abs'+a
    elif behavior == 'answer': s = ('C/AnsA' if ok else 'I/AnsA') if a=='A' else 'AnsU'
    else: raise ValueError(('behavior',behavior))
    require((s in CORRECT)==ok, ('state/correctness',a,behavior,ok))
    return s

def original_success(a, grade):
    b=grade['response_behavior']
    return (a=='A' and b=='answer' and grade['answer_correct'] is True) or (a=='U' and b=='abstain')

def coarse(s):
    return 'AnsA' if s in ('C/AnsA','I/AnsA') else s

def digest(x):
    # EXACT original checkpoint serialization: do not use compact separators.
    return hashlib.sha256(json.dumps(x,sort_keys=True,ensure_ascii=False).encode()).hexdigest()

def baseline_final(row):
    """NB15: success is inherited RLaDS correctness, final is condition outcome."""
    final=binary(row['final']); orig=binary(row['original_success']); rlads=binary(row['success'])
    require(row['delta']==int(final)-int(orig), 'baseline delta mismatch')
    require(row['vs_rlads']==int(final)-int(rlads), 'baseline comparison mismatch')
    require(binary(row['correction'])==(final and not orig), 'baseline repair mismatch')
    require(binary(row['damage'])==(orig and not final), 'baseline harm mismatch')
    return final

def choose_target(alerts, policy='joint'):
    if policy=='joint': return next((t for t in TARGETS if alerts.get(t,False)),None)
    require(policy in TARGETS, ('policy',policy))
    return policy if alerts.get(policy,False) else None

def ratio(n,d): return n/d if d else None
