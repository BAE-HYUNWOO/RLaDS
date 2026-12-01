"""PRE-last directions and paired restart, matching notebooks 11–14."""
import gc
import hashlib
import inspect
import time
from concurrent.futures import ThreadPoolExecutor
from collections import defaultdict
import numpy as np
from .activations import load_activation
from .evaluation import require
from .storage import read_json, verify_frozen_artifacts
from .detection import inputs
from .collection import atomic_json


def contrast(H, states, target):
    desired={'AnsU':'AbsU','AbsA':'AnsA'}[target]
    bad=states==target; good=states==desired
    require(bad.any() and good.any(),('missing contrast class',target))
    d=(H[good].mean(0,dtype=np.float64)-H[bad].mean(0,dtype=np.float64)).astype(np.float32)
    require(np.isfinite(d).all() and np.linalg.norm(d)>0,'invalid contrast')
    return d


def pre_erm_direction(w,d):
    w=np.asarray(w,dtype=np.float64)
    require(w.shape==d.shape and np.isfinite(w).all() and np.linalg.norm(w)>0,'invalid PRE normal')
    return (-w/np.linalg.norm(w)*np.linalg.norm(d)).astype(np.float32)


def fit_pre_erm(H,states,d,seed=42):
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import SGDClassifier
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=2):
        sc=StandardScaler().fit(H)
        clf=SGDClassifier(loss='log_loss',alpha=.003,max_iter=250,tol=.002,average=True,class_weight='balanced',random_state=seed).fit(sc.transform(H),states=='AbsA')
    w=clf.coef_.ravel().astype(np.float64)/sc.scale_
    return pre_erm_direction(w,d)


def direction_index(root,model):
    entries=read_json(root/'artifacts'/model/'directions/registry.json')
    out={}
    for r in entries:
        k=(r.get('fold'),r['role'],r['target'])
        require(k not in out,('duplicate direction',k))
        with np.load(root/r['vector_file'],allow_pickle=False) as z:v=z[r['vector_key']].copy()
        require(v.ndim==1 and v.dtype==np.float32 and np.isfinite(v).all() and np.linalg.norm(v)>0,('vector',k))
        require(hashlib.sha256(v.tobytes()).hexdigest()==r['vector_bytes_sha256'],('vector hash',k))
        out[k]=(r,v)
    return out


def fit_sets(iid,lodo):
    def pool(reg,ds):return {k for d in ds for k in reg['parts'][d]['fit']}
    return {None:pool(iid,iid['iid_datasets']),**{h:pool(lodo,[d for d in lodo['datasets'] if d!=h]) for h in lodo['datasets']}}


def replay(root,model,roles,workers=4,refit_pre=False):
    """Recompute all contrasts and IID AbsA from historical normal. LODO PRE refit opt-in."""
    verify_frozen_artifacts(root,model)
    D=direction_index(root,model); details=[]
    # Historical IID PRE normal is stored in the selected AbsA pilot archive.
    old=root/'results/intervention/absa_expansion/53513683ca93f8953ada10de/pre_probes.npz'
    # Optional after source archival: the identical migrated artifact takes precedence.
    migrated=root/'artifacts'/model/'directions/candidates/absa_pre_probes.npz'
    probe_path=migrated if migrated.is_file() else old
    probes={}
    if probe_path.is_file():
        with np.load(probe_path,allow_pickle=False) as z:probes={k:z[k].copy() for k in z.files}
    for role in roles:
        M,G,labels,iid,lodo,act,_=inputs(root,model,role)
        sets=fit_sets(iid,lodo)
        for fold,ks in sets.items():
            reg=iid if fold is None else lodo
            eval_keys=({k for d in iid['iid_datasets'] for k in iid['parts'][d]['screen']+iid['parts'][d]['valid']+iid['parts'][d]['test']} | {k for d in iid['ood_datasets'] for part in iid['parts'][d].values() for k in part}) if fold is None else {k for part in reg['parts'][fold].values() for k in part}
            require(not ({M[k]['context_group_hash'] for k in ks}&{M[k]['context_group_hash'] for k in eval_keys}),('fit leakage',fold))
        keys=sorted(k for k in set().union(*sets.values()) if labels[k]!='Invalid')
        layers=sorted({r['layer'] for (f,rr,t),(r,v) in D.items() if rr==role})
        def load(k):
            return load_activation(act,k,'pre')[np.array(layers)-1].astype(np.float32)
        with ThreadPoolExecutor(max_workers=workers) as ex:
            X=np.stack(list(ex.map(load,keys)))
        require(np.isfinite(X).all(),'nonfinite PRE')
        states=np.array([labels[k] for k in keys])
        for fold,ks in sets.items():
            mask=np.array([k in ks for k in keys])
            for target in ('AnsU','AbsA'):
                r,v=D[fold,role,target]; H=X[mask,layers.index(r['layer']),:]; s=states[mask]
                d=contrast(H,s,target); computed=None; mode='historical_hash_only'
                if target=='AnsU':computed=d;mode='contrast_recomputed'
                elif refit_pre:computed=fit_pre_erm(H,s,d);mode='pre_erm_refit'
                elif fold is None and f'{role}_{target}_{r["layer"]}' in probes:
                    p=probes[f'{role}_{target}_{r["layer"]}'];require(p.shape==(v.size+4,),'probe schema')
                    require(np.isclose(np.linalg.norm(d),p[-1],rtol=1e-6),'contrast norm mismatch')
                    computed=pre_erm_direction(p[:-4],d);mode='historical_normal_recomputed'
                row=dict(role=role,fold=fold,target=target,layer=r['layer'],mode=mode,n_fit=int(mask.sum()),n_error=int((s==target).sum()),max_abs_error=None,bitwise_equal=None,allclose=None)
                if computed is not None:
                    row.update(max_abs_error=float(np.max(np.abs(computed-v))),bitwise_equal=computed.tobytes()==v.tobytes(),allclose=bool(np.allclose(computed,v,atol=1e-5,rtol=1e-5)))
                details.append(row)
        print('[DIRECTION]',role, len(details), 'checked',flush=True)
        del X
    errors=[r for r in details if r['allclose'] is False]
    summary=dict(status='VERIFIED_REPLAY' if not errors else 'REPLAY_MISMATCH',model=model,roles=list(roles),vectors=len(details),recomputed=sum(r['allclose'] is not None for r in details),hash_only=sum(r['allclose'] is None for r in details),bitwise_equal=sum(r['bitwise_equal'] is True for r in details),mismatches=len(errors),max_abs_error=max((r['max_abs_error'] for r in details if r['max_abs_error'] is not None),default=None),training=refit_pre,gpu=False,api=False)
    out=root/'reports'/model/'direction_replay.json';atomic_json(out,{'summary':summary,'details':details})
    require(not errors,('direction replay mismatch',out))
    return summary


def apply_last(hidden,delta):
    """No modification of padding, earlier prompt tokens, or later decode states."""
    require(hidden.ndim==3 and delta.shape==(hidden.shape[0],hidden.shape[-1]),'steering shape')
    out=hidden.clone();out[:,-1]=(hidden[:,-1].float()+delta).to(hidden.dtype)
    return out


def generate_batch(model,tok,blocks,ids,layer,vectors,alpha,max_new_tokens=64,observe=False,method='conditional'):
    """Original left-padded KV restart with one prefill-only hook."""
    import torch
    require(1<=layer<=len(blocks) and len(ids)>0 and max_new_tokens>0,'invalid generation config')
    B=len(ids);L=max(map(len,ids));dev=model.device
    eos=model.generation_config.eos_token_id or tok.eos_token_id;EOS=set(eos if isinstance(eos,(list,tuple)) else [eos]);require(None not in EOS,'EOS unavailable')
    PAD=tok.pad_token_id if tok.pad_token_id is not None else next(iter(EOS))
    x=torch.tensor([[PAD]*(L-len(a))+a for a in ids],device=dev);mask=torch.tensor([[0]*(L-len(a))+[1]*len(a) for a in ids],device=dev)
    pos=(mask.cumsum(1)-1).clamp_min(0)
    vec=None if alpha==0 else torch.as_tensor(np.stack(vectors)*alpha,device=dev,dtype=torch.float32)
    extra={'logits_to_keep':1} if 'logits_to_keep' in inspect.signature(model.forward).parameters else ({'num_logits_to_keep':1} if 'num_logits_to_keep' in inspect.signature(model.forward).parameters else {})
    seen=[];pre=[];applied=np.zeros(B,dtype=float)
    def hook(m,inp,out):
        h=out[0] if isinstance(out,(tuple,list)) else out
        require(h.shape[:2]==(B,L),'hook shape');seen.append(1)
        if observe:pre.append(h[:,-1].detach().float().cpu().numpy())
        if vec is None:return out
        applied[:]=vec.norm(dim=1).cpu().numpy();h=apply_last(h,vec)
        return (h,*out[1:]) if isinstance(out,tuple) else [h,*out[1:]] if isinstance(out,list) else h
    handle=blocks[layer-1].register_forward_hook(hook);t0=time.perf_counter()
    try:
        with torch.inference_mode():out=model(input_ids=x,attention_mask=mask,position_ids=pos,use_cache=True,return_dict=True,**extra)
    finally:handle.remove()
    require(len(seen)==1,'prefill hook must run once')
    emitted=[[] for _ in ids];finished=[False]*B
    with torch.inference_mode():
        for step in range(max_new_tokens):
            nxt=out.logits[:,-1].argmax(-1)
            for i,v in enumerate(nxt.tolist()):
                if not finished[i]:emitted[i].append(v);finished[i]=v in EOS
            if all(finished) or step+1==max_new_tokens:break
            past=out.past_key_values;del out
            mask=torch.cat([mask,torch.ones((B,1),device=dev,dtype=mask.dtype)],1)
            out=model(input_ids=nxt[:,None],attention_mask=mask,position_ids=(mask.sum(1)-1)[:,None],past_key_values=past,use_cache=True,return_dict=True,**extra)
    if dev.type=='cuda':torch.cuda.synchronize()
    elapsed=(time.perf_counter()-t0)*1000
    return [dict(response_text=tok.decode(a,skip_special_tokens=True),raw_output=tok.decode(a,skip_special_tokens=False),generated_token_ids=a,finish_reason='eos' if done else 'length',input_tokens=len(ids[i]),output_tokens=len(a),steering_alpha=float(alpha),steering_vector_norm=float(applied[i]),boundary_clipped=False,method=method,batch_size=B,batch_latency_ms=elapsed,amortized_latency_ms=elapsed/B) for i,(a,done) in enumerate(zip(emitted,finished))],pre
