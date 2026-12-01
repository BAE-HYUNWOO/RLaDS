"""Paired dataset-stratified cluster bootstrap; preserve all roles per cluster."""
import numpy as np

def paired_ci(frame, delta, cluster='sample_id', reps=2000, seed=42):
    if not reps:return None,None
    rng=np.random.default_rng(seed); num=np.zeros(reps); den=np.zeros(reps)
    for _,g in frame.assign(_delta=np.asarray(delta,dtype=np.int64)).groupby('dataset',sort=True):
        v=g.groupby(cluster,sort=True)._delta.agg(['size','sum']).to_numpy(dtype=np.int64); n=len(v)
        for start in range(0,reps,64):
            stop=min(start+64,reps); ix=rng.integers(0,n,size=(stop-start,n));den[start:stop]+=v[ix,0].sum(1);num[start:stop]+=v[ix,1].sum(1)
    return tuple(float(x) for x in np.quantile(100*num/den,[.025,.975]))
