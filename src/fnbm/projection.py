"""Weighted derivative projection in physical coordinates, no normal equations."""
import numpy as np

def fnbm_project_field(solver,field,orders=(0,),weights=None,regularization=0.,parameters=None,x=None):
    x=np.asarray(solver.nodes if x is None else x,float)
    orders=tuple(orders); weights=tuple((1.,)*len(orders) if weights is None else weights)
    if not orders or len(set(orders))!=len(orders) or any(not isinstance(k,int) or k<0 for k in orders) or len(weights)!=len(orders) or not np.all(np.isfinite(weights)) or min(weights)<0 or not any(weights) or not np.isfinite(regularization) or regularization<0: raise ValueError('Invalid projection settings')
    if x.ndim!=1 or not len(x) or not np.all(np.isfinite(x)) or np.any((x<solver.a)|(x>solver.b)): raise ValueError('Invalid projection coordinates')
    params={'load':solver.load,**(parameters or {})}; load=params['load']; _,M,L=solver.fnbm_precompute(x,max(orders),load=load)
    scales=np.asarray(solver.problem.fnbm_field_scales(),float)
    if scales.shape!=(solver.problem.nfields,) or not np.all(np.isfinite(scales)) or np.any(scales<=0): raise ValueError('Invalid field scales')
    values={}
    for k in orders:
        v=field(x,params,k) if callable(field) else (field[k] if isinstance(field,dict) else field if k==0 else None)
        if v is None: raise ValueError(f'Missing projection derivative {k}')
        v=np.asarray(v,float)
        if v.shape!=(len(x),solver.problem.nfields) or not np.all(np.isfinite(v)): raise ValueError(f'Invalid projection field order {k}')
        values[k]=v
    out=[]; diagnostics=[]
    for j in range(solver.problem.nfields):
        factors=[w*(solver.b-solver.a)**k/scales[j] for k,w in zip(orders,weights)]
        A=np.vstack([w*M[k][j].numpy() for k,w in zip(orders,factors)])
        y=np.concatenate([w*(values[k][:,j]-L[k][:,j].numpy()) for k,w in zip(orders,factors)])
        B=np.vstack((A,np.sqrt(regularization)*np.eye(A.shape[1]))) if regularization else A
        z=np.r_[y,np.zeros(A.shape[1])] if regularization else y
        c,_,rank,s=np.linalg.lstsq(B,z,rcond=solver.cfg.fnbm_rcond('projection')); out.append(c)
        diagnostics.append({'field':j,'rank':int(rank),'weighted_rms':float(np.sqrt(np.mean((A@c-y)**2))),'singular_values':s.tolist()})
    solver.projection_diagnostics=diagnostics
    return np.concatenate(out)
