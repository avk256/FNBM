"""Dense least-squares correctors, without normal equations."""
import numpy as np
from scipy.optimize import least_squares

def fnbm_equilibrate(J,r,row=True,column=True,row_min=1e-4,row_max=1e4,floor=1e-10):
    dr=np.clip(1/np.maximum(np.linalg.norm(J,axis=1),floor),row_min,row_max) if row else np.ones(J.shape[0])
    A=dr[:,None]*J
    dc=1/np.maximum(np.linalg.norm(A,axis=0),floor) if column else np.ones(J.shape[1])
    return A*dc,dr*r,dc

def fnbm_correct(fun,jac,c,cfg,linear=False,iterations=None,physical_fun=None,diagnostics=None):
    log=diagnostics if diagnostics is not None else []
    method=cfg.corrector_method; n=cfg.max_nfev if iterations is None else iterations
    if linear or method=='linear_lstsq':
        if not linear: raise ValueError('linear_lstsq requires a linear problem')
        z=np.zeros_like(c); J=jac(z); v,_,rank,s=np.linalg.lstsq(J,-fun(z),rcond=cfg.fnbm_rcond("corrector")); log.append({'iteration':1,'rank':int(rank),'singular_values':s.tolist(),'column_norms':np.linalg.norm(J,axis=0).tolist(),'stop':'linear_lstsq'}); return v,1
    if method in ('trust_region','levenberg_marquardt'):
        res=least_squares(fun,c,jac=jac,max_nfev=n,method='lm' if method=='levenberg_marquardt' else 'trf',ftol=1e-12,xtol=1e-12,gtol=1e-12)
        log.append({'evaluations':int(res.nfev),'stop':str(res.message),'status':int(res.status),'optimality':float(res.optimality)})
        return res.x,res.nfev
    objective=physical_fun or fun
    v=np.array(c,float,copy=True)
    for k in range(n):
        r=fun(v); J=jac(v)
        if not np.all(np.isfinite(r)) or not np.all(np.isfinite(J)): raise ValueError('Nonfinite residual/Jacobian')
        A,b,dc=fnbm_equilibrate(J,r,cfg.row_equilibration or method=='equilibrated_gauss_newton',cfg.column_equilibration or method=='equilibrated_gauss_newton',cfg.row_scale_min,cfg.row_scale_max,cfg.column_norm_floor)
        mu=0. if method=='gauss_newton' else cfg.damping
        if mu: A=np.vstack((A,np.sqrt(mu)*np.diag(dc))); b=np.r_[b,np.zeros(len(v))]
        z,_,rank,s=np.linalg.lstsq(A,-b,rcond=cfg.fnbm_rcond("corrector")); delta=dc*z
        item={'iteration':k+1,'rank':int(rank),'singular_values':s.tolist(),'jacobian_singular_values':np.linalg.svd(J,compute_uv=False).tolist(),'column_norms':np.linalg.norm(J,axis=0).tolist(),'damping':float(mu),'step_norm':float(np.linalg.norm(delta)),'residual_norm':float(np.linalg.norm(objective(v)))}; log.append(item)
        if np.linalg.norm(delta)<=1e-12*(1+np.linalg.norm(v)): item["stop"]="small_step"; break
        norm=np.linalg.norm(objective(v)); accepted=False
        for i in range(cfg.max_backtracking+1 if cfg.line_search else 1):
            trial=v+delta*0.5**i; rr=objective(trial)
            if np.all(np.isfinite(rr)) and np.linalg.norm(rr)<norm:
                v=trial; accepted=True; item.update(alpha=0.5**i,backtracking=i); break
        if not accepted: item["stop"]="line_search_failed"; break
        if k==n-1: item["stop"]="budget_exhausted"
    return v,k+1
