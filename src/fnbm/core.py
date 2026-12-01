"""Fixed neural basis collocation on a one-dimensional interval; vector/mixed fields."""
from dataclasses import dataclass, asdict, replace
from pathlib import Path
import json
import numpy as np
import torch
from scipy.optimize import least_squares

D = torch.float64

def fnbm_rms(a):
    return float(np.sqrt(np.mean(np.asarray(a)**2)))

@dataclass(frozen=True)
class FNBMConfig:
    seed: int = 42
    raw_features: int = 36
    keep_features: int = 20
    scales: tuple = (0.5, 1., 2., 4.)
    dictionary: str = 'multiscale'
    family: str = 'tanh'
    input_mode: str = 'x'
    local_centers: tuple = (0.2, 0.5, 0.8)
    local_sigma: float = 0.2
    enrichment_centers: tuple = ()
    enrichment_sigma: float = 0.08
    svd_rcond: float = 1e-9
    derivative_weight: float = 1.
    reference_points: int = 100
    collocation: int = 80
    selection_points: int = 127
    holdout_points: int = 151
    cluster_centers: tuple = ()
    cluster_fraction: float = 0.25
    max_nfev: int = 80
    ridge: float = 0.
    continuation: str = 'petrov_tangent'
    max_step: float = 0.5
    min_step: float = 1e-5
    step_growth: float = 1.4
    step_shrink: float = 0.5
    max_retries: int = 14
    residual_tol: float = 1e-3
    bc_tol: float = 1e-8
    solution_step: float = 0.25
    locked: tuple = ()

    def __post_init__(self):
        if not (0 < self.keep_features <= self.raw_features and self.reference_points >= 2 and self.collocation >= 2 and self.selection_points >= 2 and self.holdout_points >= 2):
            raise ValueError('Invalid basis/grid dimensions')
        if not (0 < self.min_step <= self.max_step and 0 < self.step_shrink < 1 and self.step_growth >= 1 and self.residual_tol > 0 and self.bc_tol > 0 and self.max_nfev > 0 and self.max_retries > 0):
            raise ValueError('Invalid solver configuration')
        if self.dictionary not in ('single','multiscale','local_pou','multiscale_local') or self.family not in ('tanh','mixed','sin') or self.input_mode not in ('x','radial') or self.continuation not in ('fixed_load','petrov_tangent','solution_controlled'):
            raise ValueError('Unknown configuration mode')
        if not self.scales or min(self.scales)<=0 or self.local_sigma<=0 or self.enrichment_sigma<=0 or self.ridge<0 or self.svd_rcond<=0 or self.derivative_weight<0 or not 0<=self.cluster_fraction<1:
            raise ValueError('Invalid basis settings')
        if self.dictionary in ('local_pou','multiscale_local') and not self.local_centers:
            raise ValueError('Local centers required')
        if set(self.locked)-set(asdict(self)):
            raise ValueError('Unknown locked field')

    def fnbm_save(self,path):
        Path(path).write_text(json.dumps(asdict(self),indent=2))

    @classmethod
    def fnbm_load(cls,path):
        d=json.loads(Path(path).read_text())
        for k,v in d.items():
            if isinstance(v,list): d[k]=tuple(v)
        return cls(**d)

class FNBMBasis:
    def __init__(self,cfg):
        self.cfg=cfg
        rng=np.random.default_rng(cfg.seed)
        scales=cfg.scales if cfg.dictionary in ('multiscale','multiscale_local') else cfg.scales[:1]
        centers=cfg.local_centers if cfg.dictionary in ('local_pou','multiscale_local') else (None,)
        groups=[(s,c,False) for c in centers for s in scales]+[(scales[-1],c,True) for c in cfg.enrichment_centers]
        if len(groups)>cfg.raw_features: raise ValueError('Too many dictionary groups')
        self.groups=[]
        for i,(scale,center,extra) in enumerate(groups):
            n=cfg.raw_features//len(groups)+(i<cfg.raw_features%len(groups))
            w=rng.normal(0,scale,(1 if cfg.input_mode=='x' else 2,n)); b=rng.uniform(-2,2,n)
            self.groups.append((torch.tensor(w,dtype=D),torch.tensor(b,dtype=D),center,extra))
        x=torch.linspace(0,1,cfg.reference_points,dtype=D)
        H,Hx=self.fnbm_raw_derivatives(x,1)
        gamma=cfg.derivative_weight*torch.sqrt(torch.mean(H**2))/torch.sqrt(torch.mean(Hx**2)).clamp_min(1e-30)
        A=torch.cat((H,gamma*Hx)); _,S,Vh=torch.linalg.svd(A,full_matrices=False)
        rank=int((S>S[0]*cfg.svd_rcond).sum()); self.m=min(cfg.keep_features,rank)
        if self.m<1: raise ValueError('Empty basis')
        V=Vh[:self.m].T; F=H@V; Fx=Hx@V
        scale=torch.sqrt(torch.mean(F**2,0)+cfg.derivative_weight**2*torch.mean(Fx**2,0)).clamp_min(1e-12)
        self.V=(V/scale).detach(); self.singular_values=S.detach().numpy(); self.rank=rank

    def fnbm_raw(self,x):
        x=x.reshape(-1,1); z=x if self.cfg.input_mode=='x' else torch.cat((x,x*x),1)
        centers=self.cfg.local_centers
        local=torch.softmax(-0.5*((x-torch.tensor(centers,dtype=D))/self.cfg.local_sigma)**2,dim=1) if centers else None
        out=[]
        for w,b,c,extra in self.groups:
            t=z@w+b; f=torch.tanh(t) if self.cfg.family=='tanh' else torch.sin(t) if self.cfg.family=='sin' else torch.cat((torch.tanh(t[:,:t.shape[1]//2]),torch.sin(t[:,t.shape[1]//2:])),1)
            if extra: f=f*torch.exp(-0.5*((x-c)/self.cfg.enrichment_sigma)**2)
            elif c is not None: f=f*local[:,centers.index(c):centers.index(c)+1]
            out.append(f)
        return torch.cat(out,1)

    @staticmethod
    def fnbm_differentiate(fn,x,order):
        x=torch.as_tensor(x,dtype=D).reshape(-1).detach().requires_grad_(True)
        H=fn(x); out=[H.detach()]
        for _ in range(order):
            H=torch.stack([torch.autograd.grad((H[:,j]+0*x).sum(),x,create_graph=True)[0] for j in range(H.shape[1])],1)
            out.append(H.detach())
        return out

    def fnbm_raw_derivatives(self,x,order):
        return self.fnbm_differentiate(self.fnbm_raw,x,order)

    def fnbm_features(self,x,order=0,transform=None):
        def fn(t):
            H=self.fnbm_raw(t)@self.V
            return H if transform is None else H*transform(t).reshape(-1,1)
        return self.fnbm_differentiate(fn,x,order)

class FNBMProblem:
    """Override residual(x, fields, load), BC and trial functions. x in physical coordinates.
    fields[k] has shape (n, nfields), k is derivative order. Torch operations only.
    """
    interval=(0.,1.)
    nfields=1
    order=2
    linear=False
    def fnbm_mask(self,s,field): return torch.ones_like(s)
    def fnbm_lift(self,s,field): return torch.zeros_like(s)
    def fnbm_residual(self,x,fields,load): raise NotImplementedError
    def fnbm_bc(self,x,fields,load): return torch.empty(0,dtype=D)
    def fnbm_admissible(self,x,fields,load): return True
    def fnbm_initial(self,x,load): return np.zeros((len(x),self.nfields))

class FNBM:
    def __init__(self,problem,config=None):
        self.problem=problem; self.cfg=config or FNBMConfig(); self.WORKING_CFG=self.cfg
        self.basis=FNBMBasis(self.cfg); self.trace=[]; self.stages=[]; self.history=[]
        self.a,self.b=problem.interval
        if self.b<=self.a: raise ValueError('Invalid interval')
        self.nodes=self.fnbm_nodes('train'); self.selection=self.fnbm_nodes('selection'); self.holdout=self.fnbm_nodes('holdout')
        self.cache={k:self.fnbm_precompute(x) for k,x in [('train',self.nodes),('selection',self.selection),('holdout',self.holdout),('bc',np.array([self.a,self.b]))]}
        self.c=np.zeros(self.basis.m*problem.nfields); self.load=0.

    def fnbm_nodes(self,kind):
        n={'train':self.cfg.collocation,'selection':self.cfg.selection_points,'holdout':self.cfg.holdout_points}[kind]
        offset={'train':0.5,'selection':0.391,'holdout':0.731}[kind]
        s=(np.arange(n)+offset)/n
        if kind=='train' and self.cfg.cluster_centers:
            for c in self.cfg.cluster_centers:
                q=(np.arange(max(2,int(n*self.cfg.cluster_fraction)))+.5)/max(2,int(n*self.cfg.cluster_fraction))
                s=np.r_[s,np.clip(c+(q-.5)*self.cfg.enrichment_sigma*4,1e-8,1-1e-8)]
            s=np.unique(s)
        x=self.a+(self.b-self.a)*s
        if kind=='holdout':
            other=np.r_[self.fnbm_nodes('train'),self.fnbm_nodes('selection')]
            for i in range(len(x)):
                while np.min(np.abs(other-x[i]))<1e-12: x[i]+=1e-10*(self.b-self.a)
        return x

    def fnbm_precompute(self,x,order=None):
        s=(np.asarray(x)-self.a)/(self.b-self.a); p=self.problem; M=[]; L=[]; order=p.order if order is None else order
        for j in range(p.nfields):
            M.append(self.basis.fnbm_features(s,order,lambda t,j=j:p.fnbm_mask(t,j)))
            L.append(self.basis.fnbm_differentiate(lambda t,j=j:p.fnbm_lift(t,j).reshape(-1,1),s,order))
        return torch.as_tensor(x,dtype=D),[torch.stack([m[k] for m in M],1)/(self.b-self.a)**k for k in range(order+1)],[torch.cat([l[k] for l in L],1)/(self.b-self.a)**k for k in range(order+1)]

    def fnbm_fields(self,c,cache):
        _,M,L=cache; C=c.reshape(self.problem.nfields,self.basis.m)
        return [torch.einsum('nfm,fm->nf',m,C)+l for m,l in zip(M,L)]

    def fnbm_residual(self,c,load,kind='train'):
        cache=self.cache[kind]; bc=self.cache['bc']; c=torch.as_tensor(c,dtype=D)
        r=self.problem.fnbm_residual(cache[0],self.fnbm_fields(c,cache),load).reshape(-1)
        b=self.problem.fnbm_bc(bc[0],self.fnbm_fields(c,bc),load).reshape(-1)
        return torch.cat((r,b))

    def fnbm_jacobian(self,c,load,kind='train'):
        c=torch.as_tensor(c,dtype=D)
        return torch.func.jacfwd(lambda v:self.fnbm_residual(v,load,kind))(c).detach().numpy()

    def fnbm_metrics(self,c,load,kind='holdout'):
        r=self.fnbm_residual(c,load,kind).detach().numpy(); bc=self.cache['bc']; b=self.problem.fnbm_bc(bc[0],self.fnbm_fields(torch.as_tensor(c,dtype=D),bc),load).detach().numpy()
        return {'rms':fnbm_rms(r),'max':float(np.max(np.abs(r))),'bc_max':float(np.max(np.abs(b))) if b.size else 0.}

    def fnbm_project(self,values,x=None):
        cache=self.cache['train'] if x is None else self.fnbm_precompute(x); _,M,L=cache
        return np.concatenate([np.linalg.lstsq(M[0][:,j,:].numpy(),np.asarray(values)[:,j]-L[0][:,j].numpy(),rcond=self.cfg.svd_rcond)[0] for j in range(self.problem.nfields)])

    def fnbm_correct(self,c,load):
        def fun(v):
            r=self.fnbm_residual(v,load).detach().numpy()
            return np.r_[r,np.sqrt(self.cfg.ridge)*v] if self.cfg.ridge else r
        def jac(v):
            J=self.fnbm_jacobian(v,load)
            return np.vstack((J,np.sqrt(self.cfg.ridge)*np.eye(len(v)))) if self.cfg.ridge else J
        if self.problem.linear:
            z=np.zeros_like(c); result=np.linalg.lstsq(jac(z),-fun(z),rcond=self.cfg.svd_rcond)[0]
        else:
            result=least_squares(fun,c,jac=jac,max_nfev=self.cfg.max_nfev,ftol=1e-12,xtol=1e-12,gtol=1e-12).x
        return result

    def fnbm_tangent(self,c,load):
        J=self.fnbm_jacobian(c,load); h=1e-5*max(1,abs(load))
        r=(self.fnbm_residual(c,load+h)-self.fnbm_residual(c,load-h)).detach().numpy()/(2*h)
        return np.linalg.lstsq(J,-r,rcond=self.cfg.svd_rcond)[0]

    def fnbm_accept(self,c,load,kind='train'):
        m=self.fnbm_metrics(c,load,kind); cache=self.cache[kind]
        return bool(np.all(np.isfinite(c)) and m['rms']<=self.cfg.residual_tol and m['bc_max']<=self.cfg.bc_tol and self.problem.fnbm_admissible(cache[0],self.fnbm_fields(torch.as_tensor(c,dtype=D),cache),load))

    def fnbm_solve(self,targets,initial=None,start_load=0.):
        targets=np.asarray(targets,dtype=float)
        if targets.ndim!=1 or not len(targets) or not np.all(np.isfinite(targets)) or np.any(np.diff(targets)<=0) or targets[0]<start_load: raise ValueError('Increasing finite targets required')
        self.trace=[]; self.history=[]; cfg=self.cfg
        self.c=self.fnbm_project(self.problem.fnbm_initial(self.nodes,start_load)) if initial is None else np.asarray(initial,dtype=float).copy(); self.load=float(start_load)
        for target in targets:
            step=min(cfg.max_step,max(cfg.min_step,target-self.load)); first=True
            while first or self.load<target-1e-13:
                first=False; d=min(step,target-self.load); accepted=False
                for _ in range(cfg.max_retries):
                    trial=self.load+d
                    try:
                        guess=self.c+d*self.fnbm_tangent(self.c,self.load) if cfg.continuation=='petrov_tangent' and d else self.c
                        v=self.fnbm_correct(guess,trial)
                        if cfg.continuation=='solution_controlled' and d>cfg.min_step:
                            delta=self.fnbm_predict(self.nodes,v)-self.fnbm_predict(self.nodes,self.c)
                            if np.max(np.abs(delta))>cfg.solution_step: raise ValueError('solution increment too large')
                        if not self.fnbm_accept(v,trial): raise ValueError('physical residual/BC/admissibility rejected')
                        self.c=v; self.load=trial; self.trace.append({'load':trial,'step':d,'status':'accepted',**self.fnbm_metrics(v,trial,'train')}); accepted=True; step=min(cfg.max_step,max(cfg.min_step,d*cfg.step_growth)); break
                    except (ValueError,RuntimeError,np.linalg.LinAlgError) as e:
                        self.trace.append({'load':trial,'step':d,'status':'rejected','reason':str(e)}); d*=cfg.step_shrink
                        if d<cfg.min_step: break
                if not accepted: raise RuntimeError(f'No acceptable increment at {self.load} -> {target}')
            self.history.append((float(target),self.c.copy()))
        return self

    def fnbm_diagnostics(self,c=None,load=None):
        c=self.c if c is None else c; load=self.load if load is None else load
        singular=np.linalg.svd(self.fnbm_jacobian(c,load),compute_uv=False)
        rank=int(np.sum(singular>singular[0]*self.cfg.svd_rcond)) if len(singular) else 0
        return {'basis_rank':self.basis.rank,'retained':self.basis.m,'jacobian_rank':rank,
                'jacobian_singular_values':singular.tolist(),
                'train':self.fnbm_metrics(c,load,'train'),'selection':self.fnbm_metrics(c,load,'selection'),
                'holdout':self.fnbm_metrics(c,load,'holdout')}

    def fnbm_spatial_residual(self,x,c=None,load=None):
        cache=self.fnbm_precompute(x)
        return self.problem.fnbm_residual(cache[0],self.fnbm_fields(torch.as_tensor(self.c if c is None else c,dtype=D),cache),self.load if load is None else load).detach().numpy()

    def fnbm_predict(self,x,c=None,order=0):
        return self.fnbm_fields(torch.as_tensor(self.c if c is None else c,dtype=D),self.fnbm_precompute(x,order))[order].numpy()

    def fnbm_export(self,path):
        path=Path(path); path.mkdir(parents=True,exist_ok=True); self.cfg.fnbm_save(path/'config.json')
        np.save(path/'coefficients.npy',self.c); np.savez(path/'history.npz',loads=[a for a,c in self.history],coefficients=np.array([c for a,c in self.history]))
        np.savetxt(path/'solution.csv',np.c_[self.holdout,self.fnbm_predict(self.holdout)],delimiter=',',header='x,'+','.join(f'u{i}' for i in range(self.problem.nfields)),comments='')
        (path/'run.json').write_text(json.dumps({'load':self.load,'trace':self.trace,'stages':self.stages,'holdout':self.fnbm_metrics(self.c,self.load),'history_holdout':[{'load':a,**self.fnbm_metrics(c,a),'accepted':self.fnbm_accept(c,a,'holdout')} for a,c in self.history]},indent=2,allow_nan=False))

    @classmethod
    def fnbm_restore(cls,problem,path):
        path=Path(path); m=cls(problem,FNBMConfig.fnbm_load(path/'config.json')); run=json.loads((path/'run.json').read_text()); m.c=np.load(path/'coefficients.npy'); m.load=run['load']; m.trace=run['trace']; m.stages=run['stages']; h=np.load(path/'history.npz'); m.history=list(zip(h['loads'],h['coefficients'])); return m
