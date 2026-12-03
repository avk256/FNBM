"""Fixed neural basis collocation on a one-dimensional interval; vector/mixed fields."""
from dataclasses import dataclass, asdict, replace
from pathlib import Path
import json
import inspect
import time
import copy
from .correctors import fnbm_correct as correct
from .results import FNBMSolution, FNBMPath, FNBMBatchResult
import numpy as np
import torch
from scipy.optimize import least_squares

D = torch.float64

def fnbm_rms(a):
    return float(np.sqrt(np.mean(np.asarray(a)**2)))

from .config import FNBMConfig
from .basis import FNBMBasis
from .problem import FNBMProblem

class FNBM:
    def __init__(self,problem,config=None,basis_states=None,grid_states=None):
        self.problem=problem; self.cfg=config or FNBMConfig(); self.WORKING_CFG=self.cfg
        self.bases=[]; self.trace=[]; self.stages=[]; self.history=[]; self.converged=False; self.iterations=0
        self.parameters={}; self.runtime=0.
        for j,name in enumerate(problem.fnbm_field_names()):
            opts=self.cfg.field_basis.get(name,{})
            if hasattr(opts,'fnbm_patch'): opts=opts.fnbm_patch()
            cfg=replace(self.cfg,**opts) if opts else self.cfg
            self.bases.append(FNBMBasis(cfg,lambda s,j=j:problem.fnbm_coordinate_transform(s,j),problem.fnbm_custom_features(j),None if basis_states is None else basis_states[j]))
        if len(self.bases)!=problem.nfields or len(set(problem.fnbm_field_names()))!=problem.nfields: raise ValueError('Invalid field names')
        self.basis=self.bases[0]; self.sizes=[b.m for b in self.bases]; self.offsets=np.r_[0,np.cumsum(self.sizes)]
        self.a,self.b=problem.interval
        if self.b<=self.a: raise ValueError('Invalid interval')
        self.nodes=self.fnbm_nodes('train'); self.selection=self.fnbm_nodes('selection'); self.holdout=self.fnbm_nodes('holdout')
        if grid_states is not None: self.nodes,self.selection,self.holdout=[np.asarray(grid_states[k]) for k in ('train','selection','holdout')]
        if np.intersect1d(self.nodes,self.holdout).size or np.intersect1d(self.selection,self.holdout).size: raise ValueError('Overlapping holdout grid')
        if np.intersect1d(self.nodes,self.selection).size: raise ValueError('Training and selection grids overlap')
        self.acceptance = np.asarray(grid_states['acceptance']) if grid_states is not None and 'acceptance' in grid_states else self.selection.copy() if self.cfg.acceptance_grid is None else self.a+(self.b-self.a)*self.cfg.acceptance_grid.fnbm_nodes()
        if np.intersect1d(self.acceptance,self.holdout).size: raise ValueError('Acceptance and holdout overlap')
        self.fnbm_refresh_cache()
        self.c=np.zeros(self.offsets[-1]); self.load=0.

    def fnbm_refresh_cache(self):
        self.cache={k:self.fnbm_precompute(x) for k,x in [('train',self.nodes),('selection',self.selection),('bc',np.array([self.a,self.b])),('acceptance',self.acceptance)]}
        self.physics={k:self.problem.fnbm_prepare_physics(v[0]) for k,v in self.cache.items()}
        self._dynamic_cache={}
        for scale in [*self.problem.fnbm_residual_scales().values(), self.problem.fnbm_bc_scales()]:
            arr=np.asarray(scale,dtype=float)
            if not np.all(np.isfinite(arr)) or np.any(arr<=0): raise ValueError('Physical residual scales must be finite and positive')

    @staticmethod
    def _call_load(fn,t,j,load):
        return fn(t,j,load) if len(inspect.signature(fn).parameters)>=3 else fn(t,j)

    def _load_dependent(self):
        return any(len(inspect.signature(fn).parameters)>=3 for fn in (self.problem.fnbm_mask,self.problem.fnbm_lift))

    def _cache_at(self,kind,load):
        if kind=='holdout' and kind not in self.cache:
            self.cache[kind]=self.fnbm_precompute(self.holdout); self.physics[kind]=self.problem.fnbm_prepare_physics(self.cache[kind][0])
        cache=self.cache[kind]
        if not self._load_dependent(): return cache
        key=(kind,float(load))
        if key not in self._dynamic_cache:
            if len(self._dynamic_cache)>16: self._dynamic_cache.clear()
            self._dynamic_cache[key]=self.fnbm_precompute(cache[0].numpy(),load=load)
        return self._dynamic_cache[key]

    def _residual_cached(self,c,load,kind,cache,bc):
        scales=self.problem.fnbm_residual_scales()
        blocks=self._blocks(cache[0],self.fnbm_fields(c,cache),load,self.physics[kind])
        r=[(v*scales.get(k,1.)).reshape(-1) for k,v in blocks.items()]
        b=(self.problem.fnbm_bc(bc[0],self.fnbm_fields(c,bc),load)*self.problem.fnbm_bc_scales()).reshape(-1)
        return torch.cat((*r,b))

    def fnbm_nodes(self,kind):
        if self.cfg.grids:
            specs=self.cfg.grids; spec=getattr(specs,{'train':'training'}.get(kind,kind)); avoid=()
            if kind=='holdout': avoid=(np.r_[self.fnbm_nodes('train'),self.fnbm_nodes('selection')]-self.a)/(self.b-self.a)
            return self.a+(self.b-self.a)*spec.fnbm_nodes(avoid)
        if kind=='evaluation': return np.linspace(self.a,self.b,501)
        if kind=='reference': return np.linspace(self.a,self.b,self.cfg.reference_points)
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

    def fnbm_precompute(self,x,order=None,load=0.):
        s=(np.asarray(x)-self.a)/(self.b-self.a); p=self.problem; M=[]; L=[]; order=p.order if order is None else order
        for j in range(p.nfields):
            M.append(self.bases[j].fnbm_features(s,order,lambda t,j=j:self._call_load(p.fnbm_mask,t,j,load)))
            L.append(self.basis.fnbm_differentiate(lambda t,j=j:self._call_load(p.fnbm_lift,t,j,load).reshape(-1,1),s,order))
        return torch.as_tensor(x,dtype=D),[[m[k]/(self.b-self.a)**k for m in M] for k in range(order+1)],[torch.cat([l[k] for l in L],1)/(self.b-self.a)**k for k in range(order+1)]

    def fnbm_fields(self,c,cache):
        _,M,L=cache
        return [torch.stack([m[j]@c[self.offsets[j]:self.offsets[j+1]] for j in range(self.problem.nfields)],1)+l for m,l in zip(M,L)]

    def _blocks(self,x,fields,load,physics):
        fn=self.problem.fnbm_residual_blocks
        return fn(x,fields,load,physics) if len(inspect.signature(fn).parameters)>=4 else fn(x,fields,load)

    def fnbm_residual_blocks(self,c,load,kind='train'):
        cache=self._cache_at(kind,load); c=torch.as_tensor(c,dtype=D)
        return self._blocks(cache[0],self.fnbm_fields(c,cache),load,self.physics[kind])

    def fnbm_residual(self,c,load,kind='train'):
        return self._residual_cached(torch.as_tensor(c,dtype=D),load,kind,self._cache_at(kind,load),self._cache_at('bc',load))

    def fnbm_jacobian(self,c,load,kind='train'):
        c=torch.as_tensor(c,dtype=D); cache=self._cache_at(kind,load); bc=self._cache_at('bc',load)
        return torch.func.jacfwd(lambda v:self._residual_cached(v,load,kind,cache,bc))(c).detach().numpy()

    def fnbm_metrics(self,c,load,kind='holdout'):
        r=self.fnbm_residual(c,load,kind).detach().numpy(); bc=self._cache_at('bc',load); b=self.problem.fnbm_bc(bc[0],self.fnbm_fields(torch.as_tensor(c,dtype=D),bc),load).detach().numpy()
        return {'rms':fnbm_rms(r),'max':float(np.max(np.abs(r))),'bc_max':float(np.max(np.abs(b))) if b.size else 0.,'blocks':{k:{'rms':fnbm_rms(v.detach().numpy()),'max':float(v.detach().abs().max())} for k,v in self.fnbm_residual_blocks(c,load,kind).items()}}

    def project(self,initial_field,derivative_orders=(0,),derivative_weights=None,regularization=0.,parameters=None,x=None):
        from .projection import fnbm_project_field
        return fnbm_project_field(self,initial_field,derivative_orders,derivative_weights,regularization,parameters,x)

    def fnbm_project(self,values,x=None,load=0.):
        return self.project(values,parameters={'load':load},x=x)

    def fnbm_correct(self,c,load):
        def fun(v):
            r=self.fnbm_residual(v,load).detach().numpy()
            return np.r_[r,np.sqrt(self.cfg.ridge)*v] if self.cfg.ridge else r
        def jac(v):
            J=self.fnbm_jacobian(v,load)
            return np.vstack((J,np.sqrt(self.cfg.ridge)*np.eye(len(v)))) if self.cfg.ridge else J
        self.corrector_diagnostics=[]
        result,self.iterations=correct(fun,jac,c,self.cfg,self.problem.linear,getattr(self,'_iteration_budget',None),physical_fun=lambda v:self.fnbm_residual(v,load).detach().numpy(),diagnostics=self.corrector_diagnostics)
        return result

    def fnbm_tangent(self,c,load):
        J=self.fnbm_jacobian(c,load); cfg=self.cfg
        r=self.problem.fnbm_parameter_derivative(self,c,load) if cfg.tangent_method!='finite_difference' else None
        if r is None and cfg.tangent_method=='analytical': raise ValueError('Analytical parameter derivative missing')
        if r is None and cfg.tangent_method=='auto' and not self._load_dependent():
            try:
                r=torch.func.jacfwd(lambda l:self.fnbm_residual(c,l))(torch.tensor(load,dtype=D)).detach().numpy()
                # Legacy problem callbacks may cast load to a Python float or detach it.
                if not np.all(np.isfinite(r)) or not np.any(r): r=None
            except (RuntimeError,TypeError,ValueError): r=None
        if r is None:
            h=1e-5*max(1,abs(load)); r=(self.fnbm_residual(c,load+h)-self.fnbm_residual(c,load-h)).detach().numpy()/(2*h)
        if cfg.tangent_damping: J=np.vstack((J,np.sqrt(cfg.tangent_damping)*np.eye(len(c)))); r=np.r_[r,np.zeros(len(c))]
        return np.linalg.lstsq(J,-np.asarray(r),rcond=cfg.fnbm_rcond("tangent"))[0]

    def fnbm_accept(self,c,load,kind='train'):
        m=self.fnbm_metrics(c,load,kind); cache=self._cache_at(kind,load)
        return bool(np.all(np.isfinite(c)) and m['rms']<=self.cfg.residual_tol and m['max']<=self.cfg.max_residual_tol and np.isfinite(m['max']) and m['bc_max']<=self.cfg.bc_tol and self.problem.fnbm_admissible(cache[0],self.fnbm_fields(torch.as_tensor(c,dtype=D),cache),load))

    def fnbm_solve(self,targets,initial=None,start_load=0.):
        started=time.perf_counter(); targets=np.asarray(targets,dtype=float)
        if targets.ndim!=1 or not len(targets) or not np.all(np.isfinite(targets)) or np.any(np.diff(targets)<=0) or targets[0]<start_load: raise ValueError('Increasing finite targets required')
        cfg=self.cfg; self.trace=[]; self.history=[]; self.converged=False; self._iteration_budget=cfg.first_step_iterations or cfg.max_nfev
        self.c=self.fnbm_project(self.problem.fnbm_initial_state(self.nodes,start_load),load=start_load) if initial is None else np.asarray(initial,dtype=float).copy(); self.load=float(start_load)
        if cfg.initial_equilibrium:
            v=self.fnbm_correct(self.c,self.load)
            if not self.fnbm_accept(v,self.load):
                self.trace.append({'load':self.load,'step':0.,'status':'rejected','reason':'Initial equilibrium rejected'}); self.runtime=time.perf_counter()-started; raise RuntimeError('Initial equilibrium rejected')
            self.c=v; self.trace.append({'load':self.load,'step':0.,'status':'accepted','iterations':self.iterations,**self.fnbm_metrics(v,self.load,'train')})
        first_nonzero=True
        warm=[float(t) for t in cfg.warmup_targets if start_load<t<targets[-1]]; sequence=sorted(set(warm+targets.tolist())); previous=None
        try:
            for target in sequence:
                step=min(cfg.max_step,max(cfg.min_step,target-self.load)); first=True
                while first or self.load<target-1e-13:
                    first=False; d=min(step,target-self.load); accepted=False
                    for _ in range(cfg.max_retries):
                        trial=self.load+d
                        attempt={'load':float(trial),'step':float(d),'first_budget':int((cfg.first_step_iterations if first_nonzero else cfg.next_step_iterations) or cfg.max_nfev),'final_budget':0,'first_iterations':0,'final_iterations':0}
                        self._iteration_budget=attempt['first_budget']
                        try:
                            guess=self.c.copy()
                            if d and cfg.continuation=='secant' and previous is not None and self.load!=previous[0]: guess+=d*(self.c-previous[1])/(self.load-previous[0])
                            elif d and (cfg.continuation in ('petrov_tangent','secant') or (previous is None and cfg.linearized_first_step)): guess+=d*self.fnbm_tangent(self.c,self.load)
                            if d and first_nonzero:
                                from .initialization import fnbm_initial_guess
                                guess,info=fnbm_initial_guess(self,guess,trial,initial)
                                attempt.update(info)
                            before=self.fnbm_metrics(guess,trial,'train')['rms']
                            v=self.fnbm_correct(guess,trial)
                            attempt['first_iterations']=int(self.iterations); attempt['first_corrector']=getattr(self,'corrector_diagnostics',[])
                            after=self.fnbm_metrics(v,trial,'train')['rms']
                            distance=float(np.linalg.norm(v-guess)); attempt.update(predictor_corrector_distance=distance,residual_before=before,residual_after=after)
                            valid=self.fnbm_accept(v,trial)
                            q0=self.problem.fnbm_control_quantity(FNBMSolution(self,self.c,self.load)); q1=self.problem.fnbm_control_quantity(FNBMSolution(self,v,trial))
                            qchange=None if q0 is None or q1 is None else float(abs(q1-q0))
                            attempt['control_change']=qchange
                            adaptive=(not valid or (after>0.5*before and after>0.1*cfg.residual_tol) or distance>0.1*(1+np.linalg.norm(v)) or (qchange is not None and qchange>0.5*cfg.solution_step))
                            if cfg.final_iterations and (not valid or cfg.final_correction_mode=='always' or (cfg.final_correction_mode=='adaptive' and adaptive)):
                                attempt['final_budget']=cfg.final_iterations
                                self._iteration_budget=cfg.final_iterations; v=self.fnbm_correct(v,trial)
                                attempt['final_iterations']=int(self.iterations); attempt['final_corrector']=getattr(self,'corrector_diagnostics',[])
                            if cfg.continuation=='solution_controlled' and d:
                                q0=self.problem.fnbm_control_quantity(FNBMSolution(self,self.c,self.load))
                                q1=self.problem.fnbm_control_quantity(FNBMSolution(self,v,trial))
                                delta=np.max(np.abs(self.fnbm_predict(self.nodes,v,load=trial)-self.fnbm_predict(self.nodes,self.c,load=self.load))) if q0 is None or q1 is None else abs(q1-q0)
                                if delta>cfg.solution_step: raise ValueError('solution increment too large')
                            if not self.fnbm_accept(v,trial): raise ValueError('physical residual/BC/admissibility rejected')
                            if (cfg.acceptance_grid is not None or type(self.problem).fnbm_admissible_transition is not FNBMProblem.fnbm_admissible_transition) and not self.fnbm_accept(v,trial,'acceptance'): raise ValueError('Acceptance grid rejected')
                            if d and not self.problem.fnbm_admissible_transition(FNBMSolution(self,self.c,self.load),FNBMSolution(self,v,trial)): raise ValueError('Physical transition rejected')
                            if d: first_nonzero=False
                            previous=(self.load,self.c.copy()); self.c=v; self.load=trial; self.trace.append({**attempt,'status':'accepted','iterations':attempt['first_iterations']+attempt['final_iterations'],**self.fnbm_metrics(v,trial,'train')}); accepted=True; step=min(cfg.max_step,max(cfg.min_step,d*cfg.step_growth)); self._iteration_budget=cfg.next_step_iterations or cfg.max_nfev; break
                        except (ValueError,RuntimeError,np.linalg.LinAlgError) as e:
                            self.trace.append({**attempt,'status':'rejected','reason':str(e)}); self._iteration_budget=cfg.next_step_iterations or cfg.max_nfev; d*=cfg.step_shrink
                            if d<cfg.min_step: break
                    if not accepted: raise RuntimeError(f'No acceptable increment at {self.load} -> {target}')
                if target in targets: self.history.append((float(target),self.c.copy()))
            self.converged=True; return self
        finally: self.runtime=time.perf_counter()-started; self._iteration_budget=None

    def solve(self,targets,**kwargs):
        self.fnbm_solve(targets,**kwargs); return self.fnbm_path()

    def fnbm_path(self): return FNBMPath(self)

    def fnbm_transfer_solution(self,previous_solution,derivative_orders=(0,1,2),weights=None):
        return self.project(lambda x,p,k:previous_solution.derivative(x,k), derivative_orders,weights,parameters={'load':previous_solution.load})

    transfer_solution=fnbm_transfer_solution

    def fnbm_continue_parameter(self,parameter,targets,fixed_parameters=None,max_step=None):
        """Continue a single problem attribute; solve at fixed load, with rollback."""
        if parameter=='load': raise ValueError('Use solve for load continuation')
        fixed=dict(fixed_parameters or {}); load=float(fixed.pop('load',self.load)); problem=copy.deepcopy(self.problem)
        if parameter in fixed: raise ValueError('Active parameter must not be fixed')
        if not hasattr(problem,parameter): raise AttributeError(parameter)
        for k,v in fixed.items():
            if not hasattr(problem,k): raise AttributeError(k)
            setattr(problem,k,v)
        targets=np.asarray(targets,float)
        if targets.ndim!=1 or not len(targets) or not np.all(np.isfinite(targets)): raise ValueError('Finite parameter targets required')
        stepmax=float(max_step or self.cfg.max_step)
        if stepmax<self.cfg.min_step: raise ValueError('Invalid material step')
        old=float(getattr(self.problem,parameter)); previous=FNBMSolution(self,self.c,self.load); paths=[]; trace=[]
        self.parameter_trace=trace
        for target in targets:
            first=True
            while first or abs(target-old)>1e-13:
                first=False; d=np.sign(target-old)*min(abs(target-old),stepmax); accepted=False
                for _ in range(self.cfg.max_retries):
                    trial=float(old+d); setattr(problem,parameter,trial)
                    try:
                        candidate=FNBM(copy.deepcopy(problem),self.cfg)
                        c=candidate.fnbm_transfer_solution(previous,(0,1))
                        candidate.fnbm_solve([load],initial=c,start_load=load)
                        trace.append({'parameter':parameter,'value':trial,'status':'accepted','load':load}); accepted=True
                        previous=FNBMSolution(candidate,candidate.c,load); old=trial
                        self.__dict__.update(candidate.__dict__); self.parameter_trace=trace; self.parameters={parameter:trial,**fixed}; break
                    except (ValueError,RuntimeError,np.linalg.LinAlgError) as exc:
                        trace.append({'parameter':parameter,'value':trial,'status':'rejected','reason':str(exc),'load':load}); d*=self.cfg.step_shrink
                        if abs(d)<self.cfg.min_step: break
                if not accepted: self.converged=False; raise RuntimeError(f'Parameter continuation stopped at {old}')
            paths.append(candidate.fnbm_path())
        return paths

    continue_parameter=fnbm_continue_parameter

    def fnbm_solve_cases(self,cases,targets):
        results=FNBMBatchResult(); targets=list(targets)
        for name,item in cases.items():
            try:
                problem=copy.deepcopy(self.problem) if isinstance(item,dict) else item
                if isinstance(item,dict):
                    for k,v in item.items():
                        if not hasattr(problem,k): raise ValueError(f'Unknown physical parameter {k}')
                        setattr(problem,k,v)
                candidate=FNBM(problem,self.cfg)
                results[name]=candidate.solve(targets)
            except (ValueError,RuntimeError,np.linalg.LinAlgError) as exc: results.failed_cases[name]=str(exc)
        return results

    solve_cases=fnbm_solve_cases

    def fnbm_diagnostics(self,c=None,load=None):
        c=self.c if c is None else c; load=self.load if load is None else load
        singular=np.linalg.svd(self.fnbm_jacobian(c,load),compute_uv=False)
        rank=int(np.sum(singular>singular[0]*(self.cfg.fnbm_rcond("corrector") or np.finfo(float).eps*max(len(singular),len(c))))) if len(singular) else 0
        return {'basis_rank':self.basis.rank,'retained':int(sum(self.sizes)),'field_dimensions':self.sizes,'jacobian_rank':rank,'jacobian_condition':float(singular[0]/singular[-1]) if len(singular) and singular[-1]>0 else None,
                'jacobian_singular_values':singular.tolist(),
                'train':self.fnbm_metrics(c,load,'train'),'selection':self.fnbm_metrics(c,load,'selection'),
                'holdout':self.fnbm_metrics(c,load,'holdout')}

    def fnbm_spatial_residual(self,x,c=None,load=None):
        load=self.load if load is None else load; cache=self.fnbm_precompute(x,load=load)
        blocks=self._blocks(cache[0],self.fnbm_fields(torch.as_tensor(self.c if c is None else c,dtype=D),cache),load,self.problem.fnbm_prepare_physics(cache[0]))
        if len(blocks)==1: return next(iter(blocks.values())).detach().numpy()
        return np.column_stack([v.detach().numpy().reshape(len(x),-1) for v in blocks.values()])

    def fnbm_predict(self,x,c=None,order=0,load=None):
        return self.fnbm_fields(torch.as_tensor(self.c if c is None else c,dtype=D),self.fnbm_precompute(x,order,load=self.load if load is None else load))[order].numpy()

    predict=fnbm_predict

    def fnbm_export(self,path,include_holdout=True):
        path=Path(path); path.mkdir(parents=True,exist_ok=True); self.cfg.fnbm_save(path/'config.json')
        (path/'basis.json').write_text(json.dumps([b.fnbm_state() for b in self.bases],allow_nan=False)); np.savez(path/'grids.npz',train=self.nodes,selection=self.selection,holdout=self.holdout,acceptance=self.acceptance)
        (path/'metadata.json').write_text(json.dumps({'version':'0.2.0rc2','effective_rcond':{k:self.cfg.fnbm_rcond(k) for k in ('basis','corrector','tangent','projection')},'problem':self.problem.fnbm_metadata(),'converged':self.converged,'runtime':self.runtime,'parameters':self.parameters,'parameter_trace':getattr(self,'parameter_trace',[])},allow_nan=False))
        np.save(path/'coefficients.npy',self.c); np.savez(path/'history.npz',loads=[a for a,c in self.history],coefficients=np.array([c for a,c in self.history]))
        data={'load':self.load,'trace':self.trace,'stages':self.stages}
        if include_holdout:
            x=self.fnbm_nodes('evaluation'); np.savetxt(path/'solution.csv',np.c_[x,self.fnbm_predict(x)],delimiter=',',header='x,'+','.join(self.problem.fnbm_field_names()),comments='')
            data.update(holdout=self.fnbm_metrics(self.c,self.load),history_holdout=[{'load':a,**self.fnbm_metrics(c,a),'accepted':self.fnbm_accept(c,a,'holdout')} for a,c in self.history])
        (path/'run.json').write_text(json.dumps(data,indent=2,allow_nan=False))

    export=fnbm_export

    @classmethod
    def fnbm_restore(cls,problem,path):
        path=Path(path); m=cls(problem,FNBMConfig.fnbm_load(path/'config.json'),json.loads((path/'basis.json').read_text()) if (path/'basis.json').exists() else None,dict(np.load(path/'grids.npz')) if (path/'grids.npz').exists() else None); run=json.loads((path/'run.json').read_text()); m.c=np.load(path/'coefficients.npy'); m.load=run['load']; m.trace=run['trace']; m.stages=run['stages']; h=np.load(path/'history.npz'); m.history=list(zip(h['loads'],h['coefficients'])); meta=json.loads((path/'metadata.json').read_text()) if (path/'metadata.json').exists() else {}; m.converged=meta.get('converged',True); m.runtime=meta.get('runtime',0.); m.parameters=meta.get('parameters',{}); m.parameter_trace=meta.get('parameter_trace',[]); return m
