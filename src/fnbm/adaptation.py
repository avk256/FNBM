"""Residual-only staged experiments; no reference or holdout scoring."""
from dataclasses import dataclass, asdict, replace, is_dataclass
from pathlib import Path
import json, time, itertools
import numpy as np
from .solver import FNBM, FNBMConfig
from .results import FNBMExperimentResult

@dataclass(frozen=True)
class FNBMStage:
    stage: int
    patches: tuple | None = None
class ValidationStage(FNBMStage):
    def __init__(self): super().__init__(0)
class ContinuationSweep(FNBMStage):
    def __init__(self,methods=('fixed_load','petrov_tangent','solution_controlled','secant')):
        super().__init__(1,tuple({'continuation':v} for v in methods))
class BasisSweep(FNBMStage):
    def __init__(self,dimensions=(16,24,32,48),svd_thresholds=(1e-7,1e-9,1e-11)):
        super().__init__(2,tuple({'keep_features':n,'raw_features':max(36,2*n),'basis_svd_rcond':r} for n,r in itertools.product(dimensions,svd_thresholds)))
class CorrectorSweep(FNBMStage):
    def __init__(self,damping=(1e-6,1e-8,1e-10),methods=('damped_gauss_newton','equilibrated_gauss_newton')):
        super().__init__(3,tuple({'corrector_method':m,'damping':d} for m,d in itertools.product(methods,damping)))
class SpatialAdaptationStage(FNBMStage):
    def __init__(self): super().__init__(4)
class SeedRobustnessStage(FNBMStage):
    def __init__(self,seeds=None): super().__init__(5,None if seeds is None else tuple({'seed':s} for s in seeds))
class FinalCalculationStage(FNBMStage):
    def __init__(self): super().__init__(6)
@dataclass(frozen=True)
class AdaptationPlan:
    stages: tuple
    def __post_init__(self):
        object.__setattr__(self,'stages',tuple(self.stages))
        if not self.stages or any(s.stage not in range(7) for s in self.stages): raise ValueError('Invalid stage plan')
    @classmethod
    def default(cls): return cls(tuple(FNBMStage(i) for i in range(7)))

def _json(v):
    if is_dataclass(v): return _json(asdict(v))
    if isinstance(v,dict): return {k:_json(a) for k,a in v.items()}
    if isinstance(v,(list,tuple)): return [_json(a) for a in v]
    if isinstance(v,np.generic): return v.item()
    return v

class FNBMAdapter:
    def __init__(self,problem,config=None,select_seed=False,plan=None):
        self.problem=problem; self.initial_config=config or FNBMConfig(); self.WORKING_CFG=self.initial_config
        self.logs=[]; self.manual_history=[]; self.select_seed=select_seed; self.plan=plan or AdaptationPlan.default(); self.last_model=None
    def fnbm_update_config(self,patch,lock=True):
        """Explicit manual update, invalidate previous stage completion and checkpoint."""
        base=self.WORKING_CFG; patch=dict(patch)
        if 'grids' in patch and 'collocation' in patch and patch['grids'] is not None and patch['grids'].training.points!=patch['collocation']: raise ValueError('Conflicting collocation/grid points')
        if 'collocation' in patch and base.grids is not None and 'grids' not in patch:
            patch['grids']=replace(base.grids,training=replace(base.grids.training,points=patch['collocation']))
        if 'grids' in patch and patch['grids'] is not None: patch['collocation']=patch['grids'].training.points
        if lock: patch['locked']=tuple(sorted(set(base.locked)|set(patch)))
        new=replace(base,**patch)
        self.manual_history.append({'before':asdict(base),'after':asdict(new),'previous_stages':_json(self.logs)})
        self.WORKING_CFG=new; self.logs=[]; self.last_model=None
        return new

    def fnbm_adapt_cases(self,cases,targets,stage=3,candidates=None):
        """One common configuration, all cases must pass, no holdout access.
        targets is a mapping of case names to load lists; scores normalized by residual_tol.
        """
        base=self.WORKING_CFG; rows=[]; valid=[]
        if not cases or set(cases)!=set(targets): raise ValueError('Cases and targets must have identical keys')
        for patch in self.fnbm_candidates(stage) if candidates is None else candidates:
            started=time.perf_counter(); row={'patch':dict(patch),'cases':{}}; models={}; scores=[]
            try:
                cfg=replace(base,**self._patch(base,dict(patch),stage))
                for name,problem in cases.items():
                    try:
                        t=list(targets[name]); m=FNBM(problem,cfg).fnbm_solve(t)
                        if not m.converged or len(m.history)!=len(t): raise ValueError('Incomplete coverage')
                        metrics=[m.fnbm_metrics(c,l,'selection') for l,c in m.history]
                        if not all(m.fnbm_accept(c,l,'selection') for l,c in m.history): raise ValueError('Selection rejected')
                        r=np.array([v['rms'] for v in metrics])/cfg.residual_tol
                        score=float(cfg.rank_alpha*r.mean()+cfg.rank_beta*r.max())
                        if not np.isfinite(score): raise ValueError('Nonfinite score')
                        J=m.fnbm_jacobian(m.c,m.load); singular=np.linalg.svd(J,compute_uv=False); cutoff=cfg.fnbm_rcond('corrector') or np.finfo(float).eps*max(J.shape)
                        rank=int(np.sum(singular>singular[0]*cutoff)) if len(singular) else 0
                        if cfg.require_full_rank and rank<len(m.c): raise ValueError('Rank-deficient Jacobian')
                        row['cases'][name]={'status':'ok','score':score,'metrics':metrics,'jacobian_rank':rank,'coverage':1.}; scores.append(score); models[name]=m
                    except (ValueError,RuntimeError,TypeError,np.linalg.LinAlgError) as e: row['cases'][name]={'status':'failed','reason':str(e)}
                if len(models)!=len(cases): raise ValueError('At least one case rejected')
                score=float(cfg.rank_alpha*np.mean(scores)+cfg.rank_beta*np.max(scores)); runtime=time.perf_counter()-started; dim=sum(len(m.c) for m in models.values())
                row.update(status='ok',score=score,runtime=runtime,basis_dimension=dim); valid.append((score,dim,runtime,cfg,models))
            except (ValueError,RuntimeError,TypeError,np.linalg.LinAlgError) as e: row.update(status='failed',reason=str(e),runtime=time.perf_counter()-started)
            rows.append(row)
        if not valid:
            self.logs.append({'stage':stage,'status':'failed','before':asdict(base),'candidates':_json(rows)}); raise RuntimeError('No candidate passed all cases')
        best=min(v[0] for v in valid); near=[v for v in valid if v[0]<=best+base.near_best_abs+base.near_best_rel*abs(best)]
        winner=min(near,key=lambda v:(v[1],v[2],v[0])) if base.near_best_rel or base.near_best_abs else min(valid,key=lambda v:v[0])
        self.WORKING_CFG=winner[3]; self.logs.append({'stage':stage,'status':'ok','before':asdict(base),'after':asdict(winner[3]),'candidates':_json(rows)})
        self.last_model=None # multiple paths; no single-case checkpoint
        from .results import FNBMBatchResult
        result=FNBMBatchResult()
        for name,m in winner[4].items():
            m.stages=list(self.logs); result[name]=m.fnbm_path()
        return result

    def fnbm_candidates(self,stage):
        c=self.WORKING_CFG
        if not c.adaptation_enabled or stage in (0,6): return [{}]
        if stage==1: return [{},*[{'continuation':v} for v in ('fixed_load','petrov_tangent','solution_controlled','secant')],{'max_step':c.max_step/2}]
        if stage==2: return [{},*[{'basis_svd_rcond':r,'derivative_weight':w} for r in (1e-7,1e-9,1e-11) for w in (.5,1.)],{'svd_mode':'values_d1_d2'},*[{'keep_features':n,'raw_features':max(c.raw_features,2*n)} for n in (16,32)],*[{'dictionary':v} for v in ('single','multiscale','local_pou','multiscale_local')]]
        if stage==3: return [{},*[{'corrector_method':'damped_gauss_newton','row_equilibration':r,'column_equilibration':c} for r,c in itertools.product((False,True),repeat=2)],*[{'corrector_method':m,'damping':d} for m,d in [('damped_gauss_newton',1e-8),('equilibrated_gauss_newton',1e-10),('gauss_newton',0.)]],{'max_nfev':2*c.max_nfev}]
        if stage==4:
            a,b=self.problem.interval; centers=[(p.location-a)/(b-a) for p in self.problem.fnbm_critical_points() if a<=p.location<=b]
            if self.last_model is not None:
                m=self.last_model; x=m.selection; r=np.asarray(m.fnbm_spatial_residual(x)).reshape(len(x),-1)
                centers.append(float((x[np.argmax(np.max(abs(r),axis=1))]-a)/(b-a)))
            centers=tuple(dict.fromkeys(centers or [.5]))
            return [{},{'collocation':2*c.collocation},*[{'enrichment_centers':centers,'cluster_centers':centers,'enrichment_sigma':w,'collocation':2*c.collocation} for w in (.04,.08,.16)]]
        if stage==5: return [{'seed':s} for s in (c.seed,c.seed+1,c.seed+2)]
        raise ValueError('Unknown stage')
    def _patch(self,base,patch,stage):
        protected={'selection_points','holdout_points','acceptance_grid','locked','auto_fields','residual_tol','bc_tol','max_residual_tol','rank_alpha','rank_beta','near_best_rel','near_best_abs','require_full_rank','adaptation_enabled'}
        patch={k:v for k,v in patch.items() if k not in protected and k not in base.locked and (base.auto_fields is None or k in base.auto_fields or (stage==5 and k=='seed'))}
        if not base.adaptation_enabled: return {}
        if 'grids' in patch:
            new=patch['grids']; old=base.grids
            if old is None or new.selection!=old.selection or new.holdout!=old.holdout: raise ValueError('Cannot change selection or holdout grid during adaptation')
        if base.grids is not None and 'grids' not in base.locked:
            g=patch.get('grids',base.grids)
            if 'collocation' in patch: g=replace(g,training=replace(g.training,points=patch['collocation']))
            if 'cluster_centers' in patch: g=replace(g,training=replace(g.training,kind='multiregion_clustered',centers=patch['cluster_centers'],width=patch.get('enrichment_sigma',base.enrichment_sigma)))
            if g!=base.grids: patch['grids']=g
        return patch
    def fnbm_stage(self,stage,targets,candidates=None):
        base=self.WORKING_CFG; rows=[]; models=[]; seen=set(); targets=list(targets)
        for patch in self.fnbm_candidates(stage) if candidates is None else candidates:
            start=time.perf_counter(); patch=dict(patch)
            try:
                patch=self._patch(base,patch,stage); cfg=replace(base,**patch); key=repr(cfg)
                if key in seen: continue
                seen.add(key); m=FNBM(self.problem,cfg).fnbm_solve(targets)
                if not m.converged or len(m.history)!=len(targets): raise ValueError('Incomplete target coverage')
                if not np.allclose([p for p,_ in m.history],targets,rtol=0,atol=1e-12): raise ValueError('Incorrect target coverage')
                metrics=[m.fnbm_metrics(v,p,'selection') for p,v in m.history]
                if not all(m.fnbm_accept(v,p,'selection') for p,v in m.history): raise ValueError('Selection residual/BC/admissibility rejected')
                scores=[v['rms'] for v in metrics]; score=float(base.rank_alpha*np.mean(scores)+base.rank_beta*np.max(scores))
                if not np.isfinite(score): raise ValueError('Nonfinite score')
                singular=np.linalg.svd(m.fnbm_jacobian(m.c,m.load),compute_uv=False)
                rank=int(np.sum(singular>singular[0]*(cfg.fnbm_rcond("corrector") or np.finfo(float).eps*max(len(singular),len(m.c))))) if len(singular) else 0
                if base.require_full_rank and rank<len(m.c): raise ValueError('Rank-deficient Jacobian')
                runtime=time.perf_counter()-start
                rows.append({'patch':patch,'score':score,'status':'ok','rank':m.basis.m,'jacobian_rank':rank,'runtime':runtime,'basis_dimension':len(m.c),'coverage':1.,'selection_rms':scores,'selection_max':max(v['max'] for v in metrics),'bc_max':max(v['bc_max'] for v in metrics)})
                models.append((score,m,runtime))
            except (ValueError,RuntimeError,TypeError,np.linalg.LinAlgError) as e:
                rows.append({'patch':patch,'status':'failed','reason':str(e),'runtime':time.perf_counter()-start})
        if not models:
            self.logs.append({'stage':stage,'candidates':_json(rows),'status':'failed','before':asdict(base)}); raise RuntimeError(f'No valid candidate at stage {stage}')
        if stage==5 and not self.select_seed:
            matches=[m for _,m,_ in models if m.cfg.seed==base.seed]
            if not matches:
                self.logs.append({'stage':stage,'candidates':_json(rows),'status':'failed','before':asdict(base)}); raise RuntimeError('Base seed failed robustness test')
            winner=matches[0]
        else:
            best=min(s for s,_,_ in models); near=[v for v in models if v[0]<=best+base.near_best_abs+base.near_best_rel*abs(best)]
            winner=min(near,key=lambda t:(len(t[1].c),t[2],t[0]))[1] if base.near_best_abs or base.near_best_rel else min(models,key=lambda t:t[0])[1]
        self.WORKING_CFG=winner.cfg; self.logs.append({'stage':stage,'status':'ok','candidates':_json(rows),'before':asdict(base),'after':asdict(winner.cfg)})
        winner.stages=list(self.logs); self.last_model=winner; return winner
    def fnbm_run(self,targets,final_targets=None,grids=None):
        targets=list(targets); final_targets=None if final_targets is None else list(final_targets)
        for stage in self.plan.stages:
            if any(log['stage']==stage.stage and log.get('status')=='ok' for log in self.logs): continue
            override=stage.patches if grids is None else grids.get(stage.stage,stage.patches)
            self.fnbm_stage(stage.stage,final_targets if stage.stage==6 and final_targets is not None else targets,override)
        if self.last_model is None: raise RuntimeError('No successful stage')
        return self.last_model
    def adapt(self,targets,final_targets=None,grids=None):
        started=time.perf_counter(); model=self.fnbm_run(targets,final_targets,grids)
        return FNBMExperimentResult(self,model,time.perf_counter()-started)
    def fnbm_checkpoint(self,path):
        if self.last_model is None: raise RuntimeError('No successful stage to checkpoint')
        p=Path(path); p.mkdir(parents=True,exist_ok=True); self.last_model.fnbm_export(p,include_holdout=False)
        self.initial_config.fnbm_save(p/'initial_config.json')
        (p/'adapter.json').write_text(json.dumps(_json({'logs':self.logs,'manual_history':self.manual_history,'select_seed':self.select_seed,'plan':[asdict(s) for s in self.plan.stages]}),allow_nan=False))
    @classmethod
    def fnbm_resume(cls,problem,path):
        p=Path(path); data=json.loads((p/'adapter.json').read_text()); plan=AdaptationPlan(tuple(FNBMStage(**s) for s in data['plan']))
        a=cls(problem,FNBMConfig.fnbm_load(p/'initial_config.json'),data['select_seed'],plan); a.logs=data['logs']; a.manual_history=data.get('manual_history',[]); a.last_model=FNBM.fnbm_restore(problem,p); a.WORKING_CFG=a.last_model.cfg; return a
    def fnbm_local_retry(self,targets,centers=(0.,),widths=(.04,.08,.16)):
        c=self.WORKING_CFG
        return self.fnbm_stage(4,targets,[{},*[{'enrichment_centers':tuple(centers),'cluster_centers':tuple(centers),'enrichment_sigma':w,'collocation':2*c.collocation} for w in widths]])
    def fnbm_basis_sweep(self,targets,dimensions=(16,24,32)):
        c=self.WORKING_CFG
        return self.fnbm_stage(4,targets,[{'keep_features':n,'raw_features':max(c.raw_features,2*n)} for n in dimensions])
