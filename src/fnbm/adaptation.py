"""Sequential residual-only tuning. No reference solution is accepted by the controller."""
from dataclasses import replace, asdict
import numpy as np
from .core import FNBM, FNBMConfig

class FNBMAdapter:
    def __init__(self,problem,config=None,select_seed=False):
        self.problem=problem; self.WORKING_CFG=config or FNBMConfig(); self.logs=[]; self.select_seed=select_seed

    def fnbm_candidates(self,stage):
        c=self.WORKING_CFG
        return {0:[{}],1:[{'continuation':v} for v in ('fixed_load','petrov_tangent','solution_controlled')],2:[{'svd_rcond':r,'derivative_weight':w} for r in (1e-7,1e-9,1e-11) for w in (0.5,1.)],3:[{'collocation':n,'max_nfev':k} for n,k in [(c.collocation,c.max_nfev),(2*c.collocation,c.max_nfev),(2*c.collocation,2*c.max_nfev)]],4:[{'dictionary':v} for v in ('single','multiscale','local_pou','multiscale_local')]+[{'dictionary':'multiscale','enrichment_centers':(0.,0.5),'cluster_centers':(0.,0.5)}],5:[{'seed':s} for s in (c.seed,c.seed+1,c.seed+2)],6:[{}]}[stage]

    def fnbm_stage(self,stage,targets,candidates=None):
        base=self.WORKING_CFG; rows=[]; models=[]; seen=set()
        for patch in self.fnbm_candidates(stage) if candidates is None else candidates:
            patch={k:v for k,v in patch.items() if k not in base.locked and k not in ('selection_points','holdout_points','locked')}
            try: cfg=replace(base,**patch)
            except (ValueError,TypeError) as e:
                rows.append({'patch':patch,'status':'failed','reason':str(e)}); continue
            key=repr(cfg)
            if key in seen: continue
            seen.add(key)
            try:
                m=FNBM(self.problem,cfg).fnbm_solve(targets)
                scores=[m.fnbm_metrics(c,p,'selection')['rms'] for p,c in m.history]
                score=float(.5*np.mean(scores)+.5*np.max(scores))
                if not np.isfinite(score): raise ValueError('Nonfinite score')
                rows.append({'patch':patch,'score':score,'status':'ok','rank':m.basis.m}); models.append((score,m))
            except (ValueError,RuntimeError,np.linalg.LinAlgError) as e:
                rows.append({'patch':patch,'status':'failed','reason':str(e)})
        if not models:
            self.logs.append({'stage':stage,'candidates':rows,'status':'failed'}); raise RuntimeError(f'No valid candidate at stage {stage}')
        if stage==5 and not self.select_seed:
            matches=[m for _,m in models if m.cfg.seed==base.seed]
            if not matches: raise RuntimeError('Base seed failed robustness test')
            winner=matches[0]
        else: winner=min(models,key=lambda t:t[0])[1]
        self.WORKING_CFG=winner.cfg
        self.logs.append({'stage':stage,'candidates':rows,'before':asdict(base),'after':asdict(winner.cfg)})
        winner.stages=list(self.logs)
        return winner

    def fnbm_run(self,targets,final_targets=None,grids=None):
        for stage in range(7):
            m=self.fnbm_stage(stage,final_targets if stage==6 and final_targets is not None else targets,None if grids is None else grids.get(stage))
        return m

    def fnbm_local_retry(self,targets,centers=(0.,), widths=(.04,.08,.16)):
        """Physics-only local refinement, generic analogue of RFG center fallback."""
        c=self.WORKING_CFG
        patches=[{}, *[{'enrichment_centers':tuple(centers),'cluster_centers':tuple(centers),'enrichment_sigma':w,'collocation':2*c.collocation} for w in widths]]
        return self.fnbm_stage(4,targets,patches)

    def fnbm_basis_sweep(self,targets,dimensions=(16,24,32)):
        c=self.WORKING_CFG
        return self.fnbm_stage(4,targets,[{'keep_features':n,'raw_features':max(c.raw_features,2*n)} for n in dimensions])
