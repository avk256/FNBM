"""Result views retain a snapshot of the basis and problem for each path."""
from dataclasses import dataclass
import copy, hashlib, json
import numpy as np

class FNBMSolution:
    def __init__(self,solver,coefficients,load):
        self._solver=solver; self.coefficients=np.array(coefficients,copy=True); self.load=float(load); self.config=solver.cfg
    @property
    def basis_id(self): return hashlib.sha256(json.dumps([b.fnbm_state() for b in self._solver.bases],sort_keys=True).encode()).hexdigest()[:16]
    @property
    def residual_metrics(self): return self._solver.fnbm_metrics(self.coefficients,self.load,'train')
    @property
    def boundary_metrics(self): return {'bc_max':self.residual_metrics['bc_max']}
    @property
    def observables(self): return self._solver.problem.fnbm_observables(self)
    @property
    def converged(self): return self._solver.fnbm_accept(self.coefficients,self.load)
    @property
    def runtime(self): return self._solver.runtime
    def predict(self,x): return self.derivative(x,0)
    def derivative(self,x,order=1): return self._solver.fnbm_predict(x,self.coefficients,order,load=self.load)
    def spatial_residual(self,x): return self._solver.fnbm_spatial_residual(x,self.coefficients,self.load)
    def diagnostics(self): return self._solver.fnbm_diagnostics(self.coefficients,self.load)

class FNBMValidation:
    def __init__(self,rows): self.rows=rows
    def to_dataframe(self):
        import pandas as pd
        return pd.DataFrame(self.rows)
    def to_csv(self,*args,**kwargs): return self.to_dataframe().to_csv(*args,**kwargs)

class FNBMBatchResult(dict):
    def __init__(self): super().__init__(); self.failed_cases={}

class FNBMPath:
    def __init__(self,solver):
        self._solver=copy.copy(solver); self._solver.problem=copy.deepcopy(solver.problem); self._solver.c=solver.c.copy(); self._solver.history=copy.deepcopy(solver.history); self._solver.trace=copy.deepcopy(solver.trace)
        self.solutions=[FNBMSolution(self._solver,c,l) for l,c in solver.history]; self.converged=solver.converged
        self.accepted_steps=[t for t in solver.trace if t['status']=='accepted']; self.rejected_steps=[t for t in solver.trace if t['status']=='rejected']
        self.loads=[s.load for s in self.solutions]
        self.last_accepted_solution=FNBMSolution(self._solver,solver.c,solver.load) if self.accepted_steps else None
    def to_dataframe(self):
        import pandas as pd
        return pd.DataFrame([{'load':s.load,**{k:v for k,v in s.residual_metrics.items() if k!='blocks'},**s.observables,'basis_id':s.basis_id,'status':'accepted'} for s in self.solutions])
    def validate(self,grid='holdout'):
        import pandas as pd
        return FNBMValidation([{'load':s.load,**self._solver.fnbm_metrics(s.coefficients,s.load,grid),'accepted':self._solver.fnbm_accept(s.coefficients,s.load,grid)} for s in self.solutions])
    def export(self,path):
        from pathlib import Path
        self._solver.fnbm_export(path); p=Path(path); self.to_dataframe().to_csv(p/'solution_path.csv',index=False); self.validate().to_csv(p/'holdout_metrics.csv',index=False)
        import pandas as pd
        pd.DataFrame(self._solver.trace).to_csv(p/'continuation_trace.csv',index=False)

class FNBMExperimentResult:
    def __init__(self,adapter,model,runtime):
        self.manual_history=copy.deepcopy(getattr(adapter,"manual_history",[])); self.final_config=adapter.WORKING_CFG; self.initial_config=adapter.initial_config; self.paths=[model.fnbm_path()]; self.stage_history=copy.deepcopy(adapter.logs); self.runtime=runtime; self._model=model
        self.candidate_results=[{'stage':s['stage'],**c} for s in self.stage_history for c in s['candidates']]; self.failed_cases=[c for c in self.candidate_results if c['status']=='failed']
    @property
    def holdout_metrics(self): return self.paths[-1].validate()
    @property
    def basis_diagnostics(self): return self._model.fnbm_diagnostics()
    def stage_table(self):
        import pandas as pd
        return pd.DataFrame([{'stage':s['stage'],'status':s.get('status'),'candidates':len(s['candidates']),'successful':sum(c['status']=='ok' for c in s['candidates'])} for s in self.stage_history])
    def config_history(self):
        import pandas as pd
        return pd.DataFrame([{'stage':s['stage'],**s.get('after',s.get('before',{}))} for s in self.stage_history])
    def candidate_table(self):
        import pandas as pd
        return pd.DataFrame(self.candidate_results)
    def export(self,path):
        from pathlib import Path
        from dataclasses import asdict
        path=Path(path); self.paths[-1].export(path); self.initial_config.fnbm_save(path/'initial_config.json'); self.final_config.fnbm_save(path/'final_config.json')
        (path/'manual_config_history.json').write_text(json.dumps(self.manual_history,indent=2,allow_nan=False)); (path/'config_history.json').write_text(json.dumps(self.stage_history,indent=2,allow_nan=False)); self.stage_table().to_csv(path/'adaptation_stages.csv',index=False); self.candidate_table().to_csv(path/'candidate_results.csv',index=False)
        import pandas as pd
        pd.DataFrame([self.basis_diagnostics]).to_csv(path/'basis_diagnostics.csv',index=False)
