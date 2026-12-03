"""Optional user approximations, never reference solutions supplied by the library."""
import numpy as np

def fnbm_initial_guess(solver,predictor,load,initial=None):
    cfg=solver.cfg; p=solver.problem; mode=cfg.initial_guess_strategy
    info={'initial_strategy':mode}
    if mode=='legacy': return predictor,info
    if mode=='zero': return np.zeros_like(predictor),info
    if mode=='previous_state': return solver.c.copy(),info
    if mode=='tangent': return solver.c+(load-solver.load)*solver.fnbm_tangent(solver.c,solver.load),info
    if mode=='secant': return predictor,info # first increment has no secant history
    if mode=='transferred_solution':
        if initial is None: raise ValueError('Transferred coefficients required')
        return solver.c.copy(),info
    params={**solver.parameters,'load':load}
    if p.fnbm_initial_guess_source() not in ('user_approximation','linearized_problem','transferred_solution'):
        raise ValueError('Reference-derived initial guess forbidden')
    try:
        def field(x,parameters,k):
            if mode=='linearized_problem': return p.fnbm_linearized_guess(x,parameters,k)
            return p.fnbm_initial_guess(x,parameters) if k==0 else p.fnbm_initial_guess_derivatives(x,parameters,k)
        candidate=solver.project(field,cfg.projection_orders,cfg.projection_weights,cfg.projection_regularization,params)
        info['projection']=solver.projection_diagnostics
        if mode=='auto':
            candidates=[('previous_state',solver.c.copy()),('predictor',predictor),('user_defined',candidate)]
            scores=[solver.fnbm_metrics(c,load,'train')['rms'] for _,c in candidates]
            idx=int(np.argmin(scores)); info.update(initial_strategy=candidates[idx][0],initial_scores=dict(zip([n for n,_ in candidates],scores))); candidate=candidates[idx][1]
        return candidate,info
    except (ValueError,TypeError,RuntimeError) as exc:
        if mode!='auto': raise
        info.update(initial_strategy='predictor',initial_fallback=str(exc)); return predictor,info
