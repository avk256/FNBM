from dataclasses import replace
import numpy as np
import pytest
import torch
from fnbm import FNBM, FNBMConfig, FNBMPoisson, FNBMBratu, FNBMProblem, FNBMAdapter, GridConfig, GridSpec

@pytest.fixture
def cfg(): return FNBMConfig(raw_features=24,keep_features=16,collocation=60,max_step=.2)

def test_independent_thresholds(cfg,tmp_path):
    c=replace(cfg,basis_svd_rcond=1e-7,corrector_lstsq_rcond=1e-13,tangent_lstsq_rcond='backend',projection_lstsq_rcond=1e-11)
    assert [c.fnbm_rcond(k) for k in ('basis','corrector','tangent','projection')]==[1e-7,1e-13,None,1e-11]
    c.fnbm_save(tmp_path/'c.json'); assert FNBMConfig.fnbm_load(tmp_path/'c.json')==c
    with pytest.raises(ValueError): replace(c,svd_rcond=1e-5)
    with pytest.raises(ValueError): replace(c,projection_lstsq_rcond=-1.)
    assert cfg.fnbm_rcond('corrector')==cfg.svd_rcond

@pytest.mark.parametrize('mode,extra',[('always',8),('on_rejection',0),('adaptive',0)])
def test_correction_budgets(cfg,mode,extra):
    m=FNBM(FNBMBratu(),replace(cfg,corrector_method='damped_gauss_newton',first_step_iterations=8,next_step_iterations=7,final_iterations=8,final_correction_mode=mode)).fnbm_solve([.2,.4]); a,b=m.trace
    assert a['first_budget']==8 and b['first_budget']==7
    assert a['final_budget']==extra and b['final_budget']==extra
    assert a['first_iterations']<=8 and a['final_iterations']<=8
    assert a['iterations']==a['first_iterations']+a['final_iterations']

class Hook(FNBMPoisson):
    def __init__(self): self.calls=[]
    def fnbm_initial_guess(self,x,parameters):
        self.calls.append(parameters['load']); return (parameters['load']*x*(1-x)/10)[:,None]
    def fnbm_initial_guess_derivatives(self,x,parameters,order=1): return (parameters['load']*(1-2*x)/10)[:,None] if order==1 else None
    def fnbm_admissible_transition(self,previous,candidate): return candidate.load-previous.load<=.101

def test_hook_retry_and_transition(cfg):
    p=Hook(); m=FNBM(p,replace(cfg,initial_guess_strategy='user_defined',projection_orders=(0,1),projection_weights=(1.,.25),first_step_iterations=8,next_step_iterations=6,final_iterations=8,final_correction_mode='always')).fnbm_solve([.2])
    assert p.calls==pytest.approx([.2,.1]); assert m.trace[0]['status']=='rejected'; assert m.trace[1]['first_budget']==8; assert m.trace[-1]['first_budget']==6
    assert m.load==pytest.approx(.2)
    assert 'holdout' not in m.cache

def test_missing_hook(cfg):
    m=FNBM(FNBMPoisson(),replace(cfg,initial_guess_strategy='auto')).fnbm_solve([.2]); assert 'initial_fallback' in m.trace[0]
    m=FNBM(FNBMPoisson(),replace(cfg,initial_guess_strategy='user_defined',max_retries=1))
    with pytest.raises(RuntimeError): m.fnbm_solve([.2])
    assert 'Missing projection' in m.trace[0]['reason']

class Mixed(FNBMProblem):
    nfields=2; order=1; linear=True; interval=(2.,4.)
    def fnbm_mask(self,s,j): return s*(1-s)
    def fnbm_lift(self,s,j,load): return load*(j+1)*s
    def fnbm_residual(self,x,f,load): return f[1]-load*torch.ones_like(f[1])
    def fnbm_field_scales(self): return np.array([1.,100.])

def test_derivative_projection(cfg):
    m=FNBM(Mixed(),replace(cfg,field_basis={'u1':{'keep_features':10}})); x=m.nodes; load=.4
    c=np.random.default_rng(3).normal(size=len(m.c))*.01
    v=m.project(lambda x,p,k:m.fnbm_predict(x,c,k,load), (0,1),(1.,.25),parameters={'load':load})
    for k in (0,1): np.testing.assert_allclose(m.fnbm_predict(x,v,k,load),m.fnbm_predict(x,c,k,load),atol=1e-8)
    assert len(m.projection_diagnostics)==2
    with pytest.raises(ValueError): m.project(np.zeros((len(x),1)))

def test_manual_config(cfg):
    a=FNBMAdapter(FNBMPoisson(),replace(cfg,grids=GridConfig(training=GridSpec('midpoint',60))))
    a.fnbm_update_config({'collocation':90}); assert a.WORKING_CFG.grids.training.points==90
    assert 'collocation' in a.WORKING_CFG.locked and a.manual_history
    m=a.fnbm_stage(4,[.2],[{'collocation':120}]); assert len(m.nodes)==90

def test_multicase(cfg,monkeypatch):
    original=FNBM.fnbm_metrics
    def guard(self,c,load,kind='holdout'):
        assert kind!='holdout'; return original(self,c,load,kind)
    monkeypatch.setattr(FNBM,'fnbm_metrics',guard)
    a=FNBMAdapter(FNBMPoisson(),cfg)
    result=a.fnbm_adapt_cases({'p':FNBMPoisson(),'b':FNBMBratu()},{'p':[.2],'b':[.2]},candidates=[{}, {'corrector_method':'linear_lstsq'}])
    assert set(result)=={'p','b'} and a.logs[-1]['candidates'][1]['status']=='failed'

def test_export_new_settings(cfg,tmp_path):
    m=FNBM(FNBMPoisson(),replace(cfg,acceptance_grid=GridSpec('random',31,seed=11),final_iterations=3,final_correction_mode='always')).fnbm_solve([.2]); m.fnbm_export(tmp_path)
    n=FNBM.fnbm_restore(m.problem,tmp_path); assert n.cfg==m.cfg and n.trace==m.trace
    np.testing.assert_array_equal(n.acceptance,m.acceptance)
