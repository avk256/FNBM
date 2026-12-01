"""Independent v0.2.0 unit, integration and regression scenarios."""
from dataclasses import replace
import json
import numpy as np
import pytest
import torch
from fnbm import *
from fnbm.correctors import fnbm_equilibrate
from fnbm.benchmarks import fnbm_bratu_exact, fnbm_bratu_theta, fnbm_poisson_exact

D=torch.float64

@pytest.fixture
def small(): return FNBMConfig(raw_features=24,keep_features=16,collocation=60)

@pytest.mark.parametrize('kind',['uniform','midpoint','chebyshev','boundary_clustered','interior_clustered','multiregion_clustered','residual_adaptive','random','custom'])
def test_grid_modes(kind):
    spec=GridSpec(kind,20,centers=(.25,.75),exclude=(.5,),custom=(.1,.2,.5,.9))
    x=spec.fnbm_nodes(avoid=(.1,))
    assert np.all(np.diff(x)>0) and np.all((x>=0)&(x<=1)) and not np.any(np.isclose(x,.5,atol=1e-10))
    np.testing.assert_array_equal(x,spec.fnbm_nodes(avoid=(.1,)))

def test_independent_grid_cache(small):
    g=GridConfig(training=GridSpec('boundary_clustered',60),selection=GridSpec('midpoint',71),holdout=GridSpec('random',92),reference=GridSpec('chebyshev',100))
    m=FNBM(FNBMPoisson(),replace(small,grids=g))
    assert not np.intersect1d(m.nodes,m.selection).size and not np.intersect1d(m.nodes,m.holdout).size
    assert 'holdout' not in m.cache
    m.fnbm_solve([1]); assert 'holdout' not in m.cache
    assert m.fnbm_metrics(m.c,1,'holdout')['rms']<1e-3

@pytest.mark.parametrize('mode',['values','values_d1','values_d1_d2','weighted_derivatives'])
def test_svd_and_deep_basis(small,mode):
    cfg=replace(small,family='deep_tanh',svd_mode=mode,derivative_weights=(1.,.3,.1),enrichment=(LocalEnrichment(.4,.05,'hermite'),))
    b=FNBMBasis(cfg); x=np.linspace(.1,.9,17)
    assert b.m<=b.rank and b.V.shape[0]==cfg.raw_features+3
    h,dh,d2=b.fnbm_features(x,2)
    assert np.isfinite(d2.numpy()).all()
    restored=FNBMBasis(cfg,state=b.fnbm_state()); np.testing.assert_array_equal(h,restored.fnbm_features(x)[0])
    assert all(not w.requires_grad for group in b.deep for w,z in group)

@pytest.mark.parametrize('mode,sign',[('even',1),('odd',-1)])
def test_parity_and_local_enrichment(small,mode,sign):
    cfg=replace(small,input_mode=mode,dictionary='multiscale_local',deterministic_centers=(.4,),enrichment_centers=(.3,))
    b=FNBMBasis(cfg); x=np.linspace(0,.9,11); a=b.fnbm_features(x,2); z=b.fnbm_features(-x,2)
    for k in range(3): np.testing.assert_allclose(a[k],sign*(-1)**k*z[k],atol=1e-9,rtol=1e-9)
    assert np.max(abs(a[1 if sign==1 else 0][0].numpy()))<1e-10

def test_custom_transform_and_composite(small):
    cfg=replace(small,dictionary='composite',input_mode='custom')
    b=FNBMBasis(cfg,transform=lambda s:torch.stack((s,s*s,s**3),1),custom_features=lambda s:torch.sin(7*s)[:,None])
    assert b.fnbm_raw(torch.linspace(0,1,9,dtype=D)).shape==(9,25)

def test_nested_auto_manual_locked(small,tmp_path):
    cfg=FNBMConfig(basis=BasisConfig(raw_features=24,keep_features='Auto',seed=42),corrector=CorrectorConfig(method='Auto'),continuation=ContinuationConfig(method='Auto',max_step=.2),adaptation=AdaptationConfig(locked=('basis.seed',)))
    assert cfg.seed==42 and cfg.max_step==.2 and 'keep_features' in cfg.auto_fields and 'seed' in cfg.locked
    assert replace(cfg,keep_features=12).keep_features==12
    cfg.fnbm_save(tmp_path/'c.json'); assert FNBMConfig.fnbm_load(tmp_path/'c.json')==cfg
    a=FNBMAdapter(FNBMPoisson(),cfg); m=a.fnbm_stage(2,[.2],[{'keep_features':12,'seed':99,'raw_features':32,'residual_tol':1.}]); assert m.cfg.keep_features==12 and m.cfg.seed==42 and m.cfg.raw_features==24 and m.cfg.residual_tol==cfg.residual_tol

@pytest.mark.parametrize('method',['gauss_newton','damped_gauss_newton','equilibrated_gauss_newton','trust_region','levenberg_marquardt'])
def test_nonlinear_correctors(small,method):
    cfg=replace(small,corrector_method=method,max_nfev=30,continuation='fixed_load',damping=1e-12)
    m=FNBM(FNBMBratu(),cfg).fnbm_solve([.5,1]); err=m.fnbm_predict(m.holdout)[:,0]-fnbm_bratu_exact(m.holdout,fnbm_bratu_theta(1.))
    assert fnbm_rms(err)<1e-3 and m.fnbm_metrics(m.c,1)['rms']<1e-3

def test_equilibration():
    J=np.array([[1e-4,0],[0,1e4],[3,2.]]); c=np.array([1.,-2.]); r=-J@c
    A,b,dc=fnbm_equilibrate(J,r)
    np.testing.assert_allclose(dc*np.linalg.lstsq(A,-b,rcond=None)[0],c,atol=1e-10)

@pytest.mark.parametrize('tangent',['auto','analytical','finite_difference'])
def test_petrov_parameter_derivative(small,tangent):
    class P(FNBMPoisson):
        def fnbm_parameter_derivative(self,solver,c,load):
            if tangent!='analytical': return None
            return np.r_[-np.sin(np.pi*solver.nodes),0.,0.]
    m=FNBM(P(),replace(small,tangent_method=tangent)); v=m.fnbm_tangent(m.c,0.)
    np.testing.assert_allclose(m.fnbm_predict(m.nodes,v)[:,0],fnbm_poisson_exact(m.nodes),atol=1e-6)

@pytest.mark.integration
def test_load_dependent_lifting_and_equilibrium(small):
    class Lift(FNBMProblem):
        linear=True
        def fnbm_mask(self,s,field): return s*(1-s)
        def fnbm_lift(self,s,field,load): return 1+s*load
        def fnbm_residual_blocks(self,x,f,load,physics): return {'eq':-f[2][:,0]-physics['forcing']}
        def fnbm_prepare_physics(self,x): return {'forcing':torch.ones_like(x)*2}
        def fnbm_bc(self,x,f,load): return f[0][:,0]-torch.stack((torch.tensor(1.,dtype=D),torch.as_tensor(1+load,dtype=D)))
        def fnbm_residual_scales(self): return {'eq':2.}
        def fnbm_control_quantity(self,s): return float(s.predict([1])[0,0])
        def fnbm_observables(self,s): return {'end':float(s.predict([1])[0,0])}
    m=FNBM(Lift(),replace(small,initial_equilibrium=True,continuation='solution_controlled',solution_step=.2)); path=m.solve([.2,.4]); x=m.holdout
    np.testing.assert_allclose(path.solutions[0].predict(x)[:,0],1+.2*x+x*(1-x),atol=1e-6)
    np.testing.assert_allclose(path.solutions[1].predict(x)[:,0],1+.4*x+x*(1-x),atol=1e-6)
    assert path.solutions[0].observables['end']==pytest.approx(1.2)
    assert path.accepted_steps[0]['load']==0.
    assert path.validate().to_dataframe()['accepted'].all()

@pytest.mark.integration
def test_fourth_order(small):
    class Fourth(FNBMProblem):
        linear=True; order=4
        def fnbm_mask(self,s,field): return s*s*(1-s)**2
        def fnbm_residual(self,x,f,load): return f[4][:,0]-24*load
    m=FNBM(Fourth(),replace(small,svd_mode='values_d1_d2')).fnbm_solve([1]); x=m.holdout
    np.testing.assert_allclose(m.fnbm_predict(x)[:,0],x*x*(1-x)**2,atol=1e-5)
    np.testing.assert_allclose(m.fnbm_predict([0,1],order=1),0,atol=1e-12)

@pytest.mark.integration
def test_radial_singular_and_independent_fields(small):
    class Radial(FNBMProblem):
        linear=True; order=1; nfields=2
        def fnbm_field_names(self): return ('u','q')
        def fnbm_mask(self,s,field): return (1-s*s) if field==0 else torch.ones_like(s)
        def fnbm_residual_blocks(self,x,f,load): return {'constitutive':f[1][:,0]-f[0][:,1], 'radial':f[1][:,1]+f[0][:,1]/x+4*load}
        def fnbm_critical_points(self): return (CriticalPoint(0.,'boundary'),)
    cfg=replace(small,field_basis={'u':BasisConfig(input_mode='even',keep_features=12),'q':BasisConfig(input_mode='odd',keep_features=10)})
    m=FNBM(Radial(),cfg).fnbm_solve([1]); x=m.holdout
    np.testing.assert_allclose(m.fnbm_predict(x)[:,0],1-x*x,atol=1e-5)
    np.testing.assert_allclose(m.fnbm_predict(x)[:,1],-2*x,atol=1e-5)
    assert m.sizes==[12,10] or m.sizes[0]<=12 and m.sizes[1]<=10
    assert 'radial' in m.fnbm_metrics(m.c,1)['blocks']

@pytest.mark.integration
def test_material_continuation_and_transfer(small):
    class Material(FNBMPoisson):
        grading=1.
        def fnbm_residual_blocks(self,x,f,load,physics): return {'eq':-physics['k']*f[2][:,0]-load*torch.sin(torch.pi*x)}
        def fnbm_prepare_physics(self,x): return {'k':self.grading*(1+x*0)}
        def fnbm_metadata(self): return {**super().fnbm_metadata(),'grading':self.grading}
    m=FNBM(Material(),small).fnbm_solve([1.]); old=m.fnbm_path().solutions[-1]; n=FNBM(Material(),replace(small,enrichment_centers=(.5,),raw_features=32,keep_features=20))
    c=n.fnbm_transfer_solution(old); np.testing.assert_allclose(n.fnbm_predict(n.nodes,c),old.predict(n.nodes),atol=1e-5)
    paths=m.continue_parameter('grading',[.8,.5],{'load':1.}); x=m.holdout
    np.testing.assert_allclose(paths[-1].solutions[-1].predict(x)[:,0],2*fnbm_poisson_exact(x),atol=1e-5)
    np.testing.assert_allclose(old.predict(x)[:,0],fnbm_poisson_exact(x),atol=1e-5)
    assert m.parameters['grading']==.5 and len(m.parameter_trace)==2

@pytest.mark.integration
def test_blind_checkpoint_resume_and_exact_basis(small,tmp_path,monkeypatch):
    orig=FNBM.fnbm_metrics; accept=FNBM.fnbm_accept
    def guard(self,c,load,kind='holdout'):
        assert kind!='holdout','holdout accessed during tuning'; return orig(self,c,load,kind)
    with monkeypatch.context() as mp:
        mp.setattr(FNBM,'fnbm_metrics',guard)
        a=FNBMAdapter(FNBMPoisson(),small)
        a.fnbm_stage(0,[.5],[{}]); a.fnbm_stage(1,[.5],[{'continuation':'secant'}]); a.fnbm_checkpoint(tmp_path/'checkpoint')
        b=FNBMAdapter.fnbm_resume(a.problem,tmp_path/'checkpoint')
        np.testing.assert_array_equal(a.last_model.basis.V,b.last_model.basis.V)
        result=b.adapt([.5],grids={2:[{'svd_mode':'values_d1_d2'}],3:[{'corrector_method':'damped_gauss_newton'}],4:[{'enrichment_centers':(.5,)}],5:[{}],6:[{}]})
    assert len(result.stage_history)==7 and result.final_config.svd_mode=='values_d1_d2'
    result.export(tmp_path/'run'); m=result._model
    # A saved v0.2 state does not require computing a new SVD.
    with monkeypatch.context() as mp:
        def forbidden(*a,**k): raise AssertionError('SVD regeneration')
        mp.setattr(torch.linalg,'svd',forbidden); restored=FNBM.fnbm_restore(m.problem,tmp_path/'run')
    np.testing.assert_array_equal(m.basis.V,restored.basis.V)
    np.testing.assert_array_equal(m.fnbm_predict(m.holdout),restored.fnbm_predict(m.holdout))
    assert (tmp_path/'run'/'candidate_results.csv').exists()

@pytest.mark.integration
def test_reject_selection_invalid(small):
    class BadSelection(FNBMPoisson):
        def fnbm_admissible(self,x,fields,load): return len(x)!=small.selection_points
    a=FNBMAdapter(BadSelection(),small)
    with pytest.raises(RuntimeError): a.fnbm_stage(0,[.2])
    assert a.WORKING_CFG==small and a.logs[-1]['status']=='failed'

def test_strict_rollback_and_batch(small):
    class Bad(FNBMPoisson):
        def fnbm_admissible(self,x,f,load): return load<=.2
    m=FNBM(Bad(),replace(small,max_retries=2,max_step=.2));
    with pytest.raises(RuntimeError): m.fnbm_solve([.2,.6])
    assert m.load==pytest.approx(.2) and not m.converged and m.fnbm_path().last_accepted_solution is not None
    batch=FNBM(FNBMPoisson(),small).solve_cases({'good':FNBMPoisson(),'bad':Bad()},[.5]); assert 'good' in batch and 'bad' in batch.failed_cases
