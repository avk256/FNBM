import numpy as np
import pytest
import torch
from dataclasses import replace
from fnbm import *
from fnbm.benchmarks import *

@pytest.fixture(scope='module')
def cfg(): return FNBMConfig(raw_features=24,keep_features=16,collocation=60)

@pytest.fixture(scope='module')
def poisson(cfg): return FNBM(FNBMPoisson(),cfg).fnbm_solve([1.])

def test_P01():
    x=torch.linspace(0,1,101,dtype=torch.float64)
    v,dx,dxx=FNBMBasis.fnbm_differentiate(lambda t:(torch.sin(torch.pi*t)/torch.pi**2)[:,None],x,2)
    assert torch.max(torch.abs(dxx[:,0]+torch.sin(torch.pi*x)))<1e-12
    assert torch.max(torch.abs(v[[0,-1]]))<1e-12

def test_basis(cfg):
    b=FNBMBasis(cfg); x=np.linspace(0,1,11); H,dH=b.fnbm_raw_derivatives(x,1)
    assert H.shape==(11,cfg.raw_features)
    assert all(not t.requires_grad for w,z,_,_ in b.groups for t in (w,z))
    w,z,_,_=b.groups[0]; z0=torch.tensor(x[:,None])@w+z
    np.testing.assert_allclose(dH[:,:w.shape[1]],w*(1-torch.tanh(z0)**2),atol=1e-12)
    np.testing.assert_allclose(b.V,FNBMBasis(cfg).V,atol=1e-12)

def test_P02(poisson):
    m=poisson; x=m.holdout; err=m.fnbm_predict(x)[:,0]-fnbm_poisson_exact(x)
    assert fnbm_rms(err)<1e-3 and np.max(abs(err))<1e-2
    assert m.fnbm_metrics(m.c,1)['rms']<1e-3
    assert np.max(abs(m.fnbm_predict([0,1])))<1e-12


    # J=m.fnbm_jacobian(m.c,1); z=np.zeros_like(m.c)
    # np.testing.assert_allclose(m.fnbm_residual(m.c,1),m.fnbm_residual(z,1)+J@m.c,atol=1e-9)

    J = m.fnbm_jacobian(m.c, 1)
    z = np.zeros_like(m.c)

    r_c = m.fnbm_residual(m.c, 1).detach().cpu().numpy()
    r_z = m.fnbm_residual(z, 1).detach().cpu().numpy()

    np.testing.assert_allclose(
        r_c,
        r_z + J @ m.c,
        atol=1e-9
    )

def test_soft_bc(cfg):
    class Soft(FNBMPoisson):
        def fnbm_mask(self,s,field): return torch.ones_like(s)
    m=FNBM(Soft(),replace(cfg,bc_tol=1e-6)).fnbm_solve([1])
    assert np.max(abs(m.fnbm_predict([0,1])))<1e-6

@pytest.mark.parametrize('theta',[1.,2.,4.,6.])
def test_B01(theta):
    x=np.linspace(0,1,101); u=fnbm_bratu_exact(x,theta); lam=fnbm_bratu_lambda(theta)
    assert np.max(abs(-theta**2/(2*np.cosh(theta*(x-.5)/2)**2)+lam*np.exp(u)))<1e-11
    assert max(abs(u[0]),abs(u[-1]))<1e-12

@pytest.fixture(scope='module')
def bratu(cfg): return FNBM(FNBMBratu(),cfg).fnbm_solve([.5,1.])

def test_B02(bratu):
    m=bratu; x=m.holdout; theta=fnbm_bratu_theta(1.)
    assert fnbm_rms(m.fnbm_predict(x)[:,0]-fnbm_bratu_exact(x,theta))<1e-3
    assert m.fnbm_metrics(m.c,1)['rms']<1e-3
    v=np.random.default_rng(1).normal(size=len(m.c)); h=1e-6
    fd=(m.fnbm_residual(m.c+h*v,1)-m.fnbm_residual(m.c-h*v,1))/(2*h)
    np.testing.assert_allclose(m.fnbm_jacobian(m.c,1)@v,fd,rtol=1e-5,atol=1e-6)
    assert fnbm_rms(m.fnbm_predict(x)[:,0]-fnbm_bvp(m.problem,1).sol(x)[0])<1e-3

@pytest.mark.parametrize('mode',['fixed_load','petrov_tangent','solution_controlled'])
def test_B03(cfg,mode):
    m=FNBM(FNBMBratu(),replace(cfg,continuation=mode)).fnbm_solve([.2,.6,1.])
    assert len(m.history)==3 and all(t['rms']<=cfg.residual_tol for t in m.trace if t['status']=='accepted')
    assert m.load==1.

@pytest.mark.integration
def test_B04():
    lam=2.; cfg=FNBMConfig(raw_features=60,keep_features=30,collocation=140,svd_rcond=1e-11)
    m=FNBM(FNBMBratu(),cfg); c=m.fnbm_project((12*m.nodes*(1-m.nodes))[:,None]); m.fnbm_solve([lam],initial=c,start_load=lam)
    x=m.holdout; u=m.fnbm_predict(x)[:,0]
    assert fnbm_rms(u-fnbm_bratu_exact(x,fnbm_bratu_theta(lam,True)))<1e-3
    assert np.max(u)>2 and m.fnbm_metrics(m.c,lam)['rms']<1e-3
    assert fnbm_rms(u-fnbm_bvp(m.problem,lam,True).sol(x)[0])<1e-3

@pytest.mark.integration
def test_X01(cfg,tmp_path):
    a=FNBMAdapter(FNBMPoisson(),replace(cfg,locked=('seed',)))
    grids={0:[{}],1:[{'continuation':'fixed_load'}],2:[{'derivative_weight':.5}],3:[{'collocation':65}],4:[{'dictionary':'multiscale','enrichment_centers':(.5,)}],5:[{'seed':99}],6:[{}]}
    m=a.fnbm_run([1.],grids=grids)
    assert len(m.stages)==7 and m.cfg.seed==cfg.seed and m.cfg.collocation==65 and m.cfg.derivative_weight==.5
    assert not np.intersect1d(m.nodes,m.holdout).size and not np.intersect1d(m.selection,m.holdout).size
    m.fnbm_export(tmp_path); r=FNBM.fnbm_restore(m.problem,tmp_path)
    assert r.cfg==m.cfg; np.testing.assert_allclose(r.fnbm_predict(r.holdout),m.fnbm_predict(m.holdout),atol=1e-12)

def test_rejection(cfg):
    class Bad(FNBMPoisson):
        def fnbm_admissible(self,x,fields,load): return False
    m=FNBM(Bad(),replace(cfg,max_retries=2))
    with pytest.raises(RuntimeError): m.fnbm_solve([1.])
    assert m.load==0 and all(t['status']=='rejected' for t in m.trace)

def test_mixed_physical_coordinates(cfg):
    class Mixed(FNBMProblem):
        interval=(2.,4.); nfields=2; order=1; linear=True
        def fnbm_mask(self,s,field): return s if field==0 else torch.ones_like(s)
        def fnbm_residual(self,x,f,load): return torch.stack((f[1][:,0]-f[0][:,1],f[1][:,1]+load*torch.ones_like(x)),1)
        def fnbm_bc(self,x,f,load): return torch.stack((f[0][0,0],f[0][-1,0]))
    m=FNBM(Mixed(),replace(cfg,bc_tol=1e-6)).fnbm_solve([1.]); x=m.holdout
    np.testing.assert_allclose(m.fnbm_predict(x)[:,0],(x-2)*(4-x)/2,atol=1e-5)
    np.testing.assert_allclose(m.fnbm_predict(x)[:,1],3-x,atol=1e-5)
    assert m.fnbm_diagnostics()['jacobian_rank']>0
    assert fnbm_rms(m.fnbm_spatial_residual(x))<1e-3

def test_local_retry_and_sweep(cfg):
    a=FNBMAdapter(FNBMPoisson(),cfg)
    m=a.fnbm_local_retry([1.],centers=(.5,),widths=(.1,)); assert len(m.stages[-1]['candidates'])==2
    m=a.fnbm_basis_sweep([1.],dimensions=(12,16)); assert len(m.stages[-1]['candidates'])==2
