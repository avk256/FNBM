import numpy as np
import pytest
import torch
from dataclasses import replace
from .cases import cases
from . import case_rfg as rfg, case_5 as moment

CASES = list(cases())
@pytest.fixture(params=[pytest.param((k,p),id=k) for k,p in CASES])
def case(request): return request.param

def zero_fields(p,x):
    return [torch.zeros((len(x),p.nfields),dtype=torch.float64) for _ in range(p.order+1)]

def test_zero_equilibrium(case):
    name,p=case
    a,b=p.interval
    x=torch.linspace(a+.1*(b-a),b-.1*(b-a),9,dtype=torch.float64)
    f=zero_fields(p,x)
    blocks=p.fnbm_residual_blocks(x,f,0.,p.fnbm_prepare_physics(x))
    assert len(blocks)==p.nfields
    for key,v in blocks.items():
        expected=torch.zeros_like(x)
        if name.startswith(("6_1","6_2")) and key=="R2":
            expected=(1-p.nu**2)*x**2*p.physics.gammaP_bar_printed*p.h/p.a**3
        torch.testing.assert_close(v.reshape(-1),expected,atol=1e-12,rtol=1e-10)

def test_zero_boundary(case):
    _,p=case
    x=torch.tensor(p.interval,dtype=torch.float64)
    bc=p.fnbm_bc(x,zero_fields(p,x),0.)
    torch.testing.assert_close(bc,torch.zeros_like(bc),atol=1e-12,rtol=0)

def test_masks(case):
    _,p=case
    s=torch.tensor([0.,.25,.5,.75,1.],dtype=torch.float64)
    for k in range(p.nfields):
        v=p.fnbm_mask(s,k)
        assert v.shape==s.shape
        assert torch.isfinite(v).all()
    assert p.fnbm_mask(s,0)[0]==0
    assert p.fnbm_mask(s,1)[-1]==0

def test_loaded_residual(case):
    name,p=case
    a,b=p.interval
    x=torch.linspace(a+.1*(b-a),b-.1*(b-a),9,dtype=torch.float64)
    f=zero_fields(p,x)
    blocks=p.fnbm_residual_blocks(x,f,1.,p.fnbm_prepare_physics(x))
    assert all(torch.isfinite(v).all() for v in blocks.values())
    if name.startswith("rfg"):
        torch.testing.assert_close(blocks["R3"],torch.ones_like(x))
    if name.startswith(("3_1","3_2")):
        torch.testing.assert_close(blocks["R2"],(1-p.nu**2)*x**2*p.h**3/p.a**5)

@pytest.mark.parametrize("grading",rfg.GRADING_CASES)
def test_material_derivatives(grading):
    cfg=replace(rfg.BASE_PHYSICS,grading=grading)
    x=np.linspace(.1,.9,11); eps=1e-5
    E,nu,Ep,nup=rfg.material_properties_np(x,cfg)
    plus=rfg.material_properties_np(x+eps,cfg)
    minus=rfg.material_properties_np(x-eps,cfg)
    np.testing.assert_allclose(Ep,(plus[0]-minus[0])/(2*eps),rtol=1e-5,atol=1e-7)
    np.testing.assert_allclose(nup,(plus[1]-minus[1])/(2*eps),rtol=1e-5,atol=1e-7)
    assert np.all(E>=cfg.Em-1e-12) and np.all(E<=cfg.Ec+1e-12)

def test_ring_normalization():
    cfg=rfg.BASE_PHYSICS
    x=np.linspace(0,1,10001)
    from scipy.integrate import trapezoid
    assert trapezoid(rfg.ring_delta_np(x,cfg),x)==pytest.approx(1.,abs=1e-8)
    assert not rfg.ring_delta_np(x,replace(cfg,stiffened=False)).any()

def test_moment_initial_derivative():
    p=moment.EdgeMomentProblem(moment.PHYSICS)
    x=np.linspace(.1,.9,9); par={"load":.01}; eps=1e-5
    fd=(p.fnbm_initial_guess(x+eps,par)-p.fnbm_initial_guess(x-eps,par))/(2*eps)
    np.testing.assert_allclose(p.fnbm_initial_guess_derivatives(x,par,1),fd,atol=1e-10)
