# Source: Plaut_Section7_1_Rigid_Hub_FNBM_v020rc2_Colab.ipynb
import math
from dataclasses import dataclass, replace, asdict, fields
import numpy as np
import torch
from scipy.integrate import solve_bvp
from fnbm import FNBM, FNBMConfig, FNBMProblem, FNBMAdapter, GridConfig, GridSpec, LocalEnrichment


@dataclass(frozen=True)
class Physics:
    xi: float=15.
    nu: float=.3
    a: float=1.
    E: float=1.
    beta: float=.3
    outer_bc: str='clamped'
    point_load_eps: float=.002
    bvp_tol: float=2e-5
    bvp_max_delta_force: float=10.

def h_from_xi(xi,nu,a=1.):
    return a*math.sqrt(12*(1-nu**2)/float(xi)**3)

def flexural_rigidity(E,h,nu):
    return E*h**3/(12*(1-nu**2))

def numerical_inner_radius(cfg):
    return cfg.a*(cfg.beta if cfg.beta>0 else cfg.point_load_eps)

def force_from_lambda(load_value,cfg):
    return load_value*cfg.E*h_from_xi(cfg.xi,cfg.nu,cfg.a)**4/cfg.a**2

PHYSICS=Physics()

BETAS=tuple(i/10 for i in range(8))

BCS=('clamped','simply_supported')

CASES=tuple((bc,b) for bc in BCS for b in BETAS)

SEARCH_CASES=(('clamped',.1),('simply_supported',.1))

SEARCH_CURVE_POINTS=8

FINAL_CURVE_POINTS=21

SEARCH_TARGETS=np.linspace(0,150,SEARCH_CURVE_POINTS)[1:]

FINAL_TARGETS=np.linspace(0,150,FINAL_CURVE_POINTS)[1:]

BASE_SEED=20260915

RUN_BASIS_ROBUSTNESS=True

RUN_POINT_LIMIT_STUDY=True

RUN_BVP=True

class RigidHubProblem(FNBMProblem):
    nfields=6
    order=1
    def __init__(self,physics):
        self.physics=physics
        self.a,self.E,self.nu=physics.a,physics.E,physics.nu
        self.h=h_from_xi(physics.xi,self.nu,self.a)
        self.D=flexural_rigidity(self.E,self.h,self.nu)
        self.b=numerical_inner_radius(physics)
        self.L=self.a-self.b
        self.interval=(self.b,self.a)
    def fnbm_field_names(self):
        return ('u','w','phi','Qcorr','p','k')
    def fnbm_mask(self,s,field):
        one=torch.ones_like(s)
        ph=s*(1-s) if self.physics.outer_bc=='clamped' else s
        return (self.h*s*(1-s),self.h*(1-s),ph,self.D/self.a**2*one,self.h/self.L*one,one/self.L)[field]
    def force(self,load):
        return load*self.E*self.h**4/self.a**2
    def fnbm_residual_blocks(self,x,fields,load,physics=None):
        u,w,ph,Q,p,k=fields[0].unbind(1)
        du,dw,dph,dQ,dp,dk=fields[1].unbind(1)
        r=x.reshape(-1)
        E,h,D,nu=self.E,self.h,self.D,self.nu
        Fload=self.force(load)
        if self.physics.beta<=0:
            Q=Q-Fload/(2*math.pi*r)
            dQ=dQ+Fload/(2*math.pi*r*r)
        cp=torch.cos(ph); sp=torch.sin(ph); tp=torch.tan(ph)
        rp=r+u
        cp=torch.where(torch.abs(cp)<1e-9,torch.sign(cp)*1e-9+(cp==0)*1e-9,cp)
        rp=torch.where(torch.abs(rp)<1e-12,torch.sign(rp)*1e-12+(rp==0)*1e-12,rp)
        R1=E*h*(1-nu)*(1+p)*r*((1+p)*r-rp*cp) + E*h*rp*(r*r*dp+r*r*(1+p)*k*tp+nu*(p*r-u)*cp) -(1-nu**2)*rp*r*r*Q*k/cp
        R2=E*h*(1+p)*(nu*(1+p)*r+(u-nu*r)*cp)*tp + E*h*rp*((1+p)*r+(nu*u-r)*cp)*k +(1-nu**2)*((1+p)*Q+rp*dQ)*r*cp
        R3=D*(1-nu)*(1+p)*(r*k-sp)*r*cp + D*rp*(r*r*dk+nu*r*k*cp-nu*sp)*cp + rp*(1+p)*r*r*Q
        return dict(zip(('R1','R2','R3','R4','R5','R6'),(R1/(E*h*self.a**2),R2/(E*h*self.a),R3/(D*self.a),dw-(1+p)*tp,du-p,dph-k)))
    def fnbm_residual_scales(self):
        return dict(zip(('R1','R2','R3','R4','R5','R6'),(1.,1.,1.,1.,10.,10.)))
    def fnbm_bc(self,x,fields,load):
        yb,ya=fields[0][0],fields[0][-1]
        Fload=self.force(load)
        out=[]
        if self.physics.outer_bc=='simply_supported':
            out.append(self.a*fields[1][-1,2]+self.nu*torch.sin(ya[2]))
        if self.physics.beta>0:
            force_bc=self.a**2/self.D*(yb[3]+Fload/(2*math.pi*self.b))
        else:
            uo,wo,pho,Qcorr,po,ko=ya.unbind(0)
            Qo=Qcorr-Fload/(2*math.pi*self.a)
            Nr=self.E*self.h/(1-self.nu**2)*((1+po)/torch.cos(pho)-1+self.nu*uo/self.a)
            force_bc=self.a/self.D*(2*math.pi*self.a*(Qo*torch.cos(pho)+Nr*torch.sin(pho))+Fload)
        out.append(force_bc)
        return torch.stack(out)
    def fnbm_bc_scales(self):
        return 20.
    def fnbm_initial_state(self,x,load):
        return np.zeros((len(x),6))
    def fnbm_admissible(self,x,fields,load):
        u,w,ph,Q,p,k=fields[0].unbind(1)
        return bool(torch.isfinite(fields[0]).all() and torch.isfinite(fields[1]).all() and ((x.reshape(-1)+u)>0).all() and (torch.cos(ph)>1e-8).all() and (w>=-1e-8*self.h).all())
    def fnbm_observables(self,solution):
        y=solution.predict(np.array([self.b,self.a]))
        return {'w0_over_h':float(y[0,1]/self.h),'edge_rotation':abs(float(y[1,2]))}
    def fnbm_control_quantity(self,solution):
        return self.fnbm_observables(solution)['w0_over_h']
    def fnbm_metadata(self):
        return {**super().fnbm_metadata(),**asdict(self.physics),'h':self.h,'D':self.D,'numerical_b':self.b}

def make_problem(case,eps=None):
    bc,beta=case
    return RigidHubProblem(replace(PHYSICS,outer_bc=bc,beta=beta,point_load_eps=PHYSICS.point_load_eps if eps is None else eps))

PROBLEMS={case:make_problem(case) for case in CASES}

import pandas as pd

def solve_gr_hub_bvp(load_value, cfg, previous=None, nmesh=260, max_nodes=40000):
    """Independent SciPy solve_bvp reference for Plaut Section 7.1."""
    a, E, nu = cfg.a, cfg.E, cfg.nu
    h = h_from_xi(cfg.xi, nu, a)
    D = flexural_rigidity(E, h, nu)
    F = float(force_from_lambda(float(load_value), cfg))
    b = numerical_inner_radius(cfg)
    r = np.linspace(b, a, int(nmesh))

    def ode(rr, y):
        u, w, ph, Q, up, php = y
        x = np.maximum(rr, b)
        cp = np.cos(ph); sp = np.sin(ph); tp = np.tan(ph)
        rp = x + u
        cp_safe = np.where(np.abs(cp) < 1e-10, np.sign(cp)*1e-10 + (cp == 0)*1e-10, cp)
        rp_safe = np.where(np.abs(rp) < 1e-12, np.sign(rp)*1e-12 + (rp == 0)*1e-12, rp)

        A1 = E*h*(1-nu)*(1+up)*x*((1+up)*x-rp*cp)
        upp = (
            -A1/(E*h*rp_safe)
            - x*x*(1+up)*php*tp
            - nu*(up*x-u)*cp
            + (1-nu**2)*x*x*Q*php/(E*h*cp_safe)
        )/(x*x)

        A2 = E*h*(1+up)*(nu*(1+up)*x+(u-nu*x)*cp)*tp
        B2 = E*h*rp*((1+up)*x+(nu*u-x)*cp)*php
        Qp = (-(A2+B2)/((1-nu**2)*x*cp_safe) - (1+up)*Q)/rp_safe

        phpp = (
            -(1-nu)*(1+up)*(x*php-sp)*x/rp_safe
            - nu*x*php*cp + nu*sp
            - (1+up)*x*x*Q/(D*cp_safe)
        )/(x*x)

        wp = (1+up)*tp
        return np.vstack([up, wp, php, Qp, upp, phpp])

    def bc_annular(ya, yb):
        Mr_a = D*(yb[5] + nu*np.sin(yb[2])/a)
        inner = [ya[0], ya[2], ya[3] + F/(2*np.pi*b)]
        if cfg.outer_bc == 'clamped':
            outer = [yb[0], yb[1], yb[2]]
        elif cfg.outer_bc == 'simply_supported':
            outer = [yb[0], yb[1], Mr_a]
        else:
            raise ValueError(cfg.outer_bc)
        return np.asarray(inner + outer)

    def bc_point_limit(ya, yb):
        # b/a = 0 is the central concentrated-load limit.
        # The center is evaluated at r=eps*a and the total vertical-force
        # condition is imposed at r=a, following Plaut Eq. (13).
        uo, wo, pho, Qo, upo, phpo = yb
        Nr_a = E*h/(1-nu**2)*((1+upo)/np.cos(pho) - 1 + nu*uo/a)
        vertical = 2*np.pi*a*(Qo*np.cos(pho) + Nr_a*np.sin(pho)) + F
        Mr_a = D*(phpo + nu*np.sin(pho)/a)
        inner = [ya[0], ya[2]]
        if cfg.outer_bc == 'clamped':
            outer = [uo, wo, pho, vertical]
        elif cfg.outer_bc == 'simply_supported':
            outer = [uo, wo, Mr_a, vertical]
        else:
            raise ValueError(cfg.outer_bc)
        return np.asarray(inner + outer)

    bc = bc_annular if cfg.beta > 0 else bc_point_limit

    if previous is not None:
        y0 = previous.sol(r)
    else:
        # Smooth small-load initial shape. Continuation handles larger loads.
        amp = (float(load_value)/150.0)*4.0*h
        s = (r-b)/(a-b)
        if cfg.outer_bc == 'clamped':
            wguess = amp*(1 - 3*s*s + 2*s*s*s)
            phguess = amp*(-6*s + 6*s*s)/(a-b)
        else:
            wguess = amp*(1-s*s)
            phguess = -2*amp*s/(a-b)
        Qguess = -F/(2*np.pi*np.maximum(r, b)) if F != 0 else np.zeros_like(r)
        y0 = np.vstack([
            np.zeros_like(r),
            wguess,
            phguess,
            Qguess,
            np.zeros_like(r),
            np.gradient(phguess, r),
        ])

    sol = solve_bvp(ode, bc, r, y0, tol=cfg.bvp_tol, max_nodes=max_nodes)
    if not sol.success:
        raise RuntimeError(sol.message)
    return sol

def reference_curve_at_targets(target_loads, cfg):
    targets = np.asarray(target_loads, dtype=float)
    if np.any(np.diff(targets) <= 0):
        raise ValueError('target_loads must be strictly increasing')

    h = h_from_xi(cfg.xi, cfg.nu, cfg.a)
    prev = None
    current = 0.0
    rows = []
    sols = []

    for target in targets:
        nsub = max(1, int(np.ceil((target-current)/float(cfg.bvp_max_delta_force))))
        for L in np.linspace(current, target, nsub+1)[1:]:
            prev = solve_gr_hub_bvp(float(L), cfg, previous=prev)
        current = float(target)
        sols.append(prev)
        wb = float(prev.sol(np.array([numerical_inner_radius(cfg)]))[1,0])
        rows.append({'load': current, 'w0_over_h': wb/h})

    return pd.DataFrame(rows), sols
