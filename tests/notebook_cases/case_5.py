# Source: Circle_plate_edge_moment_Sec5_FNBM_rc2_AdaptiveRow_Colab.ipynb
import math
from dataclasses import dataclass, replace, asdict, fields
import numpy as np
import torch
from scipy.integrate import solve_bvp
from fnbm import FNBM, FNBMConfig, FNBMProblem, FNBMAdapter, GridConfig, GridSpec, LocalEnrichment


@dataclass(frozen=True)
class PhysicalConfig:
    xi: float = 15.
    nu: float = .3
    a: float = 1.
    E: float = 1.
    normalization: str = 'Ma_over_D'
    bvp_tol: float = 5e-7
    residual_weights: tuple = (1.,1.,1.,1.,10.,10.)
    bc_weight: float = 20.

PHYSICS=PhysicalConfig()

RMIN=2e-4

SEARCH_CURVE_POINTS=11

FINAL_CURVE_POINTS=21

BASE_SEED=20260912

def h_from_xi(xi,nu,a=1.):
    return a*math.sqrt(12*(1-nu**2)/float(xi)**3)

def flexural_rigidity(E,h,nu):
    return E*h**3/(12*(1-nu**2))

def a_over_h(xi,nu):
    return 1./h_from_xi(xi,nu)

def load_factor(physics):
    return 1. if physics.normalization=='Ma_over_D' else a_over_h(physics.xi,physics.nu)

CASES={**{f'Fig10_11_nu_{nu}':replace(PHYSICS,nu=nu) for nu in (.1,.3,.5)},
       **{f'Fig12_xi_{xi}':replace(PHYSICS,xi=float(xi),normalization='Mh_over_D') for xi in (15,30,45,60,75)}}

FINAL_TARGETS={k:np.linspace(0.,2. if p.normalization=='Ma_over_D' else .010,FINAL_CURVE_POINTS) for k,p in CASES.items()}

TUNING_PHYSICS=CASES['Fig12_xi_75']

SEARCH_TARGETS=np.linspace(0.,.010,SEARCH_CURVE_POINTS)*load_factor(TUNING_PHYSICS)

class EdgeMomentProblem(FNBMProblem):
    nfields=6
    order=1
    def __init__(self,physics):
        self.physics=physics
        self.a,self.E,self.nu=physics.a,physics.E,physics.nu
        self.h=h_from_xi(physics.xi,physics.nu,physics.a)
        self.D=flexural_rigidity(self.E,self.h,self.nu)
        self.interval=(0.,self.a)
    def fnbm_field_names(self): return ('u','w','phi','Q','p','k')
    def fnbm_mask(self,s,field):
        one=torch.ones_like(s)
        return (self.h*s*(1-s*s),self.h*(1-s*s),s,self.D*s,self.h*one,one)[field]
    def fnbm_residual_blocks(self,x,fields,load,physics=None):
        u,w,ph,Q,p,k=fields[0].unbind(1)
        du,dw,dph,dQ,dp,dk=fields[1].unbind(1)
        r=x.reshape(-1); E,h,D,nu=self.E,self.h,self.D,self.nu
        cp=torch.cos(ph); sp=torch.sin(ph); tp=torch.tan(ph); rp=r+u
        R1=E*h*(1-nu)*(1+p)*r*((1+p)*r-rp*cp)+E*h*rp*(r*r*dp+r*r*(1+p)*k*tp+nu*(p*r-u)*cp)-(1-nu**2)*rp*r*r*Q*k/cp
        R2=E*h*(1+p)*(nu*(1+p)*r+(u-nu*r)*cp)*tp+E*h*rp*((1+p)*r+(nu*u-r)*cp)*k+(1-nu**2)*((1+p)*Q+rp*dQ)*r*cp
        R3=D*(1-nu)*(1+p)*(r*k-sp)*r*cp+D*rp*(r*r*dk+nu*r*k*cp-nu*sp)*cp+rp*(1+p)*r*r*Q
        return dict(zip(('R1','R2','R3','R4','R5','R6'),(R1/(E*h*self.a**2),R2/(E*h*self.a),R3/(D*self.a),dw-(1+p)*tp,du-p,dph-k)))
    def fnbm_residual_scales(self):
        return dict(zip(('R1','R2','R3','R4','R5','R6'),self.physics.residual_weights))
    def fnbm_bc(self,x,fields,load):
        ph=fields[0][-1,2]; k=fields[0][-1,5]
        return (self.a*k+self.nu*torch.sin(ph)+load).reshape(1)
    def fnbm_bc_scales(self): return self.physics.bc_weight
    def fnbm_admissible(self,x,fields,load):
        return bool(torch.isfinite(fields[0]).all() and torch.isfinite(fields[1]).all() and (x.reshape(-1)+fields[0][:,0]>0).all() and fields[0][:,1].min()>=-1e-8*self.h)
    def fnbm_initial_guess(self,x,parameters):
        # Small-deflection approximation from the original v9 notebook, not a nonlinear BVP reference.
        r=np.asarray(x,dtype=float).reshape(-1); A=-parameters['load']/(2*self.a*(1+self.nu)); z=np.zeros_like(r)
        return np.column_stack((z,A*(r*r-self.a**2),2*A*r,z,z,np.full_like(r,2*A)))
    def fnbm_initial_guess_derivatives(self,x,parameters,order=1):
        r=np.asarray(x,dtype=float).reshape(-1); A=-parameters['load']/(2*self.a*(1+self.nu)); z=np.zeros_like(r)
        if order==1: return np.column_stack((z,2*A*r,np.full_like(r,2*A),z,z,z))
        if order==2: return np.column_stack((z,np.full_like(r,2*A),z,z,z,z))
        return None
    def fnbm_field_scales(self):
        return np.array([self.h,self.h,1.,self.D,self.h/self.a,1./self.a])
    def fnbm_admissible_transition(self,previous,candidate):
        w0=float(candidate.predict([0.])[0,1]/self.h)
        old=float(previous.predict([0.])[0,1]/self.h)
        return bool(np.isfinite(w0) and w0>=-1e-8 and w0>=old-1e-8)
    def fnbm_observables(self,solution):
        y=solution.predict(np.array([0.,self.a]))
        return {'w0_over_h':float(y[0,1]/self.h),'edge_rotation':float(abs(y[1,2]))}
    def fnbm_control_quantity(self,solution): return self.fnbm_observables(solution)['w0_over_h']
    def fnbm_metadata(self): return {**super().fnbm_metadata(),**asdict(self.physics),'solver_load':'Ma_over_D'}

problem=EdgeMomentProblem(TUNING_PHYSICS)

import pandas as pd

def solve_gr_bvp(load_value,cfg,previous=None,nmesh=260,max_nodes=30000):
    a,E,nu=cfg.a,cfg.E,cfg.nu
    h=h_from_xi(cfg.xi,nu,a); D=flexural_rigidity(E,h,nu)
    M0=float(load_value)*D/a if cfg.normalization=='Ma_over_D' else float(load_value)*D/h
    eps=1e-4; r=np.linspace(eps,a,int(nmesh))

    def ode(rr,y):
        u,w,ph,Q,up,php=y; x=np.maximum(rr,eps)
        cp=np.cos(ph); sp=np.sin(ph); tp=np.tan(ph); rp=x+u
        cp_safe=np.where(np.abs(cp)<1e-10,np.sign(cp)*1e-10+(cp==0)*1e-10,cp)
        rp_safe=np.where(np.abs(rp)<1e-12,np.sign(rp)*1e-12+(rp==0)*1e-12,rp)
        A1=E*h*(1-nu)*(1+up)*x*((1+up)*x-rp*cp)
        upp=(-A1/(E*h*rp_safe)-x*x*(1+up)*php*tp-nu*(up*x-u)*cp+(1-nu**2)*x*x*Q*php/(E*h*cp_safe))/(x*x)
        A2=E*h*(1+up)*(nu*(1+up)*x+(u-nu*x)*cp)*tp
        B2=E*h*rp*((1+up)*x+(nu*u-x)*cp)*php
        Qp=(-(A2+B2)/((1-nu**2)*x*cp_safe)-(1+up)*Q)/rp_safe
        phpp=(-(1-nu)*(1+up)*(x*php-sp)*x/rp_safe-nu*x*php*cp+nu*sp-(1+up)*x*x*Q/(D*cp_safe))/(x*x)
        wp=(1+up)*tp
        return np.vstack([up,wp,php,Qp,upp,phpp])

    def bc(ya,yb):
        Mr=D*(yb[5]+nu*np.sin(yb[2])/a)
        return np.array([ya[0],ya[2],ya[3],yb[0],yb[1],Mr+M0])

    if previous is not None:
        y0=previous.sol(r)
    else:
        A=-M0/(2*D*(1+nu)); wlin=A*(r*r-a*a); philin=2*A*r
        y0=np.vstack([np.zeros_like(r),wlin,philin,np.zeros_like(r),np.zeros_like(r),np.full_like(r,2*A)])

    sol=solve_bvp(ode,bc,r,y0,tol=cfg.bvp_tol,max_nodes=max_nodes)
    if not sol.success: raise RuntimeError(sol.message)
    return sol

def run_reference_path(load_values,cfg):
    prev=None; rows=[]; sols=[]
    for load in load_values:
        prev=solve_gr_bvp(load,cfg,previous=prev); sols.append(prev)
        h=h_from_xi(cfg.xi,cfg.nu,cfg.a)
        rows.append({'load':float(load),'w0_over_h':float(prev.sol(np.array([1e-4]))[1,0]/h),'edge_rotation':abs(float(prev.sol(np.array([cfg.a]))[2,0]))})
    return pd.DataFrame(rows),sols
