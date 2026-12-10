# Source: Circle_plate_full_ponding_Sec6_1_FNBM_v020rc2_Colab.ipynb
import math
from dataclasses import dataclass, replace, asdict, fields
import numpy as np
import torch
from scipy.integrate import solve_bvp
from fnbm import FNBM, FNBMConfig, FNBMProblem, FNBMAdapter, GridConfig, GridSpec, LocalEnrichment


@dataclass(frozen=True)
class Physics:
    xi: float = 15.0
    nu: float = 0.3
    a: float = 1.0
    E: float = 1.0
    gammaP_bar_printed: float = 1e-4
    edge_type: str = 'simply'
    bvp_tol: float = 5e-7
    bvp_max_nodes: int = 50000

def h_from_xi(xi, nu, a=1.0):
    return a*math.sqrt(12*(1-nu**2)/float(xi)**3)

def flexural_rigidity(E,h,nu):
    return E*h**3/(12*(1-nu**2))

PHYSICS = Physics()

EDGE_TYPES = ('simply','clamped')

FINAL_TARGETS = np.linspace(0.0,4.0,21)

SEARCH_TARGETS = FINAL_TARGETS.copy()

R_EPS = 2e-4

ARTICLE_INTERCEPTS = {'simply':0.700,'clamped':0.319}

class PondingProblem(FNBMProblem):
    nfields = 6
    order = 1
    interval = (0.,1.)
    def __init__(self, physics):
        self.physics = physics
        self.a, self.E, self.nu = physics.a, physics.E, physics.nu
        self.h = h_from_xi(physics.xi,physics.nu,physics.a)
        self.D = flexural_rigidity(self.E,self.h,self.nu)
    def fnbm_field_names(self):
        return ('u','w','phi','Q','p','k')
    def fnbm_mask(self,s,field):
        one = torch.ones_like(s)
        phi_mask = s*(1-s) if self.physics.edge_type=='clamped' else s
        return (self.h*s*(1-s*s),self.h*(1-s*s),phi_mask,self.D*s,self.h*one,one)[field]
    def fnbm_residual_blocks(self,x,fields,load,physics=None):
        u,w,ph,Q,p,k = fields[0].unbind(1)
        du,dw,dph,dQ,dp,dk = fields[1].unbind(1)
        r = x.reshape(-1)
        E,h,D,nu = self.E,self.h,self.D,self.nu
        cp=torch.cos(ph)
        sp=torch.sin(ph)
        tp=torch.tan(ph)
        rp=r+u

        gamma=(load/1000.0)*E*h/self.a**2
        gammaP=self.physics.gammaP_bar_printed*E*h/self.a**2

        # Section 6 loading:
        pn=gamma*w + gammaP*h*cp
        pt=gammaP*h*sp

        # GR Eqs. (1)-(3), with RHS transferred to the left side.
        R1=(
            E*h*(1-nu)*(1+p)*r*((1+p)*r-rp*cp)
            +E*h*rp*(r*r*dp+r*r*(1+p)*k*tp+nu*(p*r-u)*cp)
            -(1-nu**2)*rp*r*r*Q*k/cp
            +(1-nu**2)*rp*(1+p)*r*r*pt
        )

        R2=(
            E*h*(1+p)*(nu*(1+p)*r+(u-nu*r)*cp)*tp
            +E*h*rp*((1+p)*r+(nu*u-r)*cp)*k
            +(1-nu**2)*((1+p)*Q+rp*dQ)*r*cp
            +(1-nu**2)*rp*(1+p)*r*pn
        )

        R3=(
            D*(1-nu)*(1+p)*(r*k-sp)*r*cp
            +D*rp*(r*r*dk+nu*r*k*cp-nu*sp)*cp
            +rp*(1+p)*r*r*Q
        )

        blocks=[
            R1/(E*h*self.a**2),
            R2/(E*h*self.a),
            R3/(D*self.a),
            dw-(1+p)*tp,  # Eq. (4)
            du-p,          # mixed variable
            dph-k,         # mixed variable
        ]

        return dict(zip(('R1','R2','R3','R4','R5','R6'),blocks))
    def fnbm_residual_scales(self):
        return dict(zip(('R1','R2','R3','R4','R5','R6'),(1.,1.,1.,1.,10.,10.)))
    def fnbm_bc(self,x,fields,load):
        if self.physics.edge_type=='clamped':
            return fields[0].new_empty(0)
        phi,k = fields[0][-1,2], fields[0][-1,5]
        return (self.a*k+self.nu*torch.sin(phi)).reshape(1)
    def fnbm_bc_scales(self):
        return 20.
    def fnbm_initial_state(self,x,load):
        return np.zeros((len(x),6))
    def fnbm_admissible(self,x,fields,load):
        u,w,phi,Q,p,k = fields[0].unbind(1)
        r=x.reshape(-1)
        # Desired positive-deflection branch; tolerate tiny roundoff at the edge.
        return bool(torch.isfinite(fields[0]).all() and torch.isfinite(fields[1]).all()
                    and ((r+u)[r>0]>0).all() and (torch.cos(phi)>1e-8).all()
                    and (w>=-1e-8*self.h).all())
    def fnbm_observables(self,solution):
        y=solution.predict(np.array([R_EPS,self.a]))
        return {'w0_over_h':float(y[0,1]/self.h),'edge_rotation':abs(float(y[1,2]))}
    def fnbm_control_quantity(self,solution):
        return self.fnbm_observables(solution)['w0_over_h']
    def fnbm_metadata(self):
        return {**super().fnbm_metadata(),**asdict(self.physics),'h':self.h,'D':self.D}

PROBLEMS = {edge:PondingProblem(replace(PHYSICS,edge_type=edge)) for edge in EDGE_TYPES}

import pandas as pd

def solve_gr_ponding_bvp(Lambda,cfg,previous=None,nmesh=320,max_nodes=50000):
    a,E,nu=cfg.a,cfg.E,cfg.nu
    h=h_from_xi(cfg.xi,nu,a)
    D=flexural_rigidity(E,h,nu)

    gamma=(float(Lambda)/1000.0)*E*h/a**2
    gammaP=cfg.gammaP_bar_printed*E*h/a**2

    eps=1e-4
    r=np.linspace(eps,a,int(nmesh))

    def ode(rr,y):
        u,w,ph,Q,up,php=y
        x=np.maximum(rr,eps)

        cp=np.cos(ph); sp=np.sin(ph); tp=np.tan(ph)
        rp=x+u

        cp_safe=np.where(np.abs(cp)<1e-10,
                         np.sign(cp)*1e-10+(cp==0)*1e-10,cp)
        rp_safe=np.where(np.abs(rp)<1e-12,
                         np.sign(rp)*1e-12+(rp==0)*1e-12,rp)

        pn=gamma*w + gammaP*h*cp
        pt=gammaP*h*sp

        A1=E*h*(1-nu)*(1+up)*x*((1+up)*x-rp*cp)

        upp=(
            -A1/(E*h*rp_safe)
            -x*x*(1+up)*php*tp
            -nu*(up*x-u)*cp
            +(1-nu**2)*x*x*Q*php/(E*h*cp_safe)
        )/(x*x)
        upp -= (1-nu**2)*(1+up)*pt/(E*h)

        A2=E*h*(1+up)*(nu*(1+up)*x+(u-nu*x)*cp)*tp
        B2=E*h*rp*((1+up)*x+(nu*u-x)*cp)*php

        Qp=(
            (-(A2+B2)/((1-nu**2)*x*cp_safe)-(1+up)*Q)/rp_safe
            -(1+up)*pn/cp_safe
        )

        phpp=(
            -(1-nu)*(1+up)*(x*php-sp)*x/rp_safe
            -nu*x*php*cp
            +nu*sp
            -(1+up)*x*x*Q/(D*cp_safe)
        )/(x*x)

        wp=(1+up)*tp
        return np.vstack([up,wp,php,Qp,upp,phpp])

    def bc(ya,yb):
        common=[ya[0],ya[2],ya[3],yb[0],yb[1]]
        if cfg.edge_type=="clamped":
            return np.array(common+[yb[2]])
        Mr=D*(yb[5]+nu*np.sin(yb[2])/a)
        return np.array(common+[Mr])

    if previous is not None:
        y0=previous.sol(r)
    else:
        # Small-deflection seed under plate self-weight only.
        q=gammaP*h
        y0=np.zeros((6,len(r)))
        if cfg.edge_type=="clamped":
            wlin=q*(a*a-r*r)**2/(64*D)
            philin=-q*r*(a*a-r*r)/(16*D)
        else:
            wlin=q*(a*a-r*r)*((5+nu)*a*a-(1+nu)*r*r)/(64*D*(1+nu))
            philin=np.gradient(wlin,r)
        y0[1]=wlin
        y0[2]=philin

    sol=solve_bvp(ode,bc,r,y0,tol=cfg.bvp_tol,max_nodes=getattr(cfg,'bvp_max_nodes',max_nodes))
    if not sol.success:
        raise RuntimeError(sol.message)
    return sol

def reference_curve(Lambdas,cfg):
    prev=None
    rows=[]
    sols=[]
    for lam in np.asarray(Lambdas,dtype=float):
        prev=solve_gr_ponding_bvp(lam,cfg,previous=prev)
        sols.append(prev)
        h=h_from_xi(cfg.xi,cfg.nu,cfg.a)
        rows.append({
            "Lambda":lam,
            "w0_over_h":float(prev.sol(np.array([1e-4]))[1,0]/h),
            "edge_rotation":abs(float(prev.sol(np.array([cfg.a]))[2,0])),
        })
    return pd.DataFrame(rows),sols
