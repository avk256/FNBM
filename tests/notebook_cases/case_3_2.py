# Source: Annular_plate_uniform_pressure_Sec3_2_FNBM_Colab.ipynb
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
    b_over_a: float = .3
    edge_bc: str = 'simply_supported'
    bvp_tol: float = 5e-7
    eval_points: int = 401
    reference_max_delta_Pbar: float = 25.
    residual_weights: tuple = (1.,1.,1.,1.,10.,10.)
    moment_bc_weight: float = 10.

PHYSICS=PhysicalConfig()

BETAS=(.1,.2,.3,.4,.5,.6)

BCS=('clamped','simply_supported')

SEARCH_TARGETS=np.linspace(0,500,11)

FINAL_TARGETS=np.linspace(0,500,26)

SANITY_TARGETS=np.linspace(0,100,6)

def h_from_xi(xi, nu, a=1.0):
    return a*math.sqrt(12*(1-nu**2)/float(xi)**3)

def flexural_rigidity(E, h, nu):
    return E*h**3/(12*(1-nu**2))

def a_over_h(xi, nu):
    return 1.0/h_from_xi(xi, nu, 1.0)

def pressure_from_Pbar(Pbar, cfg):
    h = h_from_xi(cfg.xi, cfg.nu, cfg.a)
    return float(Pbar)*cfg.E*h**4/cfg.a**4

def inner_radius(cfg):
    return float(cfg.b_over_a)*float(cfg.a)

def edge_label(edge_bc):
    if edge_bc == 'clamped':
        return 'clamped, immovable'
    if edge_bc == 'simply_supported':
        return 'simply supported, immovable'
    raise ValueError(edge_bc)

class AnnularPlateProblem(FNBMProblem):
    nfields = 6
    order = 1
    interval = (0.,1.)
    def __init__(self, physics):
        self.physics = physics
        self.a,self.E,self.nu = physics.a,physics.E,physics.nu
        self.b=inner_radius(physics)
        self.interval=(self.b,self.a)
        self.h = h_from_xi(physics.xi,physics.nu,physics.a)
        self.D = flexural_rigidity(self.E,self.h,self.nu)
    def fnbm_field_names(self):
        return ('u','w','phi','Q','pu','kphi')
    def fnbm_mask(self,s,field):
        g=4*s*(1-s); one=torch.ones_like(s)
        return (self.h*g,self.h*g,g if self.physics.edge_bc=='clamped' else one,
                self.D/self.a**2*one,one,one/self.a)[field]
    def fnbm_bc(self,x,fields,load):
        if self.physics.edge_bc=='clamped': return torch.empty(0,dtype=x.dtype,device=x.device)
        ph=fields[0][:,2]; kphi=fields[0][:,5]
        return self.a*(kphi+self.nu*torch.sin(ph)/x.reshape(-1))
    def fnbm_bc_scales(self): return self.physics.moment_bc_weight
    def fnbm_residual_blocks(self,x,fields,load,physics=None):
        u,w,ph,Q,pu,kphi=fields[0].unbind(1)
        du,dw,dph,dQ,dpu,dkphi=fields[1].unbind(1)
        r=x.reshape(-1)
        E,h,D,nu=self.E,self.h,self.D,self.nu
        P=load*E*h**4/self.a**4
        cp = torch.cos(ph); sp = torch.sin(ph); tp = torch.tan(ph)
        rp = r + u
    
        R1 = (E*h*(1-nu)*(1+pu)*r*((1+pu)*r-rp*cp)
              + E*h*rp*(r*r*dpu + r*r*(1+pu)*kphi*tp + nu*(pu*r-u)*cp)
              - (1-nu**2)*rp*r*r*Q*kphi/cp)
    
        R2 = (E*h*(1+pu)*(nu*(1+pu)*r+(u-nu*r)*cp)*tp
              + E*h*rp*((1+pu)*r+(nu*u-r)*cp)*kphi
              + (1-nu**2)*((1+pu)*Q+rp*dQ)*r*cp
              + (1-nu**2)*rp*(1+pu)*r*P)
    
        R3 = (D*(1-nu)*(1+pu)*(r*kphi-sp)*r*cp
              + D*rp*(r*r*dkphi+nu*r*kphi*cp-nu*sp)*cp
              + rp*(1+pu)*r*r*Q)
    
        # mixed consistency: w'=(1+u')tan(phi), pu=u', kphi=phi'
        return dict(zip(("R1","R2","R3","R4","R5","R6"), [
            R1/(E*h*self.a**2),
            R2/(E*h*self.a),
            R3/(D*self.a),
            dw-(1+pu)*tp,
            du-pu,
            dph-kphi,
        ]))
    def fnbm_residual_scales(self):
        return dict(zip(('R1','R2','R3','R4','R5','R6'),(1.,1.,1.,1.,10.,10.)))
    def fnbm_admissible(self,x,fields,load):
        return bool(torch.isfinite(fields[0]).all() and torch.isfinite(fields[1]).all() and fields[0][:,1].max()>=-1e-8*self.h)
    def fnbm_observables(self,solution):
        r=np.linspace(self.b,self.a,self.physics.eval_points)
        w=solution.predict(r)[:,1]/self.h
        i=int(np.argmax(w))
        return {'wmax_over_h':float(w[i]),'rmax_over_a':float(r[i]/self.a) if solution.load!=0 else np.nan}
    def fnbm_control_quantity(self,solution):
        return self.fnbm_observables(solution)['wmax_over_h']
    def fnbm_metadata(self):
        return {**super().fnbm_metadata(),**asdict(self.physics)}

problem=AnnularPlateProblem(PHYSICS)

import pandas as pd

def _safe_cos(phi, eps=1e-10):
    cp = np.cos(phi)
    return np.where(np.abs(cp) < eps, np.where(cp >= 0, eps, -eps), cp)

def _linear_homogeneous_terms(r):
    lr = np.log(r)
    w = np.array([r*r*lr, r*r, lr, 1.0], dtype=float)
    wp = np.array([2*r*lr+r, 2*r, 1/r, 0.0], dtype=float)
    wpp = np.array([2*lr+3, 2.0, -1/r**2, 0.0], dtype=float)
    return w, wp, wpp

def linear_annular_constants(P, cfg):
    a = float(cfg.a)
    b = inner_radius(cfg)
    nu = float(cfg.nu)
    h = h_from_xi(cfg.xi, nu, a)
    D = flexural_rigidity(cfg.E, h, nu)

    rows, rhs = [], []
    for r in (b, a):
        wh, wph, wpph = _linear_homogeneous_terms(r)
        part_w = P*r**4/(64*D)
        part_wp = P*r**3/(16*D)
        part_wpp = 3*P*r**2/(16*D)

        rows.append(wh)
        rhs.append(-part_w)
        if cfg.edge_bc == 'clamped':
            rows.append(wph)
            rhs.append(-part_wp)
        elif cfg.edge_bc == 'simply_supported':
            rows.append(wpph + nu*wph/r)
            rhs.append(-(part_wpp + nu*part_wp/r))
        else:
            raise ValueError(cfg.edge_bc)

    return np.linalg.solve(np.asarray(rows,float), np.asarray(rhs,float))

def linear_annular_numpy(r, P, cfg):
    r = np.asarray(r,float)
    a = float(cfg.a)
    nu = float(cfg.nu)
    h = h_from_xi(cfg.xi,nu,a)
    D = flexural_rigidity(cfg.E,h,nu)
    A,B,C,F0 = linear_annular_constants(P,cfg)
    lr=np.log(r)

    w = P*r**4/(64*D) + A*r*r*lr + B*r*r + C*lr + F0
    ph = P*r**3/(16*D) + A*(2*r*lr+r) + 2*B*r + C/r
    kph = 3*P*r*r/(16*D) + A*(2*lr+3) + 2*B - C/r**2
    phpp = 3*P*r/(8*D) + 2*A/r + 2*C/r**3
    Q = -D*(phpp + kph/r - ph/r**2)
    return w,ph,kph,Q

def solve_gr_bvp_annular_pressure(Pbar, cfg, previous=None, nmesh=280, max_nodes=50000):
    a, E, nu = float(cfg.a), float(cfg.E), float(cfg.nu)
    b = inner_radius(cfg)
    h = h_from_xi(cfg.xi, nu, a)
    D = flexural_rigidity(E, h, nu)
    P = pressure_from_Pbar(Pbar, cfg)
    r = np.linspace(b, a, int(nmesh))

    def ode(rr, y):
        u, w, ph, Q, up, php = y
        cp = np.cos(ph); sp = np.sin(ph); tp = np.tan(ph)
        cp_safe = _safe_cos(ph)
        rp = rr + u
        rp_safe = np.where(np.abs(rp) < 1e-12, np.where(rp >= 0, 1e-12, -1e-12), rp)

        A1 = E*h*(1-nu)*(1+up)*rr*((1+up)*rr-rp*cp)
        upp = (-A1/(E*h*rp_safe)
               - rr*rr*(1+up)*php*tp
               - nu*(up*rr-u)*cp
               + (1-nu**2)*rr*rr*Q*php/(E*h*cp_safe))/(rr*rr)

        A2 = E*h*(1+up)*(nu*(1+up)*rr+(u-nu*rr)*cp)*tp
        B2 = E*h*rp*((1+up)*rr+(nu*u-rr)*cp)*php
        Qp = (-(A2+B2)/((1-nu**2)*rr*cp_safe)
              - rp_safe*(1+up)*P/cp_safe
              - (1+up)*Q)/rp_safe

        phpp = (-(1-nu)*(1+up)*(rr*php-sp)*rr/rp_safe
                 - nu*rr*php*cp + nu*sp
                 - (1+up)*rr*rr*Q/(D*cp_safe))/(rr*rr)
        wp = (1+up)*tp
        return np.vstack([up, wp, php, Qp, upp, phpp])

    def bc(ya, yb):
        if cfg.edge_bc == 'clamped':
            return np.array([ya[0],ya[1],ya[2], yb[0],yb[1],yb[2]])
        if cfg.edge_bc == 'simply_supported':
            mb = ya[5] + nu*np.sin(ya[2])/b
            ma = yb[5] + nu*np.sin(yb[2])/a
            return np.array([ya[0],ya[1],mb, yb[0],yb[1],ma])
        raise ValueError(cfg.edge_bc)

    if previous is not None:
        y0 = previous.sol(r)
    else:
        w,ph,kph,Q = linear_annular_numpy(r,P,cfg)
        y0 = np.vstack([np.zeros_like(r),w,ph,Q,np.zeros_like(r),kph])

    sol = solve_bvp(ode, bc, r, y0, tol=cfg.bvp_tol, max_nodes=max_nodes, verbose=0)
    if not sol.success:
        raise RuntimeError(
            f'GR annular BVP failed: beta={cfg.b_over_a}, BC={cfg.edge_bc}, '
            f'Pbar={Pbar}: {sol.message}'
        )
    return sol

def _reference_cache_key(targets,cfg):
    return (
        tuple(np.round(np.asarray(targets,float),10)),
        round(float(cfg.b_over_a),8), str(cfg.edge_bc),
        round(float(cfg.xi),8), round(float(cfg.nu),8),
        round(float(cfg.bvp_tol),12), int(cfg.eval_points),
        round(float(cfg.reference_max_delta_Pbar),8),
    )

def reference_curve(targets, cfg):
    targets=np.asarray(targets,float)
    key=_reference_cache_key(targets,cfg)
    if key in _REFERENCE_CACHE:
        return _REFERENCE_CACHE[key].copy()

    rows=[]; previous=None; current=0.0
    h=h_from_xi(cfg.xi,cfg.nu,cfg.a)
    b=inner_radius(cfg)
    rr_dense=np.linspace(b,cfg.a,int(cfg.eval_points))

    for target in targets:
        if abs(target) < 1e-15:
            rows.append({'load':0.0,'wmax_over_h':0.0,'rmax_over_a':np.nan})
            continue

        n=max(1,int(math.ceil((target-current)/float(cfg.reference_max_delta_Pbar))))
        for val in np.linspace(current,target,n+1)[1:]:
            previous=solve_gr_bvp_annular_pressure(float(val),cfg,previous=previous)
        current=float(target)

        ww=previous.sol(rr_dense)[1]/h
        imax=int(np.argmax(ww))
        rows.append({
            'load':float(target),
            'wmax_over_h':float(ww[imax]),
            'rmax_over_a':float(rr_dense[imax]/cfg.a),
        })

    out=pd.DataFrame(rows)
    _REFERENCE_CACHE[key]=out.copy()
    return out

_REFERENCE_CACHE = {}
