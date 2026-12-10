# Source: Circle_plate_uniform_pressure_Sec3_1_FNBM_v020rc1_Colab.ipynb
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
    bvp_tol: float = 5e-7
    reference_max_delta_Pbar: float = 10.

PHYSICS = PhysicalConfig()

SEARCH_TARGETS = np.linspace(0,300,16)[1:]

FINAL_TARGETS = np.linspace(0,300,41)

SANITY_TARGETS = np.linspace(0,30,7)[1:]

def h_from_xi(xi, nu, a=1.0):
    return a*math.sqrt(12*(1-nu**2)/float(xi)**3)

def flexural_rigidity(E, h, nu):
    return E*h**3/(12*(1-nu**2))

def a_over_h(xi, nu):
    return 1.0/h_from_xi(xi, nu, 1.0)

def pressure_from_Pbar(Pbar, cfg):
    """Physical p from Pbar = p a^4/(E h^4)."""
    h = h_from_xi(cfg.xi, cfg.nu, cfg.a)
    return float(Pbar)*cfg.E*h**4/cfg.a**4

class CircularPlateProblem(FNBMProblem):
    nfields = 6
    order = 1
    interval = (0.,1.)
    def __init__(self, physics):
        if physics.a != 1.: raise ValueError('Unit radius required')
        self.physics = physics
        self.a,self.E,self.nu = physics.a,physics.E,physics.nu
        self.h = h_from_xi(physics.xi,physics.nu,physics.a)
        self.D = flexural_rigidity(self.E,self.h,self.nu)
    def fnbm_field_names(self):
        return ('u','w','phi','Q','pu','kphi')
    def fnbm_mask(self,s,field):
        h,D=self.h,self.D
        return (h*s*(1-s*s),h*(1-s*s),s*(1-s*s),D*s,h*torch.ones_like(s),torch.ones_like(s))[field]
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
        return bool(torch.isfinite(fields[0]).all() and torch.isfinite(fields[1]).all() and fields[0][0,1]>=-1e-8*self.h)
    def fnbm_observables(self,solution):
        return {'w0_over_h':float(solution.predict(np.array([0.]))[0,1]/self.h)}
    def fnbm_control_quantity(self,solution):
        return self.fnbm_observables(solution)['w0_over_h']
    def fnbm_metadata(self):
        return {**super().fnbm_metadata(),**asdict(self.physics)}

problem=CircularPlateProblem(PHYSICS)

import pandas as pd

def _safe_cos(phi, eps=1e-10):
    cp = np.cos(phi)
    return np.where(np.abs(cp) < eps, np.where(cp >= 0, eps, -eps), cp)

def solve_gr_bvp_pressure(Pbar, cfg, previous=None, nmesh=260, max_nodes=40000):
    a, E, nu = cfg.a, cfg.E, cfg.nu
    h = h_from_xi(cfg.xi, nu, a)
    D = flexural_rigidity(E, h, nu)
    P = pressure_from_Pbar(Pbar, cfg)
    eps = 1e-4*a
    r = np.linspace(eps, a, int(nmesh))

    def ode(rr, y):
        u, w, ph, Q, up, php = y
        x = np.maximum(rr, eps)
        cp = np.cos(ph); sp = np.sin(ph); tp = np.tan(ph)
        cp_safe = _safe_cos(ph)
        rp = x + u
        rp_safe = np.where(np.abs(rp) < 1e-12, np.where(rp >= 0, 1e-12, -1e-12), rp)

        A1 = E*h*(1-nu)*(1+up)*x*((1+up)*x-rp*cp)
        upp = (-A1/(E*h*rp_safe)
               - x*x*(1+up)*php*tp
               - nu*(up*x-u)*cp
               + (1-nu**2)*x*x*Q*php/(E*h*cp_safe))/(x*x)

        A2 = E*h*(1+up)*(nu*(1+up)*x+(u-nu*x)*cp)*tp
        B2 = E*h*rp*((1+up)*x+(nu*u-x)*cp)*php
        Qp = (-(A2+B2)/((1-nu**2)*x*cp_safe)
              - rp_safe*(1+up)*P/cp_safe
              - (1+up)*Q)/rp_safe

        phpp = (-(1-nu)*(1+up)*(x*php-sp)*x/rp_safe
                 - nu*x*php*cp + nu*sp
                 - (1+up)*x*x*Q/(D*cp_safe))/(x*x)
        wp = (1+up)*tp
        return np.vstack([up, wp, php, Qp, upp, phpp])

    def bc(ya, yb):
        # center: u=phi=Q=0; clamped immovable edge: u=w=phi=0
        return np.array([ya[0], ya[2], ya[3], yb[0], yb[1], yb[2]])

    if previous is not None:
        y0 = previous.sol(r)
    else:
        C = P/(64*D)
        y0 = np.vstack([
            np.zeros_like(r),
            C*(a*a-r*r)**2,
            -4*C*r*(a*a-r*r),
            -P*r/2,
            np.zeros_like(r),
            -4*C*(a*a-3*r*r),
        ])

    sol = solve_bvp(ode, bc, r, y0, tol=cfg.bvp_tol, max_nodes=max_nodes)
    if not sol.success:
        raise RuntimeError('GR BVP: ' + sol.message)
    return sol

def solve_reissner_bvp_pressure(Pbar, cfg, previous=None, nmesh=260, max_nodes=40000):
    a, E, nu = cfg.a, cfg.E, cfg.nu
    h = h_from_xi(cfg.xi, nu, a)
    D = flexural_rigidity(E, h, nu)
    P = pressure_from_Pbar(Pbar, cfg)
    eps = 1e-4*a
    r = np.linspace(eps, a, int(nmesh))

    def ode(rr, y):
        u, w, ph, Q, up, php = y
        x = np.maximum(rr, eps)
        cp = np.cos(ph); sp = np.sin(ph); tp = np.tan(ph)
        cp_safe = _safe_cos(ph)

        rhs7 = (1-nu**2)*Q*php*x*x*cp
        upp = (rhs7
               - E*h*(nu*x-u)*cp**2
               + E*h*(1+nu)*x*cp
               - E*h*x*(1+up)
               - E*h*(1+up)*x*x*php*tp)/(E*h*x*x)

        L8 = (E*h*(x*php+nu*sp)*(1+up-cp)*x
              + E*h*(nu*x*php+sp)*u*cp)
        Qp = (-L8/((1-nu**2)*x*cp_safe) - x*P - Q)/x

        phpp = (-D*(1 + nu*(sp-1)*cp)*x*php
                 + D*sp*cp - x*x*Q)/(D*x*x)
        wp = (1+up)*tp
        return np.vstack([up, wp, php, Qp, upp, phpp])

    def bc(ya, yb):
        return np.array([ya[0], ya[2], ya[3], yb[0], yb[1], yb[2]])

    if previous is not None:
        y0 = previous.sol(r)
    else:
        C = P/(64*D)
        y0 = np.vstack([
            np.zeros_like(r),
            C*(a*a-r*r)**2,
            -4*C*r*(a*a-r*r),
            -P*r/2,
            np.zeros_like(r),
            -4*C*(a*a-3*r*r),
        ])

    sol = solve_bvp(ode, bc, r, y0, tol=cfg.bvp_tol, max_nodes=max_nodes)
    if not sol.success:
        raise RuntimeError('Reissner BVP: ' + sol.message)
    return sol

def solve_vk_bvp_pressure(Pbar, cfg, previous=None, nmesh=280, max_nodes=60000):
    """von Karman equations (10)-(11), with a center Taylor regularity condition."""
    a, E, nu = cfg.a, cfg.E, cfg.nu
    h = h_from_xi(cfg.xi, nu, a)
    D = flexural_rigidity(E, h, nu)
    P = pressure_from_Pbar(Pbar, cfg)
    eps = 1e-4*a
    r = np.linspace(eps, a, int(nmesh))

    # y = [u, w, s=w_prime, t=w_2, up=u_prime, j=w_3]
    def ode(rr, y):
        u, w, s, t, up, j = y
        x = np.maximum(rr, eps)
        upp = (-x*up + u - x*x*s*t - 0.5*(1-nu)*x*s*s)/(x*x)

        mem1 = E*h*x*x*(x*upp + (1+nu)*up + 0.5*s*s)*s
        mem2 = E*h*x*x*(x*up + nu*u + 1.5*x*s*s)*t
        rhs = (1-nu**2)*x**3*P
        w4 = (rhs + mem1 + mem2
              - (1-nu**2)*D*(2*x*x*j - x*t + s))/((1-nu**2)*D*x**3)
        return np.vstack([up, s, t, j, upp, w4])

    def bc(ya, yb):
        # Smooth-axis series: u=a1*r+..., w=w0+b2*r^2+b4*r^4+...
        a1 = ya[4]
        b2 = ya[3]/2.0
        b4 = ((1-nu**2)*P + 4*E*h*b2*(1+nu)*a1)/(64*(1-nu**2)*D)
        j_reg = 24*b4*eps
        return np.array([
            ya[0]-eps*ya[4],
            ya[2]-eps*ya[3],
            ya[5]-j_reg,
            yb[0], yb[1], yb[2],
        ])

    if previous is not None:
        y0 = previous.sol(r)
    else:
        C = P/(64*D)
        y0 = np.vstack([
            np.zeros_like(r),
            C*(a*a-r*r)**2,
            -4*C*r*(a*a-r*r),
            -4*C*(a*a-3*r*r),
            np.zeros_like(r),
            24*C*r,
        ])

    sol = solve_bvp(ode, bc, r, y0, tol=cfg.bvp_tol, max_nodes=max_nodes)
    if not sol.success:
        raise RuntimeError('vK BVP: ' + sol.message)
    return sol

def linear_w0_over_h(Pbar, nu):
    return (3*(1-nu**2)/16.0)*np.asarray(Pbar, dtype=float)

def reference_curve(targets, cfg, theory='GR'):
    targets = np.asarray(targets, dtype=float)
    rows = []
    previous = None
    current = 0.0
    h = h_from_xi(cfg.xi, cfg.nu, cfg.a)

    solver = {
        'GR': solve_gr_bvp_pressure,
        'R': solve_reissner_bvp_pressure,
        'vK': solve_vk_bvp_pressure,
    }.get(theory)

    if theory == 'Linear':
        return pd.DataFrame({'load': targets, 'w0_over_h': linear_w0_over_h(targets, cfg.nu)})
    if solver is None:
        raise ValueError(theory)

    for target in targets:
        if target == 0:
            rows.append({'load': 0.0, 'w0_over_h': 0.0})
            continue
        n = max(1, int(math.ceil((target-current)/cfg.reference_max_delta_Pbar)))
        for val in np.linspace(current, target, n+1)[1:]:
            previous = solver(float(val), cfg, previous=previous)
        current = float(target)
        if theory in ('GR', 'R'):
            w0 = float(previous.sol(np.array([1e-4*cfg.a]))[1,0]/h)
        else:
            w0 = float(previous.sol(np.array([1e-4*cfg.a]))[1,0]/h)
        rows.append({'load': float(target), 'w0_over_h': w0})
    return pd.DataFrame(rows)
