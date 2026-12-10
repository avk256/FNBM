# Source: Circular_plate_central_point_load_Sec4_FNBM_v020rc1_Colab.ipynb
import math
from dataclasses import dataclass, replace, asdict, fields
import numpy as np
import torch
from scipy.integrate import solve_bvp
from fnbm import FNBM, FNBMConfig, FNBMProblem, FNBMAdapter, GridConfig, GridSpec, LocalEnrichment


EDGE_BCS = (
    'clamped_immovable',
    'simply_supported_immovable',
    'clamped_movable',
    'simply_supported_movable',
)

@dataclass(frozen=True)
class PhysicalConfig:
    # Plaut Fig. 8 mechanics
    xi: float = 15.0
    nu: float = 0.3
    a: float = 1.0
    E: float = 1.0
    edge_bc: str = 'simply_supported_movable'

    bvp_tol: float = 3e-6
    reference_r0_over_a: float = 2e-4
    reference_mesh_points: int = 260
    reference_max_delta_Fbar: float = 10.0
    eval_points: int = 401
    collocation_rmin_over_a: float = 2e-4
    residual_weights: tuple = (1.,1.,1.,1.,10.,10.)
    moment_bc_weight: float = 10.
    radial_bc_weight: float = 10.
    load_bc_weight: float = 10.

PHYSICS=PhysicalConfig()

TUNING_EDGE_BC=PHYSICS.edge_bc

VALIDATION_CASES=('clamped_immovable','clamped_movable')

SEARCH_TARGETS=np.linspace(0,100,7)

FINAL_CURVE_POINTS=21

FINAL_TARGETS=np.linspace(0,100,FINAL_CURVE_POINTS)

SANITY_TARGETS=np.array([10.,20.])

REFERENCE_COMPARISON_POSTHOC=True

def h_from_xi(xi, nu, a=1.0):
    return a*math.sqrt(12*(1-nu**2)/float(xi)**3)

def flexural_rigidity(E, h, nu):
    return E*h**3/(12*(1-nu**2))

def a_over_h(xi, nu):
    return 1.0/h_from_xi(xi, nu, 1.0)

def force_scale(cfg):
    h = h_from_xi(cfg.xi, cfg.nu, cfg.a)
    return cfg.E*h**4/cfg.a**2

def force_from_Fbar(Fbar, cfg):
    return float(Fbar)*force_scale(cfg)

def is_clamped(edge_bc):
    return str(edge_bc).startswith('clamped_')

def is_simply_supported(edge_bc):
    return str(edge_bc).startswith('simply_supported_')

def is_movable(edge_bc):
    return str(edge_bc).endswith('_movable') and not str(edge_bc).endswith('_immovable')

def is_immovable(edge_bc):
    return str(edge_bc).endswith('_immovable')

def edge_label(edge_bc):
    labels = {
        'clamped_immovable': 'clamped, immovable',
        'simply_supported_immovable': 'simply supported, immovable',
        'clamped_movable': 'clamped, movable',
        'simply_supported_movable': 'simply supported, movable',
    }
    if edge_bc not in labels:
        raise ValueError(edge_bc)
    return labels[edge_bc]

def radial_stress_resultant_gr(E,h,nu,r,u,up,phi):
    return E*h/(1-nu**2)*((1+up)/np.cos(phi)-1+nu*u/r)

def radial_stress_resultant_vk(E,h,nu,r,u,up,slope):
    return E*h/(1-nu**2)*(up+nu*u/r+0.5*slope**2)

class CentralPointLoadProblem(FNBMProblem):
    nfields=6
    order=1
    def __init__(self,physics):
        self.physics=physics
        self.a,self.E,self.nu=physics.a,physics.E,physics.nu
        self.h=h_from_xi(physics.xi,physics.nu,physics.a)
        self.D=flexural_rigidity(self.E,self.h,self.nu)
        self.Fscale=force_scale(physics)
        self.interval=(0.,self.a)
    def fnbm_field_names(self):
        return ('u','w','phi','S','pu','kphi')
    def fnbm_mask(self,s,field):
        g=4*s*(1-s); one=torch.ones_like(s)
        return (self.h*(g if is_immovable(self.physics.edge_bc) else s),self.h*(1-s),g if is_clamped(self.physics.edge_bc) else s,self.Fscale*one,one,one/self.a)[field]
    def fnbm_lift(self,s,field,load):
        r=s*self.a
        A=load*self.Fscale/(8*math.pi*self.D)
        lr=torch.log(torch.clamp(s,min=1e-14))
        B=-.5*A if is_clamped(self.physics.edge_bc) else -(3+self.nu)*A/(2*(1+self.nu))
        w=A*r*r*lr+B*(r*r-self.a**2)
        ph=A*(2*r*lr+r)+2*B*r
        kphi=A*(2*lr+3)+2*B
        z=torch.zeros_like(r)
        return (z,w,ph,-load*self.Fscale/(2*math.pi)*torch.ones_like(r),z,kphi)[field]
    def fnbm_residual_blocks(self,x,fields,load,physics=None):
        u,w,ph,S,pu,kphi=fields[0].unbind(1)
        du,dw,dph,dS,dpu,dkphi=fields[1].unbind(1)
        r=x.reshape(-1); E,h,D,nu=self.E,self.h,self.D,self.nu
        cp=torch.cos(ph); sp=torch.sin(ph); tp=torch.tan(ph)
        cp=torch.where(cp.abs()<1e-10,torch.where(cp>=0,1e-10,-1e-10),cp)
        rho=r+u; p=1+pu
        R1=(E*h*(1-nu)*p*r*(p*r-rho*cp)
            +E*h*rho*(r*r*dpu+r*r*p*kphi*tp+nu*(pu*r-u)*cp)
            -(1-nu**2)*rho*r*S*kphi/cp)
        R2=(E*h*p*(nu*p*r+(u-nu*r)*cp)*tp
            +E*h*rho*(p*r+(nu*u-r)*cp)*kphi
            +(1-nu**2)*(rho*dS+(pu-u/r)*S)*cp)
        R3=(D*(1-nu)*p*(r*kphi-sp)*r*cp
            +D*rho*(r*r*dkphi+nu*r*kphi*cp-nu*sp)*cp
            +rho*p*r*S)
        return dict(zip(('R1','R2','R3','R4','R5','R6'),(R1/(E*h*self.a**2),R2/(E*h*self.a),R3/(D*self.a),dw-p*tp,du-pu,dph-kphi)))
    def fnbm_residual_scales(self):
        return dict(zip(('R1','R2','R3','R4','R5','R6'),self.physics.residual_weights))
    def fnbm_bc(self,x,fields,load):
        u,w,ph,S,pu,kphi=fields[0][-1]
        cp=torch.cos(ph); sp=torch.sin(ph)
        Q=S/self.a
        Nr=self.E*self.h/(1-self.nu**2)*((1+pu)/cp-1+self.nu*u/self.a)
        out=[]
        if is_simply_supported(self.physics.edge_bc): out.append(self.a*(kphi+self.nu*sp/self.a))
        if is_movable(self.physics.edge_bc): out.append((Q*sp-Nr*cp)/(self.E*self.h))
        out.append((2*math.pi*(self.a+u)*(Q*cp+Nr*sp)+load*self.Fscale)/self.Fscale)
        return torch.stack(out)
    def fnbm_bc_scales(self):
        weights=[]
        if is_simply_supported(self.physics.edge_bc): weights.append(self.physics.moment_bc_weight)
        if is_movable(self.physics.edge_bc): weights.append(self.physics.radial_bc_weight)
        weights.append(self.physics.load_bc_weight)
        return torch.tensor(weights,dtype=torch.float64)
    def fnbm_admissible(self,x,fields,load):
        return bool(torch.isfinite(fields[0]).all() and torch.isfinite(fields[1]).all() and fields[0][:,1].max()>=-1e-8*self.h)
    def fnbm_observables(self,solution):
        y=solution.predict(np.array([0.,self.a]))
        return {'w0_over_h':float(y[0,1]/self.h),'d_over_a':float(1+y[1,0]/self.a),'edge_rotation_abs':float(abs(y[1,2]))}
    def fnbm_control_quantity(self,solution):
        return self.fnbm_observables(solution)['w0_over_h']
    def fnbm_metadata(self):
        return {**super().fnbm_metadata(),**asdict(self.physics)}

problem=CentralPointLoadProblem(PHYSICS)

import pandas as pd

def _safe_cos_np(phi, eps=1e-10):
    cp = np.cos(phi)
    return np.where(np.abs(cp) < eps, np.where(cp >= 0, eps, -eps), cp)

def linear_point_fields_numpy(r, F, cfg):
    """Classical linear circular-plate point-load field for r>0.

    Returns w, slope, curvature w'', and S=rQ. It satisfies w(a)=0 and
    either slope(a)=0 (clamped) or M_r(a)=0 (simply supported).
    """
    r = np.asarray(r, float)
    a, E, nu = float(cfg.a), float(cfg.E), float(cfg.nu)
    h = h_from_xi(cfg.xi, nu, a)
    D = flexural_rigidity(E, h, nu)
    A = F/(8*math.pi*D)
    lr = np.log(np.maximum(r/a, 1e-300))

    if is_clamped(cfg.edge_bc):
        B = -0.5*A
        C0 = 0.5*A*a*a
    elif is_simply_supported(cfg.edge_bc):
        B = -(3+nu)*A/(2*(1+nu))
        C0 = -B*a*a
    else:
        raise ValueError(cfg.edge_bc)

    w = A*r*r*lr + B*r*r + C0
    slope = A*(2*r*lr+r) + 2*B*r
    curv = A*(2*lr+3) + 2*B
    S = np.full_like(r, -F/(2*math.pi))
    return w, slope, curv, S

def _reference_mesh(cfg):
    r0 = max(float(cfg.reference_r0_over_a)*float(cfg.a), 1e-8*float(cfg.a))
    return np.geomspace(r0, float(cfg.a), int(cfg.reference_mesh_points))

def solve_gr_bvp_central_load(Fbar, cfg, previous=None, max_nodes=40000):
    a, E, nu = float(cfg.a), float(cfg.E), float(cfg.nu)
    h = h_from_xi(cfg.xi, nu, a)
    D = flexural_rigidity(E, h, nu)
    F = force_from_Fbar(Fbar, cfg)
    r = _reference_mesh(cfg)

    def ode(rr, y):
        u, w, ph, S, up, kphi = y
        cp = _safe_cos_np(ph)
        sp = np.sin(ph)
        tp = np.tan(ph)
        rho = rr + u
        rho_safe = np.where(np.abs(rho) < 1e-12, np.where(rho >= 0, 1e-12, -1e-12), rho)
        p = 1 + up

        A1 = E*h*(1-nu)*p*rr*(p*rr-rho*cp)
        upp = (-A1/(E*h*rho_safe)
               - rr*rr*p*kphi*tp
               - nu*(up*rr-u)*cp
               + (1-nu**2)*rr*S*kphi/(E*h*cp))/(rr*rr)

        A2 = E*h*p*(nu*p*rr + (u-nu*rr)*cp)*tp
        B2 = E*h*rho*(p*rr + (nu*u-rr)*cp)*kphi
        Sp = (-(A2+B2)/((1-nu**2)*cp) - (up-u/rr)*S)/rho_safe

        kphip = (-(1-nu)*p*(rr*kphi-sp)*rr/rho_safe
                  - nu*rr*kphi*cp + nu*sp
                  - p*rr*S/(D*cp))/(rr*rr)
        wp = p*tp
        return np.vstack([up, wp, kphi, Sp, upp, kphip])

    def Nr_edge(yb):
        u, _, ph, S, up, _ = yb
        return E*h/(1-nu**2)*((1+up)/np.cos(ph)-1+nu*u/a)

    def bc(ya, yb):
        out = [ya[0], ya[2], yb[1]]  # u(0)=0, phi(0)=0, w(a)=0
        if is_clamped(cfg.edge_bc):
            out.append(yb[2])
        else:
            out.append(yb[5] + nu*np.sin(yb[2])/a)

        Nr = Nr_edge(yb)
        Q = yb[3]/a
        if is_immovable(cfg.edge_bc):
            out.append(yb[0])
        else:
            out.append(Q*np.sin(yb[2]) - Nr*np.cos(yb[2]))

        d = a + yb[0]
        out.append(2*math.pi*d*(Q*np.cos(yb[2]) + Nr*np.sin(yb[2])) + F)
        return np.asarray(out, float)

    if previous is not None:
        y0 = previous.sol(r)
    else:
        w, ph, kphi, S = linear_point_fields_numpy(r, F, cfg)
        y0 = np.vstack([np.zeros_like(r), w, ph, S, np.zeros_like(r), kphi])

    sol = solve_bvp(ode, bc, r, y0, tol=cfg.bvp_tol, max_nodes=max_nodes, verbose=0)
    if not sol.success:
        raise RuntimeError(f'GR BVP failed: BC={cfg.edge_bc}, Fbar={Fbar}: {sol.message}')
    return sol

def solve_vk_bvp_central_load(Fbar, cfg, previous=None, max_nodes=40000):
    """von Karman BVP in first-order form using S=rQ.

    Boundary conditions follow Plaut's statement that w' replaces phi in the
    boundary conditions; hence the movable-edge and resultant conditions keep
    the trigonometric form with slope in place of phi.
    """
    a, E, nu = float(cfg.a), float(cfg.E), float(cfg.nu)
    h = h_from_xi(cfg.xi, nu, a)
    D = flexural_rigidity(E, h, nu)
    F = force_from_Fbar(Fbar, cfg)
    r = _reference_mesh(cfg)

    def ode(rr, y):
        u, w, th, S, up, k = y
        upp = (-rr*up + u - rr*rr*th*k - 0.5*(1-nu)*rr*th*th)/(rr*rr)
        Nr = E*h/(1-nu**2)*(up + nu*u/rr + 0.5*th*th)
        Nrp = E*h/(1-nu**2)*(upp + nu*(up/rr-u/(rr*rr)) + th*k)
        Sp = -((Nr + rr*Nrp)*th + rr*Nr*k)
        kp = -S/(D*rr) - k/rr + th/(rr*rr)
        return np.vstack([up, th, k, Sp, upp, kp])

    def Nr_edge(yb):
        return E*h/(1-nu**2)*(yb[4] + nu*yb[0]/a + 0.5*yb[2]**2)

    def bc(ya, yb):
        out = [ya[0], ya[2], yb[1]]
        if is_clamped(cfg.edge_bc):
            out.append(yb[2])
        else:
            out.append(yb[5] + nu*yb[2]/a)

        Nr = Nr_edge(yb)
        Q = yb[3]/a
        if is_immovable(cfg.edge_bc):
            out.append(yb[0])
        else:
            out.append(Q*np.sin(yb[2]) - Nr*np.cos(yb[2]))

        d = a + yb[0]
        out.append(2*math.pi*d*(Q*np.cos(yb[2]) + Nr*np.sin(yb[2])) + F)
        return np.asarray(out, float)

    if previous is not None:
        y0 = previous.sol(r)
    else:
        w, th, k, S = linear_point_fields_numpy(r, F, cfg)
        y0 = np.vstack([np.zeros_like(r), w, th, S, np.zeros_like(r), k])

    sol = solve_bvp(ode, bc, r, y0, tol=cfg.bvp_tol, max_nodes=max_nodes, verbose=0)
    if not sol.success:
        raise RuntimeError(f'vK BVP failed: BC={cfg.edge_bc}, Fbar={Fbar}: {sol.message}')
    return sol

def _reference_cache_key(targets, cfg):
    return (
        tuple(np.round(np.asarray(targets,float),10)), str(cfg.edge_bc),
        round(float(cfg.xi),8), round(float(cfg.nu),8),
        round(float(cfg.bvp_tol),12), round(float(cfg.reference_r0_over_a),12),
        int(cfg.reference_mesh_points), round(float(cfg.reference_max_delta_Fbar),8),
    )

def _curve_from_bvp(targets, cfg, theory='GR'):
    targets = np.asarray(targets,float)
    cache = _GR_REFERENCE_CACHE if theory == 'GR' else _VK_REFERENCE_CACHE
    key = _reference_cache_key(targets,cfg)
    if key in cache:
        return cache[key].copy()

    rows=[]; previous=None; current=0.0
    h=h_from_xi(cfg.xi,cfg.nu,cfg.a)
    r0=max(cfg.reference_r0_over_a*cfg.a,1e-8*cfg.a)
    solver = solve_gr_bvp_central_load if theory == 'GR' else solve_vk_bvp_central_load

    for target in targets:
        target=float(target)
        if abs(target)<1e-15:
            rows.append({'load':0.0,'w0_over_h':0.0,'d_over_a':1.0,'edge_rotation_abs':0.0})
            continue
        n=max(1,int(math.ceil((target-current)/float(cfg.reference_max_delta_Fbar))))
        for val in np.linspace(current,target,n+1)[1:]:
            previous=solver(float(val),cfg,previous=previous)
        current=target
        yy=previous.sol(np.asarray([r0,cfg.a]))
        rows.append({
            'load':target,
            'w0_over_h':float(yy[1,0]/h),
            'd_over_a':float((cfg.a+yy[0,-1])/cfg.a),
            'edge_rotation_abs':float(abs(yy[2,-1])),
        })

    out=pd.DataFrame(rows)
    cache[key]=out.copy()
    return out

def reference_curve_gr(targets,cfg):
    return _curve_from_bvp(targets,cfg,'GR')

def reference_curve_vk(targets,cfg):
    return _curve_from_bvp(targets,cfg,'vK')

_GR_REFERENCE_CACHE = {}
_VK_REFERENCE_CACHE = {}
