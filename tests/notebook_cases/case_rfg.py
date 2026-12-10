# Source: RFG_ring_stiffened_Table2_FNBM_v020rc2_Colab.ipynb
import math
from dataclasses import dataclass, replace, asdict, fields
import numpy as np
import torch
from scipy.integrate import solve_bvp
from fnbm import FNBM, FNBMConfig, FNBMProblem, FNBMAdapter, GridConfig, GridSpec, LocalEnrichment


@dataclass
class RFGPlateConfig:
    # Geometry / material
    ro: float = 1.0
    h_over_ro: float = 0.05
    grading: object = 1.0          # 'Ceramic', numeric n, or 'Metal'
    bc: str = "clamped"            # clamped | simply
    stiffened: bool = True

    Em: float = 1.0
    Ec: float = 427.0/70.0         # scaled by Em=70 GPa
    nu_m: float = 0.3
    nu_c: float = 0.3
    ks2: float = 5.0/6.0

    xi: float = 4.0                # hs/h
    rs_over_ro: float = 0.5
    bs_over_h: float = 1.0

    # Smooth representation of the localized ring reaction.
    # sigma≈0.03*ro is comparable with one coarse FD cell and is stable
    # for the global frozen-neural basis. Stage 3 studies this parameter.
    ring_sigma: float = 0.03

    # Independent reference and physical center cutoff
    bvp_tol: float = 3e-5
    bvp_max_delta_qbar: float = 50.
    bvp_nmesh: int = 420
    center_eps: float = 1e-5
    bc_weight: float = 20.

GRADING_CASES = ["Ceramic", 1., 2., 5., 10., "Metal"]

CASES = [(g,st,bc) for g in GRADING_CASES for st in (False,True) for bc in ('clamped','simply')]

SEARCH_TARGETS=np.linspace(50.,500.,8)

FINAL_TARGETS=np.linspace(50.,500.,11)

BASE_SEED=20260916

RUN_SPATIAL_RING_STUDY=True

RUN_CENTER_DIAGNOSTICS=False

REFERENCE_COMPARISON_POSTHOC=True

TRAIN_TOL=0.02

HOLDOUT_REPORT_TOL=0.05

HOLDOUT_RATIO_LIMIT=20.

BASE_PHYSICS=RFGPlateConfig()

def _is_ceramic(case):
    return isinstance(case, str) and case.lower().startswith("cer")

def _is_metal(case):
    return isinstance(case, str) and case.lower().startswith("met")

def material_properties_np(r, cfg):
    """
    Returns E(r), nu(r), E'(r), nu'(r).

    For numeric grading n:
        Vc=(r/ro)^n, Vm=1-Vc,
    followed by the Mori–Tanaka bulk/shear homogenization used in the paper.
    """
    r = np.asarray(r, dtype=float)
    ro = float(cfg.ro)
    Em, Ec = float(cfg.Em), float(cfg.Ec)
    num, nuc = float(cfg.nu_m), float(cfg.nu_c)

    if _is_ceramic(cfg.grading):
        return (
            np.full_like(r, Ec), np.full_like(r, nuc),
            np.zeros_like(r), np.zeros_like(r)
        )

    if _is_metal(cfg.grading):
        return (
            np.full_like(r, Em), np.full_like(r, num),
            np.zeros_like(r), np.zeros_like(r)
        )

    n = float(cfg.grading)
    rr = np.clip(r/ro, 1e-15, None)
    Vc = rr**n
    dVc_dr = n*rr**(n-1.0)/ro

    Bc = Ec/(3.0*(1.0-2.0*nuc))
    Gc = Ec/(2.0*(1.0+nuc))
    Bm = Em/(3.0*(1.0-2.0*num))
    Gm = Em/(2.0*(1.0+num))

    alpha_B = (Bm-Bc)/(Bc + 4.0*Gc/3.0)
    fc = Gc*(9.0*Bc + 8.0*Gc)/(6.0*(Bc + 2.0*Gc))
    alpha_G = (Gm-Gc)/(Gc + fc)

    denB = 1.0 + Vc*alpha_B
    denG = 1.0 + Vc*alpha_G

    B = Bc + (Bm-Bc)*(1.0-Vc)/denB
    G = Gc + (Gm-Gc)*(1.0-Vc)/denG

    dB_dVc = (Bm-Bc)*(-1.0-alpha_B)/(denB**2)
    dG_dVc = (Gm-Gc)*(-1.0-alpha_G)/(denG**2)

    Bp = dB_dVc*dVc_dr
    Gp = dG_dVc*dVc_dr

    den = 3.0*B + G
    E = 9.0*B*G/den
    nu = (3.0*B - 2.0*G)/(2.0*den)

    Ep = 9.0*((Bp*G + B*Gp)*den - B*G*(3.0*Bp + Gp))/(den**2)
    nup = (
        (3.0*Bp - 2.0*Gp)*2.0*den
        - (3.0*B - 2.0*G)*2.0*(3.0*Bp + Gp)
    )/(4.0*den**2)

    return E, nu, Ep, nup

def constitutive_arrays_np(r, cfg):
    h = cfg.h_over_ro*cfg.ro
    E, nu, Ep, nup = material_properties_np(r, cfg)

    A = E*h/(1.0-nu**2)
    D = E*h**3/(12.0*(1.0-nu**2))
    C = cfg.ks2*E*h/(2.0*(1.0+nu))

    Ap = h*(Ep*(1.0-nu**2) + 2.0*E*nu*nup)/(1.0-nu**2)**2
    Dp = h**3/12.0*(Ep*(1.0-nu**2) + 2.0*E*nu*nup)/(1.0-nu**2)**2
    Cp = cfg.ks2*h/2.0*(Ep*(1.0+nu) - E*nup)/(1.0+nu)**2

    return A, D, C, Ap, Dp, Cp, nu, nup

def q_dimensional(qbar, cfg):
    h = cfg.h_over_ro*cfg.ro
    return float(qbar)*cfg.Em*h**4/cfg.ro**4

def ring_delta_np(r, cfg):
    r = np.asarray(r, dtype=float)
    if not cfg.stiffened:
        return np.zeros_like(r)
    rs = cfg.rs_over_ro*cfg.ro
    sig = float(cfg.ring_sigma)
    return np.exp(-0.5*((r-rs)/sig)**2)/(sig*np.sqrt(2.0*np.pi))

class RFGProblem(FNBMProblem):
    nfields=3
    order=2
    def __init__(self,physics):
        self.physics=physics
        self.ro=physics.ro
        self.h=physics.h_over_ro*physics.ro
        self.interval=(0.,self.ro)
    def fnbm_field_names(self): return ('u','w','psi')
    def fnbm_mask(self,s,field):
        return (self.h*s*(1-s), self.h*(1-s*s), self.h/self.ro*s*(1-s) if self.physics.bc=='clamped' else self.h/self.ro*s)[field]
    def fnbm_coordinate_transform(self,s,field):
        return torch.stack((s*s,s**4),dim=1)
    def fnbm_custom_features(self,field):
        return lambda s: torch.stack([s**(2*k) for k in range(5)],dim=1)
    def fnbm_prepare_physics(self,x):
        return dict(zip(('A','D','C','Ap','Dp','Cp','nu','nup'),[torch.as_tensor(v,dtype=torch.float64) for v in constitutive_arrays_np(x.detach().cpu().numpy(),self.physics)]))
    def fnbm_residual_blocks(self,x,fields,load,physics=None):
        r=x.reshape(-1); cfg=self.physics; ro,h=self.ro,self.h
        u,w,psi=fields[0].unbind(1)
        up,wp,psip=fields[1].unbind(1)
        upp,wpp,psipp=fields[2].unbind(1)
        A,D,C,Ap,Dp,Cp,nu,nup=(physics[k] for k in ('A','D','C','Ap','Dp','Cp','nu','nup'))
        eps_r=up+0.5*wp**2+nu*u/r
        eps_t=u/r+nu*(up+0.5*wp**2)
        Nr,Nt=A*eps_r,A*eps_t
        kap_r=psip+nu*psi/r; kap_t=psi/r+nu*psip
        Mr,Mt=D*kap_r,D*kap_t
        Qr=C*(psi+wp)
        q=load*cfg.Em*h**4/ro**4
        if cfg.stiffened:
            rs=cfg.rs_over_ro*ro; hs=cfg.xi*h; bs=cfg.bs_over_h*h; es=.5*(hs+h)
            delta_s=torch.exp(-.5*((r-rs)/cfg.ring_sigma)**2)/(cfg.ring_sigma*math.sqrt(2*math.pi))
            Ns=cfg.Em*hs*bs*(u+es*psi)/rs
            Ms=cfg.Em*hs**3*bs/12*psi/rs
            Fr=-Ns/rs; Ts=(Ms+Ns*es)/rs; Fz=Ns*wp/rs
        else:
            delta_s=Fr=Ts=Fz=torch.zeros_like(r)
        R1=Ap*eps_r+A*(upp+wp*wpp+nup*u/r+nu*(up/r-u/r**2))+(Nr-Nt)/r+Fr*delta_s
        R2=Dp*kap_r+D*(psipp+nup*psi/r+nu*(psip/r-psi/r**2))+(Mr-Mt)/r-Qr-Ts*delta_s
        R3=Cp*(psi+wp)+C*(psip+wpp)+Qr/r+Nr*wpp+Nt*wp/r+q+Fz*delta_s
        return {'R1':R1/(cfg.Em*h**3/ro**3),'R2':R2/(cfg.Em*h**4/ro**3),'R3':R3/(cfg.Em*h**4/ro**4)}
    def fnbm_bc(self,x,fields,load):
        center=(fields[1][0,1]*self.ro/self.h).reshape(1)
        if self.physics.bc=='clamped': return center
        _,D,_,_,_,_,nu,_=constitutive_arrays_np(np.array([self.ro]),self.physics)
        return torch.cat((center,(float(D[0])*(fields[1][-1,2]+float(nu[0])*fields[0][-1,2]/self.ro)/(self.physics.Em*self.h**3/self.ro)).reshape(1)))
    def fnbm_bc_scales(self): return self.physics.bc_weight
    def fnbm_admissible(self,x,fields,load):
        return bool(all(torch.isfinite(f).all() for f in fields))
    def fnbm_observables(self,solution):
        w=float(solution.predict(np.array([0.]))[0,1]/self.h)
        return {'w0_over_h':abs(w),'signed_w0_over_h':w}
    def fnbm_control_quantity(self,solution): return self.fnbm_observables(solution)['signed_w0_over_h']
    def fnbm_metadata(self): return {**super().fnbm_metadata(),**asdict(self.physics)}

def problem_for(case,sigma=.04):
    g,st,bc=case
    return RFGProblem(replace(BASE_PHYSICS,grading=g,stiffened=st,bc=bc,ring_sigma=sigma*BASE_PHYSICS.ro))

import pandas as pd

def solve_rfg_bvp(qbar, cfg, previous=None, max_nodes=50000):
    """
    Independent BVP reference.

    The equilibrium equations are written in resultant form:
        Nr' + (Nr-Ntheta)/r + Fr*delta_s = 0
        Mr' + (Mr-Mtheta)/r - Qr - Ts*delta_s = 0
        Qr' + Qr/r + Nr*w'' + Ntheta*w'/r + q + Fz*delta_s = 0

    Ring reactions follow Eqs. (7)-(10) of the paper and are regularized
    through a normalized Gaussian delta_s.
    """
    ro = float(cfg.ro)
    h = float(cfg.h_over_ro*cfg.ro)
    eps = float(cfg.center_eps)
    q = q_dimensional(qbar, cfg)

    rs = cfg.rs_over_ro*ro
    hs = cfg.xi*h
    bs = cfg.bs_over_h*h
    es = 0.5*(hs+h)
    Es = cfg.Em
    EA_s = Es*hs*bs
    EI_s = Es*hs**3*bs/12.0

    r = np.linspace(eps, ro, int(cfg.bvp_nmesh))

    def ode(rr, y):
        u, up, w, wp, psi, psip = y
        A, D, C, Ap, Dp, Cp, nu, nup = constitutive_arrays_np(rr, cfg)

        eps_r = up + 0.5*wp**2 + nu*u/rr
        eps_t = u/rr + nu*(up + 0.5*wp**2)
        Nr = A*eps_r
        Nt = A*eps_t

        kap_r = psip + nu*psi/rr
        kap_t = psi/rr + nu*psip
        Mr = D*kap_r
        Mt = D*kap_t
        Qr = C*(psi+wp)

        if cfg.stiffened:
            delta_s = ring_delta_np(rr, cfg)
            uc = u + es*psi
            Ns = EA_s*uc/rs
            Ms = EI_s*psi/rs
            Fr = -Ns/rs
            Ts = (Ms + Ns*es)/rs
            Fz = Ns*wp/rs
        else:
            delta_s = np.zeros_like(rr)
            Fr = np.zeros_like(rr)
            Ts = np.zeros_like(rr)
            Fz = np.zeros_like(rr)

        # Transverse equilibrium -> w''
        denom = C + Nr
        denom = np.where(
            np.abs(denom) < 1e-12,
            np.sign(denom)*1e-12 + (denom == 0)*1e-12,
            denom,
        )
        wpp = -(
            Cp*(psi+wp) + C*psip + Qr/rr
            + Nt*wp/rr + q + Fz*delta_s
        )/denom

        # Moment equilibrium -> psi''
        psipp = (
            -Dp*kap_r
            -D*(nup*psi/rr + nu*(psip/rr - psi/rr**2))
            -(Mr-Mt)/rr
            +Qr + Ts*delta_s
        )/D

        # In-plane equilibrium -> u''
        upp = (
            -Ap*eps_r
            -A*(wp*wpp + nup*u/rr + nu*(up/rr-u/rr**2))
            -(Nr-Nt)/rr
            -Fr*delta_s
        )/A

        return np.vstack([up, upp, wp, wpp, psip, psipp])

    def bc(ya, yb):
        # Paper's center conditions are imposed at r=eps.
        A0, D0, C0, *_ = constitutive_arrays_np(np.array([eps]), cfg)
        inner = [
            ya[0],                     # u(0)=0
            ya[4],                     # psi(0)=0
            C0[0]*(ya[4]+ya[3]),       # Qr(0)=0
        ]

        if cfg.bc == "clamped":
            outer = [yb[0], yb[2], yb[4]]
        elif cfg.bc == "simply":
            _, D1, _, _, _, _, nu1, _ = constitutive_arrays_np(np.array([ro]), cfg)
            Mr1 = D1[0]*(yb[5] + nu1[0]*yb[4]/ro)
            outer = [yb[0], yb[2], Mr1]
        else:
            raise ValueError("bc must be 'clamped' or 'simply'")

        return np.asarray(inner + outer, dtype=float)

    if previous is not None:
        y0 = previous.sol(r)
    else:
        s = r/ro
        amp = 3.0*h*min(max(float(qbar)/500.0, 0.05), 1.0)
        if cfg.bc == "clamped":
            w0 = amp*(1.0-s**2)**2
        else:
            w0 = amp*(1.0-s**2)
        wp0 = np.gradient(w0, r)
        psi0 = -wp0
        y0 = np.vstack([
            np.zeros_like(r),
            np.zeros_like(r),
            w0,
            wp0,
            psi0,
            np.gradient(psi0, r),
        ])

    sol = solve_bvp(
        ode, bc, r, y0,
        tol=float(cfg.bvp_tol),
        max_nodes=int(max_nodes),
    )
    if not sol.success:
        raise RuntimeError(sol.message)
    return sol

def bvp_curve_at_targets(targets, cfg):
    targets = np.asarray(targets, dtype=float)
    if np.any(np.diff(targets) <= 0):
        raise ValueError("targets must be strictly increasing")

    h = cfg.h_over_ro*cfg.ro
    prev = None
    current = 0.0
    rows = []
    sols = []

    for target in targets:
        nsub = max(1, int(np.ceil((target-current)/cfg.bvp_max_delta_qbar)))
        for qbar in np.linspace(current, target, nsub+1)[1:]:
            try:
                prev = solve_rfg_bvp(float(qbar), cfg, previous=prev)
            except RuntimeError:
                # A previous adaptive mesh can occasionally become too dense
                # around the regularized ring. Restarting from the smooth
                # analytical initial guess is more robust for the next load.
                prev = solve_rfg_bvp(
                    float(qbar), cfg, previous=None, max_nodes=100000
                )
        current = float(target)
        w0 = float(prev.sol(np.array([cfg.center_eps]))[2, 0])
        rows.append({
            "qbar": current,
            "w0_over_h": abs(w0)/h,
        })
        sols.append(prev)

    return pd.DataFrame(rows), sols

def solve_bvp_to_500(cfg):
    curve, sols = bvp_curve_at_targets([500.0], cfg)
    return float(curve.iloc[-1]["w0_over_h"]), sols[-1]
