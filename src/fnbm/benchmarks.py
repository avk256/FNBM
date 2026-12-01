"""Verification problems only, not inputs to tuning."""
import numpy as np
import torch
from scipy.integrate import solve_bvp
from scipy.optimize import brentq
from .core import FNBMProblem

class FNBMPoisson(FNBMProblem):
    linear=True
    def fnbm_mask(self,s,field): return s*(1-s)
    def fnbm_residual(self,x,fields,load): return -fields[2][:,0]-load*torch.sin(torch.pi*x)
    def fnbm_bc(self,x,fields,load): return fields[0][:,0]

class FNBMBratu(FNBMProblem):
    def fnbm_mask(self,s,field): return s*(1-s)
    def fnbm_residual(self,x,fields,load): return fields[2][:,0]+load*torch.exp(fields[0][:,0])
    def fnbm_bc(self,x,fields,load): return fields[0][:,0]

def fnbm_poisson_exact(x): return np.sin(np.pi*x)/np.pi**2

def fnbm_bratu_lambda(theta): return theta**2/(2*np.cosh(theta/4)**2)

def fnbm_bratu_exact(x,theta): return -2*np.log(np.cosh(theta*(x-.5)/2)/np.cosh(theta/4))

def fnbm_bratu_theta(lam,upper=False):
    if not 0<lam<3.513830719: raise ValueError('Expected two distinct real branches')
    fold=brentq(lambda t:t*np.tanh(t/4)-4,4,8)
    hi=2*fold
    while fnbm_bratu_lambda(hi)>lam: hi*=1.5
    return brentq(lambda t:fnbm_bratu_lambda(t)-lam,*( (fold,hi) if upper else (0,fold)))

def fnbm_bvp(problem,load,upper=False):
    x=np.linspace(0,1,101); y=np.zeros((2,len(x)))
    if isinstance(problem,FNBMBratu):
        if upper: y[0]=16*x*(1-x); y[1]=16*(1-2*x)
        fn=lambda x,y:np.vstack((y[1],-load*np.exp(y[0])))
    elif isinstance(problem,FNBMPoisson): fn=lambda x,y:np.vstack((y[1],-load*np.sin(np.pi*x)))
    else: raise TypeError('No independent BVP for this problem')
    sol=solve_bvp(fn,lambda a,b:np.array([a[0],b[0]]),x,y,tol=1e-9,max_nodes=10000)
    if not sol.success: raise RuntimeError(sol.message)
    return sol
