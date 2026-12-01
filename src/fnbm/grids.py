"""Deterministic normalized grids; holdout is generated independently."""
from dataclasses import dataclass
import numpy as np

@dataclass(frozen=True)
class GridSpec:
    kind: str = 'midpoint'
    points: int = 80
    seed: int = 2026
    centers: tuple = ()
    width: float = .08
    custom: tuple = ()
    exclude: tuple = ()
    exclusion_radius: float = 1e-10

    def __post_init__(self):
        for k in ('centers','custom','exclude'):
            object.__setattr__(self,k,tuple(getattr(self,k)))
        if self.points < 2 or self.width <= 0 or self.exclusion_radius < 0:
            raise ValueError('Invalid grid specification')

    def fnbm_nodes(self, avoid=()):
        n=self.points; t=(np.arange(n)+.5)/n
        if self.kind=='uniform': x=np.linspace(0,1,n)
        elif self.kind=='midpoint': x=t
        elif self.kind in ('chebyshev','boundary_clustered'): x=(1-np.cos(np.pi*t))/2
        elif self.kind=='random': x=np.random.default_rng(self.seed).uniform(0,1,n)
        elif self.kind in ('clustered','interior_clustered','multiregion_clustered','residual_adaptive'):
            x=np.r_[t,*[np.clip(c+self.width*(2*t-1),1e-12,1-1e-12) for c in self.centers]]
        elif self.kind=='custom': x=np.asarray(self.custom,float)
        else: raise ValueError(f'Unknown grid {self.kind}')
        x=np.unique(x)
        if not np.all(np.isfinite(x)) or np.any((x<0)|(x>1)): raise ValueError('Grid outside [0,1]')
        for c in self.exclude: x=x[np.abs(x-c)>self.exclusion_radius]
        for c in avoid: x=x[np.abs(x-c)>1e-12]
        if len(x)<2: raise ValueError('Grid has fewer than two distinct points')
        return x

@dataclass(frozen=True)
class GridConfig:
    training: GridSpec = GridSpec()
    selection: GridSpec = GridSpec('midpoint',257)
    holdout: GridSpec = GridSpec('random',500)
    reference: GridSpec = GridSpec('chebyshev',240)
    evaluation: GridSpec = GridSpec('uniform',501)

    def __post_init__(self):
        for k in ('training','selection','holdout','reference','evaluation'):
            v=getattr(self,k)
            if isinstance(v,dict): object.__setattr__(self,k,GridSpec(**v))
