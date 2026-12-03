import numpy as np
import torch
D=torch.float64

class FNBMProblem:
    """Override residual(x, fields, load), BC and trial functions. x in physical coordinates.
    fields[k] has shape (n, nfields), k is derivative order. Torch operations only.
    """
    interval=(0.,1.)
    nfields=1
    order=2
    linear=False
    def fnbm_mask(self,s,field): return torch.ones_like(s)
    def fnbm_lift(self,s,field): return torch.zeros_like(s)
    def fnbm_residual(self,x,fields,load): raise NotImplementedError
    def fnbm_bc(self,x,fields,load): return torch.empty(0,dtype=D)
    def fnbm_admissible(self,x,fields,load): return True
    def fnbm_initial(self,x,load): return np.zeros((len(x),self.nfields))

    def fnbm_prepare_physics(self,x): return {}
    def fnbm_residual_blocks(self,x,fields,load,physics=None): return {'equations':self.fnbm_residual(x,fields,load)}
    def fnbm_residual_scales(self): return {}
    def fnbm_bc_scales(self): return 1.
    def fnbm_observables(self,solution): return {}
    def fnbm_critical_points(self): return ()
    def fnbm_control_quantity(self,solution): return None
    def fnbm_initial_guess(self,x,parameters): return None
    def fnbm_initial_guess_derivatives(self,x,parameters,order=1): return None
    def fnbm_linearized_guess(self,x,parameters,order=0): return None
    def fnbm_initial_guess_source(self): return 'user_approximation'
    def fnbm_field_scales(self): return np.ones(self.nfields)
    def fnbm_admissible_transition(self,previous,candidate): return True
    def fnbm_initial_state(self,x,load): return self.fnbm_initial(x,load)
    def fnbm_metadata(self): return {'problem':type(self).__name__,'interval':list(self.interval),'nfields':self.nfields,'order':self.order}
    def fnbm_parameter_derivative(self,solver,c,load): return None
    def fnbm_coordinate_transform(self,s,field): return s
    def fnbm_custom_features(self,field): return None
    def fnbm_field_names(self): return tuple(f'u{i}' for i in range(self.nfields))

from dataclasses import dataclass
@dataclass(frozen=True)
class CriticalPoint:
    location: float
    kind: str = 'interior'
