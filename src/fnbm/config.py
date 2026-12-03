from dataclasses import dataclass, asdict, replace, field, InitVar, fields
from pathlib import Path
import json
from .grids import GridConfig

@dataclass(frozen=True)
class LocalEnrichment:
    center: float
    width: float = .08
    kind: str = 'gaussian'
    def __post_init__(self):
        if not 0<=self.center<=1 or self.width<=0 or self.kind not in ('gaussian','hermite'): raise ValueError('Invalid local enrichment')

class _Section:
    def fnbm_patch(self):
        return {k:v for k,v in asdict(self).items() if v is not None and v not in ('Auto','Inherit')}

@dataclass(frozen=True)
class BasisConfig(_Section):
    seed: object = None
    raw_features: object = None
    keep_features: object = None
    scales: object = None
    dictionary: object = None
    family: object = None
    input_mode: object = None
    local_centers: object = None
    local_sigma: object = None
    enrichment: object = None
    enrichment_centers: object = None
    enrichment_sigma: object = None
    deterministic_centers: object = None
    svd_rcond: object = None
    basis_svd_rcond: object = None
    svd_mode: object = None
    derivative_weight: object = None
    derivative_weights: object = None
    deep_layers: object = None
    dictionary_components: object = None
    reference_points: object = None

@dataclass(frozen=True)
class CorrectorConfig(_Section):
    method: object = None
    damping: object = None
    ridge: object = None
    max_iterations: object = None
    first_step_iterations: object = None
    next_step_iterations: object = None
    final_iterations: object = None
    final_correction_mode: object = None
    corrector_lstsq_rcond: object = None
    row_equilibration: object = None
    column_equilibration: object = None
    row_scale_min: object = None
    row_scale_max: object = None
    column_norm_floor: object = None
    line_search: object = None
    max_backtracking: object = None
    def fnbm_patch(self):
        aliases={'method':'corrector_method','max_iterations':'max_nfev'}
        return {aliases.get(k,k):v for k,v in super().fnbm_patch().items()}

@dataclass(frozen=True)
class ContinuationConfig(_Section):
    method: object = None
    max_step: object = None
    min_step: object = None
    step_growth: object = None
    step_shrink: object = None
    max_retries: object = None
    solution_step: object = None
    tangent_method: object = None
    tangent_damping: object = None
    tangent_lstsq_rcond: object = None
    initial_guess_strategy: object = None
    initial_equilibrium: object = None
    linearized_first_step: object = None
    warmup_targets: object = None
    def fnbm_patch(self):
        return {('continuation' if k=='method' else k):v for k,v in super().fnbm_patch().items()}

@dataclass(frozen=True)
class AdaptationConfig:
    enabled: bool = True
    locked: tuple = ()
    alpha: float = .5
    beta: float = .5
    near_best_rel: float = 0.
    near_best_abs: float = 0.
    require_full_rank: bool = False
    def __post_init__(self):
        if min(self.alpha,self.beta,self.near_best_rel,self.near_best_abs)<0 or self.alpha+self.beta<=0: raise ValueError('Invalid ranking settings')

@dataclass(frozen=True)
class FNBMConfig:
    seed: int = 42
    raw_features: int = 36
    keep_features: int = 20
    scales: tuple = (0.5, 1., 2., 4.)
    dictionary: str = 'multiscale'
    family: str = 'tanh'
    input_mode: str = 'x'
    local_centers: tuple = (0.2, 0.5, 0.8)
    local_sigma: float = 0.2
    enrichment_centers: tuple = ()
    enrichment_sigma: float = 0.08
    svd_rcond: float = 1e-9
    basis_svd_rcond: float | None = None
    corrector_lstsq_rcond: float | str | None = None
    tangent_lstsq_rcond: float | str | None = None
    projection_lstsq_rcond: float | str | None = None
    final_correction_mode: str = 'on_rejection'
    initial_guess_strategy: str = 'legacy'
    projection_orders: tuple = (0,)
    projection_weights: tuple = (1.,)
    projection_regularization: float = 0.
    acceptance_grid: object = None
    derivative_weight: float = 1.
    reference_points: int = 100
    collocation: int = 80
    selection_points: int = 127
    holdout_points: int = 151
    cluster_centers: tuple = ()
    cluster_fraction: float = 0.25
    max_nfev: int = 80
    ridge: float = 0.
    continuation: str = 'petrov_tangent'
    max_step: float = 0.5
    min_step: float = 1e-5
    step_growth: float = 1.4
    step_shrink: float = 0.5
    max_retries: int = 14
    residual_tol: float = 1e-3
    bc_tol: float = 1e-8
    solution_step: float = 0.25
    locked: tuple = ()
    svd_mode: str = 'values_d1'
    derivative_weights: tuple = (1.,1.,1.)
    deep_layers: int = 2
    deterministic_centers: tuple = ()
    corrector_method: str = 'trust_region'
    damping: float = 1e-8
    row_equilibration: bool = False
    column_equilibration: bool = False
    row_scale_min: float = 1e-4
    row_scale_max: float = 1e4
    column_norm_floor: float = 1e-10
    line_search: bool = True
    max_backtracking: int = 16
    first_step_iterations: int = 0
    next_step_iterations: int = 0
    final_iterations: int = 0
    tangent_method: str = 'auto'
    tangent_damping: float = 0.
    max_residual_tol: float = 1e300
    initial_equilibrium: bool = False
    linearized_first_step: bool = False
    warmup_targets: tuple = ()
    grids: GridConfig | None = None
    field_basis: dict = field(default_factory=dict)
    auto_fields: tuple | None = None
    enrichment: tuple = ()
    dictionary_components: tuple = ('multiscale','multiscale_local')
    adaptation_enabled: bool = True
    rank_alpha: float = .5
    rank_beta: float = .5
    near_best_rel: float = 0.
    near_best_abs: float = 0.
    require_full_rank: bool = False
    basis: InitVar[BasisConfig | None] = None
    corrector: InitVar[CorrectorConfig | None] = None
    continuation_config: InitVar[ContinuationConfig | None] = None
    adaptation: InitVar[AdaptationConfig | None] = None

    def fnbm_rcond(self, operation):
        key={'basis':'basis_svd_rcond','corrector':'corrector_lstsq_rcond','tangent':'tangent_lstsq_rcond','projection':'projection_lstsq_rcond'}[operation]
        v=getattr(self,key)
        return self.svd_rcond if v is None else (None if v=='backend' else v)

    def __post_init__(self,basis,corrector,continuation_config,adaptation):
        # Resolve section-style requests to the legacy flat configuration.
        # Explicit section values are manual; Auto values are mutable; Inherit uses current defaults.
        locked=set(self.locked); auto=set(self.auto_fields or ()); section_mode=False
        if isinstance(self.continuation,ContinuationConfig):
            continuation_config=self.continuation; object.__setattr__(self,'continuation','petrov_tangent')
        for section,aliases in ((basis,{}),(corrector,{'method':'corrector_method','max_iterations':'max_nfev'}),(continuation_config,{'method':'continuation'})):
            if section is None: continue
            section_mode=True
            for k,v in asdict(section).items():
                k=aliases.get(k,k)
                if v is None or v=='Inherit': continue
                if v=='Auto': auto.add(k); continue
                object.__setattr__(self,k,v); locked.add(k)
        if adaptation:
            for name,value in [('adaptation_enabled',adaptation.enabled),('rank_alpha',adaptation.alpha),('rank_beta',adaptation.beta),('near_best_rel',adaptation.near_best_rel),('near_best_abs',adaptation.near_best_abs),('require_full_rank',adaptation.require_full_rank)]: object.__setattr__(self,name,value)
            for k in adaptation.locked:
                key=k.split('.')[-1]
                if key=='method': key='corrector_method' if k.startswith('corrector.') else 'continuation'
                locked.add(key)
        if section_mode: object.__setattr__(self,'auto_fields',tuple(sorted(auto)))
        object.__setattr__(self,'locked',tuple(sorted(locked)))
        if isinstance(self.grids,dict): object.__setattr__(self,'grids',GridConfig(**self.grids))
        for k in ('scales','local_centers','enrichment_centers','cluster_centers','locked','derivative_weights','deterministic_centers','warmup_targets','auto_fields','dictionary_components','enrichment'):
            if isinstance(getattr(self,k),list): object.__setattr__(self,k,tuple(getattr(self,k)))
        object.__setattr__(self,'enrichment',tuple(LocalEnrichment(**e) if isinstance(e,dict) else e for e in self.enrichment))
        normalized={}
        for name,opts in self.field_basis.items():
            patch=opts.fnbm_patch() if hasattr(opts,'fnbm_patch') else dict(opts)
            normalized[name]={k:tuple(v) if isinstance(v,list) else v for k,v in patch.items()}
        object.__setattr__(self,'field_basis',normalized)
        if min(self.first_step_iterations,self.next_step_iterations,self.final_iterations)<0: raise ValueError('Negative iteration budget')
        if self.svd_mode not in ('values','values_d1','values_d1_d2','weighted_derivatives') or not self.derivative_weights or min(self.derivative_weights)<0: raise ValueError('Invalid SVD mode/weights')
        if self.corrector_method not in ('linear_lstsq','trust_region','gauss_newton','damped_gauss_newton','equilibrated_gauss_newton','levenberg_marquardt'): raise ValueError('Unknown corrector')
        if self.tangent_method not in ('auto','analytical','finite_difference') or min(self.damping,self.tangent_damping)<0 or self.max_backtracking<0 or self.deep_layers<1 or self.max_residual_tol<=0 or not 0<self.row_scale_min<=self.row_scale_max or self.column_norm_floor<=0: raise ValueError('Invalid corrector/continuation settings')
        if not (0 < self.keep_features <= self.raw_features and self.reference_points >= 2 and self.collocation >= 2 and self.selection_points >= 2 and self.holdout_points >= 2):
            raise ValueError('Invalid basis/grid dimensions')
        if not (0 < self.min_step <= self.max_step and 0 < self.step_shrink < 1 and self.step_growth >= 1 and self.residual_tol > 0 and self.bc_tol > 0 and self.max_nfev > 0 and self.max_retries > 0):
            raise ValueError('Invalid solver configuration')
        if self.dictionary not in ('single','multiscale','local_pou','multiscale_local','composite') or self.family not in ('tanh','mixed','sin','deep_tanh') or self.input_mode not in ('x','identity','radial','even','odd','custom') or self.continuation not in ('fixed_load','petrov_tangent','solution_controlled','secant'):
            raise ValueError('Unknown configuration mode')
        if not self.scales or min(self.scales)<=0 or self.local_sigma<=0 or self.enrichment_sigma<=0 or self.ridge<0 or self.svd_rcond<=0 or self.derivative_weight<0 or not 0<=self.cluster_fraction<1:
            raise ValueError('Invalid basis settings')
        if self.dictionary in ('local_pou','multiscale_local') and not self.local_centers:
            raise ValueError('Local centers required')
        if self.dictionary=='composite' and (not self.dictionary_components or set(self.dictionary_components)-{'single','multiscale','local_pou','multiscale_local'}): raise ValueError('Invalid composite dictionary')
        import math
        for key in ('svd_rcond','basis_svd_rcond','corrector_lstsq_rcond','tangent_lstsq_rcond','projection_lstsq_rcond'):
            v=getattr(self,key)
            if v is None and key!='svd_rcond': continue
            if v=='backend' and key not in ('svd_rcond','basis_svd_rcond'): continue
            if not isinstance(v,(int,float)) or not math.isfinite(v) or not 0<v<1: raise ValueError(f'Invalid {key}')
        if self.basis_svd_rcond is not None and self.svd_rcond!=1e-9 and self.svd_rcond!=self.basis_svd_rcond: raise ValueError('Conflicting legacy and basis SVD thresholds')
        if self.final_correction_mode not in ('on_rejection','always','adaptive'): raise ValueError('Invalid final correction mode')
        if self.initial_guess_strategy not in ('legacy','zero','previous_state','tangent','secant','user_defined','linearized_problem','transferred_solution','auto'): raise ValueError('Invalid initial guess strategy')
        for k in ('projection_orders','projection_weights'):
            object.__setattr__(self,k,tuple(getattr(self,k)))
        if isinstance(self.acceptance_grid,dict):
            from .grids import GridSpec
            object.__setattr__(self,'acceptance_grid',GridSpec(**self.acceptance_grid))
        if set(self.locked)-set(asdict(self)):
            raise ValueError('Unknown locked field')

    @classmethod
    def auto(cls, **kwargs):
        aliases={'corrector':'corrector_method','basis_dimension':'keep_features','local_enrichment':'enrichment_centers'}
        kwargs={aliases.get(k,k):v for k,v in kwargs.items()}
        auto=tuple(k for k,v in kwargs.items() if isinstance(v,str) and v=='Auto')
        values={k:v for k,v in kwargs.items() if k not in auto}
        locked=tuple(values.pop('locked',()))
        # Explicit concrete values are locked; unspecified numerical options retain legacy defaults.
        auto=tuple(dict.fromkeys((*auto, *(['raw_features'] if 'keep_features' in auto else []), *(['cluster_centers','enrichment_sigma'] if 'enrichment_centers' in auto else []))))
        return cls(**values,auto_fields=auto if auto else None,locked=tuple(sorted(set(locked)|set(values))))

    def fnbm_save(self,path):
        Path(path).write_text(json.dumps(asdict(self),indent=2))

    @classmethod
    def fnbm_load(cls,path):
        d=json.loads(Path(path).read_text())
        for k,v in d.items():
            if isinstance(v,list): d[k]=tuple(v)
        return cls(**d)


# All configurations are resolved before constructing the numerical engine.
ResolvedConfig = FNBMConfig
