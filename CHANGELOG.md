# 0.2.0rc2

- Independent SVD and least-squares thresholds.
- First/retry/final correction budgets and diagnostics.
- Derivative-aware projection and optional initial-field hooks.
- Transition admissibility and acceptance grid.
- Explicit config updates and multi-case candidate sweep.
- 10 additional core tests; 351 notebook-derived test scenarios for nine plate problems. Edge-moment BVP tests account for load normalization and continuation.

# FNBM 0.2.0rc1

Release candidate for the v0.2.0 development plan. The uploaded v0.1.0 package is the baseline; the original pytest suite is retained unchanged.

- Split numerical engine into config, basis, grids, problem, solver, correctors, adaptation and results modules; core.py remains a compatibility facade.
- Deep and composite frozen dictionaries, even/odd/custom transforms, Gaussian and Hermite enrichment, component-specific bases, derivative-weighted SVD.
- Named residual blocks, physical scaling, cached problem coefficients, load-dependent masks/lifts, problem-defined observables and control quantities.
- Gauss–Newton, damped and equilibrated Gauss–Newton, trust-region and LM correctors, secant and Petrov predictors, strict step rejection, warm-up and single-parameter material continuation.
- Configurable stages, Auto/explicit/locked settings, residual-only selection, stage checkpoints and result snapshots.
- Persist actual basis weights and SVD maps, grids, coefficient arrays and traces, alongside CSV/JSON results.
- 34 new test cases; 17 legacy cases retained.

Not a final mechanical-validation release: the nine original plate notebooks have not been migrated or rerun. Full curve verification was not part of that historical release.
