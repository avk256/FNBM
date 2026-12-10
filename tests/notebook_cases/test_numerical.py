import json
from pathlib import Path
from dataclasses import replace, fields
import numpy as np
import pandas as pd
import pytest
from fnbm import FNBM, FNBMConfig
from .cases import cases

DATA=Path(__file__).parent/"data"
MANIFEST=json.loads((DATA/"manifest.json").read_text())
@pytest.fixture(params=list(MANIFEST))
def saved(request):
    folder=DATA/request.param
    problem=dict(cases())[MANIFEST[request.param]]
    meta=json.loads((folder/"metadata.json").read_text())["problem"]
    physics=replace(problem.physics,**{f.name:meta[f.name] for f in fields(problem.physics) if f.name in meta})
    problem=type(problem)(physics)
    return folder,problem,pd.read_csv(folder/"solution_path.csv")

@pytest.mark.regression
def test_restore_endpoint(saved):
    folder,problem,reference=saved
    model=FNBM.fnbm_restore(problem,folder)
    path=model.fnbm_path()
    assert path.loads==pytest.approx(reference.load.to_numpy())
    sol=path.solutions[-1]
    assert sol.converged
    for key,value in sol.observables.items():
        assert value==pytest.approx(reference.iloc[-1][key],rel=1e-5,abs=1e-8)
    metrics=sol.residual_metrics
    assert metrics["rms"]==pytest.approx(reference.iloc[-1]["rms"],rel=.02,abs=1e-8)
    assert metrics["bc_max"]<=model.cfg.bc_tol
    hold=path.validate("holdout").to_dataframe()
    assert np.isfinite(hold[["rms","max","bc_max"]].to_numpy()).all()
    old=pd.read_csv(folder/"holdout_metrics.csv")
    assert hold.iloc[-1]["rms"]==pytest.approx(old.iloc[-1]["rms"],rel=.02,abs=1e-8)

@pytest.mark.integration
def test_solve_first_positive_target(saved):
    folder,problem,reference=saved
    cfg=FNBMConfig.fnbm_load(folder/"config.json")
    row=reference[reference.load>0].iloc[0]
    model=FNBM(problem,cfg).fnbm_solve([float(row.load)])
    sol=model.fnbm_path().solutions[-1]
    assert sol.load==pytest.approx(row.load)
    assert sol.converged
    key=next(k for k in ("w0_over_h","wmax_over_h","w_inner_over_h") if k in row.index)
    assert sol.observables[key]==pytest.approx(row[key],rel=.05,abs=1e-4)

@pytest.mark.regression
@pytest.mark.bvp
def test_independent_bvp(saved):
    from . import case_3_1 as a, case_3_2 as b, case_4 as c, case_5 as e, case_6_1 as f, case_6_2 as g, case_7_1 as h, case_7_2 as i, case_rfg as j
    folder,problem,reference=saved
    fn={"3_1":a.reference_curve,"3_2":b.reference_curve,"4":c.reference_curve_gr,
        "5":e.run_reference_path,"6_1":f.reference_curve,"6_2":g.gr_reference_curve,
        "7_1":h.reference_curve_at_targets,"7_2":i.reference_curve_at_targets,
        "rfg":j.bvp_curve_at_targets}[folder.name]

    row = reference[reference.load > 0].iloc[0]

    solver_load = float(row.load)
    target_load = solver_load

    if folder.name == "5":
        # FNBM stores M0*a/D; BVP expects physics.normalization.
        physics = problem.physics
        if physics.normalization == "Mh_over_D":
            thickness = e.h_from_xi(physics.xi, physics.nu, physics.a)
            target_load = solver_load * thickness / physics.a
        elif physics.normalization != "Ma_over_D":
            pytest.fail(f"Unknown edge-moment normalization: {physics.normalization}")

        # Continue from the unloaded state in BVP load units.
        targets = np.linspace(0.0, target_load, 21)
    else:
        targets = np.array([target_load])

    result = fn(targets, problem.physics)

    # Some reference solvers return (DataFrame, BVP solutions).
    if isinstance(result, tuple):
        result = result[0]
    assert isinstance(result, pd.DataFrame)
    assert not result.empty
    if folder.name == "5":
        assert result.iloc[-1]["load"] == pytest.approx(target_load)
    key=next(k for k in ("w0_over_h","wmax_over_h","w_inner_over_h") if k in row.index)
    assert np.isfinite(result.iloc[-1][key])
    assert row[key]==pytest.approx(result.iloc[-1][key],rel=.10,abs=1e-3)
