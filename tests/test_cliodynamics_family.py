"""Tests for the expanded Cliodynamics family:
  1. DYNAMO-X upgrades: TECH prerequisite trees, ADAPTIVE DT, SINGULARITY detection, LOGPLOT
  2. Full 5-sector World3 (1972) in native TRIAD-36 TF36 (`programs/world3_1972.dyn`)
  3. 20,000-Year Deep-Time Cliodynamics (`10000 BCE -> 10000 CE`) in BOTH DYNAMO-X & exact TF36
  4. OBB-729 Vector-CRT Scope 5 (`deep`) & Live Gallery integration
  5. Ab initio 2026 modern_clio CPU/GPU engines & 1973 vs. 2026 numerical agreement.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from modern_clio.compare import run_1973_vs_2026_comparison
from modern_clio.deep_history import run_deep_ensemble, run_deep_modern, run_galactic_disk_sim
from modern_clio.world3 import WORLD3_PRESETS, run_world3_ensemble, run_world3_modern
from ue1000.dynamox import DynamoXError, compile_dynamo, run_dynamo
from ue1000.gallery_server import GalleryController
from ue1000.machine import UE1000Machine
from ue1000.vector_crt import DEEP_SCENARIOS
from workloads.deep_cliodynamics import DeepHistoryParams, run_deep_cliodynamics_demo, run_deep_history_trajectory


def test_dynamox_tech_tree_adaptive_and_singularity():
    src = """
    * TECH TREE + ADAPTIVE + SINGULARITY UNIT TEST
    SPEC TSTART=0.0, LENGTH=100.0, DT=2.0, PRTPER=0.0, PLTPER=0.0, METHOD=EULER, ADAPTIVE=ON, DTMIN=0.1, DTMAX=5.0, ERRTOL=0.08, LOGPLOT=ON
    N X = 1.0
    TECH T1 = WHEN(X >= 2.0)
    TECH T2 = WHEN(X >= 5.0) REQUIRES T1
    R DX.KL = 0.25 * X.K * (1.0 + 2.0 * T2.K)
    L X.K = X.J + DT * DX.JK
    SINGULARITY X >= 1000.0
    PRINT X, T1, T2
    PLOT X=X
    """
    res = run_dynamo(src)
    tr = res.runs[0]
    assert tr.singularity_year is not None
    assert 0.0 < tr.singularity_year < 40.0
    assert "T1" in tr.tech_unlocks and "T2" in tr.tech_unlocks
    assert tr.tech_unlocks["T1"] < tr.tech_unlocks["T2"]
    assert "SINGULARITY DETECTED" in res.rendered_tables[0]
    assert "Tech Tree Unlocks" in res.rendered_tables[0]

    # Circular TECH prerequisite must be rejected
    bad = """
    N X = 1.0
    TECH A = WHEN(X >= 1.0) REQUIRES B
    TECH B = WHEN(X >= 1.0) REQUIRES A
    L X.K = X.J + DT * 0.1
    """
    with pytest.raises(DynamoXError, match="Circular TECH"):
        compile_dynamo(bad)


def test_world3_1972_dynamox_standard_vs_stabilized():
    src = Path("programs/world3_1972.dyn").read_text(encoding="utf-8")
    # Compile full deck (verifies long-loop JMP generation & 5-sector toposort)
    comp = compile_dynamo(src)
    assert len(comp.assembled.words) > 2000

    # Execute Standard Run + Stabilized World RERUN directly on UE-1000 TF36
    base_part = src.split("RERUN ", 1)[0]
    stab_part = "RERUN " + src.split("RERUN RUN 4: ", 1)[1]
    res = run_dynamo(base_part + "\n" + stab_part)
    std, stab = res.runs[0], res.runs[1]

    # Standard Run: classic resource-driven industrial collapse
    assert max(std.series["POP_B"]) > 7.5
    assert std.series["NRFR"][-1] < 0.08
    assert std.series["IOPC"][-1] < 15.0
    assert std.stability_trit == -1

    # Stabilized World: equilibrium population, high IOPC & life expectancy, abundant resources
    assert 3.5 <= stab.series["POP_B"][-1] <= 4.6
    assert stab.series["IOPC"][-1] > 350.0
    assert stab.series["NRFR"][-1] > 0.60
    assert stab.series["LE"][-1] > 70.0
    assert stab.stability_trit == 1


def test_deep_history_20k_tf36_engine_all_modes_and_regimes():
    m = UE1000Machine()
    rep = run_deep_cliodynamics_demo(m)
    assert rep.total_tf36_ops > 50_000
    assert rep.total_tbfp9_calls > 100

    by_lbl = {t.label: t for t in rep.trajectories}

    # All 3 unbounded mid-1970s tech modes generically hit ~2038 Technological Singularity!
    for lbl in ("1975 Unbounded (Hybrid Tech)", "1975 Unbounded (Implicit Only)", "1975 Unbounded (Explicit Tree)"):
        tr = by_lbl[lbl]
        assert tr.singularity_year is not None
        assert 2025.0 <= tr.singularity_year <= 2050.0, f"{lbl} hit {tr.singularity_year}"
        assert tr.verdict_trit == 0
        assert "T_AGI" in tr.tech_unlocks

    # Solar System reaches Kardashev ~2.0 Dyson Swarm at 10000 CE
    sol = by_lbl["Solar System Colonization"]
    assert sol.singularity_year is None
    assert sol.times[-1] == pytest.approx(10000.0, abs=1.0)
    assert sol.kardashev[-1] >= 2.0
    assert "T_SOLAR" in sol.tech_unlocks
    assert sol.verdict_trit == 1

    # Galactic reaches millions of star systems & K > 2.5 at 10000 CE
    gal = by_lbl["Galactic Colonization (0.08c)"]
    assert gal.singularity_year is None
    assert gal.times[-1] == pytest.approx(10000.0, abs=1.0)
    assert gal.stars[-1] > 1.0e6
    assert gal.frontier_ly[-1] > 500.0
    assert gal.kardashev[-1] >= 2.5
    assert len(gal.tech_unlocks) == 12
    assert gal.verdict_trit == 1

    # Bottleneck collapse stays trapped at -1
    col = by_lbl["Pre-Orbital Bottleneck"]
    assert col.singularity_year is None
    assert col.verdict_trit == -1


def test_deep_history_20k_dynamox_native_compile_and_singularity():
    src = Path("programs/deep_history_20k.dyn").read_text(encoding="utf-8")
    # Run base (Unbounded Hybrid) + Galactic RERUN on simulated UE-1000
    base_part = src.split("RERUN ", 1)[0]
    gal_part = "RERUN " + src.split("RERUN GALACTIC COLONIZATION", 1)[1]
    res = run_dynamo(base_part + "\n" + gal_part, max_steps=1_500_000)
    unb, gal = res.runs[0], res.runs[1]

    assert unb.singularity_year is not None
    assert 2020.0 <= unb.singularity_year <= 2055.0
    assert "T_AGI" in unb.tech_unlocks

    assert gal.singularity_year is None
    assert gal.times[-1] == pytest.approx(10000.0, abs=5.0)
    assert gal.series["STARS"][-1] > 1.0e6
    assert len(gal.tech_unlocks) == 12


def test_gallery_deep_time_vector_crt_scope():
    ctrl = GalleryController(user="BROOKS")
    frame = ctrl.render_crt("deep")
    assert frame.scope == "deep"
    assert frame.meta.get("singularity_year") is not None

    # Light-pen switch to Galactic regime (tag 305)
    st = ctrl.handle_lightpen("deep", 0.0, 0.0, pick_tag=305)
    assert st["crt"]["scope"] == "deep"
    assert st["crt"]["meta"]["regime"] == "galactic"
    assert st["crt"]["meta"]["final_stars"] > 1.0e6


def test_modern_clio_2026_world3_deep_ensemble_galaxy_and_compare():
    # World3 single + ensemble
    std = run_world3_modern(WORLD3_PRESETS["standard"], dt=1.0)
    stab = run_world3_modern(WORLD3_PRESETS["stabilized"], dt=1.0)
    assert std.peak_pop_b > 8.0 and std.nrfr[-1] < 0.05
    assert stab.nrfr[-1] > 0.65 and stab.le[-1] > 75.0

    w3_ens = run_world3_ensemble(n_worlds=256, dt=2.0)
    assert w3_ens.n_worlds == 256
    assert 0.0 < w3_ens.collapse_frac < 1.0

    # Deep-time RK4 across modes & regimes
    d_hyb = run_deep_modern(regime="unbounded_1975", tech_mode="hybrid")
    d_imp = run_deep_modern(regime="unbounded_1975", tech_mode="implicit")
    d_exp = run_deep_modern(regime="unbounded_1975", tech_mode="explicit")
    for r in (d_hyb, d_imp, d_exp):
        assert r.singularity_year is not None
        assert 2025.0 <= r.singularity_year <= 2050.0

    d_gal = run_deep_modern(regime="galactic", tech_mode="hybrid")
    assert d_gal.stars[-1] > 1.0e6 and d_gal.kardashev[-1] >= 2.5

    # Lockstep GPU/CPU Monte Carlo singularity ensemble
    ens = run_deep_ensemble(n_worlds=256, regime="unbounded_1975", tech_mode="hybrid")
    assert ens.singularity_frac > 0.95
    assert ens.median_singularity_year is not None
    assert 2020.0 <= ens.median_singularity_year <= 2060.0

    # 2D Milky Way galactic disk wave
    disk = run_galactic_disk_sim(grid_size=48, dt=20.0)
    assert disk.colonized_stars_est > 1.0e6
    assert disk.kardashev_est > 2.3
    assert 10000 in disk.snapshots

    # Direct 1973 TF36 vs. 2026 numerical comparison
    cmp = run_1973_vs_2026_comparison(ensemble_n=128)
    assert cmp.world3_rel_diff_pct < 3.0
    assert cmp.deep_tf36_sing_yr is not None and cmp.deep_2026_sing_yr is not None
    assert abs(cmp.deep_tf36_sing_yr - cmp.deep_2026_sing_yr) < 8.0
    assert abs(cmp.deep_tf36_galax_kard - cmp.deep_2026_galax_kard) < 0.05
