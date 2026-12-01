"""Side-by-Side Comparison: 1973 Duwamish-I (UE-1000 TF36) vs. 2026 Modern (float64/GPU)."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from .deep_history import run_deep_ensemble, run_deep_modern, run_galactic_disk_sim
from .world3 import WORLD3_PRESETS, run_world3_ensemble, run_world3_modern


@dataclass
class ComparisonSummary:
    world3_tf36_ms: float
    world3_2026_ms: float
    world3_peak_pop_tf36: float
    world3_peak_pop_2026: float
    world3_rel_diff_pct: float
    deep_tf36_sing_yr: Optional[float]
    deep_2026_sing_yr: Optional[float]
    deep_tf36_galax_kard: float
    deep_2026_galax_kard: float
    ensemble_n: int
    ensemble_device: str
    ensemble_median_sing_yr: Optional[float]
    ensemble_ms: float


def run_1973_vs_2026_comparison(ensemble_n: int = 1024, prefer_gpu: bool = True) -> ComparisonSummary:
    """Compare 1973 UE-1000 TF36 engines against 2026 vectorized float64/GPU implementations."""
    from ue1000.dynamox import run_dynamo
    from ue1000.machine import UE1000Machine
    from workloads.deep_cliodynamics import DeepHistoryParams, run_deep_history_trajectory

    # 1. World3 Standard Run: 1973 DYNAMO-X (native TRIAD-36 TF36) vs 2026 NumPy float64
    w3_src = Path("programs/world3_1972.dyn").read_text(encoding="utf-8")
    # Extract only the Standard Run (before first RERUN) for crisp 1:1 timing comparison
    w3_base = w3_src.split("RERUN ", 1)[0]
    t0 = time.perf_counter()
    dyn_w3 = run_dynamo(w3_base)
    w3_tf36_ms = (time.perf_counter() - t0) * 1000.0
    tf36_pop = dyn_w3.runs[0].series["POP_B"]
    peak_tf36 = float(max(tf36_pop))

    mod_w3 = run_world3_modern(WORLD3_PRESETS["standard"], dt=2.0, dtype="float64")
    peak_2026 = mod_w3.peak_pop_b
    rel_diff = abs(peak_tf36 - peak_2026) / max(peak_2026, 1e-6) * 100.0

    # 2. 20,000-Year Deep-Time: 1973 exact TF36 vs 2026 adaptive RK4 float64
    machine = UE1000Machine()
    tf_sing = run_deep_history_trajectory(
        machine, DeepHistoryParams(regime="unbounded_1975", tech_mode="hybrid", use_tfabric_zones=False)
    )
    tf_gal = run_deep_history_trajectory(
        machine, DeepHistoryParams(regime="galactic", tech_mode="hybrid", use_tfabric_zones=False)
    )
    m_sing = run_deep_modern(regime="unbounded_1975", tech_mode="hybrid", method="rk4")
    m_gal = run_deep_modern(regime="galactic", tech_mode="hybrid", method="rk4")

    # 3. 2026 Batched GPU/CPU Monte Carlo Ensemble
    ens = run_deep_ensemble(n_worlds=ensemble_n, regime="unbounded_1975", tech_mode="hybrid", prefer_gpu=prefer_gpu)

    return ComparisonSummary(
        world3_tf36_ms=w3_tf36_ms,
        world3_2026_ms=mod_w3.wall_ms,
        world3_peak_pop_tf36=peak_tf36,
        world3_peak_pop_2026=peak_2026,
        world3_rel_diff_pct=rel_diff,
        deep_tf36_sing_yr=tf_sing.singularity_year,
        deep_2026_sing_yr=m_sing.singularity_year,
        deep_tf36_galax_kard=tf_gal.kardashev[-1],
        deep_2026_galax_kard=float(m_gal.kardashev[-1]),
        ensemble_n=ens.n_worlds,
        ensemble_device=f"{ens.backend}:{ens.device}",
        ensemble_median_sing_yr=ens.median_singularity_year,
        ensemble_ms=ens.wall_ms,
    )


def format_comparison_report(summary: ComparisonSummary) -> str:
    lines = [
        "=== 1973 Duwamish-I (UE-1000 TF36) vs. 2026 Modern (float64 / PyTorch GPU) ===",
        f"  World3 (1972) Standard Run Peak Pop :",
        f"    1973 DYNAMO-X (TRIAD-36 TF36)     : {summary.world3_peak_pop_tf36:.3f} B  ({summary.world3_tf36_ms:,.1f} ms emulated)",
        f"    2026 Vectorized NumPy (float64)   : {summary.world3_peak_pop_2026:.3f} B  ({summary.world3_2026_ms:,.2f} ms)  |  Δ = {summary.world3_rel_diff_pct:.2f}%",
        f"  Deep-Time 20k (-10000 -> +10000)    :",
        f"    1973 Exact TF36 Singularity Year  : {summary.deep_tf36_sing_yr:.2f} CE" if summary.deep_tf36_sing_yr else "    1973 Exact TF36 Singularity Year  : None",
        f"    2026 IEEE-754 Singularity Year    : {summary.deep_2026_sing_yr:.2f} CE" if summary.deep_2026_sing_yr else "    2026 IEEE-754 Singularity Year    : None",
        f"    Galactic Kardashev @ 10000 CE     : TF36 = K{summary.deep_tf36_galax_kard:.3f}  |  2026 RK4 = K{summary.deep_2026_galax_kard:.3f}",
        f"  2026 Monte Carlo Singularity Sweep  :",
        f"    Batch: {summary.ensemble_n:,} worlds on {summary.ensemble_device} in {summary.ensemble_ms:.1f} ms",
        f"    Median Singularity Year           : {summary.ensemble_median_sing_yr:.2f} CE" if summary.ensemble_median_sing_yr else "    Median Singularity Year           : None",
    ]
    return "\n".join(lines)
