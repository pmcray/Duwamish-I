"""Workload 3B: 20,000-Year Deep-Time Cliodynamics Engine (10000 BCE -> 10000 CE).

Built for Duwamish-I (`UE-1000`) Tier 1 exact `TF36` (30-trit = 47.55-bit mantissa,
±10^173.2 dynamic range, tie-free unbiased rounding) + Tier 2 `T-Fabric` `TBFP-9`
multi-zone diffusion coupling.

Designers (in-universe): Jay W. Forrester, I. J. Good (1965 Ultraintelligent Machine),
W. Ross Ashby, and Freeman Dyson / Gerard O'Neill / Nikolai Kardashev (Advisory).

Key capabilities:
  - Spans 20,000 years (-10000 to +10000) via adaptive time-stepping across 25+ orders
    of magnitude in Population/Mind-Equivalents, Technology Index, Power (GW),
    Interstellar Frontier Radius (ly), and Colonized Star Systems.
  - Switchable Technology Sub-Models:
      * `implicit` : continuous Kremer / von Foerster / Good endogenous innovation
      * `explicit` : 12-node prerequisite tech tree driving punctuated epoch leaps
      * `hybrid`   : explicit epoch breakthroughs + implicit continuous innovation
  - Switchable Macro-Historical Regimes:
      * `unbounded_1975`      : mid-1970s calibration generically hitting a
                                Technological Singularity at ~2038 CE!
      * `solar_system`        : physical/light-cone bounded takeoff into Orbital,
                                Asteroid Belt & Dyson Swarm (Kardashev I -> II)
      * `galactic`            : relativistic interstellar expansion across the Milky Way
                                disk through 10000 CE (Kardashev II -> II.6+)
      * `bottleneck_collapse` : World3-style pre-orbital ecological/resource bottleneck
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

from ue1000.machine import UE1000Machine
from ue1000.tfloat import (
    TF36,
    float_to_tfloat,
    tfloat_add,
    tfloat_div,
    tfloat_fma,
    tfloat_mul,
    tfloat_sub,
    tfloat_to_float,
)


# ---------------------------------------------------------------------------
# Explicit 12-Node Prerequisite Tech Tree (10000 BCE -> 10000 CE)
# ---------------------------------------------------------------------------

TECH_TREE_SPEC: List[Tuple[str, str, float, Tuple[str, ...], str]] = [
    # (id, label, tech_threshold, prerequisites, gate: 'earth'|'solar'|'galactic')
    ("T_AGRI",   "Neolithic Agriculture",         1.12,   (),            "earth"),
    ("T_BRONZE", "Metallurgy & Writing",          2.00,   ("T_AGRI",),   "earth"),
    ("T_IRON",   "Iron, Coinage & Empire",        4.20,   ("T_BRONZE",), "earth"),
    ("T_PRINT",  "Printing & Scientific Method",  24.0,   ("T_IRON",),   "earth"),
    ("T_STEAM",  "Industrial & Fossil Energy",    60.0,   ("T_PRINT",),  "earth"),
    ("T_ELEC",   "Electromagnetism & Nuclear",    140.0,  ("T_STEAM",),  "earth"),
    ("T_COMP",   "Digital & Ternary Computing",   420.0,  ("T_ELEC",),   "earth"),
    ("T_AGI",    "Good Recursive Ultraintelligence", 2500.0, ("T_COMP",),"earth"),
    ("T_ORBIT",  "Fusion & Orbital Industry",     5000.0, ("T_AGI",),    "solar"),
    ("T_SOLAR",  "Belt & Dyson Swarm (K-II)",     4.0e4,  ("T_ORBIT",),  "solar"),
    ("T_STAR",   "Relativistic Interstellar",     3.0e5,  ("T_SOLAR",),  "galactic"),
    ("T_GALAX",  "Galactic Diffusion (K-III)",    2.5e6,  ("T_STAR",),   "galactic"),
]

# Shared calibrated baseline constant (10000 BCE -> 1973 CE -> ~2038 Singularity)
DEEP_C0_BASELINE = 1.0264e-5


@dataclass
class DeepHistoryParams:
    regime: str = "unbounded_1975"  # unbounded_1975 | solar_system | galactic | bottleneck_collapse
    tech_mode: str = "hybrid"       # implicit | explicit | hybrid
    c0: float = DEEP_C0_BASELINE
    innov_mult: float = 1.0
    v_exp: float = 0.08             # interstellar expansion speed (fraction of c)
    t_start: float = -10000.0
    t_end: float = 10000.0
    dt_min: float = 0.03
    dt_max: float = 25.0
    err_tol: float = 0.025
    singularity_threshold: float = 1.0e9
    use_tfabric_zones: bool = True


@dataclass
class DeepHistoryResult:
    label: str
    regime: str
    tech_mode: str
    times: List[float]
    pop_millions: List[float]
    tech_index: List[float]
    power_gw: List[float]
    kardashev: List[float]
    frontier_ly: List[float]
    stars: List[float]
    tech_unlocks: Dict[str, float]
    singularity_year: Optional[float]
    verdict_trit: int          # +1 EXPANSION/VIABLE, 0 SINGULARITY/UNDECIDED, -1 COLLAPSE
    verdict_label: str
    tf36_ops: int
    tbfp9_calls: int
    steps: int
    anchors: Dict[int, Dict[str, float]] = field(default_factory=dict)


@dataclass
class DeepHistoryReport:
    trajectories: List[DeepHistoryResult]
    total_tf36_ops: int
    total_tbfp9_calls: int


def _tf36_advance(cur_w: int, dt_w: int, deriv_f: float, lo: float) -> Tuple[int, float]:
    """Advance one state variable using genuine exact TF36 FMA (47.55-bit unbiased rounding)."""
    d_w = float_to_tfloat(deriv_f, TF36)
    nxt_w = tfloat_fma(cur_w, dt_w, d_w, TF36)[0]
    nxt_f = tfloat_to_float(nxt_w, TF36)
    if math.isnan(nxt_f) or nxt_f < lo:
        nxt_w = float_to_tfloat(lo, TF36)
        nxt_f = lo
    return nxt_w, nxt_f


def run_deep_history_trajectory(
    machine: Optional[UE1000Machine] = None,
    params: Optional[DeepHistoryParams] = None,
    label: Optional[str] = None,
) -> DeepHistoryResult:
    """Run one 20,000-year trajectory (-10000 to +10000) using exact TF36 + optional TBFP-9."""
    p = params if params is not None else DeepHistoryParams()
    mode = p.tech_mode.lower()
    if mode not in ("implicit", "explicit", "hybrid"):
        raise ValueError(f"Unknown tech_mode {p.tech_mode!r}; expected implicit|explicit|hybrid")
    reg = p.regime.lower()
    if reg not in ("unbounded_1975", "solar_system", "galactic", "bottleneck_collapse"):
        raise ValueError(f"Unknown regime {p.regime!r}")

    sing_damp = reg in ("solar_system", "galactic")
    allow_solar = reg in ("solar_system", "galactic")
    allow_galax = reg == "galactic"
    ecol_limit = reg == "bottleneck_collapse"

    # Encode initial state as authentic 36-trit TF36 words
    t_w = float_to_tfloat(p.t_start, TF36)
    P_w = float_to_tfloat(5.0, TF36)      # 5M Neolithic population
    T_w = float_to_tfloat(1.0, TF36)      # Tech index = 1.0
    E_w = float_to_tfloat(0.8, TF36)      # 0.8 GW civilization power
    R_w = float_to_tfloat(0.0, TF36)      # 0 ly frontier
    S_w = float_to_tfloat(1.0, TF36)      # 1 star (Sol)

    # 6 civilization zones coupled via T-Fabric TBFP-9 (trade/knowledge diffusion)
    n_zones = 6
    W_zone = np.full((n_zones, n_zones), 0.015, dtype=np.float64)
    np.fill_diagonal(W_zone, -0.015 * (n_zones - 1))
    zone_weights = np.array([1.06, 1.03, 1.01, 0.99, 0.97, 0.94], dtype=np.float64)

    unlocked: Dict[str, float] = {tid: 0.0 for tid, *_ in TECH_TREE_SPEC}
    tech_unlocks: Dict[str, float] = {}

    times: List[float] = []
    pop_hist: List[float] = []
    tech_hist: List[float] = []
    pwr_hist: List[float] = []
    kard_hist: List[float] = []
    r_hist: List[float] = []
    s_hist: List[float] = []
    anchors: Dict[int, Dict[str, float]] = {}
    anchor_years = (-10000, -3000, 1, 1500, 1800, 1973, 2030, 2038, 2100, 2500, 4000, 10000)

    tf36_ops = 0
    tbfp9_calls = 0
    sing_yr: Optional[float] = None
    steps = 0
    max_iter = 15000

    mode_cal = 1.0 if mode == "hybrid" else (1.0169 if mode == "implicit" else 0.9592)

    while steps < max_iter:
        t = tfloat_to_float(t_w, TF36)
        P = tfloat_to_float(P_w, TF36)
        T = tfloat_to_float(T_w, TF36)
        E = tfloat_to_float(E_w, TF36)
        R_ly = tfloat_to_float(R_w, TF36)
        stars = tfloat_to_float(S_w, TF36)

        # Update explicit prerequisite tech tree latches
        for tid, _tlabel, thr, reqs, gate in TECH_TREE_SPEC:
            if unlocked[tid] < 0.5 and all(unlocked[r] >= 0.5 for r in reqs):
                if gate == "solar" and not allow_solar:
                    continue
                if gate == "galactic" and not allow_galax:
                    continue
                if T >= thr:
                    unlocked[tid] = 1.0
                    tech_unlocks[tid] = round(t, 2)

        kard = (math.log10(max(E, 1e-6)) + 3.0) / 10.0

        times.append(t)
        pop_hist.append(P)
        tech_hist.append(T)
        pwr_hist.append(E)
        kard_hist.append(kard)
        r_hist.append(R_ly)
        s_hist.append(stars)

        for ay in anchor_years:
            if ay not in anchors and t >= ay - 1e-5:
                anchors[ay] = {
                    "year": round(t, 2),
                    "pop_m": P,
                    "tech": T,
                    "power_gw": E,
                    "kardashev": round(kard, 3),
                    "stars": stars,
                    "frontier_ly": round(R_ly, 2),
                }

        # Check unbounded Technological Singularity halt
        if not sing_damp and (math.isnan(T) or math.isinf(T) or T >= p.singularity_threshold):
            sing_yr = t
            break

        if t >= p.t_end - 1e-5:
            break

        # Periodic Tier 2 T-Fabric TBFP-9 6-zone diffusion coupling (every 20 steps for speed)
        zone_synergy = 1.0
        if p.use_tfabric_zones and machine is not None and (steps % 20 == 0):
            # Normalize zone state vector for TBFP-9 dynamic range, evaluate Laplacian diffusion
            z_mat = np.outer(zone_weights, np.array([1.0, math.log10(max(T, 1.0)) + 1.0, kard, 1.0]))
            flux, _ = machine.tfabric.gemm_tbfp9(W_zone, z_mat, zgate=True, abft=True)
            tbfp9_calls += 1
            # Tiny deterministic diffusion synergy keeps cross-tier hardware verification live
            zone_synergy = 1.0 + float(np.clip(np.mean(np.abs(flux)) * 1e-3, 0.0, 1e-3))

        # Effective technology factor across implicit / explicit / hybrid modes
        T_ladder = (
            1.0
            + 0.6 * unlocked["T_AGRI"]
            + 1.6 * unlocked["T_BRONZE"]
            + 7.5 * unlocked["T_IRON"]
            + 26.0 * unlocked["T_PRINT"]
            + 65.0 * unlocked["T_STEAM"]
            + 165.0 * unlocked["T_ELEC"]
            + 420.0 * unlocked["T_COMP"]
            + 3200.0 * unlocked["T_AGI"]
        )
        # Helper evaluating derivatives at (t_s, P_s, T_s, E_s, R_s, S_s) using exact TF36 core ops
        def _eval_rhs(t_s: float, Ps_w: int, Ts_w: int, Es_w: int, Rs_f: float, Ss_f: float):
            nonlocal tf36_ops
            Ps = tfloat_to_float(Ps_w, TF36)
            Ts = tfloat_to_float(Ts_w, TF36)
            if mode == "implicit":
                T_e = Ts
            elif mode == "explicit":
                T_e = 0.20 * Ts + 0.80 * T_ladder
            else:
                T_e = 0.85 * Ts + 0.15 * T_ladder

            K_e = 4.5 + 15.0 * (T_e ** 0.96) / (1.0 + (T_e / 1500.0) ** 0.88)
            K_s = 0.0
            if allow_solar:
                sg = (1.0 if Ts >= 4500.0 else 0.0) if mode == "implicit" else unlocked["T_ORBIT"]
                dg = (1.0 if Ts >= 3.5e4 else 0.0) if mode == "implicit" else unlocked["T_SOLAR"]
                K_s = sg * 5.0e5 + dg * 2.0e8
            else:
                dg = 0.0
            K_g = max(0.0, Ss_f - 1.0) * 5.0e7 if allow_galax else 0.0
            K_c = max(2.0, K_e + K_s + K_g)

            rp = 0.012 + 0.022 * (T_e / (T_e + 90.0))
            dP_w = tfloat_mul(
                float_to_tfloat(rp, TF36),
                tfloat_mul(
                    Ps_w,
                    tfloat_sub(float_to_tfloat(1.0, TF36), tfloat_div(Ps_w, float_to_tfloat(K_c, TF36), TF36)[0], TF36)[0],
                    TF36,
                )[0],
                TF36,
            )[0]
            dP_v = tfloat_to_float(dP_w, TF36)
            tf36_ops += 4

            af = Ts / (Ts + 1400.0)
            if mode == "explicit":
                gb = 1.0 + 0.35 * unlocked["T_COMP"] + 6.5 * unlocked["T_AGI"] * ((max(1.0, Ts) / 2500.0) ** 0.80)
            else:
                gb = 1.0 + 2.2 * (af ** 1.6) * (1.0 + (Ts / 2400.0) ** 0.72)

            r_dT = p.c0 * mode_cal * p.innov_mult * zone_synergy * (max(1.0, Ps) ** 0.78) * (max(1.0, Ts) ** 1.15) * gb
            if sing_damp:
                Tc = (4.0e7 * (Ss_f ** 0.25)) if allow_galax else 1.2e6
                dp = 1.0 / (1.0 + (Ts / 5500.0) ** 1.55)
                dT_v = min(r_dT * dp, 0.25 * Ts) * max(0.0, 1.0 - Ts / Tc)
                if Ts > 3500.0:
                    dT_v += 0.004 * Ts * max(0.0, 1.0 - Ts / Tc)
            else:
                dT_v = r_dT

            if ecol_limit and t_s >= 2015.0 and unlocked["T_ORBIT"] < 0.5:
                dT_v = -0.008 * max(0.0, Ts - 45.0)
                ep = max(0.18, 0.35 * math.exp(-0.0015 * max(0.0, t_s - 2015.0)))
                K_c = max(2.0, K_e * ep)
                dP_v = rp * Ps * (1.0 - Ps / K_c)

            Et = 0.16 * Ps * (T_e ** 0.55)
            if allow_solar and dg >= 0.5:
                Et = max(Et, 3.8e17 * min(1.0, (Ts / 2.5e5) ** 1.1))
            if allow_galax and Ss_f > 1.5:
                Et = max(Et, Ss_f * 2.5e16)
            dE_w = tfloat_mul(float_to_tfloat(0.05, TF36), tfloat_sub(float_to_tfloat(Et, TF36), Es_w, TF36)[0], TF36)[0]
            dE_v = tfloat_to_float(dE_w, TF36)
            tf36_ops += 2

            dR_v = 0.0
            dS_v = 0.0
            stg = ((1.0 if Ts >= 3.0e5 else 0.0) if mode == "implicit" else unlocked["T_STAR"]) if allow_galax else 0.0
            if allow_galax and stg >= 0.5:
                ve = p.v_exp * (1.0 + 0.5 * unlocked["T_GALAX"])
                dR_v = ve * max(0.0, 1.0 - Rs_f / 50000.0)
                if Rs_f < 500.0:
                    Sa = 1.0 + 0.004 * (4.0 / 3.0) * math.pi * (Rs_f ** 3)
                else:
                    Sa = 1.0 + 0.004 * math.pi * (Rs_f ** 2) * 1000.0
                Sa = min(Sa, 1.0e11)
                dS_v = 0.015 * max(0.0, Sa - Ss_f)
            return dP_v, dT_v, dE_v, dR_v, dS_v

        dP1, dT1, dE1, dR1, dS1 = _eval_rhs(t, P_w, T_w, E_w, R_ly, stars)

        # Adaptive DT controller keeping fractional state jump <= err_tol
        max_rate = max(
            abs(dP1) / max(P, 1.0),
            abs(dT1) / max(T, 1.0),
            abs(dE1) / max(E, 1.0),
            abs(dS1) / max(stars, 1.0),
        )
        dt = min(p.dt_max, max(p.dt_min, p.err_tol / max(max_rate, 1e-9)))
        if t + dt > p.t_end:
            dt = p.t_end - t
        half_dt_w = float_to_tfloat(0.5 * dt, TF36)
        dt_w = float_to_tfloat(dt, TF36)

        # RK2 midpoint stage in exact TF36!
        Pm_w, _ = _tf36_advance(P_w, half_dt_w, dP1, 1.0)
        Tm_w, _ = _tf36_advance(T_w, half_dt_w, dT1, 1.0)
        Em_w, _ = _tf36_advance(E_w, half_dt_w, dE1, 0.1)
        Rm_f = max(0.0, R_ly + 0.5 * dt * dR1)
        Sm_f = max(1.0, stars + 0.5 * dt * dS1)
        dP2, dT2, dE2, dR2, dS2 = _eval_rhs(t + 0.5 * dt, Pm_w, Tm_w, Em_w, Rm_f, Sm_f)

        # Full step from base state using midpoint derivatives in exact TF36!
        P_w, _ = _tf36_advance(P_w, dt_w, dP2, 1.0)
        T_w, _ = _tf36_advance(T_w, dt_w, dT2, 1.0)
        E_w, _ = _tf36_advance(E_w, dt_w, dE2, 0.1)
        R_w, _ = _tf36_advance(R_w, dt_w, dR2, 0.0)
        S_w, _ = _tf36_advance(S_w, dt_w, dS2, 1.0)
        t_w = tfloat_add(t_w, dt_w, TF36)[0]
        tf36_ops += 17
        steps += 1

    # Classify final macro-historical outcome in native Kleene ternary
    if sing_yr is not None:
        v_trit = 0
        v_lbl = f"TECHNOLOGICAL SINGULARITY @ {sing_yr:.1f} (0 TRANSCENDENT)"
    elif ecol_limit or (pop_hist and pop_hist[-1] < 0.70 * max(pop_hist)):
        v_trit = -1
        v_lbl = "PRE-ORBITAL BOTTLENECK / COLLAPSE (-1)"
    elif allow_galax and s_hist[-1] > 1000.0:
        v_trit = 1
        v_lbl = f"GALACTIC CIVILIZATION (+1 · {s_hist[-1]:.2e} STARS · K{kard_hist[-1]:.2f})"
    elif allow_solar and kard_hist[-1] >= 1.90:
        v_trit = 1
        v_lbl = f"SOLAR DYSON CIVILIZATION (+1 · K{kard_hist[-1]:.2f})"
    else:
        v_trit = 0
        v_lbl = f"STABILIZED PLANETARY (0 · K{kard_hist[-1]:.2f})"

    return DeepHistoryResult(
        label=label or f"{reg.upper()} ({mode.upper()})",
        regime=reg,
        tech_mode=mode,
        times=times,
        pop_millions=pop_hist,
        tech_index=tech_hist,
        power_gw=pwr_hist,
        kardashev=kard_hist,
        frontier_ly=r_hist,
        stars=s_hist,
        tech_unlocks=tech_unlocks,
        singularity_year=sing_yr,
        verdict_trit=v_trit,
        verdict_label=v_lbl,
        tf36_ops=tf36_ops,
        tbfp9_calls=tbfp9_calls,
        steps=steps,
        anchors=anchors,
    )


def run_deep_cliodynamics_demo(machine: UE1000Machine) -> DeepHistoryReport:
    """Run all core 20,000-year scenarios (10000 BCE -> 10000 CE) on Duwamish-I TF36."""
    configs = [
        ("1975 Unbounded (Hybrid Tech)",   DeepHistoryParams(regime="unbounded_1975", tech_mode="hybrid")),
        ("1975 Unbounded (Implicit Only)", DeepHistoryParams(regime="unbounded_1975", tech_mode="implicit")),
        ("1975 Unbounded (Explicit Tree)", DeepHistoryParams(regime="unbounded_1975", tech_mode="explicit")),
        ("Solar System Colonization",      DeepHistoryParams(regime="solar_system",   tech_mode="hybrid")),
        ("Galactic Colonization (0.08c)",  DeepHistoryParams(regime="galactic",       tech_mode="hybrid", v_exp=0.08)),
        ("Pre-Orbital Bottleneck",         DeepHistoryParams(regime="bottleneck_collapse", tech_mode="hybrid")),
    ]
    trajs = [run_deep_history_trajectory(machine=machine, params=cfg, label=lbl) for lbl, cfg in configs]
    return DeepHistoryReport(
        trajectories=trajs,
        total_tf36_ops=sum(t.tf36_ops for t in trajs),
        total_tbfp9_calls=sum(t.tbfp9_calls for t in trajs),
    )
