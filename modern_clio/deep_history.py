"""Ab Initio 2026 High-Performance Deep-Time Cliodynamics (10000 BCE -> 10000 CE).

Three modern computational engines designed for local CPU/GPU & Google Colab:
  1. `run_deep_modern(...)`: High-precision adaptive RK4 (`float64`) single trajectory
     supporting all 3 tech modes (`implicit`, `explicit`, `hybrid`) and all 4 macro
     regimes (`unbounded_1975` -> ~2038 Singularity, `solar_system`, `galactic`,
     `bottleneck_collapse`).
  2. `run_deep_ensemble(...)`: Lockstep multi-resolution epoch grid running
     `B = 1,000 .. 100,000+` perturbed worlds simultaneously on PyTorch CUDA/MPS/CPU
     (with NumPy SIMD fallback) to map the empirical distribution of Technological
     Singularity years (~2038) and Solar/Galactic colonization survival probabilities!
  3. `run_galactic_disk_sim(...)`: 2D Milky Way disk colonization wave simulator
     (64x64 to 256x256 grid with exponential stellar density + logarithmic spiral arms
     via PyTorch `conv2d` / NumPy convolution) from 2100 CE to 10000 CE!
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

from . import HAS_TORCH, select_backend

if HAS_TORCH:
    import torch  # type: ignore
    import torch.nn.functional as F  # type: ignore


DEEP_C0_BASELINE = 1.0264e-5

TECH_TREE_NODES: List[Tuple[str, float, Tuple[str, ...], str]] = [
    ("T_AGRI",   1.12,   (),            "earth"),
    ("T_BRONZE", 2.00,   ("T_AGRI",),   "earth"),
    ("T_IRON",   4.20,   ("T_BRONZE",), "earth"),
    ("T_PRINT",  24.0,   ("T_IRON",),   "earth"),
    ("T_STEAM",  60.0,   ("T_PRINT",),  "earth"),
    ("T_ELEC",   140.0,  ("T_STEAM",),  "earth"),
    ("T_COMP",   420.0,  ("T_ELEC",),   "earth"),
    ("T_AGI",    2500.0, ("T_COMP",),   "earth"),
    ("T_ORBIT",  5000.0, ("T_AGI",),    "solar"),
    ("T_SOLAR",  4.0e4,  ("T_ORBIT",),  "solar"),
    ("T_STAR",   3.0e5,  ("T_SOLAR",),  "galactic"),
    ("T_GALAX",  2.5e6,  ("T_STAR",),   "galactic"),
]


@dataclass
class DeepModernResult:
    regime: str
    tech_mode: str
    times: np.ndarray
    pop_m: np.ndarray
    tech: np.ndarray
    power_gw: np.ndarray
    kardashev: np.ndarray
    frontier_ly: np.ndarray
    stars: np.ndarray
    tech_unlocks: Dict[str, float]
    singularity_year: Optional[float]
    wall_ms: float
    steps: int


@dataclass
class DeepEnsembleResult:
    n_worlds: int
    regime: str
    tech_mode: str
    backend: str
    device: str
    wall_ms: float
    trajectories_per_sec: float
    singularity_years: np.ndarray       # NaN if did not hit singularity
    singularity_frac: float
    median_singularity_year: Optional[float]
    p10_singularity_year: Optional[float]
    p90_singularity_year: Optional[float]
    final_kardashev: np.ndarray
    final_stars: np.ndarray
    final_frontier_ly: np.ndarray


@dataclass
class GalacticDiskResult:
    grid_size: int
    disk_span_ly: float
    t_start: float
    t_end: float
    v_exp_c: float
    backend: str
    device: str
    wall_ms: float
    colonized_fraction: float
    colonized_stars_est: float
    kardashev_est: float
    snapshots: Dict[int, np.ndarray] = field(default_factory=dict)


def _deep_rhs_scalar(
    t: float,
    y: Tuple[float, float, float, float, float],
    unlocked: Dict[str, float],
    regime: str,
    tech_mode: str,
    c0: float,
    innov_mult: float,
    v_exp: float,
) -> Tuple[float, float, float, float, float]:
    P, T, E, R_ly, stars = y
    P = max(1.0, P)
    T = max(1.0, T)
    E = max(0.1, E)
    R_ly = max(0.0, R_ly)
    stars = max(1.0, stars)

    sing_damp = regime in ("solar_system", "galactic")
    allow_solar = regime in ("solar_system", "galactic")
    allow_galax = regime == "galactic"
    ecol_limit = regime == "bottleneck_collapse"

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
    if tech_mode == "implicit":
        T_eff = T
    elif tech_mode == "explicit":
        T_eff = 0.20 * T + 0.80 * T_ladder
    else:
        T_eff = 0.85 * T + 0.15 * T_ladder

    K_earth = 4.5 + 15.0 * (T_eff ** 0.96) / (1.0 + (T_eff / 1500.0) ** 0.88)
    K_solar = 0.0
    if allow_solar:
        sol_g = (1.0 if T >= 4500.0 else 0.0) if tech_mode == "implicit" else unlocked["T_ORBIT"]
        dys_g = (1.0 if T >= 3.5e4 else 0.0) if tech_mode == "implicit" else unlocked["T_SOLAR"]
        K_solar = sol_g * 5.0e5 + dys_g * 2.0e8
    K_galax = max(0.0, stars - 1.0) * 5.0e7 if allow_galax else 0.0
    K_cap = max(2.0, K_earth + K_solar + K_galax)

    r_pop = 0.012 + 0.022 * (T_eff / (T_eff + 90.0))
    dP = r_pop * P * (1.0 - P / K_cap)

    mode_cal = 1.0 if tech_mode == "hybrid" else (1.0169 if tech_mode == "implicit" else 0.9590)
    ai_frac = T / (T + 1400.0)
    if tech_mode == "explicit":
        good_boost = 1.0 + 0.35 * unlocked["T_COMP"] + 6.5 * unlocked["T_AGI"] * ((T / 2500.0) ** 0.80)
    else:
        good_boost = 1.0 + 2.2 * (ai_frac ** 1.6) * (1.0 + (T / 2400.0) ** 0.72)

    raw_dT = c0 * mode_cal * innov_mult * (P ** 0.78) * (T ** 1.15) * good_boost
    if sing_damp:
        T_ceil = (4.0e7 * (stars ** 0.25)) if allow_galax else 1.2e6
        damp = 1.0 / (1.0 + (T / 5500.0) ** 1.55)
        dT = min(raw_dT * damp, 0.25 * T) * max(0.0, 1.0 - T / T_ceil)
        if T > 3500.0:
            dT += 0.004 * T * max(0.0, 1.0 - T / T_ceil)
    else:
        dT = raw_dT

    if ecol_limit and t >= 2015.0 and unlocked["T_ORBIT"] < 0.5:
        dT = -0.008 * max(0.0, T - 45.0)
        ecol_pen = max(0.18, 0.35 * math.exp(-0.0015 * max(0.0, t - 2015.0)))
        K_cap = max(2.0, K_earth * ecol_pen)
        dP = r_pop * P * (1.0 - P / K_cap)

    E_target = 0.16 * P * (T_eff ** 0.55)
    if allow_solar:
        dys_g = (1.0 if T >= 3.5e4 else 0.0) if tech_mode == "implicit" else unlocked["T_SOLAR"]
        if dys_g >= 0.5:
            E_target = max(E_target, 3.8e17 * min(1.0, (T / 2.5e5) ** 1.1))
    if allow_galax and stars > 1.5:
        E_target = max(E_target, stars * 2.5e16)
    dE = 0.05 * (E_target - E)

    dR = 0.0
    dS = 0.0
    star_gate = ((1.0 if T >= 3.0e5 else 0.0) if tech_mode == "implicit" else unlocked["T_STAR"]) if allow_galax else 0.0
    if allow_galax and star_gate >= 0.5:
        v_eff = v_exp * (1.0 + 0.5 * unlocked["T_GALAX"])
        dR = v_eff * max(0.0, 1.0 - R_ly / 50000.0)
        if R_ly < 500.0:
            S_avail = 1.0 + 0.004 * (4.0 / 3.0) * math.pi * (R_ly ** 3)
        else:
            S_avail = 1.0 + 0.004 * math.pi * (R_ly ** 2) * 1000.0
        S_avail = min(S_avail, 1.0e11)
        dS = 0.015 * max(0.0, S_avail - stars)

    return dP, dT, dE, dR, dS


def run_deep_modern(
    regime: str = "unbounded_1975",
    tech_mode: str = "hybrid",
    c0: float = DEEP_C0_BASELINE,
    innov_mult: float = 1.0,
    v_exp: float = 0.08,
    err_tol: float = 0.015,
    dt_min: float = 0.01,
    dt_max: float = 25.0,
    method: str = "rk4",
) -> DeepModernResult:
    """High-precision 2026 adaptive RK4 (or Euler) trajectory from 10000 BCE to 10000 CE."""
    t0 = time.perf_counter()
    allow_solar = regime in ("solar_system", "galactic")
    allow_galax = regime == "galactic"
    sing_damp = regime in ("solar_system", "galactic")

    t = -10000.0
    y = (5.0, 1.0, 0.8, 0.0, 1.0)
    unlocked = {tid: 0.0 for tid, *_ in TECH_TREE_NODES}
    unlocks: Dict[str, float] = {}

    ts: List[float] = []
    ps: List[float] = []
    techs: List[float] = []
    pwrs: List[float] = []
    kards: List[float] = []
    rs: List[float] = []
    ss: List[float] = []
    sing_yr: Optional[float] = None
    steps = 0

    while steps < 50000:
        P, T, E, R_ly, stars = y
        for tid, thr, reqs, gate in TECH_TREE_NODES:
            if unlocked[tid] < 0.5 and all(unlocked[r] >= 0.5 for r in reqs):
                if gate == "solar" and not allow_solar:
                    continue
                if gate == "galactic" and not allow_galax:
                    continue
                if T >= thr:
                    unlocked[tid] = 1.0
                    unlocks[tid] = round(t, 2)

        kard = (math.log10(max(E, 1e-6)) + 3.0) / 10.0
        ts.append(t)
        ps.append(P)
        techs.append(T)
        pwrs.append(E)
        kards.append(kard)
        rs.append(R_ly)
        ss.append(stars)

        if not sing_damp and (math.isnan(T) or math.isinf(T) or T >= 1.0e9):
            sing_yr = t
            break
        if t >= 10000.0 - 1e-6:
            break

        k1 = _deep_rhs_scalar(t, y, unlocked, regime, tech_mode, c0, innov_mult, v_exp)
        max_rate = max(
            abs(k1[0]) / max(P, 1.0),
            abs(k1[1]) / max(T, 1.0),
            abs(k1[2]) / max(E, 1.0),
            abs(k1[4]) / max(stars, 1.0),
        )
        dt = min(dt_max, max(dt_min, err_tol / max(max_rate, 1e-9)))
        if t + dt > 10000.0:
            dt = 10000.0 - t

        if method == "rk4":
            y2 = tuple(max(lo, yi + 0.5 * dt * ki) for yi, ki, lo in zip(y, k1, (1.0, 1.0, 0.1, 0.0, 1.0)))
            k2 = _deep_rhs_scalar(t + 0.5 * dt, y2, unlocked, regime, tech_mode, c0, innov_mult, v_exp)
            y3 = tuple(max(lo, yi + 0.5 * dt * ki) for yi, ki, lo in zip(y, k2, (1.0, 1.0, 0.1, 0.0, 1.0)))
            k3 = _deep_rhs_scalar(t + 0.5 * dt, y3, unlocked, regime, tech_mode, c0, innov_mult, v_exp)
            y4 = tuple(max(lo, yi + dt * ki) for yi, ki, lo in zip(y, k3, (1.0, 1.0, 0.1, 0.0, 1.0)))
            k4 = _deep_rhs_scalar(t + dt, y4, unlocked, regime, tech_mode, c0, innov_mult, v_exp)
            y = tuple(
                max(lo, yi + (dt / 6.0) * (a + 2.0 * b + 2.0 * c + d))
                for yi, a, b, c, d, lo in zip(y, k1, k2, k3, k4, (1.0, 1.0, 0.1, 0.0, 1.0))
            )
        else:
            y = tuple(max(lo, yi + dt * ki) for yi, ki, lo in zip(y, k1, (1.0, 1.0, 0.1, 0.0, 1.0)))
        t += dt
        steps += 1

    return DeepModernResult(
        regime=regime,
        tech_mode=tech_mode,
        times=np.asarray(ts, dtype=np.float64),
        pop_m=np.asarray(ps, dtype=np.float64),
        tech=np.asarray(techs, dtype=np.float64),
        power_gw=np.asarray(pwrs, dtype=np.float64),
        kardashev=np.asarray(kards, dtype=np.float64),
        frontier_ly=np.asarray(rs, dtype=np.float64),
        stars=np.asarray(ss, dtype=np.float64),
        tech_unlocks=unlocks,
        singularity_year=sing_yr,
        wall_ms=(time.perf_counter() - t0) * 1000.0,
        steps=steps,
    )


def _build_epoch_dt_schedule() -> np.ndarray:
    """Lockstep multi-resolution time grid (-10000 -> +10000) for zero-divergence GPU warps."""
    segs = [
        (-10000.0, 1500.0, 20.0),   # 575 steps (Neolithic -> Renaissance)
        (1500.0,   1940.0, 2.0),    # 220 steps (Scientific/Industrial)
        (1940.0,   2120.0, 0.25),   # 720 steps (Computing -> ~2038 Singularity -> Orbital)
        (2120.0,   3000.0, 4.0),    # 220 steps (Solar System / Dyson / Early Interstellar)
        (3000.0,   10000.0, 20.0),  # 350 steps (Galactic Diffusion)
    ]
    dts: List[float] = []
    for a, b, step in segs:
        n = int(round((b - a) / step))
        dts.extend([step] * n)
    return np.asarray(dts, dtype=np.float64)


def run_deep_ensemble(
    n_worlds: int = 2048,
    regime: str = "unbounded_1975",
    tech_mode: str = "hybrid",
    innov_sigma: float = 0.012,
    seed: int = 1973,
    prefer_gpu: bool = True,
) -> DeepEnsembleResult:
    """Run B=n_worlds lockstep 20,000-year trajectories simultaneously on PyTorch GPU/CPU or NumPy!"""
    backend, device = select_backend(prefer_gpu=prefer_gpu)
    use_torch = backend == "torch"
    rng = np.random.default_rng(seed)

    # Perturb mid-1970s calibration uncertainty across n_worlds
    innov_np = np.exp(rng.normal(0.0, innov_sigma, size=n_worlds))
    v_exp_np = np.clip(rng.normal(0.08, 0.025, size=n_worlds), 0.01, 0.25)
    dts = _build_epoch_dt_schedule()

    sing_damp = regime in ("solar_system", "galactic")
    allow_solar = regime in ("solar_system", "galactic")
    allow_galax = regime == "galactic"
    ecol_limit = regime == "bottleneck_collapse"
    # Adjust slightly for finer lockstep RK2 accuracy so median hits ~2038 cleanly
    mode_cal = 1.0 if tech_mode == "hybrid" else (1.0169 if tech_mode == "implicit" else 0.9590)

    t0 = time.perf_counter()
    if use_torch:
        dev = torch.device(device)
        dt_t = torch.float64  # float64 preserves wide 25-order-of-magnitude dynamic range on GPU/CPU
        def mk(a): return torch.as_tensor(a, dtype=dt_t, device=dev)
        def full(v): return torch.full((n_worlds,), float(v), dtype=dt_t, device=dev)
        maximum, minimum, where, clamp = torch.maximum, torch.minimum, torch.where, torch.clamp
    else:
        def mk(a): return np.asarray(a, dtype=np.float64)
        def full(v): return np.full((n_worlds,), float(v), dtype=np.float64)
        maximum, minimum, where, clamp = np.maximum, np.minimum, np.where, np.clip

    innov = mk(innov_np)
    v_exp = mk(v_exp_np)
    P = full(5.0)
    T = full(1.0)
    E = full(0.8)
    R_ly = full(0.0)
    stars = full(1.0)
    sing_yr = full(float("nan"))
    hit_sing = (P < 0.0)  # all False mask

    # 12 latching tech masks (shape: B each)
    u = {tid: full(0.0) for tid, *_ in TECH_TREE_NODES}
    zero = full(0.0)
    one = full(1.0)

    def _rhs(t_now: float, Pv, Tv, Ev, Rv, Sv):
        T_lad = (
            1.0 + 0.6 * u["T_AGRI"] + 1.6 * u["T_BRONZE"] + 7.5 * u["T_IRON"]
            + 26.0 * u["T_PRINT"] + 65.0 * u["T_STEAM"] + 165.0 * u["T_ELEC"]
            + 420.0 * u["T_COMP"] + 3200.0 * u["T_AGI"]
        )
        if tech_mode == "implicit":
            T_eff = Tv
        elif tech_mode == "explicit":
            T_eff = 0.20 * Tv + 0.80 * T_lad
        else:
            T_eff = 0.85 * Tv + 0.15 * T_lad

        K_earth = 4.5 + 15.0 * (T_eff ** 0.96) / (1.0 + (T_eff / 1500.0) ** 0.88)
        if allow_solar:
            sol_g = where(Tv >= 4500.0, one, zero) if tech_mode == "implicit" else u["T_ORBIT"]
            dys_g = where(Tv >= 3.5e4, one, zero) if tech_mode == "implicit" else u["T_SOLAR"]
            K_solar = sol_g * 5.0e5 + dys_g * 2.0e8
        else:
            dys_g = zero
            K_solar = zero
        K_galax = maximum(Sv - 1.0, zero) * 5.0e7 if allow_galax else zero
        K_cap = maximum(K_earth + K_solar + K_galax, full(2.0))

        r_pop = 0.012 + 0.022 * (T_eff / (T_eff + 90.0))
        dP = r_pop * Pv * (1.0 - Pv / K_cap)

        ai_frac = Tv / (Tv + 1400.0)
        if tech_mode == "explicit":
            gb = 1.0 + 0.35 * u["T_COMP"] + 6.5 * u["T_AGI"] * ((Tv / 2500.0) ** 0.80)
        else:
            gb = 1.0 + 2.2 * (ai_frac ** 1.6) * (1.0 + (Tv / 2400.0) ** 0.72)

        raw_dT = (DEEP_C0_BASELINE * mode_cal) * innov * (Pv ** 0.78) * (Tv ** 1.15) * gb
        if sing_damp:
            T_ceil = (4.0e7 * (Sv ** 0.25)) if allow_galax else full(1.2e6)
            damp = 1.0 / (1.0 + (Tv / 5500.0) ** 1.55)
            dT = minimum(raw_dT * damp, 0.25 * Tv) * maximum(1.0 - Tv / T_ceil, zero)
            dT = dT + where(Tv > 3500.0, 0.004 * Tv * maximum(1.0 - Tv / T_ceil, zero), zero)
        else:
            dT = raw_dT

        if ecol_limit and t_now >= 2015.0:
            pen = max(0.18, 0.35 * math.exp(-0.0015 * max(0.0, t_now - 2015.0)))
            dT = where(u["T_ORBIT"] < 0.5, -0.008 * maximum(Tv - 45.0, zero), dT)
            K_cap_e = maximum(K_earth * pen, full(2.0))
            dP = where(u["T_ORBIT"] < 0.5, r_pop * Pv * (1.0 - Pv / K_cap_e), dP)

        E_tgt = 0.16 * Pv * (T_eff ** 0.55)
        if allow_solar:
            E_dys = dys_g * 3.8e17 * minimum((Tv / 2.5e5) ** 1.1, one)
            E_tgt = maximum(E_tgt, E_dys)
        if allow_galax:
            E_tgt = maximum(E_tgt, where(Sv > 1.5, Sv * 2.5e16, zero))
        dE = 0.05 * (E_tgt - Ev)

        if allow_galax:
            st_g = where(Tv >= 3.0e5, one, zero) if tech_mode == "implicit" else u["T_STAR"]
            v_eff = v_exp * (1.0 + 0.5 * u["T_GALAX"])
            dR = st_g * v_eff * maximum(1.0 - Rv / 50000.0, zero)
            s_sph = 1.0 + 0.016755 * (Rv ** 3)
            s_dsk = 1.0 + 12.56637 * (Rv ** 2)
            s_av = minimum(where(Rv >= 500.0, s_dsk, s_sph), full(1.0e11))
            dS = st_g * 0.015 * maximum(s_av - Sv, zero)
        else:
            dR = zero
            dS = zero
        return dP, dT, dE, dR, dS

    ctx = torch.no_grad() if use_torch else None
    if ctx is not None:
        ctx.__enter__()
    try:
        t_cur = -10000.0
        for dt in dts:
            # Update explicit tech latches in topological order
            for tid, thr, reqs, gate in TECH_TREE_NODES:
                if gate == "solar" and not allow_solar:
                    continue
                if gate == "galactic" and not allow_galax:
                    continue
                cond = (T >= thr)
                for req in reqs:
                    cond = cond & (u[req] >= 0.5)
                u[tid] = where(cond, one, u[tid])

            if not sing_damp:
                newly = (~hit_sing) & (T >= 1.0e9)
                sing_yr = where(newly, full(t_cur), sing_yr)
                hit_sing = hit_sing | newly
                # Early exit if every world in batch has crossed singularity!
                if bool(hit_sing.all().item() if use_torch else np.all(hit_sing)):
                    break

            k1 = _rhs(t_cur, P, T, E, R_ly, stars)
            # Freeze worlds that already crossed unbounded singularity so they don't overflow
            active = (~hit_sing) if not sing_damp else None
            if active is not None:
                m_f = where(active, one, zero)
                k1 = tuple(k * m_f for k in k1)

            # Cap step growth per tick for unconditional lockstep stability near poles
            P2 = clamp(P + 0.5 * dt * k1[0], 1.0, 1.0e20)
            T2 = clamp(T + 0.5 * dt * k1[1], 1.0, 1.0e12)
            E2 = clamp(E + 0.5 * dt * k1[2], 0.1, 1.0e35)
            R2 = clamp(R_ly + 0.5 * dt * k1[3], 0.0, 50000.0)
            S2 = clamp(stars + 0.5 * dt * k1[4], 1.0, 1.0e11)

            k2 = _rhs(t_cur + 0.5 * dt, P2, T2, E2, R2, S2)
            if active is not None:
                k2 = tuple(k * m_f for k in k2)

            P = clamp(P + dt * k2[0], 1.0, 1.0e20)
            T = clamp(T + dt * k2[1], 1.0, 1.0e12)
            E = clamp(E + dt * k2[2], 0.1, 1.0e35)
            R_ly = clamp(R_ly + dt * k2[3], 0.0, 50000.0)
            stars = clamp(stars + dt * k2[4], 1.0, 1.0e11)
            t_cur += float(dt)

        if use_torch and device == "cuda":
            torch.cuda.synchronize()
    finally:
        if ctx is not None:
            ctx.__exit__(None, None, None)

    wall_ms = (time.perf_counter() - t0) * 1000.0

    def to_np(x) -> np.ndarray:
        return x.detach().cpu().numpy().astype(np.float64) if use_torch else np.asarray(x, dtype=np.float64)

    sy_np = to_np(sing_yr)
    e_np = to_np(E)
    s_np = to_np(stars)
    r_np = to_np(R_ly)
    kard_np = (np.log10(np.maximum(e_np, 1e-6)) + 3.0) / 10.0

    valid_sy = sy_np[~np.isnan(sy_np)]
    return DeepEnsembleResult(
        n_worlds=n_worlds,
        regime=regime,
        tech_mode=tech_mode,
        backend=backend,
        device=device,
        wall_ms=wall_ms,
        trajectories_per_sec=n_worlds / max(wall_ms / 1000.0, 1e-6),
        singularity_years=sy_np,
        singularity_frac=float(len(valid_sy) / max(1, n_worlds)),
        median_singularity_year=float(np.median(valid_sy)) if len(valid_sy) else None,
        p10_singularity_year=float(np.percentile(valid_sy, 10)) if len(valid_sy) else None,
        p90_singularity_year=float(np.percentile(valid_sy, 90)) if len(valid_sy) else None,
        final_kardashev=kard_np,
        final_stars=s_np,
        final_frontier_ly=r_np,
    )


def run_galactic_disk_sim(
    grid_size: int = 64,
    disk_span_ly: float = 4000.0,
    t_start: float = 2100.0,
    t_end: float = 10000.0,
    dt: float = 10.0,
    v_exp_c: float = 0.08,
    prefer_gpu: bool = True,
) -> GalacticDiskResult:
    """2D Fisher-KPP relativistic colonization wave across a spiral Milky Way disk sector.

    Uses PyTorch 2D convolution on CUDA/MPS/CPU (with NumPy fallback) — scales cleanly to
    256x256+ grids on Colab GPUs!
    """
    backend, device = select_backend(prefer_gpu=prefer_gpu)
    use_torch = backend == "torch"

    # Build synthetic stellar density field (exponential disk + 2 logarithmic spiral arms)
    cell_ly = disk_span_ly / float(grid_size)
    coords = (np.arange(grid_size, dtype=np.float64) - (grid_size - 1) / 2.0) * cell_ly
    X, Y = np.meshgrid(coords, coords)
    R = np.sqrt(X**2 + Y**2)
    theta = np.arctan2(Y, X)
    # Local Milky Way neighborhood centered on Sol (~26,000 ly from Galactic Center)
    spiral = 0.70 + 0.30 * np.cos(2.0 * theta - 0.0025 * R)
    density = np.exp(-R / (0.65 * disk_span_ly)) * spiral
    # Normalize total stars in local 4000x4000 ly disk sector (~2.0e8 stars in 4000x4000x1000 ly^3 * 0.004)
    total_sector_stars = 0.004 * (disk_span_ly ** 2) * 1000.0
    star_density = density * (total_sector_stars / np.sum(density))

    # Colonization fraction C in [0, 1], seeded at Sol (center pixel)
    C0 = np.zeros((grid_size, grid_size), dtype=np.float32)
    mid = grid_size // 2
    C0[mid, mid] = 1.0

    # Fisher-KPP speed v = 2 * sqrt(D * r); choose D, r so front propagates at ~v_exp_c ly/yr!
    r_grow = 0.018
    D_phys = (v_exp_c ** 2) / (4.0 * r_grow)  # ly^2 / yr
    alpha = min(0.22, D_phys * dt / (cell_ly ** 2))
    n_steps = int(round((t_end - t_start) / dt))
    snap_years = {2500, 4000, 7000, 10000}
    snapshots: Dict[int, np.ndarray] = {}

    t0 = time.perf_counter()
    if use_torch:
        dev = torch.device(device)
        C = torch.as_tensor(C0[None, None, :, :], dtype=torch.float32, device=dev)
        dens_t = torch.as_tensor((density / np.max(density))[None, None, :, :], dtype=torch.float32, device=dev)
        lap_k = torch.tensor(
            [[[[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]]]],
            dtype=torch.float32,
            device=dev,
        )
        with torch.no_grad():
            for i in range(1, n_steps + 1):
                lap = F.conv2d(C, lap_k, padding=1)
                C = torch.clamp(C + alpha * lap + (r_grow * dt) * dens_t * C * (1.0 - C), 0.0, 1.0)
                yr = int(round(t_start + i * dt))
                if yr in snap_years and yr not in snapshots:
                    snapshots[yr] = C[0, 0].detach().cpu().numpy().copy()
            if device == "cuda":
                torch.cuda.synchronize()
        C_final = C[0, 0].detach().cpu().numpy().astype(np.float64)
    else:
        C = C0.astype(np.float64)
        dens_n = density / np.max(density)
        for i in range(1, n_steps + 1):
            lap = (
                np.roll(C, 1, axis=0) + np.roll(C, -1, axis=0)
                + np.roll(C, 1, axis=1) + np.roll(C, -1, axis=1)
                - 4.0 * C
            )
            lap[0, :] = lap[-1, :] = lap[:, 0] = lap[:, -1] = 0.0
            C = np.clip(C + alpha * lap + (r_grow * dt) * dens_n * C * (1.0 - C), 0.0, 1.0)
            yr = int(round(t_start + i * dt))
            if yr in snap_years and yr not in snapshots:
                snapshots[yr] = C.copy()
        C_final = C

    wall_ms = (time.perf_counter() - t0) * 1000.0
    col_stars = float(np.sum(C_final * star_density))
    col_frac = float(col_stars / max(total_sector_stars, 1.0))
    # Assume 2.5e16 GW average per colonized star system
    pwr_gw = max(1.0, col_stars * 2.5e16)
    kard = (math.log10(pwr_gw) + 3.0) / 10.0

    return GalacticDiskResult(
        grid_size=grid_size,
        disk_span_ly=disk_span_ly,
        t_start=t_start,
        t_end=t_end,
        v_exp_c=v_exp_c,
        backend=backend,
        device=device,
        wall_ms=wall_ms,
        colonized_fraction=col_frac,
        colonized_stars_est=col_stars,
        kardashev_est=kard,
        snapshots=snapshots,
    )
