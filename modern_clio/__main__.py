"""CLI entry point for the ab initio 2026 Modern Cliodynamics suite (`python3 -m modern_clio`)."""

from __future__ import annotations

import argparse

from . import select_backend
from .compare import format_comparison_report, run_1973_vs_2026_comparison
from .deep_history import run_deep_ensemble, run_deep_modern, run_galactic_disk_sim
from .world3 import WORLD3_PRESETS, run_world3_ensemble, run_world3_modern


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="modern_clio",
        description="Ab Initio 2026 High-Performance Cliodynamics Suite (World3 + 20k-Year Deep-Time + GPU Ensembles)",
    )
    sub = parser.add_subparsers(dest="cmd")

    w3 = sub.add_parser("world3", help="Run all 4 classic World3 (1972) scenarios + optional batched ensemble")
    w3.add_argument("--ensemble", type=int, default=2048, help="Monte Carlo batch size (0 to skip)")
    w3.add_argument("--cpu", action="store_true", help="Force CPU even if GPU is available")

    dp = sub.add_parser("deep", help="Run 20,000-year Deep-Time Cliodynamics across all regimes & tech modes")
    dp.add_argument("--mode", choices=["hybrid", "implicit", "explicit"], default="hybrid")

    en = sub.add_parser("ensemble", help="Run GPU/CPU batched Monte Carlo 20,000-year singularity/colonization ensemble")
    en.add_argument("-n", "--n-worlds", type=int, default=4096, help="Number of simultaneous trajectories")
    en.add_argument("--regime", choices=["unbounded_1975", "solar_system", "galactic", "bottleneck_collapse"], default="unbounded_1975")
    en.add_argument("--mode", choices=["hybrid", "implicit", "explicit"], default="hybrid")
    en.add_argument("--cpu", action="store_true", help="Force CPU")

    gx = sub.add_parser("galaxy", help="Run 2D Milky Way spiral-disk galactic colonization wave (2100 -> 10000 CE)")
    gx.add_argument("--grid", type=int, default=96, help="Grid resolution NxN (e.g. 64, 128, 256)")
    gx.add_argument("--v-exp", type=float, default=0.08, help="Relativistic expansion speed (fraction of c)")
    gx.add_argument("--cpu", action="store_true", help="Force CPU")

    cp = sub.add_parser("compare", help="Side-by-side 1973 Duwamish-I (TF36) vs. 2026 (float64/GPU) benchmark")
    cp.add_argument("-n", "--n-worlds", type=int, default=1024)
    cp.add_argument("--cpu", action="store_true")

    args = parser.parse_args(argv)
    backend, dev = select_backend(prefer_gpu=not getattr(args, "cpu", False))

    if args.cmd == "world3":
        print(f"=== 2026 World3 (1972) Scenarios (NumPy float64, dt=0.5 yr) ===")
        for key, preset in WORLD3_PRESETS.items():
            r = run_world3_modern(preset, dt=0.5)
            print(
                f"  {r.name:34s} | PeakPop={r.peak_pop_b:5.2f}B | EndPop={r.pop_b[-1]:5.2f}B | "
                f"PeakIOPC={r.peak_iopc:6.1f} | EndNRFR={r.nrfr[-1]:.3f} | EndLE={r.le[-1]:4.1f} | {r.wall_ms:.2f} ms"
            )
        if args.ensemble > 0:
            ens = run_world3_ensemble(n_worlds=args.ensemble, prefer_gpu=not args.cpu)
            print(
                f"\n  Batched Monte Carlo ({ens.n_worlds:,} worlds on {ens.backend}:{ens.device}): "
                f"{ens.wall_ms:.1f} ms ({ens.trajectories_per_sec:,.0f} worlds/s) | "
                f"Viable={ens.viable_frac*100:.1f}% | Collapse={ens.collapse_frac*100:.1f}%"
            )
        return 0

    if args.cmd == "deep":
        print(f"=== 2026 Deep-Time Cliodynamics (10000 BCE -> 10000 CE · Adaptive RK4 float64) ===")
        for reg, tm in [
            ("unbounded_1975", "hybrid"),
            ("unbounded_1975", "implicit"),
            ("unbounded_1975", "explicit"),
            ("solar_system", args.mode),
            ("galactic", args.mode),
            ("bottleneck_collapse", args.mode),
        ]:
            r = run_deep_modern(regime=reg, tech_mode=tm)
            s_str = f"Sing={r.singularity_year:.2f}" if r.singularity_year is not None else f"End={r.times[-1]:.0f}"
            print(
                f"  {reg:20s} ({tm:8s}) | {s_str:12s} | K={r.kardashev[-1]:.2f} | "
                f"Stars={r.stars[-1]:8.2e} | R={r.frontier_ly[-1]:6.1f} ly | "
                f"Unlocks={len(r.tech_unlocks):2d}/12 | {r.wall_ms:.2f} ms"
            )
        return 0

    if args.cmd == "ensemble":
        ens = run_deep_ensemble(
            n_worlds=args.n_worlds,
            regime=args.regime,
            tech_mode=args.mode,
            prefer_gpu=not args.cpu,
        )
        print(f"=== 2026 Batched Deep-Time Ensemble ({ens.n_worlds:,} worlds · {ens.backend}:{ens.device}) ===")
        print(f"  Regime={ens.regime} | TechMode={ens.tech_mode} | Wall={ens.wall_ms:.1f} ms ({ens.trajectories_per_sec:,.0f} worlds/s)")
        if ens.median_singularity_year is not None:
            print(
                f"  Singularity Rate: {ens.singularity_frac*100:.1f}% | "
                f"P10={ens.p10_singularity_year:.1f}  Median={ens.median_singularity_year:.2f}  P90={ens.p90_singularity_year:.1f} CE"
            )
        else:
            print(
                f"  Final Kardashev Median={float(ens.final_kardashev.mean()):.3f} | "
                f"Mean Stars={float(ens.final_stars.mean()):.2e} | Mean Frontier={float(ens.final_frontier_ly.mean()):.1f} ly"
            )
        return 0

    if args.cmd == "galaxy":
        g = run_galactic_disk_sim(grid_size=args.grid, v_exp_c=args.v_exp, prefer_gpu=not args.cpu)
        print(f"=== 2026 2D Milky Way Disk Colonization Wave ({g.grid_size}x{g.grid_size} · {g.backend}:{g.device}) ===")
        print(
            f"  Span={g.disk_span_ly:.0f} ly | v={g.v_exp_c:.2f}c | {g.t_start:.0f}->{g.t_end:.0f} CE | "
            f"Wall={g.wall_ms:.1f} ms"
        )
        print(
            f"  Colonized Sector Fraction={g.colonized_fraction*100:.1f}% | "
            f"Est. Colonized Stars={g.colonized_stars_est:.2e} | Est. Kardashev=K{g.kardashev_est:.2f}"
        )
        return 0

    if args.cmd == "compare":
        summary = run_1973_vs_2026_comparison(ensemble_n=args.n_worlds, prefer_gpu=not args.cpu)
        print(format_comparison_report(summary))
        return 0

    print(f"modern_clio ready (auto-detected backend: {backend}:{dev}). Use --help for subcommands.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
