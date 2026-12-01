# Duwamish-I Cliodynamics Family: World3 (1972), 20,000-Year Deep-Time (`10000 BCE -> 10000 CE`) & 2026 GPU Comparison Suite

Duwamish-I's Workload 3 (*"Club of Rome on Steroids and Acid"*) now comprises a complete, cross-validated family of socio-ecological and deep-time civilization models spanning both **1973 native balanced-ternary `TF36` (`UE-1000` / `DYNAMO-X`)** and **2026 vectorized `float64` / PyTorch GPU (`modern_clio`)** implementations.

---

## 1. Model Family Overview

| Model | Horizon | Implementation(s) | Purpose |
|---|---|---|---|
| **Forrester–Ashby World2+** | `1970 -> 2120` | [workloads/cliodynamics.py](../workloads/cliodynamics.py), [programs/world2_forrester.dyn](../programs/world2_forrester.dyn), [programs/ashby_sweep.dyn](../programs/ashby_sweep.dyn) | Compact 5-stock (`P, K, R, Z, L`) + 6-region `TBFP-9` Laplacian coupling + 2D Ashby bifurcation sweep |
| **Full World3 (1972)** | `1900 -> 2100` | [programs/world3_1972.dyn](../programs/world3_1972.dyn) (native `TRIAD-36` `TF36`), [modern_clio/world3.py](../modern_clio/world3.py) (2026 CPU/GPU) | Faithful 5-sector Meadows et al. *Limits to Growth* model: 4 age-structured population cohorts, industrial/service/ag capital + labor utilization, arable/potentially-arable/urban land + fertility, non-renewable resources (`FCAOR`), and 20-year `DELAY3` persistent pollution across 4 classic scenarios |
| **Deep-Time 20k-Year Cliodynamics** | `10000 BCE -> 10000 CE` | [programs/deep_history_20k.dyn](../programs/deep_history_20k.dyn), [workloads/deep_cliodynamics.py](../workloads/deep_cliodynamics.py), [modern_clio/deep_history.py](../modern_clio/deep_history.py) | 20,000-year civilization model calibrated to `10000 BCE -> 1973 CE` anchors: generically predicts a **Technological Singularity ~2038 CE** in unbounded mid-1970s runs, or branches into **Solar System (Kardashev II Dyson Swarm)** and **Galactic Colonization (millions of stars, K-II.6+)** through `10000 CE` |
| **2D Milky Way Disk Wave** | `2100 -> 10000 CE` | [modern_clio/deep_history.py](../modern_clio/deep_history.py) (`run_galactic_disk_sim`) | 2D Fisher–KPP relativistic colonization wave across an exponential + spiral-arm Milky Way disk sector via PyTorch `conv2d` (CPU/CUDA/Colab) |

---

## 2. Deep-Time 20k Model: Technology Sub-Models & Regimes

### Three Switchable Technology Modes (`TECH_MODE`)
1. **`implicit` (`TECH_MODE = 0`):** Continuous Kremer / von Foerster hyperbolic knowledge accumulation ($dT/dt \propto P^{0.78} T^{1.15}$) paired with I. J. Good's (1965) recursive-AI takeoff past the computing threshold.
2. **`explicit` (`TECH_MODE = 1`):** A **12-node prerequisite Tech Tree** (`T_AGRI -> T_BRONZE -> T_IRON -> T_PRINT -> T_STEAM -> T_ELEC -> T_COMP -> T_AGI -> T_ORBIT -> T_SOLAR -> T_STAR -> T_GALAX`) compiled natively to latching `TF36` state variables via `DYNAMO-X` `TECH` cards, driving punctuated-equilibrium carrying-capacity and productivity leaps.
3. **`hybrid` (`TECH_MODE = 2`, default):** Explicit tech-tree epochs unlock structural ceilings (Earth -> Orbital/Dyson -> Interstellar) and productivity bonuses while continuous endogenous innovation drives growth within and across epochs.

### Four Macro-Historical Regimes
- **`unbounded_1975` (Mid-1970s Baseline):** Calibrated to `10000 BCE -> 1973 CE` population and energy anchors; generically hits a finite-time **Technological Singularity around ~2038 CE** across all three tech modes (`hybrid`, `implicit`, `explicit`).
- **`solar_system`:** Thermodynamic & light-cone regularization redirects the ~2038 inflection into `T_ORBIT` -> `T_SOLAR` (Cislunar, Asteroid Belt, and Dyson Swarm reaching **Kardashev ~2.06**, `3.8e17 GW`).
- **`galactic`:** Unlocks relativistic interstellar colonization (`T_STAR`, `T_GALAX`, $v_{\text{exp}} = 0.08c$) expanding across a 3D spherical -> 2D Milky Way disk frontier to **~950 ly and ~11 million colonized star systems (Kardashev ~2.64)** by `10000 CE`.
- **`bottleneck_collapse`:** World3-style pre-orbital ecological/resource exhaustion prevents orbital escape velocity (`-1` Kleene collapse verdict).

---

## 3. Ab Initio 2026 Suite & GPU Strategy (`modern_clio/`)

- **When GPUs help (and when they don't):** A single ODE trajectory is sequential in time and runs fastest on CPU (`~50–150 ms` in `float64`). GPUs shine on **batched Monte Carlo ensembles** ($B = 2{,}000\text{–}100{,}000+$ worlds simultaneously) and **2D spatial galactic colonization grids** (`256×256`+ via `conv2d`).
- **Zero-Divergence Lockstep Epoch Grid:** For GPU ensembles, `run_deep_ensemble` uses a multi-resolution epoch step schedule (`20 yr` in antiquity, `2 yr` in `1500–1940`, `0.25 yr` across `1940–2120`, `4 yr` in `2120–3000`, `20 yr` in `3000–10000`) so all $B$ trajectories execute in 100% coalesced SIMT lockstep with zero warp divergence.
- **Colab Notebook:** Open [modern_clio/colab_cliodynamics_2026.ipynb](../modern_clio/colab_cliodynamics_2026.ipynb) on a Google Colab T4/A100 GPU to sweep 16,384+ worlds in seconds.

---

## 4. Quick CLI Reference

```bash
# 1973 Duwamish-I Native TRIAD-36 TF36 DYNAMO-X Models
python3 -m ue1000 dynamo programs/world3_1972.dyn
python3 -m ue1000 dynamo programs/deep_history_20k.dyn

# 1973 Exact TF36 Workload & Live OBB-729 Vector-CRT Scope 5 ("5. Deep-Time 20k")
python3 -m ue1000 demo deep
python3 -m ue1000 gallery --port 8089

# 2026 Modern High-Performance & GPU-Ready Comparison Suite
python3 -m modern_clio world3 --ensemble 4096
python3 -m modern_clio deep
python3 -m modern_clio ensemble -n 4096 --regime unbounded_1975 --mode hybrid
python3 -m modern_clio galaxy --grid 128 --v-exp 0.08
python3 -m modern_clio compare -n 1024
```
