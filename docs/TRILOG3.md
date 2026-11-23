# `TRILOG-3` — Balanced-Ternary Three-Valued Prolog Manual

**System:** Duwamish-I (`UE-1000`, Rev. 1.5) — OBB Unseen Level -9  
**Lineage:** Alain Colmerauer & Philippe Roussel's 1972 Aix-Marseille **Prolog**, Carl Hewitt's MIT **Micro-Planner** (1969–71), I. J. Good's Bayesian Decibans, and Kleene strong three-valued logic  
**Implementation:** [`ue1000/trilog.py`](../ue1000/trilog.py)

## Quick Start
```bash
python3 -m ue1000 trilog programs/trilog_tour.pl3
python3 -m ue1000 trilog programs/byurakan_epistemic.pl3
python3 -m ue1000 trilog programs/alexandrian_kb.pl3
python3 -m ue1000 trilog --repl
```

## Key Features
- **Open-World Three-Valued Logic (`+1 TRUE` / `0 UNDECIDED` / `-1 FALSE`):**
  - Positive clauses `p(X) :- ...` establish `TRUE (+1)`.
  - Strong negation `~p(X) :- ...` establishes `FALSE (-1)`.
  - Explicit undecided `?p(X) :- ...` or unprovable goals yield `UNDECIDED (0)` via `trit_eval(Goal, Trit)` (contradictions where both `p` and `~p` hold also return `0`).
- **Good Deciban Bayesian Rules (`@ ±Ndb`):**
  - Annotate facts/rules with weights (e.g., `artificial(S) @ +11db :- narrowband(S).`) and evaluate `weigh(Goal, VerdictTrit, TotalDecibans)` via native `C-Complex` `DADD` + `DWALD` hardware micro-kernels!
- **Hardware-Backed Predicates:**
  - `is/2` (`+`, `-`, `*`, `//`, `mod`, `tshf(X, K)` unbiased balanced-ternary shift) and `kleene_and`/`kleene_or`/`kleene_not`/`kleene_eqv` run on native `TRIAD-36` micro-kernels on `machine.cpu0`.
  - `tb1_match(QueryList, KeyList, Score)` executes directly on Tier 2 `T-Fabric` Mode `+3` (`assoc_tb1`).
  - Full classic Prolog support: Robinson unification, cut (`!`), lists (`[H|T]`, `append/3`, `member/2`, `length/2`, `reverse/2`), `findall/3`, `assertz/1`, `retract/1`, `=..`, `format_hept/2`, and `obb_codes/2`.
