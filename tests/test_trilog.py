"""Tests for TRILOG-3 (Balanced-Ternary Three-Valued Prolog on Duwamish-I)."""

from __future__ import annotations

from pathlib import Path

from ue1000.trilog import TrilogEngine, run_trilog
from ue1000.vos import VOSSession


def test_trilog_classic_prolog_cut_lists_univ_and_hw_t36_arithmetic():
    eng = TrilogEngine()
    eng.consult("""
        fib(0, 0) :- !.
        fib(1, 1) :- !.
        fib(N, F) :- N > 1, N1 is N - 1, N2 is N - 2, fib(N1, F1), fib(N2, F2), F is F1 + F2.
    """)
    q_fib = eng.query("fib(8, X)")
    assert q_fib.verdict_trit == 1
    assert q_fib.solutions == [{"X": "21"}]
    assert eng.hw_alu_calls > 20

    # List split via append/3, reverse/2, length/2, and =.. (univ)
    q_split = eng.query("append(A, B, [1, 2, 3])")
    assert len(q_split.solutions) == 4
    assert q_split.solutions[2] == {"A": "[1, 2]", "B": "[3]"}

    q_univ = eng.query("book(setun70, 1970) =.. L, Term =.. L")
    assert q_univ.solutions[0]["L"] == "[book, setun70, 1970]"
    assert q_univ.solutions[0]["Term"] == "book(setun70, 1970)"

    # Dynamic assertz / retract
    assert eng.query("assertz(temp_fact(99)), temp_fact(X)").solutions == [{"X": "99"}]
    assert eng.query("retract(temp_fact(99))").verdict_trit == 1
    assert eng.query("temp_fact(99)").verdict_trit == 0  # Open-world UNDECIDED!


def test_trilog_open_world_kleene_three_valued_logic_and_contradiction():
    eng = TrilogEngine()
    eng.consult("""
        active(tile_0).
        ~active(tile_7).
        ?active(tile_13).
        % Contradictory sensor report (both p and ~p provable -> trit_eval returns 0 UNDECIDED!)
        active(tile_err).
        ~active(tile_err).
    """)
    assert eng.query("active(tile_0)").verdict_trit == 1
    assert eng.query("active(tile_7)").verdict_trit == -1
    assert eng.query("active(tile_13)").verdict_trit == 0
    assert eng.query("active(tile_unknown)").verdict_trit == 0
    assert eng.query("trit_eval(active(tile_err), T)").solutions == [{"T": "0"}]

    # Hardware Kleene logic & sign3 trichotomy
    assert eng.query("kleene_and(1, 0, R)").solutions == [{"R": "0"}]
    assert eng.query("kleene_or(-1, 1, R)").solutions == [{"R": "1"}]
    assert eng.query("kleene_eqv(-1, -1, R)").solutions == [{"R": "1"}]
    assert eng.query("sign3(-5, R = neg, R = zero, R = pos)").solutions == [{"R": "neg"}]
    assert eng.query("sign3(0, R = neg, R = zero, R = pos)").solutions == [{"R": "zero"}]
    assert eng.query("sign3(9, R = neg, R = zero, R = pos)").solutions == [{"R": "pos"}]


def test_trilog_showcase_programs_and_vos_integration():
    prog_dir = Path(__file__).resolve().parent.parent / "programs"

    # 1. trilog_tour.pl3
    r_tour = run_trilog((prog_dir / "trilog_tour.pl3").read_text(encoding="utf-8"))
    assert "[setun_70, ue_333_pilot, duwamish_i]" in r_tour.output
    assert any("fact7(5040," in ln for ln in r_tour.output)
    assert "[1, 0, t]" in r_tour.output
    assert "evals(1, -1, 0, 0)" in r_tour.output
    assert "kleene(0, 0, 1)" in r_tour.output
    assert "rounded_14_div_3(5)" in r_tour.output  # Unbiased balanced ternary: round(14/3) = 5!

    # 2. byurakan_epistemic.pl3 (Good Deciban hardware DADD/DWALD weighing!)
    r_byu = run_trilog((prog_dir / "byurakan_epistemic.pl3").read_text(encoding="utf-8"))
    assert "sig_243(verdict(1), decibans(28.0))" in r_byu.output
    assert "sig_lgm1(verdict(-1), decibans(-28.0))" in r_byu.output
    assert "sig_162_faint(verdict(0), decibans(8.0))" in r_byu.output
    assert "wald_trits(1, -1, 0)" in r_byu.output
    assert r_byu.hw_alu_calls > 10

    # 3. alexandrian_kb.pl3 (WEAR clearance + Tier 2 T-Fabric Mode +3 TB1 matching!)
    r_alex = run_trilog((prog_dir / "alexandrian_kb.pl3").read_text(encoding="utf-8"))
    assert "clearance_check(guest(-1), jameson(1))" in r_alex.output
    assert any("hit(cat_002, 4)" in ln for ln in r_alex.output)
    assert r_alex.tfabric_calls >= 1

    # 4. V-OS integration (RUN .pl3 + inline TRILOG query)
    sess = VOSSession(user="BROOKS")
    vos_run = sess.execute_line("RUN PROGRAMS:byurakan_epistemic.pl3")
    assert any("wald_trits(1, -1, 0)" in ln for ln in vos_run)
    vos_inline = sess.execute_line("TRILOG X is tshf(27, -1)")
    assert any("X = 9" in ln for ln in vos_inline)
