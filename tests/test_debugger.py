"""Tests for the TRIAD-36 Disassembler & Interactive Hardware Debugger."""

from __future__ import annotations

from pathlib import Path

from ue1000.debugger import TriadDebugger, disassemble_word, run_debug_script
from ue1000.triad36 import assemble


def test_disassembler_covers_long_dual_parcel_xtr_and_labels():
    asm = """
    START: LDI  S1, #123456
           XTR  S2, S1, #6, #12      | ADD S3, S0, #+7
           VLD  V1, 500(A0), A2
           VF18OP V2, V1, V1, #2     | DWALD S3, S0, #20
           CHIO A1, #8
           B3   START                | NOP
           HLT
    """
    prog = assemble(asm, origin=100)
    rev = {v: k for k, v in prog.labels.items()}
    lines = [disassemble_word(prog.words[addr], pc_word=addr, rev_labels=rev) for addr in sorted(prog.words)]
    joined = "\n".join(lines)
    assert "LDI S1, #123456" in joined
    assert "XTR S2, S1, #6, #12" in joined
    assert "VLD V1, 500(A0), A2" in joined
    assert "VF18OP V2, V1, V1, #2" in joined
    assert "DWALD S3, S0, #20" in joined
    assert "CHIO A1, #8" in joined
    assert "B3 START (100)" in joined
    assert "HLT" in joined


def test_debugger_breakpoints_conditions_watchpoints_step_over_and_fault_injection():
    asm = """
          AADD A1, A0, #5         | ADD S1, S0, #0
    LOOP: A2S  S2, A1             | ADD S1, S1, S2
          ST   S1, 900(A0)
          CALL ADD_TEN(A0)
          BCT  A1, #LOOP          | NOP
    DONE: LD   S4, 900(A0)
          HLT
    ADD_TEN:
          ADD  S3, S3, #10        | RET #0
    """
    dbg = TriadDebugger()
    dbg.load_assembly(asm, origin=100, title="sum_call.asm")
    dbg.cpu.s[8] = 7000
    dbg.machine.mem.write(7000, 0, supervisor=True)

    # Conditional breakpoint: stop at LOOP only when S1 == 9 (after 5 + 4)!
    dbg.execute_line("break LOOP if S1 == 9")
    out = dbg.execute_line("cont")
    assert any("BREAKPOINT HIT" in ln for ln in out)
    assert dbg.cpu.s[1] == 9

    # Step to CALL and test step-over (`next`) skipping inside ADD_TEN cleanly!
    dbg.execute_line("del LOOP")
    dbg.execute_line("step 2")  # LOOP + ST
    out_next = dbg.execute_line("next")
    assert any("Stepped over CALL" in ln for ln in out_next)
    assert dbg.cpu.s[3] == 30  # Called 3 times so far (5, 4, 3)

    # Watchpoint on M[900] fires on the next iteration's ST!
    dbg.execute_line("watch 900")
    out_wp = dbg.execute_line("cont")
    assert any("WATCHPOINT HIT M[900]" in ln for ln in out_wp)

    # Break at DONE (right before LD S4, 900), inject live physical ECC trit flip -> SEC corrects it!
    dbg.execute_line("unwatch 900")
    dbg.execute_line("break DONE")
    dbg.execute_line("cont")
    dbg.execute_line("fault trit 900 11 +1")
    dbg.execute_line("cont")
    assert dbg.cpu.halted
    assert dbg.cpu.s[4] == 15  # sum(1..5) = 15, survived physical trit flip via SEC!
    assert dbg.machine.mem.bank_health[dbg.machine.mem.physical_bank(900)].sec_count >= 1

    # Memory & register inspection formatting
    assert any("S4=+15" in ln.replace(" ", "") for ln in dbg.execute_line("regs"))
    assert any("M[    +900]" in ln for ln in dbg.execute_line("mem 900 1 trits"))
    assert any("SEC=" in ln for ln in dbg.execute_line("vsm"))


def test_debugger_loads_compiled_sal3_and_runs_script():
    sal_path = Path(__file__).resolve().parent.parent / "programs" / "bloop_primes.sal3"
    dbg = TriadDebugger()
    prog = dbg.load_source_file(sal_path)
    assert len(prog.words) > 20

    out = run_debug_script(dbg, "dis\nstep 3\nregs\nistack\nquit")
    joined = "\n".join(out)
    assert "bloop_primes.sal3" in joined
    assert "Cray 27-Word Instruction Stack" in joined
