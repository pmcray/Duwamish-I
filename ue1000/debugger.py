"""Interactive Hardware Debugger & Symbolic Disassembler for Duwamish-I (UE-1000).

Supports:
  - Exact Rev. 1.5 TRIAD-36 disassembly (36-trit Long & 18-trit Dual-Parcel words,
    XTR bijective #p/#n decode, PC-relative label resolution, UE Heptavintimal listings)
  - Direct loading of `.asm`/`.t36` assembly OR compiling `.sal3`, `.f70`, `.lsp`, `.dyn`
    into native TRIAD-36 for live hardware-level stepping
  - Breakpoints (address/label + optional register conditions), step, step-over (`next`),
    continue, and memory write watchpoints
  - Inspection of S0..S8, A0..A8, V0..V8 (int & TF36), PSW, C, VL, Cray 27-word I-stack,
    and T-DRAM / Ferrite Vault / MMIO memory in dec / hept / trits / tf36 / db36 / obb729
  - Live hardware fault injection (42-trit ECC trit flips, UE-TD2000 capacitor erasures,
    T-Fabric ABFT tile faults, and Ashby bank scrub-cutover) mid-execution!
"""

from __future__ import annotations

import re
import shlex
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

from .cpu import CComplexCPU
from .isa import (
    DecodedInstruction,
    MODE_DIRECT,
    MODE_H0,
    MODE_H1,
    MODE_IMM,
    MODE_INDIRECT,
    MODE_NONET,
    MODE_TRYTE,
    MODE_VSTRIDE,
    MODE_VUNIT,
    decode_word,
    decode_xtr_simm,
)
from .machine import UE1000Machine
from .ternary import (
    WORD_TRITS,
    int_to_hept,
    int_to_trit_str,
    obb729_to_char,
    unpack_words_to_trytes,
)
from .tfloat import TF36, tfloat_to_float, ticks_to_db
from .triad36 import AssembledProgram, assemble


# ---------------------------------------------------------------------------
# Exact TRIAD-36 Disassembler (Rev. 1.5)
# ---------------------------------------------------------------------------

def _fmt_target(addr: int, rev_labels: Optional[Dict[int, str]] = None) -> str:
    if rev_labels and addr in rev_labels:
        return f"{rev_labels[addr]} ({addr})"
    return str(addr)


def disassemble_instruction(
    ins: DecodedInstruction,
    pc_word: int = 0,
    rev_labels: Optional[Dict[int, str]] = None,
) -> str:
    """Format a single decoded Long or Short TRIAD-36 instruction."""
    mn = ins.mnemonic
    if mn == "ILLEGAL":
        return f"ILLEGAL(fmt={ins.fmt:+d},op={ins.op})"
    rd, rs1, rs2, mode, imm = ins.rd, ins.rs1, ins.rs2, ins.mode, ins.imm

    if ins.fmt == 0:
        if mn == "NOP":
            return "NOP"
        if mn in ("ADD", "SUB", "SHF"):
            parts = [f"S{rd}", f"S{rs1}"]
            if rs2 != 0:
                parts.append(f"S{rs2}")
            if imm != 0 or rs2 == 0:
                parts.append(f"#{imm:+d}" if imm != 0 else "#0")
            return f"{mn} " + ", ".join(parts)
        if mn in ("AADD", "ASUB"):
            parts = [f"A{rd}", f"A{rs1}"]
            if rs2 != 0:
                parts.append(f"A{rs2}")
            if imm != 0 or rs2 == 0:
                parts.append(f"#{imm:+d}" if imm != 0 else "#0")
            return f"{mn} " + ", ".join(parts)
        if mn in ("MUL", "MULH", "DIV", "MOD", "AND", "OR", "EQV"):
            return f"{mn} S{rd}, S{rs1}, S{rs2}"
        if mn in ("NEG", "ABS"):
            return f"{mn} S{rd}, S{rs1}"
        if mn == "A2S":
            return f"A2S S{rd}, A{rs1}"
        if mn == "S2A":
            return f"S2A A{rd}, S{rs1}"
        if mn == "XTR":
            p, n = decode_xtr_simm(imm)
            return f"XTR S{rd}, S{rs1}, #{p}, #{n}"
        if mn in ("TRT", "CMP"):
            if rs2 != 0 and imm != 0:
                return f"{mn} S{rs1}, S{rs2}, #{imm:+d}"
            if rs2 != 0:
                return f"{mn} S{rs1}, S{rs2}"
            return f"{mn} S{rs1}, #{imm}"
        if mn == "SEL":
            return f"SEL S{rd}, S{rs1}, #{imm}"
        if mn == "TST":
            return f"TST S{rs1}"
        if mn in ("BR", "B3", "BN", "BZ", "BP"):
            return f"{mn} {_fmt_target(pc_word + imm, rev_labels)}"
        if mn == "BCT":
            return f"BCT A{rd}, {_fmt_target(pc_word + imm, rev_labels)}"
        if mn == "PUSH":
            return f"PUSH S{rs1}"
        if mn == "POP":
            return f"POP S{rd}"
        if mn == "RET":
            return f"RET #{imm}"
        return f"{mn} rd={rd} rs1={rs1} rs2={rs2} #{imm}"

    if ins.fmt == -1:
        if mn in ("FAD", "FSB", "FMP", "FDV", "FMA", "F18PK", "FAD18", "FMP18", "DLSE"):
            return f"{mn} S{rd}, S{rs1}, S{rs2}"
        if mn in ("DADD", "DSUB"):
            return f"{mn} S{rd}, S{rs1}, S{rs2}" + (f", #{imm}" if imm != 0 else "")
        if mn in ("FNEG", "FABS", "FLT", "FIX", "DEXP"):
            return f"{mn} S{rd}, S{rs1}"
        if mn == "FCM":
            return f"FCM S{rs1}, S{rs2}"
        if mn in ("F18UP", "VRED"):
            return f"{mn} S{rd}, {'V' if mn == 'VRED' else 'S'}{rs1}, #{imm}"
        if mn == "DWALD":
            return f"DWALD S{rs1}, S{rs2}, #{imm}"
        if mn in ("VADD", "VSUB", "VMUL", "VFMA", "VF18OP", "VKLEEN"):
            return f"{mn} V{rd}, V{rs1}, V{rs2}" + (f", #{imm}" if imm != 0 or mn in ("VF18OP", "VKLEEN") else "")
        if mn == "VSVL":
            return f"VSVL S{rs1}, #{imm}"
        return f"{mn} rd={rd} rs1={rs1} rs2={rs2} #{imm}"

    # Long 36-trit (F = +1)
    mode_suf = {MODE_H1: ".H1", MODE_H0: ".H0", MODE_TRYTE: ".T6", MODE_NONET: ".T9"}.get(mode, "")
    mem_str = (
        f"#{imm}" if mode == MODE_IMM
        else (f"@{imm}(A{rs2})" if mode == MODE_INDIRECT else f"{imm}(A{rs2})")
    )
    if mn in ("LD", "LDA", "LEA"):
        reg_p = "S" if mn == "LD" else "A"
        extra = f", S{rs1}" if mode in (MODE_TRYTE, MODE_NONET) else ""
        return f"{mn}{mode_suf} {reg_p}{rd}, {mem_str}{extra}"
    if mn in ("ST", "STA"):
        reg_p = "S" if mn == "ST" else "A"
        extra = f", S{rd}" if mode in (MODE_TRYTE, MODE_NONET) else ""
        return f"{mn}{mode_suf} {reg_p}{rs1}, {mem_str}{extra}"
    if mn == "LDI":
        return f"LDI S{rd}, #{imm}"
    if mn in ("VLD", "VST"):
        extra = f", A{rs1}" if mode == MODE_VSTRIDE else ""
        return f"{mn} V{rd}, {imm}(A{rs2}){extra}"
    if mn in ("VGTH", "VSCT"):
        return f"{mn} V{rd}, {imm}(A{rs2}), V{rs1}"
    if mn in ("JMP", "J3"):
        tgt = _fmt_target(imm, rev_labels) if (rs2 == 0 and mode == MODE_DIRECT) else mem_str
        return f"{mn} {tgt}"
    if mn == "CALL":
        tgt = _fmt_target(imm, rev_labels) if (rs2 == 0 and mode == MODE_DIRECT) else mem_str
        return f"CALL {tgt}" if rd == 0 else f"CALL A{rd}, {tgt}"
    if mn == "TEXEC":
        return f"TEXEC A{rs1}, S{rs2}"
    if mn == "TWAIT":
        return f"TWAIT S{rs2}, #{imm}"
    if mn == "TSTAT":
        return f"TSTAT S{rd}, A{rs1}"
    if mn == "SVC":
        return f"SVC #{imm}"
    if mn in ("RTI", "HLT"):
        return mn
    if mn == "CHIO":
        return f"CHIO A{rs1}, #{imm}"
    if mn == "ALGD":
        return f"ALGD S{rd}, #{imm}"
    return f"{mn} rd={rd} rs1={rs1} rs2={rs2} mode={mode} imm={imm}"


def disassemble_word(
    word: int,
    pc_word: int = 0,
    rev_labels: Optional[Dict[int, str]] = None,
) -> str:
    """Disassemble one 36-trit instruction word (1 Long or 2 Short parcels)."""
    decoded = decode_word(word)
    if len(decoded) == 1:
        return disassemble_instruction(decoded[0], pc_word=pc_word, rev_labels=rev_labels)
    a_str = disassemble_instruction(decoded[0], pc_word=pc_word, rev_labels=rev_labels)
    b_str = disassemble_instruction(decoded[1], pc_word=pc_word, rev_labels=rev_labels)
    return f"{a_str:24s} | {b_str}"


# ---------------------------------------------------------------------------
# Interactive Hardware Debugger Engine
# ---------------------------------------------------------------------------

@dataclass
class Breakpoint:
    addr: int
    condition: Optional[str] = None  # e.g. "S1 == 5", "A2 <= 3", "C == -1"


class DebuggerError(Exception):
    """Raised on invalid debugger command syntax."""


class TriadDebugger:
    """Interactive & scriptable machine-level debugger for Duwamish-I (UE-1000)."""

    def __init__(
        self,
        machine: Optional[UE1000Machine] = None,
        cpu_id: int = 0,
    ) -> None:
        self.machine = machine if machine is not None else UE1000Machine()
        self.cpu_id = cpu_id
        self.labels: Dict[str, int] = {}
        self.rev_labels: Dict[int, str] = {}
        self.entry_pc: int = 100
        self.breakpoints: Dict[int, Breakpoint] = {}
        self.watchpoints: Dict[int, int] = {}  # addr -> last observed T36 value
        self.source_title: str = "<attached>"

    @property
    def cpu(self) -> CComplexCPU:
        return self.machine.cpus[self.cpu_id]

    def load_assembly(
        self,
        asm_source: str,
        origin: int = 100,
        title: str = "<assembly>",
        cpu_id: Optional[int] = None,
    ) -> AssembledProgram:
        if cpu_id is not None:
            self.cpu_id = cpu_id
        prog = self.machine.assemble_and_load(asm_source, origin=origin, cpu_id=self.cpu_id)
        self.labels = dict(prog.labels)
        self.rev_labels = {v: k for k, v in prog.labels.items()}
        self.entry_pc = prog.origin
        self.source_title = title
        self._refresh_watchpoints()
        return prog

    def load_source_file(self, path: Path, origin: int = 100, opt: bool = True) -> AssembledProgram:
        """Load .asm/.t36 directly or compile .sal3/.f70/.lsp/.dyn to native TRIAD-36."""
        src = path.read_text(encoding="utf-8")
        ext = path.suffix.lower()
        if ext in (".asm", ".t36", ".s"):
            return self.load_assembly(src, origin=origin, title=path.name)
        if ext == ".sal3":
            from .sal3 import compile_sal3
            cr = compile_sal3(src, opt=opt)
            self.machine.load_program(cr.assembled, cpu_id=self.cpu_id)
            self._set_prog_meta(cr.assembled, path.name)
            return cr.assembled
        if ext == ".f70":
            from .tritran70v import compile_tritran
            cr = compile_tritran(src, opt=opt)
            self.machine.load_program(cr.assembled, cpu_id=self.cpu_id)
            self._set_prog_meta(cr.assembled, path.name)
            return cr.assembled
        if ext == ".lsp":
            from .trilisp36 import compile_trilisp
            cr = compile_trilisp(src, opt=opt)
            self.machine.load_program(cr.assembled, cpu_id=self.cpu_id)
            self._set_prog_meta(cr.assembled, path.name)
            return cr.assembled
        if ext == ".dyn":
            from .dynamox import compile_dynamo
            cr = compile_dynamo(src, opt=opt)
            self.machine.load_program(cr.assembled, cpu_id=self.cpu_id)
            self._set_prog_meta(cr.assembled, path.name)
            return cr.assembled
        raise DebuggerError(f"Cannot debug unsupported file extension {ext!r}")

    def _set_prog_meta(self, prog: AssembledProgram, title: str) -> None:
        self.labels = dict(prog.labels)
        self.rev_labels = {v: k for k, v in prog.labels.items()}
        self.entry_pc = prog.origin
        self.source_title = title
        self._refresh_watchpoints()

    def _resolve_addr(self, tok: str) -> int:
        if tok in self.labels:
            return self.labels[tok]
        up = tok.upper()
        if up in self.labels:
            return self.labels[up]
        try:
            return int(tok, 0)
        except ValueError as exc:
            raise DebuggerError(f"Unknown label or address {tok!r}") from exc

    def _refresh_watchpoints(self) -> None:
        for addr in list(self.watchpoints.keys()):
            self.watchpoints[addr] = self.machine.mem._words.get(addr, 0)

    def _check_watchpoints(self) -> List[Tuple[int, int, int]]:
        hits: List[Tuple[int, int, int]] = []
        for addr, prev in list(self.watchpoints.items()):
            cur = self.machine.mem._words.get(addr, 0)
            if cur != prev:
                self.watchpoints[addr] = cur
                hits.append((addr, prev, cur))
        return hits

    def _eval_condition(self, cond: str) -> bool:
        m = re.match(r"^\s*([SAV][0-8]|PC|C|VL)\s*(==|!=|<=|>=|<|>)\s*([+-]?\d+)\s*$", cond, re.IGNORECASE)
        if not m:
            raise DebuggerError(f"Invalid breakpoint condition: {cond!r}")
        lhs_name = m.group(1).upper()
        op = m.group(2)
        rhs = int(m.group(3))
        if lhs_name == "PC":
            lhs = self.cpu.pc
        elif lhs_name == "C":
            lhs = self.cpu.c
        elif lhs_name == "VL":
            lhs = self.cpu.vl
        elif lhs_name.startswith("S"):
            lhs = self.cpu.s[int(lhs_name[1])]
        elif lhs_name.startswith("A"):
            lhs = self.cpu.a[int(lhs_name[1])]
        else:
            raise DebuggerError(f"Unsupported condition LHS {lhs_name!r}")
        return {
            "==": lhs == rhs,
            "!=": lhs != rhs,
            "<": lhs < rhs,
            "<=": lhs <= rhs,
            ">": lhs > rhs,
            ">=": lhs >= rhs,
        }[op]

    def _hit_breakpoint(self) -> Optional[Breakpoint]:
        bp = self.breakpoints.get(self.cpu.pc)
        if bp is None:
            return None
        if bp.condition is None:
            return bp
        return bp if self._eval_condition(bp.condition) else None

    def _format_pc_line(self, addr: int) -> str:
        word = self.machine.mem._words.get(addr, 0)
        cur = "->" if addr == self.cpu.pc else "  "
        bp = "*" if addr in self.breakpoints else " "
        lbl = f"{self.rev_labels[addr]}:" if addr in self.rev_labels else ""
        dis = disassemble_word(word, pc_word=addr, rev_labels=self.rev_labels)
        return f"{cur}{bp} {addr:+8d}  {int_to_hept(word, 36)}  {lbl:12s} {dis}"

    @property
    def prompt(self) -> str:
        return f"DBG[CPU{self.cpu_id} PC={self.cpu.pc}]> "

    def execute_line(self, raw_line: str) -> List[str]:
        line = raw_line.strip()
        if not line or line.startswith("#") or line.startswith(";"):
            return []
        tokens = shlex.split(line)
        cmd = tokens[0].lower()
        args = tokens[1:]

        if cmd in ("help", "?"):
            return [
                "TRIAD-36 Hardware Debugger Commands (Duwamish-I UE-1000 Rev. 1.5):",
                "  step|s [n]                 -- Execute n instruction words (default 1)",
                "  next|n                     -- Step over CALL (single-step otherwise)",
                "  cont|c [max_steps]         -- Continue until breakpoint, watchpoint, trap, or HLT",
                "  reset                      -- Reset PC to entry_pc and clear halted/trap flags",
                "  break|b <addr|lbl> [if ..] -- Set breakpoint (optional condition: if S1 == 10)",
                "  del|d <addr|lbl> | bl      -- Delete or list breakpoints",
                "  watch|w <addr|lbl>         -- Break whenever M[addr] changes",
                "  unwatch <addr|lbl>         -- Remove watchpoint",
                "  regs|r                     -- Inspect PC, C, VL, PSW, I-stack, S0..S8, A0..A8",
                "  vec|v [V0..V8]             -- Inspect vector registers (int + TF36 float)",
                "  dis|u [addr|lbl] [count]   -- Disassemble words with UE heptavintimal codes",
                "  mem|x <addr> [cnt] [fmt]   -- Memory dump: dec | hept | trits | tf36 | db36 | obb729",
                "  istack                     -- Inspect Cray 27-word Instruction Stack",
                "  set <reg|M[addr]> <val>    -- Patch register or memory word live",
                "  cpu <0..7>                 -- Switch focused C-Complex CPU",
                "  fault trit <addr> <0..41> [delta] | fault erasure <addr> <0..41>",
                "  fault tile <0..26> [reason] | cutover bank <0..80> | vsm | quit|q",
            ]

        if cmd in ("s", "step"):
            n = int(args[0]) if args else 1
            out: List[str] = []
            for _ in range(n):
                if self.cpu.halted:
                    out.append(f"CPU{self.cpu_id} halted (last_trap={self.cpu.last_trap}).")
                    break
                before_pc = self.cpu.pc
                out.append("EXEC " + self._format_pc_line(before_pc).strip())
                self.cpu.step()
                for w_addr, prev, cur in self._check_watchpoints():
                    out.append(f"WATCHPOINT HIT M[{w_addr}]: {prev} -> {cur}")
                    return out
            out.append("NEXT " + self._format_pc_line(self.cpu.pc).strip())
            return out

        if cmd in ("n", "next"):
            if self.cpu.halted:
                return [f"CPU{self.cpu_id} halted."]
            raw_w = self.machine.mem._words.get(self.cpu.pc, 0)
            dec = decode_word(raw_w)
            if len(dec) == 1 and dec[0].mnemonic == "CALL":
                ret_addr = self.cpu.pc + 1
                self.cpu.step()
                steps = 1
                while not self.cpu.halted and self.cpu.pc != ret_addr and steps < 50_000:
                    if self._hit_breakpoint() is not None:
                        return [f"BREAKPOINT HIT at {self.cpu.pc} (during step-over)", self._format_pc_line(self.cpu.pc)]
                    self.cpu.step()
                    steps += 1
                    hits = self._check_watchpoints()
                    if hits:
                        a, p, c = hits[0]
                        return [f"WATCHPOINT HIT M[{a}]: {p} -> {c}", self._format_pc_line(self.cpu.pc)]
                return [f"Stepped over CALL in {steps} steps.", self._format_pc_line(self.cpu.pc)]
            return self.execute_line("step 1")

        if cmd in ("c", "cont", "continue"):
            max_steps = int(args[0]) if args else 100_000
            steps = 0
            while not self.cpu.halted and steps < max_steps:
                if steps > 0:
                    bp = self._hit_breakpoint()
                    if bp is not None:
                        return [
                            f"BREAKPOINT HIT at {bp.addr}" + (f" ({bp.condition})" if bp.condition else "") + f" after {steps} steps",
                            self._format_pc_line(self.cpu.pc),
                        ]
                self.cpu.step()
                steps += 1
                hits = self._check_watchpoints()
                if hits:
                    lines = [f"WATCHPOINT HIT M[{a}]: {p} -> {c}" for a, p, c in hits]
                    lines.append(self._format_pc_line(self.cpu.pc))
                    return lines
            return [
                f"Stopped after {steps} steps (halted={self.cpu.halted}, cycles={self.cpu.cycles}, last_trap={self.cpu.last_trap}).",
                self._format_pc_line(self.cpu.pc),
            ]

        if cmd == "reset":
            self.cpu.pc = self.entry_pc
            self.cpu.halted = False
            self.cpu.last_trap = None
            return [f"CPU{self.cpu_id} reset to PC={self.entry_pc}", self._format_pc_line(self.cpu.pc)]

        if cmd in ("b", "break"):
            if not args:
                raise DebuggerError("Usage: break <addr|label> [if <cond>]")
            addr = self._resolve_addr(args[0])
            cond: Optional[str] = None
            if len(args) >= 2 and args[1].lower() == "if":
                cond = " ".join(args[2:])
                self._eval_condition(cond)  # Validate syntax immediately
            self.breakpoints[addr] = Breakpoint(addr=addr, condition=cond)
            return [f"Breakpoint set at {_fmt_target(addr, self.rev_labels)}" + (f" if {cond}" if cond else "")]

        if cmd in ("d", "del"):
            if not args:
                raise DebuggerError("Usage: del <addr|label>")
            addr = self._resolve_addr(args[0])
            removed = self.breakpoints.pop(addr, None)
            return [f"Removed breakpoint at {addr}" if removed else f"No breakpoint at {addr}"]

        if cmd == "bl":
            if not self.breakpoints:
                return ["(No breakpoints set)"]
            return [
                f"  {_fmt_target(bp.addr, self.rev_labels)}" + (f"  if {bp.condition}" if bp.condition else "")
                for bp in sorted(self.breakpoints.values(), key=lambda x: x.addr)
            ]

        if cmd in ("w", "watch"):
            if not args:
                raise DebuggerError("Usage: watch <addr|label>")
            addr = self._resolve_addr(args[0])
            cur = self.machine.mem._words.get(addr, 0)
            self.watchpoints[addr] = cur
            return [f"Watchpoint set on M[{addr}] (current={cur})"]

        if cmd == "unwatch":
            if not args:
                raise DebuggerError("Usage: unwatch <addr|label>")
            addr = self._resolve_addr(args[0])
            removed = self.watchpoints.pop(addr, None)
            return [f"Removed watchpoint on M[{addr}]" if removed is not None else f"No watchpoint at {addr}"]

        if cmd in ("r", "regs"):
            c = self.cpu
            c_sym = {1: "+1 (TRUE/POS)", 0: "0 (UNDECIDED/ZERO)", -1: "-1 (FALSE/NEG)"}[c.c]
            out = [
                f"=== CPU{self.cpu_id} [{self.source_title}] ===",
                f"  PC={c.pc}  C={c_sym}  VL={c.vl}  MODE={'SUP(-1)' if c.psw.mode == -1 else 'USR(+1)'}  HALTED={c.halted}",
                f"  CYCLES={c.cycles:,}  INSNS={c.instructions:,}  ISTACK={c.istack_hits}h/{c.istack_misses}m  LAST_TRAP={c.last_trap}",
                f"  PSW: ft={c.psw.ft} fu={c.psw.fu} ov={c.psw.ov} ie={c.psw.ie}  BASE={c.base} LIMIT={c.limit}",
            ]
            for i in range(0, 9, 3):
                row = "  " + "  ".join(
                    f"S{j}={c.s[j]:+12d} [{int_to_hept(c.s[j], 36)}]" for j in range(i, i + 3)
                )
                out.append(row)
            out.append("  " + "  ".join(f"A{j}={c.a[j]:+d}" for j in range(9)))
            return out

        if cmd in ("v", "vec"):
            regs = [int(args[0][1:])] if args else [0, 1, 2, 3]
            out = [f"=== Vector Registers (VL={self.cpu.vl}) ==="]
            for r in regs:
                vals = self.cpu.v[r][: self.cpu.vl]
                fvals = [round(tfloat_to_float(w, TF36), 4) for w in vals[:6]]
                out.append(f"  V{r} (first {min(6, len(vals))} of {len(vals)}): int={vals[:6]} | tf36={fvals}")
            return out

        if cmd in ("u", "dis"):
            start = self._resolve_addr(args[0]) if args else self.cpu.pc
            cnt = int(args[1]) if len(args) >= 2 else 10
            return [self._format_pc_line(start + i) for i in range(cnt)]

        if cmd in ("x", "mem"):
            if not args:
                raise DebuggerError("Usage: mem <addr|label> [count] [dec|hept|trits|tf36|db36|obb729]")
            start = self._resolve_addr(args[0])
            cnt = int(args[1]) if len(args) >= 2 else 8
            fmt = args[2].lower() if len(args) >= 3 else "dec"
            out = []
            if fmt == "obb729":
                words = [self.machine.mem.read(start + i, supervisor=True)[0] for i in range(cnt)]
                chars = []
                for tr in unpack_words_to_trytes(words):
                    if tr == 0:
                        break
                    chars.append(obb729_to_char(tr))
                return [f"M[{start}..{start + cnt - 1}] OBB-729: {''.join(chars)!r}"]
            for i in range(cnt):
                addr = start + i
                w, _ = self.machine.mem.read(addr, supervisor=True)
                if fmt == "hept":
                    s = int_to_hept(w, 36)
                elif fmt == "trits":
                    s = int_to_trit_str(w, 36)
                elif fmt == "tf36":
                    s = f"{tfloat_to_float(w, TF36):.8g} (raw={w})"
                elif fmt == "db36":
                    s = f"{ticks_to_db(w):+.3f} dB (ticks={w})"
                else:
                    s = f"{w:+d}  [{int_to_hept(w, 36)}]"
                out.append(f"  M[{addr:+8d}] = {s}")
            return out

        if cmd == "istack":
            c = self.cpu
            return [
                f"Cray 27-Word Instruction Stack: base={c._istack_base} cached={len(c._istack_slots)}/27 "
                f"hits={c.istack_hits} misses={c.istack_misses}"
            ]

        if cmd == "set":
            if len(args) != 2:
                raise DebuggerError("Usage: set <S1..S8|A1..A8|PC|VL|M[addr]> <val>")
            target = args[0].upper()
            val = int(args[1], 0)
            if target == "PC":
                self.cpu.pc = val
            elif target == "VL":
                self.cpu.vl = max(0, min(27, val))
            elif target.startswith("S") and target[1:].isdigit():
                self.cpu._set_s(int(target[1:]), val, set_c=False)
            elif target.startswith("A") and target[1:].isdigit():
                self.cpu._set_a(int(target[1:]), val)
            elif target.startswith("M[") and target.endswith("]"):
                addr = self._resolve_addr(target[2:-1])
                self.machine.mem.write(addr, val, supervisor=True)
            else:
                raise DebuggerError(f"Unsupported set target {target!r}")
            return [f"Set {target} = {val}"]

        if cmd == "cpu":
            if not args:
                return [f"Focused CPU: {self.cpu_id} (of 0..7)"]
            cid = int(args[0])
            if not (0 <= cid < 8):
                raise DebuggerError("CPU id must be in 0..7")
            self.cpu_id = cid
            return [f"Switched focus to CPU{self.cpu_id} (PC={self.cpu.pc})"]

        if cmd == "fault":
            if not args:
                raise DebuggerError("Usage: fault <trit|erasure|tile> ...")
            sub = args[0].lower()
            if sub == "trit" and len(args) >= 3:
                addr = self._resolve_addr(args[1])
                pos = int(args[2])
                delta = int(args[3]) if len(args) >= 4 else 1
                self.machine.mem.inject_trit_flip(addr, pos, delta)
                return [f"Injected physical trit flip (delta={delta:+d}) at M[{addr}] codeword pos {pos}"]
            if sub == "erasure" and len(args) >= 3:
                addr = self._resolve_addr(args[1])
                pos = int(args[2])
                self.machine.mem.inject_erasure(addr, pos)
                return [f"Injected UE-TD2000 (1,1) hardware erasure at M[{addr}] codeword pos {pos}"]
            if sub == "tile" and len(args) >= 2:
                lt = int(args[1])
                reason = args[2] if len(args) >= 3 else "DBG_INJECTED_ABFT"
                self.machine.tfabric.inject_tile_fault(lt, reason=reason)
                return [f"Armed T-Fabric fault on logical tile T{lt} ({reason}) for next TEXEC"]
            raise DebuggerError("Usage: fault trit <addr> <pos> [delta] | fault erasure <addr> <pos> | fault tile <id> [reason]")

        if cmd == "cutover" and len(args) >= 2 and args[0].lower() == "bank":
            lbank = int(args[1])
            old_p, new_p, scrubbed = self.machine.mem.scrub_and_cutover_bank(lbank)
            return [f"Ashby Bank Cutover: logical bank {lbank} (phys {old_p} -> spare {new_p}, {scrubbed} words scrubbed)"]

        if cmd == "vsm":
            snap = self.machine.telemetry_snapshot()
            vc = snap["v_complex"]
            tf = snap["t_fabric"]
            mem = snap["memory"]
            return [
                f"VSM health={vc['health_trit']:+d} alarms={vc['algedonic_alarms']} cutovers={len(vc['cutovers'])} | "
                f"T-Fabric spares={tf['hot_spares_remaining']}/3 ABFT={tf['abft_checks']} | "
                f"T-DRAM spare_banks={mem['spare_banks_remaining']}/9 SEC={mem['total_sec_corrections']} ERAS={mem['total_erasure_corrections']}"
            ]

        if cmd in ("q", "quit", "exit"):
            return ["QUIT"]

        raise DebuggerError(f"Unknown debugger command {cmd!r} (type help)")


def run_debug_script(
    dbg: TriadDebugger,
    script: str,
) -> List[str]:
    out: List[str] = []
    for raw in script.splitlines():
        s = raw.strip()
        if not s or s.startswith("#") or s.startswith(";"):
            continue
        out.append(f"{dbg.prompt}{s}")
        try:
            res = dbg.execute_line(s)
        except Exception as exc:
            out.append(f"  [ERROR] {exc}")
            continue
        if res == ["QUIT"]:
            break
        for ln in res:
            out.append("  " + ln)
    return out


def run_debug_repl(file_path: Optional[str] = None, cpu_id: int = 0) -> None:
    dbg = TriadDebugger(cpu_id=cpu_id)
    if file_path:
        p = Path(file_path)
        prog = dbg.load_source_file(p)
        print(f"Loaded {p.name}: {len(prog.words)} words at origin {prog.origin} ({len(prog.labels)} labels)")
    print("Duwamish-I (UE-1000) TRIAD-36 Hardware Debugger — type 'help' for commands, 'quit' to exit.")
    while True:
        try:
            raw = input(dbg.prompt)
        except (EOFError, KeyboardInterrupt):
            print("\nDebugger exited.")
            break
        try:
            res = dbg.execute_line(raw)
        except Exception as exc:
            print(f"  [ERROR] {exc}")
            continue
        if res == ["QUIT"]:
            break
        for ln in res:
            print("  " + ln)
