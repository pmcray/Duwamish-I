"""TRILOG-3 — Balanced-Ternary Three-Valued Prolog for Duwamish-I (UE-1000).

Historically grounded in Alain Colmerauer & Philippe Roussel's 1972 Aix-Marseille Prolog,
Carl Hewitt's MIT Micro-Planner (1969–71), I. J. Good's Bayesian Deciban weight of evidence,
and Duwamish-I's native Kleene three-valued logic (TRUE [+1] | UNDECIDED [0] | FALSE [-1]).

Hardware-Backed Execution on UE-1000 (Rev. 1.5):
  - Pre-loads native TRIAD-36 micro-kernels onto `machine.cpu0` (origin 4000) for:
      * 36-trit balanced arithmetic (`ADD`, `SUB`, `MUL`, `DIV`, `MOD`, `SHF`) backing `is/2`
      * 1-cycle Kleene 3-valued logic (`AND`, `OR`, `NEG`, `EQV`)
      * Good Deciban evidence accumulation & Wald 3-way verdict (`DADD`, `DLSE`, `DWALD`)
  - Mirrors clause/atom metadata into Tier 3a `TernaryMemory` (`TRILOG_KB_BASE = 180_000`)
  - Exposes Tier 2 `T-Fabric` Mode +3 pure-trit associative inner product via `tb1_match/3`
  - Supports full Robinson unification, SLD backtracking with cut (`!`), lists `[H|T]`,
    strong negation (`~head`), explicit undecided (`?head`), open-world `trit_eval/2`,
    Good Deciban weighted rules (`head @ +12db :- body.`) & `weigh/3`, `findall/3`,
    `assertz/1`, `retract/1`, `=..`, and interactive REPL (`python3 -m ue1000 trilog --repl`).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, Iterator, List, Optional, Sequence, Tuple, Union

import numpy as np

from .machine import UE1000Machine
from .ternary import (
    WORD_TRITS,
    char_to_obb729,
    int_to_hept,
    sign_trit,
    wrap,
)
from .tfloat import DECIBAN_TICKS_PER_DB, db_to_ticks, ticks_to_db
from .triad36 import AssembledProgram, assemble

TRILOG_KERNEL_ORIGIN = 4000
TRILOG_KB_BASE = 180_000

# Native TRIAD-36 micro-kernels executed on UE1000Machine.cpu0!
_TRILOG_HW_KERNELS_ASM = """
; Inputs: S1 = arg1, S2 = arg2, S3 = arg3 (when needed); Output: S4 (and C)
K_ADD:    ADD   S4, S1, S2        | NOP
          HLT
K_SUB:    SUB   S4, S1, S2        | NOP
          HLT
K_MUL:    MUL   S4, S1, S2        | NOP
          HLT
K_DIV:    DIV   S4, S1, S2        | NOP
          HLT
K_MOD:    MOD   S4, S1, S2        | NOP
          HLT
K_SHF:    SHF   S4, S1, S2        | NOP
          HLT
K_KAND:   AND   S4, S1, S2        | NOP
          HLT
K_KOR:    OR    S4, S1, S2        | NOP
          HLT
K_KNOT:   NEG   S4, S1            | NOP
          HLT
K_KEQV:   EQV   S4, S1, S2        | NOP
          HLT
K_DADD:   DADD  S4, S1, S2        | NOP
          HLT
K_DLSE:   DLSE  S4, S1, S2        | NOP
          HLT
K_DWALD:  DWALD S1, S2, #0        | SEL S4, S0, #8
          HLT
"""


class TrilogError(Exception):
    """Raised on TRILOG-3 parse, syntax, or runtime evaluation errors."""


class _CutSignal(Exception):
    """Internal control signal carrying the cut frame ID."""
    def __init__(self, cut_id: int) -> None:
        self.cut_id = cut_id


# ---------------------------------------------------------------------------
# Prolog Term Representation
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Var:
    name: str

    def __repr__(self) -> str:
        return self.name


@dataclass(frozen=True)
class Atom:
    name: str

    def __repr__(self) -> str:
        return self.name


@dataclass(frozen=True)
class Num:
    value: Union[int, float]

    def __repr__(self) -> str:
        return str(self.value)


@dataclass(frozen=True)
class Struct:
    functor: str
    args: Tuple["Term", ...]

    @property
    def arity(self) -> int:
        return len(self.args)

    def __repr__(self) -> str:
        return format_term(self)


Term = Union[Var, Atom, Num, Struct]
Subst = Dict[str, Term]

NIL_ATOM = Atom("[]")


def list_to_term(items: Sequence[Term], tail: Term = NIL_ATOM) -> Term:
    cur = tail
    for item in reversed(items):
        cur = Struct(".", (item, cur))
    return cur


def term_to_pylist(term: Term, subst: Optional[Subst] = None) -> Optional[List[Term]]:
    t = deref(term, subst) if subst is not None else term
    out: List[Term] = []
    while isinstance(t, Struct) and t.functor == "." and len(t.args) == 2:
        out.append(deref(t.args[0], subst) if subst is not None else t.args[0])
        t = deref(t.args[1], subst) if subst is not None else t.args[1]
    if t == NIL_ATOM:
        return out
    return None


def format_term(term: Term, subst: Optional[Subst] = None) -> str:
    t = deref(term, subst) if subst is not None else term
    if isinstance(t, Var):
        return t.name
    if isinstance(t, Num):
        return str(t.value)
    if isinstance(t, Atom):
        if t.name == "[]" or re.match(r"^[a-z][A-Za-z0-9_]*$", t.name):
            return t.name
        return f"'{t.name}'"
    if isinstance(t, Struct):
        if t.functor == "." and len(t.args) == 2:
            elems: List[str] = []
            cur: Term = t
            while isinstance(cur, Struct) and cur.functor == "." and len(cur.args) == 2:
                elems.append(format_term(cur.args[0], subst))
                cur = deref(cur.args[1], subst) if subst is not None else cur.args[1]
            if cur == NIL_ATOM:
                return "[" + ", ".join(elems) + "]"
            return "[" + ", ".join(elems) + " | " + format_term(cur, subst) + "]"
        if t.functor == "~" and len(t.args) == 1:
            return "~" + format_term(t.args[0], subst)
        return f"{t.functor}(" + ", ".join(format_term(a, subst) for a in t.args) + ")"
    return str(t)


# ---------------------------------------------------------------------------
# Clause Representation (Three-Valued + Good Deciban Evidence Weight)
# ---------------------------------------------------------------------------

@dataclass
class Clause:
    head: Term
    body: Tuple[Term, ...]
    polarity: int = 1        # +1 (TRUE), 0 (UNDECIDED ?head), -1 (FALSE ~head)
    evidence_db: Optional[float] = None  # Optional Good Deciban weight (@ ±Ndb)

    @property
    def key(self) -> Tuple[str, int, int]:
        if isinstance(self.head, Struct):
            return (self.head.functor, self.head.arity, self.polarity)
        if isinstance(self.head, Atom):
            return (self.head.name, 0, self.polarity)
        raise TrilogError(f"Invalid clause head: {self.head}")


# ---------------------------------------------------------------------------
# Lexer & Recursive-Descent Parser (Classic 1972 Prolog + Three-Valued Ops)
# ---------------------------------------------------------------------------

_TOKEN_RE = re.compile(
    r"""
    (?P<WS>\s+)
    | (?P<COMMENT>%[^\n]*)
    | (?P<BCOMMENT>/\*.*?\*/)
    | (?P<OP>:-|\?-|->|=:=|=\\=|==|\\==|=\.\.|\\=|\\\+|=<|>=|//|@|~|\?|!|\.|,|;|\||\(|\)|\[|\]|=|<|>|\+|-|\*)
    | (?P<FLOAT>\d+\.\d+)
    | (?P<INT>\d+)
    | (?P<QATOM>'(?:\\.|[^'\\])*')
    | (?P<STR>"(?:\\.|[^"\\])*")
    | (?P<VAR>[A-Z_][A-Za-z0-9_]*)
    | (?P<ATOM>[a-z][A-Za-z0-9_]*)
    """,
    re.VERBOSE | re.DOTALL,
)


@dataclass(frozen=True)
class _Tok:
    kind: str
    val: str
    pos: int


def _tokenize(src: str) -> List[_Tok]:
    toks: List[_Tok] = []
    pos = 0
    n = len(src)
    while pos < n:
        m = _TOKEN_RE.match(src, pos)
        if not m:
            snippet = src[pos : pos + 20]
            raise TrilogError(f"Unexpected character at pos {pos}: {snippet!r}")
        kind = m.lastgroup or ""
        val = m.group()
        pos = m.end()
        if kind in ("WS", "COMMENT", "BCOMMENT"):
            continue
        toks.append(_Tok(kind, val, m.start()))
    return toks


class _Parser:
    def __init__(self, toks: List[_Tok]) -> None:
        self.toks = toks
        self.i = 0
        self._anon_counter = 0

    def peek(self, off: int = 0) -> Optional[_Tok]:
        idx = self.i + off
        return self.toks[idx] if 0 <= idx < len(self.toks) else None

    def match(self, val: str) -> bool:
        t = self.peek()
        if t is not None and t.val == val:
            self.i += 1
            return True
        return False

    def expect(self, val: str) -> _Tok:
        t = self.peek()
        if t is None or t.val != val:
            got = t.val if t else "EOF"
            raise TrilogError(f"Expected {val!r}, got {got!r}")
        self.i += 1
        return t

    def parse_program(self) -> Tuple[List[Clause], List[Term], List[Term]]:
        """Parse complete program -> (clauses, directives, queries)."""
        clauses: List[Clause] = []
        directives: List[Term] = []
        queries: List[Term] = []

        while self.peek() is not None:
            t = self.peek()
            assert t is not None
            if t.val == "?-":
                self.i += 1
                goal = self.parse_expr()
                self.expect(".")
                queries.append(goal)
                continue
            if t.val == ":-":
                self.i += 1
                goal = self.parse_expr()
                self.expect(".")
                directives.append(goal)
                continue

            # Clause head: optional `~` (strong FALSE -1) or `?` (explicit UNDECIDED 0)
            polarity = 1
            if t.val == "~":
                polarity = -1
                self.i += 1
            elif t.val == "?":
                polarity = 0
                self.i += 1

            head = self.parse_primary_callable()
            # Optional Good Deciban weight annotation: `@ +12db` or `@ -9.5db`
            ev_db: Optional[float] = None
            if self.match("@"):
                sign = 1.0
                if self.match("+"):
                    sign = 1.0
                elif self.match("-"):
                    sign = -1.0
                nt = self.peek()
                if nt is None or nt.kind not in ("INT", "FLOAT"):
                    raise TrilogError("Expected numeric deciban weight after '@'")
                self.i += 1
                ev_db = sign * float(nt.val)
                # Optional trailing `db` unit atom
                ut = self.peek()
                if ut is not None and ut.kind == "ATOM" and ut.val.lower() == "db":
                    self.i += 1

            body_terms: Tuple[Term, ...] = ()
            if self.match(":-"):
                body_expr = self.parse_expr()
                body_terms = _flatten_conj(body_expr)
            self.expect(".")
            clauses.append(Clause(head=head, body=body_terms, polarity=polarity, evidence_db=ev_db))

        return clauses, directives, queries

    def parse_single_query(self) -> Term:
        if self.match("?-"):
            pass
        expr = self.parse_expr()
        self.match(".")
        return expr

    def parse_expr(self) -> Term:
        return self.parse_disj()

    def parse_disj(self) -> Term:
        left = self.parse_if_then()
        while self.match(";"):
            right = self.parse_if_then()
            left = Struct(";", (left, right))
        return left

    def parse_if_then(self) -> Term:
        left = self.parse_conj()
        if self.match("->"):
            right = self.parse_conj()
            return Struct("->", (left, right))
        return left

    def parse_conj(self) -> Term:
        left = self.parse_neg_goal()
        while self.match(","):
            right = self.parse_neg_goal()
            left = Struct(",", (left, right))
        return left

    def parse_neg_goal(self) -> Term:
        if self.match("\\+"):
            return Struct("\\+", (self.parse_neg_goal(),))
        if self.match("~"):
            return Struct("~", (self.parse_neg_goal(),))
        return self.parse_rel()

    def parse_rel(self) -> Term:
        left = self.parse_add()
        t = self.peek()
        if t is not None and (
            t.val in ("=", "\\=", "==", "\\==", "=:=", "=\\=", "<", "=<", ">", ">=", "=..")
            or (t.kind == "ATOM" and t.val == "is")
        ):
            op = t.val
            self.i += 1
            right = self.parse_add()
            return Struct(op, (left, right))
        return left

    def parse_add(self) -> Term:
        left = self.parse_mul()
        while True:
            t = self.peek()
            if t is not None and t.val in ("+", "-"):
                self.i += 1
                right = self.parse_mul()
                left = Struct(t.val, (left, right))
            else:
                break
        return left

    def parse_mul(self) -> Term:
        left = self.parse_unary()
        while True:
            t = self.peek()
            if t is not None and (t.val in ("*", "//") or (t.kind == "ATOM" and t.val == "mod")):
                op = t.val
                self.i += 1
                right = self.parse_unary()
                left = Struct(op, (left, right))
            else:
                break
        return left

    def parse_unary(self) -> Term:
        t = self.peek()
        if t is not None and t.val == "-":
            self.i += 1
            operand = self.parse_unary()
            if isinstance(operand, Num):
                return Num(-operand.value)
            return Struct("-", (Num(0), operand))
        if t is not None and t.val == "+":
            self.i += 1
            return self.parse_unary()
        return self.parse_primary()

    def parse_primary_callable(self) -> Term:
        t = self.parse_primary()
        if not isinstance(t, (Atom, Struct)):
            raise TrilogError(f"Expected callable predicate head, got {t!r}")
        return t

    def parse_primary(self) -> Term:
        t = self.peek()
        if t is None:
            raise TrilogError("Unexpected end of input")

        if t.val == "!":
            self.i += 1
            return Atom("!")

        if t.val == "(":
            self.i += 1
            e = self.parse_expr()
            self.expect(")")
            return e

        if t.val == "[":
            self.i += 1
            if self.match("]"):
                return NIL_ATOM
            items: List[Term] = [self.parse_neg_goal()]
            while self.match(","):
                items.append(self.parse_neg_goal())
            tail: Term = NIL_ATOM
            if self.match("|"):
                tail = self.parse_neg_goal()
            self.expect("]")
            return list_to_term(items, tail)

        if t.kind == "INT":
            self.i += 1
            return Num(int(t.val))

        if t.kind == "FLOAT":
            self.i += 1
            return Num(float(t.val))

        if t.kind == "VAR":
            self.i += 1
            if t.val == "_":
                self._anon_counter += 1
                return Var(f"__{self._anon_counter}")
            return Var(t.val)

        if t.kind == "STR":
            self.i += 1
            raw = t.val[1:-1].replace('\\"', '"').replace("\\n", "\n")
            return Atom(raw)

        if t.kind in ("ATOM", "QATOM"):
            self.i += 1
            name = t.val[1:-1].replace("\\'", "'") if t.kind == "QATOM" else t.val
            if self.match("("):
                args: List[Term] = [self.parse_neg_goal()]
                while self.match(","):
                    args.append(self.parse_neg_goal())
                self.expect(")")
                return Struct(name, tuple(args))
            return Atom(name)

        raise TrilogError(f"Unexpected token {t.val!r} at pos {t.pos}")


def _flatten_conj(term: Term) -> Tuple[Term, ...]:
    if isinstance(term, Struct) and term.functor == "," and len(term.args) == 2:
        return _flatten_conj(term.args[0]) + _flatten_conj(term.args[1])
    return (term,)


# ---------------------------------------------------------------------------
# Robinson Unification & Variable Freshening
# ---------------------------------------------------------------------------

def deref(term: Term, subst: Subst) -> Term:
    seen = set()
    cur = term
    while isinstance(cur, Var) and cur.name in subst and cur.name not in seen:
        seen.add(cur.name)
        cur = subst[cur.name]
    return cur


def deep_resolve(term: Term, subst: Subst) -> Term:
    t = deref(term, subst)
    if isinstance(t, Struct):
        return Struct(t.functor, tuple(deep_resolve(a, subst) for a in t.args))
    return t


def unify(t1: Term, t2: Term, subst: Subst) -> Optional[Subst]:
    a = deref(t1, subst)
    b = deref(t2, subst)
    if a == b:
        return subst
    if isinstance(a, Var):
        ns = dict(subst)
        ns[a.name] = b
        return ns
    if isinstance(b, Var):
        ns = dict(subst)
        ns[b.name] = a
        return ns
    if isinstance(a, Struct) and isinstance(b, Struct) and a.functor == b.functor and a.arity == b.arity:
        cur: Optional[Subst] = subst
        for x, y in zip(a.args, b.args):
            if cur is None:
                return None
            cur = unify(x, y, cur)
        return cur
    return None


def _collect_vars(term: Term, out: List[str]) -> None:
    if isinstance(term, Var):
        if not term.name.startswith("__") and term.name not in out:
            out.append(term.name)
    elif isinstance(term, Struct):
        for a in term.args:
            _collect_vars(a, out)


def _rename_term(term: Term, suffix: str, mapping: Dict[str, Var]) -> Term:
    if isinstance(term, Var):
        if term.name not in mapping:
            mapping[term.name] = Var(f"{term.name}#{suffix}")
        return mapping[term.name]
    if isinstance(term, Struct):
        return Struct(term.functor, tuple(_rename_term(a, suffix, mapping) for a in term.args))
    return term


def _rename_clause(clause: Clause, gen_id: int) -> Clause:
    mp: Dict[str, Var] = {}
    suf = str(gen_id)
    return Clause(
        head=_rename_term(clause.head, suf, mp),
        body=tuple(_rename_term(g, suf, mp) for g in clause.body),
        polarity=clause.polarity,
        evidence_db=clause.evidence_db,
    )


# ---------------------------------------------------------------------------
# TRILOG-3 Execution Engine Backed by UE-1000 Hardware
# ---------------------------------------------------------------------------

@dataclass
class TrilogQueryResult:
    query_str: str
    solutions: List[Dict[str, str]]
    verdict_trit: int          # +1 TRUE, 0 UNDECIDED, -1 FALSE
    output: List[str] = field(default_factory=list)


@dataclass
class TrilogRunResult:
    queries: List[TrilogQueryResult]
    output: List[str]
    inferences: int
    hw_alu_calls: int
    tfabric_calls: int
    cpu_cycles: int


class TrilogEngine:
    """Hardware-backed Three-Valued Prolog & Bayesian Deciban Inference Engine."""

    def __init__(self, machine: Optional[UE1000Machine] = None) -> None:
        self.machine = machine if machine is not None else UE1000Machine()
        self.clauses: List[Clause] = []
        self.threshold_db: float = 20.0
        self._gen_id: int = 0
        self._cut_id: int = 0
        self._max_depth: int = 250

        self.inferences: int = 0
        self.hw_alu_calls: int = 0
        self.tfabric_calls: int = 0
        self._output_buf: List[str] = []

        # Assemble & load native TRIAD-36 hardware micro-kernels onto CPU 0!
        self._kernel_prog: AssembledProgram = assemble(_TRILOG_HW_KERNELS_ASM, origin=TRILOG_KERNEL_ORIGIN)
        for addr, word in self._kernel_prog.words.items():
            self.machine.mem.write(addr, word, supervisor=True)
        self._kb_word_cursor: int = TRILOG_KB_BASE

    def _call_hw_kernel(self, label: str, s1: int, s2: int = 0) -> int:
        """Invoke a native TRIAD-36 micro-kernel on machine.cpu0."""
        cpu = self.machine.cpu0
        cpu.psw.mode = -1
        cpu.pc = self._kernel_prog.labels[label]
        cpu.halted = False
        cpu.s[1] = wrap(s1, WORD_TRITS)
        cpu.s[2] = wrap(s2, WORD_TRITS)
        cpu.run(max_steps=16)
        self.hw_alu_calls += 1
        return cpu.s[4]

    def _mirror_clause_to_tdram(self, clause: Clause) -> None:
        """Mirror clause signature & polarity into Tier 3a T-DRAM knowledge store."""
        functor, arity, pol = clause.key
        sig_hash = sum((i + 1) * ord(ch) for i, ch in enumerate(functor)) % 19_683
        tag_word = pol * (3**30) + arity * (3**24) + sig_hash
        self.machine.mem.write(self._kb_word_cursor, tag_word, supervisor=True)
        self._kb_word_cursor += 1

    def add_clause(self, clause: Clause, front: bool = False) -> None:
        if front:
            self.clauses.insert(0, clause)
        else:
            self.clauses.append(clause)
        self._mirror_clause_to_tdram(clause)

    def consult(self, source: str) -> TrilogRunResult:
        """Load clauses, run directives, and execute all embedded `?-` queries."""
        toks = _tokenize(source)
        clauses, directives, queries = _Parser(toks).parse_program()
        for cl in clauses:
            self.add_clause(cl)

        self._output_buf = []
        for d in directives:
            for _ in self._solve(d, {}, 0):
                break

        q_results: List[TrilogQueryResult] = []
        for q in queries:
            q_results.append(self.query_term(q))

        return TrilogRunResult(
            queries=q_results,
            output=list(self._output_buf),
            inferences=self.inferences,
            hw_alu_calls=self.hw_alu_calls,
            tfabric_calls=self.tfabric_calls,
            cpu_cycles=self.machine.cpu0.cycles,
        )

    def query(self, query_str: str, limit: int = 32) -> TrilogQueryResult:
        toks = _tokenize(query_str)
        term = _Parser(toks).parse_single_query()
        return self.query_term(term, limit=limit)

    def query_term(self, goal: Term, limit: int = 32) -> TrilogQueryResult:
        q_vars: List[str] = []
        _collect_vars(goal, q_vars)
        before_out = len(self._output_buf)

        solutions: List[Dict[str, str]] = []
        for subst in self._solve(goal, {}, 0):
            sol = {v: format_term(Var(v), subst) for v in q_vars}
            solutions.append(sol)
            if len(solutions) >= limit:
                break

        # Open-world Kleene 3-valued verdict for the query:
        # +1 if provable, -1 if strong negation ~goal is provable, 0 if UNDECIDED!
        if solutions:
            verdict = 1
        else:
            refuted = any(True for _ in self._solve_polarity(goal, {}, 0, polarity=-1))
            verdict = -1 if refuted else 0

        return TrilogQueryResult(
            query_str=format_term(goal),
            solutions=solutions,
            verdict_trit=verdict,
            output=self._output_buf[before_out:],
        )

    # ------------------------------------------------------------------
    # Hardware-Backed Arithmetic Evaluator (`is/2`)
    # ------------------------------------------------------------------

    def _eval_arith(self, term: Term, subst: Subst) -> Union[int, float]:
        t = deref(term, subst)
        if isinstance(t, Num):
            return t.value
        if isinstance(t, Struct):
            f = t.functor
            if f == "abs" and t.arity == 1:
                return abs(self._eval_arith(t.args[0], subst))
            if f == "sign" and t.arity == 1:
                v = self._eval_arith(t.args[0], subst)
                return sign_trit(int(v)) if isinstance(v, int) else (1 if v > 0 else (-1 if v < 0 else 0))
            if t.arity == 2:
                a = self._eval_arith(t.args[0], subst)
                b = self._eval_arith(t.args[1], subst)
                if isinstance(a, int) and isinstance(b, int):
                    if f == "+":
                        return self._call_hw_kernel("K_ADD", a, b)
                    if f == "-":
                        return self._call_hw_kernel("K_SUB", a, b)
                    if f == "*":
                        return self._call_hw_kernel("K_MUL", a, b)
                    if f == "//":
                        if b == 0:
                            raise TrilogError("Division by zero in //")
                        return self._call_hw_kernel("K_DIV", a, b)
                    if f == "mod":
                        if b == 0:
                            raise TrilogError("Modulo by zero")
                        return self._call_hw_kernel("K_MOD", a, b)
                    if f == "tshf":
                        return self._call_hw_kernel("K_SHF", a, b)
                if f == "+":
                    return a + b
                if f == "-":
                    return a - b
                if f == "*":
                    return a * b
                if f == "//":
                    return int(a // b)
                if f == "mod":
                    return a % b
        raise TrilogError(f"Cannot evaluate arithmetic expression: {format_term(t, subst)}")

    # ------------------------------------------------------------------
    # Core SLD + Three-Valued Kleene Resolution Engine
    # ------------------------------------------------------------------

    def _solve(self, goal: Term, subst: Subst, depth: int) -> Iterator[Subst]:
        if depth > self._max_depth:
            return
        g = deref(goal, subst)
        self.inferences += 1

        # Conjunction (A, B)
        if isinstance(g, Struct) and g.functor == "," and g.arity == 2:
            for s1 in self._solve(g.args[0], subst, depth + 1):
                yield from self._solve(g.args[1], s1, depth + 1)
            return

        # Disjunction (A ; B) and If-Then-Else ((C -> T) ; E)
        if isinstance(g, Struct) and g.functor == ";" and g.arity == 2:
            left, right = g.args
            if isinstance(left, Struct) and left.functor == "->" and left.arity == 2:
                matched = False
                for s1 in self._solve(left.args[0], subst, depth + 1):
                    matched = True
                    yield from self._solve(left.args[1], s1, depth + 1)
                    break
                if not matched:
                    yield from self._solve(right, subst, depth + 1)
                return
            yield from self._solve(left, subst, depth + 1)
            yield from self._solve(right, subst, depth + 1)
            return

        if isinstance(g, Struct) and g.functor == "->" and g.arity == 2:
            for s1 in self._solve(g.args[0], subst, depth + 1):
                yield from self._solve(g.args[1], s1, depth + 1)
                break
            return

        # Cut (`!`)
        if g == Atom("!"):
            yield subst
            raise _CutSignal(self._cut_id)

        # Atoms: true, fail, false, undecided
        if g == Atom("true"):
            yield subst
            return
        if g in (Atom("fail"), Atom("false"), Atom("undecided")):
            return
        if g == Atom("nl"):
            self._output_buf.append("")
            yield subst
            return

        # Strong Negation Goal: `~P` resolves against `-1` polarity clauses!
        if isinstance(g, Struct) and g.functor == "~" and g.arity == 1:
            yield from self._solve_polarity(g.args[0], subst, depth + 1, polarity=-1)
            return

        # Negation-as-Failure (`\+ P`)
        if isinstance(g, Struct) and g.functor == "\\+" and g.arity == 1:
            if not any(True for _ in self._solve(g.args[0], subst, depth + 1)):
                yield subst
            return

        # Built-in Predicates
        if isinstance(g, Struct):
            handled, gen = self._try_builtin(g, subst, depth)
            if handled:
                yield from gen
                return

        # User-defined positive (+1) clauses
        yield from self._solve_polarity(g, subst, depth + 1, polarity=1)

    def _solve_polarity(self, goal: Term, subst: Subst, depth: int, polarity: int) -> Iterator[Subst]:
        g = deref(goal, subst)
        if isinstance(g, Struct):
            key = (g.functor, g.arity, polarity)
        elif isinstance(g, Atom):
            key = (g.name, 0, polarity)
        else:
            return

        my_cut_id = self._cut_id + 1
        prev_cut_id = self._cut_id
        self._cut_id = my_cut_id
        try:
            for clause in list(self.clauses):
                if clause.key != key:
                    continue
                self._gen_id += 1
                fresh = _rename_clause(clause, self._gen_id)
                s1 = unify(g, fresh.head, subst)
                if s1 is None:
                    continue
                if not fresh.body:
                    yield s1
                else:
                    try:
                        yield from self._solve_list(fresh.body, s1, depth + 1)
                    except _CutSignal as cs:
                        if cs.cut_id == my_cut_id:
                            return
                        raise
        finally:
            self._cut_id = prev_cut_id

    def _solve_list(self, goals: Sequence[Term], subst: Subst, depth: int) -> Iterator[Subst]:
        if not goals:
            yield subst
            return
        first, rest = goals[0], goals[1:]
        for s1 in self._solve(first, subst, depth):
            yield from self._solve_list(rest, s1, depth)

    def _try_builtin(self, g: Struct, subst: Subst, depth: int) -> Tuple[bool, Iterator[Subst]]:
        f, a = g.functor, g.args

        def _empty() -> Iterator[Subst]:
            return iter(())

        def _once(ns: Optional[Subst]) -> Iterator[Subst]:
            return iter((ns,)) if ns is not None else iter(())

        # Unification & structural equality
        if f == "=" and len(a) == 2:
            return True, _once(unify(a[0], a[1], subst))
        if f == "\\=" and len(a) == 2:
            return True, _once(subst if unify(a[0], a[1], subst) is None else None)
        if f == "==" and len(a) == 2:
            return True, _once(subst if deep_resolve(a[0], subst) == deep_resolve(a[1], subst) else None)
        if f == "\\==" and len(a) == 2:
            return True, _once(subst if deep_resolve(a[0], subst) != deep_resolve(a[1], subst) else None)

        # Arithmetic `is` & numeric comparisons
        if f == "is" and len(a) == 2:
            val = self._eval_arith(a[1], subst)
            return True, _once(unify(a[0], Num(val), subst))
        if f in ("=:=", "=\\=", "<", "=<", ">", ">=") and len(a) == 2:
            lv = self._eval_arith(a[0], subst)
            rv = self._eval_arith(a[1], subst)
            ok = {
                "=:=": lv == rv, "=\\=": lv != rv, "<": lv < rv,
                "=<": lv <= rv, ">": lv > rv, ">=": lv >= rv,
            }[f]
            return True, _once(subst if ok else None)

        # Hardware Kleene 3-Valued Logic Builtins (executing on UE-1000 CComplexCPU!)
        if f in ("kleene_and", "kleene_or", "kleene_eqv") and len(a) == 3:
            v1 = int(self._eval_arith(a[0], subst))
            v2 = int(self._eval_arith(a[1], subst))
            kmap = {"kleene_and": "K_KAND", "kleene_or": "K_KOR", "kleene_eqv": "K_KEQV"}
            res = self._call_hw_kernel(kmap[f], v1, v2)
            return True, _once(unify(a[2], Num(res), subst))
        if f == "kleene_not" and len(a) == 2:
            v1 = int(self._eval_arith(a[0], subst))
            res = self._call_hw_kernel("K_KNOT", v1)
            return True, _once(unify(a[1], Num(res), subst))

        # Three-Valued Open-World Truth Evaluation: trit_eval(Goal, Trit)
        # +1 if Goal provable, -1 if ~Goal provable, 0 if ?Goal or neither (or both = contradiction -> 0)!
        if f == "trit_eval" and len(a) == 2:
            target = deep_resolve(a[0], subst)
            pos = any(True for _ in self._solve_polarity(target, subst, depth + 1, polarity=1))
            neg = any(True for _ in self._solve_polarity(target, subst, depth + 1, polarity=-1))
            if pos and not neg:
                tr = 1
            elif neg and not pos:
                tr = -1
            else:
                tr = 0  # UNDECIDED (unknown, explicitly ?head, or unresolved contradiction!)
            return True, _once(unify(a[1], Num(tr), subst))

        # Three-way trichotomy branch: sign3(Expr, NegGoal, ZeroGoal, PosGoal)
        if f == "sign3" and len(a) == 4:
            v = self._eval_arith(a[0], subst)
            tr = 1 if v > 0 else (-1 if v < 0 else 0)
            chosen = a[1] if tr < 0 else (a[2] if tr == 0 else a[3])
            return True, self._solve(chosen, subst, depth + 1)

        # Good Bayesian Deciban Threshold & Hardware Evidence Weighing!
        if f == "threshold" and len(a) == 1:
            t_arg = deref(a[0], subst)
            if isinstance(t_arg, Var):
                return True, _once(unify(t_arg, Num(self.threshold_db), subst))
            self.threshold_db = float(self._eval_arith(t_arg, subst))
            return True, _once(subst)

        if f == "weigh" and len(a) == 3:
            # Accumulate all matching weighted clauses for Goal via hardware DADD & DWALD!
            target = deep_resolve(a[0], subst)
            if isinstance(target, Struct):
                fun, ari = target.functor, target.arity
            elif isinstance(target, Atom):
                fun, ari = target.name, 0
            else:
                return True, _empty()

            total_ticks = 0
            for clause in list(self.clauses):
                cf, ca, pol = clause.key
                if cf != fun or ca != ari:
                    continue
                self._gen_id += 1
                fresh = _rename_clause(clause, self._gen_id)
                s1 = unify(target, fresh.head, subst)
                if s1 is None:
                    continue
                # Check body holds (at least once)
                if fresh.body and not any(True for _ in self._solve_list(fresh.body, s1, depth + 1)):
                    continue
                if clause.evidence_db is not None:
                    delta_ticks = db_to_ticks(clause.evidence_db)
                else:
                    # Unweighted crisp fact/rule contributes ±threshold_db (or 0 for ?head)
                    delta_ticks = db_to_ticks(pol * self.threshold_db)
                total_ticks = self._call_hw_kernel("K_DADD", total_ticks, delta_ticks)

            thr_ticks = db_to_ticks(self.threshold_db)
            verdict = self._call_hw_kernel("K_DWALD", total_ticks, thr_ticks)
            db_val = round(ticks_to_db(total_ticks), 2)
            s_out = unify(a[1], Num(verdict), subst)
            if s_out is None:
                return True, _empty()
            return True, _once(unify(a[2], Num(db_val), s_out))

        # Tier 2 T-Fabric Mode +3 Pure-Trit Associative Inner Product: tb1_match(QList, KList, Score)
        if f == "tb1_match" and len(a) == 3:
            ql = term_to_pylist(a[0], subst)
            kl = term_to_pylist(a[1], subst)
            if ql is None or kl is None or len(ql) != len(kl):
                return True, _empty()
            q_arr = np.array([[int(self._eval_arith(x, subst)) for x in ql]], dtype=np.float64)
            k_arr = np.array([[int(self._eval_arith(x, subst)) for x in kl]], dtype=np.int8)
            scores, _ = self.machine.tfabric.assoc_tb1(q_arr, k_arr)
            self.tfabric_calls += 1
            return True, _once(unify(a[2], Num(int(scores[0, 0])), subst))

        # Classic List Builtins (member/2, append/3, length/2, reverse/2)
        if f == "member" and len(a) == 2:
            def _gen_member() -> Iterator[Subst]:
                cur = deref(a[1], subst)
                while isinstance(cur, Struct) and cur.functor == "." and cur.arity == 2:
                    ns = unify(a[0], cur.args[0], subst)
                    if ns is not None:
                        yield ns
                    cur = deref(cur.args[1], subst)
            return True, _gen_member()

        if f == "append" and len(a) == 3:
            def _gen_append() -> Iterator[Subst]:
                l1 = term_to_pylist(a[0], subst)
                l2 = term_to_pylist(a[1], subst)
                l3 = term_to_pylist(a[2], subst)
                if l1 is not None:
                    # Forward append
                    combined = list_to_term(l1, deref(a[1], subst))
                    ns = unify(combined, a[2], subst)
                    if ns is not None:
                        yield ns
                elif l3 is not None:
                    # Split l3 in all len(l3)+1 ways!
                    for k in range(len(l3) + 1):
                        s1 = unify(a[0], list_to_term(l3[:k]), subst)
                        if s1 is not None:
                            s2 = unify(a[1], list_to_term(l3[k:]), s1)
                            if s2 is not None:
                                yield s2
            return True, _gen_append()

        if f == "length" and len(a) == 2:
            lst = term_to_pylist(a[0], subst)
            if lst is not None:
                return True, _once(unify(a[1], Num(len(lst)), subst))
            n_term = deref(a[1], subst)
            if isinstance(n_term, Num) and isinstance(n_term.value, int) and n_term.value >= 0:
                self._gen_id += 1
                vars_lst = [Var(f"_L{self._gen_id}_{k}") for k in range(n_term.value)]
                return True, _once(unify(a[0], list_to_term(vars_lst), subst))
            return True, _empty()

        if f == "reverse" and len(a) == 2:
            lst = term_to_pylist(a[0], subst)
            if lst is not None:
                return True, _once(unify(a[1], list_to_term(list(reversed(lst))), subst))
            return True, _empty()

        # Meta-predicate: findall(Template, Goal, Bag)
        if f == "findall" and len(a) == 3:
            bag: List[Term] = []
            for s1 in self._solve(a[1], subst, depth + 1):
                bag.append(deep_resolve(a[0], s1))
            return True, _once(unify(a[2], list_to_term(bag), subst))

        # Dynamic KB: assertz/1, asserta/1, retract/1
        if f in ("assertz", "asserta") and len(a) == 1:
            t = deep_resolve(a[0], subst)
            pol = 1
            if isinstance(t, Struct) and t.functor == "~" and t.arity == 1:
                pol = -1
                t = t.args[0]
            self.add_clause(Clause(head=t, body=(), polarity=pol), front=(f == "asserta"))
            return True, _once(subst)

        if f == "retract" and len(a) == 1:
            t = deep_resolve(a[0], subst)
            pol = 1
            if isinstance(t, Struct) and t.functor == "~" and t.arity == 1:
                pol = -1
                t = t.args[0]
            for idx, cl in enumerate(self.clauses):
                if cl.polarity != pol:
                    continue
                s1 = unify(t, cl.head, subst)
                if s1 is not None:
                    self.clauses.pop(idx)
                    return True, _once(s1)
            return True, _empty()

        # Type & structure inspection
        if f == "atom" and len(a) == 1:
            return True, _once(subst if isinstance(deref(a[0], subst), Atom) else None)
        if f == "integer" and len(a) == 1:
            v = deref(a[0], subst)
            return True, _once(subst if isinstance(v, Num) and isinstance(v.value, int) else None)
        if f == "number" and len(a) == 1:
            return True, _once(subst if isinstance(deref(a[0], subst), Num) else None)
        if f == "var" and len(a) == 1:
            return True, _once(subst if isinstance(deref(a[0], subst), Var) else None)
        if f == "nonvar" and len(a) == 1:
            return True, _once(subst if not isinstance(deref(a[0], subst), Var) else None)
        if f == "compound" and len(a) == 1:
            return True, _once(subst if isinstance(deref(a[0], subst), Struct) else None)
        if f == "=.." and len(a) == 2:
            lhs = deref(a[0], subst)
            if isinstance(lhs, Struct):
                lst_t = list_to_term([Atom(lhs.functor), *lhs.args])
                return True, _once(unify(a[1], lst_t, subst))
            if isinstance(lhs, (Atom, Num)):
                return True, _once(unify(a[1], list_to_term([lhs]), subst))
            rhs = term_to_pylist(a[1], subst)
            if rhs and isinstance(rhs[0], Atom):
                built: Term = rhs[0] if len(rhs) == 1 else Struct(rhs[0].name, tuple(rhs[1:]))
                return True, _once(unify(a[0], built, subst))
            return True, _empty()

        # I/O & UE-1000 Encodings
        if f in ("write", "writeln") and len(a) == 1:
            txt = format_term(a[0], subst)
            if txt.startswith("'") and txt.endswith("'") and len(txt) >= 2:
                txt = txt[1:-1]
            self._output_buf.append(txt)
            return True, _once(subst)
        if f == "format_hept" and len(a) == 2:
            v = int(self._eval_arith(a[0], subst))
            return True, _once(unify(a[1], Atom(int_to_hept(v, 36)), subst))
        if f == "obb_codes" and len(a) == 2:
            t = deref(a[0], subst)
            if isinstance(t, Atom):
                codes = [Num(char_to_obb729(ch)) for ch in t.name]
                return True, _once(unify(a[1], list_to_term(codes), subst))
            return True, _empty()

        return False, _empty()


def run_trilog(source: str, machine: Optional[UE1000Machine] = None) -> TrilogRunResult:
    """Consult a TRILOG-3 program and execute all embedded `?-` queries."""
    eng = TrilogEngine(machine=machine)
    return eng.consult(source)


def run_trilog_repl(file_path: Optional[str] = None) -> None:
    """Start an interactive TRILOG-3 (Balanced-Ternary Prolog) REPL."""
    eng = TrilogEngine()
    if file_path:
        from pathlib import Path
        res = eng.consult(Path(file_path).read_text(encoding="utf-8"))
        print(f"Consulted {file_path} ({len(eng.clauses)} clauses loaded).")
        for ln in res.output:
            print("  " + ln)
    print("Duwamish-I (UE-1000) TRILOG-3 (1972 Marseille Prolog + Kleene 3-Valued Logic)")
    print("Enter queries (e.g. `append([1,2], [3,4], X).`), clauses, or `halt.` to exit.")
    while True:
        try:
            raw = input("?- ")
        except (EOFError, KeyboardInterrupt):
            print("\nHalt.")
            break
        s = raw.strip()
        if not s:
            continue
        if s in ("halt", "halt.", "quit", "quit."):
            break
        try:
            if ":-" in s and not s.startswith("?-"):
                eng.consult(s if s.endswith(".") else s + ".")
                print("  Clause asserted.")
                continue
            qr = eng.query(s)
            for ln in qr.output:
                print("  " + ln)
            v_lbl = {1: "TRUE (+1)", 0: "UNDECIDED (0)", -1: "FALSE (-1)"}[qr.verdict_trit]
            if not qr.solutions:
                print(f"  {v_lbl}.")
            else:
                for sol in qr.solutions:
                    if sol:
                        print("  " + ", ".join(f"{k} = {v}" for k, v in sol.items()) + f"  [{v_lbl}]")
                    else:
                        print(f"  {v_lbl}.")
        except Exception as exc:
            print(f"  [ERROR] {exc}")
