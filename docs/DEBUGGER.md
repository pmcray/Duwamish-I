# `TRIAD-36` Interactive Hardware Debugger & Disassembler

**System:** Duwamish-I (`UE-1000`, Rev. 1.5)  
**Implementation:** [`ue1000/debugger.py`](../ue1000/debugger.py)

## Quick Start
```bash
# Debug any TRIAD-36 assembly OR compiled SAL-3 / TRI-TRAN 70V / TRILISP-36 / DYNAMO-X program
python3 -m ue1000 debug programs/wald_seti.sal3
python3 -m ue1000 debug programs/livermore70v.f70 --cpu 0

# Run a non-interactive debugger command script
python3 -m ue1000 debug programs/bloop_primes.sal3 --script cmds.dbg
```

## Core Commands
- **Control:** `step|s [n]`, `next|n` (step over `CALL`), `cont|c [max_steps]`, `reset`, `cpu <0..7>`
- **Breakpoints & Watchpoints:** `break|b <addr|label> [if <S1 == 5>]`, `del|d <addr|label>`, `bl`, `watch|w <addr|label>`, `unwatch <addr|label>`
- **Inspection:** `regs|r` (with UE Heptavintimal `S0..S8`), `vec|v [V0..V8]`, `dis|u [addr] [count]`, `mem|x <addr> [cnt] [dec|hept|trits|tf36|db36|obb729]`, `istack`, `set <reg|M[addr]> <val>`, `vsm`
- **Live Hardware Fault Injection:** `fault trit <addr> <pos 0..41> [delta]`, `fault erasure <addr> <pos 0..41>`, `fault tile <0..26> [reason]`, `cutover bank <0..80>`
