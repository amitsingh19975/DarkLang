# VM debugger

Crate `dark-lang-debugger`; binary `dark-dbg prog.dil function [args...]` (keys: `s` step, `n` next, `f` finish, `c` continue, `b` breakpoint at the cursor line, `u`/`d` frame up/down, `v` view, arrows/PgUp/PgDn move the cursor, `q` quit).

## How it hooks in
`Vm::set_debugger(Some(..))` (`dil::vm::debug`): the interpreter loop calls `Debugger::check(StepEvent)` before every op (one branch when none is installed); on `true` it builds the call stack (`Stop`: frames with function, unit, current op, values) and calls `Debugger::stop`, which blocks on the user interface (same thread, no channels). While a debugger is installed `entry_of` returns the VM entry, so a JIT's native code is never entered and everything steps.

## Done
IR view of the lowered IR, values of the selected frame (operands of the current op first), call stack, step/next/finish/continue, op and function breakpoints.

## Planned
- Source view: ops need a source location that maps to a line (Loc::Source tokens); `Both` shows source and IR side by side, or only the IR when the text is the same.
- Native side (a bug the JIT has and the VM does not): per-function views of MLIR, LLVM IR and machine code; a *differential run* (JIT built with a trace mode that calls `__dark_trace(op, value)` after every result, compared with the VM's stream; the first divergence is shown with its IR/MLIR/asm); later DWARF + the GDB JIT interface so lldb can step native code. Like the JVM, stepping is always done in the interpreter (deoptimise on breakpoint): patch the entry cell back to the VM stub; frames already running in native code cannot be stepped.
- Setting values, watchpoints, expression evaluation, `dark` CLI flag (`--debug`) once the CLI runs comptime.
