# VM debugger

Crate `dark-lang-debugger`; binary `dark-dbg prog.dil function [args...]`.

## Screen
```
 status: thread, stop reason, frame                       F5 cont  F10 next  F11 step  F9 break
┌ ir | source | source+ir | asm ─────────────┐┌ values ───────────────────┐   locals of the selected frame, with types;
│ code of the selected frame, line numbers,  ││ ▸ operands of the current op (green), values that changed since the
│ breakpoint gutter ●, current op ▶/↳, cursor││ last stop (yellow)         │
├ console | memory ──────────────────────────┤├ watch | breakpoints ──────┤   watchpoints and `display`s with live values
│ command output and events                  ││ call stack (click a frame) │
│                                            ││ threads (click to select)  │
└────────────────────────────────────────────┘└───────────────────────────┘
(dbg) _
```
The screen is double buffered: each frame is compared with what the terminal shows and only changed cells are written, inside a synchronized update with the cursor hidden (it is shown only at the prompt at the end), so nothing flickers or jumps; a resize repaints everything.

Mouse: click the gutter to toggle a breakpoint, click code/frames/threads/tabs, wheel scrolls the pane under it. Keys: `F5` continue, `F10` next, `F11` step, `Shift-F11` finish, `F9` breakpoint at the cursor line, `Ctrl-C` interrupt, `Esc` normal mode (`s n f c b v u d j k`, `i` back to the prompt), `Tab` completes commands and `%names`, Up/Down history, Enter on an empty line repeats the last command, `Ctrl-D` quits.

Prompt editing behaves like a system text field (`editor.rs`): Option/Ctrl+Left/Right move by word, Shift extends a selection (typing, Backspace or paste replaces it), Option/Ctrl+Backspace/Delete delete a word, Cmd+Left/Right/Backspace go to line start/end or delete to the start (terminals with the kitty keyboard protocol report Cmd; others send Ctrl-A/E/U), Option+b/f/d as Meta keys, Ctrl-K/U/W kill and Ctrl-Y yanks, bracketed paste, click in the prompt to place the cursor.

## Console commands
`break [FN|LINE] [if COND]`, `tbreak`, `delete [N]`, `enable/disable N`, `watch EXPR`, `display[/F] EXPR`, `continue`, `step`, `next`, `finish`, `interrupt`, `backtrace`, `frame/up/down`, `thread [N]`, `info break|threads|locals|frame|watch|display`, `print[/xdotuc f] EXPR`, `output`, `ptype %x`, `x/NFU ADDR` (shows in the memory tab), `set var %x = EXPR`, `set *(T*)ADDR = EXPR`, `view ir|source|both|asm`, `disassemble`, `list`, `help`, `quit`. Prefixes and short forms work (`b`, `c`, `n`, `p`).

Expressions: `%name` (a value of the selected frame), `$` and `$N` (print history), numbers, C operators, casts `(u8)x`, derefs `*(i32*)%p` (a bad address is an error, not a crash).

## How it hooks in
`Vm::set_debugger` (`dil::vm::debug`): the interpreter calls `Debugger::check(StepEvent)` before every op (one branch when none is installed; the event carries the thread, depth and a reader of the function's values), and on `true` builds the call stack and calls `Debugger::stop`, which blocks; `Control::Resume(edits)` carries value changes (`set var`). The engine (`engine.rs`) implements the hook; the interface runs on its own thread, so programs with several threads work: **all-stop** like gdb (when a thread stops the others stop at their next op and show in `threads`; native code such as `pthread_join` is not stopped). While a debugger is installed `entry_of` returns the VM entry, so a JIT's native code is never entered.

Watchpoints are software: the expression is evaluated before every op of the watched function (at the call depth where it was set) and the program stops before the op after the change; the watch is deleted when its frame returns.

## Planned
- Source view: ops need a source location that maps to a line (Loc::Source tokens); `Both` shows source and IR side by side, or only the IR when the text is the same.
- Native side (a bug the JIT has and the VM does not): views of MLIR, LLVM IR and machine code per function (the `asm` tab); a *differential run* (JIT built with a trace mode that calls `__dark_trace(op, value)` after every result, compared with the VM's stream; the first divergence is shown with its IR/MLIR/asm); later DWARF + the GDB JIT interface so lldb can step native code. Like the JVM, stepping is always done in the interpreter (deoptimise on breakpoint); frames already running in native code cannot be stepped.
- Hardware-style watch on memory ranges, `call FUNCTION(args)`, tbreak/until/advance, `thread apply`, a `--debug` flag of the `dark` CLI once it runs comptime.
