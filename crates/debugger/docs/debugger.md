# VM debugger

Crate `dark-lang-debugger`; binary `dark-dbg prog.dil function [args...]`.

## From the `dark` compiler
`dark FILE --run FUNCTION [--arg VALUE]...` runs a function (prints the result; hot functions and loops move into native code while it runs, `--no-jit` interprets only); add `--debug` for the terminal debugger, `--diff` (with `--ulps N`, `--ignore a,b`) for the VM-against-JIT report, `--native` for a run that `lldb`/`gdb` can attach to; `--opt N` is the optimization level of native code. `dark-dbg` is the same tool as a program of its own (`dark-dbg [--diff | --native] prog.dil function args...`); both call `dark_lang_debugger::tool::run(Job)`. The `run` feature of `dark-lang-cli` (on by default) brings the debugger and the JIT in; without it `--run` says so.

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

Expressions: see [expressions.md](expressions.md) for the language (`%name`, `$`/`$N` history, C operators, casts, memory derefs `*(i32*)%p`).

## How it hooks in
`Vm::set_debugger` (`dil::vm::debug`): the interpreter calls `Debugger::check(StepEvent)` before every op (one branch when none is installed; the event carries the thread, depth and a reader of the function's values), and on `true` builds the call stack and calls `Debugger::stop`, which blocks; `Control::Resume(edits)` carries value changes (`set var`). The engine (`engine.rs`) implements the hook; the interface runs on its own thread, so programs with several threads work: **all-stop** like gdb (when a thread stops the others stop at their next op and show in `threads`; native code such as `pthread_join` is not stopped). While a debugger is installed `entry_of` returns the VM entry, so a JIT's native code is never entered.

**Which thread moves.** `step`, `next` and `finish` act on the *selected* thread (`thread N`, or a click in the threads pane), whichever thread stopped first; every other thread runs free while it moves (so a step over a mutex another stopped thread holds cannot deadlock), and the next stop is whichever thread reaches a breakpoint/step first (it becomes the selected one). `continue` resumes everything and works even when the selected thread is running in native code; stepping a running thread says so. `finish` in the outermost frame of a thread is an error (nothing above it). While the program runs the screen keeps the last stop, dimmed, instead of going blank. On startup the screen comes up first and the native tabs appear when they are compiled.

Watchpoints are software: the expression is evaluated before every op of the watched function (at the call depth where it was set) and the program stops before the op after the change; the watch is deleted when its frame returns.

## Source and IR views
`source` shows the program text the IR was parsed from; each op knows the line it was written on (`DebugUnit::source_line`, from the op's token span), and an op that a pass made (the VM runs the *lowered* IR) takes the line of the op before it, so the current line, breakpoints (click a source line: the first op written on it) and the caller's call line all work on the source. `source+ir` stacks the source above the IR when they differ; when the program is IR text (`.dil`, the default: `Debugger::set_source_is_ir`) the source and the IR are the same thing and `source+ir` shows the IR alone, as designed. A front end that compiles another language to IR sets `set_source_is_ir(false)` and gets both panes. The kitty keyboard protocol is only asked of terminals known to speak it (kitty, WezTerm, Ghostty, iTerm, Alacritty, foot; `DARK_DBG_KITTY=1/0` forces it): asking another one waited for an answer that never came and swallowed the keys typed meanwhile.

## Native code (JIT) views
`dark-dbg` (feature `jit`, on by default) adds tabs to the code pane for what the selected function compiles to: `dil` (the checked IR), `mlir` (the module built for MLIR), `llvm-dialect` (after MLIR's lowering), `llvm-ir`, `optimized` (after `default<O2>`; `--opt N` changes the level) and `asm` (the host's machine code). `view mlir` / `view asm` / `v` switch; the function follows the selected frame. The text comes from `dark_lang_mlir::inspect` (`stages`, `function_text`), which uses the same translation and target machine as the JIT, so it is the code the JIT would run (a function the optimizer inlined has no `optimized`/`asm` text of its own: the tab says so). The debugger crate only knows the `NativeViews` trait; the JIT crate is an optional dependency of the binary. Stepping is still in the VM (a debugged VM never enters native code), so the question "what does the JIT do differently" is answered by reading these tabs next to the VM's values; running the JIT side by side is the planned differential run below.

## Differential run: the VM against the JIT
`dark-dbg --diff prog.dil function [args...] [--opt N] [--ulps N]` (feature `jit`) finds where native code and the VM disagree. It does not open the TUI. The program is instrumented once (the `trace-values` pass: after every op that makes an integer of up to 64 bits, an `index`, an `f32` or an `f64` there is a call of `@__internal_dark_trace(site, bits)`; constants and pointers are not traced), and the *same* instrumented IR runs in the VM (host function) and in the JIT (a C function defined as a symbol), each writing a stream of `(site, value)` pairs. The report gives both results, the first position where the streams differ, the value (`@function %name : type`, what each side computed), the five values before it, and the function at the `dil`, `mlir`, `optimized` and `asm` stages. Exit status 2 on a difference. `--ulps N` lets floats within N units in the last place count as equal: the VM rounds `math` functions correctly while libm sometimes does not (on this machine `log1p` differs by one ulp: the report finds it at the 25th value of `wave(200)` in `/tmp/math.dil`-style programs). A function that the JIT cannot compile is reported, not skipped.

**Inside the TUI: `diff [ulps N]`.** In a `dark-dbg` session (feature `jit`) the `diff` console command runs the same comparison for the function the session is debugging (on its own thread, apart from the session: the program runs twice more, in a fresh VM and in the JIT; the screen stays live), prints both results and the first differing value, and sets a breakpoint on the op that computes that value at the right occurrence (`ignore` skips the earlier ones: `@wave %l`, 4th time). `continue` then stops *before* that op in the debugged VM; `step` once and `print %l` shows what the VM computed, next to the JIT's value in the console, and the native tabs show the code the JIT made for the same source line. Run `diff` at the first stop: the occurrence count is from the start of the program, so if the program has already run (the console warns) the breakpoint is exact only if the value was not computed yet. `ignore N COUNT` is its own command too. `Differ` is the trait the binary implements (`dark-dbg`'s `Compare`).

**Programs with host functions, data and threads.** `--diff` runs the program in a VM and in a JIT that shares its runtime: `llvm.mlir.global` data is shared by both, host functions (`log`, `stack_used`, `stack_capacity` for `dark-dbg`) are reachable from native code (a program that declares `func.func private @name(...)` for a host function gets a C pointer, exported as the symbol `name`), and a function whose address the program takes (`func.constant`, for `pthread_create`) is compiled too. When the program runs on several threads each thread's stream is compared with that of the thread of the other run that reported the same first value (its argument), not the order between threads; the report says so. Values that are the run's own (a `pthread_t`, an address) differ from run to run and are the usual false alarm: the report hints at them and `--ignore NAME[,NAME]` (in the console: `diff ignore NAME`) leaves them out; `examples/dil/stack_threads.dil run 3 3 --ignore thread` agrees on all 138,025 values of its four threads.

API: `dark_lang_mlir::diff::{instrument, compare, compare_within, first_difference_within}`; the pass is `dark_lang_dil::parser::passes::trace::trace_values`.

### Following the current line through the stages
Each native tab follows the op the VM is stopped at. Every MLIR op is built with a location (`source:LINE:1`, from the op's token span, `build.rs::line_of`); `inspect::stages` runs MLIR's `DIScopeForLLVMFuncOp` pass so every function has a `DISubprogram`, which makes the translation write `!dbg` locations into the LLVM IR, LLVM keep them through optimization, and the assembler print `.loc` directives. The debug information is then taken out of each stage's text and kept as a per-line source line (`Stage::lines`: `loc(...)` in the MLIR and the llvm dialect, `!dbg !N`/`!DILocation` in LLVM IR, `.loc` in the assembly), so the tabs show clean code whose gutter shows the *source line* each line comes from (blank: none). The lines that come from the source line of the current op are highlighted and scrolled into view; when the optimizer left no code for that line (a constant folded into the next op, say) the nearest line is highlighted (the later one on a tie) and the bottom border says so. The `dil` tab (the IR text) is not mapped. The wrappers (`f$boxed`) are placed at their function's line.

## Stepping native code: `lldb` / `gdb`
`dark-dbg --native prog.dil function [args...]` (feature `jit`) compiles the program with the JIT, registers every object it makes with debuggers through the **GDB JIT interface** (`enableDebuggerSupport` of ORC, in the shim: `__jit_debug_register_code` / `__jit_debug_descriptor`), and waits. The ops carry the program's *real path* as the location file (`build::set_source_name`, a thread-local the tiering worker sets from `OrcJit::debug_file()`), MLIR's `DIScopeForLLVMFuncOp` pass gives each function a `DISubprogram` (`jit::add_debug_info`), so LLVM writes DWARF line tables into the object. The program prints its process id and what to type:

```
lldb -p PID
  (lldb) breakpoint set -n main              # a function; or: breakpoint set -f /path/prog.dil -l 7
  (lldb) continue
```
then Enter in the `dark-dbg` terminal runs the function (Enter again runs it again, `q` quits) and the debugger stops in the JIT's machine code: `thread step-inst`, `next` (by source line), `register read`, `disassemble`, `bt`. `gdb -p PID` works the same way. This is the line-table level (line breakpoints, line stepping, registers, disassembly); there is no per-variable debug info (values live in registers). `--opt N` picks the optimization level (at `-O0` stepping follows the source most closely). Calls between JIT functions are native, so `bt` shows them; the VM's interpreter frames are not involved (the TUI debugger and `lldb` complement each other: the TUI steps the VM, `lldb` steps what the JIT made).

Tested: the object of a function is on the debugger list with its file name and `__debug_line` after the first lookup (`the_code_a_jit_makes_is_registered_with_debuggers_with_its_line_table`). Not tested automatically: an actual `lldb` session (attaching needs the OS's developer-tools permission and a person to allow it).

## Memory

A debug build keeps the account of what the program allocates and frees, and the debugger asks it:

* `info heap`: blocks made and freed, blocks and bytes live, the peak, the bad frees.
* `info heap blocks [N]`: the live blocks, the biggest first, each with the address, the size and the places (function and line) that made it.
* `info heap bad`: the frees that made no sense (freed twice, the inside of a block, what nobody made).
* The **heap** tab (Tab cycles console, memory, heap): the totals, then the biggest live blocks with the address, size and the places that made them; click a block to look at its bytes in the memory tab.
* With `dark-dbg --check-memory` (`--check-memory` of `dark --debug`) every load and store is checked against the blocks, and the first one that is wrong stops the program **at the access**, with the error as the stop reason (`error: write of 8 bytes ... 0 bytes after the end of the 16-byte block ... allocated in @f line 4`). Look at the frames and the values (`bt`, `info locals`, `p`), and `continue` lets the error go on to end the run. The same stop happens for any op that fails (a trap, a bad divide). Native code is checked too (its `ptr` and `memref` accesses): a refused access there ends the process with the report and the native stack (a debugger steps IR, so under it nothing runs natively). A hot loop stays in the interpreter while checking is on.
* A **panic** (`cf.panic`, a failed `cf.assert`) stops the program at the op with the reason `panic: <message>`, and its report (the message, then the source it marks, drawn as a compile error is) is in the console. `info captures` lists the parts of the source the op at the frame is tagged with (`~table`): each name, where it is (`file:line:col`) and the text under it. `continue` lets the panic go on.

## More commands
`call FUNCTION(ARGS)` runs a function of the program now: the arguments are expressions of the selected frame, the call runs on a thread of its own that the debugger never stops (`silent`), the program stays stopped where it is, and the result goes to the history (`$N = value (from f)`). `until` runs on but never goes backwards in the function: at the bottom of a loop it runs until the loop is left (it is `next` that cannot go back), `until LINE` / `advance LINE` run to a line of the code pane (a temporary breakpoint). `watch range ADDR LEN` watches 1 to 4096 bytes of memory and stops, before the op after the change, with the old and new bytes. `thread apply all|N... COMMAND` runs a command with each of those threads selected (`thread apply all bt`). `ignore N COUNT`, `tbreak`, `x`, `set *(T*)addr`: see `help`.

## Planned
- Like the JVM, the TUI always steps in the interpreter (deoptimise on breakpoint); frames already running in native code cannot be stepped in it (use `--native` and lldb for those).
- Watches that use the hardware (watch registers) instead of checking before every op.
