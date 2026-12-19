//! A terminal debugger for the VM, in the spirit of gdb and lldb but with the panes of an IDE: code, values, watches and breakpoints, call stack,
//! threads, a console with a prompt (`print`, `x`, `set`, `watch`, `break ... if`, `finish`, ...), memory, mouse and keyboard.
//!
//! ```ignore
//! let vm = Vm::new();
//! vm.add_source(src)?;
//! let debugger = Debugger::attach(&vm)?;     // takes the terminal; every thread that interprets stops at its first op
//! let result = vm.call("main", &[]);
//! debugger.finish(format!("{result:?}"));    // shows the result and waits for the user to close it
//! ```
//!
//! The interface runs on its own thread; the threads that interpret block in the engine while stopped (all-stop), so threads of the program can be
//! debugged too. See `docs/debugger.md`.

mod command;
pub mod dap;
mod editor;
mod engine;
mod expr;
mod memory;
pub mod pretty;
mod screen;
pub mod tool;
mod ui;
mod view;

use std::{sync::Arc, thread::JoinHandle};

use dark_lang_dil::vm::Vm;

pub use view::{Caller, DiffOutcome, DiffSite, Differ, NativeCode, NativeViews, View};

/// What threads other than the debugger's owner can do with it.
#[derive(Clone)]
pub struct Handle(Arc<engine::Engine>);

impl Handle {
    pub fn set_native_views(&self, views: Arc<dyn NativeViews>) {
        self.0.with(|i| i.native = Some(views));
    }

    /// Gives the console its `diff` command (see [`Differ`]).
    pub fn set_differ(&self, differ: Arc<dyn Differ>) {
        self.0.with(|i| i.differ = Some(differ));
    }

    /// Writes a line to the console.
    pub fn say(&self, text: String) {
        self.0.with(|i| i.say(text));
    }
}

/// `call` on the debugged VM.
struct VmCaller(Vm);

impl Caller for VmCaller {
    fn call(
        &self,
        function: &str,
        args: &[dark_lang_dil::vm::Value],
    ) -> Result<dark_lang_dil::vm::Value, String> {
        self.0.call(function, args)
    }
}

pub struct Debugger {
    vm: Vm,
    engine: Arc<engine::Engine>,
    ui: Option<JoinHandle<()>>,
}

impl Debugger {
    /// Takes the terminal and installs the debugger in `vm`. A debugged VM never enters native code (a JIT's entries are ignored).
    pub fn attach(vm: &Vm) -> Result<Debugger, String> {
        let engine = Arc::new(engine::Engine::new());
        vm.set_debugger(Some(Arc::new(engine::Hook(engine.clone()))));
        let caller: Arc<dyn Caller> = Arc::new(VmCaller(vm.clone()));
        engine.with(|i| {
            i.caller = Some(caller);
            i.vm = Some(vm.clone());
        });
        let e = engine.clone();
        let ui = std::thread::Builder::new()
            .name("dark-dbg-ui".into())
            .spawn(move || {
                if let Err(err) = ui::run(e.clone()) {
                    eprintln!("debugger: {err}");
                }
                e.quit();
            })
            .map_err(|e| format!("cannot start the interface: {e}"))?;
        Ok(Debugger {
            vm: vm.clone(),
            engine,
            ui: Some(ui),
        })
    }

    /// Gives the code pane tabs for the native code of the program (MLIR, LLVM IR, machine code...).
    pub fn set_native_views(&self, views: Arc<dyn NativeViews>) {
        self.handle().set_native_views(views);
    }

    /// Gives the console its `diff` command (see [`Differ`]).
    pub fn set_differ(&self, differ: Arc<dyn Differ>) {
        self.handle().set_differ(differ);
    }

    /// Says whether the program is IR text (the default): then the source and the IR are the same and `source+ir` shows one pane. A front end that
    /// compiles another language to IR says `false` and gets both.
    pub fn set_source_is_ir(&self, yes: bool) {
        self.engine.with(|i| i.source_is_ir = yes);
    }

    /// Sets the initial code pane view (e.g. `View::Source` for `.dk` front-end programs).
    pub fn set_view(&self, view: View) {
        self.engine.with(|i| i.view = view);
    }

    /// A handle that other threads can use while the program runs (to add the native tabs when they are ready, or to write to the console).
    pub fn handle(&self) -> Handle {
        Handle(self.engine.clone())
    }

    /// Stops at the first op of the function `name` whenever it is called.
    pub fn break_at_function(&self, name: &str) {
        self.engine.exec(&format!("break {name}"));
    }

    /// The program has ended: shows how, and returns when the user closes the debugger.
    pub fn finish(mut self, how: String) {
        self.engine.program_exited(how);
        if let Some(ui) = self.ui.take() {
            let _ = ui.join();
        }
    }
}

impl Drop for Debugger {
    fn drop(&mut self) {
        self.engine.quit();
        self.vm.set_debugger(None);
        if let Some(ui) = self.ui.take() {
            let _ = ui.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use std::{sync::Arc, time::Duration};

    use dark_lang_dil::vm::{Value, Vm};

    use crate::engine::{Engine, Hook};

    const PROGRAM: &str = "func.func @inc(%x: i64) -> i64 {\n %one = arith.constant 1 : i64\n %y = arith.addi %x, %one : i64\n func.return %y : i64\n}\n\
        func.func @main(%n: i64) -> i64 {\n %a = func.call @inc(%n) : (i64) -> i64\n %b = func.call @inc(%a) : (i64) -> i64\n func.return %b : i64\n}";

    /// Runs `main(5)` under the engine on another thread; the test plays the user.
    fn session(test: impl FnOnce(&Arc<Engine>)) -> Value {
        session_of(PROGRAM, "main", &[Value::Int(5)], test)
    }

    /// [`session`] for another program and call.
    fn session_of(
        source: &str,
        function: &str,
        args: &[Value],
        test: impl FnOnce(&Arc<Engine>),
    ) -> Value {
        session_vm(source, function, args, |_| {}, test).unwrap()
    }

    /// [`session_of`] for a VM that is set up first (accounting, memory checking), and a program that may fail: its result.
    fn session_vm(
        source: &str,
        function: &str,
        args: &[Value],
        setup: impl FnOnce(&Vm),
        test: impl FnOnce(&Arc<Engine>),
    ) -> Result<Value, String> {
        let vm = Vm::new();
        setup(&vm);
        vm.add_source(source).unwrap();
        let engine = Arc::new(Engine::new());
        vm.set_debugger(Some(Arc::new(Hook(engine.clone()))));
        let caller: Arc<dyn crate::Caller> = Arc::new(super::VmCaller(vm.clone()));
        engine.with(|i| {
            i.caller = Some(caller);
            i.vm = Some(vm.clone());
        });
        let (function, args) = (function.to_owned(), args.to_vec());
        let runner = std::thread::spawn(move || vm.call(&function, &args));
        wait_stopped(&engine);
        test(&engine);
        engine.exec("continue");
        // the program may still hit breakpoints the test left: keep continuing until it ends
        while !runner.is_finished() {
            std::thread::sleep(Duration::from_millis(5));
            if engine.lock().stopped.is_some() {
                engine.exec("continue");
            }
        }
        runner.join().unwrap()
    }

    /// What the interface does with a `call` the console asked for.
    fn pump_calls(engine: &Arc<Engine>) {
        let request = engine.lock().call_request.take();
        if let Some((function, args)) = request {
            crate::engine::spawn_call(engine.clone(), function, args);
        }
    }

    /// Runs a command that resumes the program and waits for the next stop.
    fn go(engine: &Engine, command: &str) {
        let before = engine.lock().stops;
        engine.exec(command);
        let deadline = std::time::Instant::now() + Duration::from_secs(30);
        while std::time::Instant::now() < deadline {
            if engine.lock().stops > before {
                return;
            }
            std::thread::sleep(Duration::from_millis(1));
        }
        panic!(
            "the program did not stop again after `{command}`:\n{}",
            engine
                .lock()
                .console
                .iter()
                .map(|(t, _)| t.clone())
                .collect::<Vec<_>>()
                .join("\n")
        );
    }

    fn wait_stopped(engine: &Engine) {
        let deadline = std::time::Instant::now() + Duration::from_secs(30);
        while std::time::Instant::now() < deadline {
            if engine.lock().stopped.is_some() {
                return;
            }
            std::thread::sleep(Duration::from_millis(2));
        }
        panic!("the program did not stop");
    }

    fn console(engine: &Engine) -> String {
        engine
            .lock()
            .console
            .iter()
            .map(|(t, _)| t.clone())
            .collect::<Vec<_>>()
            .join("\n")
    }

    const HEAP_PROGRAM: &str = "func.func private @malloc(index) -> !llvm.ptr\nfunc.func private @free(!llvm.ptr)\n\
        func.func @main(%n: index) -> i64 {\n %a = func.call @malloc(%n) : (index) -> !llvm.ptr\n %b = func.call @malloc(%n) : (index) -> !llvm.ptr\n func.call @free(%a) : (!llvm.ptr) -> ()\n %z = arith.constant 0 : i64\n func.return %z : i64\n}\n\
        func.func @bad(%n: index) -> i64 {\n %a = func.call @malloc(%n) : (index) -> !llvm.ptr\n %two = arith.constant 2 : index\n %q = llvm.getelementptr %a[%two] : (!llvm.ptr, index) -> !llvm.ptr, i64\n %v = arith.constant 1 : i64\n llvm.store %v, %q : i64, !llvm.ptr\n func.call @free(%a) : (!llvm.ptr) -> ()\n func.return %v : i64\n}";

    fn tracked(vm: &Vm) {
        vm.set_leak_report(false);
    }

    #[test]
    fn the_body_of_a_loop_is_listed_indented_under_the_loop() {
        let program = "func.func @sum(%n: index) -> i64 {\n %zero = arith.constant 0 : index\n %one = arith.constant 1 : index\n %start = arith.constant 0 : i64\n \
            %total = scf.parallel (%i) = (%zero) to (%n) step (%one) init (%start) -> i64 {\n %v = arith.index_cast %i : index to i64\n scf.reduce(%v : i64) {\n ^bb0(%a: i64, %b: i64):\n %s = arith.addi %a, %b : i64\n scf.reduce.return %s : i64\n }\n }\n func.return %total : i64\n}";
        let result = session_vm(program, "sum", &[Value::Int(4)], tracked, |e| {
            e.exec("disassemble");
            let text = console(e);
            let row = |needle: &str| {
                text.lines()
                    .find(|l| l.contains(needle))
                    .unwrap_or_else(|| panic!("no row with {needle}: {text}"))
                    .to_owned()
            };
            // the body is rows of its own, each indented further than the loop
            let loop_row = row("scf.parallel");
            let body_row = row("arith.index_cast");
            let indent = |l: &str| l.len() - l.trim_start_matches(|c: char| c != '%').len();
            assert!(indent(&body_row) > indent(&loop_row), "{text}");
            assert!(!loop_row.contains("arith.index_cast"), "{text}");
        });
        assert_eq!(result, Ok(Value::Int(6)));
    }

    #[test]
    fn a_breakpoint_in_the_body_of_a_parallel_loop_stops_each_iteration_in_turn() {
        let program = "func.func @sum(%n: index) -> i64 {\n %zero = arith.constant 0 : index\n %one = arith.constant 1 : index\n %start = arith.constant 0 : i64\n \
            %total = scf.parallel (%i) = (%zero) to (%n) step (%one) init (%start) -> i64 {\n %v = arith.index_cast %i : index to i64\n scf.reduce(%v : i64) {\n ^bb0(%a: i64, %b: i64):\n %s = arith.addi %a, %b : i64\n scf.reduce.return %s : i64\n }\n }\n func.return %total : i64\n}";
        let result = session_vm(program, "sum", &[Value::Int(4)], tracked, |e| {
            e.exec("disassemble");
            let listing = console(e);
            // the row of the op in the body: `   N  text`
            let row = listing
                .lines()
                .find(|l| l.contains("arith.index_cast"))
                .unwrap_or_else(|| panic!("no row: {listing}"));
            let number: usize = row
                .split_whitespace()
                .find_map(|w| w.parse().ok())
                .unwrap_or_else(|| panic!("no number in {row}"));
            e.exec(&format!("break {number}"));
            for expected in 0..3 {
                go(e, "continue");
                e.exec("print %i");
                assert!(
                    console(e).trim_end().ends_with(&expected.to_string()),
                    "iteration {expected}: {}",
                    console(e)
                );
            }
            e.exec("delete 1");
        });
        assert_eq!(result, Ok(Value::Int(6)));
    }

    #[test]
    fn the_heap_can_be_asked_about_while_the_program_is_stopped() {
        let result = session_vm(HEAP_PROGRAM, "main", &[Value::Int(16)], tracked, |e| {
            e.exec("info heap");
            assert!(console(e).contains("0 blocks made"), "{}", console(e));
            // each step runs a call: the first two make a block, the third frees the first
            go(e, "step");
            e.exec("info heap");
            assert!(
                console(e).contains("1 block made")
                    && console(e).contains("1 block live (16 bytes)"),
                "{}",
                console(e)
            );
            go(e, "step");
            e.exec("info heap blocks");
            assert!(
                console(e).contains("16 bytes  @main line 4")
                    && console(e).contains("16 bytes  @main line 5"),
                "{}",
                console(e)
            );
            go(e, "step");
            e.exec("info heap");
            assert!(
                console(e).contains("1 freed") && console(e).contains("1 block live (16 bytes)"),
                "{}",
                console(e)
            );
            e.exec("info heap bad");
            assert!(console(e).contains("no bad frees"), "{}", console(e));
        });
        assert_eq!(result, Ok(Value::Int(0)));
    }

    #[test]
    fn the_heap_tab_lists_the_biggest_blocks_first() {
        let vm = Vm::new();
        tracked(&vm);
        vm.add_source(HEAP_PROGRAM).unwrap();
        vm.call("main", &[Value::Int(48)]).unwrap();
        vm.call("main", &[Value::Int(16)]).unwrap();
        // two blocks stay live (one of each call), 48 and 16 bytes
        let (head, rows) = crate::memory::heap_rows(&vm, 10);
        assert!(
            head.contains("4 made, 2 freed, 2 live (64 bytes)"),
            "{head}"
        );
        assert_eq!(rows.len(), 2);
        assert_eq!(rows[0].1.1, 48);
        assert_eq!(rows[1].1.1, 16);
        assert!(
            rows[0].0.contains("48 bytes  @main line 5"),
            "{}",
            rows[0].0
        );
        // fewer rows than blocks: the biggest
        let (_, one) = crate::memory::heap_rows(&vm, 1);
        assert_eq!(one.len(), 1);
        assert_eq!(one[0].1.1, 48);
        // what a click looks at is readable
        let (address, size) = rows[0].1;
        assert_eq!(crate::memory::read(address, size).map(|b| b.len()), Ok(48));
    }

    #[test]
    fn a_memory_error_stops_the_program_where_it_happened() {
        let result = session_vm(
            HEAP_PROGRAM,
            "bad",
            &[Value::Int(16)],
            |vm| {
                tracked(vm);
                vm.set_check_memory(true);
            },
            |e| {
                go(e, "continue");
                // stopped at the store, with the error as the reason and the frame to look at
                let text = console(e);
                assert!(
                    text.contains("error: write of 8 bytes") && text.contains("after the end"),
                    "{text}"
                );
                e.exec("bt");
                assert!(console(e).contains("#0  @bad"), "{}", console(e));
                e.exec("info locals");
                assert!(console(e).contains("%a"), "{}", console(e));
            },
        );
        // let go, the error is the program's
        assert!(result.unwrap_err().contains("after the end"));
    }

    #[test]
    fn a_panic_stops_the_program_with_its_report_in_the_console() {
        let program = "func.func @boom(%n: i64) -> i64 {\n %z = arith.constant 0 : i64\n %ok = arith.cmpi ne, %n, %z : i64\n cf.assert %ok, f\"%n was {%n}\"\n func.return %n : i64\n}";
        let result = session_vm(
            program,
            "boom",
            &[Value::Int(0)],
            |_| {},
            |e| {
                go(e, "continue");
                let text = console(e);
                // the stop says it is a panic, and the report is in the console
                assert!(text.contains("panic: %n was 0"), "{text}");
                e.exec("bt");
                assert!(console(e).contains("#0  @boom"), "{}", console(e));
            },
        );
        // let go: the panic is the program's
        assert!(result.unwrap_err().contains("%n was 0"));
    }

    #[test]
    fn the_parts_of_the_source_an_op_is_tagged_with_can_be_listed() {
        let dir = std::env::temp_dir().join(format!("dark-dbg-captures-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let file = dir.join("game.dk").display().to_string();
        std::fs::write(&file, "fn update():\n  board[row + 1] = piece\n").unwrap();
        let program = format!(
            "~w = [ whole = loc(\"{file}\":2:3 to 2:25), array = loc(\"{file}\":2:3 to 2:8), index = loc(\"{file}\":2:9 to 2:16) ]\n\
             func.func @boom(%n: i64) -> i64 {{\n %z = arith.constant 0 : i64\n %ok = arith.cmpi ne, %n, %z : i64\n cf.assert %ok, f\"bad {{%n}}\" ~w\n func.return %n : i64\n}}\n\
             func.func @plain(%n: i64) -> i64 {{\n func.return %n : i64\n}}"
        );
        let result = session_vm(&program, "boom", &[Value::Int(0)], |_| {}, |e| {
            go(e, "continue");
            e.exec("info captures");
            let text = console(e);
            assert!(text.contains("~w") && text.contains("whole") && text.contains("board[row + 1] = piece"), "{text}");
            assert!(text.contains("array") && text.contains("board") && text.contains("index") && text.contains("row + 1"), "{text}");
        });
        assert!(result.is_err());
    }

    #[test]
    fn it_stops_first_and_prints_and_sets_values() {
        let result = session(|e| {
            e.exec("p %n * 2 + 1");
            assert!(console(e).contains("$1 = 11"), "{}", console(e));
            e.exec("set var %n = 40");
            e.exec("p %n");
            assert!(console(e).contains("$2 = 40"));
        });
        // the edit reached the program: inc(inc(40))
        assert_eq!(result, Value::Int(42));
    }

    #[test]
    fn breakpoints_stepping_and_finish() {
        session(|e| {
            e.exec("break inc");
            go(e, "continue");
            e.exec("bt");
            assert!(console(e).contains("#1  @main"), "{}", console(e));
            e.exec("p %x");
            assert!(console(e).contains("= 5"));
            go(e, "finish");
            e.exec("info locals");
            assert!(console(e).contains("%a"), "{}", console(e));
            e.exec("delete");
        });
    }

    #[test]
    fn a_watchpoint_stops_when_the_value_changes_and_ends_with_its_frame() {
        session(|e| {
            e.exec("break inc");
            go(e, "continue");
            e.exec("watch %y");
            go(e, "continue");
            assert!(
                console(e).contains("watchpoint 2: %y  old = 0  new = 6"),
                "{}",
                console(e)
            );
            e.exec("delete 1");
            e.exec("continue");
            // the frame of the first call returns: the watch goes away, and the second call's %y is not the watched one
            for _ in 0..200 {
                if console(e).contains("deleted: the frame") {
                    break;
                }
                std::thread::sleep(Duration::from_millis(5));
            }
            assert!(console(e).contains("deleted: the frame"), "{}", console(e));
        });
    }

    #[test]
    fn a_conditional_breakpoint_and_bad_commands() {
        session(|e| {
            e.exec("break inc if %x == 6");
            go(e, "continue");
            e.exec("p %x");
            assert!(console(e).contains("= 6"), "{}", console(e));
            e.exec("frobnicate");
            e.exec("p %nope");
            e.exec("x/4xb 8");
            let text = console(e);
            assert!(text.contains("unknown command"));
            assert!(text.contains("no value named"));
            assert!(text.contains("cannot access memory"));
            e.exec("delete");
        });
    }

    #[test]
    fn a_failing_condition_stops_and_says_why() {
        session(|e| {
            e.exec("break inc if %nope > 1");
            go(e, "continue");
            let text = console(e);
            assert!(
                text.contains("the condition failed: no value named `%nope`"),
                "{text}"
            );
            e.exec("delete");
        });
    }

    #[test]
    fn the_print_history_formats_and_display_work() {
        session(|e| {
            e.exec("print 100 * 3");
            e.exec("print/x $");
            e.exec("print $1 + $2");
            e.exec("print/t 5");
            e.exec("print/c 65");
            e.exec("print 7.0 / 2");
            e.exec("display %n * 2");
            e.exec("info display");
            let text = console(e);
            for want in [
                "$1 = 300",
                "$2 = 0x12c",
                "$3 = 600",
                "$4 = 0b101",
                "$5 = 65 'A'",
                "$6 = 3.5",
                "display 1: %n * 2",
            ] {
                assert!(text.contains(want), "missing `{want}` in:\n{text}");
            }
            e.exec("print $9");
            assert!(console(e).contains("no such value in the history"));
        });
    }

    #[test]
    fn memory_commands_examine_and_write() {
        let mut cell = [0u8; 16];
        let at = cell.as_mut_ptr() as usize;
        session(|e| {
            e.exec(&format!("set *(u32*){at} = 0xdeadbeef"));
            e.exec(&format!("x/2xw {at}"));
            e.exec(&format!("print *(u16*){at}"));
            e.exec(&format!("print *(i8*){}", at + 3));
            let text = console(e);
            assert!(text.contains("0xdeadbeef"), "{text}");
            assert!(text.contains("= 48879"), "{text}");
            assert!(text.contains("= -34"), "{text}");
            assert_eq!(&cell[..4], &[0xef, 0xbe, 0xad, 0xde]);
            assert_eq!(e.lock().want_tab, Some(1), "x shows the memory tab");
        });
    }

    #[test]
    fn tbreak_enable_disable_and_info_break() {
        session(|e| {
            e.exec("tbreak inc");
            e.exec("break main");
            e.exec("disable 2");
            e.exec("info break");
            let text = console(e);
            assert!(text.contains("temp break"), "{text}");
            assert!(text.contains("  n  "), "{text}");
            go(e, "continue");
            // the temporary breakpoint is gone once hit
            assert!(e.lock().breaks.iter().all(|b| b.id != 1));
            e.exec("enable 2");
            e.exec("delete 2");
            assert!(e.lock().breaks.is_empty());
            e.exec("delete 77");
            assert!(console(e).contains("no breakpoint 77"));
        });
    }

    #[test]
    fn frames_and_selection() {
        session(|e| {
            e.exec("break inc");
            go(e, "continue");
            e.exec("up");
            e.exec("p %n");
            e.exec("down");
            e.exec("p %x");
            e.exec("frame 1");
            e.exec("info frame");
            e.exec("thread 1");
            let text = console(e);
            assert!(text.contains("$1 = 5"), "{text}");
            assert!(text.contains("frame 1 in @main"), "{text}");
            e.exec("delete");
        });
    }

    #[test]
    fn native_stages_are_views_of_the_code_pane() {
        use crate::{NativeViews, View};
        struct Fake;
        impl NativeViews for Fake {
            fn stages(&self) -> Vec<String> {
                vec!["mlir".into(), "asm".into()]
            }

            fn function(&self, stage: usize, function: &str) -> Result<crate::NativeCode, String> {
                Ok(crate::NativeCode {
                    text: format!("stage {stage} of {function}"),
                    lines: vec![None],
                })
            }
        }
        assert_eq!(View::Ir.next(2), View::Source);
        assert_eq!(View::Both.next(2), View::Native(0));
        assert_eq!(View::Native(1).next(2), View::Ir);
        assert_eq!(View::Both.next(0), View::Ir);
        session(|e| {
            e.exec("view asm");
            assert!(
                console(e).contains("view ir|source|both"),
                "no native stages yet: {}",
                console(e)
            );
            e.with(|i| i.native = Some(std::sync::Arc::new(Fake)));
            e.exec("view asm");
            assert_eq!(e.lock().view, View::Native(1));
            e.exec("view mlir");
            assert_eq!(e.lock().view, View::Native(0));
            e.exec("view ir");
            assert_eq!(e.lock().view, View::Ir);
            e.exec("view nonsense");
            assert!(console(e).contains("mlir|asm"), "{}", console(e));
        });
    }

    const WORK: &str = "func.func @work(%n: i64) -> i64 {\n %zero = arith.constant 0 : i64\n cf.br ^head(%zero, %zero : i64, i64)\n^head(%i: i64, %acc: i64):\n %done = arith.cmpi sge, %i, %n : i64\n cf.cond_br %done, ^exit(%acc : i64), ^body(%i, %acc : i64, i64)\n^body(%j: i64, %t: i64):\n %one = arith.constant 1 : i64\n %next = arith.addi %j, %one : i64\n %sum = arith.addi %t, %next : i64\n cf.br ^head(%next, %sum : i64, i64)\n^exit(%r: i64):\n func.return %r : i64\n}";

    fn all_stopped(engine: &Engine, threads: usize) {
        // (a deadline, not a count of sleeps: a loaded machine, as when every test of the workspace runs at once, makes a sleep longer than it says)
        let deadline = std::time::Instant::now() + Duration::from_secs(30);
        while std::time::Instant::now() < deadline {
            {
                let g = engine.lock();
                if g.threads.len() == threads
                    && g.threads
                        .values()
                        .all(|t| matches!(t.status, crate::engine::Status::Stopped { .. }))
                {
                    return;
                }
            }
            std::thread::sleep(Duration::from_millis(1));
        }
        panic!("the threads did not all stop");
    }

    /// Two threads run `work`; the test is the user.
    fn two_threads(test: impl FnOnce(&Arc<Engine>)) {
        let vm = Vm::new();
        vm.add_source(WORK).unwrap();
        let engine = Arc::new(Engine::new());
        vm.set_debugger(Some(Arc::new(Hook(engine.clone()))));
        // (the second thread starts once the first has stopped: it would otherwise be free to run all of `work` before the first one gets to stop, and there would
        // be one thread to stop, not two)
        let mut runners = Vec::new();
        for i in 0..2 {
            let vm = vm.clone();
            runners.push(
                std::thread::Builder::new()
                    .name(format!("w{i}"))
                    .spawn(move || vm.call("work", &[Value::Int(4)]))
                    .unwrap(),
            );
            if i == 0 {
                all_stopped(&engine, 1);
            }
        }
        all_stopped(&engine, 2);
        test(&engine);
        engine.exec("delete");
        engine.exec("continue");
        let deadline = std::time::Instant::now() + Duration::from_secs(30);
        while runners.iter().any(|r| !r.is_finished()) && std::time::Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(2));
            if engine.lock().stopped.is_some() {
                engine.exec("continue");
            }
        }
        for r in runners {
            assert_eq!(r.join().unwrap(), Ok(Value::Int(10)));
        }
    }

    /// The iterations of a parallel loop run on threads of their own under the debugger, which lists them.
    #[test]
    fn the_iterations_of_a_parallel_loop_are_threads_of_the_debugger() {
        let vm = Vm::new();
        vm.add_source(
            "func.func @fill(%n: index) -> i64 {\n %eight = arith.constant 8 : index\n %bytes = arith.muli %n, %eight : index\n %out = llvm.alloca %bytes x i8 : (index) -> !llvm.ptr\n %zero = arith.constant 0 : index\n %one = arith.constant 1 : index\n \
             scf.forall (%i) = (%zero) to (%n) step (%one) {\n %at = llvm.getelementptr %out[%i] : (!llvm.ptr, index) -> !llvm.ptr, i64\n %v = arith.index_cast %i : index to i64\n llvm.store %v, %at : i64, !llvm.ptr\n }\n %last = arith.subi %n, %one : index\n %q = llvm.getelementptr %out[%last] : (!llvm.ptr, index) -> !llvm.ptr, i64\n %r = llvm.load %q : !llvm.ptr -> i64\n func.return %r : i64\n}",
        )
        .unwrap();
        let engine = Arc::new(Engine::new());
        vm.set_debugger(Some(Arc::new(Hook(engine.clone()))));
        let runner = std::thread::spawn({
            let vm = vm.clone();
            move || vm.call("fill", &[Value::Int(64)])
        });
        let deadline = std::time::Instant::now() + Duration::from_secs(30);
        let mut workers = 0;
        while std::time::Instant::now() < deadline {
            workers = engine.lock().threads.values().filter(|t| t.name.starts_with("worker-")).count();
            if workers >= 1 {
                break;
            }
            // (a thread that stopped is told to go on: the loop then reaches its workers)
            if engine.lock().stopped.is_some() {
                engine.exec("continue");
            }
            std::thread::sleep(Duration::from_millis(2));
        }
        // (how many of the four take part depends on how fast they start: one is enough to show the loop is on threads of its own)
        assert!(workers >= 1, "{workers} worker threads were listed");
        engine.exec("delete");
        engine.exec("continue");
        let finish = std::time::Instant::now() + Duration::from_secs(30);
        while !runner.is_finished() && std::time::Instant::now() < finish {
            std::thread::sleep(Duration::from_millis(2));
            if engine.lock().stopped.is_some() {
                engine.exec("continue");
            }
        }
        assert_eq!(runner.join().unwrap(), Ok(Value::Int(63)));
    }

    /// Stepping over a parallel loop: the threads it starts stop at their first op, so one of them can be selected and stepped.
    #[test]
    fn a_worker_of_a_loop_stepped_over_is_stopped_and_can_be_stepped() {
        let vm = Vm::new();
        vm.add_source(
            "func.func @fill(%n: index) -> i64 {\n %eight = arith.constant 8 : index\n %bytes = arith.muli %n, %eight : index\n %out = llvm.alloca %bytes x i8 : (index) -> !llvm.ptr\n %zero = arith.constant 0 : index\n %one = arith.constant 1 : index\n \
             scf.forall (%i) = (%zero) to (%n) step (%one) {\n %at = llvm.getelementptr %out[%i] : (!llvm.ptr, index) -> !llvm.ptr, i64\n %v = arith.index_cast %i : index to i64\n llvm.store %v, %at : i64, !llvm.ptr\n }\n %last = arith.subi %n, %one : index\n %q = llvm.getelementptr %out[%last] : (!llvm.ptr, index) -> !llvm.ptr, i64\n %r = llvm.load %q : !llvm.ptr -> i64\n func.return %r : i64\n}",
        )
        .unwrap();
        let engine = Arc::new(Engine::new());
        vm.set_debugger(Some(Arc::new(Hook(engine.clone()))));
        let runner = std::thread::spawn({
            let vm = vm.clone();
            move || vm.call("fill", &[Value::Int(64)])
        });
        wait_stopped(&engine);
        // step until a worker has stopped (the loop is a few ops in)
        let mut worker = None;
        for _ in 0..40 {
            go(&engine, "next");
            let g = engine.lock();
            worker = g
                .threads
                .iter()
                .find(|(_, t)| t.name.starts_with("worker-") && matches!(t.status, crate::engine::Status::Stopped { .. }))
                .map(|(k, t)| (*k, t.number));
            if worker.is_some() {
                break;
            }
        }
        let (key, number) = worker.expect("a worker stopped");
        engine.exec(&format!("thread {number}"));
        assert_eq!(engine.lock().selected, Some(key));
        go(&engine, "step");
        assert_eq!(engine.lock().selected, Some(key), "the worker was stepped: {}", console(&engine));
        engine.exec("delete");
        engine.exec("continue");
        let finish = std::time::Instant::now() + Duration::from_secs(30);
        while !runner.is_finished() && std::time::Instant::now() < finish {
            std::thread::sleep(Duration::from_millis(2));
            if engine.lock().stopped.is_some() {
                engine.exec("continue");
            }
        }
        assert_eq!(runner.join().unwrap(), Ok(Value::Int(63)));
    }

    #[test]
    fn next_steps_the_selected_thread_not_the_one_that_stopped_first() {
        two_threads(|e| {
            let (owner, other) = {
                let g = e.lock();
                let owner = g.selected.unwrap();
                let other = *g.threads.keys().find(|k| **k != owner).unwrap();
                (owner, other)
            };
            let other_number = e.lock().threads[&other].number;
            e.exec(&format!("thread {other_number}"));
            assert_eq!(e.lock().selected, Some(other));
            go(e, "next");
            let g = e.lock();
            assert_eq!(
                g.selected,
                Some(other),
                "the stop is the selected thread's, not a jump back to thread {}",
                g.threads[&owner].number
            );
            assert_eq!(g.frame, 0);
            drop(g);
            assert!(
                console(e).contains(&format!("thread {other_number}: stepped")),
                "{}",
                console(e)
            );
            // several steps in a row stay on the thread
            for _ in 0..3 {
                go(e, "step");
                assert_eq!(e.lock().selected, Some(other));
            }
        });
    }

    #[test]
    fn a_thread_that_runs_cannot_be_stepped_and_finish_and_continue_work_per_thread() {
        two_threads(|e| {
            e.exec("break work");
            e.exec("thread 1");
            go(e, "step");
            e.exec("finish");
            assert!(
                console(e).contains("finish is not meaningful in the outermost frame"),
                "{}",
                console(e)
            );
            e.exec("thread 2");
            e.exec("info threads");
            assert!(console(e).contains("stopped in @work"), "{}", console(e));
        });
    }

    #[test]
    fn ops_know_their_line_in_the_source() {
        session(|e| {
            e.exec("break inc");
            go(e, "continue");
            let stop = e.lock().selected_stop().unwrap();
            let frame = &stop.frames[0];
            let text = frame.unit.source_text();
            let line = frame
                .unit
                .source_line(frame.op)
                .expect("an op of the source has a line");
            // the first op of @inc is `%one = ...` on the second line of the program
            assert!(
                text.lines()
                    .nth(line)
                    .unwrap()
                    .contains("%one = arith.constant"),
                "line {line}: {:?}",
                text.lines().nth(line)
            );
            let listing = frame.unit.listing(frame.func);
            let lines: Vec<_> = listing
                .iter()
                .filter_map(|l| l.op.map(|_| l.source))
                .collect();
            assert!(lines.iter().all(Option::is_some), "{lines:?}");
            assert!(
                lines.windows(2).all(|w| w[0] <= w[1]),
                "lines grow with the ops: {lines:?}"
            );
            // the caller's current op is the call, on its own line
            let caller = &stop.frames[1];
            let cl = caller.unit.source_line(caller.op).unwrap();
            assert!(
                caller
                    .unit
                    .source_text()
                    .lines()
                    .nth(cl)
                    .unwrap()
                    .contains("func.call @inc"),
                "{:?}",
                caller.unit.source_text().lines().nth(cl)
            );
            e.exec("delete");
        });
    }

    #[test]
    fn a_diff_sets_a_breakpoint_where_the_runs_differ() {
        use crate::{DiffOutcome, DiffSite};
        session(|e| {
            // the runs differ at the second time @inc computes %y (its second call, with %x = 6)
            let outcome = DiffOutcome {
                lines: vec!["the first difference is value #3".into()],
                site: Some(DiffSite {
                    function: "inc".into(),
                    value: "y".into(),
                    nth: 2,
                }),
            };
            crate::command::apply_diff(&mut e.lock(), Ok(outcome));
            assert!(
                console(e).contains("stops where @inc computes %y for the 2nd time"),
                "{}",
                console(e)
            );
            go(e, "continue");
            e.exec("p %x");
            e.exec("bt");
            let text = console(e);
            assert!(text.contains("$1 = 6"), "the second call of inc: {text}");
            assert!(text.contains("breakpoint 1 in @inc"), "{text}");
            // a value that is not in the program is said so
            crate::command::apply_diff(
                &mut e.lock(),
                Ok(DiffOutcome {
                    lines: vec![],
                    site: Some(DiffSite {
                        function: "inc".into(),
                        value: "nope".into(),
                        nth: 1,
                    }),
                }),
            );
            assert!(
                console(e).contains("is not in the code the VM runs"),
                "{}",
                console(e)
            );
            crate::command::apply_diff(&mut e.lock(), Err("no JIT".into()));
            assert!(console(e).contains("diff: no JIT"));
            e.exec("delete");
        });
    }

    #[test]
    fn ignore_lets_hits_go_by_and_diff_needs_a_differ() {
        session(|e| {
            e.exec("break inc");
            e.exec("ignore 1 1");
            go(e, "continue");
            e.exec("p %x");
            assert!(
                console(e).contains("$1 = 6"),
                "the first call was let go by: {}",
                console(e)
            );
            e.exec("ignore 9 1");
            assert!(console(e).contains("no such breakpoint"), "{}", console(e));
            e.exec("diff");
            assert!(
                console(e).contains("there is no JIT to compare with"),
                "{}",
                console(e)
            );
            e.exec("delete");
        });
    }

    #[test]
    fn the_tool_runs_a_file_in_the_vm_and_compares_it_with_the_jit() {
        use crate::tool::{Job, Mode, run};
        let dir = std::env::temp_dir().join(format!("dark-dbg-tool-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let file = dir.join("prog.dil");
        std::fs::write(&file, PROGRAM).unwrap();
        let job = |mode| Job {
            optimized: false,
            file: file.to_string_lossy().into_owned(),
            imports: vec![],
            function: "main".into(),
            args: vec![Value::Int(5)],
            mode,
            level: 1,
            ulps: 0,
            ignore: vec![],
            tier: false,
            eager: false,
            memory: Default::default(),
        };
        let tiered = |mode| Job {
            tier: true,
            ..job(mode)
        };
        run(job(Mode::Run)).unwrap();
        run(tiered(Mode::Run)).unwrap();
        run(job(Mode::Diff)).unwrap();
        // a function that does not exist, and a file that does not, are errors and not panics
        let mut missing = job(Mode::Run);
        missing.function = "nope".into();
        assert!(run(missing).unwrap_err().contains("nope"));
        let mut gone = job(Mode::Run);
        gone.file = dir.join("absent.dil").to_string_lossy().into_owned();
        assert!(run(gone).is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn call_runs_a_function_while_the_program_stays_stopped() {
        session(|e| {
            e.exec("call inc(41)");
            pump_calls(e);
            for _ in 0..500 {
                if console(e).contains("(from inc)") {
                    break;
                }
                std::thread::sleep(Duration::from_millis(2));
            }
            // the call is made by the console's own thread: the debugger did not stop it, and the program is still where it was
            assert!(
                console(e).contains("$1 = 42   (from inc)"),
                "{}",
                console(e)
            );
            assert!(e.lock().stopped.is_some());
            e.exec("p %n");
            assert!(console(e).contains("$2 = 5"), "{}", console(e));
            // arguments are expressions of the frame; a function that is not there is an error
            e.exec("call inc(%n * 2)");
            pump_calls(e);
            for _ in 0..500 {
                if console(e).contains("$3 =") {
                    break;
                }
                std::thread::sleep(Duration::from_millis(2));
            }
            assert!(console(e).contains("$3 = 11"), "{}", console(e));
            e.exec("call nothing(1)");
            pump_calls(e);
            for _ in 0..500 {
                if console(e).contains("call nothing:") {
                    break;
                }
                std::thread::sleep(Duration::from_millis(2));
            }
            assert!(
                console(e).contains("call nothing: no function `nothing`"),
                "{}",
                console(e)
            );
        });
    }

    #[test]
    fn until_leaves_a_loop_and_advance_goes_to_a_line() {
        session_of(WORK, "work", &[Value::Int(4)], |e| {
            // stop on the branch that goes back to the loop head
            let line = {
                let stop = e.lock().selected_stop().unwrap();
                let f = &stop.frames[0];
                f.unit
                    .listing(f.func)
                    .iter()
                    .position(|l| l.text.contains("cf.br ^head(%next"))
                    .expect("the back edge")
            };
            e.exec(&format!("break {line}"));
            go(e, "continue");
            // `next` goes round the loop; `until` does not go back: it stops after the loop (the breakpoint on the back edge would stop it first)
            e.exec("delete");
            go(e, "until");
            let stop = e.lock().selected_stop().unwrap();
            let text = crate::command::op_text(stop.frames[0].unit.clone(), stop.frames[0].op);
            assert!(text.contains("func.return"), "until left the loop: {text}");
            // advance to a line
            e.exec("advance 99");
            assert!(
                console(e).contains("that line is not an op"),
                "{}",
                console(e)
            );
        });
    }

    #[test]
    fn a_range_of_memory_can_be_watched() {
        let mut cell = [0u8; 16];
        let at = cell.as_mut_ptr() as usize;
        session_of(
            "func.func @poke(%p: !llvm.ptr) -> i64 {\n %v = arith.constant 7 : i64\n llvm.store %v, %p : i64, !llvm.ptr\n func.return %v : i64\n}",
            "poke",
            &[Value::Int(at as i64)],
            |e| {
                e.exec(&format!("watch range {at} 8"));
                e.exec(&format!("watch range {at} 0"));
                assert!(
                    console(e).contains("a range of 1 to 4096 bytes"),
                    "{}",
                    console(e)
                );
                go(e, "continue");
                let text = console(e);
                assert!(text.contains("watchpoint 1: 8 bytes at"), "{text}");
                assert!(
                    text.contains("00 00 00 00 00 00 00 00  ->  07 00 00 00 00 00 00 00"),
                    "{text}"
                );
                e.exec("delete");
            },
        );
        assert_eq!(cell[0], 7);
    }

    #[test]
    fn thread_apply_runs_a_command_for_each_thread() {
        two_threads(|e| {
            e.exec("thread apply all bt");
            let text = console(e);
            assert!(
                text.contains("thread 1:") && text.contains("thread 2:"),
                "{text}"
            );
            assert_eq!(text.matches("#0  @work").count(), 2, "{text}");
            e.exec("thread apply 2 p 1 + 1");
            assert!(console(e).contains("= 2"), "{}", console(e));
            e.exec("thread apply");
            assert!(
                console(e).contains("thread apply all|N... COMMAND"),
                "{}",
                console(e)
            );
        });
    }

    #[test]
    fn every_mode_of_the_tool_has_the_host_functions_a_program_may_call() {
        // the example calls the stack probes (host functions): each way of running a file must provide them (`--native` once did not)
        use crate::tool::{Job, Mode, run};
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../examples/dil/stack_threads.dil");
        let job = |mode| Job {
            optimized: false,
            file: path.to_string_lossy().into_owned(),
            imports: vec![],
            function: "run".into(),
            args: vec![Value::Int(2), Value::Int(2)],
            mode,
            level: 1,
            ulps: 0,
            ignore: vec!["thread".into()],
            tier: true,
            eager: false,
            memory: Default::default(),
        };
        run(job(Mode::Run)).unwrap();
        run(job(Mode::Diff)).unwrap();
        // `--native`: every function compiles (it waits for a debugger afterwards, so only the preparation is run here)
        let source = std::fs::read_to_string(&path).unwrap();
        let (vm, _tiering, _) =
            crate::tool::native_prepare(&path.to_string_lossy(), &source, "run", 1)
                .unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(
            vm.call("run", &[Value::Int(2), Value::Int(2)]),
            Ok(Value::Int(0))
        );
    }

    #[test]
    fn memory_is_read_and_written_safely() {
        let buf = [1u8, 2, 3, 4, 5, 6, 7, 8];
        assert_eq!(crate::memory::read(buf.as_ptr() as usize, 8).unwrap(), buf);
        assert!(crate::memory::read(8, 4).is_err());
        let mut w = [0u8; 4];
        crate::memory::write(w.as_mut_ptr() as usize, &[9, 9, 9, 9]).unwrap();
        assert_eq!(w, [9; 4]);
    }

    #[test]
    fn expressions_follow_c() {
        let lookup = |n: &str| (n == "a").then_some(Value::Int(6));
        let scope = crate::expr::Scope {
            lookup: &lookup,
            history: &[Value::Int(7)],
        };
        let ev = |s: &str| crate::expr::eval(s, &scope);
        assert_eq!(ev("1 + 2 * 3"), Ok(Value::Int(7)));
        assert_eq!(ev("(1 + 2) * 3"), Ok(Value::Int(9)));
        assert_eq!(ev("%a << 2 | 1"), Ok(Value::Int(25)));
        assert_eq!(ev("%a > 5 && $ == 7"), Ok(Value::Int(1)));
        assert_eq!(ev("-%a + 0x10"), Ok(Value::Int(10)));
        assert_eq!(ev("(u8)300"), Ok(Value::Int(44)));
        assert_eq!(ev("2.5 * 2"), Ok(Value::Float(5.0)));
        assert_eq!(ev("%a % 4"), Ok(Value::Int(2)));
        assert_eq!(ev("(7) % 4 + %a%4"), Ok(Value::Int(5)));
        assert_eq!(ev("$ % 4"), Ok(Value::Int(3)));
        let word = 0x1122334455667788u64;
        let addr = &word as *const u64 as usize;
        assert_eq!(ev(&format!("*(u16*){addr}")), Ok(Value::Int(0x7788)));
        assert_eq!(ev(&format!("*{addr}")), Ok(Value::Int(word as i64)));
        assert!(ev("1 +").is_err());
        assert!(ev("%zzz").is_err());
        assert!(ev("1 / 0").is_err());
    }

    #[test]
    fn frontend_source_line_stepping_and_breakpoints() {
        let dir = std::env::temp_dir().join(format!("dark_dbg_fe_{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let dk_path = dir.join("demo.dk");
        let dk_text = "add :: fn(a: i64, b: i64) -> i64 {\n    return a + b\n}\nmain :: fn() -> i64 {\n    x := add(10, 20)\n    return x + 1\n}\n";
        std::fs::write(&dk_path, dk_text).unwrap();
        let file = dk_path.to_string_lossy().replace('\\', "/");

        let ir = format!(
            "func.func private @\"add$42\"(%a: i64, %b: i64) -> i64 {{\n\
               %s = arith.addi %a, %b : i64 loc(\"{file}\":2:12 to 2:17)\n\
               func.return %s : i64 loc(\"{file}\":2:5 to 2:17)\n\
             }}\n\
             func.func @\"main$1\"() -> i64 {{\n\
               %c10 = arith.constant 10 : i64 loc(\"{file}\":5:14 to 5:16)\n\
               %c20 = arith.constant 20 : i64 loc(\"{file}\":5:18 to 5:20)\n\
               %x = func.call @\"add$42\"(%c10, %c20) : (i64, i64) -> i64 loc(\"{file}\":5:10 to 5:21)\n\
               %c1 = arith.constant 1 : i64 loc(\"{file}\":6:16 to 6:17)\n\
               %r = arith.addi %x, %c1 : i64 loc(\"{file}\":6:12 to 6:17)\n\
               func.return %r : i64 loc(\"{file}\":6:5 to 6:17)\n\
             }}\n"
        );

        let vm = Vm::new();
        vm.add_source_named(&ir, &file).unwrap();
        let engine = Arc::new(Engine::new());
        engine.with(|i| {
            i.vm = Some(vm.clone());
            i.source_is_ir = false;
            i.view = crate::View::Source;
        });
        vm.set_debugger(Some(Arc::new(Hook(engine.clone()))));

        let run_vm = vm.clone();
        let runner = std::thread::spawn(move || run_vm.call("main$1", &[]));

        // Initial stop at entry of main$1 (0-based line 4 = 1-based line 5 in demo.dk)
        wait_stopped(&engine);
        {
            let g = engine.lock();
            let stop = g.last_stop.as_ref().unwrap();
            let f = &stop.frames[0];
            assert_eq!(f.unit.source_line(f.op), Some(4));
            let (fname, ftext) = f.unit.source_text_for_op(f.func, f.op).expect("frontend .dk text");
            assert!(fname.ends_with("demo.dk"));
            assert!(ftext.contains("x := add(10, 20)"));
        }

        // `break add` (unmangled!) matches `add$42`, and `break demo.dk:6` (1-based!) matches 0-based line 5.
        engine.exec("break add");
        engine.exec("break demo.dk:6");
        let before = engine.lock().stops;
        engine.exec("continue");
        while engine.lock().stops == before {
            std::thread::sleep(Duration::from_millis(2));
        }
        {
            let g = engine.lock();
            let f = &g.last_stop.as_ref().unwrap().frames[0];
            assert_eq!(f.function, "add$42");
            assert_eq!(f.unit.source_line(f.op), Some(1));
        }

        let before = engine.lock().stops;
        engine.exec("continue");
        while engine.lock().stops == before {
            std::thread::sleep(Duration::from_millis(2));
        }
        {
            let g = engine.lock();
            let f = &g.last_stop.as_ref().unwrap().frames[0];
            assert_eq!(f.function, "main$1");
            assert_eq!(f.unit.source_line(f.op), Some(5));
        }

        engine.exec("continue");
        assert_eq!(runner.join().unwrap().unwrap(), Value::Int(31));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn dark_cst_highlighter_classifies_custom_types_keywords_comments_and_attrs() {
        use crate::pretty::{HighlightKind, highlight_lines};
        let src = r#"// greeting helper
@inline
Point :: struct { x: CustomScalar, y: i64 }
greet :: fn(p: Point, flag: bool) -> CustomResult {
    msg := "hello"
    n := 42
    return p
}
"#;
        let lines = highlight_lines(src);
        assert_eq!(lines.len(), 9);
        // Line 0: comment
        assert!(lines[0].iter().any(|&(_, _, k)| k == HighlightKind::Comment));
        // Line 1: @inline attribute
        assert!(lines[1].iter().any(|&(_, _, k)| k == HighlightKind::Attr));
        // Line 2: `struct` keyword + `CustomScalar` and `i64` classified as Type from CST!
        let line2 = src.lines().nth(2).unwrap();
        let has_span = |line_idx: usize, line_str: &str, needle: &str, want: HighlightKind| {
            lines[line_idx]
                .iter()
                .any(|&(s, e, k)| k == want && &line_str[s..e] == needle)
        };
        assert!(has_span(2, line2, "struct", HighlightKind::Keyword));
        assert!(has_span(2, line2, "CustomScalar", HighlightKind::Type));
        assert!(has_span(2, line2, "i64", HighlightKind::Type));
        // Line 3: `fn` keyword + `Point`, `bool`, `CustomResult` all classified as Type from CST!
        let line3 = src.lines().nth(3).unwrap();
        assert!(has_span(3, line3, "fn", HighlightKind::Keyword));
        assert!(has_span(3, line3, "Point", HighlightKind::Type));
        assert!(has_span(3, line3, "bool", HighlightKind::Type));
        assert!(has_span(3, line3, "CustomResult", HighlightKind::Type));
        // Line 4: string literal
        let line4 = src.lines().nth(4).unwrap();
        assert!(has_span(4, line4, "\"hello\"", HighlightKind::String));
        // Line 5: number literal
        let line5 = src.lines().nth(5).unwrap();
        assert!(has_span(5, line5, "42", HighlightKind::Number));
        // Line 6: return keyword
        let line6 = src.lines().nth(6).unwrap();
        assert!(has_span(6, line6, "return", HighlightKind::Keyword));
    }

    #[test]
    fn dark_locals_deref_alloca_and_print_bare_names() {
        let ir = r#"
func.func private @write_slot(%p: !llvm.ptr, %v: i64) {
  llvm.store %v, %p : i64, !llvm.ptr
  func.return
}
func.func @"main$1"() -> i64 {
  %c1 = arith.constant 1 : i64
  %total = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
  %ten = arith.constant 10 : i64
  func.call @write_slot(%total, %ten) : (!llvm.ptr, i64) -> ()
  %twenty = arith.constant 20 : i64
  func.call @write_slot(%total, %twenty) : (!llvm.ptr, i64) -> ()
  %res = llvm.load %total : !llvm.ptr -> i64
  func.return %res : i64
}
"#;
        let vm = Vm::new();
        vm.add_source_named(ir, "demo.dk").unwrap();
        let engine = Arc::new(Engine::new());
        engine.with(|i| {
            i.vm = Some(vm.clone());
            i.source_is_ir = false;
            i.view = crate::View::Ir;
        });
        vm.set_debugger(Some(Arc::new(Hook(engine.clone()))));
        let run_vm = vm.clone();
        let runner = std::thread::spawn(move || run_vm.call("main$1", &[]));

        wait_stopped(&engine);
        // Step over ops in main$1 until we are right before the second `@write_slot(%total, %twenty)`
        for _ in 0..10 {
            let g = engine.lock();
            let op_text = g
                .last_stop
                .as_ref()
                .map(|s| {
                    let f = &s.frames[0];
                    f.unit
                        .listing(f.func)
                        .iter()
                        .find(|l| l.op == Some(f.op))
                        .map(|l| l.text.clone())
                        .unwrap_or_default()
                })
                .unwrap_or_default();
            drop(g);
            if op_text.contains("%twenty") && op_text.contains("write_slot") {
                break;
            }
            let before = engine.lock().stops;
            engine.exec("nexti");
            let deadline = std::time::Instant::now() + Duration::from_secs(2);
            while engine.lock().stops == before && std::time::Instant::now() < deadline {
                std::thread::sleep(Duration::from_millis(2));
            }
            assert!(engine.lock().stops > before, "nexti did not advance (last op: {op_text})");
        }
        // `print total` (bare name, no `%`) auto-dereferences the `llvm.alloca` slot!
        engine.exec("print total");
        {
            let g = engine.lock();
            assert!(
                g.console.iter().any(|(line, _)| line.contains("$1 = 10")),
                "expected `$1 = 10`, got {:?}",
                g.console
            );
        }
        // Step over `@write_slot(%total, %twenty)` so `%total` now holds 20.
        let before = engine.lock().stops;
        engine.exec("nexti");
        let deadline = std::time::Instant::now() + Duration::from_secs(2);
        while engine.lock().stops == before && std::time::Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(2));
        }
        engine.exec("print total + 5");
        {
            let g = engine.lock();
            assert!(
                g.console.iter().any(|(line, _)| line.contains("$2 = 25")),
                "expected `$2 = 25`, got {:?}",
                g.console
            );
        }
        engine.exec("continue");
        assert_eq!(runner.join().unwrap().unwrap(), Value::Int(20));
    }

    #[test]
    fn smart_step_skips_stdlib_frames_unless_step_all() {
        let dir = std::env::temp_dir().join(format!("dark_dbg_smart_step_{}", std::process::id()));
        let std_dir = dir.join("stdlib/std/core");
        let _ = std::fs::create_dir_all(&std_dir);
        let user_path = dir.join("app.dk");
        let std_path = std_dir.join("int.dk");
        std::fs::write(&user_path, "main :: fn() -> i64 {\n  x := add(1, 2)\n  return x\n}\n").unwrap();
        std::fs::write(&std_path, "add :: fn(a: i64, b: i64) -> i64 {\n  return a + b\n}\n").unwrap();
        let ufile = user_path.to_string_lossy().replace('\\', "/");
        let sfile = std_path.to_string_lossy().replace('\\', "/");

        let ir = format!(
            r#"
func.func @std_add(%a: i64, %b: i64) -> i64 {{
  %s = arith.addi %a, %b : i64 loc("{sfile}":2:3 to 2:15)
  func.return %s : i64 loc("{sfile}":2:3 to 2:15)
}}
func.func @"main$1"() -> i64 {{
  %c1 = arith.constant 1 : i64 loc("{ufile}":2:3 to 2:17)
  %c2 = arith.constant 2 : i64 loc("{ufile}":2:3 to 2:17)
  %x = func.call @std_add(%c1, %c2) : (i64, i64) -> i64 loc("{ufile}":2:3 to 2:17)
  func.return %x : i64 loc("{ufile}":3:3 to 3:11)
}}
"#
        );

        // 1. Default `step` skips `std/core/int.dk` and lands directly on line 3 of `app.dk` (0-based line 2).
        {
            let vm = Vm::new();
            vm.add_source_named(&ir, &ufile).unwrap();
            let engine = Arc::new(Engine::new());
            engine.with(|i| {
                i.vm = Some(vm.clone());
                i.source_is_ir = false;
                i.view = crate::View::Source;
            });
            vm.set_debugger(Some(Arc::new(Hook(engine.clone()))));
            let run_vm = vm.clone();
            let runner = std::thread::spawn(move || run_vm.call("main$1", &[]));
            wait_stopped(&engine);
            let before = engine.lock().stops;
            engine.exec("step");
            while engine.lock().stops == before {
                std::thread::sleep(Duration::from_millis(2));
            }
            {
                let g = engine.lock();
                let f = &g.last_stop.as_ref().unwrap().frames[0];
                assert_eq!(f.function, "main$1", "smart step should skip std/core/int.dk");
                assert_eq!(f.unit.source_line(f.op), Some(2));
            }
            engine.exec("continue");
            assert_eq!(runner.join().unwrap().unwrap(), Value::Int(3));
        }

        // 2. `step all` enters `std/core/int.dk`.
        {
            let vm = Vm::new();
            vm.add_source_named(&ir, &ufile).unwrap();
            let engine = Arc::new(Engine::new());
            engine.with(|i| {
                i.vm = Some(vm.clone());
                i.source_is_ir = false;
                i.view = crate::View::Source;
            });
            vm.set_debugger(Some(Arc::new(Hook(engine.clone()))));
            let run_vm = vm.clone();
            let runner = std::thread::spawn(move || run_vm.call("main$1", &[]));
            wait_stopped(&engine);
            let before = engine.lock().stops;
            engine.exec("step all");
            while engine.lock().stops == before {
                std::thread::sleep(Duration::from_millis(2));
            }
            {
                let g = engine.lock();
                let f = &g.last_stop.as_ref().unwrap().frames[0];
                assert_eq!(f.function, "std_add", "step all should enter std/core/int.dk");
            }
            engine.exec("continue");
            assert_eq!(runner.join().unwrap().unwrap(), Value::Int(3));
        }

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn dap_server_handles_full_session() {
        use std::io::Cursor;
        let dir = std::env::temp_dir().join(format!("dark_dbg_dap_{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let dk_path = dir.join("dap_demo.dk");
        std::fs::write(&dk_path, "main :: fn() -> i64 {\n  x := 10\n  y := x + 32\n  return y\n}\n").unwrap();
        let file = dk_path.to_string_lossy().replace('\\', "/");

        let ir = format!(
            r#"
func.func @"main$1"() -> i64 {{
  %x = arith.constant 10 : i64 loc("{file}":2:3 to 2:10)
  %c32 = arith.constant 32 : i64 loc("{file}":3:3 to 3:14)
  %y = arith.addi %x, %c32 : i64 loc("{file}":3:3 to 3:14)
  func.return %y : i64 loc("{file}":4:3 to 4:11)
}}
"#
        );

        let vm = Arc::new(Vm::new());
        vm.add_source_named(&ir, &file).unwrap();

        let mut req_buf = Vec::new();
        let mut push_req = |seq: u64, cmd: &str, args: serde_json::Value| {
            crate::dap::write_message(
                &mut req_buf,
                &serde_json::json!({
                    "seq": seq,
                    "type": "request",
                    "command": cmd,
                    "arguments": args,
                }),
            )
            .unwrap();
        };
        push_req(1, "initialize", serde_json::json!({}));
        push_req(2, "launch", serde_json::json!({}));
        push_req(
            3,
            "setBreakpoints",
            serde_json::json!({
                "source": { "path": file },
                "breakpoints": [{ "line": 4 }],
            }),
        );
        push_req(4, "configurationDone", serde_json::json!({}));
        push_req(5, "continue", serde_json::json!({}));
        push_req(6, "stackTrace", serde_json::json!({ "threadId": 1 }));
        push_req(7, "variables", serde_json::json!({ "variablesReference": 1 }));
        push_req(8, "evaluate", serde_json::json!({ "expression": "y", "frameId": 0 }));
        push_req(9, "continue", serde_json::json!({}));
        push_req(10, "disconnect", serde_json::json!({}));

        let mut reader = Cursor::new(req_buf);
        let mut resp_buf = Vec::new();
        let res = crate::dap::serve_vm(
            vm,
            "main$1".into(),
            vec![],
            true,
            &mut reader,
            &mut resp_buf,
        )
        .unwrap();
        assert_eq!(res.unwrap(), Value::Int(42));

        // Parse all emitted DAP messages and verify stackTrace, variables, evaluate, and terminated.
        let mut out_reader = Cursor::new(resp_buf);
        let mut msgs = Vec::new();
        while let Some(m) = crate::dap::read_message(&mut out_reader).unwrap() {
            msgs.push(m);
        }
        assert!(msgs.iter().any(|m| m["event"] == "initialized"));
        assert!(msgs.iter().any(|m| m["command"] == "stackTrace"
            && m["body"]["stackFrames"][0]["name"] == "main"
            && m["body"]["stackFrames"][0]["line"] == 4));
        assert!(
            msgs.iter().any(|m| m["command"] == "variables"
                && m["body"]["variables"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .any(|v| v["name"] == "y" && v["value"] == "42")),
            "variables response mismatch; msgs = {msgs:#?}"
        );
        assert!(msgs.iter().any(|m| m["command"] == "evaluate"
            && m["body"]["result"] == "42"));
        assert!(msgs.iter().any(|m| m["event"] == "terminated"));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn programmatic_debugtrap_stops_debugger_and_continues() {
        let ir = r#"
func.func @main() -> i64 {
  %a = arith.constant 10 : i64
  "llvm.intr.debugtrap"() : () -> ()
  %b = arith.constant 32 : i64
  %s = arith.addi %a, %b : i64
  func.return %s : i64
}
"#;
        // Without a debugger attached, `llvm.intr.debugtrap` is a clean no-op in the VM.
        {
            let vm = Vm::new();
            vm.add_source(ir).unwrap();
            assert_eq!(vm.call("main", &[]).unwrap(), Value::Int(42));
        }

        // With a debugger attached, `continue` stops automatically at `llvm.intr.debugtrap`.
        let vm = Vm::new();
        vm.add_source(ir).unwrap();
        let engine = Arc::new(Engine::new());
        engine.with(|i| i.vm = Some(vm.clone()));
        vm.set_debugger(Some(Arc::new(Hook(engine.clone()))));
        let run_vm = vm.clone();
        let runner = std::thread::spawn(move || run_vm.call("main", &[]));

        wait_stopped(&engine);
        let before = engine.lock().stops;
        engine.exec("continue");
        while engine.lock().stops == before {
            std::thread::sleep(Duration::from_millis(2));
        }
        {
            let g = engine.lock();
            assert!(
                g.console.iter().any(|(line, _)| line.contains("debugtrap")),
                "expected debugtrap stop message in console, got {:?}",
                g.console
            );
        }
        engine.exec("continue");
        assert_eq!(runner.join().unwrap().unwrap(), Value::Int(42));
    }
}
