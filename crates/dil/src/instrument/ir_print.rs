use std::{io::Write, sync::Mutex};

use dark_lang_common::index::Index;

use crate::{
    instrument::hooks::{Instrumentation, PassEvent, PassStatus, Verdict},
    parser::ir::dumper::Writer,
};

#[derive(Debug, Clone)]
pub enum PrintFilter {
    None,
    All,
    Named(Vec<String>),
}

impl PrintFilter {
    fn matches(&self, pass: &str) -> bool {
        match self {
            PrintFilter::None => false,
            PrintFilter::All => true,
            PrintFilter::Named(names) => names.iter().any(|n| n == pass),
        }
    }
}

pub struct IrPrintHook {
    pub before: PrintFilter,
    pub after: PrintFilter,
    /// Only print after a pass that reported `Changed` (the common debugging question). A failed
    /// pass is always printed.
    pub only_if_changed: bool,
    /// One lock around the writer, and each print is a single `write_all`, so the output of passes
    /// running on several threads does not interleave.
    out: Mutex<Box<dyn Write + Send>>,
}

impl IrPrintHook {
    /// Prints to stderr.
    pub fn new(before: PrintFilter, after: PrintFilter) -> Self {
        Self::with_output(before, after, std::io::stderr())
    }

    /// Prints to `out` (a file, or a buffer in tests).
    pub fn with_output(
        before: PrintFilter,
        after: PrintFilter,
        out: impl Write + Send + 'static,
    ) -> Self {
        Self {
            before,
            after,
            only_if_changed: false,
            out: Mutex::new(Box::new(out)),
        }
    }

    pub fn only_if_changed(mut self, on: bool) -> Self {
        self.only_if_changed = on;
        self
    }

    /// `// -----// IR <when> <pass> on <op> //----- //`, then the target's subtree.
    fn print(&self, when: &str, e: &PassEvent<'_>) {
        if !e.module.ops.contains(e.target) {
            return; // the pass erased its own target: nothing to show
        }
        let mut text = String::new();
        let mut writer = Writer::new(&mut text);
        let written = if e.target == e.module.root {
            writer.write_module(e.ctx, e.module)
        } else {
            writer.write_op(e.ctx, e.module, e.target)
        };
        if written.is_err() {
            return;
        }
        let target = e.module.op(e.target);
        let mut on = e.module.get_string(target.name).to_owned();
        if target.sym_name.is_valid() {
            on.push_str(" @");
            on.push_str(e.module.get_ident(target.sym_name));
        }
        let mut block = format!("// -----// IR {when} {} on {on} //----- //\n{text}", e.pass);
        if !block.ends_with('\n') {
            block.push('\n');
        }
        block.push('\n');
        if let Ok(mut out) = self.out.lock() {
            out.write_all(block.as_bytes()).ok();
        }
    }
}

impl Instrumentation for IrPrintHook {
    fn needs_whole_module(&self) -> bool {
        true
    }

    fn before_pass(&self, e: &PassEvent<'_>) {
        if self.before.matches(e.pass) {
            self.print("before", e);
        }
    }

    fn after_pass(&self, e: &PassEvent<'_>) -> Verdict {
        let skip = self.only_if_changed && e.status == PassStatus::Unchanged;
        if !skip && self.after.matches(e.pass) {
            self.print("after", e);
        }
        Verdict::Continue
    }
}

#[cfg(test)]
mod tests {
    use std::{
        sync::{Arc, Mutex as StdMutex},
        time::Duration,
    };

    use super::*;
    use crate::builder::prelude::*;

    /// A writer the test can read back.
    #[derive(Clone, Default)]
    struct Capture(Arc<StdMutex<Vec<u8>>>);

    impl Write for Capture {
        fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
            self.0.lock().unwrap().extend_from_slice(buf);
            Ok(buf.len())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    impl Capture {
        fn text(&self) -> String {
            String::from_utf8(self.0.lock().unwrap().clone()).unwrap()
        }
    }

    fn event<'a>(
        built: &'a crate::builder::Built,
        pass: &'static str,
        status: PassStatus,
    ) -> PassEvent<'a> {
        let func = built.module.body_ops(built.module.root).next().unwrap();
        PassEvent {
            pass,
            target: func,
            module: &built.module,
            ctx: &built.ctx,
            status,
            duration: Duration::ZERO,
            thread: 0,
        }
    }

    fn module() -> crate::builder::Built {
        let mut b = Builder::new();
        let i32 = b.i32();
        b.func("f")
            .arg("a", i32)
            .returns(&[i32])
            .define(|b, a| b.addi(a[0], a[0]));
        b.finish().expect("builds")
    }

    #[test]
    fn prints_the_targets_subtree_with_a_header() {
        let built = module();
        let out = Capture::default();
        let hook = IrPrintHook::with_output(PrintFilter::All, PrintFilter::None, out.clone());
        hook.before_pass(&event(&built, "cse", PassStatus::Unchanged));
        let text = out.text();
        assert!(
            text.starts_with("// -----// IR before cse on func.func @f //----- //\n"),
            "{text}"
        );
        assert!(text.contains("arith.addi %a, %a"), "{text}");
        assert!(text.ends_with("\n\n"), "{text}");
    }

    #[test]
    fn filters_by_pass_name_and_by_change() {
        let built = module();
        let out = Capture::default();
        let hook = IrPrintHook::with_output(
            PrintFilter::None,
            PrintFilter::Named(vec!["dce".into()]),
            out.clone(),
        )
        .only_if_changed(true);
        // another pass: nothing
        assert_eq!(
            hook.after_pass(&event(&built, "cse", PassStatus::Changed)),
            Verdict::Continue
        );
        // the right pass, but it changed nothing: nothing
        hook.after_pass(&event(&built, "dce", PassStatus::Unchanged));
        assert_eq!(out.text(), "");
        // the right pass, and it changed something
        hook.after_pass(&event(&built, "dce", PassStatus::Changed));
        assert!(
            out.text().contains("IR after dce on func.func @f"),
            "{}",
            out.text()
        );
    }

    #[test]
    fn the_module_target_prints_the_whole_module() {
        let built = module();
        let out = Capture::default();
        let hook = IrPrintHook::with_output(PrintFilter::None, PrintFilter::All, out.clone());
        let mut e = event(&built, "verify", PassStatus::Changed);
        e.target = built.module.root;
        hook.after_pass(&e);
        assert!(out.text().contains("func.func @f"), "{}", out.text());
    }
}
