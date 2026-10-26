//! `--print-ir-before=<pass>`, `--print-ir-after=<pass>`, `--print-ir-after-all`,
//! `--print-ir-after-change`.

use super::hooks::{Instrumentation, PassEvent, Verdict};

/// Which passes to print around.
#[derive(Debug, Clone)]
pub enum PrintFilter {
    None,
    All,
    Named(Vec<String>),
}

pub struct IrPrintHook {
    pub before: PrintFilter,
    pub after: PrintFilter,
    /// Only print after a pass that reported `Changed` (the common debugging question).
    pub only_if_changed: bool,
    // out: Mutex<Box<dyn Write + Send>>, so output of parallel passes does not interleave
}

impl IrPrintHook {
    pub fn new(_before: PrintFilter, _after: PrintFilter) -> Self {
        todo!()
    }
}

impl Instrumentation for IrPrintHook {
    fn before_pass(&self, _e: &PassEvent<'_>) {
        todo!("print the target's subtree, not the whole module: Writer::write_op(ctx, module, e.target)")
    }

    fn after_pass(&self, _e: &PassEvent<'_>) -> Verdict {
        todo!("header line: `// -----// IR after <pass> on <target> //----- //`")
    }
}
