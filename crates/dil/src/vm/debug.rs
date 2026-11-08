//! Hooks for a debugger. The VM asks the installed [`Debugger`] before every op it interprets ([`Debugger::check`], cheap: it decides from where the VM is
//! whether to stop), and when the answer is yes it hands over the whole call stack ([`Debugger::stop`]) and waits: the debugger runs on the thread that
//! interprets, so it can block on its own user interface and nothing else needs to be synchronised. Without a debugger the cost is one branch per op.

use std::sync::Arc;

use dark_lang_common::index::Index;

use super::{Activation, Unit, Value};
use crate::parser::ir::{
    context::Context,
    dumper::Writer,
    ids::{BlockId, OpId, ValueId},
    module::Module,
};

/// Where the VM is, before an op runs.
pub struct StepEvent<'a> {
    /// How many calls are active (1 in the function called from outside).
    pub depth: usize,
    pub function: &'a str,
    pub op: OpId,
    /// Position in the function: block index and op index in the block (`0, 0` is the first op).
    pub block: usize,
    pub pc: usize,
}

/// What to do after a stop.
pub enum Control {
    Resume,
    /// Stop the program: the call returns this error.
    Abort(String),
}

pub trait Debugger: Send + Sync {
    /// Whether to stop before this op (called for every op, so keep it cheap).
    fn check(&self, event: &StepEvent<'_>) -> bool;
    /// The program is stopped before `stop.frames[0].op`; return to go on.
    fn stop(&self, stop: &Stop) -> Control;
}

/// The call stack at a stop, innermost frame first.
pub struct Stop {
    pub frames: Vec<FrameView>,
}

/// One active call.
pub struct FrameView {
    pub function: String,
    pub unit: DebugUnit,
    /// The `func.func` op.
    pub func: OpId,
    pub block: BlockId,
    /// The op that runs next (for a caller: the call in progress).
    pub op: OpId,
    /// The values the function has defined so far (those not set yet read as zero).
    pub values: Vec<(ValueId, Value)>,
}

/// A compiled piece of IR, to look at.
#[derive(Clone)]
pub struct DebugUnit(pub(super) Arc<Unit>);

impl DebugUnit {
    pub fn ctx(&self) -> &Context {
        &self.0.ctx
    }

    pub fn module(&self) -> &Module {
        &self.0.module
    }

    /// The name a value is printed with (`%x`; `%_` when it has none).
    pub fn value_name(&self, value: ValueId) -> String {
        let v = self.module().value(value);
        format!("%{}", if v.name.is_valid() { self.module().get_ident(v.name) } else { "_" })
    }

    /// The IR of a function line by line: a block header, then its ops. `op` is the op a line is, if it is one.
    pub fn listing(&self, func: OpId) -> Vec<Line> {
        let (ctx, module) = (self.ctx(), self.module());
        let mut lines = Vec::new();
        let Some(&region) = module.op(func).regions.first() else { return lines };
        for &block in &module.region(region).blocks {
            let mut text = String::new();
            let _ = Writer::new(&mut text).write_block(ctx, module, block);
            // `write_block` prints the ops too: the header is its first line
            let header = text.lines().next().unwrap_or("").to_owned();
            lines.push(Line { block, op: None, text: header });
            for op in module.block_ops(block) {
                let mut text = String::new();
                let _ = Writer::new(&mut text).write_op(ctx, module, op);
                lines.push(Line { block, op: Some(op), text: format!("  {text}") });
            }
        }
        lines
    }
}

/// A line of [`DebugUnit::listing`].
pub struct Line {
    pub block: BlockId,
    pub op: Option<OpId>,
    pub text: String,
}

pub(super) fn frames(acts: &[Activation], regs: &[Value]) -> Vec<FrameView> {
    acts.iter()
        .rev()
        .map(|a| {
            let block = &a.code.blocks[a.block];
            FrameView {
                function: a.name.to_string(),
                unit: DebugUnit(a.unit.clone()),
                func: a.func,
                block: block.id,
                op: block.instrs.get(a.pc).map(|i| i.op).unwrap_or(OpId::INVALID),
                values: a.code.defined.iter().map(|&(v, slot)| (v, regs[a.base + slot].clone())).collect(),
            }
        })
        .collect()
}
