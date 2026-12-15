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
    /// The name of the op (`func.call`, `llvm.load`...).
    pub name: &'a str,
    /// Position in the function: block index and op index in the block (`0, 0` is the first op).
    pub block: usize,
    pub pc: usize,
    /// The interpreting thread (see [`thread_key`]).
    pub thread: u64,
    /// The values of the running function, for conditions and watchpoints.
    pub regs: &'a dyn Registers,
    /// The module unit of the running op, for front-end source file/line resolution.
    pub unit: &'a DebugUnit,
}

/// Reads the values of the function that is about to run an op.
pub trait Registers {
    fn get(&self, value: ValueId) -> Option<Value>;
    /// The value named `name` (without the `%`).
    fn named(&self, name: &str) -> Option<Value>;
}

/// A number that tells the threads that interpret apart.
pub fn thread_key() -> u64 {
    use std::hash::{Hash, Hasher};
    let mut h = std::collections::hash_map::DefaultHasher::new();
    std::thread::current().id().hash(&mut h);
    h.finish()
}

/// A value the debugger changes in a stopped frame (frame 0 is the innermost).
pub struct Edit {
    pub frame: usize,
    pub value: ValueId,
    pub to: Value,
}

/// What to do after a stop.
pub enum Control {
    Resume(Vec<Edit>),
    /// Stop the program: the call returns this error.
    Abort(String),
}

pub trait Debugger: Send + Sync {
    /// Whether to stop before this op (called for every op, so keep it cheap).
    fn check(&self, event: &StepEvent<'_>) -> bool;
    /// The program is stopped before `stop.frames[0].op`; return to go on.
    fn stop(&self, stop: &Stop) -> Control;
    /// The op at `stop.frames[0].op` failed with `message` (a memory error, a trap): the program is stopped there to be looked at, and the error goes on
    /// when it is let go. Nothing by default.
    fn fault(&self, _stop: &Stop, _message: &str) {}
    /// [`Debugger::fault`], with the report of the panic when the op that failed was one (`cf.panic`, `cf.assert`): the message, the source it marks. A
    /// debugger that wants to show it overrides this; by default it is a plain fault.
    fn fault_report(
        &self,
        stop: &Stop,
        message: &str,
        _report: Option<&super::panic::PanicReport>,
    ) {
        self.fault(stop, message);
    }
}

/// The call stack at a stop, innermost frame first.
#[derive(Clone)]
pub struct Stop {
    pub thread: u64,
    pub thread_name: Option<String>,
    pub frames: Vec<FrameView>,
}

/// One active call.
#[derive(Clone)]
pub struct FrameView {
    pub function: String,
    pub unit: DebugUnit,
    /// The `func.func` op.
    pub func: OpId,
    pub block: BlockId,
    /// The op that runs next (for a caller: the call in progress).
    pub op: OpId,
    /// The values the function defines (those not set yet read as zero).
    pub values: Vec<(ValueId, Value)>,
}

impl FrameView {
    /// The value named `name` (without the `%`).
    pub fn named(&self, name: &str) -> Option<&Value> {
        self.values
            .iter()
            .find(|(v, _)| self.unit.value_name(*v) == format!("%{name}"))
            .map(|(_, x)| x)
    }
}

/// The registers of the running function, as the debugger reads them.
pub(super) struct Live<'a> {
    pub code: &'a super::code::FuncCode,
    pub regs: &'a [Value],
    pub unit: &'a Unit,
}

impl Registers for Live<'_> {
    fn get(&self, value: ValueId) -> Option<Value> {
        self.code
            .slot(value)
            .and_then(|s| self.regs.get(s))
            .cloned()
    }

    fn named(&self, name: &str) -> Option<Value> {
        let module = &self.unit.module;
        self.code
            .defined
            .iter()
            .find(|&&(v, _)| {
                let n = module.value(v).name;
                n.is_valid() && module.get_ident(n) == name
            })
            .and_then(|&(v, _)| self.get(v))
    }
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

    /// The type of a value as written (`i64`, `memref<4xf32>`).
    pub fn value_type(&self, value: ValueId) -> String {
        let mut text = String::new();
        let _ = Writer::new(&mut text).write_type(
            self.ctx(),
            self.module(),
            self.module().value(value).ty,
        );
        text
    }

    /// The name a value is printed with (`%x`; `%_` when it has none).
    pub fn value_name(&self, value: ValueId) -> String {
        let v = self.module().value(value);
        format!(
            "%{}",
            if v.name.is_valid() {
                self.module().get_ident(v.name)
            } else {
                "_"
            }
        )
    }

    /// The `func.func` op of the function called `name`.
    pub fn function_op(&self, name: &str) -> Option<OpId> {
        let module = self.module();
        module.block_ops(module.module_block()).find(|&op| {
            module.op(op).sym_name.is_valid()
                && module.get_ident(module.op(op).sym_name) == name
                && !module.op(op).regions.is_empty()
        })
    }

    /// The op of function `func` that makes the value called `name` (without the `%`): the op whose result has that name, or the first op of the
    /// block whose argument it is.
    pub fn value_def(&self, func: OpId, name: &str) -> Option<OpId> {
        let module = self.module();
        let &region = module.op(func).regions.first()?;
        for &block in &module.region(region).blocks {
            let named = |v: ValueId| {
                let n = module.value(v).name;
                n.is_valid() && module.get_ident(n) == name
            };
            if module.block(block).args.iter().any(|&a| named(a)) {
                return module.block_ops(block).next();
            }
            for op in module.block_ops(block) {
                if module.op(op).results.iter().any(|&(r, _)| named(r)) {
                    return Some(op);
                }
            }
        }
        None
    }

    /// The name of the source (a path, or `<input>`).
    pub fn name(&self) -> &str {
        &self.0.name
    }

    /// Where `op` is marked in the source (line, column and length, all 0 based): the symbol it names (`@malloc` of a call) when it names one, else its
    /// own name (`arith.divsi`); `None` when the op was not written in the source.
    pub fn source_position(&self, op: OpId) -> Option<(usize, usize, usize)> {
        let module = self.module();
        // the symbol an op names (the callee of a call, the function of `func.constant`): as a token when the IR kept where it was written
        let mut symbol_name: Option<String> = None;
        let symbol = match self.ctx().get_attr(module.op(op).attrs) {
            Some(crate::parser::ir::attr::AttrValue::Dict(items, _)) => {
                items
                    .iter()
                    .find_map(|(_, v)| match self.ctx().get_attr(*v) {
                        Some(crate::parser::ir::attr::AttrValue::SymbolRef(path, span)) => {
                            symbol_name = path.last().map(|id| module.get_ident(*id).to_owned());
                            span.is_valid().then_some(*span)
                        }
                        _ => None,
                    })
            }
            _ => None,
        };
        let from_symbol = symbol.is_some();
        let span_id = match symbol {
            Some(span) => span,
            None => module.op(op).name_span,
        };
        if !span_id.is_valid() {
            return None;
        }
        let span = module.get_token_span(span_id);
        if !span.is_valid() {
            return None;
        }
        // when the symbol has no token of its own, it is found in the text of the line (`@malloc` after the op's name)
        if !from_symbol {
            if let Some(name) = &symbol_name {
                let first = span.start_index();
                let line =
                    usize::try_from(module.buf.get_line_number_from_token_index(first)).ok()?;
                let col = usize::try_from(module.buf.get_column_number(first))
                    .ok()?
                    .saturating_sub(1);
                if let Some(text) = self.source_text().lines().nth(line) {
                    let wanted = format!("@{name}");
                    let start = text.char_indices().nth(col).map(|(i, _)| i).unwrap_or(0);
                    if let Some(found) = text[start..].find(&wanted) {
                        let at = text[..start + found].chars().count();
                        return Some((line, at, wanted.chars().count()));
                    }
                }
            }
        }
        // from the start of the first token to the end of the last one of the span (one line)
        let (first, last) = (
            span.start_index(),
            if span.len() == 0 {
                span.start_index()
            } else {
                span.end_index()
            },
        );
        let line = usize::try_from(module.buf.get_line_number_from_token_index(first)).ok()?;
        let col = usize::try_from(module.buf.get_column_number(first))
            .ok()?
            .saturating_sub(1);
        let width = if module.buf.get_line_number_from_token_index(last)
            == module.buf.get_line_number_from_token_index(first)
        {
            let end = module.buf.get_token_offset(last) as usize
                + module.buf.get_token_text(last).chars().count();
            end.saturating_sub(module.buf.get_token_offset(first) as usize)
        } else {
            module.buf.get_token_text(first).chars().count()
        };
        Some((line, col, width.max(1)))
    }

    /// Where a location of a capture table is written (its file, line, columns and the text of the line), for a debugger that lists the parts.
    pub fn resolve_capture(&self, loc: crate::parser::ir::loc::LocId) -> Option<crate::parser::ir::source::SourcePosition> {
        self.resolve_loc(loc, 0)
    }

    /// Where the front end wrote what `op` is made from, when it said (a `Loc::Source` on the op): its file, line and text, not the IR's.
    pub fn front_end_position(
        &self,
        op: OpId,
    ) -> Option<crate::parser::ir::source::SourcePosition> {
        let loc = self.module().op(op).loc;
        // an op tagged with a capture table points at what the table says the whole expression is (matching PanicReport::primary)
        self.module()
            .capture_span(loc, "whole")
            .and_then(|whole| self.resolve_loc(whole, 0))
            .or_else(|| self.resolve_loc(loc, 0))
    }

    fn resolve_loc(
        &self,
        id: crate::parser::ir::loc::LocId,
        _depth: usize,
    ) -> Option<crate::parser::ir::source::SourcePosition> {
        crate::parser::ir::source::position_of(self.ctx(), self.module(), id)
    }

    /// Where `op` of `func` is, for a stack trace: **the front end's source** when the op (or, for an op a pass made, the nearest op of the function) has a
    /// location there, else the IR text. Only the source the user wrote is shown when there is one.
    pub fn located(
        &self,
        func: OpId,
        op: OpId,
    ) -> Option<crate::parser::ir::source::SourcePosition> {
        if let Some(p) = self.front_end_position(op) {
            return Some(p);
        }
        // an op a pass made: the nearest op of the function the front end placed (before it, else after it)
        let module = self.module();
        if let Some(&region) = module.op(func).regions.first() {
            let (mut before, mut after, mut seen) = (None, None, false);
            'search: for &block in &module.region(region).blocks {
                for o in module.block_ops(block) {
                    if o == op {
                        seen = true;
                        continue;
                    }
                    if let Some(p) = self.front_end_position(o) {
                        if seen {
                            after = Some(p);
                            break 'search;
                        }
                        before = Some(p);
                    }
                }
            }
            // (only when the function has a front-end position at all, else the IR text is all there is)
            if let Some(p) = before.or(after) {
                if self.source_position(op).is_none() {
                    return Some(p);
                }
            }
        }
        let (line, col, len) = self.nearest_position(func, op)?;
        let text = self
            .source_text()
            .lines()
            .nth(line)
            .unwrap_or("")
            .to_owned();
        Some(crate::parser::ir::source::SourcePosition {
            file: self.name().to_owned(),
            line,
            col,
            len,
            text,
        })
    }

    /// The position of `op` in the source, or when a pass made it (a lowering's call of `malloc`, say) the position of the op before it in the function
    /// (else the first after it that has one): where the code it comes from was written.
    pub fn nearest_position(&self, func: OpId, op: OpId) -> Option<(usize, usize, usize)> {
        if let Some(p) = self.source_position(op) {
            return Some(p);
        }
        let module = self.module();
        let &region = module.op(func).regions.first()?;
        let mut before = None;
        let mut after = None;
        let mut seen = false;
        for &block in &module.region(region).blocks {
            for o in module.block_ops(block) {
                if o == op {
                    seen = true;
                    continue;
                }
                if let Some(p) = self.source_position(o) {
                    if seen {
                        after = Some(p);
                        break;
                    }
                    before = Some(p);
                }
            }
            if after.is_some() {
                break;
            }
        }
        before.or(after)
    }

    /// The program text this unit was parsed from.
    pub fn source_text(&self) -> &str {
        self.module().buf.source().as_str()
    }

    /// Returns `(file_name, full_source_text)` for `op` in `func`: prefers the front end's
    /// source file (`.dk`) via `Loc::Source` (or nearest front-end op in `func`), falling back
    /// to the parsed `.dil` buffer text.
    pub fn source_text_for_op(&self, func: OpId, op: OpId) -> Option<(String, String)> {
        let (ctx, module) = (self.ctx(), self.module());
        if let Some(found) = crate::parser::ir::source::source_text_of(ctx, module, module.op(op).loc) {
            return Some(found);
        }
        if let Some(&region) = module.op(func).regions.first() {
            let (mut before, mut after, mut seen) = (None, None, false);
            'search: for &block in &module.region(region).blocks {
                for o in module.block_ops(block) {
                    if o == op {
                        seen = true;
                        continue;
                    }
                    if let Some(found) =
                        crate::parser::ir::source::source_text_of(ctx, module, module.op(o).loc)
                    {
                        if seen {
                            after = Some(found);
                            break 'search;
                        }
                        before = Some(found);
                    }
                }
            }
            if let Some(found) = before.or(after) {
                return Some(found);
            }
        }
        let text = self.source_text();
        if !text.is_empty() {
            Some((self.name().to_owned(), text.to_owned()))
        } else {
            None
        }
    }

    /// Returns `(file_name, line_0_based)` for `op`, preferring front-end `.dk` locations over `.dil` spans.
    pub fn source_file_and_line(&self, op: OpId) -> Option<(String, usize)> {
        if let Some(p) = self.front_end_position(op) {
            return Some((p.file, p.line));
        }
        let line = self.dil_source_line(op)?;
        Some((self.name().to_owned(), line))
    }

    fn dil_source_line(&self, op: OpId) -> Option<usize> {
        let module = self.module();
        let span_id = module.op(op).name_span;
        if !span_id.is_valid() {
            return None;
        }
        let span = module.get_token_span(span_id);
        if !span.is_valid() {
            return None;
        }
        let n = module
            .buf
            .get_line_number_from_token_index(span.start_index());
        usize::try_from(n).ok()
    }

    /// The line (0 based) of the source an op was written on (front-end `.dk` line when available,
    /// else parsed `.dil` line); `None` for an op a pass made with no source location.
    pub fn source_line(&self, op: OpId) -> Option<usize> {
        if let Some(p) = self.front_end_position(op) {
            return Some(p.line);
        }
        self.dil_source_line(op)
    }

    /// The IR of a function line by line: a block header, then its ops. `op` is the op a line is, if it is one.
    pub fn listing(&self, func: OpId) -> Vec<Line> {
        let (ctx, module) = (self.ctx(), self.module());
        let mut lines = Vec::new();
        let Some(&region) = module.op(func).regions.first() else {
            return lines;
        };
        for &block in &module.region(region).blocks {
            let mut text = String::new();
            let _ = Writer::new(&mut text).write_block(ctx, module, block);
            // `write_block` prints the ops too: the header is its first line
            let header = text.lines().next().unwrap_or("").to_owned();
            lines.push(Line {
                block,
                op: None,
                text: header,
                body: false,
                source: None,
            });
            for op in module.block_ops(block) {
                let mut text = String::new();
                let _ = Writer::new(&mut text).write_op(ctx, module, op);
                // an op with a body (a loop) is several lines: the first is the op, the rest are its body, indented as it is written
                let mut rows = text.lines();
                lines.push(Line {
                    block,
                    op: Some(op),
                    text: format!("  {}", rows.next().unwrap_or("")),
                    body: false,
                    source: self.source_line(op),
                });
                // the rows after it are what is inside it: the ops in its regions, in the order they are written, are the ops of the rows that name them
                let mut inner = Vec::new();
                nested_ops(module, op, &mut inner);
                let mut next = 0;
                for row in rows {
                    let found = op_name_of(row).and_then(|name| {
                        inner[next..]
                            .iter()
                            .position(|&o| module.get_string(module.op(o).name) == name)
                    });
                    let nested = found.map(|k| {
                        next += k + 1;
                        inner[next - 1]
                    });
                    lines.push(Line {
                        block,
                        op: nested,
                        text: format!("  {row}"),
                        body: true,
                        source: nested.and_then(|o| self.source_line(o)),
                    });
                }
            }
        }
        // an op a pass made sits where the op before it was
        let mut last = None;
        for line in &mut lines {
            if line.op.is_some() {
                match line.source {
                    Some(l) => last = Some(l),
                    None => line.source = last,
                }
            }
        }
        lines
    }
}

/// A line of [`DebugUnit::listing`].
#[derive(Clone)]
pub struct Line {
    pub block: BlockId,
    pub op: Option<OpId>,
    pub text: String,
    /// The line is part of the body of the op above it (a loop's), not a block or an op of its own.
    pub body: bool,
    /// The line of the source this op comes from (0 based): its own, else that of the nearest op before it that has one (an op made by a pass).
    pub source: Option<usize>,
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
                op: block
                    .instrs
                    .get(a.pc)
                    .map(|i| i.op)
                    .unwrap_or(OpId::INVALID),
                values: a
                    .code
                    .defined
                    .iter()
                    .map(|&(v, slot)| (v, regs[a.base + slot].clone()))
                    .collect(),
            }
        })
        .collect()
}

/// The ops in the regions of `op`, and in theirs, in the order they are written.
fn nested_ops(module: &crate::parser::ir::module::Module, op: OpId, out: &mut Vec<OpId>) {
    for &region in &module.op(op).regions {
        for &block in &module.region(region).blocks {
            for inner in module.block_ops(block) {
                out.push(inner);
                nested_ops(module, inner, out);
            }
        }
    }
}

/// The name of the op a printed row begins (`%x = arith.addi %a, %b` is `arith.addi`, `scf.reduce(%v : i64) {` is `scf.reduce`), if it begins one.
fn op_name_of(row: &str) -> Option<&str> {
    let row = row.trim_start();
    // results come first: `%a, %b = name …`
    let rest = match row.strip_prefix('%') {
        Some(_) => row.split_once(" = ")?.1,
        None => row,
    };
    let end = rest
        .find(|c: char| !(c.is_ascii_alphanumeric() || c == '.' || c == '_'))
        .unwrap_or(rest.len());
    let name = &rest[..end];
    (name.contains('.') && !name.starts_with('^')).then_some(name)
}
