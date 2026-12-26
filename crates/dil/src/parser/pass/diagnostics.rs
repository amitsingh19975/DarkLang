//! Reporting from a pass: at the op's source tokens when it has them, otherwise at a few lines of
//! the IR as it is now (an op the builder made or a pass rewrote has no tokens).
//!
//! The consumer is `Send + Sync`, so a handle can be shared by passes running on several threads
//! and every report goes straight to it. Order between functions reported in parallel is then
//! scheduling-dependent; order within one function is not. How many reports are shown is the
//! consumer's business.

use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};

use dark_lang_common::{
    index::Index,
    lexer::token_buffer::{TokenDiagnosticConverter, TokenIndex},
};
use dark_lang_diagnostics::{
    basic::{DiagnosticBuilder, DiagnosticBuilderContext},
    code_registry::DiagnosticCodeRegistry,
    consumer::Consumer,
    converter::LocationConverter,
    emitter::Emitter,
    errors::{Diag, IntoDiag},
    span::Span,
};

use super::snippet;
use crate::{
    lexer::Tok,
    parser::ir::{
        context::Context,
        ids::{BlockId, OpId, RegionId, ValueId},
        loc::TokenSpanIndex,
        module::Module,
        value::ValueDef,
    },
};

/// What a diagnostic points at.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PassLoc {
    /// An op: its name.
    Op(OpId),
    /// Operand `index` of an op.
    Operand { op: OpId, index: usize },
    /// A block: its label.
    Block(BlockId),
    /// A region: its first line.
    Region(RegionId),
    /// A token of the source (a symbol use, a definition): its own text.
    Token(TokenIndex),
    /// A run of tokens on one line, from the start of the first to the end of the last (`@a::@b` up to the part that failed).
    Tokens(TokenIndex, TokenIndex),
    /// A location of the module's table (a front end's tokens, a name, a call site).
    Loc(crate::parser::ir::loc::LocId),
    /// The `@symbol` a call names.
    Callee(OpId),
    /// Where a value is named: `%b` in the parameter list, or the op that makes it.
    Value(ValueId),
    /// No particular place.
    Module,
}

impl From<OpId> for PassLoc {
    fn from(op: OpId) -> Self {
        PassLoc::Op(op)
    }
}

impl From<ValueId> for PassLoc {
    fn from(value: ValueId) -> Self {
        PassLoc::Value(value)
    }
}

impl From<BlockId> for PassLoc {
    fn from(block: BlockId) -> Self {
        PassLoc::Block(block)
    }
}

impl From<RegionId> for PassLoc {
    fn from(region: RegionId) -> Self {
        PassLoc::Region(region)
    }
}

/// How many errors and warnings were reported, across every handle of a run. Owned by whoever runs
/// the passes (the manager), so counts survive the short-lived handles passes get.
#[derive(Debug, Default)]
pub struct DiagCounts {
    errors: AtomicUsize,
    warnings: AtomicUsize,
}

impl DiagCounts {
    pub fn errors(&self) -> usize {
        self.errors.load(Ordering::Relaxed)
    }

    pub fn warnings(&self) -> usize {
        self.warnings.load(Ordering::Relaxed)
    }
}

pub struct PassDiagnostics<'a> {
    pub(crate) module: &'a Module,
    pub(crate) ctx: &'a Context,
    pub(crate) consumer: &'a Arc<dyn Consumer>,
    pub(crate) codes: &'a Arc<DiagnosticCodeRegistry>,
    counts: &'a DiagCounts,
}

impl<'a> PassDiagnostics<'a> {
    pub(crate) fn new(
        module: &'a Module,
        ctx: &'a Context,
        consumer: &'a Arc<dyn Consumer>,
        codes: &'a Arc<DiagnosticCodeRegistry>,
        counts: &'a DiagCounts,
    ) -> Self {
        Self {
            module,
            ctx,
            consumer,
            codes,
            counts,
        }
    }

    /// An error at `loc` (an op, a block, a region, or a [`PassLoc`]). `diag` is a catalogued
    /// diagnostic (`UnresolvedSymbol::diag(..)`) or a bare message.
    pub fn error_at(&self, loc: impl Into<PassLoc>, diag: impl IntoDiag) {
        self.error_with(loc, diag, |b| b);
    }

    /// An error with labels, notes or fixes added by `enrich`. A diagnostic a user's program can
    /// cause (`Diag::class`) is first offered to the front end's `DiagnosticMapper`, which may word it
    /// again; `enrich` is the IR's wording of the labels and is dropped then.
    pub fn error_with<F>(&self, loc: impl Into<PassLoc>, diag: impl IntoDiag, enrich: F)
    where
        F: for<'d> FnOnce(DiagnosticBuilder<'d, PassLoc>) -> DiagnosticBuilder<'d, PassLoc>,
    {
        use crate::parser::report::{DiagClass, Kind, MapCx, MapperSlot, Report};
        let (loc, diag) = (loc.into(), diag.into_diag());
        if diag.class == DiagClass::User {
            if let Some(mapper) = self.ctx.extension::<MapperSlot>().get() {
                let report = Report {
                    kind: Kind::Raw(diag.clone()),
                    primary: loc,
                    labels: Vec::new(),
                };
                let cx = MapCx {
                    module: self.module,
                    ctx: self.ctx,
                };
                if let Some(mapped) = mapper.map(&cx, &report) {
                    let inlined = PassLocConverter::new(self.ctx, self.module).inlined_from(loc);
                    self.emit_mapped(loc, mapped, inlined);
                    return;
                }
            }
        }
        self.emit_error(loc, diag, enrich);
    }

    /// [`Self::error_with`] without asking the mapper.
    fn emit_error<F>(&self, loc: PassLoc, diag: Diag, enrich: F)
    where
        F: for<'d> FnOnce(DiagnosticBuilder<'d, PassLoc>) -> DiagnosticBuilder<'d, PassLoc>,
    {
        self.counts.errors.fetch_add(1, Ordering::Relaxed);
        let converter = PassLocConverter::new(self.ctx, self.module);
        let emitter = Emitter::with_registry(self.consumer, &converter, self.codes.clone());
        enrich(emitter.error(loc, diag)).emit().ok();
    }

    /// A message in a front end's words.
    fn emit_mapped(
        &self,
        primary: PassLoc,
        mapped: crate::parser::report::Mapped,
        inlined: Vec<PassLoc>,
    ) {
        use crate::parser::report::{Mapped, Tone};
        let Mapped {
            code,
            message,
            primary_label,
            labels,
            notes,
            helps,
        } = mapped;
        // the front end's readers never wrote IR: a place with no source position (a block argument, an op the
        // lowering made) is left out, and an error at one moves to the nearest place that has one
        let (primary, primary_label, labels, inlined) = {
            let converter = PassLocConverter::new(self.ctx, self.module);
            let inlined: Vec<_> = inlined.into_iter().filter(|&loc| converter.has_source(loc)).collect();
            let labels: Vec<_> = labels.into_iter().filter(|&(_, loc, _)| converter.has_source(loc)).collect();
            if converter.has_source(primary) {
                (primary, primary_label, labels, inlined)
            } else {
                let near = labels.first().map(|l| l.1).or_else(|| inlined.first().copied());
                (near.unwrap_or(PassLoc::Module), None, labels, inlined)
            }
        };
        let mut diag = Diag::plain(message);
        if let Some(code) = code {
            // the front end's code is new to the registry the first time it is used
            if !self.codes.contains(code) {
                let _ = self.codes.register(code);
            }
            diag.code = code;
        }
        self.emit_error(primary, diag, |mut b| {
            if let Some(text) = primary_label {
                b = b.found_at_loc(primary, text);
            }
            for (tone, loc, text) in labels {
                b = match tone {
                    Tone::Note => b.note_at_loc(loc, text),
                    Tone::Moved => b.error_at_loc(loc, text),
                };
            }
            for caller in inlined {
                b = b.note_at_loc(caller, "inlined from here");
            }
            for note in notes {
                b = b.note(note);
            }
            for help in helps {
                b = b.help(help);
            }
            b
        });
    }

    /// Shows what an analysis found: in the words of the front end's `DiagnosticMapper` when
    /// there is one that has some, else in the IR's. Where the ops were inlined from is added.
    pub fn report(&self, report: &crate::parser::report::Report) {
        use crate::parser::report::{MapCx, MapperSlot, Rendered, Tone, render_default};
        let cx = MapCx {
            module: self.module,
            ctx: self.ctx,
        };
        let inlined = PassLocConverter::new(self.ctx, self.module).inlined_from(report.primary);
        if let Some(mapped) = self
            .ctx
            .extension::<MapperSlot>()
            .get()
            .and_then(|m| m.map(&cx, report))
        {
            self.emit_mapped(report.primary, mapped, inlined);
            return;
        }
        let Rendered { diag, labels } = render_default(&cx, report);
        if self.ctx.extension::<MapperSlot>().get().is_some() {
            // a kind the front end has no words for: the IR's words, still without the IR itself
            let mapped = crate::parser::report::Mapped {
                code: Some(diag.code),
                message: diag.message.clone(),
                labels: labels.into_iter().map(|(t, l, s)| (t, l, s.into())).collect(),
                helps: diag.help.iter().cloned().collect(),
                notes: diag.notes.clone(),
                ..Default::default()
            };
            self.emit_mapped(report.primary, mapped, inlined);
            return;
        }
        self.emit_error(report.primary, diag, |mut b| {
            for (tone, loc, text) in labels {
                b = match tone {
                    Tone::Note => b.note_at_loc(loc, text),
                    Tone::Moved => b.error_at_loc(loc, text),
                };
            }
            for caller in inlined {
                b = b.note_at_loc(caller, "inlined from here");
            }
            b
        });
    }

    pub fn warning_at(&self, loc: impl Into<PassLoc>, diag: impl IntoDiag) {
        self.warning_with(loc, diag, |b| b);
    }

    /// A warning with labels, notes or a help message added by `enrich`.
    pub fn warning_with<F>(&self, loc: impl Into<PassLoc>, diag: impl IntoDiag, enrich: F)
    where
        F: for<'d> FnOnce(DiagnosticBuilder<'d, PassLoc>) -> DiagnosticBuilder<'d, PassLoc>,
    {
        self.counts.warnings.fetch_add(1, Ordering::Relaxed);
        let converter = PassLocConverter::new(self.ctx, self.module);
        let emitter = Emitter::with_registry(self.consumer, &converter, self.codes.clone());
        enrich(emitter.warn(loc.into(), diag)).emit().ok();
    }

    /// An error at operand `index` of `op`.
    pub fn error_at_operand(&self, op: OpId, index: usize, diag: impl IntoDiag) {
        self.error_at(PassLoc::Operand { op, index }, diag);
    }

    /// An error at what defines `value`: its op, the block that takes it as an argument, or the
    /// module for a function parameter.
    pub fn error_at_value(&self, value: ValueId, diag: impl IntoDiag) {
        let loc = match self.module.value(value).def {
            ValueDef::OpResult { op } => PassLoc::Op(op),
            ValueDef::BlockArg { block, .. } => PassLoc::Block(block),
            ValueDef::FuncParam { .. } | ValueDef::Undefined => PassLoc::Module,
        };
        self.error_at(loc, diag);
    }

    pub fn error_count(&self) -> usize {
        self.counts.errors()
    }

    pub fn warning_count(&self) -> usize {
        self.counts.warnings()
    }

    pub fn has_errors(&self) -> bool {
        self.error_count() > 0
    }
}

/// Turns a [`PassLoc`] into a marker in the original source when the IR came from text, and into
/// a printed snippet of the IR when it did not.
pub struct PassLocConverter<'a> {
    ctx: &'a Context,
    module: &'a Module,
    tokens: TokenDiagnosticConverter<'a, Tok>,
}

impl<'a> PassLocConverter<'a> {
    pub fn new(ctx: &'a Context, module: &'a Module) -> Self {
        Self {
            ctx,
            module,
            tokens: TokenDiagnosticConverter::new(&module.buf),
        }
    }

    /// The source span recorded for `loc`, if it has one.
    fn recorded(&self, loc: PassLoc) -> Option<TokenSpanIndex> {
        let span = match loc {
            PassLoc::Op(op) => self.module.ops.get(op)?.name_span,
            PassLoc::Operand { op, index } => {
                let data = self.module.ops.get(op)?;
                match data.operands.get(index) {
                    Some(used) if used.span.is_valid() => used.span,
                    _ => data.name_span,
                }
            }
            PassLoc::Block(block) => self.module.blocks.get(block)?.label_span,
            PassLoc::Loc(_) => return None,
            PassLoc::Callee(op) => self.module.ops.get(op)?.name_span,
            PassLoc::Value(v) => self.module.values.get(v)?.name_span,
            PassLoc::Region(_) | PassLoc::Token(_) | PassLoc::Tokens(..) | PassLoc::Module => return None,
        };
        span.is_valid().then_some(span)
    }

    fn snippet(&self, loc: PassLoc) -> Option<snippet::Snippet> {
        // under a front end (it installed its words for the reports) the IR is never shown
        if self.ctx.extension::<crate::parser::report::MapperSlot>().get().is_some() {
            return None;
        }
        match loc {
            PassLoc::Op(op) => snippet::op_snippet(self.ctx, self.module, op, None),
            PassLoc::Operand { op, index } => {
                snippet::op_snippet(self.ctx, self.module, op, Some(index))
            }
            PassLoc::Block(block) => snippet::block_snippet(self.ctx, self.module, block),
            PassLoc::Region(region) => snippet::region_snippet(self.ctx, self.module, region),
            PassLoc::Loc(_) => None,
            PassLoc::Callee(op) => snippet::symbol_snippet(self.ctx, self.module, op),
            PassLoc::Value(v) => match self.module.values.get(v)?.def {
                ValueDef::OpResult { op } => snippet::op_snippet(self.ctx, self.module, op, None),
                ValueDef::BlockArg { block, .. } => {
                    snippet::block_snippet(self.ctx, self.module, block)
                }
                ValueDef::FuncParam { .. } | ValueDef::Undefined => None,
            },
            PassLoc::Token(_) | PassLoc::Tokens(..) => None,
            PassLoc::Module => None,
        }
    }
}

impl PassLocConverter<'_> {
    /// The call sites a place was inlined from, nearest first: the callers of the `callsite` locations
    /// of an op that came from an inlined body.
    pub(crate) fn inlined_from(&self, loc: PassLoc) -> Vec<PassLoc> {
        use crate::parser::ir::loc::Loc;
        let mut out = Vec::new();
        let mut id = self.loc_id(loc);
        while id.is_valid() {
            match self.module.location(id) {
                Loc::Callsite { callee, caller } => {
                    out.push(PassLoc::Loc(*caller));
                    id = *callee;
                }
                _ => break,
            }
        }
        out
    }

    /// Whether `loc` can be shown in source text, rather than as a printed piece of the IR.
    fn has_source(&self, loc: PassLoc) -> bool {
        use crate::parser::ir::loc::Loc;
        let mut work = vec![self.loc_id(loc)];
        while let Some(id) = work.pop() {
            if !id.is_valid() {
                continue;
            }
            match self.module.location(id) {
                Loc::Source { .. } => return true,
                Loc::Callsite { callee, caller } => work.extend([*callee, *caller]),
                Loc::Fused { locs, .. } => work.extend(locs.iter().copied()),
                Loc::Tagged { base, .. } => work.push(*base),
                Loc::File { .. } | Loc::FileRange { .. } | Loc::Name(_) | Loc::Unknown => {}
            }
        }
        self.recorded(loc).is_some()
    }

    /// The location of what `loc` names, as the module records it.
    fn loc_id(&self, loc: PassLoc) -> crate::parser::ir::loc::LocId {
        use crate::parser::ir::loc::LocId;
        let none = LocId::INVALID;
        match loc {
            PassLoc::Loc(id) => id,
            PassLoc::Operand { op, index } => self.module.ops.get(op).map_or(none, |o| {
                // the variable's own place when the front end said it, else the whole op's
                match o.operand_locs.get(index) {
                    Some(l) if l.is_valid() => *l,
                    _ => o.loc,
                }
            }),
            PassLoc::Op(op) | PassLoc::Callee(op) => {
                self.module.ops.get(op).map_or(none, |o| o.loc)
            }
            PassLoc::Value(v) => match self.module.values.get(v) {
                Some(value) if value.loc.is_valid() => value.loc,
                Some(value) => match value.def {
                    ValueDef::OpResult { op } => self.module.ops.get(op).map_or(none, |o| o.loc),
                    _ => none,
                },
                None => none,
            },
            _ => none,
        }
    }

    /// The location the front end gave what `loc` names, as a span of its own buffer.
    fn front_end_span(
        &self,
        loc: PassLoc,
        context: &mut dyn DiagnosticBuilderContext,
    ) -> Option<Span> {
        let id = self.loc_id(loc);
        if !id.is_valid() {
            return None;
        }
        self.resolve(id, context)
    }

    /// A location as a span: the front end's tokens, the callee of a call site (else its caller), the first of a fusion.
    fn resolve(
        &self,
        id: crate::parser::ir::loc::LocId,
        context: &mut dyn DiagnosticBuilderContext,
    ) -> Option<Span> {
        use crate::parser::ir::loc::Loc;
        match self.module.location(id) {
            Loc::Source {
                source,
                first,
                last,
            } => {
                let sources = self
                    .ctx
                    .extension::<crate::parser::ir::source::SourceRegistry>();
                sources.get(*source)?.span(*first, *last, context)
            }
            // (what was expanded from a macro may have no tokens of its own: the place that used it then)
            Loc::Callsite { callee, caller } => self.resolve(*callee, context).or_else(|| self.resolve(*caller, context)),
            Loc::Fused { locs, .. } => locs
                .iter()
                .filter(|l| l.is_valid())
                .find_map(|l| self.resolve(*l, context)),
            Loc::Tagged { base, .. } => self.resolve(*base, context),
            Loc::File { .. } | Loc::FileRange { .. } | Loc::Name(_) | Loc::Unknown => None,
        }
    }

    /// The `%name` that is operand `index` of `op`, found in the source: uses are not recorded with
    /// a span (that would cost every parse), so the tokens after the op's name are searched,
    /// skipping the earlier operands that are the same value.
    fn operand_span(
        &self,
        op: OpId,
        index: usize,
        context: &mut dyn DiagnosticBuilderContext,
    ) -> Option<Span> {
        let data = self.module.ops.get(op)?;
        let used = data.operands.get(index)?;
        if used.span.is_valid() || !data.name_span.is_valid() {
            return None;
        }
        let first = self.module.get_token_span(data.name_span).start_index();
        let value = self.module.values.get(used.value)?;
        if !first.is_valid() || !value.name.is_valid() {
            return None;
        }
        let skip = data.operands[..index]
            .iter()
            .filter(|u| u.value == used.value)
            .count();
        self.find_percent(first, self.module.get_ident(value.name), skip, context)
    }

    /// The `@name` a call names, from the `@` to the end of the name.
    fn symbol_span(&self, op: OpId, context: &mut dyn DiagnosticBuilderContext) -> Option<Span> {
        let (at, name) = callee_tokens(self.module, op)?;
        let buf = &self.module.buf;
        {
            let marker = self.tokens.convert(at, context)?;
            let stop = buf.get_token_offset(name) as usize + buf.get_token_text(name).len();
            let from = marker.start();
            Some(if stop > from && buf.get_line(at) == buf.get_line(name) {
                Span::from_size(from, stop - from)
            } else {
                marker
            })
        }
    }

    /// The `%wanted` after token `from` (the `skip`-th one), as one span.
    fn find_percent(
        &self,
        from: TokenIndex,
        wanted: &str,
        mut skip: usize,
        context: &mut dyn DiagnosticBuilderContext,
    ) -> Option<Span> {
        let buf = &self.module.buf;
        let start = from.value() as usize;
        let end = (start + 96).min(buf.size());
        for i in start + 1..end.saturating_sub(1) {
            let percent = TokenIndex::from_raw(i as _);
            if buf.get_kind(percent) != Tok::Percentage {
                continue;
            }
            let name = TokenIndex::from_raw((i + 1) as _);
            if buf.get_token_text(name) != wanted {
                continue;
            }
            if skip > 0 {
                skip -= 1;
                continue;
            }
            let marker = self.tokens.convert(percent, context)?;
            let stop = buf.get_token_offset(name) as usize + buf.get_token_text(name).len();
            let at = marker.start();
            return Some(
                if stop > at && buf.get_line(percent) == buf.get_line(name) {
                    Span::from_size(at, stop - at)
                } else {
                    marker
                },
            );
        }
        None
    }
}

/// The tokens of the `@name` a call names: the `@` and the name after it, found after the call's own name in the source.
pub(crate) fn callee_tokens(module: &Module, op: OpId) -> Option<(TokenIndex, TokenIndex)> {
    let data = module.ops.get(op)?;
    if !data.name_span.is_valid() {
        return None;
    }
    let first = module.get_token_span(data.name_span).start_index();
    let buf = &module.buf;
    let start = first.value() as usize;
    let end = (start + 24).min(buf.size());
    (start + 1..end.saturating_sub(1))
        .map(|i| TokenIndex::from_raw(i as _))
        .find(|&at| buf.get_kind(at) == Tok::At)
        .map(|at| (at, TokenIndex::from_raw((at.value() + 1) as _)))
}

impl LocationConverter for PassLocConverter<'_> {
    type LocT = PassLoc;

    fn convert(&self, loc: PassLoc, context: &mut dyn DiagnosticBuilderContext) -> Option<Span> {
        // the front end's own source, when the op or value says where it came from
        if let Some(span) = self.front_end_span(loc, context) {
            return Some(span);
        }
        // a callee is the name that is wrong, not the call that holds it: the marker goes under `@name`
        if let PassLoc::Callee(op) = loc {
            if let Some(span) = self.symbol_span(op, context) {
                return Some(span);
            }
        }
        if let PassLoc::Operand { op, index } = loc {
            if let Some(span) = self.operand_span(op, index, context) {
                return Some(span);
            }
        }
        // a parameter is named in the signature of the function whose entry block takes it
        if let PassLoc::Value(v) = loc {
            let value = self.module.values.get(v)?;
            if value.name.is_valid() {
                if let ValueDef::BlockArg { block, .. } = value.def {
                    let region = self.module.blocks.get(block)?.parent;
                    let is_entry = self.module.regions.get(region)?.blocks.first() == Some(&block);
                    let owner = self.module.regions.get(region)?.parent;
                    let name_span = self.module.ops.get(owner)?.name_span;
                    if is_entry && name_span.is_valid() {
                        let first = self.module.get_token_span(name_span).start_index();
                        if let Some(span) =
                            self.find_percent(first, self.module.get_ident(value.name), 0, context)
                        {
                            return Some(span);
                        }
                    }
                }
            }
        }
        if let PassLoc::Token(token) = loc {
            return token
                .is_valid()
                .then(|| self.tokens.convert(token, context))
                .flatten();
        }
        if let PassLoc::Tokens(first, last) = loc {
            let marker = first
                .is_valid()
                .then(|| self.tokens.convert(first, context))
                .flatten()?;
            let buf = &self.module.buf;
            if last.is_valid() && last != first && buf.get_line(first) == buf.get_line(last) {
                let end = buf.get_token_offset(last) as usize + buf.get_token_text(last).len();
                let start = marker.start();
                if end > start {
                    return Some(Span::from_size(start, end - start));
                }
            }
            return Some(marker);
        }
        if let Some(recorded) = self.recorded(loc) {
            let span = self.module.get_token_span(recorded);
            let first: TokenIndex = span.start_index();
            if span.is_valid() && first.is_valid() {
                if let Some(marker) = self.tokens.convert(first, context) {
                    // the whole span when it is on one line, not just its first token
                    let last = span.end_index();
                    let buf = &self.module.buf;
                    if last.is_valid() && last != first && buf.get_line(first) == buf.get_line(last)
                    {
                        let end =
                            buf.get_token_offset(last) as usize + buf.get_token_text(last).len();
                        let start = marker.start();
                        if end > start {
                            return Some(Span::from_size(start, end - start));
                        }
                    }
                    return Some(marker);
                }
            }
        }
        self.snippet(loc).map(|s| s.show(context))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{builder::prelude::*, testing::convert::run};
    use dark_lang_diagnostics::consumer::StringConsumer;

    fn op_named(module: &Module, name: &str) -> OpId {
        module
            .ops
            .iter()
            .find(|(_, o)| module.get_string(o.name) == name)
            .map(|(id, _)| id)
            .unwrap_or_else(|| panic!("no op named {name}"))
    }

    #[test]
    fn a_parsed_op_is_reported_at_its_source() {
        let c = run(
            "func.func @f(%a: i32) -> i32 {\n  %0 = arith.addi %a, %a : i32\n  func.return %0 : i32\n}",
        );
        let capture = StringConsumer::new();
        let consumer: Arc<dyn Consumer> = capture.clone();
        let codes = dark_lang_diagnostics::code_registry();
        let counts = DiagCounts::default();
        let diagnostics = PassDiagnostics::new(&c.module, &c.ctx, &consumer, &codes, &counts);

        diagnostics.error_at(op_named(&c.module, "arith.addi"), "this add is suspicious");
        let out = capture.take();
        assert!(out.contains("this add is suspicious"), "{out}");
        assert!(out.contains("<test>"), "points into the source: {out}");
        assert!(!out.contains("generated-ir"), "{out}");
        assert_eq!(
            (diagnostics.error_count(), diagnostics.warning_count()),
            (1, 0)
        );
    }

    #[test]
    fn under_a_front_end_the_ir_is_never_printed() {
        struct Words;
        impl crate::parser::report::DiagnosticMapper for Words {
            fn map(
                &self,
                _: &crate::parser::report::MapCx<'_>,
                _: &crate::parser::report::Report,
            ) -> Option<crate::parser::report::Mapped> {
                None
            }
        }
        let mut b = Builder::new();
        let i32 = b.i32();
        b.func("f")
            .arg("a", i32)
            .returns(&[i32])
            .define(|b, a| b.addi(a[0], a[0]));
        let built = b.finish().expect("builds");
        built
            .ctx
            .extension::<crate::parser::report::MapperSlot>()
            .set(Some(Arc::new(Words)));
        let capture = StringConsumer::new();
        let consumer: Arc<dyn Consumer> = capture.clone();
        let codes = dark_lang_diagnostics::code_registry();
        let counts = DiagCounts::default();
        let diagnostics =
            PassDiagnostics::new(&built.module, &built.ctx, &consumer, &codes, &counts);

        diagnostics.error_at(op_named(&built.module, "arith.addi"), "built, no tokens");
        let out = capture.take();
        assert!(out.contains("built, no tokens"), "{out}");
        assert!(!out.contains("generated-ir") && !out.contains("arith.addi"), "{out}");
    }

    #[test]
    fn a_built_op_is_reported_at_a_printed_snippet() {
        let mut b = Builder::new();
        let i32 = b.i32();
        b.func("f")
            .arg("a", i32)
            .returns(&[i32])
            .define(|b, a| b.addi(a[0], a[0]));
        let built = b.finish().expect("builds");
        let capture = StringConsumer::new();
        let consumer: Arc<dyn Consumer> = capture.clone();
        let codes = dark_lang_diagnostics::code_registry();
        let counts = DiagCounts::default();
        let diagnostics =
            PassDiagnostics::new(&built.module, &built.ctx, &consumer, &codes, &counts);

        let add = op_named(&built.module, "arith.addi");
        diagnostics.error_at(add, "built, no tokens");
        diagnostics.error_at_operand(add, 1, "the second operand");
        diagnostics.warning_at(add, "just a warning");
        let out = capture.take();
        assert!(out.contains("generated-ir:op"), "{out}");
        assert!(
            out.contains("arith.addi %a, %a"),
            "the op is printed: {out}"
        );
        assert!(out.contains("the second operand"), "{out}");
        assert_eq!(
            (diagnostics.error_count(), diagnostics.warning_count()),
            (2, 1)
        );
    }

    #[test]
    fn a_value_is_reported_at_what_defines_it() {
        let mut b = Builder::new();
        let i32 = b.i32();
        let mut sum = None;
        b.func("f").arg("a", i32).define(|b, a| {
            sum = Some(b.addi(a[0], a[0]));
        });
        let built = b.finish().expect("builds");
        let capture = StringConsumer::new();
        let consumer: Arc<dyn Consumer> = capture.clone();
        let codes = dark_lang_diagnostics::code_registry();
        let counts = DiagCounts::default();
        let diagnostics =
            PassDiagnostics::new(&built.module, &built.ctx, &consumer, &codes, &counts);
        diagnostics.error_at_value(sum.unwrap().id, "bad value");
        let out = capture.take();
        assert!(
            out.contains("bad value") && out.contains("arith.addi"),
            "{out}"
        );
        assert!(diagnostics.has_errors());
    }
}
