//! The `mem` dialect — a unified memory dialect over raw pointers (`!ptr<!T>`)
//! and shaped buffers (`!memref<!T, …>`). One namespace, one op name per
//! operation; the operand type picks the abstraction.
//!
//! Most ops round-trip through the generic printer. Bracket access
//! (`%m[%i, %j]`), `mem.gep`, and the `mem.cast %p : !src to !dst` signature need
//! bespoke printing — see the `dump` hook.

mod ops;
mod type_infer;

use std::fmt;

use dark_lang_common::index::Index;
use dark_lang_diagnostics::annotated_string::AnnotatedString;

use crate::{
    lexer::tokens::IrTokenKind as T,
    parser::{
        cst::{
            dialect::{IrCstParser, Tail},
            grammar,
            kind::NodeKind,
            parser::Parser,
        },
        dialect::{IrDialect, MatchRule, ParseContext},
        ir::{
            context::Context,
            dumper::{DumpItem, Writer},
            module::Module,
            op::Op,
        },
        op_flags::OpFlags,
    },
};

use ops::MemOp;

#[derive(Debug, Default)]
pub struct MemDialect;

impl IrDialect for MemDialect {
    fn name(&self) -> &'static str {
        "mem"
    }

    fn match_rules(&self) -> &'static [MatchRule] {
        &[MatchRule::Prefix("mem.")]
    }

    fn valid_ops(&self) -> &'static [&'static str] {
        ops::VALID_OPS
    }

    fn flags(&self, name: &str) -> OpFlags {
        MemOp::parse(name).map_or(OpFlags::empty(), MemOp::flags)
    }

    fn as_cst_parser(&self) -> Option<&dyn IrCstParser> {
        Some(self)
    }

    fn type_infer(&self, op_name: &str) -> Option<&dyn crate::parser::dialect::TypeInfer> {
        matches!(
            MemOp::parse(op_name),
            Some(MemOp::Load | MemOp::Gep | MemOp::Realloc | MemOp::Atomic | MemOp::Meta)
        )
        .then_some(self)
    }

    /// Bespoke printing. Access ops reconstruct `%base[%i, …]`; `mem.cast` prints
    /// its `: !src to !dst` signature. Everything else round-trips generically.
    fn dump(
        &self,
        writer: &mut Writer<'_>,
        ctx: &Context,
        module: &Module,
        item: DumpItem<'_>,
    ) -> Option<fmt::Result> {
        let DumpItem::Operation(op) = item else {
            return None;
        };
        match MemOp::parse(module.get_string(op.op_name))? {
            // `%base[idx…]` (load, gep) — 1 leading non-index operand.
            MemOp::Load | MemOp::Gep => Some(write_access(writer, ctx, module, op, 1)),
            // `%base[idx…], %val` (store) — value trails the indices.
            MemOp::Store => Some(write_store(writer, ctx, module, op)),
            MemOp::Cast => Some(write_cast(writer, ctx, module, op)),
            _ => None,
        }
    }
}

impl IrCstParser for MemDialect {
    fn parse_op(&self, p: &mut Parser, op: &str, _ctx: ParseContext) -> bool {
        let Some(shape) = MemOp::parse(op) else {
            p.emit_unknown_op(op, p.op_name_tok(), self.name(), self.valid_ops());
            return false;
        };

        // One `syntax:` help for the whole op — any plain `expect`/`value_id`
        // error inside carries it, no per-call enrichment. The thunk is only
        // rendered if an error actually fires.
        p.syntax_scope(syntax_thunk(shape), |p| {
            let sig = Tail::TYPE_SIG | Tail::ATTR_DICT;
            match shape {
                // `%base[%i, …]` — base value, optional bracketed indices.
                MemOp::Load | MemOp::Gep => {
                    grammar::value_id(p);
                    self.brackets(p);
                    self.op_tail(p, sig);
                }
                // `%base[%i, …], %val` — destination first, value last.
                MemOp::Store => {
                    grammar::value_id(p);
                    self.brackets(p);
                    p.expect(T::Comma);
                    grammar::value_id(p);
                    self.op_tail(p, sig);
                }
                // `%p [: !T]`.
                MemOp::Free => {
                    grammar::value_id(p);
                    self.op_tail(p, sig);
                }
                // `%p` — no signature.
                MemOp::Prefetch => {
                    grammar::value_id(p);
                    self.op_tail(p, Tail::ATTR_DICT);
                }
                // `%m [, N] : !index`.
                MemOp::Meta => {
                    grammar::value_id(p);
                    if p.eat(T::Comma) {
                        self.index(p);
                    }
                    self.op_tail(p, sig);
                }
                // `%src : !src to !dst`.
                MemOp::Cast => {
                    grammar::value_id(p);
                    self.cast_sig(p);
                    self.op_tail(p, Tail::ATTR_DICT);
                }
                // `@name : !T`.
                MemOp::GlobalDef | MemOp::GlobalRef => {
                    grammar::global_ref(p);
                    self.op_tail(p, sig);
                }
                // `[attrs]`.
                MemOp::Fence => {
                    self.op_tail(p, Tail::ATTR_DICT);
                }
                // Flat operand list (alloc, copy, realloc, atomics, shape, dma).
                MemOp::Alloc
                | MemOp::Copy
                | MemOp::Realloc
                | MemOp::Atomic
                | MemOp::Shape
                | MemOp::Dma => {
                    grammar::operand_list(p);
                    self.op_tail(p, sig);
                }
            }
        });
        true
    }
}

impl MemDialect {
    /// Optional `[ %i, %j, … ]` after a base value — the indices become operands.
    fn brackets(&self, p: &mut Parser) {
        if !p.eat(T::LBracket) {
            return;
        }
        if !p.at(T::RBracket) {
            self.index(p);
            while p.eat(T::Comma) {
                self.index(p);
            }
        }
        p.expect(T::RBracket);
    }

    /// One index: a value `%i` or a static literal.
    fn index(&self, p: &mut Parser) {
        if p.at(T::Percentage) {
            grammar::value_id(p);
        } else {
            grammar::literal(p);
        }
    }

    /// `: !src to !dst` — the cast signature (its own `CastTypeSig` node).
    fn cast_sig(&self, p: &mut Parser) {
        if !p.at(T::Colon) {
            return;
        }
        let m = p.start();
        p.bump(T::Colon);
        grammar::type_expr(p);
        p.expect_kw("to");
        grammar::type_expr(p);
        m.complete(p, NodeKind::CastTypeSig);
    }
}

/// A fn-pointer thunk that builds the op's `syntax:` help lazily. Each arm is a
/// non-capturing closure → a plain fn pointer (no allocation to set the scope).
fn syntax_thunk(shape: MemOp) -> fn() -> AnnotatedString {
    match shape {
        MemOp::Load => || syntax_example(MemOp::Load),
        MemOp::Store => || syntax_example(MemOp::Store),
        MemOp::Gep => || syntax_example(MemOp::Gep),
        MemOp::Cast => || syntax_example(MemOp::Cast),
        _ => || syntax_example(MemOp::Alloc),
    }
}

/// A `syntax: <form>` help message, highlighted via the shared `.syntax(|s| …)`
/// builder (values cyan, ops blue, types green, punctuation dim). Shown on a
/// parse error for the ops with bespoke syntax.
fn syntax_example(shape: MemOp) -> AnnotatedString {
    let b = AnnotatedString::builder().plain("syntax: ");
    match shape {
        // %r = mem.load %m[%i, %j] : !T
        MemOp::Load => b.syntax(|s| {
            s.value("%r")
                .punct(" = ")
                .op("mem.load")
                .plain(" ")
                .value("%m")
                .punct("[")
                .value("%i")
                .punct(", ")
                .value("%j")
                .punct("] : ")
                .ty("!T")
        }),
        // mem.store %m[%i, %j], %val
        MemOp::Store => b.syntax(|s| {
            s.op("mem.store")
                .plain(" ")
                .value("%m")
                .punct("[")
                .value("%i")
                .punct(", ")
                .value("%j")
                .punct("], ")
                .value("%val")
        }),
        // %r = mem.gep %base[%i] : (!ptr<!T>, !i64) -> !ptr<!T>
        MemOp::Gep => b.syntax(|s| {
            s.value("%r")
                .punct(" = ")
                .op("mem.gep")
                .plain(" ")
                .value("%base")
                .punct("[")
                .value("%i")
                .punct("] : (")
                .ty("!ptr<!T>")
                .punct(", ")
                .ty("!i64")
                .punct(") -> ")
                .ty("!ptr<!T>")
        }),
        // %r = mem.cast %p : !src to !dst
        MemOp::Cast => b.syntax(|s| {
            s.value("%r")
                .punct(" = ")
                .op("mem.cast")
                .plain(" ")
                .value("%p")
                .punct(" : ")
                .ty("!src")
                .plain(" ")
                .keyword("to")
                .plain(" ")
                .ty("!dst")
        }),
        _ => b.plain("mem.<op> %operands… : <type>"),
    }
    .build()
}

/// `<name> <base…>[idx…] [attrs] [: sig]` — the first `base_count` operands print
/// bare; any remaining operands are bracketed indices.
fn write_access(
    writer: &mut Writer<'_>,
    ctx: &Context,
    module: &Module,
    op: &Op,
    base_count: usize,
) -> fmt::Result {
    writer.write_str(module.get_string(op.op_name))?;
    writer.write_str(" ")?;

    let base_count = base_count.min(op.operands.len());
    for (index, operand) in op.operands[..base_count].iter().enumerate() {
        if index != 0 {
            writer.write_str(", ")?;
        }
        writer.write_operand(ctx, module, operand)?;
    }

    let indices = &op.operands[base_count..];
    if !indices.is_empty() {
        writer.write_str("[")?;
        for (index, operand) in indices.iter().enumerate() {
            if index != 0 {
                writer.write_str(", ")?;
            }
            writer.write_operand(ctx, module, operand)?;
        }
        writer.write_str("]")?;
    }

    if op.attrs.is_valid() {
        writer.write_str(" ")?;
        writer.write_attrs(ctx, module, op.attrs)?;
    }
    if let Some(signature) = &op.type_sig {
        writer.write_str(" : ")?;
        writer.write_type_signature(ctx, module, signature)?;
    }
    Ok(())
}

/// `mem.store <base>[idx…], <value> [attrs] [: sig]`.
///
/// The destination leads and the stored value trails, so the value is the last
/// operand and everything between it and the base is a bracketed index.
fn write_store(writer: &mut Writer<'_>, ctx: &Context, module: &Module, op: &Op) -> fmt::Result {
    writer.write_str(module.get_string(op.op_name))?;
    writer.write_str(" ")?;

    // `[base, indices…, value]`; anything shorter is malformed, so fall back to
    // printing what is there rather than panicking in the dumper.
    let Some((value, base_and_indices)) = op.operands.split_last() else {
        return Ok(());
    };
    let Some((base, indices)) = base_and_indices.split_first() else {
        return writer.write_operand(ctx, module, value);
    };

    writer.write_operand(ctx, module, base)?;
    if !indices.is_empty() {
        writer.write_str("[")?;
        for (index, operand) in indices.iter().enumerate() {
            if index != 0 {
                writer.write_str(", ")?;
            }
            writer.write_operand(ctx, module, operand)?;
        }
        writer.write_str("]")?;
    }
    writer.write_str(", ")?;
    writer.write_operand(ctx, module, value)?;

    if op.attrs.is_valid() {
        writer.write_str(" ")?;
        writer.write_attrs(ctx, module, op.attrs)?;
    }
    if let Some(signature) = &op.type_sig {
        writer.write_str(" : ")?;
        writer.write_type_signature(ctx, module, signature)?;
    }
    Ok(())
}

/// `<name> <operand> : <src> to <dst> [attrs]`.
fn write_cast(writer: &mut Writer<'_>, ctx: &Context, module: &Module, op: &Op) -> fmt::Result {
    writer.write_str(module.get_string(op.op_name))?;
    writer.write_str(" ")?;
    if let Some(operand) = op.operands.first() {
        writer.write_operand(ctx, module, operand)?;
    }
    if let Some(signature) = &op.type_sig {
        writer.write_str(" : ")?;
        if let Some(&src) = signature.inputs.first() {
            writer.write_type(ctx, module, src)?;
        }
        writer.write_str(" to ")?;
        if let Some(&dst) = signature.outputs.first() {
            writer.write_type(ctx, module, dst)?;
        }
    }
    if op.attrs.is_valid() {
        writer.write_str(" ")?;
        writer.write_attrs(ctx, module, op.attrs)?;
    }
    Ok(())
}
