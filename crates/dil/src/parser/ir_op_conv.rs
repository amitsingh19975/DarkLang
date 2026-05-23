use dark_lang_common::lexer::token_buffer::TokenIndex;
use dark_lang_diagnostics::emitter::Emitter;

use super::{
    cst::{Cst, IrNodeIndex},
    ir::{attr::IrAttrValue, context::Context, ids::TypeId, module::IrModule},
    op::IrDialect,
};

/// Conversion callbacks called by `IrConverter` when it encounters a node
/// that belongs to a dialect.  One method per `ParseContext` variant.
///
/// All methods have a default no-op / `false` / `None` implementation so
/// dialects only need to override the contexts they actually handle.
pub trait IrDialectConverter: IrDialect {
    // ── ParseContext::ModuleItem ─────────────────────────────────────────────
    /// Convert a dialect-owned module-level item (e.g. `affine.map @m = ...`).
    ///
    /// Return `true` if handled; `false` falls back to a generic
    /// `IrDialectDecl::unresolved` placeholder.
    fn convert_module_item(
        &self,
        _node: IrNodeIndex,
        _cst: &Cst,
        _ctx: &Context,
        _module: &mut IrModule,
        _emitter: &Emitter<'_, TokenIndex>,
    ) -> bool {
        false
    }

    // ── ParseContext::BlockOp ────────────────────────────────────────────────
    /// Convert a dialect op that appears inside a function block.
    ///
    /// Return `true` if handled; `false` falls back to generic op lowering.
    fn convert_block_op(
        &self,
        _node: IrNodeIndex,
        _cst: &Cst,
        _ctx: &Context,
        _module: &mut IrModule,
        _emitter: &Emitter<'_, TokenIndex>,
    ) -> bool {
        false
    }

    // ── ParseContext::AttrAlias ──────────────────────────────────────────────
    /// Convert the RHS of `#name = <dialect-defined-value>`.
    ///
    /// Return `true` if handled; `false` falls back to
    /// `IrAliasValue::Dialect { resolved: false }`.
    fn convert_attr_alias(
        &self,
        _node: IrNodeIndex,
        _cst: &Cst,
        _ctx: &Context,
        _module: &mut IrModule,
        _emitter: &Emitter<'_, TokenIndex>,
    ) -> bool {
        false
    }

    // ── ParseContext::TypeAlias ──────────────────────────────────────────────
    /// Convert the RHS of `!name = <dialect-defined-type>`.
    ///
    /// Return `true` if handled; `false` falls back to `TypeId::INVALID`.
    fn convert_type_alias(
        &self,
        _node: IrNodeIndex,
        _cst: &Cst,
        _ctx: &Context,
        _module: &mut IrModule,
        _emitter: &Emitter<'_, TokenIndex>,
    ) -> bool {
        false
    }

    // ── ParseContext::AttrValue ──────────────────────────────────────────────
    /// Convert a dialect-defined attribute value inside `{ key = <here> }`.
    ///
    /// Return `Some(val)` if handled; `None` falls back to
    /// `IrAttrValue::Dialect { resolved: false }`.
    ///
    /// No emitter: dialect converters should return `None` on error and let
    /// the caller emit a diagnostic at the node level.
    fn convert_attr_value(
        &self,
        _node: IrNodeIndex,
        _cst: &Cst,
        _ctx: &Context,
        _module: &mut IrModule,
    ) -> Option<IrAttrValue> {
        None
    }

    // ── ParseContext::TypeInner ──────────────────────────────────────────────
    /// Convert a dialect-defined type after `!`.
    ///
    /// Return `Some(id)` if handled; `None` falls back to `TypeId::INVALID`.
    ///
    /// No emitter: return `None` on error; caller handles the fallback.
    fn convert_type(
        &self,
        _node: IrNodeIndex,
        _cst: &Cst,
        _ctx: &Context,
        _module: &mut IrModule,
    ) -> Option<TypeId> {
        None
    }
}
