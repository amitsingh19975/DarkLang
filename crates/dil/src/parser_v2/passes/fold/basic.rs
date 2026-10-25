//! Interface between the generic folding pass and individual dialects.
//!
//! The pass classifies each operand before invoking a dialect hook. A hook can
//! leave the operation unchanged, replace its results with known constants or
//! existing SSA values, and describe how a shared constant should be emitted
//! in that dialect.

use dark_lang_common::value_store::IdentifierId;
use smallvec::SmallVec;

use crate::parser::{
    ir::{
        context::Context,
        ids::{TypeId, ValueId},
        module::Module,
        op::Op,
        operand::Operand,
    },
    passes::fold::const_value::{ConstId, ConstStore},
};

/// The information known about an operand when a fold hook runs.
pub enum FoldOperand {
    /// The operand resolves to an interned constant.
    Constant(ConstId),
    /// The operand is an SSA value whose defining operation is not constant.
    Value(ValueId),
    /// The operand has no value identity suitable for folding, such as a
    /// literal or symbol reference not recognized by the dialect.
    Other,
}

/// A replacement for one result of a folded operation.
pub enum FoldResult {
    /// Materialize an interned constant of the result type.
    Constant(ConstId),
    /// Reuse an existing SSA value.
    Value(ValueId),
}

/// The decision returned by a dialect fold hook.
pub enum FoldOutcome {
    /// Keep the operation and its results unchanged.
    NoChange,
    /// Replace the operation results in positional order.
    Fold(SmallVec<[FoldResult; 2]>),
}

/// Read-only state supplied to [`DialectFold::fold`].
pub struct FoldCtx<'a> {
    /// Operation being considered for folding.
    pub op: &'a Op,
    /// Classified operands, in the same order as [`Op::operands`].
    pub operands: &'a [FoldOperand],
    /// Resolved result types used to validate type- and width-dependent folds.
    pub result_types: &'a [TypeId],
    /// IR context that owns identifiers, attributes, and types.
    pub ctx: &'a Context,
    /// Module containing the operation.
    pub module: &'a Module,
    /// Pass-local interner for constructing/reading fold constants.
    pub consts: &'a ConstStore,
}

/// Instructions for materializing a shared constant as a dialect operation.
pub struct ConstRecipe {
    /// Name of the constant-like operation to create.
    pub op_name: IdentifierId,
    /// Literal operand accepted by that operation.
    pub operand: Operand,
}

/// Constant-folding hooks implemented by dialects.
///
/// Constants are represented by [`ConstId`] while folds are being computed.
/// This trait is responsible for translating between that representation and
/// the concrete constant operations used by a dialect.
pub trait DialectFold {
    /// Attempts to fold `cx.op` using its classified operands.
    fn fold(&self, cx: &FoldCtx<'_>) -> FoldOutcome;

    /// Converts a literal operand into the shared constant representation.
    ///
    /// This is separate from [`DialectFold::constant_value`], which reads the
    /// results of an existing constant-producing operation. Returning `None`
    /// leaves the operand classified as [`FoldOperand::Other`].
    fn constant_from_operand(
        &self,
        _operand: &Operand,
        _module: &Module,
        _ctx: &Context,
        _consts: &ConstStore,
    ) -> Option<ConstId> {
        None
    }

    /// Reads the constant values produced by a constant-like operation.
    ///
    /// Returning `None` means the operation is not recognized as a constant or
    /// its literal cannot be represented by the shared constant store.
    fn constant_value(
        &self,
        op: &Op,
        module: &Module,
        ctx: &Context,
        consts: &ConstStore,
    ) -> Option<SmallVec<[ConstId; 2]>>;

    /// Describes an operation that materializes `c` with result type `ty`.
    ///
    /// A dialect may return `None` when it has no legal spelling for the
    /// constant/type combination.
    fn materialize_constant(
        &self,
        c: ConstId,
        ty: TypeId,
        ctx: &Context,
        module: &Module,
        consts: &ConstStore,
    ) -> Option<ConstRecipe>;
}
