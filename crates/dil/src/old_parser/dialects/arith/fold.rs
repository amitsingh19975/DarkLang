//! `arith` constant-folding hooks: the fold rules plus the mechanical
//! constant recognition / materialization.

use dark_lang_common::{
    index::Index,
    value_store::{IntId, Radix, RealId},
};
use rug::float::Round;
use smallvec::{SmallVec, smallvec};

use crate::parser::{
    dialects::arith::ArithDialect,
    ir::{
        context::Context,
        ids::TypeId,
        module::Module,
        op::Op,
        operand::Operand,
        types::{FloatKind, Type},
    },
    passes::fold::{
        basic::{ConstRecipe, DialectFold, FoldCtx, FoldOperand, FoldOutcome, FoldResult},
        const_eval::{
            eval_float_binary, eval_int_binary, eval_vector_binary, real_to_bits, FloatBinOp,
            IntBinOp,
        },
        const_value::{
            as_signed, normalize, ConstId, ConstInt, ConstStore, ConstValue, IntWidth, VecCount,
        },
        float_policy::FloatPolicy,
    },
};

use super::ops::ArithOp;

impl DialectFold for ArithDialect {
    fn fold(&self, cx: &FoldCtx<'_>) -> FoldOutcome {
        let name = cx.module.get_string(cx.op.op_name);
        let Some(op) = ArithOp::parse(name) else {
            return FoldOutcome::NoChange;
        };
        match op {
            ArithOp::Binary => fold_binary(cx, name),
            ArithOp::Cmp => fold_cmp(cx),
            ArithOp::Select => fold_select(cx),
            _ => FoldOutcome::NoChange,
        }
    }

    /// An `arith.const` produces the constant its literal operand denotes; any
    /// other arith op is not a constant producer. The constant's type comes from
    /// the op's *result* (an `arith.const`'s literal operand carries no type; the
    /// type lives on the op's signature).
    fn constant_value(
        &self,
        op: &Op,
        module: &Module,
        ctx: &Context,
        consts: &ConstStore,
    ) -> Option<SmallVec<[ConstId; 2]>> {
        if ArithOp::parse(module.get_string(op.op_name)) != Some(ArithOp::Const) {
            return None;
        }
        let operand = op.operands.first()?;
        let ty = const_result_type(op, module)?;
        let value = const_from_literal(operand, ty, module, ctx, consts)?;
        Some(smallvec![consts.intern(value)])
    }

    /// Interpret a literal operand as a shared constant, using the operand's own
    /// carried type (for ops that embed a typed literal directly).
    fn constant_from_operand(
        &self,
        operand: &Operand,
        module: &Module,
        ctx: &Context,
        consts: &ConstStore,
    ) -> Option<ConstId> {
        let ty = match operand {
            Operand::IntLit { ty, .. } | Operand::RealLit { ty, .. } => *ty,
            Operand::BoolLit(b) => return Some(consts.intern(ConstValue::Bool(*b))),
            _ => return None,
        };
        let value = literal_const(operand, ty, module, ctx)?;
        Some(consts.intern(value))
    }

    /// Spell constant `c` as an `arith.const` operand. The result type is not
    /// needed: the driver puts it on the op's signature, where `arith.const`
    /// carries it.
    fn materialize_constant(
        &self,
        c: ConstId,
        _ty: TypeId,
        _ctx: &Context,
        module: &Module,
        consts: &ConstStore,
    ) -> Option<ConstRecipe> {
        // An `arith.const` literal carries no type of its own — the type lives on
        // the op's signature, which is how the parser builds one. Leaving the
        // operand type invalid keeps a materialized constant spelled exactly like
        // a written one (otherwise it dumps as `5 : !i32 : () -> (!i32)`).
        let lit = |bits: &ConstInt, radix| Operand::IntLit {
            id: module.buf.value_store.intern_int(bits.to_integer()),
            ty: TypeId::INVALID,
            radix,
            neg: false,
        };
        let operand = match consts.get(c) {
            ConstValue::Bool(b) => Operand::BoolLit(b),
            // The residue is a non-negative bit pattern; `arith.const` accepts a
            // non-negative literal across the full bit-pattern range.
            ConstValue::Int { bits, .. } => lit(&bits, Radix::Decimal),
            // A hexadecimal integer denotes exact float storage bits.
            ConstValue::Float { bits, .. } => lit(&bits, Radix::Hexadecimal),
            // A splat materializes as a scalar literal of the vector type
            // (`arith.const N : !vec(!T, n)`).
            ConstValue::Splat { lane, .. } => match consts.get(lane) {
                ConstValue::Int { bits, .. } => lit(&bits, Radix::Decimal),
                ConstValue::Float { bits, .. } => lit(&bits, Radix::Hexadecimal),
                _ => return None,
            },
            // Dense vector / aggregate constants have no `arith.const` spelling.
            ConstValue::Vector(_) | ConstValue::Aggregate(_) => return None,
        };
        Some(ConstRecipe {
            op_name: module.intern_ident("arith.const"),
            operand,
        })
    }
}

// ===========================================================================
// Fold rules
// ===========================================================================

/// `arith.<add|sub|mul|and|or|xor|...>` — dispatch on the result type.
fn fold_binary(cx: &FoldCtx, name: &str) -> FoldOutcome {
    let Some(op) = name.strip_prefix("arith.") else {
        return FoldOutcome::NoChange;
    };
    let Some(&result_ty) = cx.result_types.first() else {
        return FoldOutcome::NoChange;
    };
    let Some(ty) = cx.ctx.get_type(result_ty) else {
        return FoldOutcome::NoChange;
    };
    match ty {
        Type::Integer(n) => fold_int_binary(cx, op, IntWidth::Bits(*n)),
        Type::Index => fold_int_binary(cx, op, IntWidth::Index),
        Type::Bool => fold_bool_binary(cx, op),
        Type::Vec(elem, _) => fold_vector_binary(cx, op, *elem),
        Type::Float(kind) => fold_float_binary(cx, op, *kind),
        _ => FoldOutcome::NoChange,
    }
}

/// Float `add/sub/mul/div` on two constants, honoring the op's [`FloatPolicy`]
/// (rounding + exception behavior). Fast-math identity folds are not applied
/// here — only exact `const op const`.
fn fold_float_binary(cx: &FoldCtx, op: &str, kind: FloatKind) -> FoldOutcome {
    let Some(fop) = float_bin_op(op) else {
        return FoldOutcome::NoChange;
    };
    let (Some(a), Some(b)) = (operand_const(cx, 0), operand_const(cx, 1)) else {
        return FoldOutcome::NoChange;
    };
    let (ConstValue::Float { bits: ab, .. }, ConstValue::Float { bits: bb, .. }) = (&a, &b) else {
        return FoldOutcome::NoChange;
    };
    let policy = FloatPolicy::from_attrs(cx.op.attrs, cx.ctx, cx.module);
    match eval_float_binary(fop, kind, policy, ab, bb) {
        Some(bits) => fold_const(cx, ConstValue::Float { kind, bits }),
        None => FoldOutcome::NoChange,
    }
}

/// Elementwise integer vector fold (`splat op splat`, dense, or mixed).
fn fold_vector_binary(cx: &FoldCtx, op: &str, elem_ty: TypeId) -> FoldOutcome {
    let Some(ibop) = int_bin_op(op) else {
        return FoldOutcome::NoChange;
    };
    let elem = match cx.ctx.get_type(elem_ty) {
        Some(Type::Integer(n)) => IntWidth::Bits(*n),
        Some(Type::Index) => IntWidth::Index,
        // Non-integer lanes (float vectors) are deferred.
        _ => return FoldOutcome::NoChange,
    };
    let (Some(a), Some(b)) = (operand_const(cx, 0), operand_const(cx, 1)) else {
        return FoldOutcome::NoChange;
    };
    match eval_vector_binary(ibop, elem, &a, &b, cx.consts) {
        Some(value) => fold_const(cx, value),
        None => FoldOutcome::NoChange,
    }
}

/// Integer `add/sub/mul/and/or/xor/divsi/...`: full fold when both operands are
/// constant, else the algebraic identities.
fn fold_int_binary(cx: &FoldCtx, op: &str, width: IntWidth) -> FoldOutcome {
    let Some(ibop) = int_bin_op(op) else {
        return FoldOutcome::NoChange;
    };
    let a = operand_const(cx, 0);
    let b = operand_const(cx, 1);

    // const op const → const.
    if let (Some(av), Some(bv)) = (&a, &b) {
        let (Some(ab), Some(bb)) = (int_bits(av), int_bits(bv)) else {
            return FoldOutcome::NoChange;
        };
        return match eval_int_binary(ibop, width, ab, bb) {
            // div/rem by zero, over-wide shift → leave for runtime.
            Some(bits) => fold_const(cx, ConstValue::Int { width, bits }),
            None => FoldOutcome::NoChange,
        };
    }

    // Identities: exactly one operand is a constant.
    let (const_idx, other_idx, cbits) =
        match (a.as_ref().and_then(int_bits), b.as_ref().and_then(int_bits)) {
            (Some(bits), None) => (0usize, 1usize, bits),
            (None, Some(bits)) => (1usize, 0usize, bits),
            _ => return FoldOutcome::NoChange,
        };

    use IntBinOp::*;
    match ibop {
        // x + 0, x | 0, x ^ 0  →  x
        Add | Or | Xor if is_zero(cbits) => forward(cx, other_idx),
        // x - 0  →  x   (only when the zero is the subtrahend)
        Sub if is_zero(cbits) && const_idx == 1 => forward(cx, other_idx),
        // x * 1  →  x
        Mul if is_one(cbits) => forward(cx, other_idx),
        // x * 0, x & 0  →  0   (forward the zero constant itself)
        Mul | And if is_zero(cbits) => forward(cx, const_idx),
        _ => FoldOutcome::NoChange,
    }
}

/// Boolean `and/or/xor` on two constants.
fn fold_bool_binary(cx: &FoldCtx, op: &str) -> FoldOutcome {
    let (Some(ConstValue::Bool(x)), Some(ConstValue::Bool(y))) =
        (operand_const(cx, 0), operand_const(cx, 1))
    else {
        return FoldOutcome::NoChange;
    };
    let r = match op {
        "and" | "andi" => x && y,
        "or" | "ori" => x || y,
        "xor" | "xori" => x ^ y,
        _ => return FoldOutcome::NoChange,
    };
    fold_const(cx, ConstValue::Bool(r))
}

/// `arith.cmp <pred>, %a, %b` — constant integer comparison → bool.
fn fold_cmp(cx: &FoldCtx) -> FoldOutcome {
    // Operands: [SymImm(pred), a, b].
    let Some(Operand::SymImm(pred)) = cx.op.operands.first() else {
        return FoldOutcome::NoChange;
    };
    let pred = cx.module.get_ident(*pred);
    let (Some(av), Some(bv)) = (operand_const(cx, 1), operand_const(cx, 2)) else {
        return FoldOutcome::NoChange;
    };
    let (ConstValue::Int { width, bits: ab }, ConstValue::Int { bits: bb, .. }) = (&av, &bv) else {
        return FoldOutcome::NoChange;
    };
    match eval_int_cmp(pred, *width, ab, bb) {
        Some(result) => fold_const(cx, ConstValue::Bool(result)),
        None => FoldOutcome::NoChange,
    }
}

/// `arith.select %cond, %a, %b` — forward an operand when `%cond` is constant.
fn fold_select(cx: &FoldCtx) -> FoldOutcome {
    let cond = match cx.operands.first() {
        Some(FoldOperand::Constant(id)) => cx.consts.get(*id),
        _ => return FoldOutcome::NoChange,
    };
    let ConstValue::Bool(c) = cond else {
        return FoldOutcome::NoChange;
    };
    forward(cx, if c { 1 } else { 2 })
}

// ===========================================================================
// Helpers
// ===========================================================================

fn operand_const(cx: &FoldCtx, index: usize) -> Option<ConstValue> {
    match cx.operands.get(index)? {
        FoldOperand::Constant(id) => Some(cx.consts.get(*id)),
        _ => None,
    }
}

/// Forward operand `index` unchanged (identity / select), as a `FoldResult`.
fn forward(cx: &FoldCtx, index: usize) -> FoldOutcome {
    match cx.operands.get(index) {
        Some(FoldOperand::Constant(id)) => FoldOutcome::Fold(smallvec![FoldResult::Constant(*id)]),
        Some(FoldOperand::Value(v)) => FoldOutcome::Fold(smallvec![FoldResult::Value(*v)]),
        _ => FoldOutcome::NoChange,
    }
}

fn fold_const(cx: &FoldCtx, value: ConstValue) -> FoldOutcome {
    FoldOutcome::Fold(smallvec![FoldResult::Constant(cx.consts.intern(value))])
}

fn int_bits(value: &ConstValue) -> Option<&ConstInt> {
    match value {
        ConstValue::Int { bits, .. } => Some(bits),
        _ => None,
    }
}

fn is_zero(bits: &ConstInt) -> bool {
    matches!(bits, ConstInt::Small(0))
}

fn is_one(bits: &ConstInt) -> bool {
    matches!(bits, ConstInt::Small(1))
}

/// Map a shape-collapsed op name to an [`IntBinOp`]. Generic `div`/`rem`/`shr`
/// are left unmapped — their signedness is ambiguous, so they are not folded.
fn int_bin_op(op: &str) -> Option<IntBinOp> {
    use IntBinOp::*;
    Some(match op {
        "add" | "addi" => Add,
        "sub" | "subi" => Sub,
        "mul" | "muli" => Mul,
        "and" | "andi" => And,
        "or" | "ori" => Or,
        "xor" | "xori" => Xor,
        "divsi" => DivS,
        "divui" => DivU,
        "remsi" => RemS,
        "remui" => RemU,
        "shl" | "shli" => Shl,
        "shrsi" => ShrS,
        "shrui" => ShrU,
        _ => return None,
    })
}

/// Map a shape-collapsed op name to a [`FloatBinOp`].
fn float_bin_op(op: &str) -> Option<FloatBinOp> {
    Some(match op {
        "add" | "addf" => FloatBinOp::Add,
        "sub" | "subf" => FloatBinOp::Sub,
        "mul" | "mulf" => FloatBinOp::Mul,
        "div" | "divf" => FloatBinOp::Div,
        _ => return None,
    })
}

/// Constant integer comparison. Signed predicates use the sign-extended value;
/// unsigned (and eq/ne) use the raw residue.
fn eval_int_cmp(pred: &str, width: IntWidth, a: &ConstInt, b: &ConstInt) -> Option<bool> {
    Some(match pred {
        "eq" => a.to_integer() == b.to_integer(),
        "ne" => a.to_integer() != b.to_integer(),
        "ult" => a.to_integer() < b.to_integer(),
        "ule" => a.to_integer() <= b.to_integer(),
        "ugt" => a.to_integer() > b.to_integer(),
        "uge" => a.to_integer() >= b.to_integer(),
        "slt" => as_signed(a, width) < as_signed(b, width),
        "sle" => as_signed(a, width) <= as_signed(b, width),
        "sgt" => as_signed(a, width) > as_signed(b, width),
        "sge" => as_signed(a, width) >= as_signed(b, width),
        _ => return None,
    })
}

/// The result type of a constant-producing op: the inferred SSA result type if
/// available, else the declared signature output.
fn const_result_type(op: &Op, module: &Module) -> Option<TypeId> {
    op.results
        .first()
        .and_then(|&r| module.values.get(r))
        .map(|v| v.ty)
        .filter(|ty| ty.is_valid())
        .or_else(|| op.type_sig.as_ref()?.outputs.first().copied())
}

/// Build the shared constant for `operand : ty`, expanding a vector result type
/// into a splat of its lane literal (`arith.const N : !vec(!T, dim)`). Needs the
/// store to intern the lane.
fn const_from_literal(
    operand: &Operand,
    ty: TypeId,
    module: &Module,
    ctx: &Context,
    consts: &ConstStore,
) -> Option<ConstValue> {
    match ctx.get_type(ty)? {
        Type::Vec(elem, dim) => {
            let lane = consts.intern(literal_const(operand, *elem, module, ctx)?);
            Some(ConstValue::Splat {
                lane,
                count: VecCount::from(*dim),
            })
        }
        _ => literal_const(operand, ty, module, ctx),
    }
}

/// Interpret a literal `operand` of type `ty` as a shared constant. `ty` is
/// supplied by the caller (an `arith.const` literal carries no type of its own).
fn literal_const(
    operand: &Operand,
    ty: TypeId,
    module: &Module,
    ctx: &Context,
) -> Option<ConstValue> {
    match operand {
        Operand::BoolLit(b) => Some(ConstValue::Bool(*b)),
        Operand::IntLit { id, radix, neg, .. } => {
            int_literal_const(*id, ty, *radix, *neg, module, ctx)
        }
        Operand::RealLit { id, neg, .. } => real_literal_const(*id, ty, *neg, module, ctx),
        // String literals are never fold constants.
        _ => None,
    }
}

/// Build the `ConstValue` for a real literal `id : ty`. A real literal only
/// denotes a floating-point constant; it is rounded to the target format once,
/// to nearest-even (the source-conversion rounding, independent of any op's
/// [`FloatPolicy`], which governs arithmetic rather than literals).
fn real_literal_const(
    id: RealId,
    ty: TypeId,
    neg: bool,
    module: &Module,
    ctx: &Context,
) -> Option<ConstValue> {
    let Type::Float(kind) = ctx.get_type(ty)? else {
        return None;
    };
    let real = module.real(id)?;
    Some(ConstValue::Float {
        kind: *kind,
        bits: real_to_bits(*kind, real, neg, Round::Nearest)?,
    })
}

/// Build the `ConstValue` for an integer literal `id : ty` (with sign `neg`).
/// Integer/index literals normalize to a signless residue; a hexadecimal literal
/// of float type denotes exact storage bits.
fn int_literal_const(
    id: IntId,
    ty: TypeId,
    radix: Radix,
    neg: bool,
    module: &Module,
    ctx: &Context,
) -> Option<ConstValue> {
    let magnitude = module.integer(id)?.clone();
    match ctx.get_type(ty)? {
        Type::Integer(n) => {
            let signed = if neg { -magnitude } else { magnitude };
            let width = IntWidth::Bits(*n);
            Some(ConstValue::Int {
                width,
                bits: normalize(signed, width),
            })
        }
        Type::Index => {
            let signed = if neg { -magnitude } else { magnitude };
            Some(ConstValue::Int {
                width: IntWidth::Index,
                bits: normalize(signed, IntWidth::Index),
            })
        }
        Type::Float(kind) if !neg && matches!(radix, Radix::Hexadecimal) => {
            Some(ConstValue::Float {
                kind: *kind,
                bits: ConstInt::from_residue(magnitude),
            })
        }
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        parser::ir::ids::{OpId, ValueId},
        testing::{Compiled, compile},
    };

    /// One folding scenario: a compiled op plus a fresh constant store. The op is
    /// only used for its name/structure (predicate operand, etc.); the folded
    /// operands are supplied directly as `FoldOperand`s.
    struct Case {
        compiled: Compiled,
        op: OpId,
        store: ConstStore,
    }

    impl Case {
        fn new(src: &str) -> Self {
            let compiled = compile(src);
            assert!(
                compiled.is_clean(),
                "parse errors:\n{}",
                compiled.diagnostics
            );
            let op = compiled
                .module
                .ops
                .iter()
                .map(|(id, _)| id)
                .find(|&id| {
                    compiled
                        .module
                        .get_string(compiled.module.op(id).op_name)
                        .starts_with("arith.")
                })
                .expect("an arith op");
            Self {
                compiled,
                op,
                store: ConstStore::new(),
            }
        }

        fn int(&self, v: u128, bits: u32) -> ConstId {
            self.store.intern(ConstValue::Int {
                width: IntWidth::Bits(bits),
                bits: ConstInt::Small(v),
            })
        }

        fn boolean(&self, b: bool) -> ConstId {
            self.store.intern(ConstValue::Bool(b))
        }

        /// The `index`-th operand of the compiled op as an SSA value.
        fn ssa(&self, index: usize) -> ValueId {
            match &self.compiled.module.op(self.op).operands[index] {
                Operand::Ssa(v) => *v,
                other => panic!("operand {index} is not SSA: {other:?}"),
            }
        }

        fn fold(&self, operands: &[FoldOperand], result: Type) -> FoldOutcome {
            let ty = self.compiled.ctx.intern_type(result);
            ArithDialect.fold(&FoldCtx {
                op: self.compiled.module.op(self.op),
                operands,
                result_types: &[ty],
                ctx: &self.compiled.ctx,
                module: &self.compiled.module,
                consts: &self.store,
            })
        }
    }

    fn as_int(store: &ConstStore, out: &FoldOutcome) -> Option<u128> {
        match out {
            FoldOutcome::Fold(r) if r.len() == 1 => match &r[0] {
                FoldResult::Constant(id) => match store.get(*id) {
                    ConstValue::Int {
                        bits: ConstInt::Small(v),
                        ..
                    } => Some(v),
                    _ => None,
                },
                _ => None,
            },
            _ => None,
        }
    }

    fn as_bool(store: &ConstStore, out: &FoldOutcome) -> Option<bool> {
        match out {
            FoldOutcome::Fold(r) if r.len() == 1 => match &r[0] {
                FoldResult::Constant(id) => match store.get(*id) {
                    ConstValue::Bool(b) => Some(b),
                    _ => None,
                },
                _ => None,
            },
            _ => None,
        }
    }

    fn as_value(out: &FoldOutcome) -> Option<ValueId> {
        match out {
            FoldOutcome::Fold(r) if r.len() == 1 => match &r[0] {
                FoldResult::Value(v) => Some(*v),
                _ => None,
            },
            _ => None,
        }
    }

    fn binary(op: &str, ty: &str) -> Case {
        Case::new(&format!(
            "func.def @f(%a: {ty}, %b: {ty}) -> {ty} {{\n^e:\n  %r = {op} %a, %b : {ty}\n  ctrl.ret %r : {ty}\n}}"
        ))
    }

    #[test]
    fn folds_int_add() {
        let c = binary("arith.addi", "!i32");
        let out = c.fold(
            &[
                FoldOperand::Constant(c.int(2, 32)),
                FoldOperand::Constant(c.int(3, 32)),
            ],
            Type::Integer(32),
        );
        assert_eq!(as_int(&c.store, &out), Some(5));
    }

    #[test]
    fn int_sub_wraps() {
        let c = binary("arith.subi", "!i8");
        let out = c.fold(
            &[
                FoldOperand::Constant(c.int(0, 8)),
                FoldOperand::Constant(c.int(1, 8)),
            ],
            Type::Integer(8),
        );
        assert_eq!(as_int(&c.store, &out), Some(255)); // 0 - 1 = -1 = 255
    }

    #[test]
    fn add_zero_is_identity() {
        let c = binary("arith.addi", "!i32");
        let a = c.ssa(0);
        let out = c.fold(
            &[FoldOperand::Value(a), FoldOperand::Constant(c.int(0, 32))],
            Type::Integer(32),
        );
        assert_eq!(as_value(&out), Some(a));
    }

    #[test]
    fn mul_zero_is_zero() {
        let c = binary("arith.muli", "!i32");
        let a = c.ssa(0);
        let out = c.fold(
            &[FoldOperand::Value(a), FoldOperand::Constant(c.int(0, 32))],
            Type::Integer(32),
        );
        assert_eq!(as_int(&c.store, &out), Some(0));
    }

    #[test]
    fn div_by_zero_declines() {
        let c = binary("arith.divsi", "!i32");
        let out = c.fold(
            &[
                FoldOperand::Constant(c.int(6, 32)),
                FoldOperand::Constant(c.int(0, 32)),
            ],
            Type::Integer(32),
        );
        assert!(matches!(out, FoldOutcome::NoChange));
    }

    #[test]
    fn cmp_signed_less_than() {
        let c = Case::new(
            "func.def @f(%a: !i8, %b: !i8) -> !bool {\n^e:\n  %r = arith.cmp slt, %a, %b : !i8\n  ctrl.ret %r : !bool\n}",
        );
        // -1 (255) < 0 as signed i8 → true.
        let out = c.fold(
            &[
                FoldOperand::Other,
                FoldOperand::Constant(c.int(255, 8)),
                FoldOperand::Constant(c.int(0, 8)),
            ],
            Type::Bool,
        );
        assert_eq!(as_bool(&c.store, &out), Some(true));
    }

    #[test]
    fn select_true_forwards_first() {
        let c = Case::new(
            "func.def @f(%c: !bool, %a: !i32, %b: !i32) -> !i32 {\n^e:\n  %r = arith.select %c, %a, %b : !i32\n  ctrl.ret %r : !i32\n}",
        );
        let a = c.ssa(1);
        let b = c.ssa(2);
        let out = c.fold(
            &[
                FoldOperand::Constant(c.boolean(true)),
                FoldOperand::Value(a),
                FoldOperand::Value(b),
            ],
            Type::Integer(32),
        );
        assert_eq!(as_value(&out), Some(a));
    }

    #[test]
    fn folds_float_add() {
        let c = binary("arith.addf", "!f32");
        let a = c.store.intern(ConstValue::Float {
            kind: FloatKind::F32,
            bits: ConstInt::Small(2.0f32.to_bits() as u128),
        });
        let b = c.store.intern(ConstValue::Float {
            kind: FloatKind::F32,
            bits: ConstInt::Small(3.0f32.to_bits() as u128),
        });
        let out = c.fold(
            &[FoldOperand::Constant(a), FoldOperand::Constant(b)],
            Type::Float(FloatKind::F32),
        );
        let bits = match out {
            FoldOutcome::Fold(r) => match &r[0] {
                FoldResult::Constant(id) => match c.store.get(*id) {
                    ConstValue::Float { bits: ConstInt::Small(v), .. } => v as u32,
                    _ => panic!("expected a float constant"),
                },
                _ => panic!("expected a materialized constant"),
            },
            FoldOutcome::NoChange => panic!("float add did not fold"),
        };
        assert_eq!(bits, 5.0f32.to_bits());
    }
}
