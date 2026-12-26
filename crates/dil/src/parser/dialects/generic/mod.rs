//! The `gen` dialect: what a generic body does to a value of a type parameter (`doc/generics.md`).
//!
//! ```text
//! gen.trait @numeric = [add, sub, mul, eq, ord, zero, one]     a bound: the operations a type must give a meaning to
//!
//! !T = !gen.t<0: numeric>                  the type parameter at position 0, bounded by `numeric`
//! func.func @sum(%a: !T, %b: !T) -> !T {
//!   %s = gen.add %a, %b : !T            arith.addi for an integer, arith.addf for a float
//!   %c = gen.lt %a, %b : !T             arith.cmpi slt, or arith.cmpf olt
//!   %z = gen.zero : !T                  arith.constant 0, or 0.0
//!   %w = gen.cast %a : !T to f64        extsi, trunci, sitofp, fptosi, extf, truncf
//!   %u = gen.cast %a {unsigned} : !T to i64   the integer side is unsigned: extui, uitofp, fptoui
//!   gen.drop %a : !T                    a call of the drop function the instance is given for `T`, or nothing
//!   ...
//! }
//! ```
//!
//! A parameter is written where it is used, with its position and bound: `!gen.t<i: trait>` is a type parameter (`!gen.t<i>` is bounded
//! by `type`), `#gen.v<i>` a value parameter (an `index`; `#gen.v<i: i32>` for another type), as a dimension (`vector<#gen.v<1>x!T>`) or
//! an argument (`@matrix<!T, #gen.v<1>>`). A generic function's parameters are the ones its signature uses.
//!
//! A `gen` op says what is done, not how: each one has a **meaning** per kind of type ([`meaning`]), the concrete op specialization rewrites
//! it to. A body may use an operation on `T` only when `T`'s bound gives it ([`operations_of`]); that is checked where the body is written
//! (`verify-types`, `E241`), so an instance never fails. On a concrete type a `gen` op must have a meaning (`E243`).

use std::sync::{Arc, RwLock};

use dark_lang_adt::map::ConcurrentMap;
use dark_lang_diagnostics::{
    annotated_string::AnnotatedString,
    errors::diganostic_error::{GenDropExplicit, GenNoMeaning, GenOpNotInBound, GenUnknownOperation},
};

use crate::{
    lexer::Tok::*,
    parser::{
        convert::dialect::{ConvertResult, IrConverter, OpConv},
        cst::{
            dialect::{CstParserResult, IrCstParser},
            node::NodeKind,
            parser::Parser,
        },
        declarative::{Arity, Constraint, Declarative, OpSpec, OperandSpec, ResultSpec, TypeAttrSpec, TypeRule},
        ir::{
            attr::AttrValue,
            context::Context,
            dialect::{dialect::IrDialect, match_rule::MatchRule},
            dumper::{DumpItem, Writer},
            flags::OpFlags,
            ids::{OpId, TypeId, ValueId},
            loc::TokenSpanIndex,
            module::Module,
            traits::TraitTable,
            types::Type,
        },
        verify::{DialectVerify, Finding, TypeEnv, TypeVerify, VerifyCx},
    },
};

/// The type that writes a type parameter: `!gen.t<0: number>`.
pub const TYPE_PARAM: &str = "gen.t";
/// The attribute that writes a value parameter: `#gen.v<1>`.
pub const VALUE_PARAM: &str = "gen.v";

// MARK: Operations and their meanings

/// An operation a type can give a meaning to: what a bound lists and a `gen` op needs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Operation {
    Add,
    Sub,
    Mul,
    Div,
    Rem,
    Neg,
    And,
    Or,
    Xor,
    Shl,
    Shr,
    /// `gen.eq`, `gen.ne`.
    Eq,
    /// `gen.lt`, `gen.le`, `gen.gt`, `gen.ge`.
    Ord,
    Zero,
    One,
    Cast,
}

impl Operation {
    pub const ALL: [Operation; 16] = [
        Self::Add,
        Self::Sub,
        Self::Mul,
        Self::Div,
        Self::Rem,
        Self::Neg,
        Self::And,
        Self::Or,
        Self::Xor,
        Self::Shl,
        Self::Shr,
        Self::Eq,
        Self::Ord,
        Self::Zero,
        Self::One,
        Self::Cast,
    ];

    pub fn name(self) -> &'static str {
        match self {
            Self::Add => "add",
            Self::Sub => "sub",
            Self::Mul => "mul",
            Self::Div => "div",
            Self::Rem => "rem",
            Self::Neg => "neg",
            Self::And => "and",
            Self::Or => "or",
            Self::Xor => "xor",
            Self::Shl => "shl",
            Self::Shr => "shr",
            Self::Eq => "eq",
            Self::Ord => "ord",
            Self::Zero => "zero",
            Self::One => "one",
            Self::Cast => "cast",
        }
    }

    pub fn parse(name: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|o| o.name() == name)
    }

    /// The bit operations: an integer has them, a float does not.
    pub fn is_bits(self) -> bool {
        matches!(self, Self::And | Self::Or | Self::Xor | Self::Shl | Self::Shr)
    }

    fn bit(self) -> u32 {
        1 << (self as u32)
    }

    /// The operation the `gen` op called `op` needs.
    pub fn of_op(op: &str) -> Option<Self> {
        Some(match op {
            "gen.add" => Self::Add,
            "gen.sub" => Self::Sub,
            "gen.mul" => Self::Mul,
            "gen.div" => Self::Div,
            "gen.rem" => Self::Rem,
            "gen.neg" => Self::Neg,
            "gen.and" => Self::And,
            "gen.or" => Self::Or,
            "gen.xor" => Self::Xor,
            "gen.shl" => Self::Shl,
            "gen.shr" => Self::Shr,
            "gen.eq" | "gen.ne" => Self::Eq,
            "gen.lt" | "gen.le" | "gen.gt" | "gen.ge" => Self::Ord,
            "gen.zero" => Self::Zero,
            "gen.one" => Self::One,
            "gen.cast" => Self::Cast,
            _ => return None,
        })
    }
}

/// A set of operations, one bit each.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Operations(u32);

impl Operations {
    pub const NONE: Self = Self(0);
    pub const ALL: Self = Self((1 << 16) - 1);
    /// Everything but the bit operations: what a float gives.
    pub const NUMERIC: Self = Self(Self::ALL.0 & !BITS);

    pub fn of(list: &[Operation]) -> Self {
        Self(list.iter().fold(0, |acc, o| acc | o.bit()))
    }

    pub fn has(self, op: Operation) -> bool {
        self.0 & op.bit() != 0
    }

    pub fn has_bits(self) -> bool {
        self.0 & BITS != 0
    }
}

const BITS: u32 = (1 << Operation::And as u32)
    | (1 << Operation::Or as u32)
    | (1 << Operation::Xor as u32)
    | (1 << Operation::Shl as u32)
    | (1 << Operation::Shr as u32);

/// The kind of type that decides what a `gen` op means.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    Int,
    Float,
}

/// The kind of `ty`, or of the elements of a shaped `ty`; `None` for a type no `gen` op has a meaning for.
pub fn kind_of(ctx: &Context, ty: TypeId) -> Option<Kind> {
    match ctx.get_type(element(ctx, ty).base())? {
        Type::Integer(_) | Type::Index => Some(Kind::Int),
        Type::Float(_) => Some(Kind::Float),
        _ => None,
    }
}

/// The concrete op a `gen` op is for a value of one kind: the name, and the predicate of a comparison.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Meaning {
    pub op: &'static str,
    pub predicate: Option<&'static str>,
}

const fn m(op: &'static str) -> Option<Meaning> {
    Some(Meaning { op, predicate: None })
}

const fn cmp(op: &'static str, predicate: &'static str) -> Option<Meaning> {
    Some(Meaning { op, predicate: Some(predicate) })
}

/// What the `gen` op `op` is for a value of `kind`: the op specialization rewrites it to. `None` when that kind has no such operation (the
/// bit ones on a float). `gen.neg` of an integer is `arith.subi` from zero; `gen.zero` and `gen.one` are `arith.constant`. An integer is
/// signed by default, or unsigned when `{unsigned}` is set ([`meaning_with_sign`]). `gen.cast` depends on both types: [`cast_meaning`].
pub fn meaning(op: &str, kind: Kind) -> Option<Meaning> {
    meaning_with_sign(op, kind, false)
}

/// Like [`meaning`], with `unsigned` selecting unsigned integer ops (`divui`, `remui`, `shrui`, `ult`, `ule`, `ugt`, `uge`) when `kind`
/// is [`Kind::Int`].
pub fn meaning_with_sign(op: &str, kind: Kind, unsigned: bool) -> Option<Meaning> {
    use Kind::*;
    match (op, kind, unsigned) {
        ("gen.add", Int, _) => m("arith.addi"),
        ("gen.add", Float, _) => m("arith.addf"),
        ("gen.sub", Int, _) => m("arith.subi"),
        ("gen.sub", Float, _) => m("arith.subf"),
        ("gen.mul", Int, _) => m("arith.muli"),
        ("gen.mul", Float, _) => m("arith.mulf"),
        ("gen.div", Int, true) => m("arith.divui"),
        ("gen.div", Int, false) => m("arith.divsi"),
        ("gen.div", Float, _) => m("arith.divf"),
        ("gen.rem", Int, true) => m("arith.remui"),
        ("gen.rem", Int, false) => m("arith.remsi"),
        ("gen.rem", Float, _) => m("arith.remf"),
        ("gen.neg", Int, _) => m("arith.subi"),
        ("gen.neg", Float, _) => m("arith.negf"),
        ("gen.and", Int, _) => m("arith.andi"),
        ("gen.or", Int, _) => m("arith.ori"),
        ("gen.xor", Int, _) => m("arith.xori"),
        ("gen.shl", Int, _) => m("arith.shli"),
        ("gen.shr", Int, true) => m("arith.shrui"),
        ("gen.shr", Int, false) => m("arith.shrsi"),
        ("gen.eq", Int, _) => cmp("arith.cmpi", "eq"),
        ("gen.ne", Int, _) => cmp("arith.cmpi", "ne"),
        ("gen.lt", Int, true) => cmp("arith.cmpi", "ult"),
        ("gen.lt", Int, false) => cmp("arith.cmpi", "slt"),
        ("gen.le", Int, true) => cmp("arith.cmpi", "ule"),
        ("gen.le", Int, false) => cmp("arith.cmpi", "sle"),
        ("gen.gt", Int, true) => cmp("arith.cmpi", "ugt"),
        ("gen.gt", Int, false) => cmp("arith.cmpi", "sgt"),
        ("gen.ge", Int, true) => cmp("arith.cmpi", "uge"),
        ("gen.ge", Int, false) => cmp("arith.cmpi", "sge"),
        ("gen.eq", Float, _) => cmp("arith.cmpf", "oeq"),
        ("gen.ne", Float, _) => cmp("arith.cmpf", "une"),
        ("gen.lt", Float, _) => cmp("arith.cmpf", "olt"),
        ("gen.le", Float, _) => cmp("arith.cmpf", "ole"),
        ("gen.gt", Float, _) => cmp("arith.cmpf", "ogt"),
        ("gen.ge", Float, _) => cmp("arith.cmpf", "oge"),
        ("gen.zero" | "gen.one", _, _) => m("arith.constant"),
        _ => None,
    }
}

/// Frontend hook for DIL's `specialize` pass (`SpecializePass`).
///
/// Allows a frontend to register concrete lowering knowledge on a [`Context`] so DIL's generic
/// specialization pass can lower frontend-specific semantics (such as custom op meanings,
/// signedness, or per-instance rewrites) without forcing the frontend to eagerly monomorphize
/// every generic function before emitting IR.
pub trait SpecializeHook: Send + Sync {
    /// Called immediately after `generic` is cloned and substituted into `instance` with `bindings`,
    /// right before `generic::lower` rewrites `gen.*` ops in `instance`.
    fn on_specialize(
        &self,
        _ed: &mut crate::parser::pass::Editor<'_>,
        _ctx: &Context,
        _generic: OpId,
        _instance: OpId,
        _bindings: &crate::parser::ir::types::Bindings,
    ) {
    }

    /// Optional override for the concrete op a `gen` op lowers to on concrete type `ty`.
    fn meaning(&self, _ctx: &Context, _op: &str, _ty: TypeId, _unsigned: bool) -> Option<Meaning> {
        None
    }

    /// Whether `generic` can stay generic for MLIR (`specialize-for-mlir`) rather than being
    /// specialized in DIL. Defaults to `true`.
    fn keep_for_mlir(&self, _module: &Module, _ctx: &Context, _generic: OpId) -> bool {
        true
    }
}

/// Registry of frontend [`SpecializeHook`]s attached to a [`Context`].
#[derive(Default)]
pub struct SpecializeHooks {
    hooks: RwLock<Vec<Arc<dyn SpecializeHook>>>,
}

impl SpecializeHooks {
    pub fn push(&self, hook: Arc<dyn SpecializeHook>) {
        self.hooks.write().unwrap().push(hook);
    }

    pub fn snapshot(&self) -> Vec<Arc<dyn SpecializeHook>> {
        self.hooks.read().unwrap().clone()
    }
}

/// Registers a frontend [`SpecializeHook`] on `ctx`.
pub fn register_specialize_hook(ctx: &Context, hook: Arc<dyn SpecializeHook>) {
    ctx.extension::<SpecializeHooks>().push(hook);
}

/// Invokes all registered [`SpecializeHook::on_specialize`] callbacks for a newly cloned instance.
pub fn run_specialize_hooks(
    ed: &mut crate::parser::pass::Editor<'_>,
    ctx: &Context,
    generic: OpId,
    instance: OpId,
    bindings: &crate::parser::ir::types::Bindings,
) {
    for hook in ctx.extension::<SpecializeHooks>().snapshot() {
        hook.on_specialize(ed, ctx, generic, instance, bindings);
    }
}

/// Returns `false` if any registered [`SpecializeHook`] requires `generic` to be specialized in DIL
/// rather than deferred to MLIR's `gen-specialize`.
pub fn hooks_keep_for_mlir(module: &Module, ctx: &Context, generic: OpId) -> bool {
    ctx.extension::<SpecializeHooks>().snapshot().iter().all(|h| h.keep_for_mlir(module, ctx, generic))
}

fn hook_meaning(ctx: &Context, op: &str, ty: TypeId, unsigned: bool) -> Option<Meaning> {
    for hook in ctx.extension::<SpecializeHooks>().snapshot() {
        if let Some(m) = hook.meaning(ctx, op, ty, unsigned) {
            return Some(m);
        }
    }
    None
}

/// What `gen.cast` from `from` to `to` is: the conversion by kinds and widths, or `None` when the types are the same (the cast is its operand)
/// or not both numbers. `unsigned` (the op's `{unsigned}`) says the integer side is unsigned, since the IR's integers are signless: a
/// wider integer is zero-extended (`extui`), and an integer and a float convert as unsigned (`uitofp`, `fptoui`).
pub fn cast_meaning(ctx: &Context, from: TypeId, to: TypeId, unsigned: bool) -> Option<Meaning> {
    // `index` has no width of its own: to or from an integer it is `index_cast` (`index_castui` for an unsigned one)
    let is_index = |ty: TypeId| matches!(ctx.get_type(element(ctx, ty).base()), Some(Type::Index));
    let is_int = |ty: TypeId| matches!(ctx.get_type(element(ctx, ty).base()), Some(Type::Integer(_)));
    if (is_index(from) && is_int(to)) || (is_int(from) && is_index(to)) {
        return m(if unsigned { "arith.index_castui" } else { "arith.index_cast" });
    }
    let width = |ty: TypeId| match ctx.get_type(element(ctx, ty).base()) {
        Some(Type::Integer(w)) => Some(*w),
        Some(Type::Float(f)) => Some(f.width()),
        _ => None,
    };
    let (a, b) = (width(from)?, width(to)?);
    match (kind_of(ctx, from)?, kind_of(ctx, to)?) {
        (Kind::Int, Kind::Float) if unsigned => m("arith.uitofp"),
        (Kind::Int, Kind::Float) => m("arith.sitofp"),
        (Kind::Float, Kind::Int) if unsigned => m("arith.fptoui"),
        (Kind::Float, Kind::Int) => m("arith.fptosi"),
        (Kind::Int, Kind::Int) if a < b && unsigned => m("arith.extui"),
        (Kind::Int, Kind::Int) if a < b => m("arith.extsi"),
        (Kind::Int, Kind::Int) if a > b => m("arith.trunci"),
        (Kind::Float, Kind::Float) if a < b => m("arith.extf"),
        (Kind::Float, Kind::Float) if a > b => m("arith.truncf"),
        _ => None,
    }
}

fn element(ctx: &Context, ty: TypeId) -> TypeId {
    match ctx.get_type(ty) {
        Some(Type::Vector { elem, .. }) | Some(Type::Tensor { elem, .. }) | Some(Type::Memref { elem, .. }) => *elem,
        _ => ty,
    }
}

/// The `gen` op to write instead of the concrete `op` in a generic body (`arith.addi` and `arith.addf` are `gen.add`), for the message that
/// refuses a concrete op on a parameter (`E244`). `None` when no `gen` op does what it does.
pub fn gen_for(op: &str) -> Option<&'static str> {
    Some(match op.strip_prefix("arith.")? {
        "addi" | "addf" => "gen.add",
        "subi" | "subf" => "gen.sub",
        "muli" | "mulf" => "gen.mul",
        "divsi" | "divui" | "divf" => "gen.div",
        "remsi" | "remui" | "remf" => "gen.rem",
        "negf" => "gen.neg",
        "andi" => "gen.and",
        "ori" => "gen.or",
        "xori" => "gen.xor",
        "shli" => "gen.shl",
        "shrsi" | "shrui" => "gen.shr",
        "cmpi" | "cmpf" => "gen.eq, gen.ne, gen.lt, gen.le, gen.gt or gen.ge",
        "constant" => "gen.zero or gen.one",
        "extsi" | "extui" | "trunci" | "extf" | "truncf" | "sitofp" | "uitofp" | "fptosi" | "fptoui" | "index_cast" => "gen.cast",
        _ => return None,
    })
}

// MARK: Specializing

/// Rewrites every `gen` op under `root` whose type is now concrete to the op it means, and returns how many it rewrote. Specialization calls it
/// on an instance once its parameters are replaced, so what the instance holds is plain `arith` code. An op still on a parameter is left (a body
/// that is not instantiated yet), and so is one the table has nothing for: the type checks report that (`E243`).
///
/// `gen.neg` of an integer is `arith.subi` from a zero made before it; `gen.zero` and `gen.one` are `arith.constant`s, splatted with
/// `vector.splat` for a vector (a tensor's are left, for now); a `gen.cast` between equal types is its operand, and one with `{unsigned}`
/// converts its integer side as unsigned.
pub fn lower(ed: &mut crate::parser::pass::Editor<'_>, ctx: &Context, root: OpId) -> u64 {
    let ops: Vec<OpId> = {
        let module = ed.module();
        crate::parser::ir::walk::ops_under(module, root)
            .into_iter()
            .filter(|&op| {
                let name = module.get_string(module.op(op).name);
                name != "gen.trait" && name.starts_with("gen.")
            })
            .collect()
    };
    let mut rewritten = 0;
    for op in ops {
        if lower_one(ed, ctx, op).is_some() {
            rewritten += 1;
        }
    }
    rewritten
}

fn lower_one(ed: &mut crate::parser::pass::Editor<'_>, ctx: &Context, op: OpId) -> Option<()> {
    if ed.module().get_string(ed.module().op(op).name) == "gen.drop" {
        return lower_drop(ed, ctx, op);
    }
    let (name, operands, result, result_ty) = {
        let module = ed.module();
        let data = module.op(op);
        let (result, _) = *data.results.first()?;
        (
            module.get_string(data.name).to_owned(),
            data.operands.iter().map(|u| u.value).collect::<Vec<_>>(),
            result,
            module.value(result).ty,
        )
    };
    if matches!(name.as_str(), "gen.sizeof" | "gen.alignof") {
        let target_ty = target_type_of(ed.module(), ctx, op)?;
        if crate::parser::ir::types::is_generic(ctx, target_ty) {
            return None;
        }
        let layout = crate::parser::ir::layout::layout_of(ed.module(), ctx, target_ty)?;
        let n = if name == "gen.sizeof" { layout.size } else { layout.align };
        let store = &ed.module().buf.value_store;
        let inner = AttrValue::Int(store.intern_int(rug::Integer::from(n)), TokenSpanIndex::INVALID);
        let value = ctx.intern_attr(inner);
        let typed = ctx.intern_attr(AttrValue::Typed { value, ty: result_ty, span: TokenSpanIndex::INVALID });
        let c = ed.create_op_before(ctx, op, "arith.constant", &[], &[result_ty], &[("value", typed)]);
        let new = ed.module().op(c).results[0].0;
        ed.replace_all_uses(result, new);
        ed.erase_op(op);
        return Some(());
    }
    let ty = match operands.first() {
        Some(&v) => ed.module().value(v).ty,
        None => result_ty,
    };
    if crate::parser::ir::types::is_generic(ctx, ty) || crate::parser::ir::types::is_generic(ctx, result_ty) {
        return None;
    }
    let unsigned = is_unsigned(ed.module(), ctx, op);
    let kind = kind_of(ctx, ty)?;
    let make = |ed: &mut crate::parser::pass::Editor<'_>, name: &str, operands: &[ValueId], attrs: &[(&str, crate::parser::ir::ids::AttrId)]| {
        let new = ed.create_op_before(ctx, op, name, operands, &[result_ty], attrs);
        ed.module().op(new).results[0].0
    };
    let new = match name.as_str() {
        "gen.cast" => match cast_meaning(ctx, ty, result_ty, unsigned) {
            Some(m) => make(ed, m.op, &operands, &[]),
            None if ty == result_ty => operands[0],
            None => return None,
        },
        "gen.zero" | "gen.one" => splatted(ed, ctx, op, kind, result_ty, i32::from(name == "gen.one"))?,
        "gen.neg" if kind == Kind::Int => {
            let zero = splatted(ed, ctx, op, kind, result_ty, 0)?;
            make(ed, "arith.subi", &[zero, operands[0]], &[])
        }
        _ => {
            let m = hook_meaning(ctx, &name, ty, unsigned).or_else(|| meaning_with_sign(&name, kind, unsigned))?;
            match m.predicate {
                Some(p) => {
                    let p = ctx.intern_attr(AttrValue::Str(ed.module().intern_string(p), TokenSpanIndex::INVALID));
                    make(ed, m.op, &operands, &[("predicate", p)])
                }
                None => make(ed, m.op, &operands, &[]),
            }
        }
    };
    ed.replace_all_uses(result, new);
    ed.erase_op(op);
    Some(())
}

/// Whether a `gen.cast` has `{unsigned}`: its integer side is unsigned.
pub fn is_unsigned(module: &Module, ctx: &Context, op: OpId) -> bool {
    let key = module.attr_key(UNSIGNED);
    matches!(ctx.get_attr(module.op(op).attrs), Some(AttrValue::Dict(items, _)) if items.iter().any(|(k, _)| *k == key))
}

/// The unit attribute that makes a `gen` op (`gen.cast`, `gen.div`, `gen.rem`, `gen.shr`, `gen.lt`, `gen.le`, `gen.gt`, `gen.ge`) unsigned.
pub const UNSIGNED: &str = "unsigned";

/// On a call of a generic function: what drops a value of each of its type parameters, by position: a `(T) -> ()`
/// function, or a unit for a type with nothing to drop.
pub const DROPS: &str = "drops";

/// On a `gen.drop` of an instance: the function its value is dropped with, or [`EXPLICIT`].
pub const DROP_FN: &str = "fn";

/// In [`DROPS`], a type whose values have to be consumed by hand: a `gen.drop` that reaches one is an error.
pub const EXPLICIT: &str = "explicit";

/// Makes `op`, a `gen.drop` on a concrete type, the call of its function, or erases it.
fn lower_drop(ed: &mut crate::parser::pass::Editor<'_>, ctx: &Context, op: OpId) -> Option<()> {
    let operands: Vec<ValueId> = ed.module().op(op).operands.iter().map(|u| u.value).collect();
    if crate::parser::ir::types::is_generic(ctx, ed.module().value(*operands.first()?).ty) {
        return None;
    }
    let key = ed.module().attr_key(DROP_FN);
    let function = match ctx.get_attr(ed.module().op(op).attrs) {
        Some(AttrValue::Dict(items, _)) => items.iter().find(|(k, _)| *k == key).map(|&(_, v)| v),
        _ => None,
    };
    if let Some(function) = function {
        // (left for `verify-dialects` to refuse)
        if matches!(ctx.get_attr(function), Some(AttrValue::Str(..))) {
            return None;
        }
        ed.create_op_before(ctx, op, "func.call", &operands, &[], &[("callee", function)]);
    }
    ed.erase_op(op);
    Some(())
}

/// The type attribute on `gen.sizeof` / `gen.alignof`.
pub const TARGET_TYPE: &str = "target_type";

/// Reads the `target_type` attribute of `gen.sizeof` / `gen.alignof`.
pub fn target_type_of(module: &Module, ctx: &Context, op: OpId) -> Option<TypeId> {
    let key = module.attr_key(TARGET_TYPE);
    let AttrValue::Dict(items, _) = ctx.get_attr(module.op(op).attrs)? else {
        return None;
    };
    let (_, attr_id) = items.iter().find(|(k, _)| *k == key)?;
    match ctx.get_attr(*attr_id)? {
        AttrValue::Type(ty, _) => Some(*ty),
        _ => None,
    }
}

/// The value `n` of `ty`, made before `op`: an `arith.constant` of a scalar, and that constant splatted to a vector. `None` for another shape.
fn splatted(ed: &mut crate::parser::pass::Editor<'_>, ctx: &Context, op: OpId, kind: Kind, ty: TypeId, n: i32) -> Option<ValueId> {
    let scalar = element(ctx, ty);
    let value = constant(ed, ctx, kind, scalar, n);
    let c = ed.create_op_before(ctx, op, "arith.constant", &[], &[scalar], &[("value", value)]);
    let c = ed.module().op(c).results[0].0;
    if scalar == ty {
        return Some(c);
    }
    if !matches!(ctx.get_type(ty), Some(Type::Vector { .. })) {
        return None;
    }
    let s = ed.create_op_before(ctx, op, "vector.splat", &[c], &[ty], &[]);
    Some(ed.module().op(s).results[0].0)
}

/// The typed constant `n` of a scalar of `kind`, as `arith.constant`'s `value`.
fn constant(ed: &crate::parser::pass::Editor<'_>, ctx: &Context, kind: Kind, ty: TypeId, n: i32) -> crate::parser::ir::ids::AttrId {
    let store = &ed.module().buf.value_store;
    let inner = match kind {
        Kind::Int => AttrValue::Int(store.intern_int(rug::Integer::from(n)), TokenSpanIndex::INVALID),
        Kind::Float => AttrValue::Real(
            store.intern_real(dark_lang_common::value_store::Real::new(rug::Integer::from(n), rug::Integer::from(0), true)),
            TokenSpanIndex::INVALID,
        ),
    };
    let value = ctx.intern_attr(inner);
    ctx.intern_attr(AttrValue::Typed { value, ty, span: TokenSpanIndex::INVALID })
}

// MARK: Bounds

/// The `gen.trait`s defined, by name: what each lets a body use.
#[derive(Debug, Default)]
pub struct GenTraits {
    defined: ConcurrentMap<String, Operations>,
}

impl GenTraits {
    /// Defines `name`; a repeated name keeps its first definition.
    pub fn define(&self, name: &str, ops: Operations) {
        self.defined.entry(name.to_owned()).or_insert(ops);
    }

    pub fn get(&self, name: &str) -> Option<Operations> {
        self.defined.get(name).map(|o| *o)
    }
}

/// What a parameter bound by `bound` gives a body: every operation for `integer`,
/// all but the bit ones for `float` and `number`, none for `type` (an unbounded `<T>`), and the listed ones for a `gen.trait`. A `type.trait` gives what all
/// its kinds have. `None` for a name that is no bound.
///
/// A `gen.trait` converted from text is registered when it is converted; one that came another way (decoded from a `.dilm`, made by the
/// builder) is found in `module` and registered then.
pub fn operations_of(module: &Module, ctx: &Context, bound: &str) -> Option<Operations> {
    if let Some(ops) = known_operations(ctx, bound) {
        return Some(ops);
    }
    let ops = trait_in_module(module, ctx, bound)?;
    ctx.extension::<GenTraits>().define(bound, ops);
    Some(ops)
}

/// The operations the `gen.trait` called `name` in `module` lists.
fn trait_in_module(module: &Module, ctx: &Context, name: &str) -> Option<Operations> {
    let (op_name, key) = (module.intern_string("gen.trait"), module.intern_string("operations"));
    let (_, op) = module.ops.iter().find(|(_, op)| op.name == op_name && module.get_ident(op.sym_name) == name)?;
    let AttrValue::Dict(items, _) = ctx.get_attr(op.attrs)? else {
        return None;
    };
    let (_, v) = items.iter().find(|(k, _)| *k == key)?;
    let AttrValue::List(names, _) = ctx.get_attr(*v)? else {
        return None;
    };
    let ops: Vec<Operation> = names
        .iter()
        .filter_map(|n| match n {
            AttrValue::Str(s, _) => Operation::parse(module.get_string(*s)),
            _ => None,
        })
        .collect();
    Some(Operations::of(&ops))
}

fn known_operations(ctx: &Context, bound: &str) -> Option<Operations> {
    match bound {
        "integer" => return Some(Operations::ALL),
        "float" | "number" => return Some(Operations::NUMERIC),
        "type" => return Some(Operations::NONE),
        _ => {}
    }
    if let Some(ops) = ctx.extension::<GenTraits>().get(bound) {
        return Some(ops);
    }
    let kinds = ctx.extension::<TraitTable>().kinds(bound)?;
    use crate::parser::ir::traits::{FLOAT, INT, OTHER};
    Some(match kinds {
        k if k & OTHER != 0 => Operations::NONE,
        k if k & FLOAT != 0 => Operations::NUMERIC,
        k if k & INT != 0 => Operations::ALL,
        _ => Operations::NONE,
    })
}

// MARK: Ops

const TWO: OperandSpec = OperandSpec { name: "operands", arity: Arity::Exactly(2), constraint: Constraint::Any, ty: TypeRule::Free };
const ONE: OperandSpec = OperandSpec { name: "operand", arity: Arity::Exactly(1), constraint: Constraint::Any, ty: TypeRule::Free };

/// `%r = gen.<op> %a, %b : T`
macro_rules! binary {
    ($(($ident:ident, $name:literal, $flags:expr)),* $(,)?) => {$(
        static $ident: OpSpec = OpSpec {
            name: $name,
            operands: &[TWO],
            results: &[ResultSpec { name: "result", ty: TypeRule::Same("operands"), constraint: Constraint::Any }],
            format: "$operands attr-dict : type($operands)",
            flags: $flags,
            hidden: &[],
            type_attrs: &[],
        };
    )*};
}

/// `%c = gen.<op> %a, %b : T`, an `i1` (or a shaped one)
macro_rules! compare {
    ($(($ident:ident, $name:literal)),* $(,)?) => {$(
        static $ident: OpSpec = OpSpec {
            name: $name,
            operands: &[TWO],
            results: &[ResultSpec { name: "result", ty: TypeRule::BoolLike("operands"), constraint: Constraint::Any }],
            format: "$operands attr-dict : type($operands)",
            flags: OpFlags::PURE,
            hidden: &[],
            type_attrs: &[],
        };
    )*};
}

/// `%z = gen.<op> : T`
macro_rules! constant {
    ($(($ident:ident, $name:literal)),* $(,)?) => {$(
        static $ident: OpSpec = OpSpec {
            name: $name,
            operands: &[],
            results: &[ResultSpec { name: "result", ty: TypeRule::Free, constraint: Constraint::Sized }],
            format: "attr-dict : type($result)",
            flags: OpFlags::PURE,
            hidden: &[],
            type_attrs: &[],
        };
    )*};
}

const PURE: OpFlags = OpFlags::PURE;
const COMM: OpFlags = OpFlags::PURE.union(OpFlags::COMMUTATIVE);
// a division or remainder by zero traps (an integer one), so they are not pure
const TRAPS: OpFlags = OpFlags::MAY_TRAP;

binary! {
    (ADD, "gen.add", COMM),
    (SUB, "gen.sub", PURE),
    (MUL, "gen.mul", COMM),
    (DIV, "gen.div", TRAPS),
    (REM, "gen.rem", TRAPS),
    (AND, "gen.and", COMM),
    (OR, "gen.or", COMM),
    (XOR, "gen.xor", COMM),
    (SHL, "gen.shl", PURE),
    (SHR, "gen.shr", PURE),
}

compare! {
    (EQ, "gen.eq"),
    (NE, "gen.ne"),
    (LT, "gen.lt"),
    (LE, "gen.le"),
    (GT, "gen.gt"),
    (GE, "gen.ge"),
}

constant! {
    (ZERO, "gen.zero"),
    (ONE_, "gen.one"),
}

/// `%n = gen.neg %a : T`
static NEG: OpSpec = OpSpec {
    name: "gen.neg",
    operands: &[ONE],
    results: &[ResultSpec { name: "result", ty: TypeRule::Same("operand"), constraint: Constraint::Any }],
    format: "$operand attr-dict : type($operand)",
    flags: PURE,
    hidden: &[],
    type_attrs: &[],
};

/// `%w = gen.cast %a : T to U`, `%w = gen.cast %a {unsigned} : T to U`
static CAST: OpSpec = OpSpec {
    name: "gen.cast",
    operands: &[ONE],
    results: &[ResultSpec { name: "result", ty: TypeRule::Free, constraint: Constraint::Sized }],
    format: "$operand attr-dict : type($operand) to type($result)",
    flags: PURE,
    hidden: &[],
    type_attrs: &[],
};

/// `%sz = gen.sizeof : !T` — byte size of `target_type` as `index`, lowered on specialization.
static SIZEOF: OpSpec = OpSpec {
    name: "gen.sizeof",
    operands: &[],
    results: &[ResultSpec { name: "result", ty: TypeRule::Index, constraint: Constraint::Index }],
    format: "attr-dict : type($target)",
    flags: PURE,
    hidden: &[],
    type_attrs: &[TypeAttrSpec { name: "target", attr: TARGET_TYPE, constraint: Constraint::Sized }],
};

/// `%al = gen.alignof : !T` — byte alignment of `target_type` as `index`, lowered on specialization.
static ALIGNOF: OpSpec = OpSpec {
    name: "gen.alignof",
    operands: &[],
    results: &[ResultSpec { name: "result", ty: TypeRule::Index, constraint: Constraint::Index }],
    format: "attr-dict : type($target)",
    flags: PURE,
    hidden: &[],
    type_attrs: &[TypeAttrSpec { name: "target", attr: TARGET_TYPE, constraint: Constraint::Sized }],
};

/// `gen.drop %a : !T`: the value is done with. What that takes depends on the instance, and the call that makes the
/// instance says it ([`DROPS`]); specialization writes it into the op ([`DROP_FN`]) and makes it a call, erases it when
/// there is nothing to do, or leaves it to be refused ([`EXPLICIT`]). The operands after the value are handed to the
/// function with it (the context). Every bound allows it, and it is not pure: it is never removed as unused.
static DROP: OpSpec = OpSpec {
    name: "gen.drop",
    operands: &[
        OperandSpec { name: "value", arity: Arity::One, constraint: Constraint::Any, ty: TypeRule::Free },
        OperandSpec { name: "context", arity: Arity::Variadic, constraint: Constraint::Ptr, ty: TypeRule::Ptr },
    ],
    results: &[],
    format: "$value, $context attr-dict : type($value)",
    flags: OpFlags::empty(),
    hidden: &[],
    type_attrs: &[],
};

static SPECS: &[&OpSpec] = &[
    &ADD, &SUB, &MUL, &DIV, &REM, &AND, &OR, &XOR, &SHL, &SHR, &EQ, &NE, &LT, &LE, &GT, &GE, &ZERO, &ONE_, &NEG, &CAST, &SIZEOF, &ALIGNOF, &DROP,
];

const OPS: &[&str] = &[
    "gen.trait", "gen.add", "gen.sub", "gen.mul", "gen.div", "gen.rem", "gen.and", "gen.or", "gen.xor", "gen.shl", "gen.shr", "gen.eq",
    "gen.ne", "gen.lt", "gen.le", "gen.gt", "gen.ge", "gen.zero", "gen.one", "gen.neg", "gen.cast", "gen.sizeof", "gen.alignof", "gen.drop",
];

fn find(name: &str) -> Option<&'static OpSpec> {
    SPECS.iter().copied().find(|s| s.name == name)
}

#[derive(Debug, Default)]
pub struct GenDialect;

impl Declarative for GenDialect {
    fn spec(&self, name: &str) -> Option<&'static OpSpec> {
        find(name)
    }
}

// MARK: gen.trait

impl IrCstParser for GenDialect {
    fn parse_op(&self, p: &mut Parser, name: &str) -> CstParserResult {
        if name == "gen.trait" {
            // gen.trait @name = [add, sub, ...]
            p.symbol_ref();
            p.expect(Eq);
            if p.expect(LBracket) {
                p.delimited(RBracket, Some(Comma), |p| {
                    let n = p.start();
                    p.expect(Identifier);
                    n.complete(p, NodeKind::Name);
                });
            }
            return CstParserResult::Success;
        }
        match find(name) {
            Some(spec) => crate::parser::declarative::parse(p, spec),
            None => CstParserResult::Skip,
        }
    }

    fn op_syntax(&self, name: &str) -> Option<fn() -> AnnotatedString> {
        (name == "gen.trait").then_some(trait_syntax as fn() -> AnnotatedString)
    }
}

fn trait_syntax() -> AnnotatedString {
    AnnotatedString::builder()
        .plain("syntax: ")
        .syntax(|s| s.keyword("gen.trait").plain(" ").global("@name").plain(" = ").punct("[").ty("add").punct(", ...]"))
        .plain("\n  the operations a type bound by @name must give a meaning to, and all a generic body may use on it")
        .build()
}

impl IrConverter for GenDialect {
    fn convert_op(&self, cx: &mut OpConv<'_, '_>, name: &str) -> ConvertResult {
        if name != "gen.trait" {
            return match find(name) {
                Some(spec) => {
                    crate::parser::declarative::convert(cx, spec);
                    ConvertResult::Success
                }
                None => ConvertResult::Skip,
            };
        }
        let Some(sym) = cx.find(NodeKind::SymboldRef) else {
            return ConvertResult::Success;
        };
        let Some(name_node) = cx.find_in(sym, NodeKind::Name) else {
            return ConvertResult::Success;
        };
        let text = cx.name_text(name_node);
        let at = cx.at_node(name_node);
        cx.set_sym_name_at(&text, at);
        let attr = cx.str_attr(&text);
        cx.set_attr("sym_name", attr);

        // the operations are the names after the op's own
        let mut list = Vec::new();
        let mut ops = Vec::new();
        for n in cx.find_all(NodeKind::Name).into_iter().skip(1) {
            let word = cx.name_text(n);
            match Operation::parse(&word) {
                Some(op) => {
                    ops.push(op);
                    list.push(AttrValue::Str(cx.string_id(&word), TokenSpanIndex::INVALID));
                }
                None => cx.error_node(n, GenUnknownOperation::diag(&word)),
            }
        }
        let attr = cx.intern_attr(AttrValue::List(list, TokenSpanIndex::INVALID));
        cx.set_attr("operations", attr);
        cx.results(&[]);

        // known as a bound from here on: an integer gives every operation, a float all but the bit ones
        let ops = Operations::of(&ops);
        cx.ctx().extension::<GenTraits>().define(&text, ops);
        let mut kinds = vec!["integer".to_owned()];
        if !ops.has_bits() {
            kinds.push("float".to_owned());
        }
        cx.ctx().extension::<TraitTable>().define(&text, kinds);
        ConvertResult::Success
    }
}

fn dump_trait(w: &mut Writer<'_>, ctx: &Context, module: &Module, op: &crate::parser::ir::op::Op) -> Option<std::fmt::Result> {
    let key = module.intern_string("operations");
    let AttrValue::Dict(items, _) = ctx.get_attr(op.attrs)? else {
        return None;
    };
    let (_, v) = items.iter().find(|(k, _)| *k == key)?;
    let AttrValue::List(names, _) = ctx.get_attr(*v)? else {
        return None;
    };
    Some((|| {
        w.write_str("gen.trait ")?;
        w.write_symbol_ref(module, &[op.sym_name])?;
        w.write_str(" = [")?;
        for (i, n) in names.iter().enumerate() {
            if i != 0 {
                w.write_str(", ")?;
            }
            if let AttrValue::Str(s, _) = n {
                w.write_str(module.get_string(*s))?;
            }
        }
        w.write_str("]")
    })())
}

// MARK: Checks

impl DialectVerify for GenDialect {
    /// A `gen.drop` left with [`EXPLICIT`] drops a value that only its owner may consume (`E388`).
    fn verify(&self, cx: &VerifyCx<'_>, ops: &[OpId]) {
        let (module, ctx) = (cx.module(), cx.ctx());
        let key = module.attr_key(DROP_FN);
        for &op in ops {
            if module.get_string(module.op(op).name) != "gen.drop" {
                continue;
            }
            let Some(AttrValue::Dict(items, _)) = ctx.get_attr(module.op(op).attrs) else { continue };
            let explicit = items
                .iter()
                .any(|(k, v)| *k == key && matches!(ctx.get_attr(*v), Some(AttrValue::Str(..))));
            if let Some(value) = module.op(op).operands.first().filter(|_| explicit) {
                let mut ty = String::new();
                let _ = Writer::new(&mut ty).write_type(ctx, module, module.value(value.value).ty);
                cx.diagnostics().error_at(op, GenDropExplicit::diag(&ty));
            }
        }
    }
}

impl TypeVerify for GenDialect {
    fn checks_op(&self, name: &str) -> bool {
        name != "gen.trait" && name.starts_with("gen.")
    }

    /// A `gen` op on a parameter needs its operation in the parameter's bound (`E241`); on a concrete type it needs a meaning (`E243`).
    fn type_findings(&self, env: &TypeEnv<'_>, op: OpId, out: &mut Vec<Finding>) {
        let (module, ctx) = (env.module, env.ctx);
        let data = module.op(op);
        let name = module.get_string(data.name);
        let Some(operation) = Operation::of_op(name) else {
            return;
        };
        // the type the operation is done on: the operand's, or what a constant makes
        let ty = match data.operands.first() {
            Some(u) => env.ty(u.value),
            None => match data.results.first() {
                Some((v, _)) => env.ty(*v),
                None => return,
            },
        };
        match ctx.get_type(element(ctx, ty).base()) {
            Some(Type::Generic(var)) => {
                // a parameter carries its bound
                let bound = var.trait_name(ctx).unwrap_or("type");
                let given = operations_of(module, ctx, bound).unwrap_or(Operations::NONE);
                if !given.has(operation) {
                    let param = env.show(ctx.intern_type(Type::Generic(*var)));
                    out.push(Finding { op, diag: GenOpNotInBound::diag(name, &param, bound, operation.name()) });
                }
            }
            _ => {
                let has = match operation {
                    Operation::Cast => kind_of(ctx, ty).is_some(),
                    _ => kind_of(ctx, ty).and_then(|k| meaning(name, k)).is_some(),
                };
                if !has {
                    out.push(Finding { op, diag: GenNoMeaning::diag(name, &env.show(ty)) });
                }
            }
        }
    }
}

// MARK: The dialect

impl IrDialect for GenDialect {
    fn name(&self) -> &'static str {
        "gen"
    }

    fn match_rules(&self) -> &'static [MatchRule] {
        &[MatchRule::Prefix("gen.")]
    }

    fn valid_ops(&self) -> &'static [&'static str] {
        OPS
    }

    fn op_flags(&self, name: &str) -> OpFlags {
        if name == "gen.trait" {
            return OpFlags::SYMBOL | OpFlags::PURE;
        }
        find(name).map_or(OpFlags::empty(), |spec| spec.flags)
    }

    fn op_spec(&self, name: &str) -> Option<&'static OpSpec> {
        find(name)
    }

    /// The ops that cross to MLIR's `gen` dialect (`crates/mlir/shim/gen`) as they are: every one but `gen.trait`, a bound, which MLIR has
    /// no use for.
    fn mlir_ops(&self) -> &'static [&'static str] {
        &OPS[1..]
    }

    fn as_cst_parser(&self) -> Option<&dyn IrCstParser> {
        Some(self)
    }

    fn as_converter(&self) -> Option<&dyn IrConverter> {
        Some(self)
    }

    fn as_verifier(&self) -> Option<&dyn DialectVerify> {
        Some(self)
    }

    fn as_type_verifier(&self) -> Option<&dyn TypeVerify> {
        Some(self)
    }

    fn as_lsp(&self) -> Option<&dyn crate::parser::ir::dialect::lsp::DialectLsp> {
        Some(self)
    }

    fn dump(&self, writer: &mut Writer<'_>, ctx: &Context, module: &Module, item: DumpItem<'_>) -> Option<std::fmt::Result> {
        if let DumpItem::Operation(op) = item {
            if module.get_string(op.name) == "gen.trait" {
                return dump_trait(writer, ctx, module, op);
            }
        }
        crate::parser::declarative::dump_item(writer, ctx, module, item, find)
    }
}

impl crate::parser::ir::dialect::lsp::DialectLsp for GenDialect {
    fn hover_op(&self, _lsp: &crate::parser::ir::dialect::lsp::LspContext<'_>, _op: OpId, op_name: &str) -> Option<String> {
        if op_name == "gen.trait" {
            return Some("A bound for type parameters: the operations a type must give a meaning to, and all a generic body may use on it.".to_owned());
        }
        if op_name == "gen.cast" {
            return Some(
                "`gen.cast`: a value of one number type as another, chosen per instance by the two kinds and widths: `arith.extsi`, \
                 `arith.trunci`, `arith.sitofp`, `arith.fptosi`, `arith.extf` or `arith.truncf`, and nothing between equal types. With \
                 `{unsigned}` the integer side is unsigned: `arith.extui`, `arith.uitofp`, `arith.fptoui`."
                    .to_owned(),
            );
        }
        if op_name == "gen.drop" {
            return Some(
                "`gen.drop %a : T`: the value is done with. In an instance it is a call of the function the generic call gave for `T` \
                 (`{drops = [@f]}`), and nothing when it gave none."
                    .to_owned(),
            );
        }
        if op_name == "gen.sizeof" {
            return Some(
                "`gen.sizeof : T`: byte size of `T` as an `index`, lowered to an `arith.constant` once `T` is concrete during specialization."
                    .to_owned(),
            );
        }
        if op_name == "gen.alignof" {
            return Some(
                "`gen.alignof : T`: byte alignment of `T` as an `index`, lowered to an `arith.constant` once `T` is concrete during specialization."
                    .to_owned(),
            );
        }
        let operation = Operation::of_op(op_name)?;
        let int = meaning(op_name, Kind::Int).map(|m| m.op);
        let float = meaning(op_name, Kind::Float).map(|m| m.op);
        let unsigned_note = if matches!(op_name, "gen.div" | "gen.rem" | "gen.shr" | "gen.lt" | "gen.le" | "gen.gt" | "gen.ge") {
            let u = meaning_with_sign(op_name, Kind::Int, true)
                .map(|m| match m.predicate {
                    Some(p) => format!("`{} {p}`", m.op),
                    None => format!("`{}`", m.op),
                })
                .unwrap_or_default();
            format!(" With `{{unsigned}}`, uses {u}.")
        } else {
            String::new()
        };
        Some(format!(
            "`{op_name}`: the `{}` operation on a value of a type parameter. Specialized to {} for an integer and {} for a float.{unsigned_note}",
            operation.name(),
            int.map_or("nothing".to_owned(), |o| format!("`{o}`")),
            float.map_or("nothing".to_owned(), |o| format!("`{o}`")),
        ))
    }

    /// In a `gen` op's attributes (`gen.cast %a {`, `gen.div %a, %b {`, `gen.lt %a, %b {` …): `unsigned`.
    fn completions(
        &self,
        _lsp: &crate::parser::ir::dialect::lsp::LspContext<'_>,
        _offset: usize,
        line_prefix: &str,
        token: &str,
        out: &mut Vec<crate::parser::ir::dialect::lsp::LspCompletionItem>,
    ) {
        use crate::parser::ir::dialect::lsp::{LspCompletionKind, line_op_and_rest, push_matching_items};
        let Some((op_name, rest)) = line_op_and_rest(line_prefix) else { return };
        let desc = match op_name {
            "gen.cast" => "the integer side is unsigned: extui, uitofp, fptoui",
            "gen.div" | "gen.rem" | "gen.shr" | "gen.lt" | "gen.le" | "gen.gt" | "gen.ge" => {
                "treat integer operands as unsigned (divui, remui, shrui, ult/ule/ugt/uge)"
            }
            _ => return,
        };
        if rest.rfind('{').is_some_and(|open| !rest[open..].contains('}')) {
            push_matching_items(&[(UNSIGNED, desc)], LspCompletionKind::Attribute, token, out);
        }
    }
}

#[cfg(test)]
mod tests;

/// Returns `true` when `ty` (or its element type) is guaranteed to be an integer (either a
/// concrete integer/`index` or a generic parameter bounded by `integer`), so integer-exact
/// identities (`x + 0 = x`, `x - x = 0`, `x * 0 = 0`, `x == x = true`, etc.) hold without
/// violating IEEE-754 `NaN`/`-0.0` semantics.
fn is_integer_only(ctx: &Context, ty: TypeId) -> bool {
    match ctx.get_type(element(ctx, ty).base()) {
        Some(Type::Integer(_) | Type::Index) => true,
        Some(Type::Generic(var)) => var.trait_name(ctx) == Some("integer"),
        _ => false,
    }
}

/// Algebraic and identity canonicalization patterns for `gen` dialect ops, run during `simplify`
/// **before** specialization so generic bodies are simplified once regardless of instance count.
pub fn algebra_patterns(patterns: &mut crate::parser::rewrite::PatternSet) {
    // `gen.cast %x : T to T` -> `%x`
    patterns.on("gen.cast").named("gen-cast-identity").run(|rw, op| {
        let [x] = rw.operands::<1>(op)?;
        let res = *rw.results(op).first()?;
        if rw.module().value(x).ty == rw.module().value(res).ty {
            rw.replace(op, &[x])
        } else {
            None
        }
    });

    // `gen.neg (gen.neg %x)` -> `%x` (exact for both integers and IEEE-754 floats)
    patterns.on("gen.neg").named("gen-neg-neg").run(|rw, op| {
        let [x] = rw.operands::<1>(op)?;
        let inner = rw.m().defined_by(x, "gen.neg")?;
        let orig = rw.m().operand(inner, 0)?;
        rw.replace(op, &[orig])
    });

    // `gen.mul %x, (gen.one)` / `gen.mul (gen.one), %x` -> `%x` (exact for ints and floats)
    // `gen.mul %x, (gen.zero)` / `gen.mul (gen.zero), %x` -> `gen.zero` (integer-only)
    patterns.on("gen.mul").named("gen-mul-identity").run(|rw, op| {
        let [a, b] = rw.operands::<2>(op)?;
        if rw.m().defined_by(b, "gen.one").is_some() {
            return rw.replace(op, &[a]);
        }
        if rw.m().defined_by(a, "gen.one").is_some() {
            return rw.replace(op, &[b]);
        }
        let ty = rw.module().value(a).ty;
        if is_integer_only(rw.ctx(), ty) {
            if rw.m().defined_by(b, "gen.zero").is_some() {
                return rw.replace(op, &[b]);
            }
            if rw.m().defined_by(a, "gen.zero").is_some() {
                return rw.replace(op, &[a]);
            }
        }
        None
    });

    // `gen.div %x, (gen.one)` -> `%x` (exact for ints and floats)
    patterns.on("gen.div").named("gen-div-one").run(|rw, op| {
        let [a, b] = rw.operands::<2>(op)?;
        if rw.m().defined_by(b, "gen.one").is_some() {
            rw.replace(op, &[a])
        } else {
            None
        }
    });

    // `gen.add %x, (gen.zero)` / `gen.add (gen.zero), %x` -> `%x` (integer-only)
    patterns.on("gen.add").named("gen-add-zero").run(|rw, op| {
        let [a, b] = rw.operands::<2>(op)?;
        let ty = rw.module().value(a).ty;
        if !is_integer_only(rw.ctx(), ty) {
            return None;
        }
        if rw.m().defined_by(b, "gen.zero").is_some() {
            return rw.replace(op, &[a]);
        }
        if rw.m().defined_by(a, "gen.zero").is_some() {
            return rw.replace(op, &[b]);
        }
        None
    });

    // `gen.sub %x, (gen.zero)` -> `%x`, `gen.sub %x, %x` -> `gen.zero` (integer-only)
    patterns.on("gen.sub").named("gen-sub-identity").run(|rw, op| {
        let [a, b] = rw.operands::<2>(op)?;
        let ty = rw.module().value(a).ty;
        if !is_integer_only(rw.ctx(), ty) {
            return None;
        }
        if rw.m().defined_by(b, "gen.zero").is_some() {
            return rw.replace(op, &[a]);
        }
        if a == b {
            return rw.replace_with(op, crate::parser::rewrite::OpSpec::new("gen.zero").result(ty));
        }
        None
    });

    // Bitwise identities (always integer-only):
    // `gen.and %x, %x` -> `%x`, `gen.and %x, 0` / `0, %x` -> `0`
    patterns.on("gen.and").named("gen-and-identity").run(|rw, op| {
        let [a, b] = rw.operands::<2>(op)?;
        if a == b {
            return rw.replace(op, &[a]);
        }
        if rw.m().defined_by(b, "gen.zero").is_some() {
            return rw.replace(op, &[b]);
        }
        if rw.m().defined_by(a, "gen.zero").is_some() {
            return rw.replace(op, &[a]);
        }
        None
    });

    // `gen.or %x, %x` -> `%x`, `gen.or %x, 0` / `0, %x` -> `%x`
    patterns.on("gen.or").named("gen-or-identity").run(|rw, op| {
        let [a, b] = rw.operands::<2>(op)?;
        if a == b || rw.m().defined_by(b, "gen.zero").is_some() {
            return rw.replace(op, &[a]);
        }
        if rw.m().defined_by(a, "gen.zero").is_some() {
            return rw.replace(op, &[b]);
        }
        None
    });

    // `gen.xor %x, %x` -> `gen.zero`, `gen.xor %x, 0` / `0, %x` -> `%x`
    patterns.on("gen.xor").named("gen-xor-identity").run(|rw, op| {
        let [a, b] = rw.operands::<2>(op)?;
        if rw.m().defined_by(b, "gen.zero").is_some() {
            return rw.replace(op, &[a]);
        }
        if rw.m().defined_by(a, "gen.zero").is_some() {
            return rw.replace(op, &[b]);
        }
        if a == b {
            let ty = rw.module().value(a).ty;
            return rw.replace_with(op, crate::parser::rewrite::OpSpec::new("gen.zero").result(ty));
        }
        None
    });

    // `gen.shl %x, 0` / `gen.shr %x, 0` -> `%x`
    for op_name in ["gen.shl", "gen.shr"] {
        patterns.on(op_name).named("gen-shift-zero").run(|rw, op| {
            let [a, b] = rw.operands::<2>(op)?;
            if rw.m().defined_by(b, "gen.zero").is_some() {
                rw.replace(op, &[a])
            } else {
                None
            }
        });
    }

    // Reflexive scalar integer comparisons (`x == x` -> `true`, `x < x` -> `false`, etc.)
    for (op_name, truth) in [
        ("gen.eq", true),
        ("gen.ne", false),
        ("gen.lt", false),
        ("gen.gt", false),
        ("gen.le", true),
        ("gen.ge", true),
    ] {
        patterns.on(op_name).named("gen-cmp-reflexive").run(move |rw, op| {
            let [a, b] = rw.operands::<2>(op)?;
            if a != b {
                return None;
            }
            let res_ty = rw.module().value(*rw.results(op).first()?).ty;
            if !matches!(rw.ctx().get_type(res_ty.base()), Some(Type::Integer(1))) {
                return None;
            }
            let ty = rw.module().value(a).ty;
            if !is_integer_only(rw.ctx(), ty) {
                return None;
            }
            let attr = rw.ctx().intern_attr(AttrValue::Bool(truth, TokenSpanIndex::INVALID));
            let val = rw.constant(op, attr, res_ty);
            rw.replace(op, &[val])
        });
    }
}
