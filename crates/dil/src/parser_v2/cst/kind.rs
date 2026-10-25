use dark_lang_common::value_store::{SharedValueStores, StringLiteralId};

use crate::parser::dialect_reg::DialectId;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum NodeKind {
    /// `module name {...}`
    Moduel,

    /// `#name = attr_value;` - named attribute alias
    AttrAlias,
    /// `!name = type_expr;` - named type alias
    TypeAlias,

    /// `(%a: !i32, ...)` — a parameter list on a `func.def` OR a parameterized
    /// type alias, e.g. `!Array(%T: !const(!type), %N: !const(!i32)) = !array(%T, %N)`.
    /// A *use* of a param (`%T`) is just a `ValueId` — no separate node.
    ParamList,
    /// `%name: type` — one parameter. Comptime-ness lives in the TYPE
    /// (`%N: !const(!i32)`, `%T: !const(!type)`), so type-params and const-params
    /// are the same node; the type system reads `!const(...)`.
    ParamItem,

    // NOTE: no `FuncDef` kind — `func.def` is a plain `Op` whose identity lives
    // in `op_kind` (like every other op). Its bespoke syntax (visibility, params,
    // region) is parsed by the func dialect's `parse_op` at `ParseContext::ModuleItem`.
    /// trailing `...` in a param list
    VariadicMarker,

    /// == Terminal

    /// %name or %name.dotted - SSA def or use
    ValueId,
    /// @name / @"string" / @ns::name / @"ns"::"name" - global or function reference
    GlobalRef,
    /// `^label` - a block's label on its definition (bare name; the block's
    /// typed params are a sibling `BlockArgList`). A branch target is `BlockRef`.
    BlockLabel,
    /// name / "name" / a.b.c / a."b".c - field namees, meta keys or affine vars
    Name,
    /// x0, rax, ...
    RegName,

    /// `[Rn]`, `[Rn, #imm]`, `[Rn, Rm]`, `[Rn, #imm]!`
    /// Children: RegName (base), optionally Literal or RegName (offset),
    ///           optionally AsmPreIndex for `!`.
    AsmMemAddr,

    /// Marker child of AsmMemAddr when `!` writeback is present.
    /// Example: `ldr r0, [r1, #4]!` -> Pre-indexed with writeback
    /// C/C++ => `*(++r1)`
    AsmPreIndex,

    /// Register list operand: `{v0.2d, v1.2d, v2.2d}`.
    ///
    /// Children: one `RegName` per register in list order.
    AsmRegList,

    /// Shift/extend modifier inside a memory address: `LSL #n`, `SXTW #n`, …
    ///
    /// Children tokens: shift-keyword Identifier, optional `#`, IntLiteral amount.
    AsmShift,

    /// Symbolic immediate operand: a bare identifier that represents a named
    /// constant in AArch64 assembly (condition code, barrier operand, etc.).
    ///
    /// Examples: `eq`, `ne`, `ish`, `sy`.  Carries one Identifier token.
    AsmSymImm,

    /// integer / float / bool / string literal
    Literal,

    /// -, +
    PrefixOp,
    /// -, +, *, /
    InfixOp,
    // TODO: Should I keep it or remove it completely. Op might require it.
    PostfixOp,
    /// `( expr )` — a parenthesised subexpression (grouping only; unwrap during
    /// CST→IR). Produced by the Pratt atom parser.
    Paren,

    // == Type
    //
    // The CST is SYNTACTIC — it keeps only the three shapes that differ in how
    // they parse. The builtin taxonomy (`!i32` vs `!bool` vs `!index` vs
    // `!array<…>` vs `!MyType`) is all `!ident` / `!ident<args>` and is
    // classified in CST→IR by reading the name + `GenericArgList`, NOT here.
    //
    /// `!name` or `!name<args>` — any nominal/parametric type. A `GenericArgList`
    /// child is present when it carries `<…>` / `(…)` arguments.
    Type,
    /// `(!T, !U) -> !V` — function type (distinct: parameter list + `->` result).
    FuncType,
    /// `!@Func(%T, %U)` — compile-time type-transformer call (distinct: `@` head).
    TypeCall,

    // == Generic Args
    /// (Type, Type, ...)
    GenericArgList,

    // == Annotations
    // (no `ConstAnnot` — comptime-ness is a type, `!const(T)`, not an annotation.)
    /// public / private / nested on func.def
    Visibility,

    // == Attributes
    AttrDict,
    /// `key = value`, or a bare flag `key` (≡ `key = true` — no value child).
    AttrEntry,
    AttrKey,
    AttrValue,
    /// `#name` used as a reference to a previously declared attribute alias.
    AttrRef,
    LocAnnot,

    /// '#dialect.name'
    DialectAttr,

    /// 'extend(#base) { ... }' or '#base + { ... }'
    ExtendAttr,

    // == Location sub-kinds
    /// loc("file":line:col)
    LocFile,
    /// loc(unknown)
    LocUnknown,
    /// loc("name")
    LocName,
    /// loc(callsite(inner at outer))
    LocCallsite,
    /// loc(fused[...])
    LocFused,

    // == Region / Blocks
    /// { ^label: ... } - SSA-CFG (default)
    Region,
    /// `^label(%a: !i32, ...): op*` - one basic block. Children: `BlockLabel`,
    /// optional `BlockArgList`, then its ops.
    Block,
    /// `(%a: !i32, %b: !f32)` - the TYPED parameter list on a block definition.
    /// A sibling of `BlockLabel` under `Block`, not nested in it.
    BlockArgList,
    /// `%a: !i32` - one typed block parameter.
    BlockArg,
    /// `^label(%v1, %v2)` - a branch SUCCESSOR: passes VALUES (no types), used in
    /// terminator operands. Distinct from `BlockArgList` (a block's own params).
    BlockRef,

    // == Operations
    Op,
    /// `%a, %b =` - the result bindings of an op; children are `ValueId` nodes.
    ResultBindList,
    /// The operands of a generic op — `%a, %b` (bare) or `(%a, %b)` (MLIR-style).
    /// Children are the operands: `ValueId` / `GlobalRef` / `Type` / `Literal`
    /// (types ARE operands, e.g. `type.const !i32`). Empty when the op has none.
    OperandList,
    /// : (!T, !U) -> !V
    TypeSign,
    /// : !src to !dst
    CastTypeSig,

    /// Predicate keyword in `arith.cmpi <pred>, %a, %b : !type`.
    /// Single identifier token child (eq / ne / slt / …).
    ArithPredicate,

    Error,
}

impl NodeKind {
    pub fn is_type(self) -> bool {
        matches!(
            self,
            NodeKind::Type | NodeKind::FuncType | NodeKind::TypeCall
        )
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum OpKind {
    /// Not yet resolved
    Unknown,

    /// The op name as an interned literal id
    Resolved(StringLiteralId),

    /// A user-registered plugin op.
    Plugin {
        op: StringLiteralId,
        dialect: DialectId,
    },
}

impl OpKind {
    pub(crate) fn to_string(&self, store: &SharedValueStores) -> String {
        match self {
            OpKind::Unknown => "?".to_string(),
            OpKind::Resolved(id) => format!("Resolved(`{}`)", store.string_literals_ref().get(*id)),
            OpKind::Plugin { op, dialect } => {
                format!(
                    "Plugin(op: `{}`, dialect: `{}`)",
                    store.string_literals_ref().get(*op),
                    dialect
                )
            }
        }
    }
}
