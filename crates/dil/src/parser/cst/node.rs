use dark_lang_common::value_store::{SharedValueStores, StringLiteralId};

use crate::parser::ir::{dialect::reg::DialectId, loc::TokenSpan};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum NodeKind {
    /// module @name {}
    Module,

    /// #name = ...;
    AttrAlias,
    /// #name = HERE;
    AliasValue,
    /// !name = ...;
    TypeAlias,

    /// (%a: !i32 #attr, ...)
    ParamList,
    /// %a: !i32 #attr
    ParamItem,

    /// `...`
    VariadicMarker,

    /// A use of an SSA value: `%a`, `%0`, `%r#1` (member of a result group)
    ValueUse,
    /// A definition: `%a`, or `%r:2` in a result list (a group of two results)
    ValueDef,
    /// @name, @a::b::c, @"this is a sentence", etc
    SymboldRef,
    /// ^label
    BlockLabel,
    /// name, "name", a.b.c, "a.b.c", etc
    Name,

    /// An assembly register by spelling: `x0`, `rax`, `v0.4s` (the glued tokens stay as
    /// written), a virtual register `$a`, a PTX register `%r1`, or a pseudo register in a
    /// clobber list (`memory`, `flags`). Which of these is valid is the arch table's to say.
    RegName,

    /// `{ ... }` body of an `asm.block`: instructions, labels and directives, one per line
    /// (or separated by `;`).
    AsmBody,
    /// `[@pred] [prefix...] mnemonic[.suffix...] operand, ...`; the mnemonic is a `Name`
    /// whose glued tokens (`ld.global.v4.f32`) stay as written.
    AsmInst,
    /// A prefix word before the mnemonic: `lock`, `rep`.
    AsmPrefix,
    /// `@%p1` or `@!%p1`: a guard in front of an instruction.
    AsmPredicate,
    /// `%r =` in front of the mnemonic, for architectures that write the result first (SPIR-V).
    AsmResult,
    /// `name:` / `1:` / `.Lloop:` inside an asm body.
    AsmLabel,
    /// `.align 4`, `.reg .pred %p1`: an assembler directive.
    AsmDirective,
    /// `.inst 0xd503437f`: one or more already encoded instruction words, inserted as they
    /// are. The bytes are opaque, so nothing can be inferred about what they clobber.
    AsmRawInst,
    /// `{k1}`, `{z}`: a decorator glued behind an operand (AVX-512 masks).
    AsmDecorator,
    /// `ins(x0 = %a)` / `outs(x0 : i64)` entry, physical or virtual (`gp64 $a = %a`).
    AsmBinding,
    /// `ins(...)` or `outs(...)` of an `asm.block`: the keyword and its `AsmBinding`s.
    AsmBindingList,
    /// `clobbers(x9, memory)` or `clobbers exact(...)`.
    ClobberList,

    /// `[Rn]`, `[Rn, #imm]`, `[Rn, Rm]`, `[Rn, #imm]!`, `[rbx + rcx*4 + 8] : i64`.
    ///
    /// Children: the components between the brackets (expressions over registers and
    /// integers, or `AsmShift`s), optionally `AsmPreIndex` for `!`, and an optional
    /// `: type` that gives the access size. A post-indexed form (`[x1], #8`) is just the
    /// next operand; the arch table decides what it means.
    AsmMemAddr,

    /// Marker child of AsmMemAddr when `!` writeback is present.
    /// Example: `ldr r0, [r1, #4]!` -> Pre-indexed with writeback
    /// C/C++ => `*(++r1)`
    AsmPreIndex,

    /// Register list operand: `%{v0.2d, v1.2d, v2.2d}`.
    AsmRegList,

    /// Shift/extend modifier inside a memory address: `LSL #n`, `SXTW #n`, …
    AsmShift,

    /// `eq`, `ne`, `ish`, `sy`, etc
    AsmSymImm,

    /// integer / float / bool / string literal
    Literal,

    /// -, +
    PrefixOp,
    /// -, +, *, /
    InfixOp,

    PostfixOp,

    /// `( expr )`
    Paren,
    /// `( e, e, ... )` or `[ e, ... ]`: a delimited, comma separated list of expressions or
    /// names (dialect syntax such as affine dimension lists and result lists).
    ExprList,

    /// Dialect type `!dialect.name<...>`, parsed by the dialect or generically.
    Type,
    /// Builtin type spelled without `!`: `i32`, `index`, `tensor<4x?xf32>`, ...
    BuiltinType,
    /// `<...>` of a builtin type (`tensor<4x?xf32, #layout>`).
    TypeParams,
    /// `name: type` inside `struct<…>` / `union<…>`.
    Field,

    /// `<T: integer, N: index>` after a symbol name: the parameters of a generic function or
    /// `type.def`, scoped to that symbol.
    GenericHeader,
    /// `T: integer`: a `Name`, `:`, and the constraint (a type such as `type`, `index`, or a
    /// trait name; the CST does not decide which).
    GenericParam,
    /// `where M = tensor<4xT>, ...` after a function's results: names for types, in scope in the
    /// signature and the body.
    WhereClause,
    /// `M = tensor<4xT>`: a `Name`, `=` and a type.
    WhereBinding,
    /// `<i32, 16>` after a symbol reference: the arguments binding a generic symbol's parameters
    /// (types and constants are both attribute values).
    GenericArgs,
    /// `@matrix<i32, 4, 4>` in type position: a reference to a `type.def` symbol and its
    /// arguments.
    SymbolType,
    /// A glued dimension run such as `4x?xf32`, kept as its original tokens; the element type
    /// may continue inside the last token (`x4xvector`) followed by its own `TypeParams`.
    ShapeDims,
    /// `(!T, !U) -> !V`
    FuncType,

    /// `public`, `private`, or `nested`
    Visibility,

    /// { ... }
    AttrDict,
    /// [ ... ]
    AttrList,
    /// < ... >
    AttrDialect,

    AttrEntry,
    AttrKey,
    AttrValue,

    /// `#name` refers to previously defined attribute or alias
    AttrRef,
    /// `!name` refers to previously defined type or alias
    TypeRef,

    /// loc("file", line, col)
    /// `loc(...)` after an op or a block argument: the keyword, parens and one location
    Loc,
    /// `#alias` standing for a location inside `loc(...)`
    LocRef,
    LocFile,
    LocUnknown,
    LocName,
    LocCallsite,
    LocFused,
    LocSource,

    /// `~name = [ part = loc(…), … ]`: a capture table (an item of the module)
    CaptureTable,
    /// `part = loc(…)` inside a capture table: a `Name` and a `Loc`
    CaptureEntry,
    /// `~name` after an op: the table its location is tagged with (a `Name`)
    CaptureTag,
    /// `f"text {%x} more"`: the tokens of a format string, with each placeholder as a `FormatPlaceholder`
    FormatString,
    /// `{%x}`, `{%x:u}`, `{(%p, %n):str}`, `{name:src}`: value uses or a `Name`, and a `FormatSpec`
    FormatPlaceholder,
    /// the spec after the `:` of a placeholder
    FormatSpec,
    /// `label name f"text"` of `cf.panic` and `cf.assert`: a `Name` and the text (a `FormatString` or a string token)
    PanicLabel,

    /// { ^label: ... }
    Region,
    /// `^label(%a: !i32, ...): ...`
    Block,
    /// `(%a: !i32, %b: !f32)`
    BlockArgList,
    BlockArg,
    /// `^label` as a reference (a successor, or the head of one)
    BlockRef,
    /// `^bb1(%x, %y : i32, i64)`: a block reference with its operands
    Successor,
    /// `[^bb1, ^bb2(%x : i32)]` in the generic form
    SuccessorList,
    /// `default: ^bb1(%a : i32)` / `42: ^bb2` in a `cf.switch`: the case label, `:`, and a
    /// `Successor`.
    SwitchCase,
    /// `<{ key = value }>` in the generic form
    Properties,
    /// `({ ... }, { ... })` in the generic form
    RegionList,

    /// An operation: `[results =] name body [loc(...)]`, generic or custom syntax
    Op,
    /// `%a, %b =` or `%r:2 =`
    ResultBindList,
    /// `(%a, %b, ...)`
    OperandList,

    /// : (!T, !U) -> !V
    TypeSign,

    /// : !src to !dst
    CastTypeSig,

    /// Predicate keyword in `arith.cmpi <pred>, %a, %b : !type`.
    ArithPredicate,

    Error,
}

/// Payload of an op node: what the op is called and where its (possibly dotted) name sits.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OpInfo {
    pub kind: OpKind,
    pub name: TokenSpan,
}

impl NodeKind {
    pub fn is_type(self) -> bool {
        matches!(self, NodeKind::Type | NodeKind::FuncType)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum OpKind {
    /// No registered dialect owns the name (reported at parse time, still kept in the tree).
    Unknown(StringLiteralId),

    /// Owned by a registered dialect. Flags, regions and the like are the converter's to
    /// look up: the parser does not need them.
    Known {
        name: StringLiteralId,
        dialect: DialectId,
    },
}

impl OpKind {
    pub fn name(self) -> StringLiteralId {
        match self {
            OpKind::Unknown(name) | OpKind::Known { name, .. } => name,
        }
    }

    pub(crate) fn to_string(&self, store: &SharedValueStores) -> String {
        match self {
            OpKind::Unknown(name) => {
                format!("Unknown(`{}`)", store.string_literals_ref().get(*name))
            }
            OpKind::Known { name, dialect } => format!(
                "Known(`{}`, dialect: `{}`)",
                store.string_literals_ref().get(*name),
                dialect
            ),
        }
    }
}
