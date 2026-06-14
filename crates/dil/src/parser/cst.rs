use dark_lang_common::{
    define_index,
    lexer::token_buffer::TokenIndex,
    value_store::{SharedValueStores, StringLiteralId},
};
use dark_lang_diagnostics::span::Span;

use super::{TokenizedBuffer, op::OpFlags};

/// Structural grammar rule that a CST node represents.
///
/// Rules of thumb:
///   - Only grammar structure lives here - never op identity.
///   - Op identity (arith.add, ctrl.ret, …) is carried by `OpKind` in `CstNode`.
///   - Plugins and the registry fill in `OpKind`; the parser only produces
///     `NodeKind::Op` with `OpKind::Unknown` and the registry resolves it later.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum NodeKind {
    // == Module
    Module,
    FileDecl,

    /// `#name = attr_value ;`  - named attribute alias
    AttrAlias,

    /// `!name = type_expr ;`   - named type alias
    TypeAlias,

    AliasDecl,
    ImportDecl,
    DialectDecl,
    /// Body of a nominal aggregate def — `struct.def`/`union.def { fields }`.
    AggregateDef,
    /// A single `name: !ty` member of an aggregate def.
    AggregateField,
    /// `(%T: !type, %U: !type)` parameter list on a parameterized type alias or
    /// struct def (`!Pair(%T: !type, %U: !type) = !tuple(%T, %U)`,
    /// `!Node(%T: !type) = struct.def {...}`).
    AliasParams,
    /// A single `%T` type-param reference used in type position.
    TypeParam,

    /// `func.def [visibility] @name(%p: !T) -> !T [attributes { }] [{ body }]`
    ///
    /// No body = forward declaration (formerly func.extern).
    /// Visibility keyword (`public`/`private`/`nested`) appears as child `Visibility` node.
    FuncDef,

    ParamList,
    Param,
    VariadicMarker, // trailing `...` in a param list — sets FuncFlags::VARIADIC

    // == Terminal
    ValueId,    // %name or %name.dotted - SSA def or use
    GlobalRef,  // @name / @"string" / @ns::name - global or function reference
    BlockLabel, // ^label - block label definition or branch target
    Name,       // plain or dotted identifier - field names, meta keys, affine vars
    RegName,    // Register name as operand - arm64.from_ir x0 = %a
    /// `[Rn]`, `[Rn, #imm]`, `[Rn, Rm]`, `[Rn, #imm]!`
    /// Children: RegName (base), optionally Literal or RegName (offset),
    ///           optionally AsmPreIndex for `!`.
    AsmMemAddr,
    /// Marker child of AsmMemAddr when `!` writeback is present.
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
    Literal,    // integer / float / bool / string literal
    NegLiteral, // -42 or -3.14 - minus sign paired with a number token

    // == Types
    Type,        // ! + inner - wrapper node for any type expression
    UnitType,    // !unit  !()
    BoolType,    // !bool
    NeverType,   // !never - bottom type, return of diverging functions
    AnyType,     // !any   - top type; every type is assignable to it
    IntegerType, // i8 i16 i32 i64 i128 - signless; sign carried by ops
    FloatType,   // f16 bf16 f32 f64 f80 f128 ppc_f128
    PtrType,     // !ptr<!T>
    ArrayType,   // !array<!T, N>  or  !array<!T, ?>
    MemrefType,  // !memref<!T, dim, ...>
    TensorType,  // !tensor<!T, d0, d1, ...>
    VecType,     // !vec<!T, N>
    RegType,     // !reg<class>
    TupleType,   // !tuple<!T, !U>
    ComplexType, // !complex<!f32>
    IndexType,   // !index - platform-width indexing integer
    NoneType,    // !none - absence-of-value (ML none)
    OpaqueType,  // !opaque<"dialect", "type_data">
    FuncType,    // !fn<(!T, !U) -> !V>
    NamedType,   // !MyType - opaque named type
    GenericType, // !Vec<!i32>  !Map<!str, !i64> - dialect-defined generic type
    TypeVal,     // !type - compile-time type value (runtime RTTI is !ptr<!TypeInfo>)
    TypeCall,    // !@Func(%T, %U) - compile-time type transformer call

    // == Generic args (use site - for dialect-defined generic types like !Vec<!i32>)
    GenericArgs,     // < Type, Type, ... >
    GenericArgClose, // shared > consumer

    // == Annotations
    ConstAnnot, // #const - forced compile-time annotation on op, param, or function

    // == Visibility
    Visibility, // public / private / nested on func.def

    // == Func attributes
    FuncAttrs, // `attributes { ... }` on func.def

    // == Attributes / Metadata
    AttrDict,
    AttrEntry,
    LocAnnot,

    // == Dialect attribute
    DialectAttr, // `#dialect.name<...>`

    // == Dense / Sparse attributes
    DenseAttr,  // `dense<...> : !type`
    SparseAttr, // `sparse<...> : !type`

    // == Extend attr alias  (`extend(#base) { key = val, ... }`)
    ExtendAttr, // base attr ref + extra AttrDict entries

    // == Affine map attribute
    AffineMapAttr, // `affine_map<...>` or `affine_set<...>`

    // == Location sub-kinds
    LocFile,     // loc("file":line:col)
    LocUnknown,  // loc(unknown)
    LocName,     // loc("name")
    LocCallsite, // loc(callsite(inner at outer))
    LocFused,    // loc(fused[...]) or loc(fused<"meta">[...])

    // == Region / Blocks
    Region, // { ^label: ... }*   - SSACFG (default)
    Block,
    BlockArgs,
    BlockArg,
    BlockRef, // ^label(%args) - branch target with block arguments (parens, no phi)

    // == Operations
    Op,
    ResultBind, // %a, %b, %c = ...
    OpBody,
    TypeSig,     // : (!T, !U) -> !V
    CastTypeSig, // : !src to !dst  - arith cast ops

    // == Arith-dialect CST nodes
    /// Predicate keyword in `arith.cmpi <pred>, %a, %b : !type`.
    /// Single identifier token child (eq / ne / slt / …).
    ArithPredicate,

    // == Error
    Error,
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
        dialect: &'static str,
    },
}

impl NodeKind {
    /// Returns `true` for any type-expression node kind.
    /// `NodeKind::Type` is transient (parser mutates it to a concrete kind);
    /// this covers all concrete type kinds that may appear in the CST.
    pub fn is_type(self) -> bool {
        matches!(
            self,
            NodeKind::Type
                | NodeKind::UnitType
                | NodeKind::BoolType
                | NodeKind::NeverType
                | NodeKind::AnyType
                | NodeKind::IntegerType
                | NodeKind::FloatType
                | NodeKind::PtrType
                | NodeKind::ArrayType
                | NodeKind::MemrefType
                | NodeKind::TensorType
                | NodeKind::VecType
                | NodeKind::RegType
                | NodeKind::TupleType
                | NodeKind::ComplexType
                | NodeKind::IndexType
                | NodeKind::NoneType
                | NodeKind::OpaqueType
                | NodeKind::FuncType
                | NodeKind::NamedType
                | NodeKind::GenericType
                | NodeKind::TypeVal
                | NodeKind::TypeCall
        )
    }
}

impl OpKind {
    fn to_string(&self, store: &SharedValueStores) -> String {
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

define_index!(IrNodeIndex {
    const ROOT = 0;
});

#[derive(Clone, Copy, Debug)]
pub enum CstChild {
    Token(TokenIndex),
    Node(IrNodeIndex),
}

#[derive(Debug, Clone)]
pub struct CstNode {
    pub kind: NodeKind,
    pub children_span: Span,
    pub first_token: TokenIndex,
    pub last_token: TokenIndex,

    pub op_kind: OpKind,
    pub op_flags: OpFlags,
}

#[derive(Debug, Clone)]
pub struct Cst {
    pub nodes: Vec<CstNode>,
    pub children: Vec<CstChild>,
    pub root: IrNodeIndex,
}

impl Cst {
    pub fn new() -> Self {
        Self {
            nodes: Vec::new(),
            children: Vec::new(),
            root: IrNodeIndex::ROOT,
        }
    }

    pub fn node(&self, id: IrNodeIndex) -> &CstNode {
        &self.nodes[id.0 as usize]
    }

    pub fn node_mut(&mut self, id: IrNodeIndex) -> &mut CstNode {
        &mut self.nodes[id.0 as usize]
    }

    pub fn children_of(&self, id: IrNodeIndex) -> &[CstChild] {
        let n = self.node(id);
        &self.children[n.children_span.as_range()]
    }

    pub fn print(
        &self,
        f: &mut std::fmt::Formatter<'_>,
        buf: &TokenizedBuffer,
    ) -> std::fmt::Result {
        self.print_node(self.root, f, buf, 0)
    }

    fn print_node(
        &self,
        node_id: IrNodeIndex,
        f: &mut std::fmt::Formatter<'_>,
        buf: &TokenizedBuffer,
        indent: usize,
    ) -> std::fmt::Result {
        let node = self.node(node_id);
        let indent_str = "  ".repeat(indent);

        let store = buf.value_store.read().unwrap();

        writeln!(
            f,
            "{}{:?} [Op: {}, flags: {}]",
            indent_str,
            node.kind,
            node.op_kind.to_string(&store),
            node.op_flags
        )?;

        for child in self.children_of(node_id) {
            match child {
                CstChild::Token(token_idx) => {
                    let token_text = buf.get_token_text(*token_idx);
                    writeln!(f, "  {}{:?} -> {:?}", indent_str, token_idx, token_text)?;
                }
                CstChild::Node(sub_node_id) => {
                    self.print_node(*sub_node_id, f, buf, indent + 1)?;
                }
            }
        }

        Ok(())
    }
}

pub struct CstPrinter<'a> {
    cst: &'a Cst,
    buf: &'a TokenizedBuffer,
}

impl<'a> std::fmt::Display for CstPrinter<'a> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.cst.print(f, self.buf)
    }
}

impl Cst {
    pub fn display<'a>(&'a self, buf: &'a TokenizedBuffer) -> CstPrinter<'a> {
        CstPrinter { cst: self, buf }
    }
}
