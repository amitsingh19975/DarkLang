use dark_lang_common::{
    define_index,
    index::Index,
    lexer::token_buffer::TokenIndex,
    value_store::{IdentifierId, SharedValueStores, StringLiteralId},
};
use dark_lang_diagnostics::span::Span;

use super::{TokenizedBuffer, op::OpFlags};

/// Structural grammar rule that a CST node represents.
///
/// Rules of thumb:
///   - Only grammar structure lives here — never op identity.
///   - Op identity (arith.add, ctrl.ret, …) is carried by `OpKind` in `CstNode`.
///   - Plugins and the registry fill in `OpKind`; the parser only produces
///     `NodeKind::Op` with `OpKind::Unknown` and the registry resolves it later.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum NodeKind {
    // == Module
    Module,
    FileDecl,
    AliasDecl,
    ImportDecl,
    DialectDecl,
    NamedMetadata,
    StructDef,
    StructField,
    FuncDef,
    FuncExtern,
    FuncGeneric,
    FuncConstraint,
    ParamList,
    Param,
    DataSection,
    GlobalVar,
    GlobalExtern,

    // == Terminal
    ValueId,    // %name or %name.dotted — SSA def or use
    GlobalRef,  // @name / @"string" / @ns::name — global or function reference
    BlockLabel, // ^label — block label definition or branch target
    Name,       // plain or dotted identifier — field names, meta keys, affine vars
    Literal,    // integer / float / bool / string literal
    NegLiteral, // -42 or -3.14 — minus sign paired with a number token
    RegHint,    // :rcx inside a param or block arg — register allocation hint

    // == Types
    Type,                // ! + inner — wrapper node for any type expression
    UnitType,            // !unit  !()
    BoolType,            // !bool
    NeverType,           // !never — bottom type, return of diverging functions
    SignedIntegerType,   // !i8 !i16 !i32 !i64 ...
    UnsignedIntegerType, // !u8 !u16 !u32 !u64 ...
    FloatType,           // !f16 !bf16 !f32 !f64 !f80 !f128 !ppc_f128
    PtrType,             // !ptr<!T>
    ArrayType,           // !array<!T, N>  or  !array<!T, ?>
    MemrefType,          // !memref<!T, dim, ...>
    VecType,             // !vec<!T, N>
    RegType,             // !reg<class>
    TupleType,           // !tuple<!T, !U>
    FuncType,            // !fn<(!T, !U) -> !V>
    NamedType,           // !MyType — opaque named type
    GenericType,         // !Vec<!i32>  !Map<!str, !i64> — use site instantiation
    TypeVal,             // !type — first-class type value (runtime or compile-time)

    // == Generic args (use site)
    GenericParams, // <T, U> — type arguments at a use site
    GenericParam,  // single argument inside GenericParams

    // == Type params (definition site)
    TypeParamList,    // ($T, $U, #const $N: !i64) — definition site param list
    TypeParam,        // single $T or #const $N entry
    TypeParamDefault, // = !i32  or  = 64  — optional default value or type
    TypeConstraint,   // #type — shorthand for !type #const

    // == Annotations
    ConstAnnot, // #const — forced compile-time annotation on op, param, or function
    PassAnnot,  // #pass { ... } — pass-specific annotation

    // == Attributes / Metadata
    AttrDict,
    AttrEntry,
    MetaAnnot,
    MetaEntry,
    LocAnnot,

    // == Region / Blocks
    Region,
    Block,
    BlockArgs,
    BlockArg,
    BlockRef, // ^label [ (%args) ] — branch target with optional block arguments

    // == Operations
    Op,
    ResultBind, // %a, %b, %c = ...
    OpBody,
    TypeSig, // : (!T, !U) -> !V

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
    buf: &'a TokenizedBuffer, // Adjust lifetime bounds to match your buffer
}

impl<'a> std::fmt::Display for CstPrinter<'a> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        // Forward the formatting duties to your existing print fn
        self.cst.print(f, self.buf)
    }
}

// Add a helper method to Cst to make creating the wrapper clean
impl Cst {
    pub fn display<'a>(&'a self, buf: &'a TokenizedBuffer) -> CstPrinter<'a> {
        CstPrinter { cst: self, buf }
    }
}
