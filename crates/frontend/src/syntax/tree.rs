//! The syntax tree (frontend-syntax.md section 18): the shared concrete syntax tree (`dark_lang_common::cst`, the IR's
//! parser builds the same one) with the language's node kinds. It is lossless: a node's children are its tokens and
//! its sub-nodes in source order, so every token is in the tree exactly once. Nodes are in post-order, built directly
//! by the parser: a subtree is the contiguous id range ending at its root, and a function body is one slice.

use std::fmt::Write;
use std::sync::Arc;

use dark_lang_common::cst::{Cst, CstChild, TokenSpan};
use dark_lang_common::index::Index;
use dark_lang_common::lexer::token_buffer::TokenIndex;
use dark_lang_common::value_store::IdentifierId;

pub use dark_lang_common::cst::NodeId;

use super::forms::{Form, Forms};
use super::lex::Tokens;

macro_rules! node_kinds {
    ($($(#[$doc:meta])* $name:ident),+ $(,)?) => {
        #[repr(u8)]
        #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
        pub enum NodeKind { $($(#[$doc])* $name),+ }

        impl NodeKind {
            pub const fn name(self) -> &'static str {
                match self { $(NodeKind::$name => stringify!($name)),+ }
            }
        }
    };
}

node_kinds! {
    // MARK: Leaves
    /// A name: one token, the identifier (or raw identifier, or the operator of `+ :: ...`).
    Name,
    Int,
    Real,
    Str,
    Char,
    Bool,
    /// An absent optional part, so a construct's children keep fixed slots.
    None,
    /// Tokens that are not what the grammar expected; reported once.
    Error,
    /// `_`
    Wildcard,
    /// `.x`: a member of the expected type.
    ImplicitMember,
    /// `u32 within 0..=100`: an integer type restricted to a range (section 24): (type, range).
    Within,
    /// `$0`, `$1`: a closure's parameter by position.
    PositionalParam,
    /// `#loc`, `#known`: a compile-time name; called like a function when arguments follow.
    HashName,
    /// A mode word: `in`, `inout`, `out`, `move`.
    Mode,
    /// `%name`: an IR value's name (`.ssa`), in `fn.ir` parameters and `#ir` bindings.
    Ssa,
    /// The text of an interpolated string between its placeholders.
    InterpText,
    /// The text of a format spec between its holes.
    SpecText,

    // MARK: Expressions
    /// `"a {x} b"`: `InterpText` and `Placeholder` children in order.
    Interp,
    /// `{x}`, `{x=}`, `{x:spec}`: (expr, `FormatSpec` | None); `{x=}` has a `=` token.
    Placeholder,
    /// The spec after `:`: `SpecText` and hole expressions in order.
    FormatSpec,
    /// `(e)`
    Paren,
    /// `(a, b)`, `(x = 1, y = 2)` (`NamedArg` elements), `(x: i32, y: f32)` (`TupleField` elements): the elements.
    Tuple,
    /// `x: T` in a named tuple type: (`Name`, type).
    TupleField,
    /// `()`
    Unit,
    /// `[a, b]`
    Array,
    /// `[k: v, ...]`, `[:]`: `Entry` children.
    Dict,
    /// `k: v` in a dictionary literal.
    Entry,
    /// `T.{ a = 1, b }`: (type, `FieldInit`...).
    StructLit,
    /// `.{ a = 1 }`: `FieldInit` children.
    ImplicitStruct,
    /// `\Root.a.b` or `\.a.b`: (root | None, step... where each step is `Name`, `Int`, or generic `Call`).
    KeyPath,
    /// `a = 1`, or `a` alone: (name, value | None).
    FieldInit,
    /// `..base` in a struct literal, last: (base). The fields not written are the base's.
    StructBase,
    /// `{ statements }`: a block; a closure where a function type is expected.
    Block,
    /// `{ [captures] |a, b| -> R body }`: (`CaptureList` | None, `ClosureParams` | None, result | None, `Block`).
    Closure,
    /// `move { ... }` or `move { |a| ... }`: as `Closure`, owning its captures.
    MoveClosure,
    /// `[move buf, in cfg, &sum, n = x + 1, ..]`: `CaptureItem` / `CaptureRest` children.
    CaptureList,
    /// One capture entry inside `[...]`: (`Mode` | None, `Name`, init_expr | None).
    CaptureItem,
    /// `..` inside `[.., move buf]` allowing unlisted outer bindings to use default capture rules.
    CaptureRest,
    ClosureParams,
    /// `a`, `a: T`, `_`, `(pattern)`: (pattern, type | None).
    ClosureParam,
    /// `f(a, b = 1) { trailing }`: (callee, args...).
    Call,
    /// `name = value` in an argument list.
    NamedArg,
    /// `_` as an argument (or `name = _`): the parameter stays open, and the call is a partial application (section 21).
    Hole,
    /// `..` as an argument: every parameter not given stays open (section 21).
    Rest,
    /// `...xs` as an argument: an array, a slice or a tuple passed as separate arguments (section 34).
    Spread,
    /// `..pack` as an argument: splices a parameter pack, struct, or named tuple by name into a call.
    ArgSplice,
    /// `a.b`: (base, `Name`).
    Member,
    /// `a[i, j]`: (base, indices...).
    Index,
    /// `-x`, `!x`, `&x`, `..b`: the operator token, then the operand.
    Prefix,
    /// `x?`, `a..`, `p.*` (the dereference): the operand, then the operator token.
    Postfix,
    /// `a + b`: lhs, the operator token, rhs.
    Binary,
    /// `a = b`
    Assign,
    /// `x is p`: (value, pattern).
    Is,
    /// `x !is p`
    NotIs,
    /// `e#name`: the place of `e` as a `Loc` (section 45): (expr, `Name`).
    Capture,
    /// `unsafe { }`: (`Block`), or (`Attrs`, `Block`) for `@contract(no_resize(a)) unsafe { }`.
    Unsafe,
    /// `scoped { }`: non-escaping allocation scope (`Block`).
    Scoped,
    /// The `{ |err| ... }` of `a ?? { |err| ... }`, written as a closure and run as a block: the children of `Closure`.
    Handler,
    /// `move b`, `inout x` at a value, `in Allocator` as a type: the mode's token, then (expr).
    WithMode,
    /// `in T from(a)`, `Slice(T) from(a, b)`, `Array(T) from(ctx)`, `T from(.static)`: (type | None, target...).
    WithFrom,
    /// `@name(args)` as a value: (`Attr`).
    Directive,
    /// `@attr struct { ... }`: (`Attrs`, expr).
    Attributed,
    /// `#run e`: run `e` now (at compile time)
    Run,
    /// `#insert(e)`: in a quote, `e`'s value (or code) spliced in; elsewhere, the code `e` makes inserted here
    Insert,
    /// `#code { statements }`: a quote, the code as a value (`Code`)
    Quote,
    /// `#tokens { ... }`: a balanced token-stream quote (`TokenStream`), with direct `Insert` children for `#insert(e)` splices.
    TokenQuote,
    /// `return`, `return v`: (value | None).
    Return,
    /// `yield`, `yield v`: (value | None).
    Yield,
    /// `break`, `break@l v`: (label | None, value | None).
    Break,
    /// `continue`, `continue@l`: (label | None).
    Continue,

    // MARK: Forms
    /// A form of the syntax files' table (`forms.rs`) matched here: its node data is the form's index + 1. Children: its
    /// tokens and one node per capture, in source order (an absent `.opt` is `None`, a `.many` or `.some` a `List`).
    Form,
    /// The elements of a `.many` or `.some` capture, with their separators.
    List,
    /// `defer e`, `defer { }`
    Defer,
    /// `name@{ ... }` / `name@ { ... }`: (`Name`, `Block` | `Closure`).
    Labeled,
    /// A statement ended by `;` (its value is dropped).
    Discard,
    /// `.some(x) := value else { return }`: (pattern, value, block that leaves). The names are bound after it.
    LetElse,
    /// `.record(r) :: value else { return }`: compile-time pattern binding with diverging `else` block.
    ConstElse,

    // MARK: Patterns
    /// `x`, `inout x`: (`Mode` | None, `Name`).
    PatBind,
    /// `.some(p)`, `.none`, `Shape.circle(r)`: (path, sub-patterns...).
    PatVariant,
    /// `Point.{ x = 0, y }` or `.{ x = 0, y }`: (type | None, `PatField`...).
    PatStruct,
    /// `x = p`, `x`: (`Name`, pattern | None).
    PatField,
    /// `(a, b)`, `(x = a, y = b)` (`PatField` elements): the elements.
    PatTuple,
    /// `[a, b, ...]`: fixed-size array destructuring pattern: the elements.
    PatArray,
    /// `a | b`
    PatOr,
    /// A literal or a range of literals: (expr).
    PatValue,

    // MARK: Types
    /// `fn(a: A) -> R`: (`Params`, result | None).
    FnType,
    /// `some Tr` in a result (section 20): (trait).
    SomeType,
    /// `[N]T`: fixed-size array type desugaring to `FixedArray(T, N)`: (len_expr, elem_ty).
    ArrayType,
    /// `[]T`: slice type desugaring to `Slice(T)`: (elem_ty).
    SliceType,
    /// `[..]T`: growable vector type desugaring to `Vec(T)`: (elem_ty).
    VecType,
    /// `[d0, d1, ...]T` / `[?]T`: tensor type desugaring to `Tensor(T, [d0, d1, ...])`: (dim_0, ..., dim_k, elem_ty).
    TensorType,
    /// `?`: dynamic dimension marker (`-1`) inside a `TensorType` (`[4, ?]f32`).
    DynDim,
    /// `$T`: (`Name`). Its bound is the parameter's type (`$T: Integer`) or a `where`.
    Binder,
    /// `$$n`: a parameter baked when its argument is known (section 19).
    BakeBinder,

    // MARK: Declarations
    /// The source file: its items.
    File,
    /// `name :: value`: (`Attrs` | None, name (a `Name`, or a `Member` path for `fn.syntax :: ...`), type | None, value).
    Const,
    /// `name := value`, `name: T = value`, `name: T`: (`Attrs` | None, name, type | None, value | None).
    Var,
    /// `@a @b(x) #[f]`: `Attr` and `MetaAttrs` children.
    Attrs,
    /// `@name(args)`, `@fn.flavour(...)`: (path, args...).
    Attr,
    /// `#[f, g(x)]`: the functions applied to the declaration after it (section 40).
    MetaAttrs,
    /// `use a.b`, `use .x.{ y, z }`, `use @compiler(x)`: (path, `UseList` | None). A relative path starts with `.`.
    Use,
    UseList,
    /// `use.syntax .syntax`, `use.syntax pkg.module`: (path). Activates the module's forms; binds no names.
    UseSyntax,
    /// `[@private] use.export a.b`, `use.export .x.{ y, z }`: (attrs | None, path, `UseList` | None).
    UseExport,
    /// `fn(...) -> R where c { body }`: (variant | None, `Params`, result | None, where | None, body | None).
    Fn,
    Params,
    /// `[mode] name: T = default`: (`Attrs` | None, `Mode` | None, name | None, type | None, default | None); the name is None
    /// only in a function type (`fn(i32) -> i32`).
    Param,
    /// `...name: T`
    VariadicParam,
    /// `..pack: Schema`: (attrs | None, mode | None, name, schema_expr, None).
    ParamSplice,
    /// `fn.syntax`'s items in place of parameters (section 9): `SyntaxItem` children.
    SyntaxItems,
    /// `name: kind`, `.glued`, or an exact token: (`Name` | `Str` | `ImplicitMember`, kind | None).
    SyntaxItem,
    /// `= expr` after a signature.
    ExprBody,
    /// `%name: [mode] T`: an `fn.ir` parameter (section 7's `IrParam`): (`Ssa`, `Mode` | None, type).
    IrParam,
    /// An `fn.ir` body or an `#ir` snippet's (`.irRegion`): the section's begin token, its IR tokens (as the IR's lexer
    /// made them, in this file's buffer) and its end token. The parser parses them where they are, from the `{` to the
    /// `}`, with DIL's parser (`parse_region_cst`), and keeps the tree in `Tree::ir` for lowering to convert.
    IrBody,
    /// `struct($T: type) { ... }`, `struct.opaque`, `struct.comptime($R: type) { ... }`: (variant `Member` | None, `Repr` | None, fields...).
    Struct,
    /// `enum($T: type): u8 { ... }`: (variant | None, `Repr` | None, tag type | None, `Variant`...).
    Enum,
    Union,
    /// `trait($T: type): Super { items }`: (variant | None, `Repr` | None, `Supers` | None, `Where` | None, items...).
    Trait,
    /// Generic parameter list `($T: type, $N: usize)` inside `X(...)`.
    Repr,
    /// `[attrs] [$]name: T = default`: (`Attrs` | None, name, type, default | None).
    Field,
    /// `$name: T`: a field known at compile time.
    CtField,
    /// `using name: T`
    UsingField,
    /// `..Schema` inside a `struct { ... }` body: (attrs | None, schema_expr).
    FieldSplice,
    /// `name`, `name(A, B)`, `name = v`: (`Attrs` | None, name, payload `Tuple` | None, value | None).
    Variant,
    /// `extend T: A, B where c { items }`: (target, `Supers` | None, where | None, items...).
    Extend,
    /// `: A, B(x)` after `trait` or an extension's target: the traits it refines or conforms to, each a type.
    Supers,
    /// `e.(T)`: `e` as the type `T` (value, type). It converts nothing: a call overloaded on its result picks by it, a
    /// literal takes it, and anything else must already be `T`.
    Ascribe,
    /// `sql"select 1"`, `re"a{x}"`: a string and the prefix glued to it (`Name`, string): a type the string takes (through
    /// its `fromString`), or an `fn.prefix` it is given to.
    Prefixed,
    /// `5u8`, `2.5ms`, `3x`: a literal and the suffix glued to it (literal, `Name`): a type the literal takes, or an
    /// `fn.suffix` it is given to.
    Suffixed,
    /// `where c`
    Where,
    /// `pre c` before a body: what the caller owes, checked on entry. The first statements of the body's `Block`: (`c`).
    Pre,
    /// `post c` before a body: what the function owes, checked wherever it returns: (`ResultName`, `c`).
    Post,
    /// `decreases e`: what gets smaller on each recursive call.
    Decreases,
    /// `increases e to n`: what gets larger on each recursive call, and the most it may be.
    Increases,
    /// The clauses of a declaration with no body: a sixth child of its `Fn`, after the `None` body: (`Pre` | `Post` ...).
    Clauses,
    /// The `result` a `post` clause declares (no token of its own).
    ResultName,
    /// `[attrs] rewrite(params) [where c] { clauses... }` or `=> clause`:
    /// (attrs | None, `Params` | None, `Where` | None, `RewriteClause`...).
    Rewrite,
    /// `pat [, pat...] [if guard] (=> | <=>) rhs`:
    /// (`Tuple` of LHS patterns, guard | None, rhs). `data == 1` for `<=>`, `0` for `=>`.
    RewriteClause,
}

/// The tree of one file (or one quote, or one piece of inserted code).
pub struct Tree {
    pub cst: Arc<Cst<NodeKind>>,
    /// The forms its `Form` nodes are of.
    pub forms: Arc<Forms>,
    /// Its bodies' scopes, decided by the parser: a function, a block, a closure, an entry form each open one, linked
    /// to the one around it by index (a parent chain). A name inside a body has its scope's index `+ 1` as its data.
    pub scopes: Vec<Scope>,
    /// The local declarations, in node order: a local (`x := ...`), a parameter, a pattern's binding, a local constant.
    pub decls: Vec<LocalDecl>,
    /// Parallel to `decls`: index of the previous declaration in the same scope (`u32::MAX` = none).
    pub(crate) prev_in_scope: Arc<[u32]>,
    /// Each `IrBody` (an `#ir` snippet, an `fn.ir` body) with its IR, parsed by DIL's parser where the file was parsed
    /// (in node order): lowering converts it into the function it builds.
    pub ir: Vec<(NodeId, dark_lang_dil::parser::cst::Cst)>,
    /// True if the file contains any non-quoted `#run` expression (lets `DeclareTask` skip scanning the tree in O(1)).
    pub has_run: bool,
    /// Each declaration written in an `@import(...) { }` or `@export(...) { }` block, with the block's attribute, in
    /// node order.
    pub block_members: Vec<(NodeId, NodeId)>,
}

/// A scope of a body: the one around it, if any, plus its per-scope local chain and 64-bit Bloom filter (16 bytes).
#[derive(Clone, Copy, Debug)]
pub struct Scope {
    /// 64-bit Bloom mask over declared identifier ids in this scope: skips scopes that cannot hold `name` in 1 op.
    pub(crate) bloom: u64,
    /// Enclosing scope index (`u32::MAX` = none).
    pub(crate) parent_raw: u32,
    /// Index into `Tree::decls` of the last declaration in this scope (`u32::MAX` = none).
    pub(crate) last_decl: u32,
}

const _: () = assert!(std::mem::size_of::<Scope>() == 16);

impl Scope {
    #[inline(always)]
    pub(crate) const fn new(parent: Option<u32>) -> Self {
        Scope {
            bloom: 0,
            parent_raw: match parent {
                Some(p) => p,
                Option::None => u32::MAX,
            },
            last_decl: u32::MAX,
        }
    }

    #[inline(always)]
    pub const fn parent(self) -> Option<u32> {
        if self.parent_raw == u32::MAX {
            Option::None
        } else {
            Some(self.parent_raw)
        }
    }
}

#[inline(always)]
pub(crate) fn scope_bloom_bit(name: IdentifierId) -> u64 {
    let x = (name.value() as u32).wrapping_mul(0x9E37_79B1);
    1u64 << (x >> 26)
}

/// A name a body declares: its name, its declaration node (`Var`, `Param`, `PatBind`, `Const`), its scope.
#[derive(Clone, Copy, Debug)]
pub struct LocalDecl {
    pub name: IdentifierId,
    pub node: NodeId,
    pub scope: u32,
}

impl Tree {
    pub fn len(&self) -> usize {
        self.cst.len()
    }

    pub fn is_empty(&self) -> bool {
        self.cst.is_empty()
    }

    /// The `@import` / `@export` attribute of the block the declaration `n` is written in.
    pub fn block_attr(&self, n: NodeId) -> Option<NodeId> {
        let i = self.block_members.binary_search_by_key(&n.index(), |(member, _)| member.index()).ok()?;
        Some(self.block_members[i].1)
    }

    /// Calls `f` with each item of `block` (a `;` looked through), and with those of a `#if`'s branches in it.
    pub fn each_block_item(&self, block: NodeId, f: &mut impl FnMut(NodeId)) {
        for mut item in self.nodes(block) {
            while self.kind(item) == NodeKind::Discard {
                item = self.child(item, 0);
            }
            if self.builtin_form(item) == Some(super::forms::BuiltinForm::CtIf) {
                self.each_branch_item(item, f);
            } else {
                f(item);
            }
        }
    }

    fn each_branch_item(&self, n: NodeId, f: &mut impl FnMut(NodeId)) {
        for c in self.nodes(n) {
            match self.kind(c) {
                NodeKind::Block => self.each_block_item(c, f),
                _ => self.each_branch_item(c, f),
            }
        }
    }

    pub(crate) fn record_block_members(&mut self, blocks: &[NodeId]) {
        let mut members = Vec::new();
        for &block in blocks {
            // the block's one attribute (more than one is reported where the block is declared)
            let Some(attr) = self.nodes(self.child(block, 0)).find(|&a| self.kind(a) == NodeKind::Attr) else {
                continue;
            };
            self.each_block_item(self.child(block, 1), &mut |item| members.push((item, attr)));
        }
        members.sort_by_key(|(member, _)| member.index());
        self.block_members = members;
    }

    /// The scope a name inside a body is in.
    #[inline]
    pub fn scope_of(&self, n: NodeId) -> Option<u32> {
        let node = self.cst.node(n);
        match (node.kind, node.data) {
            (NodeKind::Name, Some(d)) => Some(d.get() - 1),
            _ => Option::None,
        }
    }

    /// The local `name` names at the use `at`: the last declaration before it (a smaller node id: post-order puts a
    /// declaration before the code after it, and after its own value, so `x := x + 1` reads the `x` before it) in its
    /// scope or one around it.
    ///
    /// Walks only the enclosing scopes (typically depth 1-4) and uses a per-scope Bloom filter + linked chain so
    /// resolution is O(locals in enclosing scopes) rather than O(decls in file).
    #[inline]
    /// Whether the `Binder` `n` is `$err`.
    pub fn is_error_name(&self, tokens: &Tokens, n: NodeId) -> bool {
        self.nodes(n).next().and_then(|name| self.token(name)).is_some_and(|t| tokens.get_token_text(t) == "err")
    }

    /// Whether the `Binary` `n` is a `??`.
    pub fn is_coalesce(&self, tokens: &Tokens, n: NodeId) -> bool {
        self.token(n).is_some_and(|t| tokens.get_token_text(t) == "??")
    }

    /// The `$err`s under `root`, the right side of a `??`, that mean its error. One on the right of a `??` inside is that
    /// one's, and a closure is a function of its own, which the name does not reach into.
    pub fn error_names(&self, tokens: &Tokens, root: NodeId) -> Vec<NodeId> {
        let mut out = Vec::new();
        let mut pending = vec![root];
        while let Some(n) = pending.pop() {
            match self.kind(n) {
                NodeKind::Binder if self.is_error_name(tokens, n) => out.push(n),
                NodeKind::Closure | NodeKind::Fn => {}
                NodeKind::Binary if self.is_coalesce(tokens, n) => pending.extend(self.nodes(n).next()),
                _ => pending.extend(self.nodes(n)),
            }
        }
        out
    }

    pub fn local(&self, name: IdentifierId, at: NodeId) -> Option<NodeId> {
        let mut scope = self.scope_of(at)?;
        let bit = scope_bloom_bit(name);
        loop {
            let sc = self.scopes[scope as usize];
            if sc.bloom & bit != 0 {
                let mut idx = sc.last_decl;
                while idx != u32::MAX {
                    let d = self.decls[idx as usize];
                    if d.node < at && d.name == name {
                        return Some(d.node);
                    }
                    idx = self.prev_in_scope[idx as usize];
                }
            }
            match sc.parent() {
                Some(p) => scope = p,
                Option::None => return Option::None,
            }
        }
    }

    /// The IR tree of the `IrBody` `n`: none when its IR didn't parse (reported where the file was parsed).
    pub fn ir_section(&self, n: NodeId) -> Option<&dark_lang_dil::parser::cst::Cst> {
        let i = self.ir.binary_search_by_key(&n, |(id, _)| *id).ok()?;
        Some(&self.ir[i].1)
    }

    /// The form a `Form` node is of.
    /// Whether a `K::FnType` node was parsed with the `.thin` flavour (`fn.thin(...) -> ...`).
    #[inline]
    pub fn is_thin_fn_type(&self, n: NodeId) -> bool {
        let node = self.cst.node(n);
        node.kind == NodeKind::FnType && node.data.is_some_and(|d| d.get() & 1 != 0)
    }

    /// Whether a `K::FnType` node was written `@contextless`.
    #[inline]
    pub fn is_contextless_fn_type(&self, n: NodeId) -> bool {
        let node = self.cst.node(n);
        node.kind == NodeKind::FnType && node.data.is_some_and(|d| d.get() & 2 != 0)
    }

    /// Whether a `K::FnType` node was parsed with the `.once` flavour (`fn.once(...) -> ...`).
    #[inline]
    pub fn is_once_fn_type(&self, n: NodeId) -> bool {
        let node = self.cst.node(n);
        node.kind == NodeKind::FnType && node.data.is_some_and(|d| d.get() & 4 != 0)
    }

    #[inline]
    pub fn form(&self, n: NodeId) -> Option<&Form> {
        let node = self.cst.node(n);
        match (node.kind, node.data) {
            (NodeKind::Form, Some(d)) => Some(self.forms.at(d.get() as usize - 1)),
            _ => Option::None,
        }
    }

    /// The built-in form tag of `n`, if `n` is a `Form` whose body builds `builtin.node.X(...)`.
    #[inline]
    pub fn builtin_form(&self, n: NodeId) -> Option<super::forms::BuiltinForm> {
        self.form(n)?.builtin
    }

    /// The path of `@compiler(X.y)` among a declaration's `Attrs`, as written (shared by `declare` and `header`).
    /// The attribute `@name` or `@name(arg)` among a declaration's `Attrs`: `Some(None)` written without an argument,
    /// `Some(Some(arg))` with one.
    /// Returns the `NodeKind::Attr` node matching `name` inside `attrs` (`NodeKind::Attrs`), if present.
    pub(crate) fn attr_node(
        &self,
        tokens: &Tokens,
        attrs: NodeId,
        name: IdentifierId,
    ) -> Option<NodeId> {
        if self.kind(attrs) != NodeKind::Attrs {
            return Option::None;
        }
        self.nodes(attrs)
            .filter(|&a| self.kind(a) == NodeKind::Attr)
            .find(|&a| {
                self.nodes(a).next().is_some_and(|p| {
                    self.kind(p) == NodeKind::Name
                        && self.token(p).is_some_and(|at| {
                            tokens.get_kind(at) == super::Tok::Identifier
                                && tokens.get_identifier(at) == name
                        })
                })
            })
    }

    /// Returns `Some(arg)` when `attrs` (`NodeKind::Attrs`) has an attribute `@name` (with optional first arg).
    pub(crate) fn attr(
        &self,
        tokens: &Tokens,
        attrs: NodeId,
        name: IdentifierId,
    ) -> Option<Option<NodeId>> {
        let attr = self.attr_node(tokens, attrs, name)?;
        Some(self.nodes(attr).nth(1))
    }

    pub(crate) fn compiler_binding(
        &self,
        tokens: &Tokens,
        attrs: NodeId,
        compiler_id: IdentifierId,
    ) -> Option<String> {
        if self.kind(attrs) != NodeKind::Attrs {
            return Option::None;
        }
        let attr = self
            .nodes(attrs)
            .filter(|&a| self.kind(a) == NodeKind::Attr)
            .find(|&a| {
                self.nodes(a).next().is_some_and(|p| {
                    self.kind(p) == NodeKind::Name
                        && self.token(p).is_some_and(|at| {
                            tokens.get_kind(at) == super::Tok::Identifier
                                && tokens.get_identifier(at) == compiler_id
                        })
                })
            })?;
        let arg = self.nodes(attr).nth(1)?;
        let span = self.span(arg);
        Some(
            (span.start_index().value()..=span.end_index().value())
                .map(|i| tokens.get_token_text(TokenIndex::new(i)))
                .collect(),
        )
    }

    /// The `File` node: the last one.
    pub fn root(&self) -> NodeId {
        self.cst.root
    }

    pub fn kind(&self, n: NodeId) -> NodeKind {
        self.cst.node(n).kind
    }

    /// The tokens the node covers.
    pub fn span(&self, n: NodeId) -> TokenSpan {
        self.cst.node(n).token
    }

    /// The node's sub-nodes in order (its tokens left out).
    pub fn nodes(&self, n: NodeId) -> impl DoubleEndedIterator<Item = NodeId> + '_ {
        self.cst.children_of(n).iter().filter_map(|c| match c {
            CstChild::Node(id) => Some(id),
            CstChild::Token(_) => None,
        })
    }

    /// The node's own tokens in order (its sub-nodes left out).
    pub fn tokens(&self, n: NodeId) -> impl DoubleEndedIterator<Item = TokenIndex> + '_ {
        self.cst.children_of(n).iter().filter_map(|c| match c {
            CstChild::Token(t) => Some(t),
            CstChild::Node(_) => None,
        })
    }

    /// The `i`th sub-node: a construct's slot.
    #[inline]
    /// The block of an `unsafe { }` or `scoped { }`: its last child (an `unsafe` may carry attributes before it: `@contract(..) unsafe { }`).
    pub fn contained(&self, n: NodeId) -> NodeId {
        self.nodes(n).last().expect("a block in an unsafe or scoped block")
    }

    pub fn child(&self, n: NodeId, i: usize) -> NodeId {
        self.nodes(n).nth(i).expect("a child at this slot")
    }

    /// The first two sub-nodes in a single pass over CST children.
    #[inline]
    pub fn children2(&self, n: NodeId) -> (NodeId, NodeId) {
        let mut it = self.nodes(n);
        (it.next().expect("child 0"), it.next().expect("child 1"))
    }

    /// The first three sub-nodes in a single pass over CST children.
    #[inline]
    pub fn children3(&self, n: NodeId) -> (NodeId, NodeId, NodeId) {
        let mut it = self.nodes(n);
        (
            it.next().expect("child 0"),
            it.next().expect("child 1"),
            it.next().expect("child 2"),
        )
    }

    /// The first four sub-nodes in a single pass over CST children.
    #[inline]
    pub fn children4(&self, n: NodeId) -> (NodeId, NodeId, NodeId, NodeId) {
        let mut it = self.nodes(n);
        (
            it.next().expect("child 0"),
            it.next().expect("child 1"),
            it.next().expect("child 2"),
            it.next().expect("child 3"),
        )
    }

    pub fn arity(&self, n: NodeId) -> usize {
        self.nodes(n).count()
    }

    /// For a `NodeKind::Return` node, returns `(optional_label, value_or_none)`.
    /// Unlabeled `return [v]` has 1 child `(value | None)`; labeled `return@label [v]` has 2 children `(Name, value | None)`.
    #[inline]
    pub fn return_parts(&self, n: NodeId) -> (Option<NodeId>, NodeId) {
        let mut it = self.nodes(n);
        let first = it.next().expect("Return child 0");
        match it.next() {
            Some(val) => (Some(first), val),
            None => (None, first),
        }
    }

    /// For a `NodeKind::Yield` node, returns its value child (or `NodeKind::None` if bare `yield`).
    #[inline]
    pub fn yield_value(&self, n: NodeId) -> NodeId {
        self.child(n, 0)
    }

    /// The node's first own token: a leaf's token, a `Binary`'s operator, a form's keyword.
    pub fn token(&self, n: NodeId) -> Option<TokenIndex> {
        self.tokens(n).next()
    }

    // MARK: Printing

    /// The tree as nested parentheses, for tests and `--dump=tree`. A leaf prints its token; a node prints its
    /// sub-nodes, and an operator node its operator.
    pub fn dump(&self, tokens: &Tokens) -> String {
        let mut out = String::new();
        if !self.is_empty() {
            self.dump_node(self.root(), tokens, &mut out);
        }
        out
    }

    fn dump_node(&self, n: NodeId, tokens: &Tokens, out: &mut String) {
        use NodeKind::*;
        let kind = self.kind(n);
        let text = |t: TokenIndex| tokens.get_token_text(t).replace('\n', "\\n");
        match kind {
            // a leaf of a sigil and a name (`.some`, `$0`, `#loc`) prints its name
            Name | Int | Real | Str | Char | Bool | ImplicitMember | PositionalParam | HashName
            | Mode | Ssa | InterpText | SpecText => {
                let _ = write!(
                    out,
                    "{}:{}",
                    kind.name(),
                    self.tokens(n).next_back().map(text).unwrap_or_default()
                );
                return;
            }
            None | Unit | Wildcard | Hole | Rest => {
                out.push_str(kind.name());
                return;
            }
            Error => {
                let span = self.span(n);
                let _ = write!(
                    out,
                    "Error[{}..{}]",
                    span.start_index().value(),
                    span.end_index().value()
                );
                return;
            }
            _ => {}
        }
        out.push('(');
        // a form prints its name (`if`, `forParallel`)
        match self.form(n) {
            Some(form) => out.push_str(&form.name),
            Option::None => out.push_str(kind.name()),
        }
        let spelled = match kind {
            Binary | Prefix | Postfix => self.token(n),
            Placeholder => self.tokens(n).find(|&t| tokens.get_token_text(t) == "="),
            _ => Option::None,
        };
        if let Some(t) = spelled {
            let _ = write!(out, " {}", text(t));
        }

        for c in self.nodes(n) {
            out.push(' ');
            self.dump_node(c, tokens, out);
        }
        out.push(')');
    }
}
