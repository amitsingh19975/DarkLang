//! Building IR from code.
//!
//! A [`Builder`] makes a module the way the parser does, without text: the same ops, types and
//! attributes, so everything that reads parsed IR (the printer, the checks, passes) reads built
//! IR, and what is built prints as source that parses back to the same module.
//!
//! ```
//! use dark_lang_dil::builder::prelude::*;
//!
//! let mut b = Builder::new();
//! let i64 = b.i64();
//!
//! // func.func @add(%a: i64, %b: i64) -> i64
//! let add = b.func("add").arg("a", i64).arg("b", i64).returns(&[i64]).define(|b, args| {
//!     b.addi(args[0], args[1])        // returning values is `func.return`
//! });
//!
//! // a branch and a loop
//! b.func("sum_to").arg("n", i64).returns(&[i64]).define(|b, args| {
//!     let (zero, one) = (b.const_int(i64, 0), b.const_int(i64, 1));
//!     let total = b.for_loop(zero, args[0], one, &[zero], |b, i, carried| {
//!         let next = b.addi(carried[0], i);
//!         next                          // returning values is `scf.yield`
//!     });
//!     total[0]
//! });
//!
//! // calls type-check against the callee
//! b.func("main").returns(&[i64]).define(|b, _| {
//!     let (x, y) = (b.const_int(i64, 40), b.const_int(i64, 2));
//!     b.call(&add, &[x, y]).one()
//! });
//!
//! let built = b.finish().unwrap();
//! println!("{built}");
//!
//! // the VM and the JIT take the module as it is: nothing is printed and parsed
//! // vm.add_built(&built)?;                                  (dark-lang-dil)
//! // Tiering::start(runtime, &built, policy)?;               (dark-lang-mlir: `Program` is source text or a built module)
//! ```
//!
//! # How it works
//!
//! - **Values and types are plain handles** ([`Value`], [`Ty`], [`Block`], [`Op`]): `Copy`, no
//!   lifetimes, so they go into variables, vectors and closures freely. A value remembers its type.
//! - **The builder has a place where the next op goes**: the end of a block. Nested regions are
//!   closures (`define`, `for_loop`, [`OpBuilder::region`]); the place is restored when
//!   they return. Blocks of a CFG are made up front (`b.block(&[..])`) so branches can name blocks
//!   that come later, and entered with [`Builder::at`].
//! - **Mistakes never panic** (unless you ask: [`Builder::strict`]). The call that finds one
//!   records a [`BuildError`] with the line of your code and returns a poison value;
//!   anything built from poison is skipped, so one mistake is one error. [`Builder::finish`]
//!   returns them all. Each call checks what it can know: operand types and counts, a call
//!   against its callee, a branch against its target, a yield against its op.
//! - **Names are made for you** (`%0`, `%1`, … per function, `bb0`, … per region) so the output
//!   parses back; give one with [`Builder::named`] to keep it readable.
//! - **Dialects are extension traits** on [`Builder`] ([`ArithOps`], [`CfOps`], …), all in the
//!   [`prelude`]; an op without a trait is [`Builder::op`], and a dialect of your own adds its
//!   own trait the same way.

use std::{panic::Location, sync::{Arc, OnceLock}};

use dark_lang_adt::map::{FastMap, FastSet};
use dark_lang_common::{
    index::Index,
    lexer::source_manager::SourceManager,
    value_store::{IdentifierId, StringLiteralId},
};
use dark_lang_diagnostics::consumer::{Consumer, StringConsumer};
use dark_lang_features::triple::TargetTriple;
use smallvec::{SmallVec, smallvec};

use crate::{
    lexer::lex::{TokenizedBuffer, lex},
    parser::ir::{
        attr::AttrValue,
        context::Context,
        dialect::{dialect::ParseContext, reg::{DialectId, DialectRegistry}, register_builtins},
        dumper::Writer,
        flags::OpFlags,
        ids::{AttrId, BlockId, OpId, RegionId, ValueId},
        loc::TokenSpanIndex,
        module::Module,
        op::{Block as IrBlock, Op as IrOp, Region, RegionKind, Successor, Use},
        symbols::{SymbolDef, SymbolUse},
        value::{Value as IrValue, ValueDef},
    },
};

mod attr;
mod defaults;
mod dialects;
mod error;
mod func;
mod loc;
mod op;
mod typedef;
mod types;

pub use defaults::DEFAULTABLE;
pub use attr::{Attr, IntValue};
pub use dialects::{
    Aff, AffMap, AffSet, AffineCx, AffineOps, AggregateOps, ArithOps, AsmArg, AsmBlock, AsmBody,
    AsmInst, AsmMemory, AsmOps, Bound, CaseBody, CfOps, GenOps, IntOrValue, MathOps, MemrefOps, ScfOps,
    TensorOps, arith::FloatPredicate, arith::Predicate as IntPredicate,
};
pub mod asm {
    //! Operand constructors for assembly bodies.
    pub use super::dialects::asm::{
        AsmArg, AsmBlock, AsmBody, AsmInst, AsmMemory, AsmOps, hash_imm, imm, label, reg,
    };
}
pub use crate::parser::ir::template::{Arg, Piece, Spec, Template, TemplateError};
pub use error::{BuildError, BuildErrors};
pub use func::{CalleeArg, FuncBuilder, FuncRef, FuncSig, GenericParam};
pub use loc::{Captures, Loc};
pub use op::OpBuilder;
pub use typedef::{TypeDef, TypeDefBuilder};
pub use types::{Dim, IntoDim, TyKind, Types, VecDim};

pub use crate::parser::ir::op::RegionKind as Kind;

/// Everything for writing builder code: the builder, the handles, the dialect traits.
pub mod prelude {
    pub use super::{
        Aff, AffMap, AffSet, AffineCx, AffineOps, AggregateOps, ArithOps, AsmArg, AsmBlock,
        AsmBody, AsmInst, AsmMemory, AsmOps, Attr, Block, Bound, BuildError, BuildErrors, Builder,
        CalleeArg, CaseBody, CfOps, Dim, FloatPredicate, FuncRef, GenOps, IntOrValue, IntPredicate,
        IntValue, Loc, MathOps, MemrefOps, Op, OpBuilder, ScfOps, TensorOps, Ty, TyKind, TypeDef,
        TypeDefBuilder, Types, Value, Values, VecDim,
    };
    pub use super::{Captures, Spec, Template};
}

/// A type. Cheap to copy; made by the builder (`b.i32()`, `b.tensor(..)`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Ty(pub(crate) crate::parser::ir::ids::TypeId);

impl Ty {
    pub(crate) const POISON: Ty = Ty(crate::parser::ir::ids::TypeId::POISON);

    /// A type already made in the builder's context (by a front end's own type mapping, say).
    pub fn from_ir(id: crate::parser::ir::ids::TypeId) -> Ty {
        Ty(id)
    }

    /// The type's id in the context.
    pub fn ir(self) -> crate::parser::ir::ids::TypeId {
        self.0
    }

    /// The type that stands in for a mistake.
    pub fn is_poison(self) -> bool {
        self.0.base() == crate::parser::ir::ids::TypeId::POISON
    }
}

/// An SSA value and its type. Cheap to copy.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Value {
    pub(crate) id: ValueId,
    pub(crate) ty: Ty,
}

impl Value {
    /// What a call that found a mistake returns. Uses of it are skipped.
    pub const POISON: Value = Value {
        id: ValueId::INVALID,
        ty: Ty::POISON,
    };

    pub fn ty(self) -> Ty {
        self.ty
    }

    pub fn is_poison(self) -> bool {
        !self.id.is_valid()
    }
}

/// A basic block of a region.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Block(pub(crate) BlockId);

/// An op that was built.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Op(pub(crate) OpId);

/// The values an op produced (usually zero or one).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Values(SmallVec<[Value; 2]>);

impl Values {
    pub fn new() -> Self {
        Self::default()
    }

    /// The only value; poison (and an error recorded by whoever asked) if there is not exactly one.
    #[track_caller]
    pub fn one(&self) -> Value {
        match self.0.as_slice() {
            [v] => *v,
            _ => Value::POISON,
        }
    }

    pub fn as_slice(&self) -> &[Value] {
        &self.0
    }

    pub fn into_vec(self) -> Vec<Value> {
        self.0.into_vec()
    }
}

impl std::ops::Deref for Values {
    type Target = [Value];

    fn deref(&self) -> &[Value] {
        &self.0
    }
}

impl IntoIterator for Values {
    type Item = Value;
    type IntoIter = smallvec::IntoIter<[Value; 2]>;

    fn into_iter(self) -> Self::IntoIter {
        self.0.into_iter()
    }
}

impl<'a> IntoIterator for &'a Values {
    type Item = &'a Value;
    type IntoIter = std::slice::Iter<'a, Value>;

    fn into_iter(self) -> Self::IntoIter {
        self.0.iter()
    }
}

impl FromIterator<Value> for Values {
    fn from_iter<I: IntoIterator<Item = Value>>(iter: I) -> Self {
        Values(iter.into_iter().collect())
    }
}

/// What a body closure may return: nothing, one value, or several. A closure that builds the
/// body of a function or of a region of `scf` returns what that region ends with.
pub trait IntoValues {
    fn into_values(self) -> Values;
}

impl IntoValues for () {
    fn into_values(self) -> Values {
        Values::new()
    }
}

impl IntoValues for Value {
    fn into_values(self) -> Values {
        Values(smallvec![self])
    }
}

impl IntoValues for Values {
    fn into_values(self) -> Values {
        self
    }
}

impl IntoValues for Vec<Value> {
    fn into_values(self) -> Values {
        Values(self.into_iter().collect())
    }
}

impl IntoValues for &[Value] {
    fn into_values(self) -> Values {
        Values(self.iter().copied().collect())
    }
}

impl<const N: usize> IntoValues for [Value; N] {
    fn into_values(self) -> Values {
        Values(self.into_iter().collect())
    }
}

/// Cached per-`Context` builder defaults: empty `<builder>` token buffer, built-in `DialectRegistry`, and pre-interned
/// numbered SSA / block label identifiers (`"0".."256"`, `"bb0".."64"`). Built once per `Context`.
#[derive(Default)]
struct BuilderDefaults {
    init: OnceLock<BuilderDefaultsData>,
}

struct BuilderDefaultsData {
    buf: Arc<TokenizedBuffer>,
    registry: Arc<DialectRegistry>,
    num_idents: Vec<IdentifierId>,
    bb_idents: Vec<IdentifierId>,
    op_meta: FastMap<String, (StringLiteralId, DialectId, OpFlags, crate::parser::ir::dialect::op_id::DialectOpId)>,
    attr_keys: FastMap<String, StringLiteralId>,
}

const HOT_DIL_OPS: &[&str] = &[
    "func.func",
    "func.call",
    "func.return",
    "func.constant",
    "arith.constant",
    "arith.addi",
    "arith.subi",
    "arith.muli",
    "arith.divsi",
    "arith.divui",
    "arith.remsi",
    "arith.remui",
    "arith.andi",
    "arith.ori",
    "arith.xori",
    "arith.shli",
    "arith.shrsi",
    "arith.shrui",
    "arith.cmpi",
    "arith.cmpf",
    "arith.extsi",
    "arith.extui",
    "arith.trunci",
    "arith.select",
    "llvm.alloca",
    "llvm.load",
    "llvm.store",
    "llvm.getelementptr",
    "llvm.mlir.constant",
    "llvm.mlir.undef",
    "llvm.mlir.addressof",
    "llvm.mlir.zero",
    "llvm.insertvalue",
    "llvm.extractvalue",
    "llvm.bitcast",
    "llvm.ptrtoint",
    "llvm.inttoptr",
    "llvm.call",
    "llvm.unreachable",
    "scf.if",
    "scf.while",
    "scf.condition",
    "scf.yield",
    "scf.execute_region",
    "cf.br",
    "cf.cond_br",
    "memref.load",
    "memref.store",
];

const HOT_ATTR_KEYS: &[&str] = &[
    "sym_name",
    "function_type",
    "sym_visibility",
    "value",
    "callee",
    "predicate",
    "linkage",
    "global_type",
    "constant",
    "inline",
    "pure",
    "noexit",
    "contextless",
    "arg_attrs",
    "res_attrs",
    "elem_type",
    "position",
    "alignment",
    "inbounds",
    "rawConstantIndices",
    "relocs",
    "cc",
    "symbol",
    "lib",
];

impl BuilderDefaults {
    fn get(&self, ctx: &Arc<Context>) -> &BuilderDefaultsData {
        self.init.get_or_init(|| {
            let store = ctx.value_store().clone();
            let source = Arc::new(SourceManager::from_string("<builder>", String::new()));
            let consumer: Arc<dyn Consumer> = StringConsumer::new();
            let buf = Arc::new(lex(
                store.clone(),
                source,
                consumer,
                dark_lang_diagnostics::code_registry(),
            ));
            let mut registry = DialectRegistry::default();
            register_builtins(&mut registry, ctx);
            let registry = Arc::new(registry);
            let ids = store.identifiers();
            let num_idents: Vec<IdentifierId> = (0..256u32)
                .map(|n| ids.intern(&n.to_string()))
                .collect();
            let bb_idents: Vec<IdentifierId> = (0..64u32)
                .map(|n| ids.intern(&format!("bb{n}")))
                .collect();
            let strings = store.string_literals();
            let tmp_mod = Module::new(buf.clone(), registry.clone(), TargetTriple::default());
            let mut op_meta = FastMap::with_capacity_and_hasher(HOT_DIL_OPS.len(), Default::default());
            for &name in HOT_DIL_OPS {
                let name_id = strings.intern(name);
                let dialect_id = registry.lookup(name, ParseContext::OpBody);
                let flags = tmp_mod
                    .resolve_dialect(ctx, dialect_id)
                    .map_or(OpFlags::empty(), |d| d.op_flags(name));
                let op_id = registry.lookup_op_id(dialect_id, name);
                op_meta.insert(name.to_owned(), (name_id, dialect_id, flags, op_id));
            }
            let mut attr_keys = FastMap::with_capacity_and_hasher(HOT_ATTR_KEYS.len(), Default::default());
            for &key in HOT_ATTR_KEYS {
                attr_keys.insert(key.to_owned(), strings.intern(key));
            }
            BuilderDefaultsData {
                buf,
                registry,
                num_idents,
                bb_idents,
                op_meta,
                attr_keys,
            }
        })
    }
}

/// The names used so far in one function (or in the module outside any): values must be unique
/// there for the printed form to parse back.
#[derive(Default)]
struct NameScope {
    used: FastSet<IdentifierId>,
    next: u32,
    /// True once an explicit hint of pure ASCII digits (e.g. `"0"`, `"42"`) was inserted into `used`, so numbered
    /// allocation must check `used` for collisions. False in the common case, making numbered SSA names O(1) with
    /// zero hash-table ops.
    digit_hints: bool,
}

#[derive(Default)]
struct BlockLabels {
    used: FastSet<IdentifierId>,
    next: u32,
    /// True once an explicit `bb<digits>` label was inserted into `used`.
    bb_hints: bool,
}

/// Builds a module. See the [module docs](self).
pub struct Builder {
    ctx: Arc<Context>,
    types: Types,
    module: Module,
    registry: Arc<DialectRegistry>,
    /// Pre-interned `"0"`, `"1"`, … identifiers (seeded from `BuilderDefaults`, grown lazily if a function exceeds 256 values).
    num_idents: Vec<IdentifierId>,
    /// Pre-interned `"bb0"`, `"bb1"`, … identifiers (seeded from `BuilderDefaults`, grown lazily if a region exceeds 64 blocks).
    bb_idents: Vec<IdentifierId>,
    /// Cached `(StringLiteralId, DialectId, OpFlags, DialectOpId)` per op name so `create_op` skips string interning and dialect registry lookup.
    op_meta: FastMap<String, (StringLiteralId, DialectId, OpFlags, crate::parser::ir::dialect::op_id::DialectOpId)>,
    /// Cached attribute key `StringLiteralId`s so repeated keys (`"value"`, `"predicate"`, `"callee"`, …) skip `SharedValueStores`.
    attr_keys: FastMap<String, StringLiteralId>,
    /// Where the next op goes: the end of this block, or before `before`.
    block: BlockId,
    before: Option<OpId>,
    scopes: Vec<NameScope>,
    errors: Vec<BuildError>,
    strict: bool,
    /// Used for the name of the next value made.
    pending_name: Option<String>,
    /// Given to every op made.
    cur_loc: crate::parser::ir::loc::LocId,
    /// The `type.def`s made, to apply.
    type_defs: FastMap<OpId, typedef::TypeDefInfo>,
    defs: Vec<SymbolDef>,
    uses: Vec<SymbolUse>,
    /// Region labels already used (`bb0`…), per region.
    labels: FastMap<RegionId, BlockLabels>,
    /// The `type.def`s whose body is being built, innermost last: their headers name the parameters a type uses there (a function's body is
    /// found from the block ops go into).
    generic_scope: Vec<OpId>,
}

impl Default for Builder {
    fn default() -> Self {
        Self::new()
    }
}

impl Builder {
    // MARK: Making a builder

    /// A builder for a new module, with the built-in dialects.
    pub fn new() -> Self {
        Self::with_context(Arc::new(Context::new()))
    }

    /// A builder whose types and attributes live in `ctx` (to share them with other modules, or
    /// to use dialects registered in it).
    pub fn with_context(ctx: Arc<Context>) -> Self {
        let defaults_ext = ctx.extension::<BuilderDefaults>();
        let defaults = defaults_ext.get(&ctx);
        let buf = defaults.buf.clone();
        let registry = defaults.registry.clone();
        let num_idents = defaults.num_idents.clone();
        let bb_idents = defaults.bb_idents.clone();
        let op_meta = defaults.op_meta.clone();
        let attr_keys = defaults.attr_keys.clone();
        let module = Module::new(buf, registry.clone(), TargetTriple::default());
        let block = module.module_block();
        Builder {
            types: Types {
                ctx: ctx.clone(),
                buf: module.buf.clone(),
            },
            ctx,
            module,
            registry,
            num_idents,
            bb_idents,
            op_meta,
            attr_keys,
            block,
            before: None,
            scopes: vec![NameScope::default()],
            errors: Vec::new(),
            strict: false,
            pending_name: None,
            cur_loc: crate::parser::ir::loc::LocId::INVALID,
            type_defs: FastMap::default(),
            defs: Vec::new(),
            uses: Vec::new(),
            labels: FastMap::default(),
            generic_scope: Vec::new(),
        }
    }

    /// Panic at the first mistake instead of collecting them: for tests, and for code where a
    /// mistake is a bug in the program.
    pub fn strict(&mut self, on: bool) -> &mut Self {
        self.strict = on;
        self
    }

    // MARK: Looking

    /// A handle for making and looking at types that does not borrow the builder.
    pub fn types(&self) -> Types {
        self.types.clone()
    }

    pub fn context(&self) -> &Arc<Context> {
        &self.ctx
    }

    /// The module as built so far (for inspecting; it may not be finished or valid).
    pub fn module(&self) -> &Module {
        &self.module
    }

    /// The errors found so far.
    pub fn errors(&self) -> &[BuildError] {
        &self.errors
    }

    pub(crate) fn ir_value(&self, v: Value) -> Option<&IrValue> {
        v.id.is_valid().then(|| self.module.value(v.id))
    }

    /// The name a value prints with (without the `%`).
    pub fn value_name(&self, v: Value) -> Option<&'static str> {
        let value = self.ir_value(v)?;
        value
            .name
            .is_valid()
            .then(|| self.module.get_ident(value.name))
    }

    /// The text of a type, as the printer writes it.
    pub fn type_string(&self, ty: Ty) -> String {
        let mut out = String::new();
        let _ = Writer::new(&mut out).write_type(&self.ctx, &self.module, ty.0);
        out
    }

    // MARK: Errors

    /// Records a mistake.
    pub(crate) fn fail(
        &mut self,
        op: Option<&str>,
        message: impl Into<String>,
        at: &'static Location<'static>,
    ) {
        let message = message.into();
        if self.strict {
            match op {
                Some(op) => panic!("{}:{}: `{op}`: {message}", at.file(), at.line()),
                None => panic!("{}:{}: {message}", at.file(), at.line()),
            }
        }
        self.errors.push(BuildError {
            message,
            op: op.map(str::to_owned),
            at,
        });
    }

    /// Records a mistake of your own, from code that builds on this (it shows up in
    /// [`finish`](Self::finish) with the others).
    #[track_caller]
    pub fn error(&mut self, message: impl Into<String>) {
        self.fail(None, message, Location::caller());
    }

    // MARK: Where ops go

    /// The block the next op goes in.
    pub fn current_block(&self) -> Block {
        Block(self.block)
    }

    /// Builds from the end of `block` on.
    pub fn at(&mut self, block: Block) -> &mut Self {
        self.block = block.0;
        self.before = None;
        self
    }

    /// Builds from just before `op`.
    pub fn before(&mut self, op: Op) -> &mut Self {
        self.block = self.module.op(op.0).parent;
        self.before = Some(op.0);
        self
    }

    /// Builds from just after `op`.
    pub fn after(&mut self, op: Op) -> &mut Self {
        self.block = self.module.op(op.0).parent;
        self.before = {
            let next = self.module.op(op.0).next;
            next.is_valid().then_some(next)
        };
        self
    }

    /// Runs `body` building in `block`, and goes back to where it was.
    pub fn in_block<R>(&mut self, block: Block, body: impl FnOnce(&mut Builder) -> R) -> R {
        let saved = (self.block, self.before);
        (self.block, self.before) = (block.0, None);
        let out = body(self);
        (self.block, self.before) = saved;
        out
    }

    /// Runs `body` inserting at the very start of `block` (before its first op), then restores the cursor.
    /// Useful for hoisting temporary `llvm.alloca`s to a function's entry block from inside loops or branches.
    pub fn in_block_start<R>(&mut self, block: Block, body: impl FnOnce(&mut Builder) -> R) -> R {
        let saved = (self.block, self.before);
        let head = self.module.block_head(block.0);
        (self.block, self.before) = (block.0, head.is_valid().then_some(head));
        let out = body(self);
        (self.block, self.before) = saved;
        out
    }

    /// Runs `body` inserting immediately before the last op currently in `block`, then restores the cursor.
    /// Useful for hoisting loop-invariant bounds right before an enclosing `affine.for` while building its body.
    pub fn in_before_tail<R>(&mut self, block: Block, body: impl FnOnce(&mut Builder) -> R) -> R {
        let saved = (self.block, self.before);
        let tail = self.module.block_tail(block.0);
        (self.block, self.before) = (block.0, tail.is_valid().then_some(tail));
        let out = body(self);
        (self.block, self.before) = saved;
        out
    }

    /// Whether the current block already ends in a terminator.
    pub fn is_terminated(&self) -> bool {
        self.block_terminated(self.block)
    }

    pub(crate) fn block_terminated(&self, block: BlockId) -> bool {
        let tail = self.module.block_tail(block);
        tail.is_valid() && self.module.op(tail).flags.contains(OpFlags::TERMINATOR)
    }

    // MARK: Names

    /// Names the next value made: `b.named("sum").addi(x, y)` makes `%sum`. A name already
    /// taken in the function gets a number after it.
    pub fn named(&mut self, name: impl Into<String>) -> &mut Self {
        self.pending_name = Some(name.into());
        self
    }

    /// Renames a value (before it is used in a way that printed anything; names are only read
    /// when the module is printed).
    pub fn rename(&mut self, v: Value, name: &str) {
        if v.is_poison() {
            return;
        }
        let ident = self.unique_name(Some(name));
        self.module.value_mut(v.id).name = ident;
    }

    #[inline]
    fn num_ident(&mut self, n: u32) -> IdentifierId {
        let idx = n as usize;
        if idx < self.num_idents.len() {
            return self.num_idents[idx];
        }
        while self.num_idents.len() <= idx {
            let next = self.num_idents.len() as u32;
            let mut buf = [0u8; 16];
            let s = format_u32(next, &mut buf);
            self.num_idents.push(self.module.intern_ident(s));
        }
        self.num_idents[idx]
    }

    #[inline]
    fn bb_ident(&mut self, n: u32) -> IdentifierId {
        let idx = n as usize;
        if idx < self.bb_idents.len() {
            return self.bb_idents[idx];
        }
        while self.bb_idents.len() <= idx {
            let next = self.bb_idents.len() as u32;
            let mut buf = [0u8; 18];
            buf[0] = b'b';
            buf[1] = b'b';
            let digits = format_u32(next, &mut buf[2..]).len();
            let s = std::str::from_utf8(&buf[..2 + digits]).expect("ascii");
            self.bb_idents.push(self.module.intern_ident(s));
        }
        self.bb_idents[idx]
    }

    /// A name no value in the function has, from `hint` or numbered.
    pub(crate) fn unique_name(&mut self, hint: Option<&str>) -> IdentifierId {
        if let Some(hint) = hint {
            let parsed_num = if !hint.is_empty() && hint.bytes().all(|b| b.is_ascii_digit()) {
                hint.parse::<u32>().ok()
            } else {
                None
            };
            let first = self.module.intern_ident(hint);
            let scope = self.scopes.last_mut().expect("there is always a scope");
            let taken_by_counter = parsed_num.is_some_and(|n| n < scope.next);
            if parsed_num.is_some() {
                scope.digit_hints = true;
            }
            if !taken_by_counter && scope.used.insert(first) {
                return first;
            }
            for n in 1u32.. {
                let id = self.module.intern_ident(&format!("{hint}_{n}"));
                if scope.used.insert(id) {
                    return id;
                }
            }
        }
        let digit_hints = self.scopes.last().expect("there is always a scope").digit_hints;
        if !digit_hints {
            let scope = self.scopes.last_mut().expect("there is always a scope");
            let n = scope.next;
            scope.next += 1;
            return self.num_ident(n);
        }
        loop {
            let n = {
                let scope = self.scopes.last_mut().expect("there is always a scope");
                let n = scope.next;
                scope.next += 1;
                n
            };
            let id = self.num_ident(n);
            let scope = self.scopes.last_mut().expect("there is always a scope");
            if scope.used.insert(id) {
                return id;
            }
        }
    }

    // MARK: Values, blocks, regions

    /// A new value, named from the pending name or numbered.
    #[inline]
    pub(crate) fn new_value(&mut self, ty: Ty, def: ValueDef) -> Value {
        let hint = self.pending_name.take();
        self.new_value_named(ty, def, hint.as_deref())
    }

    /// A new value with an optional borrowed name hint (avoids `String` allocation for block args / function params).
    pub(crate) fn new_value_named(&mut self, ty: Ty, def: ValueDef, hint: Option<&str>) -> Value {
        let name = self.unique_name(hint);
        let id = self.module.add_value(IrValue {
            ty: ty.0,
            ty_span: TokenSpanIndex::INVALID,
            def,
            name,
            name_span: TokenSpanIndex::INVALID,
            loc: self.cur_loc,
        });
        Value { id, ty }
    }

    /// A new region of `kind` on `parent`, with no blocks.
    pub(crate) fn new_region(&mut self, parent: OpId, kind: RegionKind) -> RegionId {
        let region = self.module.add_region(Region {
            blocks: smallvec![],
            kind,
            parent,
            params: vec![],
            ret_span: crate::parser::ir::loc::TokenSpanIndex::INVALID,
        });
        self.module.op_mut(parent).regions.push(region);
        region
    }

    /// A new block at the end of `region`, labelled `label` or `bb<n>`, with arguments of the
    /// given types (named as values are).
    pub(crate) fn new_block(
        &mut self,
        region: RegionId,
        label: Option<&str>,
        args: &[(Option<&str>, Ty)],
    ) -> Block {
        let label_id = match label {
            Some(l) => {
                let bb_num = l
                    .strip_prefix("bb")
                    .filter(|rest| !rest.is_empty() && rest.bytes().all(|b| b.is_ascii_digit()))
                    .and_then(|rest| rest.parse::<u32>().ok());
                let first = self.module.intern_ident(l);
                let used = self.labels.entry(region).or_default();
                let taken_by_counter = bb_num.is_some_and(|n| n < used.next);
                if bb_num.is_some() {
                    used.bb_hints = true;
                }
                if !taken_by_counter && used.used.insert(first) {
                    first
                } else {
                    let mut n = 1u32;
                    loop {
                        let cand = self.module.intern_ident(&format!("{l}_{n}"));
                        if used.used.insert(cand) {
                            break cand;
                        }
                        n += 1;
                    }
                }
            }
            None => {
                let bb_hints = self.labels.get(&region).is_some_and(|b| b.bb_hints);
                if !bb_hints {
                    let used = self.labels.entry(region).or_default();
                    let n = used.next;
                    used.next += 1;
                    self.bb_ident(n)
                } else {
                    loop {
                        let n = {
                            let used = self.labels.entry(region).or_default();
                            let n = used.next;
                            used.next += 1;
                            n
                        };
                        let cand = self.bb_ident(n);
                        let used = self.labels.entry(region).or_default();
                        if used.used.insert(cand) {
                            break cand;
                        }
                    }
                }
            }
        };
        let id = self.module.add_block(IrBlock {
            label: label_id,
            label_span: TokenSpanIndex::INVALID,
            args: smallvec![],
            head: OpId::INVALID,
            tail: OpId::INVALID,
            preds: vec![],
            attrs: AttrId::INVALID,
            parent: region,
        });
        self.module.region_mut(region).blocks.push(id);
        for (i, (name, ty)) in args.iter().enumerate() {
            let v = self.new_value_named(
                *ty,
                ValueDef::BlockArg {
                    block: id,
                    index: i as u32,
                },
                *name,
            );
            self.module.block_mut(id).args.push(v.id);
        }
        Block(id)
    }

    /// A new block, after the others, in the region being built, whose arguments have the given
    /// types. Make blocks before the branches that name them; build in one with [`at`](Self::at).
    #[track_caller]
    pub fn block(&mut self, arg_types: &[Ty]) -> Block {
        let args: SmallVec<[(Option<&str>, Ty); 4]> = arg_types.iter().map(|&t| (None, t)).collect();
        self.block_with(None, &args)
    }

    /// Like [`block`](Self::block), with a label and names for the arguments.
    #[track_caller]
    pub fn block_named(&mut self, label: &str, args: &[(&str, Ty)]) -> Block {
        let args: SmallVec<[(Option<&str>, Ty); 4]> = args.iter().map(|&(n, t)| (Some(n), t)).collect();
        self.block_with(Some(label), &args)
    }

    #[track_caller]
    fn block_with(&mut self, label: Option<&str>, args: &[(Option<&str>, Ty)]) -> Block {
        let at = Location::caller();
        let region = self.module.block(self.block).parent;
        if self.module.region(region).kind == RegionKind::Graph {
            self.fail(
                None,
                "a block cannot be added to a graph region (the module's own ops have no blocks)",
                at,
            );
            return Block(self.block);
        }
        self.new_block(region, label, args)
    }

    /// The arguments of a block.
    pub fn block_args(&self, block: Block) -> Values {
        self.module
            .block(block.0)
            .args
            .iter()
            .map(|&id| Value {
                id,
                ty: Ty(self.module.value(id).ty),
            })
            .collect()
    }

    /// The `i`th argument of a block.
    #[track_caller]
    pub fn block_arg(&mut self, block: Block, i: usize) -> Value {
        match self.block_args(block).get(i) {
            Some(&v) => v,
            None => {
                self.fail(
                    None,
                    format!("the block has no argument {i}"),
                    Location::caller(),
                );
                Value::POISON
            }
        }
    }

    // MARK: Attributes

    /// Interns an attribute key string with a builder-local cache.
    #[inline]
    pub(crate) fn attr_key_id(&mut self, key: &str) -> StringLiteralId {
        if let Some(&id) = self.attr_keys.get(key) {
            return id;
        }
        let id = self.module.intern_string(key);
        self.attr_keys.insert(key.to_owned(), id);
        id
    }

    /// Sets multiple attributes on `op` in a single `AttrValue::Dict` intern (avoiding per-attribute `Vec` clones and
    /// `Context` lock hits).
    pub(crate) fn set_attrs_batch(&mut self, op: OpId, pairs: &[(StringLiteralId, AttrId)]) {
        if pairs.is_empty() {
            return;
        }
        let current = self.module.op(op).attrs;
        let mut items = match self.ctx.get_attr(current) {
            Some(AttrValue::Dict(items, _)) => {
                let mut v = Vec::with_capacity(items.len() + pairs.len());
                v.extend_from_slice(items);
                v
            }
            _ => Vec::with_capacity(pairs.len()),
        };
        for &(key, value) in pairs {
            match items.iter_mut().find(|(k, _)| *k == key) {
                Some(slot) => slot.1 = value,
                None => items.push((key, value)),
            }
        }
        let dict = self
            .ctx
            .intern_attr(AttrValue::Dict(items, TokenSpanIndex::INVALID));
        self.module.op_mut(op).attrs = dict;
    }

    /// Sets attribute `key` of an op (replacing one with the same key).
    pub(crate) fn set_attr_id(&mut self, op: OpId, key: &str, value: AttrId) {
        let key = self.attr_key_id(key);
        self.set_attrs_batch(op, &[(key, value)]);
    }

    /// Sets an attribute on an op that was built.
    #[track_caller]
    pub fn set_attr(&mut self, op: Op, key: &str, value: Attr) {
        let id = self.attr_id(&value, Location::caller());
        self.set_attr_id(op.0, key, id);
    }

    // MARK: Ops

    /// Starts an op by name, for ops the dialect traits do not cover (or a dialect of your own).
    ///
    /// ```
    /// # use dark_lang_dil::builder::prelude::*;
    /// let mut b = Builder::new();
    /// let i32 = b.i32();
    /// let v = b.op("test.make").result(i32).attr("tag", Attr::str("x")).build().one();
    /// ```
    #[track_caller]
    pub fn op(&mut self, name: &str) -> OpBuilder<'_> {
        OpBuilder::start(self, name, Location::caller())
    }

    /// An IR section of a front end's file (an `#ir` snippet), converted where the builder is: an `scf.execute_region` with
    /// results of `results`, whose region is the section's. The section names `values` (`%a` is the identifier `a`),
    /// `types` (`: T`) and `attrs` (`#a`) as given. Returns the results, or none when the section had errors (reported to `consumer`, at the
    /// front end's tokens).
    #[track_caller]
    pub fn ir_section(
        &mut self,
        section: crate::parser::convert::Section<'_>,
        values: &[(IdentifierId, Value)],
        types: &[(&str, Ty)],
        attrs: &[(&str, Attr)],
        results: &[Ty],
        consumer: &Arc<dyn Consumer>,
        codes: Arc<dark_lang_diagnostics::code_registry::DiagnosticCodeRegistry>,
    ) -> Option<Values> {
        let op = self.create_op("scf.execute_region", Location::caller());
        let mut out = Values::new();
        for &ty in results {
            let v = self.new_value(ty, ValueDef::OpResult { op });
            self.module.op_mut(op).results.push((v.id, crate::parser::ir::loc::TokenSpanIndex::INVALID));
            out.0.push(v);
        }
        // the converter works on a module it owns: this one, lent for the section
        let placeholder = Module::new(self.module.buf.clone(), self.registry.clone(), TargetTriple::default());
        let module = std::mem::replace(&mut self.module, placeholder);
        let values: Vec<(IdentifierId, ValueId)> = values.iter().map(|&(n, v)| (n, v.id)).collect();
        let types: Vec<(&str, crate::parser::ir::ids::TypeId)> = types.iter().map(|&(n, t)| (n, t.0)).collect();
        // (an attribute is made in the context, so the lent module need not be back)
        let attrs: Vec<(&str, crate::parser::ir::ids::AttrId)> =
            attrs.iter().map(|(n, a)| (*n, self.attr_id(a, Location::caller()))).collect();
        let given = crate::parser::convert::Given { values: &values, types: &types, attrs: &attrs };
        let (module, region, failed) =
            crate::parser::convert::convert_region_into(&self.ctx, module, op, section, given, consumer, codes);
        self.module = module;
        if !failed && results.is_empty()
            && let Some(r) = region
        {
            let blocks: SmallVec<[BlockId; 2]> = self.module.region(r).blocks.iter().copied().collect();
            for blk in blocks {
                if !self.block_terminated(blk) {
                    self.in_block(Block(blk), |b| {
                        b.create_op("scf.yield", Location::caller());
                    });
                }
            }
        }
        (!failed).then_some(out)
    }

    /// Attaches an attribute `(key, value)` to the most recently appended op in the current block.
    #[track_caller]
    pub fn set_last_op_attr(&mut self, key: &str, value: Attr) {
        let op = self.module.block(self.block).tail;
        if op.is_valid() {
            let k = self.attr_key_id(key);
            let a = self.attr_id(&value, Location::caller());
            self.set_attrs_batch(op, &[(k, a)]);
        }
    }

    /// Makes the (empty) op node in the current block and returns it.
    pub(crate) fn create_op(&mut self, name: &str, at: &'static Location<'static>) -> OpId {
        let (name_id, dialect_id, flags, op_id) = if let Some(&cached) = self.op_meta.get(name) {
            cached
        } else {
            let name_id = self.module.intern_string(name);
            let dialect_id = self.registry.lookup(name, ParseContext::OpBody);
            let flags = self
                .module
                .resolve_dialect(&self.ctx, dialect_id)
                .map_or(OpFlags::empty(), |d| d.op_flags(name));
            let op_id = self.registry.lookup_op_id(dialect_id, name);
            let entry = (name_id, dialect_id, flags, op_id);
            self.op_meta.insert(name.to_owned(), entry);
            entry
        };
        let mut op = IrOp::new(name_id);
        op.op_id = op_id;
        op.dialect = dialect_id;
        op.flags |= flags;
        op.loc = self.cur_loc;
        let id = self.module.add_op(op);
        if self.block_terminated(self.block) && self.before.is_none() {
            self.fail(
                Some(name),
                "the block already ends in a terminator; build in another block (`b.at(block)`) or before it",
                at,
            );
        }
        match self.before {
            Some(anchor) => self.module.insert_op_before(anchor, id),
            None => self.module.append_op(self.block, id),
        }
        id
    }

    pub(crate) fn successor(&mut self, block: Block, args: &[Value]) -> Successor {
        Successor {
            block: block.0,
            args: args
                .iter()
                .map(|v| Use {
                    value: v.id,
                    span: TokenSpanIndex::INVALID,
                })
                .collect(),
            span: TokenSpanIndex::INVALID,
        }
    }

    // MARK: Symbols

    pub(crate) fn define_symbol(&mut self, op: OpId, name: &str) {
        let ident = self.module.intern_ident(name);
        let block = self.module.op(op).parent;
        let o = self.module.op_mut(op);
        o.sym_name = ident;
        o.flags |= OpFlags::SYMBOL;
        self.defs.push(SymbolDef {
            block,
            name: ident,
            op,
            at: dark_lang_common::lexer::token_buffer::TokenIndex::new(0),
        });
        let text = self.module.intern_string(name);
        let attr = self
            .ctx
            .intern_attr(AttrValue::Str(text, TokenSpanIndex::INVALID));
        self.set_attr_id(op, "sym_name", attr);
    }

    /// Saves the current builder `uses` and `errors` lengths before defining a function so a
    /// mid-body pause (e.g. waiting on an unreached frontend stage) can remove just that function
    /// without discarding previously lowered functions.
    pub fn func_checkpoint(&self) -> (usize, usize) {
        (self.uses.len(), self.errors.len())
    }

    /// Removes the given defined functions and rolls back `uses`/`errors` to `checkpoint`.
    pub fn rollback_funcs(&mut self, funcs: &[FuncRef], checkpoint: (usize, usize)) {
        for fref in funcs {
            self.module.remove_op(fref.op);
            self.defs.retain(|d| d.op != fref.op);
        }
        self.uses.truncate(checkpoint.0);
        self.errors.truncate(checkpoint.1);
    }

    pub(crate) fn use_symbol(&mut self, from: BlockId, path: &[IdentifierId]) {
        self.uses.push(SymbolUse {
            block: from,
            op: OpId::INVALID,
            path: path.iter().copied().collect(),
            at: dark_lang_common::lexer::token_buffer::TokenIndex::new(0),
            ends: Default::default(),
        });
    }

    /// A `builtin.module` nested in the current block, with a symbol name, built by `body`.
    /// Symbols inside are looked up in it first; to call into it, use the path
    /// ([`FuncRef`]s made inside carry it).
    #[track_caller]
    pub fn module_op<R>(&mut self, name: &str, body: impl FnOnce(&mut Builder) -> R) -> (Op, R) {
        let at = Location::caller();
        let op = self.create_op("builtin.module", at);
        self.define_symbol(op, name);
        let region = self.new_region(op, RegionKind::Graph);
        let block = self.new_block(region, Some("<module>"), &[]);
        self.scopes.push(NameScope::default());
        let out = self.in_block(block, body);
        self.scopes.pop();
        (Op(op), out)
    }

    // MARK: Finishing

    /// Ends the build: returns the module, or every mistake the calls found.
    ///
    /// What the calls could not know is not checked here (a block with no terminator, a value
    /// used where it is not defined, a call that names no function); that is for the checking
    /// passes, which read built IR as they read parsed IR.
    pub fn finish(mut self) -> Result<Built, BuildErrors> {
        self.link_symbols();
        if !self.errors.is_empty() {
            return Err(BuildErrors(self.errors));
        }
        Ok(Built {
            ctx: self.ctx,
            module: self.module,
        })
    }

    /// Like [`finish`](Self::finish) but keeps the module even with errors, for looking at what
    /// was built when something is wrong.
    pub fn finish_lenient(mut self) -> (Built, Vec<BuildError>) {
        self.link_symbols();
        (
            Built {
                ctx: self.ctx,
                module: self.module,
            },
            self.errors,
        )
    }

    /// Fills in the module's symbol tables, as the converter does when it is done, so a symbol
    /// is looked up the same way in built and parsed IR. Duplicates and unresolved references
    /// are left for the checking passes to report.
    fn link_symbols(&mut self) {
        use crate::parser::ir::symbols::SymbolTables;
        // ops that were not built (a mistake in them) took their definitions with them
        let defs: Vec<_> = std::mem::take(&mut self.defs)
            .into_iter()
            .filter(|d| {
                self.module.ops.get(d.op).is_some() && self.module.blocks.get(d.block).is_some()
            })
            .collect();
        let uses: Vec<_> = std::mem::take(&mut self.uses)
            .into_iter()
            .filter(|u| self.module.blocks.get(u.block).is_some())
            .collect();
        let (mut tables, _) = SymbolTables::build(&self.module, &defs, false);
        tables.resolve_all(&self.module, uses, false);
        self.module.symbols = tables;
    }
}

/// Formats `n` into ASCII decimal digits in `buf` without heap allocation.
#[inline]
fn format_u32(mut n: u32, buf: &mut [u8]) -> &str {
    let mut i = buf.len();
    loop {
        i -= 1;
        buf[i] = b'0' + (n % 10) as u8;
        n /= 10;
        if n == 0 {
            break;
        }
    }
    let len = buf.len() - i;
    buf.copy_within(i.., 0);
    std::str::from_utf8(&buf[..len]).expect("ascii")
}

/// A finished module and the context its types and attributes live in.
#[derive(Clone)]
pub struct Built {
    pub ctx: Arc<Context>,
    pub module: Module,
}

impl Built {
    /// The module as source text, which parses back to this module.
    pub fn text(&self) -> String {
        let mut out = String::new();
        Writer::new(&mut out)
            .write_module(&self.ctx, &self.module)
            .expect("writing to a String cannot fail");
        out
    }
}

impl std::fmt::Display for Built {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.text())
    }
}

impl std::fmt::Debug for Built {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Built")
            .field("ops", &self.module.ops.len())
            .finish()
    }
}

impl std::ops::Deref for Builder {
    type Target = Types;

    fn deref(&self) -> &Types {
        &self.types
    }
}
