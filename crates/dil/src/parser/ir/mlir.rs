//! What a dialect says about the attributes MLIR wants on one of its ops.
//!
//! The IR names the attributes of MLIR's ops as MLIR does, so most pass through as they are. Where MLIR wants something else than we store (the
//! integer of a comparison's predicate, the segment sizes of an op with several variadic operand groups, the maps of a loop), the dialect that
//! owns the op says it, in these terms. They describe MLIR's attributes without naming MLIR's API, so a dialect's choices can be tested here and
//! the `dark-lang-mlir` crate only converts them one to one.

use super::{
    attr::AttrValue,
    ids::{TypeId, ValueId},
};
use crate::parser::dialects::affine::AffineMapId;

#[derive(Debug, Clone, PartialEq)]
pub enum MlirAttr {
    /// An attribute of the IR, converted as it is (an untyped integer is an `i64`).
    Ir(AttrValue),
    /// An integer of the given type (`None`: `i64`).
    Int(i64, Option<TypeId>),
    /// A boolean attribute (`true` / `false`).
    Bool(bool),
    Str(String),
    /// `#arith.fastmath<...>`, from the flag names separated by commas.
    FastMath(String),
    /// `#arith.overflow<...>`, from flag names separated by commas (`nsw`, `nuw`, `none`).
    OverflowFlags(String),
    Type(TypeId),
    Unit,
    Array(Vec<MlirAttr>),
    /// `array<i32: ...>`
    DenseI32(Vec<i32>),
    /// `array<i64: ...>`
    DenseI64(Vec<i64>),
    /// `dense<[…]> : tensor<Nxiw>`: integers of the given type, as the case values of a switch are.
    DenseInts(Vec<i64>, TypeId),
    /// The affine map that is a permutation of its inputs (`(d0, d1) -> (d1, d0)` is `[1, 0]`).
    Permutation(Vec<u32>),
    /// An affine map, as an attribute.
    AffineMap(AffineMapId),
    /// A reference to a symbol (`@name`).
    Symbol(String),
    /// A `vector.reduction` / `vector.contract` combining kind (`#vector.kind<add>`), by name.
    VectorKind(String),
    /// A `vector.contract` iterator type (`#vector.iterator_type<parallel>`), by name.
    IteratorType(String),
    /// The minor identity affine map from `dims` dimensions to the last `results` of them.
    MinorIdentity {
        dims: u32,
        results: u32,
    },
    /// The `llvm` dialect's `external` linkage: the symbol is defined elsewhere (the shared runtime).
    ExternalLinkage,
    /// The `llvm` dialect's `available_externally` linkage: the symbol is defined elsewhere (the shared runtime), and what it holds is told here so that LLVM can read
    /// it (fold a load from a constant, call the function a table names directly) without emitting a second copy.
    AvailableExternallyLinkage,
}

impl MlirAttr {
    /// The text of a string or identifier attribute of the IR.
    pub fn as_str(&self, module: &super::module::Module) -> Option<&'static str> {
        match self {
            MlirAttr::Ir(AttrValue::Str(s, _)) => Some(module.get_string(*s)),
            MlirAttr::Ir(AttrValue::Id(i, _)) => Some(module.get_ident(*i)),
            _ => None,
        }
    }

    /// Interprets a unit or boolean attribute as `Some(bool)` (`Unit` counts as `true`).
    pub fn as_flag_bool(&self) -> Option<bool> {
        match self {
            MlirAttr::Unit | MlirAttr::Ir(AttrValue::Unit(_)) => Some(true),
            MlirAttr::Bool(b) | MlirAttr::Ir(AttrValue::Bool(b, _)) => Some(*b),
            _ => None,
        }
    }

    /// The integer of an integer attribute of the IR, typed or not.
    pub fn as_int(
        &self,
        ctx: &super::context::Context,
        module: &super::module::Module,
    ) -> Option<i64> {
        fn of(
            ctx: &super::context::Context,
            module: &super::module::Module,
            value: &AttrValue,
        ) -> Option<i64> {
            match value {
                AttrValue::Int(id, _) => module.get_int(*id).and_then(|n| i64::try_from(n).ok()),
                AttrValue::Typed { value, .. } => {
                    ctx.get_attr(*value).and_then(|v| of(ctx, module, v))
                }
                _ => None,
            }
        }
        match self {
            MlirAttr::Ir(v) => of(ctx, module, v),
            MlirAttr::Int(n, _) => Some(*n),
            _ => None,
        }
    }

    /// The integers of a list attribute of the IR.
    pub fn as_ints(
        &self,
        ctx: &super::context::Context,
        module: &super::module::Module,
    ) -> Option<Vec<i64>> {
        match self {
            MlirAttr::Ir(AttrValue::List(items, _)) => items
                .iter()
                .map(|i| MlirAttr::Ir(i.clone()).as_int(ctx, module))
                .collect(),
            _ => None,
        }
    }
}

/// The attributes of an op, in order, by name: what the dialect edits.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct MlirAttrs {
    entries: Vec<(String, MlirAttr)>,
}

impl MlirAttrs {
    pub fn new(entries: Vec<(String, MlirAttr)>) -> Self {
        Self { entries }
    }

    pub fn get(&self, name: &str) -> Option<&MlirAttr> {
        self.entries.iter().find(|(n, _)| n == name).map(|(_, v)| v)
    }

    /// Removes the attribute and returns it.
    pub fn take(&mut self, name: &str) -> Option<MlirAttr> {
        self.entries
            .iter()
            .position(|(n, _)| n == name)
            .map(|i| self.entries.remove(i).1)
    }

    /// Sets the attribute, replacing one of that name.
    pub fn set(&mut self, name: &str, value: MlirAttr) {
        match self.entries.iter_mut().find(|(n, _)| n == name) {
            Some(entry) => entry.1 = value,
            None => self.entries.push((name.to_owned(), value)),
        }
    }

    pub fn iter(&self) -> impl Iterator<Item = &(String, MlirAttr)> {
        self.entries.iter()
    }

    pub fn into_vec(self) -> Vec<(String, MlirAttr)> {
        self.entries
    }
}

/// A value an emitted op takes: one of the IR (an operand of the op being converted, or any value before it), or a result of an op the
/// conversion emitted earlier.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MlirValue {
    Ir(ValueId),
    /// Result `result` of the `op`-th op emitted.
    Emitted {
        op: usize,
        result: usize,
    },
}

/// An op that MLIR gets in place of an op of the IR: its name, operands, result types (IR types: the bridge writes them as MLIR's), and the
/// attributes exactly as MLIR wants them.
#[derive(Debug, Clone, PartialEq)]
pub struct MlirOp {
    pub name: &'static str,
    pub operands: Vec<MlirValue>,
    pub results: Vec<TypeId>,
    pub attrs: Vec<(String, MlirAttr)>,
    /// Regions the op has and leaves empty (a declaration).
    pub empty_regions: usize,
    /// Regions the op has that hold ops (one block each, without arguments): the initializer of a global. The ops use each other's results by their place in
    /// the list (`MlirValue::Emitted`), not the values of the IR.
    pub regions: Vec<Vec<MlirOp>>,
    /// When `true`, insert this op at the top of the enclosing function's entry block (e.g. static `llvm.alloca` for cold `cf.panic` blocks so LLVM treats it as static and allows inlining).
    pub in_entry: bool,
}

/// What a dialect converts one of its ops into (`IrDialect::mlir_convert`): ops for MLIR, and the values that stand for the results of the
/// op. Nothing in the IR is changed; the bridge reads this and builds the ops.
#[derive(Debug, Default, Clone, PartialEq)]
pub struct MlirEmit {
    pub ops: Vec<MlirOp>,
    /// The values the results of the converted op are, in order.
    pub results: Vec<MlirValue>,
    /// Things worth telling the author that do not stop the conversion.
    pub warnings: Vec<String>,
    /// The helpers (`vm::emu`) the emitted ops call, by name: the module needs them declared.
    pub helpers: Vec<String>,
    /// Data the converted op defines, which the shared runtime holds (the emitted ops only refer to it by symbol).
    pub data: Vec<MlirData>,
    /// What the whole module says about its globals, shared by the conversion of every op of one module.
    pub named: NamedGlobals,
}

/// The globals a module names somewhere (takes the address of, or puts in another's table), found once when first asked.
/// One is for one module that is not changed while it is converted.
pub type NamedGlobals = std::sync::Arc<std::sync::OnceLock<ahash::AHashSet<String>>>;

/// A block of static data an op defines.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MlirData {
    pub name: String,
    pub bytes: Vec<u8>,
    pub align: usize,
    pub constant: bool,
    pub thread_local: bool,
    /// Addresses the data holds, written when the functions and the other data they name exist: `(offset, symbol, addend)`.
    pub relocs: Vec<(usize, String, i64)>,
}

impl MlirEmit {
    /// Emits an op; returns its results as values to use in later ones.
    pub fn op(
        &mut self,
        name: &'static str,
        operands: &[MlirValue],
        results: &[TypeId],
        attrs: Vec<(&str, MlirAttr)>,
    ) -> Vec<MlirValue> {
        let index = self.ops.len();
        self.ops.push(MlirOp {
            name,
            operands: operands.to_vec(),
            results: results.to_vec(),
            attrs: attrs.into_iter().map(|(n, a)| (n.to_owned(), a)).collect(),
            empty_regions: 0,
            regions: Vec::new(),
            in_entry: false,
        });
        (0..results.len())
            .map(|result| MlirValue::Emitted { op: index, result })
            .collect()
    }

    /// Emits an op at the top of the enclosing function's entry block (falls back to the current block when outside a function).
    pub fn entry_op(
        &mut self,
        name: &'static str,
        operands: &[MlirValue],
        results: &[TypeId],
        attrs: Vec<(&str, MlirAttr)>,
    ) -> Vec<MlirValue> {
        let made = self.op(name, operands, results, attrs);
        if let Some(last) = self.ops.last_mut() {
            last.in_entry = true;
        }
        made
    }

    /// [`Self::op`] for an op that has `regions` regions and leaves them empty (a declaration of a symbol).
    pub fn declare(
        &mut self,
        name: &'static str,
        results: &[TypeId],
        attrs: Vec<(&str, MlirAttr)>,
        regions: usize,
    ) -> Vec<MlirValue> {
        let made = self.op(name, &[], results, attrs);
        if let Some(last) = self.ops.last_mut() {
            last.empty_regions = regions;
        }
        made
    }

    /// [`Self::op`] for an op with no operands and no results that holds `body` in a region of one block (the initializer of a global).
    pub fn declare_with_body(&mut self, name: &'static str, attrs: Vec<(&str, MlirAttr)>, body: Vec<MlirOp>) {
        self.op(name, &[], &[], attrs);
        if let Some(last) = self.ops.last_mut() {
            last.regions = vec![body];
        }
    }

    /// Says what the results of the converted op are.
    pub fn replace_with(&mut self, values: &[MlirValue]) {
        self.results = values.to_vec();
    }

    pub fn warn(&mut self, text: impl Into<String>) {
        self.warnings.push(text.into());
    }
}

/// The operands of `op` as values for an emitted op.
pub fn operands_of(module: &super::module::Module, op: super::ids::OpId) -> Vec<MlirValue> {
    module
        .op(op)
        .operands
        .iter()
        .map(|u| MlirValue::Ir(u.value))
        .collect()
}

/// The IR type of result `index` of `op`.
pub fn result_type(
    module: &super::module::Module,
    op: super::ids::OpId,
    index: usize,
) -> Option<TypeId> {
    module
        .op(op)
        .results
        .get(index)
        .map(|(v, _)| module.value(*v).ty)
}

/// The attribute `name` of `op`, as it is in the IR.
pub fn ir_attr(
    ctx: &super::context::Context,
    module: &super::module::Module,
    op: super::ids::OpId,
    name: &str,
) -> Option<MlirAttr> {
    let key = module.attr_key(name);
    match ctx.get_attr(module.op(op).attrs)? {
        AttrValue::Dict(items, _) => items
            .iter()
            .find(|(k, _)| *k == key)
            .and_then(|(_, v)| ctx.get_attr(*v))
            .map(|v| MlirAttr::Ir(v.clone())),
        _ => None,
    }
}

/// The types as MLIR gets them: every dialect is asked (`mlir_type`: `ptr` is `!llvm.ptr`, a struct `!llvm.struct<(…)>`), and the types nested in
/// functions, memrefs and vectors follow. The IR's types are not changed.
pub struct MlirTypes<'a> {
    ctx: &'a super::context::Context,
    module: &'a super::module::Module,
    dialects: Vec<super::dialect::reg::ArcDialect>,
    memo: std::cell::RefCell<ahash::AHashMap<TypeId, TypeId>>,
}

impl<'a> MlirTypes<'a> {
    pub fn new(ctx: &'a super::context::Context, module: &'a super::module::Module) -> Self {
        Self {
            ctx,
            module,
            dialects: ctx.registry.read().dialects().to_vec(),
            memo: Default::default(),
        }
    }

    pub fn convert(&self, ty: TypeId) -> TypeId {
        use super::types::{Type, TypeSig};
        let base = ty.base();
        if let Some(&done) = self.memo.borrow().get(&base) {
            return if ty.is_const() {
                done.with_const()
            } else {
                done
            };
        }
        let recurse = |t: TypeId| self.convert(t);
        let owned = self
            .dialects
            .iter()
            .find_map(|d| d.mlir_type(self.ctx, self.module, base, &recurse));
        let new = owned.unwrap_or_else(|| match self.ctx.get_type(base).cloned() {
            Some(Type::Func(sig)) => self.ctx.intern_type(Type::Func(TypeSig {
                inputs: sig.inputs.iter().map(|t| self.convert(*t)).collect(),
                outputs: sig.outputs.iter().map(|t| self.convert(*t)).collect(),
            })),
            Some(Type::Memref { elem, dims, attrs }) => self.ctx.intern_type(Type::Memref {
                elem: self.convert(elem),
                dims,
                attrs,
            }),
            Some(Type::Vector { elem, dims }) => self.ctx.intern_type(Type::Vector {
                elem: self.convert(elem),
                dims,
            }),
            // an `f80` (emulated on every target) or `ppcf128` is its bits (see `vm::emu`)
            Some(Type::Float(kind)) if crate::vm::emu::carried_as_integer(self.module, kind) => {
                self.ctx.intern_type(Type::Integer(128))
            }
            _ => base,
        });
        self.memo.borrow_mut().insert(base, new);
        if ty.is_const() { new.with_const() } else { new }
    }
}
