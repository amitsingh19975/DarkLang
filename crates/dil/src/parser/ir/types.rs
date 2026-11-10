//! The type model.
//!
//! Types are uniqued in `Context::types`, so equal types have equal ids. Builtin types are
//! written bare (`i32`, `tensor<4xf32>`), dialect types with `!` (`!ns.name<…>`).
//!
//! Generic code adds three things (see `docs/ir-rework.md`):
//! - [`Type::Generic`], a type parameter `T` declared on a symbol's header;
//! - [`Dim::Param`] / [`VecDim::Param`], a value parameter `N` used as a dimension;
//! - [`Type::Apply`], a `type.def` symbol applied to arguments that cannot be reduced (a
//!   recursive definition).
//!
//! [`subst`] replaces parameters by their bindings. It is the only mechanism specialization uses.

use std::{collections::HashMap, fmt::Display};

use smallvec::SmallVec;

use super::{
    context::Context,
    dialect::{ids::DialectPayload, reg::DialectId},
    ids::{AttrId, OpId, TypeId},
};
use dark_lang_common::value_store::StringLiteralId;

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum Type {
    /// `iN`: a signless integer. Whether it is signed is up to the operation (`divsi`, `divui`), as in MLIR.
    Integer(u32),
    Float(FloatKind),
    /// Target-sized integer; its width is chosen by the `target` preprocessor.
    Index,
    /// `ptr`: an address; what it leads to is written on the ops that use it (see the `ptr` dialect).
    Ptr,

    /// `vector<4x[4]xf32>`
    Vector {
        elem: TypeId,
        dims: SmallVec<[VecDim; 2]>,
    },
    /// `tensor<4x?x1xf32>`
    Tensor {
        elem: TypeId,
        dims: SmallVec<[Dim; 2]>,
        attrs: AttrId,
    },
    /// `memref<4x?xf32>`
    Memref {
        elem: TypeId,
        dims: SmallVec<[Dim; 2]>,
        attrs: AttrId,
    },
    /// `tensor<*xf32>` / `memref<*xf32>`: the rank is not known.
    Unranked {
        memref: bool,
        elem: TypeId,
    },
    Complex(TypeId),
    /// `array<4xf32>`: `len` values of one type, one after the other (MLIR's `!llvm.array`).
    Array {
        elem: TypeId,
        /// Fixed, or a constant parameter `N` of the enclosing generic symbol (never `?`).
        len: Dim,
    },
    /// `struct<x: f32, y: f32>` / `union<i: i32, f: f32>`: named fields, structural (two equal
    /// field lists are the same type; a `type.def` gives one a name).
    Aggregate {
        kind: AggKind,
        fields: SmallVec<[Field; 3]>,
        /// How it is laid out in memory (see [`Repr`]).
        repr: Repr,
    },
    /// `(A, B) -> (C)`
    Func(TypeSig),

    /// `!ns.name<…>`, owned by a dialect; the payload is the dialect's own.
    Dialect {
        kind: StringLiteralId,
        dialect: DialectId,
        payload: DialectPayload,
    },

    /// A type parameter `T` of a generic symbol.
    Generic(GenericVar),
    /// `@list<T>`: a `type.def` symbol applied to arguments, kept when the definition is
    /// recursive and so cannot be expanded.
    Apply {
        def: OpId,
        args: SmallVec<[GenericArg; 2]>,
    },

    /// Type has been referenced but not yet resolved.
    Pending,
    /// Type could not be resolved due to lack of context or a semantic error.
    Poison,
}

/// Whether the fields of an [`Type::Aggregate`] are all present (`Struct`) or share storage
/// (`Union`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AggKind {
    Struct,
    Union,
}

impl AggKind {
    pub fn name(self) -> &'static str {
        match self {
            AggKind::Struct => "struct",
            AggKind::Union => "union",
        }
    }
}

/// How an aggregate is laid out in memory: the language decides, per type, as C's `repr` and `packed` do.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum Repr {
    /// The fields in the order they are declared, each at a multiple of its alignment: what C does. The default.
    #[default]
    C,
    /// The fields placed by decreasing alignment, so no padding lies between them: the smallest the struct can be, at
    /// the cost of an offset that is not the order of the declaration. For a struct no C code sees.
    Reorder,
    /// As Zig's `packed struct`: one integer of as many bits as the fields hold, the first field in its least significant
    /// bits, whatever the target (so a field of 3 bits and one of 5 make a byte). It holds integers, floats, pointers
    /// and other packed aggregates only. In memory the integer is stored as the target stores any integer.
    Packed,
}

impl Repr {
    pub fn keyword(self) -> Option<&'static str> {
        match self {
            Repr::C => None,
            Repr::Reorder => Some("reorder"),
            Repr::Packed => Some("packed"),
        }
    }
}

/// A named field of an aggregate type.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Field {
    pub name: StringLiteralId,
    pub ty: TypeId,
}

impl Type {
    /// The width of an integer of any signedness.
    pub fn int_bits(&self) -> Option<u32> {
        match self {
            Type::Integer(n) => Some(*n),
            _ => None,
        }
    }

    /// Whether this is an integer of any signedness (not `index`).
    pub fn is_int(&self) -> bool {
        self.int_bits().is_some()
    }

    /// The index of the field called `name` in an aggregate.
    pub fn field_index(&self, module: &super::module::Module, name: &str) -> Option<usize> {
        // an array's elements are named by position
        if let Type::Array { len, .. } = self {
            return name
                .parse::<usize>()
                .ok()
                .filter(|&i| len.value().is_none_or(|n| (i as u64) < n));
        }
        let Type::Aggregate { fields, .. } = self else {
            return None;
        };
        fields
            .iter()
            .position(|f| module.get_string(f.name) == name)
    }

    /// A type that stands for something of unbounded size or identity behind a reference, so a
    /// type may contain itself through it.
    pub fn is_indirection(&self) -> bool {
        match self {
            Type::Func(_) | Type::Memref { .. } | Type::Unranked { memref: true, .. } => true,
            Type::Tensor { dims, .. } => dims.iter().any(|d| !d.is_fixed()),
            _ => false,
        }
    }
}

/// A parameter of a generic symbol, identified by the declaring symbol and its position in the
/// header, so two symbols' `T`s never collide and nothing needs a manual uid.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct GenericVar {
    pub owner: OpId,
    pub index: u32,
}

/// An argument of a symbol application or a binding: a type, or a constant.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GenericArg {
    Type(TypeId),
    /// A constant value (an attribute, such as an integer).
    Const(AttrId),
    /// A parameter of the enclosing generic symbol passed through (`@matrix<T, N>`).
    Param(GenericVar),
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct TypeSig {
    pub inputs: SmallVec<[TypeId; 1]>,
    pub outputs: SmallVec<[TypeId; 1]>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum FloatKind {
    F16,     // half
    BF16,    // bfloat
    F32,     // float
    F64,     // double
    F80,     // x86_fp80
    F128,    // fp128
    PpcF128, // ppc_fp128
}

impl FloatKind {
    pub fn name(self) -> &'static str {
        match self {
            FloatKind::F16 => "f16",
            FloatKind::BF16 => "bf16",
            FloatKind::F32 => "f32",
            FloatKind::F64 => "f64",
            FloatKind::F80 => "f80",
            FloatKind::F128 => "f128",
            FloatKind::PpcF128 => "ppcf128",
        }
    }

    pub fn parse(name: &str) -> Option<Self> {
        [
            FloatKind::F16,
            FloatKind::BF16,
            FloatKind::F32,
            FloatKind::F64,
            FloatKind::F80,
            FloatKind::F128,
            FloatKind::PpcF128,
        ]
        .into_iter()
        .find(|kind| kind.name() == name)
    }
}

impl Display for FloatKind {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}

/// One dimension of a vector type.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum VecDim {
    Fixed(u32),
    /// `[4]`: a multiple of the hardware vector length.
    Scalable(u32),
    Param(GenericVar),
}

impl VecDim {
    pub fn is_fixed(&self) -> bool {
        matches!(self, VecDim::Fixed(_))
    }

    pub fn is_scalable(&self) -> bool {
        matches!(self, VecDim::Scalable(_))
    }

    /// The extent, when known.
    pub fn value(&self) -> Option<u32> {
        match self {
            VecDim::Fixed(n) | VecDim::Scalable(n) => Some(*n),
            VecDim::Param(_) => None,
        }
    }
}

/// One dimension of a tensor or memref type.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Dim {
    Fixed(u64),
    /// `?`
    Dynamic,
    /// A constant parameter `N` of the enclosing generic symbol.
    Param(GenericVar),
}

impl Dim {
    pub fn is_fixed(&self) -> bool {
        matches!(self, Dim::Fixed(_))
    }

    /// The extent, when known.
    pub fn value(&self) -> Option<u64> {
        match self {
            Dim::Fixed(n) => Some(*n),
            _ => None,
        }
    }
}

// MARK: Unification

/// Matches `pattern` (which may mention parameters) against the concrete `actual`, recording
/// what each parameter must be. False if they cannot match or a parameter would need two
/// different values. Structure is compared as `subst` would rebuild it, so
/// `subst(pattern, bindings) == actual` afterwards when this returns true and every parameter
/// of the pattern got bound.
pub fn unify(ctx: &Context, pattern: TypeId, actual: TypeId, bindings: &mut Bindings) -> bool {
    if pattern == actual {
        return true;
    }
    let (p, a) = (pattern.base(), actual.base());
    let (Some(pt), Some(at)) = (ctx.get_type(p), ctx.get_type(a)) else {
        return false;
    };

    fn bind(bindings: &mut Bindings, var: GenericVar, value: Binding) -> bool {
        match bindings.get(var) {
            Some(existing) => existing == value,
            None => {
                bindings.insert(var, value);
                true
            }
        }
    }

    match (pt, at) {
        (Type::Generic(var), _) => bind(bindings, *var, Binding::Type(a)),
        (Type::Vector { elem: pe, dims: pd }, Type::Vector { elem: ae, dims: ad }) => {
            pd.len() == ad.len()
                && pd.iter().zip(ad).all(|(p, a)| match (p, a) {
                    (VecDim::Param(var), VecDim::Fixed(n)) => {
                        bind(bindings, *var, Binding::Extent(*n as u64))
                    }
                    (p, a) => p == a,
                })
                && unify(ctx, *pe, *ae, bindings)
        }
        (
            Type::Tensor {
                elem: pe,
                dims: pd,
                attrs: pa,
            },
            Type::Tensor {
                elem: ae,
                dims: ad,
                attrs: aa,
            },
        )
        | (
            Type::Memref {
                elem: pe,
                dims: pd,
                attrs: pa,
            },
            Type::Memref {
                elem: ae,
                dims: ad,
                attrs: aa,
            },
        ) => {
            pa == aa
                && pd.len() == ad.len()
                && pd.iter().zip(ad).all(|(p, a)| match (p, a) {
                    (Dim::Param(var), Dim::Fixed(n)) => bind(bindings, *var, Binding::Extent(*n)),
                    (Dim::Param(var), Dim::Dynamic) => bind(bindings, *var, Binding::Dynamic),
                    (p, a) => p == a,
                })
                && unify(ctx, *pe, *ae, bindings)
        }
        (Type::Complex(p), Type::Complex(a)) => unify(ctx, *p, *a, bindings),
        (Type::Array { elem: pe, len: pl }, Type::Array { elem: ae, len: al }) => {
            (match (pl, al) {
                (Dim::Param(var), Dim::Fixed(n)) => bind(bindings, *var, Binding::Extent(*n)),
                (p, a) => p == a,
            }) && unify(ctx, *pe, *ae, bindings)
        }
        (
            Type::Unranked {
                memref: pm,
                elem: pe,
            },
            Type::Unranked {
                memref: am,
                elem: ae,
            },
        ) => pm == am && unify(ctx, *pe, *ae, bindings),
        (
            Type::Aggregate {
                kind: pk,
                fields: pf,
                ..
            },
            Type::Aggregate {
                kind: ak,
                fields: af,
                ..
            },
        ) => {
            pk == ak
                && pf.len() == af.len()
                && pf
                    .iter()
                    .zip(af)
                    .all(|(p, a)| p.name == a.name && unify(ctx, p.ty, a.ty, bindings))
        }
        (Type::Func(ps), Type::Func(as_)) => {
            ps.inputs.len() == as_.inputs.len()
                && ps.outputs.len() == as_.outputs.len()
                && ps
                    .inputs
                    .iter()
                    .zip(&as_.inputs)
                    .chain(ps.outputs.iter().zip(&as_.outputs))
                    .all(|(p, a)| unify(ctx, *p, *a, bindings))
        }
        (Type::Apply { def: pd, args: pa }, Type::Apply { def: ad, args: aa }) => {
            pd == ad
                && pa.len() == aa.len()
                && pa.iter().zip(aa).all(|(p, a)| match (p, a) {
                    (GenericArg::Type(p), GenericArg::Type(a)) => unify(ctx, *p, *a, bindings),
                    (GenericArg::Param(var), GenericArg::Type(t)) => {
                        bind(bindings, *var, Binding::Type(*t))
                    }
                    (GenericArg::Param(var), GenericArg::Const(c)) => {
                        bind(bindings, *var, Binding::Const(*c))
                    }
                    (p, a) => p == a,
                })
        }
        (p, a) => p == a,
    }
}

// MARK: Substitution

/// What a parameter is replaced with.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Binding {
    Type(TypeId),
    /// A constant extent: replaces a dimension parameter.
    Extent(u64),
    /// Replaces a dimension parameter with `?`.
    Dynamic,
    /// A constant that is not an extent (passed through to `Apply` arguments).
    Const(AttrId),
    /// Another generic symbol's parameter, passed in its place (`@m<N>` inside a function that
    /// has `N`): a dimension parameter becomes that parameter.
    Param(GenericVar),
}

/// Parameter -> value. Small and linearly searched: a symbol has few parameters. Equal binding
/// sets hash equal, which is what the specialization cache keys on (keep entries sorted by
/// `index` when building a key).
#[derive(Debug, Clone, Default, PartialEq, Eq, Hash)]
pub struct Bindings(SmallVec<[(GenericVar, Binding); 4]>);

impl Bindings {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with(mut self, var: GenericVar, binding: Binding) -> Self {
        self.insert(var, binding);
        self
    }

    /// Binds `var`, replacing an earlier binding of the same parameter.
    pub fn insert(&mut self, var: GenericVar, binding: Binding) {
        match self.0.iter_mut().find(|(v, _)| *v == var) {
            Some(slot) => slot.1 = binding,
            None => self.0.push((var, binding)),
        }
    }

    pub fn get(&self, var: GenericVar) -> Option<Binding> {
        self.0.iter().find(|(v, _)| *v == var).map(|(_, b)| *b)
    }

    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    pub fn len(&self) -> usize {
        self.0.len()
    }
}

/// Replaces every bound parameter in `ty`. Unbound parameters stay, so partial specialization
/// works. The `const` qualifier of `ty` is kept. Returns `ty` itself (same id) when nothing
/// changed, because types are uniqued.
///
/// Attributes inside types (`tensor` encodings) and dialect payloads are not looked into.
pub fn subst(ctx: &Context, ty: TypeId, bindings: &Bindings) -> TypeId {
    if bindings.is_empty() {
        return ty;
    }
    Subst {
        ctx,
        bindings,
        memo: HashMap::new(),
    }
    .ty(ty)
}

/// Whether `ty` mentions any parameter or applies a `type.def`. Generic-free types need no
/// substitution, so passes can skip them.
pub fn is_generic(ctx: &Context, ty: TypeId) -> bool {
    fn go(ctx: &Context, ty: TypeId, memo: &mut HashMap<TypeId, bool>) -> bool {
        let base = ty.base();
        if let Some(&known) = memo.get(&base) {
            return known;
        }
        let result = match ctx.get_type(base) {
            None => false,
            Some(t) => match t {
                Type::Generic(_) | Type::Apply { .. } => true,
                Type::Vector { elem, dims } => {
                    dims.iter().any(|d| matches!(d, VecDim::Param(_))) || go(ctx, *elem, memo)
                }
                Type::Tensor { elem, dims, .. } | Type::Memref { elem, dims, .. } => {
                    dims.iter().any(|d| matches!(d, Dim::Param(_))) || go(ctx, *elem, memo)
                }
                Type::Complex(inner) => go(ctx, *inner, memo),
                Type::Array { elem, len } => {
                    matches!(len, Dim::Param(_)) || go(ctx, *elem, memo)
                }
                Type::Unranked { elem, .. } => go(ctx, *elem, memo),
                Type::Aggregate { fields, .. } => fields.iter().any(|f| go(ctx, f.ty, memo)),
                Type::Func(sig) => sig
                    .inputs
                    .iter()
                    .chain(&sig.outputs)
                    .any(|t| go(ctx, *t, memo)),
                _ => false,
            },
        };
        memo.insert(base, result);
        result
    }
    go(ctx, ty, &mut HashMap::new())
}

struct Subst<'a> {
    ctx: &'a Context,
    bindings: &'a Bindings,
    /// Shared subtrees (a type used many times) are rewritten once per call.
    memo: HashMap<TypeId, TypeId>,
}

impl Subst<'_> {
    fn ty(&mut self, id: TypeId) -> TypeId {
        let base = id.base();
        let constness = id.is_const();
        let out = match self.memo.get(&base) {
            Some(&done) => done,
            None => {
                let done = self.base(base);
                self.memo.insert(base, done);
                done
            }
        };
        if constness { out.with_const() } else { out }
    }

    fn base(&mut self, id: TypeId) -> TypeId {
        let Some(t) = self.ctx.get_type(id) else {
            return id;
        };
        let new = match t {
            Type::Generic(var) => {
                return match self.bindings.get(*var) {
                    Some(Binding::Type(bound)) => bound,
                    // a type parameter bound to a non-type is a caller bug; keep it visible
                    _ => id,
                };
            }
            Type::Vector { elem, dims } => Type::Vector {
                elem: self.ty(*elem),
                dims: dims.iter().map(|d| self.vec_dim(*d)).collect(),
            },
            Type::Tensor { elem, dims, attrs } => Type::Tensor {
                elem: self.ty(*elem),
                dims: dims.iter().map(|d| self.dim(*d)).collect(),
                attrs: *attrs,
            },
            Type::Memref { elem, dims, attrs } => Type::Memref {
                elem: self.ty(*elem),
                dims: dims.iter().map(|d| self.dim(*d)).collect(),
                attrs: *attrs,
            },
            Type::Complex(inner) => Type::Complex(self.ty(*inner)),
            Type::Array { elem, len } => Type::Array {
                elem: self.ty(*elem),
                len: self.dim(*len),
            },
            Type::Unranked { memref, elem } => Type::Unranked {
                memref: *memref,
                elem: self.ty(*elem),
            },
            Type::Aggregate { kind, fields, repr } => Type::Aggregate {
                kind: *kind,
                fields: fields
                    .iter()
                    .map(|f| Field {
                        name: f.name,
                        ty: self.ty(f.ty),
                    })
                    .collect(),
                repr: *repr,
            },
            Type::Func(sig) => Type::Func(TypeSig {
                inputs: sig.inputs.iter().map(|t| self.ty(*t)).collect(),
                outputs: sig.outputs.iter().map(|t| self.ty(*t)).collect(),
            }),
            Type::Apply { def, args } => Type::Apply {
                def: *def,
                args: args.iter().map(|a| self.arg(*a)).collect(),
            },
            // leaves and dialect-owned types
            _ => return id,
        };
        if &new == t {
            id
        } else {
            self.ctx.intern_type(new)
        }
    }

    fn dim(&self, d: Dim) -> Dim {
        match d {
            Dim::Param(var) => match self.bindings.get(var) {
                Some(Binding::Extent(n)) => Dim::Fixed(n),
                Some(Binding::Dynamic) => Dim::Dynamic,
                Some(Binding::Param(other)) => Dim::Param(other),
                _ => d,
            },
            other => other,
        }
    }

    fn vec_dim(&self, d: VecDim) -> VecDim {
        match d {
            VecDim::Param(var) => match self.bindings.get(var) {
                Some(Binding::Extent(n)) if n <= u32::MAX as u64 => VecDim::Fixed(n as u32),
                Some(Binding::Param(other)) => VecDim::Param(other),
                _ => d,
            },
            other => other,
        }
    }

    fn arg(&mut self, a: GenericArg) -> GenericArg {
        match a {
            GenericArg::Type(t) => GenericArg::Type(self.ty(t)),
            GenericArg::Const(_) => a,
            GenericArg::Param(var) => match self.bindings.get(var) {
                Some(Binding::Type(t)) => GenericArg::Type(t),
                Some(Binding::Const(c)) => GenericArg::Const(c),
                Some(Binding::Param(other)) => GenericArg::Param(other),
                _ => a,
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use dark_lang_adt::arena::Arena;
    use smallvec::smallvec;

    /// Real `OpId`s need an arena; the value stored is irrelevant.
    fn owner() -> OpId {
        let mut a: Arena<u8, OpId> = Arena::new();
        a.insert(0)
    }

    fn var(owner: OpId, index: u32) -> GenericVar {
        GenericVar { owner, index }
    }

    #[test]
    fn equal_types_are_one_id_and_different_ones_are_not() {
        let ctx = Context::new();
        let index = ctx.intern_type(Type::Index);
        let array = |len| {
            ctx.intern_type(Type::Array {
                elem: index,
                len: Dim::Fixed(len),
            })
        };
        assert_eq!(array(3), array(3));
        assert_ne!(array(3), array(4));
        assert_eq!(ctx.intern_type(Type::Ptr), ctx.intern_type(Type::Ptr));
    }

    /// `tuple<…>`: a struct whose fields are named by position.
    fn tuple_of(ctx: &Context, items: &[TypeId]) -> TypeId {
        let store = dark_lang_common::value_store::SharedValueStores::new();
        ctx.intern_type(Type::Aggregate {
            kind: AggKind::Struct,
            fields: items
                .iter()
                .enumerate()
                .map(|(i, t)| Field {
                    name: store.string_literals().intern(&i.to_string()),
                    ty: *t,
                })
                .collect(),
            repr: Repr::C,
        })
    }

    fn i32_(ctx: &Context) -> TypeId {
        ctx.intern_type(Type::Integer(32))
    }

    fn tensor(ctx: &Context, elem: TypeId, dims: &[Dim]) -> TypeId {
        ctx.intern_type(Type::Tensor {
            elem,
            dims: dims.iter().copied().collect(),
            attrs: AttrId::INVALID,
        })
    }

    #[test]
    fn type_parameter_is_replaced() {
        let ctx = Context::new();
        let o = owner();
        let t = var(o, 0);
        let gt = ctx.intern_type(Type::Generic(t));
        let b = Bindings::new().with(t, Binding::Type(i32_(&ctx)));
        assert_eq!(subst(&ctx, gt, &b), i32_(&ctx));
    }

    #[test]
    fn nested_parameters_in_shapes() {
        let ctx = Context::new();
        let o = owner();
        let (t, n) = (var(o, 0), var(o, 1));
        let gt = ctx.intern_type(Type::Generic(t));
        let generic = tensor(&ctx, gt, &[Dim::Param(n), Dim::Fixed(4)]);
        assert!(is_generic(&ctx, generic));

        let b = Bindings::new()
            .with(t, Binding::Type(i32_(&ctx)))
            .with(n, Binding::Extent(16));
        let concrete = subst(&ctx, generic, &b);
        assert_eq!(
            concrete,
            tensor(&ctx, i32_(&ctx), &[Dim::Fixed(16), Dim::Fixed(4)])
        );
        assert!(!is_generic(&ctx, concrete));
    }

    #[test]
    fn dynamic_binding() {
        let ctx = Context::new();
        let o = owner();
        let n = var(o, 0);
        let g = tensor(&ctx, i32_(&ctx), &[Dim::Param(n)]);
        let b = Bindings::new().with(n, Binding::Dynamic);
        assert_eq!(
            subst(&ctx, g, &b),
            tensor(&ctx, i32_(&ctx), &[Dim::Dynamic])
        );
    }

    #[test]
    fn partial_specialization_keeps_unbound_parameters() {
        let ctx = Context::new();
        let o = owner();
        let (t, u) = (var(o, 0), var(o, 1));
        let (gt, gu) = (
            ctx.intern_type(Type::Generic(t)),
            ctx.intern_type(Type::Generic(u)),
        );
        let tup = tuple_of(&ctx, &[gt, gu]);
        let b = Bindings::new().with(t, Binding::Type(i32_(&ctx)));
        let out = subst(&ctx, tup, &b);
        let expect = tuple_of(&ctx, &[i32_(&ctx), gu]);
        assert_eq!(out, expect);
        assert!(is_generic(&ctx, out));
    }

    #[test]
    fn function_types_and_vectors() {
        let ctx = Context::new();
        let o = owner();
        let (t, n) = (var(o, 0), var(o, 1));
        let gt = ctx.intern_type(Type::Generic(t));
        let vec = ctx.intern_type(Type::Vector {
            elem: gt,
            dims: smallvec![VecDim::Param(n), VecDim::Scalable(4)],
        });
        let f = ctx.intern_type(Type::Func(TypeSig {
            inputs: smallvec![vec],
            outputs: smallvec![gt],
        }));
        let b = Bindings::new()
            .with(
                t,
                Binding::Type(ctx.intern_type(Type::Float(FloatKind::F32))),
            )
            .with(n, Binding::Extent(8));
        let out = subst(&ctx, f, &b);
        assert!(!is_generic(&ctx, out));
        let f32_ = ctx.intern_type(Type::Float(FloatKind::F32));
        let want_vec = ctx.intern_type(Type::Vector {
            elem: f32_,
            dims: smallvec![VecDim::Fixed(8), VecDim::Scalable(4)],
        });
        let want = ctx.intern_type(Type::Func(TypeSig {
            inputs: smallvec![want_vec],
            outputs: smallvec![f32_],
        }));
        assert_eq!(out, want);
    }

    #[test]
    fn unchanged_types_keep_their_id() {
        let ctx = Context::new();
        let o = owner();
        let t = var(o, 0);
        let plain = tensor(&ctx, i32_(&ctx), &[Dim::Fixed(3)]);
        let b = Bindings::new().with(t, Binding::Type(i32_(&ctx)));
        assert_eq!(subst(&ctx, plain, &b), plain);
        assert_eq!(subst(&ctx, plain, &Bindings::new()), plain);
    }

    #[test]
    fn const_qualifier_survives() {
        let ctx = Context::new();
        let o = owner();
        let t = var(o, 0);
        let gt = ctx.intern_type(Type::Generic(t)).with_const();
        let b = Bindings::new().with(t, Binding::Type(i32_(&ctx)));
        let out = subst(&ctx, gt, &b);
        assert!(out.is_const());
        assert_eq!(out.base(), i32_(&ctx));
    }

    #[test]
    fn parameters_of_different_owners_do_not_collide() {
        let ctx = Context::new();
        let (a, b_) = (owner(), {
            // a second distinct op id
            let mut arena: Arena<u8, OpId> = Arena::new();
            arena.insert(0);
            arena.insert(0)
        });
        let ta = ctx.intern_type(Type::Generic(var(a, 0)));
        let tb = ctx.intern_type(Type::Generic(var(b_, 0)));
        assert_ne!(ta, tb);
        let binds = Bindings::new().with(var(a, 0), Binding::Type(i32_(&ctx)));
        assert_eq!(subst(&ctx, ta, &binds), i32_(&ctx));
        assert_eq!(subst(&ctx, tb, &binds), tb);
    }

    #[test]
    fn apply_arguments_are_substituted() {
        let ctx = Context::new();
        let o = owner();
        let t = var(o, 0);
        let gt = ctx.intern_type(Type::Generic(t));
        let app = ctx.intern_type(Type::Apply {
            def: o,
            args: smallvec![GenericArg::Type(gt), GenericArg::Param(var(o, 1))],
        });
        assert!(is_generic(&ctx, app));
        let b = Bindings::new().with(t, Binding::Type(i32_(&ctx)));
        let out = subst(&ctx, app, &b);
        let want = ctx.intern_type(Type::Apply {
            def: o,
            args: smallvec![GenericArg::Type(i32_(&ctx)), GenericArg::Param(var(o, 1))],
        });
        assert_eq!(out, want);
    }

    #[test]
    fn unify_binds_parameters() {
        let ctx = Context::new();
        let o = owner();
        let (t, n) = (var(o, 0), var(o, 1));
        let gt = ctx.intern_type(Type::Generic(t));
        let pattern = tensor(&ctx, gt, &[Dim::Param(n), Dim::Fixed(4)]);
        let actual = tensor(&ctx, i32_(&ctx), &[Dim::Fixed(16), Dim::Fixed(4)]);
        let mut b = Bindings::new();
        assert!(unify(&ctx, pattern, actual, &mut b));
        assert_eq!(b.get(t), Some(Binding::Type(i32_(&ctx))));
        assert_eq!(b.get(n), Some(Binding::Extent(16)));
        assert_eq!(subst(&ctx, pattern, &b), actual);
    }

    #[test]
    fn unify_rejects_conflicts_and_shape_mismatches() {
        let ctx = Context::new();
        let o = owner();
        let t = var(o, 0);
        let gt = ctx.intern_type(Type::Generic(t));
        let f32_ = ctx.intern_type(Type::Float(FloatKind::F32));
        // T used twice must bind one type
        let pair = tuple_of(&ctx, &[gt, gt]);
        let mixed = tuple_of(&ctx, &[i32_(&ctx), f32_]);
        assert!(!unify(&ctx, pair, mixed, &mut Bindings::new()));
        let same = tuple_of(&ctx, &[f32_, f32_]);
        assert!(unify(&ctx, pair, same, &mut Bindings::new()));
        // different structure
        let tensor_ = tensor(&ctx, gt, &[Dim::Fixed(2)]);
        assert!(!unify(&ctx, tensor_, i32_(&ctx), &mut Bindings::new()));
        let wrong_rank = tensor(&ctx, i32_(&ctx), &[Dim::Fixed(2), Dim::Fixed(2)]);
        assert!(!unify(&ctx, tensor_, wrong_rank, &mut Bindings::new()));
    }

    #[test]
    fn unify_function_types() {
        let ctx = Context::new();
        let o = owner();
        let t = var(o, 0);
        let gt = ctx.intern_type(Type::Generic(t));
        let pat = ctx.intern_type(Type::Func(TypeSig {
            inputs: smallvec![gt, gt],
            outputs: smallvec![gt],
        }));
        let act = ctx.intern_type(Type::Func(TypeSig {
            inputs: smallvec![i32_(&ctx), i32_(&ctx)],
            outputs: smallvec![i32_(&ctx)],
        }));
        let mut b = Bindings::new();
        assert!(unify(&ctx, pat, act, &mut b));
        assert_eq!(b.get(t), Some(Binding::Type(i32_(&ctx))));
    }

    #[test]
    fn bindings_replace_and_hash_equal() {
        let o = owner();
        let v = var(o, 0);
        let mut a = Bindings::new();
        a.insert(v, Binding::Extent(1));
        a.insert(v, Binding::Extent(2));
        assert_eq!(a.len(), 1);
        assert_eq!(a.get(v), Some(Binding::Extent(2)));
        let b = Bindings::new().with(v, Binding::Extent(2));
        assert_eq!(a, b);
    }
}
