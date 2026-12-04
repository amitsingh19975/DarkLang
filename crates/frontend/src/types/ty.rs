//! The language's types, interned: one id per type, so two spellings of one type (`i32` and `SInt(32)`) are one id.
//! The library makes the scalars with the compiler's builders (`builtin.integer.make`, frontend-syntax.md section 24),
//! so nothing here knows their names.

use dark_lang_adt::map::{AppendVec, ConcurrentMap};
use dark_lang_common::index::{Index, checked_index};
use dark_lang_common::value_store::IdentifierId;

use crate::comptime::value::CtValue;
use crate::ids::{EntityId, TypeId};
use crate::syntax::NodeId;

/// A float's format (the library's `FloatFormat`).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum FloatFormat {
    F16,
    BF16,
    F32,
    F64,
    F128,
}

#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub enum Type {
    /// A type that couldn't be made: its error was reported, and nothing about it is reported again.
    Error,
    /// `type`: the type of types.
    Type,
    Unit,
    Never,
    /// In a generic body, what its binders decide and its bounds don't (`a + 1` with `a: T where Integer(T)`): known, and
    /// checked, per instance (section 19). Any value fits it, and it fits anything.
    Deferred,
    /// `builtin.integer.make(bits, lanes, sign)`: `SInt(32)` is `i32`, `SInt(32, 4)` four lanes of it.
    Int { bits: u16, lanes: u32, signed: bool },
    /// `builtin.index.make(sign)`: the target's index width (`usize`, `isize`; the IR's `index`).
    Index { signed: bool },
    /// `builtin.mask.make(lanes)`: one bit per lane (`bool` is one lane).
    Mask { lanes: u32 },
    Float { format: FloatFormat, lanes: u32 },
    /// `(A, B)`, `(x: A, y: B)`: the elements' types, and their names in a named tuple (none in a positional one).
    Tuple { elems: Box<[TypeId]>, names: Box<[IdentifierId]> },
    /// `builtin.array.make(T, N)`: `N` values of `T` stored inline (what the library's `FixedArray(T, N)` holds). The
    /// length is a number, or a parameter inside a generic declaration (`FixedArray`'s own field is `array(T, N)`).
    Array { elem: TypeId, len: CtValue },
    /// `builtin.ptr.make(T)`: a raw, non-null address of a `T`, with no ownership (what the library's `Ptr(T)` holds).
    Ptr { pointee: TypeId },
    /// `fn(A, B) -> R`: a function's type, by its parameters' types and its result's (unit when it gives none).
    Fn { params: Box<[TypeId]>, result: TypeId },
    /// `some fn(A, B) -> R`: concrete value-closure opaque return type owned by `owner`.
    /// Stored inline by value (0 bytes if captureless, inline env struct if capturing); escapes safely by value
    /// and coerces to a non-escaping 16-byte `Type::Fn` view.
    SomeFn { owner: EntityId, args: Box<[CtValue]>, params: Box<[TypeId]>, result: TypeId },
    /// A declared struct, enum, union or trait, with its parameters' arguments (none for one with no parameters).
    Nominal { entity: EntityId, args: Box<[CtValue]> },
    /// The `index`-th parameter of the generic declaration `owner` (`$T`), inside its own declaration: a function's
    /// binder is the parameter whose type it is (`x: $T`, or `a: Integer`, an anonymous binder).
    Param { owner: EntityId, index: u16 },
    /// A type of `owner`'s signature that its binders decide (`b: Base(a.Type)`): the expression `node`, folded at
    /// each call once they are known.
    Dependent { owner: EntityId, node: NodeId },
}

const ERROR_ID: TypeId = TypeId::new(0);
const TYPE_ID: TypeId = TypeId::new(1);
const UNIT_ID: TypeId = TypeId::new(2);
const NEVER_ID: TypeId = TypeId::new(3);
const DEFERRED_ID: TypeId = TypeId::new(4);

/// Bitflags stored per interned `TypeId` so `is_open` and `has_param` are O(1) without recursion.
const FLAG_HAS_PARAM: u8 = 1 << 0;
const FLAG_IS_OPEN: u8 = 1 << 1;

/// One interned type and its precomputed `FLAG_*` bits, stored together in one `AppendVec` so concurrent
/// interning assigns a single atomic index with zero index skew and single-cache-line access.
struct TypeEntry {
    ty: Type,
    flags: u8,
}

/// Every type of the session, interned.
pub struct TypeTable {
    entries: AppendVec<TypeEntry>,
    ids: ConcurrentMap<Type, TypeId>,
}

impl Default for TypeTable {
    fn default() -> Self {
        Self::new()
    }
}

impl TypeTable {
    pub fn new() -> Self {
        let table = TypeTable {
            entries: AppendVec::new(),
            ids: ConcurrentMap::default(),
        };
        // Pre-intern the five constant singleton types at fixed ids so hot paths never hash or touch the map.
        for (ty, expected, flags) in [
            (Type::Error, ERROR_ID, 0),
            (Type::Type, TYPE_ID, 0),
            (Type::Unit, UNIT_ID, 0),
            (Type::Never, NEVER_ID, 0),
            (Type::Deferred, DEFERRED_ID, FLAG_IS_OPEN),
        ] {
            let id = TypeId::new(checked_index(table.entries.push(TypeEntry { ty: ty.clone(), flags })));
            debug_assert_eq!(id, expected);
            table.ids.insert(ty, id);
        }
        table
    }

    fn compute_flags(&self, ty: &Type) -> u8 {
        let ct_flags = |a: &CtValue| match a {
            CtValue::Type(t) => self.flags_of(*t),
            CtValue::Param { .. } => FLAG_HAS_PARAM | FLAG_IS_OPEN,
            _ => 0,
        };
        match ty {
            Type::Param { .. } => FLAG_HAS_PARAM | FLAG_IS_OPEN,
            Type::Dependent { .. } | Type::Deferred => FLAG_IS_OPEN,
            Type::Nominal { args, .. } => args.iter().fold(0u8, |acc, a| acc | ct_flags(a)),
            Type::Ptr { pointee } => self.flags_of(*pointee),
            Type::Array { elem, len } => self.flags_of(*elem) | ct_flags(len),
            Type::Tuple { elems, .. } => elems.iter().fold(0u8, |acc, &e| acc | self.flags_of(e)),
            Type::Fn { params, result } => {
                params.iter().fold(self.flags_of(*result), |acc, &p| acc | self.flags_of(p))
            }
            Type::SomeFn { args, params, result, .. } => {
                let f = args.iter().fold(self.flags_of(*result), |acc, a| acc | ct_flags(a));
                params.iter().fold(f, |acc, &p| acc | self.flags_of(p))
            }
            _ => 0,
        }
    }

    pub fn intern(&self, ty: Type) -> TypeId {
        match ty {
            Type::Error => return ERROR_ID,
            Type::Type => return TYPE_ID,
            Type::Unit => return UNIT_ID,
            Type::Never => return NEVER_ID,
            Type::Deferred => return DEFERRED_ID,
            _ => {}
        }
        if let Some(id) = self.ids.get(&ty) {
            return *id;
        }
        let flags = self.compute_flags(&ty);
        *self.ids.entry(ty.clone()).or_insert_with(|| {
            let idx = self.entries.push(TypeEntry { ty, flags });
            TypeId::new(checked_index(idx))
        })
    }

    #[inline]
    fn flags_of(&self, id: TypeId) -> u8 {
        self.entries.get(id.index()).map_or(0, |e| e.flags)
    }

    /// Whether `id` holds any generic parameter (`Type::Param` or `CtValue::Param`). O(1).
    #[inline]
    pub fn has_param(&self, id: TypeId) -> bool {
        self.flags_of(id) & FLAG_HAS_PARAM != 0
    }

    /// Whether `id` holds anything a generic body doesn't know yet (`Param`, `Dependent`, or `Deferred`). O(1).
    #[inline]
    pub fn is_open(&self, id: TypeId) -> bool {
        self.flags_of(id) & FLAG_IS_OPEN != 0
    }

    #[inline]
    pub fn get(&self, id: TypeId) -> &Type {
        &self
            .entries
            .get(id.index())
            .unwrap_or_else(|| panic!("type {id} was never made"))
            .ty
    }

    /// The type of types (`type`).
    #[inline(always)]
    pub const fn type_type(&self) -> TypeId {
        TYPE_ID
    }

    #[inline(always)]
    pub const fn error(&self) -> TypeId {
        ERROR_ID
    }

    #[inline(always)]
    pub const fn unit(&self) -> TypeId {
        UNIT_ID
    }

    #[inline(always)]
    pub const fn never(&self) -> TypeId {
        NEVER_ID
    }

    #[inline(always)]
    pub const fn deferred(&self) -> TypeId {
        DEFERRED_ID
    }
}
