//! The language's types, interned: one id per type, so two spellings of one type (`i32` and `SInt(32)`) are one id.
//! The library makes the scalars with the compiler's builders (`builtin.integer.make`, frontend-syntax.md section 24),
//! so nothing here knows their names.

use dark_lang_adt::map::{AppendVec, ConcurrentMap};
use dark_lang_common::index::{Index, checked_index};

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
    /// `builtin.integer.make(bits, lanes, sign)`: `SInt(32)` is `i32`, `SInt(32, 4)` four lanes of it.
    Int { bits: u16, lanes: u32, signed: bool },
    /// `builtin.index.make(sign)`: the target's index width (`usize`, `isize`; the IR's `index`).
    Index { signed: bool },
    /// `builtin.mask.make(lanes)`: one bit per lane (`bool` is one lane).
    Mask { lanes: u32 },
    Float { format: FloatFormat, lanes: u32 },
    /// `fn(A, B) -> R`: a function's type, by its parameters' types and its result's (unit when it gives none).
    Fn { params: Box<[TypeId]>, result: TypeId },
    /// A declared struct, enum, union or trait, with its parameters' arguments (none for one with no parameters).
    Nominal { entity: EntityId, args: Box<[CtValue]> },
    /// The `index`-th parameter of the generic declaration `owner` (`$T`), inside its own declaration: a function's
    /// binder is the parameter whose type it is (`x: $T`, or `a: Integer`, an anonymous binder).
    Param { owner: EntityId, index: u16 },
    /// A type of `owner`'s signature that its binders decide (`b: Base(a.Type)`): the expression `node`, folded at
    /// each call once they are known.
    Dependent { owner: EntityId, node: NodeId },
}

/// Every type of the session, interned.
#[derive(Default)]
pub struct TypeTable {
    types: AppendVec<Type>,
    ids: ConcurrentMap<Type, TypeId>,
}

impl TypeTable {
    pub fn intern(&self, ty: Type) -> TypeId {
        if let Some(id) = self.ids.get(&ty) {
            return *id;
        }
        *self
            .ids
            .entry(ty.clone())
            .or_insert_with(|| TypeId::new(checked_index(self.types.push(ty))))
    }

    pub fn get(&self, id: TypeId) -> &Type {
        self.types
            .get(id.index())
            .unwrap_or_else(|| panic!("type {id} was never made"))
    }

    /// The type of types (`type`).
    pub fn type_type(&self) -> TypeId {
        self.intern(Type::Type)
    }

    pub fn error(&self) -> TypeId {
        self.intern(Type::Error)
    }
}
