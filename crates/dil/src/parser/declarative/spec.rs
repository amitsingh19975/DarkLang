//! What a declaratively described op is: its operands, results, constraints and the format it
//! is written in.

use crate::parser::ir::flags::OpFlags;

/// What an operand (or result) type must be.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Constraint {
    Any,
    /// An integer or `index`, or a `vector`/`tensor` of them; `T: integer` counts.
    IntLike,
    /// A float, or a `vector`/`tensor` of floats; `T: float` counts.
    FloatLike,
    /// An `i1`, or a shaped `i1`.
    I1Like,
    /// `index`.
    Index,
    /// `ptr`.
    Ptr,
    /// A `memref` of any shape.
    Memref,
    /// `any`.
    AnyValue,
    /// A type with a size: not a function type, and not one that is unresolved.
    Sized,
    /// A [`Self::Sized`] type that is not an `any` itself: what an `any` can hold.
    Boxable,
}

/// Where the type of an operand or result comes from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TypeRule {
    /// Written in the format: `type($x)`.
    Free,
    /// The same as the named operand or result.
    Same(&'static str),
    /// `i1`, or the shaped type of the named operand with `i1` elements.
    BoolLike(&'static str),
    /// The element type of the named (shaped) operand.
    Element(&'static str),
    /// Always `index`.
    Index,
    /// Always `i1`.
    I1,
    /// Always `ptr`.
    Ptr,
    /// Always `any`.
    AnyTy,
}

/// How many values an operand entry takes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Arity {
    One,
    /// Exactly this many, all with one type (`arith.addi %a, %b : i32`).
    Exactly(usize),
    /// Any number.
    Variadic,
}

#[derive(Debug)]
pub struct OperandSpec {
    pub name: &'static str,
    pub arity: Arity,
    pub constraint: Constraint,
    pub ty: TypeRule,
}

#[derive(Debug)]
pub struct ResultSpec {
    pub name: &'static str,
    pub ty: TypeRule,
    /// What the result type must be, for a type that is written in the format (`TypeRule::Free`).
    pub constraint: Constraint,
}

/// A type that is part of the op's syntax but belongs to no operand or result: it is kept in an
/// attribute (`ptr.offset %p, %n : i32` steps over `i32`s; `any.is %a : any to i32` asks about one).
/// The format names it as `type($name)`, like any other type.
#[derive(Debug)]
pub struct TypeAttrSpec {
    pub name: &'static str,
    /// The attribute that holds the type.
    pub attr: &'static str,
    pub constraint: Constraint,
}

/// A declaratively described op.
///
/// The `format` is a sequence of elements separated by spaces (a missing space is printed as
/// missing):
///
/// | element        | meaning                                                             |
/// |----------------|---------------------------------------------------------------------|
/// | `$name`        | the operand entry `name` (one value, or a comma separated list)    |
/// | `type($name)`  | the type of operand entry or result `name`                         |
/// | `attr-dict`    | an optional `{attributes}` (all attributes but the `hidden` ones)  |
/// | `:` `,` `->` `(` `)` `[` `]` `<` `>` `=` | that token                           |
/// | any word       | that keyword                                                        |
///
/// A `:` followed by `type(...)` elements (with keywords or commas between them) is the op's type
/// clause: `: type($in) to type($out)`.
#[derive(Debug)]
pub struct OpSpec {
    pub name: &'static str,
    pub operands: &'static [OperandSpec],
    pub results: &'static [ResultSpec],
    pub format: &'static str,
    pub flags: OpFlags,
    /// Attributes that are part of the syntax, not shown in `attr-dict`.
    pub hidden: &'static [&'static str],
    /// Types the op names that are neither operand nor result types.
    pub type_attrs: &'static [TypeAttrSpec],
}

/// A dialect that describes (some of) its ops with [`OpSpec`]s.
pub trait Declarative {
    fn spec(&self, name: &str) -> Option<&'static OpSpec>;
}
