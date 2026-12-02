//! The core (frontend-arch.md section 10): a function's checked body with the sugar taken out, what lowering reads. Every
//! node has its type (maybe open in a generic body: lowering makes it concrete per instance) and the source node it came
//! from (for locations); every call names its function. What is gone: names (locals are numbered), operators (calls),
//! `if`/`else if` chains (nested `If`), `&&`/`||` (`If`s), `match` and `is` (tests of tags and payloads in a `Scope`),
//! `for` over a range (a `Counted` loop with its bounds), string literals (a call of the type's `fromString` with the
//! bytes), `#run` and constants (their values), compound assignment (`x = x + v`), `defer` (its statements at each exit).

use std::sync::Arc;

use dark_lang_common::value_store::IdentifierId;

use crate::comptime::value::CtValue;
use crate::ids::{EntityId, FileId, TypeId};
use crate::syntax::NodeId;

/// A node of a function's core.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct CoreId(pub u32);

/// A local of a function's core.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct LocalId(pub u32);

/// A loop or a labeled block of a function's core: what a `break` or `continue` leaves.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct LoopId(pub u32);

/// Contiguous slice range `(start, len)` into one of [`Body`]'s flat pools (`args`, `items`, `fields`),
/// eliminating per-node heap `Box<[T]>` allocations during parallel desugaring.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub struct CoreRange {
    pub start: u32,
    pub len: u32,
}

impl CoreRange {
    pub const EMPTY: CoreRange = CoreRange { start: 0, len: 0 };

    #[inline(always)]
    pub const fn is_empty(self) -> bool {
        self.len == 0
    }

    #[inline(always)]
    pub const fn as_usize_range(self) -> std::ops::Range<usize> {
        self.start as usize..(self.start as usize + self.len as usize)
    }
}

/// A function's core body.
pub struct Body {
    pub file: FileId,
    pub nodes: Vec<Node>,
    pub locals: Vec<Local>,
    /// Flat pool of call arguments indexed by [`CoreRange`].
    pub args: Vec<Arg>,
    /// Flat pool of statement/field/tuple/payload `CoreId` lists indexed by [`CoreRange`].
    pub items: Vec<CoreId>,
    /// Flat pool of `Place` field projection chains indexed by [`CoreRange`].
    pub fields: Vec<IdentifierId>,
    /// The body: a `Block` that returns with `Return`, or a `Return` of the value (an expression body, a computed one).
    pub root: CoreId,
}

impl Body {
    #[inline]
    pub fn node(&self, id: CoreId) -> &Node {
        &self.nodes[id.0 as usize]
    }

    #[inline]
    pub fn local(&self, id: LocalId) -> &Local {
        &self.locals[id.0 as usize]
    }

    #[inline]
    pub fn args(&self, range: CoreRange) -> &[Arg] {
        &self.args[range.as_usize_range()]
    }

    #[inline]
    pub fn items(&self, range: CoreRange) -> &[CoreId] {
        &self.items[range.as_usize_range()]
    }

    #[inline]
    pub fn fields(&self, range: CoreRange) -> &[IdentifierId] {
        &self.fields[range.as_usize_range()]
    }
}

pub struct Local {
    pub ty: TypeId,
    /// Assigned after it is declared (`x = v`, `x += v`, a pattern's binding, passed `inout`): it lives in a slot, not one
    /// SSA value.
    pub assigned: bool,
    /// Where it is declared.
    pub at: NodeId,
}

pub struct Node {
    pub kind: Kind,
    /// Its type: `()` for a statement.
    pub ty: TypeId,
    /// The source node it came from.
    pub at: NodeId,
}

/// A call's argument, in the parameters' order.
#[derive(Clone, Copy, Debug)]
pub enum Arg {
    Value(CoreId),
    /// An `inout` argument: the place itself (the callee reads and writes it).
    Place(Place),
    /// `$U: type`: the type written there, folded per instance.
    Type(NodeId),
}

/// A place assigned to: a local or a parameter, then fields (`p.x.y`).
#[derive(Clone, Copy, Debug)]
pub struct Place {
    pub root: Root,
    pub fields: CoreRange,
    /// The root's type.
    pub ty: TypeId,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Root {
    Local(LocalId),
    /// An `inout` parameter (a slot the caller passed).
    Param(u16),
}

/// What a `Compare` tests (integers by their signedness, `bool`s as integers).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Cmp {
    Eq,
    Le,
    Ge,
}

#[derive(Clone, Debug)]
pub enum Kind {
    /// `()`: no run-time value.
    Unit,
    Int(i128),
    /// A float literal, read at its concrete format (one rounding).
    Real(NodeId),
    Bool(bool),
    /// A value known at compile time, written by its type (`#run`, a constant, a variant with no payload).
    Const(CtValue),
    /// An expression known at compile time per instance (`intSpec(a.Type).bits`): folded with the instance's bindings.
    Fold(NodeId),
    /// Bytes as a `Slice(u8)`: a read-only global.
    Bytes(Arc<[u8]>),
    Local(LocalId),
    Param(u16),
    /// The function `f` called with `args`; its instance comes from the arguments' types and `Arg::Type`s.
    Call { f: EntityId, args: CoreRange },
    /// A struct of its fields in declaration order (a `()` field is a `Unit`).
    Struct(CoreRange),
    Tuple(CoreRange),
    Array(CoreRange),
    Field { base: CoreId, name: IdentifierId },
    /// A tuple's element by its place.
    Element { base: CoreId, index: u32 },
    /// The enum's variant `index` with its payload's values (the node's type is the enum).
    Variant { index: u32, payload: CoreRange },
    /// Whether `value` (an enum) is its variant `index`.
    Is { value: CoreId, index: u32 },
    /// The payload's value `field` of `value`, which is its variant `index` (tested first).
    Payload { value: CoreId, index: u32, field: u32 },
    /// `a == b`, `a <= b`, `a >= b` of integers or `bool`s (a pattern's literal or range).
    Compare { op: Cmp, a: CoreId, b: CoreId },
    Not(CoreId),
    /// `#ir(%x = v, !T = type) -> R { IR }` (the form node): the values and the types it binds.
    Ir { form: NodeId, values: Box<[(IdentifierId, CoreId)]>, types: Box<[(IdentifierId, NodeId)]> },
    /// Statements in order, then the value (none: `()`).
    Block { stmts: CoreRange, value: Option<CoreId> },
    /// A block `break` can leave with a value (`l@ { }`, a `match`): its value is the `break`s'.
    Scope { id: LoopId, body: CoreId },
    Let { local: LocalId, value: CoreId },
    Assign { place: Place, value: CoreId },
    /// `if c { } else { }`: an `else if` is an `If` in the `else`.
    If { cond: CoreId, then: CoreId, otherwise: Option<CoreId> },
    /// `while c { }`, `for { }` (no condition).
    While { id: LoopId, cond: Option<CoreId>, body: CoreId, exits: bool },
    /// `for v in start..end` (`..=`: `inclusive`), counting by `step`: the bounds are read once, before the loop.
    Counted { id: LoopId, var: LocalId, start: CoreId, end: CoreId, step: i128, inclusive: bool, body: CoreId, exits: bool },
    Break { to: LoopId, value: Option<CoreId> },
    Continue(LoopId),
    Return(Option<CoreId>),
    /// Not reached (after an exhaustive `match`'s arms).
    Unreachable,
}
