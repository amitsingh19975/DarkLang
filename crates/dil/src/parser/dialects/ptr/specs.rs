//! The `ptr` ops that a format can say. Everything about them — syntax, conversion, printing,
//! checks — comes from these tables. `ptr.to_memref` stays hand written (see `bridge.rs`): its
//! operand count depends on its result type.

use crate::parser::{
    declarative::{Arity, Constraint, OpSpec, OperandSpec, ResultSpec, TypeAttrSpec, TypeRule},
    ir::flags::OpFlags,
};

const fn one(name: &'static str, constraint: Constraint, ty: TypeRule) -> OperandSpec {
    OperandSpec {
        name,
        arity: Arity::One,
        constraint,
        ty,
    }
}

const ADDRESS: OperandSpec = one("ptr", Constraint::Ptr, TypeRule::Ptr);

const fn result(ty: TypeRule, constraint: Constraint) -> ResultSpec {
    ResultSpec {
        name: "out",
        ty,
        constraint,
    }
}

/// The type an op reads, writes or steps over, kept in the `elem` attribute.
const ELEM: TypeAttrSpec = TypeAttrSpec {
    name: "elem",
    attr: "elem",
    constraint: Constraint::Sized,
};

/// `%p = ptr.null`
static NULL: OpSpec = OpSpec {
    name: "ptr.null",
    operands: &[],
    results: &[result(TypeRule::Ptr, Constraint::Any)],
    format: "attr-dict",
    flags: OpFlags::PURE,
    hidden: &[],
    type_attrs: &[],
};

/// `%v = ptr.load %p : i32`
static LOAD: OpSpec = OpSpec {
    name: "ptr.load",
    operands: &[ADDRESS],
    results: &[result(TypeRule::Free, Constraint::Sized)],
    format: "$ptr attr-dict : type($out)",
    flags: OpFlags::MAY_LOAD.union(OpFlags::MAY_TRAP),
    hidden: &[],
    type_attrs: &[],
};

/// `ptr.store %v, %p : i32`
static STORE: OpSpec = OpSpec {
    name: "ptr.store",
    operands: &[one("value", Constraint::Sized, TypeRule::Free), ADDRESS],
    results: &[],
    format: "$value, $ptr attr-dict : type($value)",
    flags: OpFlags::MAY_STORE.union(OpFlags::MAY_TRAP),
    hidden: &[],
    type_attrs: &[],
};

/// `%q = ptr.offset %p, %n : i32`: the address `%n` values of that type further on.
static OFFSET: OpSpec = OpSpec {
    name: "ptr.offset",
    operands: &[ADDRESS, one("count", Constraint::Index, TypeRule::Index)],
    results: &[result(TypeRule::Ptr, Constraint::Any)],
    format: "$ptr, $count attr-dict : type($elem)",
    flags: OpFlags::PURE,
    hidden: &[],
    type_attrs: &[ELEM],
};

/// `%i = ptr.to_int %p : ptr to i64`
static TO_INT: OpSpec = OpSpec {
    name: "ptr.to_int",
    operands: &[one("in", Constraint::Ptr, TypeRule::Free)],
    results: &[result(TypeRule::Free, Constraint::IntLike)],
    format: "$in attr-dict : type($in) to type($out)",
    flags: OpFlags::PURE,
    hidden: &[],
    type_attrs: &[],
};

/// `%p = ptr.from_int %i : i64 to ptr`
static FROM_INT: OpSpec = OpSpec {
    name: "ptr.from_int",
    operands: &[one("in", Constraint::IntLike, TypeRule::Free)],
    results: &[result(TypeRule::Free, Constraint::Ptr)],
    format: "$in attr-dict : type($in) to type($out)",
    flags: OpFlags::PURE,
    hidden: &[],
    type_attrs: &[],
};

/// `%p = ptr.from_memref %m : memref<4xi32> to ptr`: the address of the first element.
static FROM_MEMREF: OpSpec = OpSpec {
    name: "ptr.from_memref",
    operands: &[one("in", Constraint::Memref, TypeRule::Free)],
    results: &[result(TypeRule::Free, Constraint::Ptr)],
    format: "$in attr-dict : type($in) to type($out)",
    flags: OpFlags::PURE,
    hidden: &[],
    type_attrs: &[],
};

/// `%p = ptr.alloca %bytes`: room in the frame of the function, freed when it returns. Only the
/// lowering of `memref.alloca` makes one: a front end writes `memref`.
static ALLOCA: OpSpec = OpSpec {
    name: "ptr.alloca",
    operands: &[one("bytes", Constraint::Index, TypeRule::Index)],
    results: &[result(TypeRule::Ptr, Constraint::Any)],
    format: "$bytes attr-dict",
    flags: OpFlags::empty(),
    hidden: &[],
    type_attrs: &[],
};

/// `%old = ptr.atomic_rmw %v, %p {kind = "addf"} : f32`: the value there is combined with `%v` in one indivisible step.
static ATOMIC_RMW: OpSpec = OpSpec {
    name: "ptr.atomic_rmw",
    operands: &[one("value", Constraint::Sized, TypeRule::Free), ADDRESS],
    results: &[ResultSpec {
        name: "out",
        ty: TypeRule::Same("value"),
        constraint: Constraint::Any,
    }],
    format: "$value, $ptr attr-dict : type($value)",
    flags: OpFlags::MAY_LOAD
        .union(OpFlags::MAY_STORE)
        .union(OpFlags::MAY_TRAP),
    hidden: &[],
    type_attrs: &[],
};

/// `%old, %ok = ptr.atomic_cas %p, %expected, %new : f32`: if the value there is `%expected` (bit for bit), it becomes
/// `%new`. What was there comes back either way, and `%ok` says whether the swap happened.
static ATOMIC_CAS: OpSpec = OpSpec {
    name: "ptr.atomic_cas",
    operands: &[
        ADDRESS,
        one("expected", Constraint::Sized, TypeRule::Free),
        one("new", Constraint::Sized, TypeRule::Same("expected")),
    ],
    results: &[
        ResultSpec {
            name: "old",
            ty: TypeRule::Same("expected"),
            constraint: Constraint::Any,
        },
        ResultSpec {
            name: "ok",
            ty: TypeRule::I1,
            constraint: Constraint::Any,
        },
    ],
    format: "$ptr, $expected, $new attr-dict : type($expected)",
    flags: OpFlags::MAY_LOAD
        .union(OpFlags::MAY_STORE)
        .union(OpFlags::MAY_TRAP),
    hidden: &[],
    type_attrs: &[],
};

pub(super) static ALL: &[&OpSpec] = &[
    &ATOMIC_CAS,
    &ATOMIC_RMW,
    &ALLOCA,
    &NULL,
    &LOAD,
    &STORE,
    &OFFSET,
    &TO_INT,
    &FROM_INT,
    &FROM_MEMREF,
];

pub(super) fn find(name: &str) -> Option<&'static OpSpec> {
    ALL.iter().copied().find(|s| s.name == name)
}
