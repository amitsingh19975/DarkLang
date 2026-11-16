//! `emitc` run as what it describes: C arithmetic, variables and control flow. The expressions are `arith` (`emitc.add` is `addi` or `addf` by its type,
//! `emitc.cmp` a comparison, `emitc.conditional` a select), `emitc.constant` a constant, and a variable is a memref of no dimensions: `!emitc.lvalue<T>` is
//! `memref<T>`, `emitc.variable` allocates it, `emitc.load` and `emitc.assign` read and write it, and `emitc.add_assign` and its kin read, compute and write.
//! `!emitc.size_t`, `ssize_t` and `ptrdiff_t` are `index`; `!emitc.array<2x3xi32>` is `memref<2x3xi32>` and `emitc.subscript` of it names an element, which
//! `load`, `assign` and the compound assignments read and write (a subscript used any other way is not lowered).
//!
//! The structure of C: `emitc.if` (with `else`), `emitc.for`, `emitc.do … while`, `emitc.switch` (the `cases` and a region for each, `default` first) run their
//! regions as written (a condition is a trip count of one or none), `emitc.func` is a function, `emitc.return` returns, `emitc.call` is a call,
//! `emitc.call_opaque` of a C math function (`sqrt`, `sqrtf`, `fabs`, `sin`, `cos`, `exp`, `log`, `pow`, `floor`, `ceil`, `abs`, `fmax`, `fmin`) is the `math` op, `emitc.literal`
//! of a number or of `M_PI`, `M_E`… is that constant, `emitc.expression` is its region where it stands, and `emitc.file` is its body in the module. What only
//! says something about the text of the C (`include`, `verbatim`, `declare_func`) does nothing here.
//!
//! `emitc.pre_increment`, `post_increment`, `pre_decrement` and `post_decrement` read a variable (or a subscripted element), step it by 1 and write it, and give the value after (`pre`) or
//! before (`post`). `emitc.global` is a `memref.global` (a scalar of type `T` is a buffer of no dimensions, an array stays the array; `extern`, `static` and `const` say how the C is
//! linked and change nothing here) and `emitc.get_global` is its `memref.get_global`. `!emitc.ptr<T>` is the buffer of the variable it points to, as `!emitc.lvalue<T>` is, so
//! `emitc.address_of` of a variable and `emitc.dereference` are the buffer itself: a pointer to a variable can be passed to a function that reads and writes through it.
//!
//! What has no meaning without the memory of C: a pointer is no address here, so pointer arithmetic (`emitc.add` of a pointer and an integer), `address_of` an array element, a pointer
//! compared or cast to an integer, `member` and `member_of_ptr` and `member_call_opaque` (they name a field or method of a C `struct` or C++ class that is only a name in `!emitc.opaque<"…">`:
//! the layout is the C compiler's, which is not here), `emitc.class` with its `field`s and `get_field` (an object is a block of memory that a caller makes and passes in, and nothing
//! here says where) and the opaque types themselves. `emitc.address_of` of an element is left unlowered (`E161`), as are these.
//!
//! The ops are written in the generic form (`"emitc.add"(%a, %b) : (i32, i32) -> i32`), which MLIR takes as it is; `if`, `for`, `func`, `return`, `yield`,
//! `call`, `call_opaque`, `literal`, `file`, `include`, `verbatim` have their own syntax:
//!
//! ```text
//! emitc.for %i = %lb to %ub step %s : index { … }          emitc.if %c { … } else { … }
//! emitc.func @f(%a: i32) -> i32 { emitc.return %a : i32 }    %r = emitc.call @f(%x) : (i32) -> i32
//! %p = emitc.literal "M_PI" : f32                            %s = emitc.call_opaque "sqrtf"(%x) : (f32) -> f32
//! ```

use crate::lexer::tokens::IrTokenKind::*;
use crate::parser::{
    convert::dialect::{ConvertResult, OpConv},
    cst::{dialect::CstParserResult, node::NodeKind, parser::Parser},
    ir::{
        flags::OpFlags,
        attr::AttrValue,
        dialect::dialect::Builtin,
        ids::{AttrId, OpId, TypeId, ValueId},
        loc::TokenSpanIndex,
        types::{FloatKind, Type},
    },
    rewrite::{OpSpec, PatternSet, Rewriter},
};

use super::Hooks;

const LOWERED: &[&str] = &[
    "emitc.add", "emitc.sub", "emitc.mul", "emitc.div", "emitc.rem", "emitc.bitwise_and", "emitc.bitwise_or", "emitc.bitwise_xor", "emitc.bitwise_not",
    "emitc.bitwise_left_shift", "emitc.bitwise_right_shift", "emitc.logical_and", "emitc.logical_or", "emitc.logical_not", "emitc.unary_minus",
    "emitc.unary_plus", "emitc.cast", "emitc.cmp", "emitc.conditional", "emitc.constant", "emitc.variable", "emitc.load", "emitc.assign",
    "emitc.add_assign", "emitc.div_assign", "emitc.mul_assign", "emitc.rem_assign", "emitc.sub_assign", "emitc.if", "emitc.for", "emitc.do", "emitc.switch",
    "emitc.return", "emitc.yield", "emitc.call", "emitc.call_opaque", "emitc.literal", "emitc.expression", "emitc.file", "emitc.include", "emitc.verbatim",
    "emitc.declare_func", "emitc.subscript", "emitc.pre_increment", "emitc.post_increment", "emitc.pre_decrement", "emitc.post_decrement", "emitc.global",
    "emitc.get_global", "emitc.address_of", "emitc.dereference",
];

pub(super) fn hooks() -> Hooks {
    Hooks {
        parse: Some(parse),
        convert: Some(convert),
        lower: Some(("arith", patterns)),
        exec: None,
        lowered: LOWERED,
        types: Some((&["emitc.lvalue", "emitc.ptr", "emitc.size_t", "emitc.ssize_t", "emitc.ptrdiff_t", "emitc.array"], builtin)),
    }
}

fn builtin(name: &str, params: &[TypeId], text: &str) -> Option<Builtin> {
    match name {
        "emitc.size_t" | "emitc.ssize_t" | "emitc.ptrdiff_t" => Some(Builtin::New(Type::Index)),
        // `<2x3xi32>`
        "emitc.array" => {
            let inner = text.strip_prefix('<')?.strip_suffix('>')?;
            let mut parts: Vec<&str> = inner.split('x').collect();
            let elem = match parts.pop()? {
                "index" => Type::Index,
                "f16" => Type::Float(FloatKind::F16),
                "bf16" => Type::Float(FloatKind::BF16),
                "f32" => Type::Float(FloatKind::F32),
                "f64" => Type::Float(FloatKind::F64),
                i if i.starts_with(['i', 'u']) => Type::Integer(i.get(1..)?.parse().ok()?),
                _ => return None,
            };
            let dims: Vec<u64> = parts.iter().map(|d| d.trim().parse().ok()).collect::<Option<_>>()?;
            Some(Builtin::Shaped(elem, dims))
        }
        // a pointer to a variable is the variable's buffer: `address_of` and `dereference` change nothing
        "emitc.lvalue" | "emitc.ptr" => params.first().map(|&elem| Builtin::New(Type::Memref { elem, dims: smallvec::SmallVec::new(), attrs: AttrId::INVALID })),
        _ => None,
    }
}

type Rw<'a, 'b> = Rewriter<'a, 'b>;

fn is_float(rw: &Rw, ty: TypeId) -> bool {
    matches!(rw.ctx().get_type(ty.base()), Some(Type::Float(_)))
}

fn int_bits(rw: &Rw, ty: TypeId) -> Option<u32> {
    match rw.ctx().get_type(ty.base())? {
        Type::Integer(n) => Some(*n),
        Type::Index => Some(64),
        _ => None,
    }
}

fn arithmetic(rw: &mut Rw, op: OpId, float_op: &'static str, int_op: &'static str) -> Option<()> {
    let [a, b] = rw.operands::<2>(op)?;
    let ty = rw.module().value(a).ty;
    let name = if is_float(rw, ty) { float_op } else { int_op };
    if name.is_empty() {
        return None;
    }
    rw.replace_with(op, OpSpec::new(name).operands(&[a, b]).result(ty))
}

fn all_ones(rw: &mut Rw, op: OpId, ty: TypeId) -> ValueId {
    let id = rw.module().intern_int(-1);
    let inner = rw.ctx().intern_attr(AttrValue::Int(id, TokenSpanIndex::INVALID));
    let typed = rw.ctx().intern_attr(AttrValue::Typed { value: inner, ty, span: TokenSpanIndex::INVALID });
    rw.constant(op, typed, ty)
}

/// The scalar a variable holds, read, combined with `value`, and written back.
fn compound(rw: &mut Rw, op: OpId, float_op: &'static str, int_op: &'static str) -> Option<()> {
    let [var, value] = rw.operands::<2>(op)?;
    let Some(Type::Memref { elem, .. }) = rw.ctx().get_type(rw.module().value(var).ty.base()).cloned() else { return None };
    if let Some(at) = element(rw, var) {
        let array = at[0];
        let Some(Type::Memref { elem, .. }) = rw.ctx().get_type(rw.module().value(array).ty.base()).cloned() else { return None };
        let old = rw.create_before(op, OpSpec::new("memref.load").operands(&at).result(elem));
        let old = rw.results(old)[0];
        let name = if is_float(rw, elem) { float_op } else { int_op };
        let new = rw.create_before(op, OpSpec::new(name).operands(&[old, value]).result(elem));
        let mut args = vec![rw.results(new)[0]];
        args.extend(&at);
        return rw.replace_with(op, OpSpec::new("memref.store").operands(&args));
    }
    let old = rw.create_before(op, OpSpec::new("memref.load").operand(var).result(elem));
    let old = rw.results(old)[0];
    let name = if is_float(rw, elem) { float_op } else { int_op };
    let new = rw.create_before(op, OpSpec::new(name).operands(&[old, value]).result(elem));
    let new = rw.results(new)[0];
    rw.replace_with(op, OpSpec::new("memref.store").operands(&[new, var]))
}

/// `++x`, `x++`, `--x` and `x--` on a variable or an element: the variable is read, stepped by 1 and written; the result is the value before (`post`) or after.
fn step(rw: &mut Rw, op: OpId, float_op: &'static str, int_op: &'static str, post: bool) -> Option<()> {
    let [var] = rw.operands::<1>(op)?;
    let place = element(rw, var);
    let cell = place.as_ref().map_or(var, |at| at[0]);
    let Some(Type::Memref { elem, .. }) = rw.ctx().get_type(rw.module().value(cell).ty.base()).cloned() else { return None };
    let load = match &place {
        Some(at) => OpSpec::new("memref.load").operands(at).result(elem),
        None => OpSpec::new("memref.load").operand(var).result(elem),
    };
    let old = rw.create_before(op, load);
    let old = rw.results(old)[0];
    let float = is_float(rw, elem);
    let id = rw.module().intern_int(1);
    let inner = rw.ctx().intern_attr(AttrValue::Int(id, TokenSpanIndex::INVALID));
    let one = if float {
        // a float is stepped by 1.0: an integer one, converted
        let i64t = rw.ctx().intern_type(Type::Integer(64));
        let typed = rw.ctx().intern_attr(AttrValue::Typed { value: inner, ty: i64t, span: TokenSpanIndex::INVALID });
        let c = rw.constant(op, typed, i64t);
        let f = rw.create_before(op, OpSpec::new("arith.sitofp").operand(c).result(elem));
        rw.results(f)[0]
    } else {
        let typed = rw.ctx().intern_attr(AttrValue::Typed { value: inner, ty: elem, span: TokenSpanIndex::INVALID });
        rw.constant(op, typed, elem)
    };
    let name = if float { float_op } else { int_op };
    let new = rw.create_before(op, OpSpec::new(name).operands(&[old, one]).result(elem));
    let new = rw.results(new)[0];
    let store = match &place {
        Some(at) => {
            let mut args = vec![new];
            args.extend(at);
            OpSpec::new("memref.store").operands(&args)
        }
        None => OpSpec::new("memref.store").operands(&[new, var]),
    };
    rw.create_before(op, store);
    rw.replace(op, &[if post { old } else { new }])
}

/// The bytes of a scalar constant, the initial value of a global of a scalar type.
fn scalar_initial(rw: &mut Rw, value: &AttrValue, ty: TypeId) -> Option<AttrId> {
    use crate::parser::ir::attr::{DenseData, ElemKind};
    let inner = match value {
        AttrValue::Typed { value, .. } => rw.ctx().get_attr(*value)?.clone(),
        other => other.clone(),
    };
    let (bytes, kind, bits) = match (rw.ctx().get_type(ty.base())?, inner) {
        (Type::Integer(w), AttrValue::Int(id, _)) => {
            let n = rw.module().integer(id)?.to_i128()?;
            (n.to_le_bytes()[..(*w as usize).div_ceil(8)].to_vec(), ElemKind::Int, *w)
        }
        (Type::Index, AttrValue::Int(id, _)) => (rw.module().integer(id)?.to_i128()?.to_le_bytes()[..8].to_vec(), ElemKind::Int, 64),
        (Type::Float(k), AttrValue::Real(id, _)) => {
            let real = rw.module().buf.value_store.get_real(&id);
            let f: f64 = real.to_string().replace(' ', "").parse().ok()?;
            match k.width() {
                32 => ((f as f32).to_le_bytes().to_vec(), ElemKind::Float, 32),
                64 => (f.to_le_bytes().to_vec(), ElemKind::Float, 64),
                _ => return None,
            }
        }
        _ => return None,
    };
    let tensor = rw.ctx().intern_type(Type::Tensor { elem: ty, dims: smallvec::SmallVec::new(), attrs: AttrId::INVALID });
    let blob = rw.ctx().intern_blob(bytes);
    Some(rw.ctx().intern_attr(AttrValue::Dense { ty: tensor, data: DenseData::Packed { kind, bits, count: 1, blob }, span: TokenSpanIndex::INVALID }))
}

fn patterns(set: &mut PatternSet) {
    structure(set);
    for (name, f, i, post) in [
        ("emitc.pre_increment", "arith.addf", "arith.addi", false),
        ("emitc.post_increment", "arith.addf", "arith.addi", true),
        ("emitc.pre_decrement", "arith.subf", "arith.subi", false),
        ("emitc.post_decrement", "arith.subf", "arith.subi", true),
    ] {
        set.on(name).named("emitc-to-arith").run(move |rw, op| step(rw, op, f, i, post));
    }
    // a pointer to a variable is its buffer
    set.on("emitc.address_of").named("emitc-to-arith").run(|rw, op| {
        let [var] = rw.operands::<1>(op)?;
        if element(rw, var).is_some() || rw.module().value(var).ty != rw.module().value(*rw.results(op).first()?).ty {
            return None;
        }
        rw.replace(op, &[var])
    });
    set.on("emitc.dereference").named("emitc-to-arith").run(|rw, op| {
        let [pointer] = rw.operands::<1>(op)?;
        if rw.module().value(pointer).ty != rw.module().value(*rw.results(op).first()?).ty {
            return None;
        }
        rw.replace(op, &[pointer])
    });
    // a global is a `memref.global` of the variable's buffer type (an array stays the array), `get_global` its address
    set.on("emitc.global").named("emitc-to-arith").run(|rw, op| {
        let ty = match rw.m().attr(op, "type")? {
            AttrValue::Type(t, _) => *t,
            _ => return None,
        };
        let initial = rw.m().attr(op, "initial_value").cloned();
        let (cell, initial) = match rw.ctx().get_type(ty.base())? {
            Type::Memref { .. } => (ty, initial.map(|v| rw.ctx().intern_attr(v))),
            _ => {
                let cell = rw.ctx().intern_type(Type::Memref { elem: ty, dims: smallvec::SmallVec::new(), attrs: AttrId::INVALID });
                let initial = match initial {
                    Some(v) => Some(scalar_initial(rw, &v, ty)?),
                    None => None,
                };
                (cell, initial)
            }
        };
        let type_attr = rw.ctx().intern_attr(AttrValue::Type(cell, TokenSpanIndex::INVALID));
        let vis = rw.module().intern_string("private");
        let vis = rw.ctx().intern_attr(AttrValue::Str(vis, TokenSpanIndex::INVALID));
        rw.modify(op, |m| {
            m.rename("memref.global");
            m.set_attr("type", type_attr);
            m.set_attr("sym_visibility", vis);
            m.remove_attr("initial_value");
            m.remove_attr("extern_specifier");
            m.remove_attr("static_specifier");
            m.remove_attr("const_specifier");
            if let Some(v) = initial {
                m.set_attr("initial_value", v);
            }
        })
    });
    set.on("emitc.get_global").named("emitc-to-arith").run(|rw, op| rw.modify(op, |m| m.rename("memref.get_global")));
    for (name, f, i) in [
        ("emitc.add", "arith.addf", "arith.addi"),
        ("emitc.sub", "arith.subf", "arith.subi"),
        ("emitc.mul", "arith.mulf", "arith.muli"),
        ("emitc.div", "arith.divf", "arith.divsi"),
        ("emitc.rem", "arith.remf", "arith.remsi"),
        ("emitc.bitwise_and", "", "arith.andi"),
        ("emitc.bitwise_or", "", "arith.ori"),
        ("emitc.bitwise_xor", "", "arith.xori"),
        ("emitc.bitwise_left_shift", "", "arith.shli"),
        ("emitc.bitwise_right_shift", "", "arith.shrsi"),
        ("emitc.logical_and", "", "arith.andi"),
        ("emitc.logical_or", "", "arith.ori"),
    ] {
        set.on(name).named("emitc-to-arith").run(move |rw, op| arithmetic(rw, op, f, i));
    }
    for (name, f, i) in [
        ("emitc.add_assign", "arith.addf", "arith.addi"),
        ("emitc.sub_assign", "arith.subf", "arith.subi"),
        ("emitc.mul_assign", "arith.mulf", "arith.muli"),
        ("emitc.div_assign", "arith.divf", "arith.divsi"),
        ("emitc.rem_assign", "arith.remf", "arith.remsi"),
    ] {
        set.on(name).named("emitc-to-arith").run(move |rw, op| compound(rw, op, f, i));
    }
    for name in ["emitc.bitwise_not", "emitc.logical_not"] {
        set.on(name).named("emitc-to-arith").run(|rw, op| {
            let [x] = rw.operands::<1>(op)?;
            let ty = rw.module().value(x).ty;
            let ones = all_ones(rw, op, ty);
            rw.replace_with(op, OpSpec::new("arith.xori").operands(&[x, ones]).result(ty))
        });
    }
    set.on("emitc.unary_plus").named("emitc-to-arith").run(|rw, op| {
        let [x] = rw.operands::<1>(op)?;
        rw.replace(op, &[x])
    });
    set.on("emitc.unary_minus").named("emitc-to-arith").run(|rw, op| {
        let [x] = rw.operands::<1>(op)?;
        let ty = rw.module().value(x).ty;
        if is_float(rw, ty) {
            return rw.replace_with(op, OpSpec::new("arith.negf").operand(x).result(ty));
        }
        let id = rw.module().intern_int(0);
        let inner = rw.ctx().intern_attr(AttrValue::Int(id, TokenSpanIndex::INVALID));
        let typed = rw.ctx().intern_attr(AttrValue::Typed { value: inner, ty, span: TokenSpanIndex::INVALID });
        let zero = rw.constant(op, typed, ty);
        rw.replace_with(op, OpSpec::new("arith.subi").operands(&[zero, x]).result(ty))
    });
    set.on("emitc.cast").named("emitc-to-arith").run(|rw, op| {
        let [x] = rw.operands::<1>(op)?;
        let (from, to) = (rw.module().value(x).ty, rw.module().value(*rw.results(op).first()?).ty);
        if from == to {
            return rw.replace(op, &[x]);
        }
        let name = match (is_float(rw, from), is_float(rw, to)) {
            (true, true) => {
                let (a, b) = match (rw.ctx().get_type(from.base())?, rw.ctx().get_type(to.base())?) {
                    (Type::Float(a), Type::Float(b)) => (a.width(), b.width()),
                    _ => return None,
                };
                if b > a { "arith.extf" } else { "arith.truncf" }
            }
            (false, true) => "arith.sitofp",
            (true, false) => "arith.fptosi",
            (false, false) => {
                let (a, b) = (int_bits(rw, from)?, int_bits(rw, to)?);
                match (rw.ctx().get_type(from.base())?, rw.ctx().get_type(to.base())?) {
                    (Type::Index, _) | (_, Type::Index) => "arith.index_cast",
                    _ if b > a => "arith.extsi",
                    _ => "arith.trunci",
                }
            }
        };
        rw.replace_with(op, OpSpec::new(name).operand(x).result(to))
    });
    set.on("emitc.conditional").named("emitc-to-arith").run(|rw, op| {
        let [c, a, b] = rw.operands::<3>(op)?;
        let ty = rw.module().value(a).ty;
        rw.replace_with(op, OpSpec::new("arith.select").operands(&[c, a, b]).result(ty))
    });
    // `predicate`: 0 eq, 1 ne, 2 lt, 3 le, 4 gt, 5 ge
    set.on("emitc.cmp").named("emitc-to-arith").run(|rw, op| {
        let [a, b] = rw.operands::<2>(op)?;
        let ty = rw.module().value(a).ty;
        let n = rw.m().int_attr(op, "predicate")?.to_i64()?;
        let float = is_float(rw, ty);
        let word = match (n, float) {
            (0, true) => "oeq",
            (1, true) => "one",
            (2, true) => "olt",
            (3, true) => "ole",
            (4, true) => "ogt",
            (5, true) => "oge",
            (0, false) => "eq",
            (1, false) => "ne",
            (2, false) => "slt",
            (3, false) => "sle",
            (4, false) => "sgt",
            (5, false) => "sge",
            _ => return None,
        };
        let i1 = rw.ctx().intern_type(Type::Integer(1));
        let text = rw.module().intern_string(word);
        let p = rw.ctx().intern_attr(AttrValue::Str(text, TokenSpanIndex::INVALID));
        rw.replace_with(op, OpSpec::new(if float { "arith.cmpf" } else { "arith.cmpi" }).operands(&[a, b]).result(i1).attr("predicate", p))
    });
    set.on("emitc.constant").named("emitc-to-arith").run(|rw, op| {
        let value = rw.m().attr(op, "value")?.clone();
        let ty = rw.module().value(*rw.results(op).first()?).ty;
        let attr = rw.ctx().intern_attr(value);
        rw.replace_with(op, OpSpec::new("arith.constant").result(ty).attr("value", attr))
    });
    // a variable is a buffer of one element
    set.on("emitc.variable").named("emitc-to-arith").run(|rw, op| {
        let ty = rw.module().value(*rw.results(op).first()?).ty;
        let initial = rw.m().attr(op, "value").cloned();
        let made = rw.create_before(op, OpSpec::new("memref.alloca").result(ty));
        let var = rw.results(made)[0];
        if let (Some(value), Some(Type::Memref { elem, dims, .. })) = (initial, rw.ctx().get_type(ty.base()).cloned()) {
            // `value = 0 : i32` is a literal of the element type; an opaque initializer is not a value
            if dims.is_empty() && matches!(value, AttrValue::Int(..) | AttrValue::Real(..) | AttrValue::Bool(..) | AttrValue::Typed { .. }) {
                let attr = rw.ctx().intern_attr(value);
                let c = rw.constant(op, attr, elem);
                rw.create_before(op, OpSpec::new("memref.store").operands(&[c, var]));
            }
        }
        rw.replace(op, &[var])
    });
    set.on("emitc.load").named("emitc-to-arith").run(|rw, op| {
        let [var] = rw.operands::<1>(op)?;
        let ty = rw.module().value(*rw.results(op).first()?).ty;
        if let Some(at) = element(rw, var) {
            return rw.replace_with(op, OpSpec::new("memref.load").operands(&at).result(ty));
        }
        rw.replace_with(op, OpSpec::new("memref.load").operand(var).result(ty))
    });
    set.on("emitc.assign").named("emitc-to-arith").run(|rw, op| {
        let [var, value] = rw.operands::<2>(op)?;
        if let Some(at) = element(rw, var) {
            let mut args = vec![value];
            args.extend(&at);
            return rw.replace_with(op, OpSpec::new("memref.store").operands(&args));
        }
        rw.replace_with(op, OpSpec::new("memref.store").operands(&[value, var]))
    });
}

fn is_type_node(kind: NodeKind) -> bool {
    matches!(kind, NodeKind::BuiltinType | NodeKind::Type | NodeKind::TypeRef | NodeKind::FuncType)
}

fn parse(p: &mut Parser, name: &str) -> CstParserResult {
    match name {
        // `emitc.if %c { … } else { … }`
        "emitc.if" => {
            p.value_use();
            p.region();
            if p.opt_keyword("else") {
                p.region();
            }
            p.opt_attr_dict();
        }
        // `emitc.for %i = %lb to %ub step %s : index { … }`
        "emitc.for" => {
            let m = p.start();
            p.value_def();
            m.complete(p, NodeKind::ParamList);
            p.expect(Eq);
            p.value_use();
            p.expect_kw("to");
            p.value_use();
            p.expect_kw("step");
            p.value_use();
            if p.at(Colon) {
                p.colon_type();
            }
            p.region();
            p.opt_attr_dict();
        }
        "emitc.yield" | "emitc.return" => {
            p.operands();
            p.opt_attr_dict();
            if p.at(Colon) {
                p.colon_types();
            }
        }
        // `emitc.func @name(%a: T, …) -> T { … }`
        "emitc.func" => {
            p.symbol_ref();
            let m = p.start();
            if p.expect(LParen) {
                p.delimited(RParen, Some(Comma), |p| {
                    let item = p.start();
                    p.value_def();
                    if p.expect(Colon) {
                        p.ty();
                    }
                    item.complete(p, NodeKind::ParamItem);
                });
            }
            m.complete(p, NodeKind::ParamList);
            if p.eat(Arrow) {
                let m = p.start();
                p.types();
                m.complete(p, NodeKind::Field);
            }
            p.opt_attributes();
            p.region();
        }
        "emitc.call" => {
            p.symbol_ref();
            p.operands_in(LParen, RParen);
            p.opt_attr_dict();
            p.colon_type();
        }
        // `emitc.call_opaque "sqrtf"(%x) : (f32) -> f32`
        "emitc.call_opaque" => {
            p.attr_value_untyped();
            p.operands_in(LParen, RParen);
            p.opt_attr_dict();
            p.colon_type();
        }
        // `emitc.subscript %a[%i, %j] : (!emitc.array<2x3xf32>, index, index) -> !emitc.lvalue<f32>`
        "emitc.subscript" => {
            p.value_use();
            p.operands_in(LBracket, RBracket);
            p.opt_attr_dict();
            p.colon_type();
        }
        // `emitc.literal "M_PI" : f32`
        "emitc.literal" => {
            p.attr_value_untyped();
            p.opt_attr_dict();
            p.colon_type();
        }
        "emitc.include" | "emitc.declare_func" => {
            p.attr_value_untyped();
            p.opt_attr_dict();
        }
        "emitc.verbatim" => {
            p.attr_value_untyped();
            if p.opt_keyword("args") {
                p.operands();
                if p.at(Colon) {
                    p.colon_types();
                }
            }
            p.opt_attr_dict();
        }
        // `emitc.file "name" { … }`
        "emitc.file" => {
            p.attr_value_untyped();
            p.opt_attr_dict();
            p.region();
        }
        _ => return CstParserResult::Skip,
    }
    CstParserResult::Success
}

fn convert(cx: &mut OpConv<'_, '_>, name: &str) -> ConvertResult {
    let index = cx.intern_type(Type::Index);
    match name {
        "emitc.if" => {
            if let Some(u) = cx.find(NodeKind::ValueUse) {
                let i1 = cx.intern_type(Type::Integer(1));
                cx.operand(u, Some(i1));
            }
            for r in cx.find_all(NodeKind::Region) {
                let r = cx.region(r);
                cx.ensure_terminator(r, "emitc.yield");
            }
            cx.results(&[]);
        }
        "emitc.for" => {
            let uses = cx.find_all(NodeKind::ValueUse);
            let ty = cx.colon_type().unwrap_or(index);
            for u in uses {
                cx.operand(u, Some(ty));
            }
            let var: String = cx.find(NodeKind::ParamList).and_then(|l| cx.find_in(l, NodeKind::ValueDef)).map(|d| cx.tokens_of(d).iter().skip(1).map(|&t| cx.token_text(t)).collect()).unwrap_or_default();
            if let Some(r) = cx.find(NodeKind::Region) {
                let r = cx.region_with(r, crate::parser::ir::op::RegionKind::SsaCfg, &[(var, ty)]);
                cx.ensure_terminator(r, "emitc.yield");
            }
            cx.results(&[]);
        }
        "emitc.yield" | "emitc.return" => {
            let mut types = Vec::new();
            for n in cx.nodes() {
                if cx.kind(n) == NodeKind::TypeSign {
                    if let Some(l) = cx.find_in(n, NodeKind::ExprList) {
                        types = cx.types(l);
                    }
                }
            }
            if let Some(list) = cx.find(NodeKind::OperandList) {
                let uses: Vec<_> = cx.children(list).into_iter().filter(|&n| cx.kind(n) == NodeKind::ValueUse).collect();
                for (k, u) in uses.into_iter().enumerate() {
                    cx.operand(u, types.get(k).copied());
                }
            }
            cx.results(&[]);
            cx.add_flags(OpFlags::TERMINATOR);
            return ConvertResult::Success;
        }
        "emitc.func" => {
            let Some(sym) = cx.find(NodeKind::SymboldRef) else { return ConvertResult::Success };
            let Some(name_node) = cx.find_in(sym, NodeKind::Name) else { return ConvertResult::Success };
            let sym_name = cx.name_text(name_node);
            let at = cx.at_node(name_node);
            cx.set_sym_name_at(&sym_name, at);
            let sym_attr = cx.str_attr(&sym_name);
            let mut inputs: smallvec::SmallVec<[TypeId; 1]> = smallvec::SmallVec::new();
            let mut named: Vec<(String, TypeId)> = Vec::new();
            if let Some(list) = cx.find(NodeKind::ParamList) {
                for item in cx.children(list) {
                    if cx.kind(item) != NodeKind::ParamItem {
                        continue;
                    }
                    let ty = cx.children(item).iter().copied().find(|&n| is_type_node(cx.kind(n))).map(|n| cx.ty(n)).unwrap_or(TypeId::POISON);
                    inputs.push(ty);
                    if let Some(def) = cx.find_in(item, NodeKind::ValueDef) {
                        named.push((cx.tokens_of(def).iter().skip(1).map(|&t| cx.token_text(t)).collect(), ty));
                    }
                }
            }
            let mut outputs: smallvec::SmallVec<[TypeId; 1]> = smallvec::SmallVec::new();
            if let Some(f) = cx.find(NodeKind::Field) {
                for n in cx.children(f) {
                    if cx.kind(n) == NodeKind::ExprList {
                        outputs.extend(cx.types(n));
                    } else if is_type_node(cx.kind(n)) {
                        outputs.push(cx.ty(n));
                    }
                }
            }
            let func_ty = cx.intern_type(Type::Func(crate::parser::ir::types::TypeSig { inputs, outputs }));
            let ty_attr = cx.type_attr(func_ty);
            cx.set_attrs(&[("sym_name", sym_attr), ("function_type", ty_attr)]);
            if let Some(region) = cx.find(NodeKind::Region) {
                let r = cx.region_with(region, crate::parser::ir::op::RegionKind::SsaCfg, &named);
                cx.ensure_terminator(r, "emitc.return");
            }
            cx.results(&[]);
            cx.rename("func.func");
            return ConvertResult::Success;
        }
        "emitc.call" | "emitc.call_opaque" => {
            let sig = cx.colon_type().and_then(|t| cx.type_of(t));
            let Some(Type::Func(sig)) = sig else {
                let at = cx.at();
                cx.unsupported(at, "an `emitc` call without `: (inputs) -> results`");
                return ConvertResult::Success;
            };
            if name == "emitc.call" {
                if let Some(callee) = cx.find(NodeKind::SymboldRef) {
                    let callee = cx.attr(callee);
                    cx.set_attr("callee", callee);
                }
            } else if let Some(node) = cx.find(NodeKind::AttrValue) {
                let callee = cx.attr(node);
                cx.set_attr("callee", callee);
            }
            if let Some(list) = cx.find(NodeKind::OperandList) {
                let uses: Vec<_> = cx.children(list).into_iter().filter(|&n| cx.kind(n) == NodeKind::ValueUse).collect();
                for (k, u) in uses.into_iter().enumerate() {
                    cx.operand(u, sig.inputs.get(k).copied());
                }
            }
            cx.results(&sig.outputs);
            if name == "emitc.call" {
                cx.rename("func.call");
            }
        }
        "emitc.subscript" => {
            let sig = cx.colon_type().and_then(|t| cx.type_of(t));
            let Some(Type::Func(sig)) = sig else {
                let at = cx.at();
                cx.unsupported(at, "an `emitc.subscript` without `: (inputs) -> result`");
                return ConvertResult::Success;
            };
            if let Some(u) = cx.find(NodeKind::ValueUse) {
                cx.operand(u, sig.inputs.first().copied());
            }
            if let Some(list) = cx.find(NodeKind::OperandList) {
                let uses: Vec<_> = cx.children(list).into_iter().filter(|&n| cx.kind(n) == NodeKind::ValueUse).collect();
                for (k, u) in uses.into_iter().enumerate() {
                    cx.operand(u, sig.inputs.get(k + 1).copied());
                }
            }
            cx.results(&sig.outputs);
            cx.add_flags(OpFlags::PURE);
        }
        "emitc.literal" => {
            let ty = cx.colon_type();
            if let Some(node) = cx.find(NodeKind::AttrValue) {
                let value = cx.attr(node);
                cx.set_attr("value", value);
            }
            cx.results(&[ty.unwrap_or(index)]);
        }
        "emitc.include" | "emitc.declare_func" | "emitc.verbatim" => {
            if let Some(node) = cx.find(NodeKind::AttrValue) {
                let value = cx.attr(node);
                cx.set_attr("value", value);
            }
            if let Some(list) = cx.find(NodeKind::OperandList) {
                let uses: Vec<_> = cx.children(list).into_iter().filter(|&n| cx.kind(n) == NodeKind::ValueUse).collect();
                for u in uses {
                    cx.operand(u, None);
                }
            }
            cx.results(&[]);
        }
        "emitc.file" => {
            if let Some(node) = cx.find(NodeKind::AttrValue) {
                let value = cx.attr(node);
                cx.set_attr("id", value);
            }
            if let Some(r) = cx.find(NodeKind::Region) {
                cx.region_with(r, crate::parser::ir::op::RegionKind::Graph, &[]);
            }
            cx.results(&[]);
        }
        _ => return ConvertResult::Skip,
    }
    cx.add_flags(OpFlags::empty());
    ConvertResult::Success
}

fn operands_of(rw: &Rw, op: OpId) -> Vec<ValueId> {
    rw.module().op(op).operands.iter().map(|u| u.value).collect()
}

fn int_const(rw: &mut Rw, at: OpId, ty: TypeId, n: i128) -> ValueId {
    let id = rw.module().intern_int(n);
    let inner = rw.ctx().intern_attr(AttrValue::Int(id, TokenSpanIndex::INVALID));
    let typed = rw.ctx().intern_attr(AttrValue::Typed { value: inner, ty, span: TokenSpanIndex::INVALID });
    rw.constant(at, typed, ty)
}

fn make(rw: &mut Rw, at: OpId, name: &'static str, args: &[ValueId], ty: TypeId) -> ValueId {
    let made = rw.create_before(at, OpSpec::new(name).operands(args).result(ty));
    rw.results(made)[0]
}

/// Runs the region of `op` once when `cond` holds: a loop of one pass or none around it.
fn run_when(rw: &mut Rw, op: OpId, cond: ValueId, region_index: usize) -> Option<()> {
    let index = rw.ctx().intern_type(Type::Index);
    let i64t = rw.ctx().intern_type(Type::Integer(64));
    let wide = make(rw, op, "arith.extui", &[cond], i64t);
    let once = make(rw, op, "arith.index_cast", &[wide], index);
    let (zero, one) = (int_const(rw, op, index, 0), int_const(rw, op, index, 1));
    let looped = rw.create_before(op, OpSpec::new("scf.for").operands(&[zero, once, one]));
    let (_, body) = rw.create_region(looped, &[index]);
    let inner = rw.create_at_end(body, OpSpec::new("scf.execute_region"));
    let region = rw.adopt_region(inner, op, region_index)?;
    for block in rw.blocks_of(region) {
        if let Some(term) = rw.terminator(block).filter(|&t| matches!(rw.m().name(t), "emitc.yield")) {
            rw.replace_with(term, OpSpec::new("scf.yield"))?;
        }
    }
    rw.create_at_end(body, OpSpec::new("scf.yield"));
    Some(())
}

/// A constant of the C library: `M_PI` and its kin, or a number.
fn literal_value(text: &str) -> Option<f64> {
    Some(match text.trim() {
        "M_PI" => std::f64::consts::PI,
        "M_PI_2" => std::f64::consts::FRAC_PI_2,
        "M_PI_4" => std::f64::consts::FRAC_PI_4,
        "M_E" => std::f64::consts::E,
        "M_LN2" => std::f64::consts::LN_2,
        "M_LN10" => std::f64::consts::LN_10,
        "M_SQRT2" => std::f64::consts::SQRT_2,
        t => t.trim_end_matches(['f', 'F', 'u', 'U', 'l', 'L']).parse().ok()?,
    })
}

fn string_attr(rw: &Rw, op: OpId, key: &str) -> Option<String> {
    match rw.m().attr(op, key)? {
        AttrValue::Str(id, _) => Some(rw.module().get_string(*id).to_owned()),
        _ => None,
    }
}

fn structure(set: &mut PatternSet) {
    set.on("emitc.if").named("emitc-structure").run(|rw, op| {
        let [cond] = rw.operands::<1>(op)?;
        let regions = rw.module().op(op).regions.len();
        if regions == 0 {
            return None;
        }
        // the else is run when the condition does not hold
        let i1 = rw.ctx().intern_type(Type::Integer(1));
        let not = (regions > 1).then(|| {
            let t = int_const(rw, op, i1, 1);
            make(rw, op, "arith.xori", &[cond, t], i1)
        });
        // the last region first: taking one out of the op moves the ones after it down
        if let Some(not) = not {
            run_when(rw, op, not, 1)?;
        }
        run_when(rw, op, cond, 0)?;
        rw.erase(op)
    });
    // `default` first, then a region for each of the `cases`
    set.on("emitc.switch").named("emitc-structure").run(|rw, op| {
        let [arg] = rw.operands::<1>(op)?;
        let cases = super::tosa::ints(rw, op, "cases")?;
        if rw.module().op(op).regions.len() != cases.len() + 1 {
            return None;
        }
        let ty = rw.module().value(arg).ty;
        let i1 = rw.ctx().intern_type(Type::Integer(1));
        let text = rw.module().intern_string("eq");
        let eq = rw.ctx().intern_attr(AttrValue::Str(text, TokenSpanIndex::INVALID));
        let mut any = int_const(rw, op, i1, 0);
        let mut hits = Vec::new();
        for &c in &cases {
            let k = int_const(rw, op, ty, i128::from(c));
            let made = rw.create_before(op, OpSpec::new("arith.cmpi").operands(&[arg, k]).result(i1).attr("predicate", eq));
            let hit = rw.results(made)[0];
            any = make(rw, op, "arith.ori", &[any, hit], i1);
            hits.push(hit);
        }
        for (k, hit) in hits.into_iter().enumerate().rev() {
            run_when(rw, op, hit, k + 1)?;
        }
        let t = int_const(rw, op, i1, 1);
        let none = make(rw, op, "arith.xori", &[any, t], i1);
        run_when(rw, op, none, 0)?;
        rw.erase(op)
    });
    set.on("emitc.for").named("emitc-structure").run(|rw, op| {
        if rw.module().op(op).regions.len() != 1 {
            return None;
        }
        let region = rw.module().op(op).regions[0];
        for block in rw.blocks_of(region) {
            if let Some(term) = rw.terminator(block).filter(|&t| rw.m().name(t) == "emitc.yield") {
                rw.replace_with(term, OpSpec::new("scf.yield"))?;
            }
        }
        rw.modify(op, |m| m.rename("scf.for"))
    });
    // `do { body } while (cond)`: a loop whose test, after the body, is the condition region
    set.on("emitc.do").named("emitc-structure").run(|rw, op| {
        if rw.module().op(op).regions.len() != 2 {
            return None;
        }
        let looped = rw.create_before(op, OpSpec::new("scf.while"));
        let (_, before) = rw.create_region(looped, &[]);
        let (_, after) = rw.create_region(looped, &[]);
        let anchor = rw.create_at_end(before, OpSpec::new("scf.yield"));
        let mut condition = None;
        for r in 0..2 {
            let region = rw.module().op(op).regions[r];
            let block = *rw.blocks_of(region).first()?;
            let ops: Vec<OpId> = rw.module().block_ops(block).collect();
            let (last, rest) = ops.split_last()?;
            for &o in rest {
                rw.move_before(o, anchor);
            }
            if r == 1 {
                condition = operands_of(rw, *last).first().copied();
            }
        }
        rw.create_before(anchor, OpSpec::new("scf.condition").operand(condition?));
        rw.erase(anchor);
        rw.create_at_end(after, OpSpec::new("scf.yield"));
        rw.erase(op)
    });
    set.on("emitc.yield").named("emitc-structure").run(|rw, op| {
        let values = operands_of(rw, op);
        rw.replace_with(op, OpSpec::new("scf.yield").operands(&values))
    });
    set.on("emitc.return").named("emitc-structure").run(|rw, op| {
        let values = operands_of(rw, op);
        rw.replace_with(op, OpSpec::new("func.return").operands(&values))
    });
    for name in ["emitc.include", "emitc.verbatim", "emitc.declare_func"] {
        set.on(name).named("emitc-structure").run(|rw, op| rw.erase(op));
    }
    // the body of a file is in the module
    set.on("emitc.file").named("emitc-structure").run(|rw, op| {
        let region = *rw.module().op(op).regions.first()?;
        for block in rw.blocks_of(region) {
            let ops: Vec<OpId> = rw.module().block_ops(block).collect();
            for o in ops {
                rw.move_before(o, op);
            }
        }
        rw.erase(op)
    });
    // the region where it stands: its arguments are the operands
    set.on("emitc.expression").named("emitc-structure").run(|rw, op| {
        let operands = operands_of(rw, op);
        let region = *rw.module().op(op).regions.first()?;
        let block = *rw.blocks_of(region).first()?;
        let args = rw.block_args(block).to_vec();
        if args.len() != operands.len() {
            return None;
        }
        for (a, o) in args.into_iter().zip(operands) {
            rw.replace_all_uses(a, o);
        }
        let ops: Vec<OpId> = rw.module().block_ops(block).collect();
        let (last, rest) = ops.split_last()?;
        for &o in rest {
            rw.move_before(o, op);
        }
        let value = operands_of(rw, *last).first().copied()?;
        rw.replace(op, &[value])
    });
    set.on("emitc.literal").named("emitc-structure").run(|rw, op| {
        let ty = rw.module().value(*rw.results(op).first()?).ty;
        let text = string_attr(rw, op, "value")?;
        let v = literal_value(&text)?;
        if is_float(rw, ty) {
            let shown = format!("{v:?}");
            let (whole, frac) = shown.split_once('.').unwrap_or((&shown, "0"));
            let digits: rug::Integer = format!("{whole}{frac}").parse().ok()?;
            let real = dark_lang_common::value_store::Real::new(digits, rug::Integer::from(-(frac.len() as i64)), true);
            let id = rw.module().buf.value_store.intern_real(real);
            let inner = rw.ctx().intern_attr(AttrValue::Real(id, TokenSpanIndex::INVALID));
            let typed = rw.ctx().intern_attr(AttrValue::Typed { value: inner, ty, span: TokenSpanIndex::INVALID });
            let c = rw.constant(op, typed, ty);
            return rw.replace(op, &[c]);
        }
        let c = int_const(rw, op, ty, v as i128);
        rw.replace(op, &[c])
    });
    set.on("emitc.call_opaque").named("emitc-structure").run(|rw, op| {
        let callee = string_attr(rw, op, "callee")?;
        let operands = operands_of(rw, op);
        let ty = rw.module().value(*rw.results(op).first()?).ty;
        let name = match callee.as_str() {
            "sqrt" | "sqrtf" => "math.sqrt",
            "fabs" | "fabsf" => "math.absf",
            "abs" | "labs" => "math.absi",
            "sin" | "sinf" => "math.sin",
            "cos" | "cosf" => "math.cos",
            "tan" | "tanf" => "math.tan",
            "exp" | "expf" => "math.exp",
            "log" | "logf" => "math.log",
            "pow" | "powf" => "math.powf",
            "floor" | "floorf" => "math.floor",
            "ceil" | "ceilf" => "math.ceil",
            "fmax" | "fmaxf" => "arith.maximumf",
            "fmin" | "fminf" => "arith.minimumf",
            _ => return None,
        };
        rw.replace_with(op, OpSpec::new(name).operands(&operands).result(ty))
    });
    // an element of an array: read or written where the subscript is used
    set.on("emitc.subscript").named("emitc-structure").run(|rw, op| {
        let r = *rw.results(op).first()?;
        if rw.user_ops(r).is_empty() { rw.erase(op) } else { None }
    });
}

/// The array and indices of the `emitc.subscript` that defines `var`, if it does.
fn element(rw: &Rw, var: ValueId) -> Option<Vec<ValueId>> {
    let def = rw.m().defining_op(var)?;
    if rw.m().name(def) != "emitc.subscript" {
        return None;
    }
    Some(operands_of(rw, def))
}
