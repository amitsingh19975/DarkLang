//! IR for the `memref` ops.

use dark_lang_diagnostics::errors::diganostic_error::{TypeMismatch, UnexpectedOperandCount};

use crate::parser::{
    convert::dialect::{ConvertResult, IrConverter, OpConv},
    cst::node::NodeKind,
    ir::types::Type,
};

use super::MemrefDialect;
use crate::parser::dialects::shaped::{
    Kind, cast_shaped, check_cast, colon_shaped, indices, op_uses,
};

impl IrConverter for MemrefDialect {
    fn finish(&self, cx: &mut crate::parser::convert::dialect::FinishCx<'_, '_>) {
        cx.par_check(super::extras::check);
    }

    fn check(
        &self,
        cx: &mut crate::parser::convert::dialect::CheckCx<'_>,
        ops: &[crate::parser::ir::ids::OpId],
    ) {
        super::extras::check(cx, ops);
    }

    fn convert_attr(
        &self,
        cx: &mut crate::parser::convert::dialect::AttrConv<'_, '_>,
        name: &str,
        node: crate::parser::cst::NodeId,
    ) -> Option<crate::parser::ir::ids::AttrId> {
        if name == super::layout::NAME {
            return super::layout::convert(cx, node);
        }
        None
    }

    fn convert_op(&self, cx: &mut OpConv<'_, '_>, name: &str) -> ConvertResult {
        if let Some(spec) = super::specs::find(name) {
            crate::parser::declarative::convert(cx, spec);
            return ConvertResult::Success;
        }
        if let Some(done) = super::extras::convert(cx, name) {
            return done;
        }
        match name {
            "memref.alloc" | "memref.alloca" => alloc(cx, name),
            "memref.dealloc" => {
                let Some((ty, _)) = colon_shaped(cx, name, Kind::Memref) else {
                    return ConvertResult::Success;
                };
                if let Some(&m) = op_uses(cx).first() {
                    cx.operand(m, Some(ty));
                }
                attrs(cx);
            }
            "memref.load" => {
                let Some((ty, s)) = colon_shaped(cx, name, Kind::Memref) else {
                    return ConvertResult::Success;
                };
                if let Some(&m) = op_uses(cx).first() {
                    cx.operand(m, Some(ty));
                }
                indices(cx, name, s.rank());
                attrs(cx);
                cx.results(&[s.elem]);
            }
            "memref.store" => {
                let Some((ty, s)) = colon_shaped(cx, name, Kind::Memref) else {
                    return ConvertResult::Success;
                };
                let uses = op_uses(cx);
                if let (Some(&v), Some(&m)) = (uses.first(), uses.get(1)) {
                    cx.operand(v, Some(s.elem));
                    cx.operand(m, Some(ty));
                }
                indices(cx, name, s.rank());
                attrs(cx);
            }
            "memref.dim" => {
                let Some((ty, _)) = colon_shaped(cx, name, Kind::Memref) else {
                    return ConvertResult::Success;
                };
                let index = cx.intern_type(Type::Index);
                let uses = op_uses(cx);
                if let (Some(&m), Some(&i)) = (uses.first(), uses.get(1)) {
                    cx.operand(m, Some(ty));
                    cx.operand(i, Some(index));
                }
                cx.results(&[index]);
            }
            "memref.cast" if unranked_cast(cx, name) => {}
            "memref.cast" => {
                let Some((a, b)) = cast_shaped(cx, name, Kind::Memref) else {
                    return ConvertResult::Success;
                };
                if let Some(&m) = op_uses(cx).first() {
                    cx.operand(m, Some(a.0));
                }
                check_cast(cx, name, (a.0, &a.1), (b.0, &b.1));
                cx.results(&[b.0]);
            }
            "memref.subview" => subview(cx, name),
            "memref.field" => field_view(cx, name),
            "memref.leak" => {
                let Some((ty, _)) = colon_shaped(cx, name, Kind::Memref) else {
                    return ConvertResult::Success;
                };
                if let Some(&m) = op_uses(cx).first() {
                    cx.operand(m, Some(ty));
                }
                // `%s = memref.leak %b` keeps a view that is never freed; without `%s =` it is forgotten
                let bound = cx.find(NodeKind::ResultBindList).is_some();
                let out: Vec<_> = if bound { vec![ty] } else { Vec::new() };
                cx.results(&out);
            }
            "memref.copy" => {
                let Some((a, b)) = cast_shaped(cx, name, Kind::Memref) else {
                    return ConvertResult::Success;
                };
                let uses = op_uses(cx);
                if let (Some(&src), Some(&dst)) = (uses.first(), uses.get(1)) {
                    cx.operand(src, Some(a.0));
                    cx.operand(dst, Some(b.0));
                }
                if a.1.elem != b.1.elem || a.1.rank() != b.1.rank() {
                    check_cast(cx, name, (a.0, &a.1), (b.0, &b.1));
                }
                attrs(cx);
            }
            "memref.atomic_rmw" => atomic_rmw(cx, name),
            "memref.realloc" => realloc(cx, name),
            "memref.global" => global(cx, name),
            "memref.get_global" => get_global(cx, name),
            "memref.collapse_shape" => regroup(cx, name, true, Kind::Memref),
            "memref.expand_shape" => regroup(cx, name, false, Kind::Memref),
            "memref.transpose" => transpose(cx, name),
            "memref.reshape" => reshape(cx, name, Kind::Memref),
            "memref.reinterpret_cast" => reinterpret_cast(cx, name),
            "memref.view" => view(cx, name),
            "memref.from_ptr" => from_ptr(cx, name),
            "memref.as_ptr" => as_ptr(cx, name),
            "memref.assume_alignment" => assume_alignment(cx, name),
            "memref.prefetch" => prefetch(cx, name),
            _ => return ConvertResult::Skip,
        }
        ConvertResult::Success
    }
}

fn attrs(cx: &mut OpConv) {
    if let Some(dict) = cx.find(NodeKind::AttrDict) {
        cx.attrs_from(dict);
    }
}

/// `%m = memref.alloc(%n) : memref<?x4xf32>`: one size per `?`.
fn alloc(cx: &mut OpConv, name: &str) {
    let Some((ty, s)) = colon_shaped(cx, name, Kind::Memref) else {
        return;
    };
    let index = cx.intern_type(Type::Index);
    let list = cx.find(NodeKind::OperandList);
    let uses = list
        .map(|l| crate::parser::dialects::shaped::uses_of(cx, l))
        .unwrap_or_default();
    let got = uses.len();
    for u in uses {
        cx.operand(u, Some(index));
    }
    if got != s.dynamic() {
        let at = cx.at();
        cx.error(
            at,
            UnexpectedOperandCount::diag(
                name,
                &format!("{} (one per `?` dimension)", s.dynamic()),
                got,
            ),
        );
    }
    attrs(cx);
    cx.results(&[ty]);
}

/// `memref.subview %m[offsets][sizes][strides] : S to D`: each entry is an `index` operand or an
/// integer; the integers are kept in `static_offsets`, `static_sizes` and `static_strides`, with
/// `unit` where the entry is an operand (in order, after the source).
fn subview(cx: &mut OpConv, name: &str) {
    let Some((a, b)) = cast_shaped(cx, name, Kind::Memref) else {
        return;
    };
    if let Some(&src) = op_uses(cx).first() {
        cx.operand(src, Some(a.0));
    }
    crate::parser::dialects::shaped::slice_lists(cx, name, a.1.rank());
    // a window is smaller, but it is of the same element and has the same number of dimensions
    if a.1.elem != b.1.elem || a.1.rank() != b.1.rank() {
        let (at, from, to) = (cx.at(), cx.type_string(a.0), cx.type_string(b.0));
        cx.error(
            at,
            dark_lang_diagnostics::errors::diganostic_error::TypeMismatch::diag(
                "the result",
                name,
                &to,
                &format!("a memref of the same element and rank as {from}"),
            ),
        );
    }
    cx.results(&[b.0]);
}

/// `memref.cast %m : memref<4xf32> to memref<*xf32>` (or back, or between unranked ones): done here
/// when either side has no rank. The element must be the same.
fn unranked_cast(cx: &mut OpConv, name: &str) -> bool {
    let Some(sign) = cx.find(NodeKind::CastTypeSig) else {
        return false;
    };
    let nodes = cx.children(sign);
    let [a, b] = nodes.as_slice() else {
        return false;
    };
    let (a, b) = (cx.ty(*a), cx.ty(*b));
    let elem = |cx: &OpConv, t| match cx.type_of(t) {
        Some(Type::Unranked { memref: true, elem }) | Some(Type::Memref { elem, .. }) => Some(elem),
        _ => None,
    };
    let unranked =
        |cx: &OpConv, t| matches!(cx.type_of(t), Some(Type::Unranked { memref: true, .. }));
    if !(unranked(cx, a) || unranked(cx, b)) {
        return false;
    }
    if let Some(&m) = op_uses(cx).first() {
        cx.operand(m, Some(a));
    }
    if elem(cx, a).is_none() || elem(cx, a) != elem(cx, b) {
        let (at, from, to) = (cx.at(), cx.type_string(a), cx.type_string(b));
        cx.error(
            at,
            dark_lang_diagnostics::errors::diganostic_error::TypeMismatch::diag(
                "the result",
                name,
                &to,
                &format!("a memref of the same element as {from}"),
            ),
        );
    }
    cx.results(&[b]);
    true
}

/// `memref.field %s, a : memref<struct<a: i32, …>> to memref<i32>`: a view of a field of the struct
/// or union held in a rank-0 memref.
fn field_view(cx: &mut OpConv, name: &str) {
    use dark_lang_diagnostics::errors::diganostic_error::{TypeMismatch, UnknownField};
    let Some((a, b)) = cast_shaped(cx, name, Kind::Memref) else {
        return;
    };
    if let Some(&m) = op_uses(cx).first() {
        cx.operand(m, Some(a.0));
    }
    let Some(node) = cx.find_all(NodeKind::Name).last().copied() else {
        return;
    };
    let text = cx.name_text(node);
    let attr = cx.str_attr(&text);
    cx.set_attr("field", attr);
    let at = cx.at();
    // one struct in memory: no dimensions, and the element is an aggregate that has the field
    let wanted = match cx.type_of(a.1.elem) {
        Some(Type::Struct { fields, .. }) if a.1.rank() == 0 => {
            let id = cx.string_id(&text);
            match fields.iter().find(|f| f.name == id) {
                Some(f) => Some(f.ty),
                None => {
                    let agg = cx.type_string(a.1.elem);
                    cx.error(at, UnknownField::diag(&text, &agg));
                    None
                }
            }
        }
        _ => {
            let found = cx.type_string(a.0);
            cx.error(
                at,
                TypeMismatch::diag(
                    "the operand",
                    name,
                    &found,
                    "a rank-0 memref of a struct or union",
                ),
            );
            None
        }
    };
    if let Some(ty) = wanted {
        if b.1.rank() != 0 || b.1.elem != ty {
            let (found, expected) = (cx.type_string(b.0), cx.type_string(ty));
            cx.error(
                at,
                TypeMismatch::diag(
                    "the result",
                    name,
                    &found,
                    &format!("a rank-0 memref of {expected}"),
                ),
            );
        }
    }
    cx.results(&[b.0]);
}

// MARK: atomics, realloc, globals, reshapes

const ATOMIC_KINDS: &[&str] = &[
    "addf", "addi", "assign", "maximumf", "maxs", "maxu", "minimumf", "mins", "minu", "mulf",
    "muli", "ori", "andi",
];

/// `memref.atomic_rmw addf %v, %m[%i] : (f32, memref<?xf32>) -> f32`: the old value comes back.
fn atomic_rmw(cx: &mut OpConv, name: &str) {
    use crate::parser::dialects::shaped::shaped;
    use dark_lang_diagnostics::errors::diganostic_error::{OperandTypeMismatch, UnknownPredicate};
    let Some(sig) = cx.colon_type() else { return };
    let Some(Type::Func(sig)) = cx.type_of(sig) else {
        let (at, found) = (cx.at(), cx.type_string(sig));
        cx.error(
            at,
            OperandTypeMismatch::diag(
                "the signature",
                name,
                "a function type, (T, memref<…xT>) -> T",
                &found,
            ),
        );
        return;
    };
    if let Some(&token) = cx.tokens().first() {
        let kind = cx.token_text(token);
        if !ATOMIC_KINDS.contains(&kind.as_str()) {
            cx.error(
                token,
                UnknownPredicate::diag(&kind, name, &ATOMIC_KINDS.join(", ")),
            );
        }
        let attr = cx.str_attr(&kind);
        cx.set_attr("kind", attr);
    }
    let [value_ty, memory_ty] = sig.inputs.as_slice() else {
        let at = cx.at();
        cx.error(
            at,
            UnexpectedOperandCount::diag(name, "2 (a value and a memref)", sig.inputs.len()),
        );
        return;
    };
    let Some(memory) = shaped(cx.ctx(), *memory_ty, Kind::Memref) else {
        let (at, found) = (cx.at(), cx.type_string(*memory_ty));
        cx.error(
            at,
            OperandTypeMismatch::diag("the memory", name, "a memref type", &found),
        );
        return;
    };
    let uses = op_uses(cx);
    if let (Some(&v), Some(&m)) = (uses.first(), uses.get(1)) {
        cx.operand(v, Some(*value_ty));
        cx.operand(m, Some(*memory_ty));
    }
    indices(cx, name, memory.rank());
    if let Some(dict) = cx.find(NodeKind::AttrDict) {
        cx.attrs_from(dict);
    }
    if memory.elem != *value_ty || sig.outputs.as_slice() != [*value_ty] {
        let (at, want) = (cx.at(), cx.type_string(memory.elem));
        cx.error(
            at,
            TypeMismatch::diag(
                "the value",
                name,
                &cx.type_string(*value_ty),
                &format!("the element type {want}, and the same type given back"),
            ),
        );
    }
    cx.results(&[*value_ty]);
}

/// `memref.realloc %m(%size) : memref<?xf32> to memref<?xf32>`: a buffer of the new size with the old contents
/// (as many as fit); the old one is consumed. One dimension only.
fn realloc(cx: &mut OpConv, name: &str) {
    let Some((a, b)) = cast_shaped(cx, name, Kind::Memref) else {
        return;
    };
    if let Some(&m) = op_uses(cx).first() {
        cx.operand(m, Some(a.0));
    }
    let index = cx.intern_type(Type::Index);
    let wants = b.1.dynamic();
    let list = cx.find(NodeKind::OperandList);
    let given = list
        .map(|l| crate::parser::dialects::shaped::uses_of(cx, l))
        .unwrap_or_default();
    let got = given.len();
    for u in given {
        cx.operand(u, Some(index));
    }
    if got != wants {
        let at = cx.at();
        cx.error(
            at,
            UnexpectedOperandCount::diag(
                name,
                &format!("{wants} (one per `?` in the result)"),
                got,
            ),
        );
    }
    if a.1.rank() != 1 || b.1.rank() != 1 || a.1.elem != b.1.elem {
        let (at, from, to) = (cx.at(), cx.type_string(a.0), cx.type_string(b.0));
        cx.error(
            at,
            dark_lang_diagnostics::errors::diganostic_error::TypeMismatch::diag(
                "the result",
                name,
                &to,
                &format!("a one dimensional memref of the elements of {from}"),
            ),
        );
    }
    attrs(cx);
    cx.results(&[b.0]);
}

/// `memref.global @c {constant} : memref<2xf32> = dense<[0.0, 1.0]>`: static memory with a name.
fn global(cx: &mut OpConv, name: &str) {
    let Some(sym) = cx.find(NodeKind::SymboldRef) else {
        return;
    };
    let Some(name_node) = cx.find_in(sym, NodeKind::Name) else {
        return;
    };
    let text = cx.name_text(name_node);
    let at = cx.at_node(name_node);
    cx.set_sym_name_at(&text, at);
    let attr = cx.str_attr(&text);
    cx.set_attr("sym_name", attr);
    if let Some(dict) = cx.find(NodeKind::AttrDict) {
        cx.attrs_from(dict);
    }
    if let Some((ty, _)) = colon_shaped(cx, name, Kind::Memref) {
        let t = cx.type_attr(ty);
        cx.set_attr("type", t);
    }
    let init = cx
        .children(cx.node())
        .into_iter()
        .find(|&n| cx.kind(n) == NodeKind::ExprList)
        .and_then(|l| cx.children(l).into_iter().next());
    if let Some(init) = init {
        let value = cx.attr(init);
        cx.set_attr("initial_value", value);
    }
    cx.results(&[]);
}

/// `memref.get_global @c : memref<2xf32>`: the memory a `global` names.
fn get_global(cx: &mut OpConv, name: &str) {
    let Some(sym) = cx.find(NodeKind::SymboldRef) else {
        return;
    };
    let value = cx.attr(sym);
    cx.set_attr("name", value);
    if let Some((ty, _)) = colon_shaped(cx, name, Kind::Memref) {
        cx.results(&[ty]);
    }
}

/// The integers of a flat list node.
fn integers(cx: &mut OpConv, list: crate::parser::cst::NodeId) -> Vec<i64> {
    cx.children(list)
        .into_iter()
        .filter_map(|n| cx.text_of(n).trim().parse::<i64>().ok())
        .collect()
}

/// `memref.collapse_shape %m [[0, 1], [2]] : S into D` (fewer dimensions) and
/// `memref.expand_shape %m [[0, 1], [2]] [2, %n, 4] : S into D` (more): the groups say which dimensions of the
/// bigger shape are one of the smaller.
pub(crate) fn regroup(cx: &mut OpConv, name: &str, collapse: bool, kind: Kind) {
    use crate::parser::ir::{attr::AttrValue, loc::TokenSpanIndex};
    let Some((a, b)) = cast_shaped(cx, name, kind) else {
        return;
    };
    if let Some(&m) = op_uses(cx).first() {
        cx.operand(m, Some(a.0));
    }
    let lists: Vec<_> = cx
        .children(cx.node())
        .into_iter()
        .filter(|&n| cx.kind(n) == NodeKind::ExprList)
        .collect();
    let mut groups: Vec<Vec<i64>> = Vec::new();
    if let Some(&outer) = lists.first() {
        for g in cx.children(outer) {
            groups.push(integers(cx, g));
        }
    }
    let attr = AttrValue::List(
        groups
            .iter()
            .map(|g| {
                AttrValue::List(
                    g.iter()
                        .map(|n| AttrValue::Int(cx.int_id(i128::from(*n)), TokenSpanIndex::INVALID))
                        .collect(),
                    TokenSpanIndex::INVALID,
                )
            })
            .collect(),
        TokenSpanIndex::INVALID,
    );
    let attr = cx.intern_attr(attr);
    cx.set_attr("reassociation", attr);
    let (big, small) = if collapse { (&a.1, &b.1) } else { (&b.1, &a.1) };
    if collapse {
        if let Some(&extra) = lists.get(1) {
            let _ = extra;
        }
    } else if let Some(&shape) = lists.get(1) {
        let entries = crate::parser::dialects::shaped::entries(cx, shape);
        if entries.len() != big.rank() {
            let at = cx.at();
            cx.error(
                at,
                UnexpectedOperandCount::diag(
                    name,
                    &format!("{} (one per dimension of the result)", big.rank()),
                    entries.len(),
                ),
            );
        }
        let list = cx.intern_attr(AttrValue::List(entries, TokenSpanIndex::INVALID));
        cx.set_attr("static_output_shape", list);
    }
    // the groups are the dimensions of the bigger shape in order, one group for each of the smaller
    let flat: Vec<i64> = groups.iter().flatten().copied().collect();
    let in_order = flat.iter().copied().eq(0..big.rank() as i64)
        && groups.len() == small.rank()
        && groups.iter().all(|g| !g.is_empty());
    let sizes_agree = in_order
        && groups.iter().enumerate().all(|(k, g)| {
            let dims: Vec<_> = g.iter().map(|&d| big.dims[d as usize].value()).collect();
            match (
                small.dims[k].value(),
                dims.iter().copied().collect::<Option<Vec<u64>>>(),
            ) {
                (Some(total), Some(parts)) => parts.iter().product::<u64>() == total,
                (Some(_), None) => dims.iter().filter(|d| d.is_none()).count() == 0,
                (None, _) => true,
            }
        });
    if a.1.elem != b.1.elem || !sizes_agree {
        let (at, from, to) = (cx.at(), cx.type_string(a.0), cx.type_string(b.0));
        cx.error(
            at,
            dark_lang_diagnostics::errors::diganostic_error::TypeMismatch::diag(
                "the result",
                name,
                &to,
                &format!("the dimensions of {from} regrouped as written, with the sizes of each group multiplying out"),
            ),
        );
    }
    cx.results(&[b.0]);
}

/// `memref.transpose %m [1, 0] : S to D`: the dimensions in another order. The result is a view with the
/// strides in that order.
fn transpose(cx: &mut OpConv, name: &str) {
    use crate::parser::ir::{attr::AttrValue, loc::TokenSpanIndex};
    let Some((a, b)) = cast_shaped(cx, name, Kind::Memref) else {
        return;
    };
    if let Some(&m) = op_uses(cx).first() {
        cx.operand(m, Some(a.0));
    }
    let list = cx
        .children(cx.node())
        .into_iter()
        .find(|&n| cx.kind(n) == NodeKind::ExprList);
    let perm = list.map(|l| integers(cx, l)).unwrap_or_default();
    let attr = AttrValue::List(
        perm.iter()
            .map(|n| AttrValue::Int(cx.int_id(i128::from(*n)), TokenSpanIndex::INVALID))
            .collect(),
        TokenSpanIndex::INVALID,
    );
    let attr = cx.intern_attr(attr);
    cx.set_attr("permutation", attr);
    let mut seen = perm.clone();
    seen.sort_unstable();
    let is_permutation = seen.iter().copied().eq(0..a.1.rank() as i64);
    let dims_follow = is_permutation
        && a.1.elem == b.1.elem
        && b.1.rank() == a.1.rank()
        && perm.iter().enumerate().all(|(k, &p)| {
            match (a.1.dims[p as usize].value(), b.1.dims[k].value()) {
                (Some(x), Some(y)) => x == y,
                _ => true,
            }
        });
    if !dims_follow {
        let (at, from, to) = (cx.at(), cx.type_string(a.0), cx.type_string(b.0));
        cx.error(
            at,
            dark_lang_diagnostics::errors::diganostic_error::TypeMismatch::diag(
                "the result",
                name,
                &to,
                &format!("the dimensions of {from} in the order given, which has to be a permutation of 0 to {}", a.1.rank().saturating_sub(1)),
            ),
        );
    }
    cx.results(&[b.0]);
}

/// `memref.reshape %src(%shape) : (memref<4x4xf32>, memref<2xindex>) -> memref<?x?xf32>`: the same elements with the
/// shape the one dimensional memref of sizes says.
pub(crate) fn reshape(cx: &mut OpConv, name: &str, kind: Kind) {
    use crate::parser::dialects::shaped::shaped;
    use dark_lang_diagnostics::errors::diganostic_error::OperandTypeMismatch;
    let Some(sig) = cx.colon_type() else { return };
    let Some(Type::Func(sig)) = cx.type_of(sig) else {
        let (at, found) = (cx.at(), cx.type_string(sig));
        cx.error(
            at,
            OperandTypeMismatch::diag(
                "the signature",
                name,
                "a function type, (source, shape) -> result",
                &found,
            ),
        );
        return;
    };
    let (Some(&src_ty), Some(&shape_ty), [out]) = (
        sig.inputs.first(),
        sig.inputs.get(1),
        sig.outputs.as_slice(),
    ) else {
        let at = cx.at();
        cx.error(
            at,
            UnexpectedOperandCount::diag(
                name,
                "2 (the source and the shape) and 1 result",
                sig.inputs.len(),
            ),
        );
        return;
    };
    let uses = op_uses(cx);
    if let Some(&src) = uses.first() {
        cx.operand(src, Some(src_ty));
    }
    let list = cx.find(NodeKind::OperandList);
    let given = list
        .map(|l| crate::parser::dialects::shaped::uses_of(cx, l))
        .unwrap_or_default();
    for u in &given {
        cx.operand(*u, Some(shape_ty));
    }
    if given.len() != 1 {
        let at = cx.at();
        cx.error(
            at,
            UnexpectedOperandCount::diag(name, "1 (the shape)", given.len()),
        );
    }
    let index = cx.intern_type(Type::Index);
    let (src, shape, result) = (
        shaped(cx.ctx(), src_ty, kind),
        shaped(cx.ctx(), shape_ty, kind),
        shaped(cx.ctx(), *out, kind),
    );
    let fits = matches!((&src, &shape, &result), (Some(a), Some(s), Some(r)) if a.elem == r.elem && s.rank() == 1 && s.elem == index && s.dims[0].value().is_none_or(|n| n as usize == r.rank()));
    if !fits {
        let (at, found) = (cx.at(), cx.type_string(*out));
        cx.error(at, TypeMismatch::diag("the result", name, &found, "a memref of the source's elements, with as many dimensions as the shape has entries"));
    }
    cx.results(&[*out]);
}

/// `memref.reinterpret_cast %src to offset: [0], sizes: [10, %n], strides: [%n, 1] : S to D`: the same memory seen
/// with a layout of the program's choosing.
fn reinterpret_cast(cx: &mut OpConv, name: &str) {
    use crate::parser::ir::{attr::AttrValue, loc::TokenSpanIndex};
    let Some((a, b)) = cast_shaped(cx, name, Kind::Memref) else {
        return;
    };
    if let Some(&m) = op_uses(cx).first() {
        cx.operand(m, Some(a.0));
    }
    let lists: Vec<_> = cx
        .children(cx.node())
        .into_iter()
        .filter(|&n| cx.kind(n) == NodeKind::ExprList)
        .collect();
    let keys = ["static_offsets", "static_sizes", "static_strides"];
    let mut counts = [0usize; 3];
    for (k, (list, key)) in lists.into_iter().zip(keys).enumerate() {
        let entries = crate::parser::dialects::shaped::entries(cx, list);
        counts[k] = entries.len();
        let attr = cx.intern_attr(AttrValue::List(entries, TokenSpanIndex::INVALID));
        cx.set_attr(key, attr);
    }
    let rank = b.1.rank();
    if counts[0] != 1 || counts[1] != rank || counts[2] != rank || a.1.elem != b.1.elem {
        let (at, to) = (cx.at(), cx.type_string(b.0));
        cx.error(
            at,
            TypeMismatch::diag(
                "the result",
                name,
                &to,
                "one offset, and a size and a stride for each dimension, of the source's elements",
            ),
        );
    }
    cx.results(&[b.0]);
}

/// `memref.view %src[%byte_shift][%size, …] : memref<2048xi8> to memref<?x?xf32>`: bytes seen as elements.
fn view(cx: &mut OpConv, name: &str) {
    use crate::parser::ir::{attr::AttrValue, loc::TokenSpanIndex};
    let Some((a, b)) = cast_shaped(cx, name, Kind::Memref) else {
        return;
    };
    if let Some(&m) = op_uses(cx).first() {
        cx.operand(m, Some(a.0));
    }
    let lists: Vec<_> = cx
        .children(cx.node())
        .into_iter()
        .filter(|&n| cx.kind(n) == NodeKind::ExprList)
        .collect();
    let mut counts = [0usize; 2];
    for (k, (list, key)) in lists
        .into_iter()
        .zip(["static_byte_shift", "static_sizes"])
        .enumerate()
    {
        let entries = crate::parser::dialects::shaped::entries(cx, list);
        counts[k] = entries.len();
        let attr = cx.intern_attr(AttrValue::List(entries, TokenSpanIndex::INVALID));
        cx.set_attr(key, attr);
    }
    if counts[0] != 1 || counts[1] != b.1.dynamic() || a.1.rank() != 1 {
        let (at, to) = (cx.at(), cx.type_string(b.0));
        cx.error(
            at,
            TypeMismatch::diag(
                "the result",
                name,
                &to,
                "one byte shift, and a size for each `?`, of a one dimensional source",
            ),
        );
    }
    cx.results(&[b.0]);
}

/// `memref.assume_alignment %m, 16 : memref<…>`: the same memory, promised to be aligned.
fn assume_alignment(cx: &mut OpConv, name: &str) {
    let Some((ty, _)) = colon_shaped(cx, name, Kind::Memref) else {
        return;
    };
    if let Some(&m) = op_uses(cx).first() {
        cx.operand(m, Some(ty));
    }
    let n = cx
        .children(cx.node())
        .into_iter()
        .find(|&n| cx.kind(n) == NodeKind::ExprList)
        .and_then(|l| cx.children(l).into_iter().next());
    if let Some(n) = n {
        let value = cx.attr(n);
        cx.set_attr("alignment", value);
    }
    cx.results(&[ty]);
}

/// `memref.prefetch %m[%i], read, locality<3>, data : memref<…>`: a hint; nothing is read or written.
fn prefetch(cx: &mut OpConv, name: &str) {
    use crate::parser::ir::{attr::AttrValue, loc::TokenSpanIndex};
    use dark_lang_diagnostics::errors::diganostic_error::UnknownPredicate;
    let Some((ty, s)) = colon_shaped(cx, name, Kind::Memref) else {
        return;
    };
    if let Some(&m) = op_uses(cx).first() {
        cx.operand(m, Some(ty));
    }
    indices(cx, name, s.rank());
    let words: Vec<(dark_lang_common::lexer::token_buffer::TokenIndex, String)> =
        cx.tokens().iter().map(|&t| (t, cx.token_text(t))).collect();
    let pick = |wanted: &[&str]| {
        words
            .iter()
            .find(|(_, w)| wanted.contains(&w.as_str()))
            .cloned()
    };
    match pick(&["read", "write"]) {
        Some((_, w)) => {
            let value = cx.intern_attr(AttrValue::Bool(w == "write", TokenSpanIndex::INVALID));
            cx.set_attr("is_write", value);
        }
        None => {
            let at = cx.at();
            cx.error(at, UnknownPredicate::diag("(none)", name, "read, write"));
        }
    }
    match pick(&["data", "instr"]) {
        Some((_, w)) => {
            let value = cx.intern_attr(AttrValue::Bool(w == "data", TokenSpanIndex::INVALID));
            cx.set_attr("is_data_cache", value);
        }
        None => {
            let at = cx.at();
            cx.error(at, UnknownPredicate::diag("(none)", name, "data, instr"));
        }
    }
    if let Some((_, w)) = words
        .iter()
        .find(|(_, w)| w.chars().all(|c| c.is_ascii_digit()) && !w.is_empty())
    {
        if let Ok(n) = w.parse::<i128>() {
            let id = cx.int_id(n);
            let value = cx.intern_attr(AttrValue::Int(id, TokenSpanIndex::INVALID));
            cx.set_attr("locality_hint", value);
        }
    }
    cx.results(&[]);
}

/// `%m = memref.from_ptr %ptr, %len : memref<?xT>`: wraps a raw `!llvm.ptr` and element length as a contiguous 1D memref.
fn from_ptr(cx: &mut OpConv, name: &str) {
    let Some((ty, s)) = colon_shaped(cx, name, Kind::Memref) else {
        return;
    };
    let ptr_ty = cx.intern_type(Type::Ptr);
    let idx_ty = cx.intern_type(Type::Index);
    let uses = op_uses(cx);
    if let Some(&p) = uses.first() {
        cx.operand(p, Some(ptr_ty));
    }
    if let Some(&len) = uses.get(1) {
        cx.operand(len, Some(idx_ty));
    }
    if s.rank() != 1 || s.dynamic() != 1 {
        let (at, found) = (cx.at(), cx.type_string(ty));
        cx.error(
            at,
            TypeMismatch::diag("the result", name, &found, "a 1D dynamic memref (`memref<?xT>`)"),
        );
    }
    cx.results(&[ty]);
}

/// `%p = memref.as_ptr %m : memref<?xT>`: extracts the aligned `!llvm.ptr` of a memref.
fn as_ptr(cx: &mut OpConv, name: &str) {
    let Some((ty, _)) = colon_shaped(cx, name, Kind::Memref) else {
        return;
    };
    if let Some(&m) = op_uses(cx).first() {
        cx.operand(m, Some(ty));
    }
    let ptr_ty = cx.intern_type(Type::Ptr);
    cx.results(&[ptr_ty]);
}
