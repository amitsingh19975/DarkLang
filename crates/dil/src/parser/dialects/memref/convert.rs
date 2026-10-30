//! IR for the `memref` ops.

use dark_lang_diagnostics::errors::diganostic_error::UnexpectedOperandCount;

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
    use crate::parser::ir::{attr::AttrValue, loc::TokenSpanIndex};
    let Some((a, b)) = cast_shaped(cx, name, Kind::Memref) else { return };
    if let Some(&src) = op_uses(cx).first() {
        cx.operand(src, Some(a.0));
    }
    let index = cx.intern_type(Type::Index);
    let lists: Vec<_> = cx
        .children(cx.node())
        .into_iter()
        .filter(|&n| cx.kind(n) == NodeKind::ExprList)
        .collect();
    let keys = ["static_offsets", "static_sizes", "static_strides"];
    for (list, key) in lists.into_iter().zip(keys) {
        let mut entries: Vec<AttrValue> = Vec::new();
        for item in cx.children(list) {
            match cx.kind(item) {
                NodeKind::ValueUse => {
                    cx.operand(item, Some(index));
                    entries.push(AttrValue::Unit(TokenSpanIndex::INVALID));
                }
                _ => {
                    let id = cx.attr(item);
                    match cx.ctx().get_attr(id).cloned() {
                        Some(int @ AttrValue::Int(..)) => entries.push(int),
                        _ => {
                            let at = cx.at();
                            cx.unsupported(at, "an entry that is neither an index value nor an integer");
                        }
                    }
                }
            }
        }
        if entries.len() != a.1.rank() {
            let at = cx.at();
            cx.error(
                at,
                UnexpectedOperandCount::diag(name, &format!("{} (one per dimension in each list)", a.1.rank()), entries.len()),
            );
        }
        let list = cx.intern_attr(AttrValue::List(entries, TokenSpanIndex::INVALID));
        cx.set_attr(key, list);
    }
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
    let Some(sign) = cx.find(NodeKind::CastTypeSig) else { return false };
    let nodes = cx.children(sign);
    let [a, b] = nodes.as_slice() else { return false };
    let (a, b) = (cx.ty(*a), cx.ty(*b));
    let elem = |cx: &OpConv, t| match cx.type_of(t) {
        Some(Type::Unranked { memref: true, elem }) | Some(Type::Memref { elem, .. }) => Some(elem),
        _ => None,
    };
    let unranked = |cx: &OpConv, t| matches!(cx.type_of(t), Some(Type::Unranked { memref: true, .. }));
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
    let Some((a, b)) = cast_shaped(cx, name, Kind::Memref) else { return };
    if let Some(&m) = op_uses(cx).first() {
        cx.operand(m, Some(a.0));
    }
    let Some(node) = cx.find_all(NodeKind::Name).last().copied() else { return };
    let text = cx.name_text(node);
    let attr = cx.str_attr(&text);
    cx.set_attr("field", attr);
    let at = cx.at();
    // one struct in memory: no dimensions, and the element is an aggregate that has the field
    let wanted = match cx.type_of(a.1.elem) {
        Some(Type::Aggregate { fields, .. }) if a.1.rank() == 0 => {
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
            cx.error(at, TypeMismatch::diag("the operand", name, &found, "a rank-0 memref of a struct or union"));
            None
        }
    };
    if let Some(ty) = wanted {
        if b.1.rank() != 0 || b.1.elem != ty {
            let (found, expected) = (cx.type_string(b.0), cx.type_string(ty));
            cx.error(at, TypeMismatch::diag("the result", name, &found, &format!("a rank-0 memref of {expected}")));
        }
    }
    cx.results(&[b.0]);
}
