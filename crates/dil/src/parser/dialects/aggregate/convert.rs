//! IR for the `struct` and `union` ops.

use dark_lang_diagnostics::errors::diganostic_error::{
    OperandTypeMismatch, UnexpectedOperandCount, UnknownField,
};
use smallvec::SmallVec;

use crate::parser::{
    convert::dialect::{ConvertResult, IrConverter, OpConv},
    cst::node::NodeKind,
    dialects::shaped::{op_uses, uses_of},
    ir::{
        ids::TypeId,
        types::{AggKind, Field, Type},
    },
};

use super::AggregateDialect;

/// The type after the `:`, checked to be an aggregate of `kind` (`None` for an array: its elements are the fields, named by position).
fn aggregate(cx: &mut OpConv, name: &str, kind: Option<AggKind>) -> Option<(TypeId, SmallVec<[Field; 3]>)> {
    let ty = cx.colon_type()?;
    let Some(kind) = kind else {
        if let Some(Type::Array { elem, len }) = cx.type_of(ty) {
            // (the elements of an array of a length that is a parameter are not listed: any position is one)
            let fields = (0..len.value().unwrap_or(0).min(1 << 20))
                .map(|i| Field {
                    name: cx.string_id(&i.to_string()),
                    ty: elem,
                })
                .collect();
            return Some((ty, fields));
        }
        let (at, found) = (cx.at(), cx.type_string(ty));
        cx.error(at, OperandTypeMismatch::diag("the operand", name, "an array type", &found));
        return None;
    };
    if let Some(Type::Aggregate {
        kind: k, fields, ..
    }) = cx.type_of(ty)
    {
        if k == kind {
            return Some((ty, fields));
        }
    }
    let (at, found) = (cx.at(), cx.type_string(ty));
    cx.error(
        at,
        OperandTypeMismatch::diag(
            "the operand",
            name,
            &format!("a {} type", kind.name()),
            &found,
        ),
    );
    None
}

/// The field named after the operands: its type, recorded in the `field` attribute.
fn field_of(cx: &mut OpConv, ty: TypeId, fields: &[Field]) -> Option<Field> {
    // the last direct `Name`: the first is the op's own name
    let node = cx.find_all(NodeKind::Name).last().copied()?;
    let text = cx.name_text(node);
    let at = cx
        .tokens_of(node)
        .first()
        .copied()
        .unwrap_or_else(|| cx.at());
    let id = cx.string_id(&text);
    let attr = cx.str_attr(&text);
    cx.set_attr("field", attr);
    // an array of a length that is a parameter lists no elements: any position is one
    if let Some(Type::Array { elem, len }) = cx.type_of(ty) {
        if len.value().is_none() && text.parse::<u64>().is_ok() {
            return Some(Field { name: id, ty: elem });
        }
    }
    match fields.iter().find(|f| f.name == id) {
        Some(f) => Some(*f),
        None => {
            let agg = cx.type_string(ty);
            cx.error(at, UnknownField::diag(&text, &agg));
            None
        }
    }
}

fn attrs(cx: &mut OpConv) {
    if let Some(dict) = cx.find(NodeKind::AttrDict) {
        cx.attrs_from(dict);
    }
}

impl IrConverter for AggregateDialect {
    fn convert_op(&self, cx: &mut OpConv<'_, '_>, name: &str) -> ConvertResult {
        if super::extra::is_extra(name) {
            return super::extra::convert(cx, name);
        }
        let kind = if name.starts_with("array.") {
            None
        } else if name.starts_with("struct.") {
            Some(AggKind::Struct)
        } else {
            Some(AggKind::Union)
        };
        let Some((ty, fields)) = aggregate(cx, name, kind) else {
            cx.results(&[TypeId::POISON]);
            return ConvertResult::Success;
        };
        match name {
            "struct.make" | "array.make" => {
                let uses = cx
                    .find(NodeKind::OperandList)
                    .map(|l| uses_of(cx, l))
                    .unwrap_or_default();
                let counted = !matches!(cx.type_of(ty), Some(Type::Array { len, .. }) if len.value().is_none());
                if counted && uses.len() != fields.len() {
                    let at = cx.at();
                    cx.error(
                        at,
                        UnexpectedOperandCount::diag(
                            name,
                            &format!("{} (one per field)", fields.len()),
                            uses.len(),
                        ),
                    );
                }
                for (i, u) in uses.into_iter().enumerate() {
                    cx.operand(u, fields.get(i).map(|f| f.ty));
                }
                attrs(cx);
                cx.results(&[ty]);
            }
            "struct.extract" | "union.extract" | "array.extract" => {
                let field = field_of(cx, ty, &fields);
                if let Some(&p) = op_uses(cx).first() {
                    cx.operand(p, Some(ty));
                }
                attrs(cx);
                cx.results(&[field.map_or(TypeId::POISON, |f| f.ty)]);
            }
            "struct.insert" | "array.insert" => {
                let field = field_of(cx, ty, &fields);
                let uses = op_uses(cx);
                if let (Some(&v), Some(&p)) = (uses.first(), uses.get(1)) {
                    cx.operand(v, field.map(|f| f.ty));
                    cx.operand(p, Some(ty));
                }
                attrs(cx);
                cx.results(&[ty]);
            }
            "union.make" => {
                let field = field_of(cx, ty, &fields);
                if let Some(&v) = op_uses(cx).first() {
                    cx.operand(v, field.map(|f| f.ty));
                }
                attrs(cx);
                cx.results(&[ty]);
            }
            _ => return ConvertResult::Skip,
        }
        ConvertResult::Success
    }
}
