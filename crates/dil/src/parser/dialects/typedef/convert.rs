//! IR for `type.def`.

use dark_lang_diagnostics::errors::diganostic_error::UnknownTrait;

use crate::parser::{
    convert::dialect::{ConvertResult, IrConverter, OpConv},
    cst::node::NodeKind,
    ir::{attr::AttrValue, loc::TokenSpanIndex, traits::TraitTable},
};

use super::TypeDialect;

impl IrConverter for TypeDialect {
    fn convert_op(&self, cx: &mut OpConv<'_, '_>, name: &str) -> ConvertResult {
        match name {
            "type.def" => {
                let Some(sym) = cx.find(NodeKind::SymboldRef) else {
                    return ConvertResult::Success;
                };
                let Some(name_node) = cx.find_in(sym, NodeKind::Name) else {
                    return ConvertResult::Success;
                };
                let text = cx.name_text(name_node);
                let at = cx.at_node(name_node);
                cx.set_sym_name_at(&text, at);
                let attr = cx.str_attr(&text);
                cx.set_attr("sym_name", attr);

                // converted once, here or by a use that came first
                if let Some(info) = cx.type_def() {
                    if cx.find(NodeKind::GenericHeader).is_some() {
                        cx.record_generics(&info.decls);
                    }
                    let body = cx.type_attr(info.body);
                    cx.set_attr("type", body);
                }
                cx.results(&[]);
            }
            "type.if" => return super::guard::convert(cx),
            "type.yield" => return super::guard::convert_yield(cx),
            "type.trait" => {
                let Some(sym) = cx.find(NodeKind::SymboldRef) else {
                    return ConvertResult::Success;
                };
                let Some(name_node) = cx.find_in(sym, NodeKind::Name) else {
                    return ConvertResult::Success;
                };
                let text = cx.name_text(name_node);
                let at = cx.at_node(name_node);
                cx.set_sym_name_at(&text, at);
                let attr = cx.str_attr(&text);
                cx.set_attr("sym_name", attr);

                // the members are the names after the op's own
                let members: Vec<_> = cx.find_all(NodeKind::Name).into_iter().skip(1).collect();
                let table = cx.ctx().extension::<TraitTable>();
                let mut names = Vec::new();
                for m in members {
                    let member = cx.name_text(m);
                    if table.kinds(&member).is_none() {
                        cx.error_node(m, UnknownTrait::diag(&member));
                    }
                    names.push(member);
                }
                let list: Vec<AttrValue> = names
                    .iter()
                    .map(|n| AttrValue::Str(cx.string_id(n), TokenSpanIndex::INVALID))
                    .collect();
                let list = cx.intern_attr(AttrValue::List(list, TokenSpanIndex::INVALID));
                cx.set_attr("members", list);
                cx.results(&[]);
            }
            _ => return ConvertResult::Skip,
        }
        ConvertResult::Success
    }
}
