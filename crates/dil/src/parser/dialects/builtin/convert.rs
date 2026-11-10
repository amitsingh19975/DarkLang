//! IR for the builtin dialect's custom-syntax ops: `module [@name] [attributes {…}] { … }`.

use crate::parser::{
    convert::dialect::{ConvertResult, IrConverter, OpConv},
    cst::node::NodeKind,
    ir::op::RegionKind,
};

use super::BuiltinDialect;

impl IrConverter for BuiltinDialect {
    fn convert_op(&self, cx: &mut OpConv<'_, '_>, name: &str) -> ConvertResult {
        if let Some(spec) = super::specs::find(name) {
            crate::parser::declarative::convert(cx, spec);
            return ConvertResult::Success;
        }
        match name {
            "module" => {
                cx.rename("builtin.module");
                if let Some(sym) = cx.find(NodeKind::SymboldRef) {
                    if let Some(n) = cx.find_in(sym, NodeKind::Name) {
                        let text = cx.name_text(n);
                        let at = cx.at_node(n);
                        cx.set_sym_name_at(&text, at);
                    }
                }
                if let Some(dict) = cx.find(NodeKind::AttrDict) {
                    cx.attrs_from(dict);
                }
                if let Some(region) = cx.find(NodeKind::Region) {
                    // a module is a graph region: no ordering between its ops
                    cx.region_with(region, RegionKind::Graph, &[]);
                }
                ConvertResult::Success
            }
            _ => ConvertResult::Skip,
        }
    }
}
