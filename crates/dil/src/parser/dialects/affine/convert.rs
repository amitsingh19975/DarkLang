//! IR for the `affine` dialect: its attributes (`#affine.map<…>`, `#affine.set<…>`) and the ops
//! `affine.apply` and `affine.for`.

use dark_lang_common::index::Index;
use dark_lang_diagnostics::errors::diganostic_error::{InvalidAffine, UnexpectedOperandCount};

use crate::parser::{
    convert::dialect::{AttrConv, ConvertResult, IrConverter, OpConv},
    cst::{NodeId, node::NodeKind},
    ir::{
        attr::AttrValue,
        dialect::ids::DialectPayload,
        ids::{AttrId, TypeId},
        loc::TokenSpanIndex,
        op::RegionKind,
        types::Type,
    },
};

use super::{AffineAttr, AffineDialect, AffineStore, elaborate_attr};

/// A map or set as a dialect attribute payload: `(kind, id)`.
pub(super) const MAP: u32 = 0;
pub(super) const SET: u32 = 1;

impl IrConverter for AffineDialect {
    fn convert_attr(&self, cx: &mut AttrConv<'_, '_>, name: &str, node: NodeId) -> Option<AttrId> {
        if name != "affine.map" && name != "affine.set" {
            return None;
        }
        let store = cx.ctx().extension::<AffineStore>();
        match elaborate_attr(cx.cst(), cx.buf(), &store, node) {
            Ok(AffineAttr::Map(id)) => Some(cx.attr(
                "#affine.map",
                DialectPayload::from_u32s(MAP, id.value() as u32),
            )),
            Ok(AffineAttr::Set(id)) => Some(cx.attr(
                "#affine.set",
                DialectPayload::from_u32s(SET, id.value() as u32),
            )),
            Err(e) => {
                cx.error(e.at, InvalidAffine::diag(&e.to_string()));
                Some(cx.poison())
            }
        }
    }

    fn convert_op(&self, cx: &mut OpConv<'_, '_>, name: &str) -> ConvertResult {
        match name {
            "affine.apply" => apply(cx),
            "affine.for" => for_loop(cx),
            "affine.yield" => {
                let tys = cx.colon_types();
                let uses = cx
                    .find(NodeKind::OperandList)
                    .map(|l| cx.children(l))
                    .unwrap_or_default();
                let uses: Vec<NodeId> = uses
                    .into_iter()
                    .filter(|&n| cx.kind(n) == NodeKind::ValueUse)
                    .collect();
                for (i, u) in uses.into_iter().enumerate() {
                    cx.operand(u, tys.get(i).copied());
                }
            }
            _ => return super::more::convert(cx, name).unwrap_or(ConvertResult::Skip),
        }
        ConvertResult::Success
    }
}

/// The map a `#affine.map<…>` attribute node stands for.
fn map_of(cx: &OpConv, attr: AttrId) -> Option<super::AffineMap> {
    let AttrValue::Dialect { payload, .. } = cx.ctx().get_attr(attr)? else {
        return None;
    };
    let (kind, id) = payload.to_u32s();
    if kind != MAP {
        return None;
    }
    let store = cx.ctx().extension::<AffineStore>();
    Some(store.map(super::AffineMapId::new(id as i32)).clone())
}

/// `%r = affine.apply #affine.map<(d0)[s0] -> (d0 + s0)>(%i)[%n]`
fn apply(cx: &mut OpConv) {
    let index = cx.intern_type(Type::Index);
    let Some(map_node) = cx.find(NodeKind::AttrValue) else {
        return;
    };
    let attr = cx.attr(map_node);
    let at = cx.at();
    let Some(map) = map_of(cx, attr) else {
        // a poison attribute was already reported; anything else is not a map
        if !matches!(cx.ctx().get_attr(attr), Some(AttrValue::Unit(_))) {
            cx.error(at, InvalidAffine::diag("affine.apply needs an affine map"));
        }
        return;
    };
    cx.set_attr("map", attr);

    // dimensions in `( )`, symbols in `[ ]`
    let lists: Vec<NodeId> = cx
        .nodes()
        .into_iter()
        .filter(|&n| cx.kind(n) == NodeKind::OperandList)
        .collect();
    let take = |cx: &mut OpConv, list: Option<&NodeId>| -> usize {
        let Some(&list) = list else { return 0 };
        cx.operands(list, Some(index)).len()
    };
    let dims = take(cx, lists.first());
    let symbols = take(cx, lists.get(1));
    if dims != map.dims as usize {
        cx.error(
            at,
            UnexpectedOperandCount::diag("affine.apply dimensions", &map.dims.to_string(), dims),
        );
    }
    if symbols != map.symbols as usize {
        cx.error(
            at,
            UnexpectedOperandCount::diag("affine.apply symbols", &map.symbols.to_string(), symbols),
        );
    }
    if map.results.len() != 1 {
        cx.error(
            at,
            InvalidAffine::diag("affine.apply needs a map with exactly one result"),
        );
    }
    cx.results(&[index]);
}

/// `affine.for %i = 0 to 10 step 2 { … }`: bounds are integer literals or `index` values.
fn for_loop(cx: &mut OpConv) {
    let index = cx.intern_type(Type::Index);
    let iv = cx
        .find(NodeKind::ValueDef)
        .map(|d| {
            cx.tokens_of(d)
                .iter()
                .skip(1)
                .map(|&t| cx.token_text(t))
                .collect::<String>()
        })
        .unwrap_or_default();

    // `lb to ub [step s]` arrive as literals (`AttrValue`) or `ValueUse`s in source order; the
    // keywords `to` and `step` between them say which is which. A literal bound becomes an
    // attribute, a value bound an operand (lower first), so the dump can tell them apart.
    let mut slot = 0usize; // 0 lower, 1 upper, 2 step
    let mut step_given = false;
    for item in cx.items() {
        match item {
            crate::parser::convert::dialect::Item::Token(t) => match cx.token_text(t).as_str() {
                "to" => slot = 1,
                "step" => slot = 2,
                _ => {}
            },
            crate::parser::convert::dialect::Item::Node(n) => match cx.kind(n) {
                NodeKind::ValueUse if slot < 2 => {
                    cx.operand(n, Some(index));
                }
                NodeKind::ValueUse => {
                    let at = cx.loc_of(n);
                    cx.unsupported(at, "a step that is not a constant");
                }
                NodeKind::AttrValue => {
                    let value = cx.attr(n);
                    let key = ["lower_bound", "upper_bound", "step"][slot];
                    step_given |= slot == 2;
                    let typed = cx.typed_attr(value, index);
                    cx.set_attr(key, typed);
                }
                _ => {}
            },
        }
    }
    if !step_given {
        let one = cx.intern_attr(AttrValue::Int(cx.int_id(1), TokenSpanIndex::INVALID));
        let typed = cx.typed_attr(one, index);
        cx.set_attr("step", typed);
    }
    // loop-carried values (after the bound operands): the initial values, an argument of the body each, and a result each
    use crate::parser::dialects::scf::convert::{bindings, result_types};
    let declared = result_types(cx);
    let mut entry: Vec<(String, TypeId)> = vec![(iv, index)];
    for (i, (name, init)) in bindings(cx).into_iter().enumerate() {
        let ty = match init {
            Some(init) => {
                let v = cx.operand(init, declared.get(i).copied());
                cx.value_ty(v)
            }
            None => TypeId::POISON,
        };
        entry.push((name, ty));
    }
    let types: Vec<TypeId> = entry.iter().skip(1).map(|(_, t)| *t).collect();
    if let Some(region) = cx.find(NodeKind::Region) {
        let r = cx.region_with(region, RegionKind::SsaCfg, &entry);
        cx.ensure_terminator(r, "affine.yield");
    }
    if let Some(dict) = cx.find(NodeKind::AttrDict) {
        cx.attrs_from(dict);
    }
    cx.results(&types);
}

#[allow(dead_code)]
fn _unused(_: TypeId, _: TokenSpanIndex) {}
