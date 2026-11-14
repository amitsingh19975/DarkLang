//! The `index` dialect: arithmetic on `index`, as MLIR writes it. The ops are the `arith` ones on `index`, so the converter turns each into its
//! `arith` op (`index.add` is `arith.addi : index`): everything that runs, optimizes or compiles `arith` runs this.
//!
//! ```text
//! %c = index.constant 42                  %t = index.bool.constant true
//! %s = index.add %a, %b                   (sub mul divs divu ceildivs ceildivu floordivs floordivu rems remu
//!                                          maxs maxu mins minu shl shrs shru and or xor)
//! %p = index.cmp slt(%a, %b)              (eq ne slt sle sgt sge ult ule ugt uge)
//! %i = index.casts %x : i32 to index      %j = index.castu %i : index to i64
//! %w = index.sizeof                       the width of an index in bits (64: the target is not known when converting), as an index
//! ```

use smallvec::SmallVec;

use crate::{
    lexer::tokens::IrTokenKind::*,
    parser::{
        convert::dialect::{ConvertResult, IrConverter, OpConv},
        cst::{
            dialect::{CstParserResult, IrCstParser},
            node::NodeKind,
            parser::Parser,
        },
        ir::{
            attr::AttrValue,
            dialect::{dialect::IrDialect, match_rule::MatchRule},
            flags::OpFlags,
            types::Type,
        },
    },
};

/// The `index` binary ops and the `arith` op each is.
const BINARY: &[(&str, &str)] = &[
    ("index.add", "arith.addi"),
    ("index.sub", "arith.subi"),
    ("index.mul", "arith.muli"),
    ("index.divs", "arith.divsi"),
    ("index.divu", "arith.divui"),
    ("index.ceildivs", "arith.ceildivsi"),
    ("index.ceildivu", "arith.ceildivui"),
    ("index.floordivs", "arith.floordivsi"),
    ("index.rems", "arith.remsi"),
    ("index.remu", "arith.remui"),
    ("index.maxs", "arith.maxsi"),
    ("index.maxu", "arith.maxui"),
    ("index.mins", "arith.minsi"),
    ("index.minu", "arith.minui"),
    ("index.shl", "arith.shli"),
    ("index.shrs", "arith.shrsi"),
    ("index.shru", "arith.shrui"),
    ("index.and", "arith.andi"),
    ("index.or", "arith.ori"),
    ("index.xor", "arith.xori"),
];

const PREDICATES: &[&str] = &["eq", "ne", "slt", "sle", "sgt", "sge", "ult", "ule", "ugt", "uge"];

const OTHER: &[&str] = &[
    "index.floordivu",
    "index.cmp",
    "index.constant",
    "index.bool.constant",
    "index.casts",
    "index.castu",
    "index.sizeof",
];

fn binary(name: &str) -> Option<&'static str> {
    if name == "index.floordivu" {
        // floor and truncation agree for unsigned values
        return Some("arith.divui");
    }
    BINARY.iter().find(|(n, _)| *n == name).map(|(_, a)| *a)
}

#[derive(Debug, Default)]
pub struct IndexDialect;

impl IrCstParser for IndexDialect {
    fn parse_op(&self, p: &mut Parser, name: &str) -> CstParserResult {
        if binary(name).is_some() {
            p.operands();
            p.opt_attr_dict();
            return CstParserResult::Success;
        }
        match name {
            "index.cmp" => {
                p.expect(Identifier);
                if p.expect(LParen) {
                    p.operands();
                    p.expect(RParen);
                }
                p.opt_attr_dict();
            }
            "index.constant" | "index.bool.constant" => {
                p.opt_attr_dict();
                p.attr_value();
            }
            "index.casts" | "index.castu" => {
                p.operands();
                p.opt_attr_dict();
                let m = p.start();
                if p.expect(Colon) {
                    p.ty();
                    p.expect_kw("to");
                    p.ty();
                }
                m.complete(p, NodeKind::CastTypeSig);
            }
            "index.sizeof" => {
                p.opt_attr_dict();
            }
            _ => return CstParserResult::Skip,
        }
        CstParserResult::Success
    }
}

impl IrConverter for IndexDialect {
    fn convert_op(&self, cx: &mut OpConv<'_, '_>, name: &str) -> ConvertResult {
        let index = cx.intern_type(Type::Index);
        let i1 = cx.intern_type(Type::Integer(1));
        let pure = OpFlags::PURE;
        if let Some(target) = binary(name) {
            let list = cx.find(NodeKind::OperandList);
            if let Some(dict) = cx.find(NodeKind::AttrDict) {
                cx.attrs_from(dict);
            }
            if let Some(list) = list {
                cx.operands(list, Some(index));
            }
            cx.results(&[index]);
            cx.rename(target);
            cx.add_flags(pure);
            return ConvertResult::Success;
        }
        match name {
            "index.cmp" => {
                let at = cx.at();
                if let Some(&token) = cx.tokens().first() {
                    let pred = cx.token_text(token);
                    if !PREDICATES.contains(&pred.as_str()) {
                        let list = PREDICATES.join(", ");
                        cx.unsupported(token, &format!("the predicate `{pred}` (one of {list})"));
                    }
                    let attr = cx.str_attr(&pred);
                    cx.set_attr("predicate", attr);
                } else {
                    cx.unsupported(at, "`index.cmp` without a predicate");
                }
                let list = cx.find(NodeKind::OperandList);
                if let Some(dict) = cx.find(NodeKind::AttrDict) {
                    cx.attrs_from(dict);
                }
                if let Some(list) = list {
                    cx.operands(list, Some(index));
                }
                cx.results(&[i1]);
                cx.rename("arith.cmpi");
                cx.add_flags(pure);
            }
            "index.constant" | "index.bool.constant" => {
                if let Some(dict) = cx.find(NodeKind::AttrDict) {
                    cx.attrs_from(dict);
                }
                let Some(node) = cx.find(NodeKind::AttrValue) else {
                    return ConvertResult::Success;
                };
                let value = cx.attr(node);
                let ty = if name == "index.constant" { index } else { i1 };
                let ok = match cx.ctx().get_attr(value) {
                    Some(AttrValue::Int(..)) => name == "index.constant",
                    Some(AttrValue::Bool(..)) => name == "index.bool.constant",
                    _ => false,
                };
                if !ok {
                    let at = cx.at();
                    cx.unsupported(at, if name == "index.constant" { "an index constant that is not an integer" } else { "a bool constant that is not true or false" });
                    return ConvertResult::Success;
                }
                let typed = cx.typed_attr(value, ty);
                cx.set_attr("value", typed);
                cx.results(&[ty]);
                cx.rename("arith.constant");
                cx.add_flags(pure | OpFlags::IS_CONST);
            }
            "index.casts" | "index.castu" => {
                let Some(sign) = cx.find(NodeKind::CastTypeSig) else {
                    return ConvertResult::Success;
                };
                let tys: SmallVec<[_; 2]> = cx.children(sign).into_iter().map(|n| cx.ty(n)).collect();
                let [src, dst] = tys.as_slice() else {
                    return ConvertResult::Success;
                };
                let list = cx.find(NodeKind::OperandList);
                if let Some(dict) = cx.find(NodeKind::AttrDict) {
                    cx.attrs_from(dict);
                }
                if let Some(list) = list {
                    cx.operands(list, Some(*src));
                }
                cx.results(&[*dst]);
                cx.rename(if name == "index.casts" { "arith.index_cast" } else { "arith.index_castui" });
                cx.add_flags(pure);
            }
            "index.sizeof" => {
                // the target is not known while converting: 64 bits, as the VM's `index` is
                let bits = 64i128;
                let int = cx.int_id(bits);
                let value = cx.intern_attr(AttrValue::Int(int, crate::parser::ir::loc::TokenSpanIndex::INVALID));
                let typed = cx.typed_attr(value, index);
                cx.set_attr("value", typed);
                cx.results(&[index]);
                cx.rename("arith.constant");
                cx.add_flags(pure | OpFlags::IS_CONST);
            }
            _ => return ConvertResult::Skip,
        }
        ConvertResult::Success
    }
}

impl IrDialect for IndexDialect {
    fn name(&self) -> &'static str {
        "index"
    }

    fn match_rules(&self) -> &'static [MatchRule] {
        &[MatchRule::Prefix("index.")]
    }

    fn valid_ops(&self) -> &'static [&'static str] {
        &[]
    }

    fn as_cst_parser(&self) -> Option<&dyn IrCstParser> {
        Some(self)
    }

    fn as_converter(&self) -> Option<&dyn IrConverter> {
        Some(self)
    }
}

#[allow(dead_code)]
fn _ops() -> &'static [&'static str] {
    OTHER
}

#[cfg(test)]
mod tests;
