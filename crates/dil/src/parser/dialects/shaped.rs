//! Shared by `memref` and `tensor`: looking into shaped types.

use crate::parser::ir::{
    context::Context,
    ids::TypeId,
    types::{Dim, Type},
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Kind {
    Memref,
    Tensor,
}

#[derive(Debug, Clone)]
pub(crate) struct Shaped {
    pub elem: TypeId,
    pub dims: Vec<Dim>,
}

impl Shaped {
    pub fn rank(&self) -> usize {
        self.dims.len()
    }

    /// How many dimensions are `?`: the sizes an allocation must be given.
    pub fn dynamic(&self) -> usize {
        self.dims
            .iter()
            .filter(|d| matches!(d, Dim::Dynamic))
            .count()
    }

    /// The number of elements, when every dimension is fixed.
    pub fn elements(&self) -> Option<u64> {
        self.dims
            .iter()
            .try_fold(1u64, |n, d| d.value().and_then(|v| n.checked_mul(v)))
    }
}

pub(crate) fn shaped(ctx: &Context, ty: TypeId, kind: Kind) -> Option<Shaped> {
    match (ctx.get_type(ty.base())?, kind) {
        (Type::Memref { elem, dims, .. }, Kind::Memref)
        | (Type::Tensor { elem, dims, .. }, Kind::Tensor) => Some(Shaped {
            elem: *elem,
            dims: dims.to_vec(),
        }),
        _ => None,
    }
}

/// Whether a cast from `a` to `b` only forgets or fixes dimensions: same element type and rank,
/// and each dimension equal or `?` on one side.
pub(crate) fn cast_compatible(a: &Shaped, b: &Shaped) -> bool {
    a.elem == b.elem
        && a.rank() == b.rank()
        && a.dims.iter().zip(&b.dims).all(|(x, y)| match (x, y) {
            (Dim::Fixed(m), Dim::Fixed(n)) => m == n,
            _ => true,
        })
}

// MARK: Conversion helpers shared by the two dialects

use dark_lang_diagnostics::errors::diganostic_error::{
    OperandTypeMismatch, TypeMismatch, UnexpectedOperandCount,
};

use crate::parser::{
    convert::dialect::OpConv,
    cst::{NodeId, node::NodeKind},
};

/// The `ValueUse` children of `node`.
pub(crate) fn uses_of(cx: &OpConv, node: NodeId) -> Vec<NodeId> {
    cx.children(node)
        .into_iter()
        .filter(|&n| cx.kind(n) == NodeKind::ValueUse)
        .collect()
}

/// The direct `ValueUse` children of the op node.
pub(crate) fn op_uses(cx: &OpConv) -> Vec<NodeId> {
    uses_of(cx, cx.node())
}

/// The operands of the `OperandList` child as `index` values, `want` of them.
pub(crate) fn indices(cx: &mut OpConv, name: &str, want: usize) {
    let index = cx.intern_type(Type::Index);
    let list = cx.find(NodeKind::OperandList);
    let uses = list.map(|l| uses_of(cx, l)).unwrap_or_default();
    let got = uses.len();
    for u in uses {
        cx.operand(u, Some(index));
    }
    if got != want {
        let at = cx.at();
        cx.error(
            at,
            UnexpectedOperandCount::diag(name, &format!("{want} (one per dimension)"), got),
        );
    }
}

/// The type after the `:` of a `TypeSign`, checked to be a `kind`.
pub(crate) fn colon_shaped(cx: &mut OpConv, name: &str, kind: Kind) -> Option<(TypeId, Shaped)> {
    let ty = cx.colon_type()?;
    match shaped(cx.ctx(), ty, kind) {
        Some(s) => Some((ty, s)),
        None => {
            let (at, found) = (cx.at(), cx.type_string(ty));
            let want = match kind {
                Kind::Memref => "a memref type",
                Kind::Tensor => "a tensor type",
            };
            cx.error(
                at,
                OperandTypeMismatch::diag("the operand", name, want, &found),
            );
            None
        }
    }
}

/// The two types of a `CastTypeSig`, each checked to be a `kind`.
pub(crate) fn cast_shaped(
    cx: &mut OpConv,
    name: &str,
    kind: Kind,
) -> Option<((TypeId, Shaped), (TypeId, Shaped))> {
    let sign = cx.find(NodeKind::CastTypeSig)?;
    let nodes = cx.children(sign);
    let [a, b] = nodes.as_slice() else {
        return None;
    };
    let (a, b) = (cx.ty(*a), cx.ty(*b));
    let (Some(sa), Some(sb)) = (shaped(cx.ctx(), a, kind), shaped(cx.ctx(), b, kind)) else {
        let (at, found) = (cx.at(), cx.type_string(a));
        cx.error(
            at,
            OperandTypeMismatch::diag("the operand", name, "shaped types of one kind", &found),
        );
        return None;
    };
    Some(((a, sa), (b, sb)))
}

/// Reports a `cast` between shapes that cannot be reconciled.
pub(crate) fn check_cast(cx: &mut OpConv, name: &str, a: (TypeId, &Shaped), b: (TypeId, &Shaped)) {
    if !cast_compatible(a.1, b.1) {
        let (at, from, to) = (cx.at(), cx.type_string(a.0), cx.type_string(b.0));
        cx.error(
            at,
            TypeMismatch::diag(
                "the operand",
                name,
                &to,
                &format!("a shape compatible with {from}"),
            ),
        );
    }
}

// MARK: Slices: `[offsets][sizes][strides]`, shared by `memref.subview` and the `tensor` slice ops

/// The three bracketed lists of a slice: an entry is a value or an integer.
pub(crate) fn parse_slice_lists(p: &mut crate::parser::cst::parser::Parser) {
    use crate::lexer::tokens::IrTokenKind::{Comma, LBracket, Percentage, RBracket};
    for _ in 0..3 {
        let list = p.start();
        if p.expect(LBracket) {
            p.delimited(RBracket, Some(Comma), |p| {
                if p.at(Percentage) {
                    p.value_use();
                } else {
                    p.attr_value_untyped();
                }
            });
        }
        list.complete(p, NodeKind::ExprList);
    }
}

/// `: S <word> D`, the two types of a cast-like op (`to`, or `into`).
pub(crate) fn parse_type_pair(p: &mut crate::parser::cst::parser::Parser, word: &str) {
    use crate::lexer::tokens::IrTokenKind::Colon;
    let m = p.start();
    if p.expect(Colon) {
        p.ty();
        p.expect_kw(word);
        p.ty();
    }
    m.complete(p, NodeKind::CastTypeSig);
}

/// One bracketed list of entries as attribute values: an integer for an entry that is one, a unit for one that is
/// an `index` value (which becomes the next operand).
pub(crate) fn entries(cx: &mut OpConv, list: NodeId) -> Vec<crate::parser::ir::attr::AttrValue> {
    use crate::parser::ir::{attr::AttrValue, loc::TokenSpanIndex};
    let index = cx.intern_type(Type::Index);
    let mut found = Vec::new();
    for item in cx.children(list) {
        match cx.kind(item) {
            NodeKind::ValueUse => {
                cx.operand(item, Some(index));
                found.push(AttrValue::Unit(TokenSpanIndex::INVALID));
            }
            _ => {
                let id = cx.attr(item);
                match cx.ctx().get_attr(id).cloned() {
                    Some(int @ AttrValue::Int(..)) => found.push(int),
                    _ => {
                        let at = cx.at();
                        cx.unsupported(
                            at,
                            "an entry that is neither an index value nor an integer",
                        );
                    }
                }
            }
        }
    }
    found
}

/// The lists of a slice become the attributes `static_offsets`, `static_sizes`, `static_strides` (an integer
/// for an entry that is one, a unit for one that is a value) and the values their operands, in that order.
/// There is one entry per dimension in each list.
pub(crate) fn slice_lists(cx: &mut OpConv, name: &str, rank: usize) {
    use crate::parser::ir::{attr::AttrValue, loc::TokenSpanIndex};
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
                            cx.unsupported(
                                at,
                                "an entry that is neither an index value nor an integer",
                            );
                        }
                    }
                }
            }
        }
        if entries.len() != rank {
            let at = cx.at();
            cx.error(
                at,
                UnexpectedOperandCount::diag(
                    name,
                    &format!("{rank} (one per dimension in each list)"),
                    entries.len(),
                ),
            );
        }
        let list = cx.intern_attr(AttrValue::List(entries, TokenSpanIndex::INVALID));
        cx.set_attr(key, list);
    }
}

/// The entries of a list attribute `key` of `op`.
pub(crate) fn list_attr(
    ctx: &Context,
    module: &crate::parser::ir::module::Module,
    op: &crate::parser::ir::op::Op,
    key: &str,
) -> Option<Vec<crate::parser::ir::attr::AttrValue>> {
    use crate::parser::ir::attr::AttrValue;
    match ctx.get_attr(op.attrs) {
        Some(AttrValue::Dict(items, _)) => {
            let key = module.attr_key(key);
            items
                .iter()
                .find(|(k, _)| *k == key)
                .and_then(|(_, v)| match ctx.get_attr(*v) {
                    Some(AttrValue::List(entries, _)) => Some(entries.clone()),
                    _ => None,
                })
        }
        _ => None,
    }
}

/// Prints a bracketed list of entries: integers as they are, values from the operands starting at `next`.
/// Returns where the next list's values start.
pub(crate) fn write_entries(
    w: &mut crate::parser::ir::dumper::Writer<'_>,
    module: &crate::parser::ir::module::Module,
    op: &crate::parser::ir::op::Op,
    entries: &[crate::parser::ir::attr::AttrValue],
    mut next: usize,
) -> Result<usize, std::fmt::Error> {
    use crate::parser::ir::attr::AttrValue;
    w.write_str("[")?;
    for (i, entry) in entries.iter().enumerate() {
        if i != 0 {
            w.write_str(", ")?;
        }
        match entry {
            AttrValue::Int(id, _) => w.write_str(
                &module
                    .get_int(*id)
                    .map_or("?".to_owned(), |n| n.to_string()),
            )?,
            _ => {
                if let Some(used) = op.operands.get(next..next + 1) {
                    w.write_uses(module, used)?;
                }
                next += 1;
            }
        }
    }
    w.write_str("]")?;
    Ok(next)
}

/// Prints the three lists of a slice op whose values start at operand `from`.
pub(crate) fn write_slice(
    w: &mut crate::parser::ir::dumper::Writer<'_>,
    ctx: &Context,
    module: &crate::parser::ir::module::Module,
    op: &crate::parser::ir::op::Op,
    from: usize,
) -> std::fmt::Result {
    use crate::parser::ir::attr::AttrValue;
    let list = |key: &str| match ctx.get_attr(op.attrs) {
        Some(AttrValue::Dict(items, _)) => {
            let key = module.attr_key(key);
            items
                .iter()
                .find(|(k, _)| *k == key)
                .and_then(|(_, v)| match ctx.get_attr(*v) {
                    Some(AttrValue::List(entries, _)) => Some(entries.clone()),
                    _ => None,
                })
        }
        _ => None,
    };
    let mut next = from;
    for key in ["static_offsets", "static_sizes", "static_strides"] {
        w.write_str("[")?;
        for (i, entry) in list(key).unwrap_or_default().iter().enumerate() {
            if i != 0 {
                w.write_str(", ")?;
            }
            match entry {
                AttrValue::Int(id, _) => w.write_str(
                    &module
                        .get_int(*id)
                        .map_or("?".to_owned(), |n| n.to_string()),
                )?,
                _ => {
                    if let Some(used) = op.operands.get(next..next + 1) {
                        w.write_uses(module, used)?;
                    }
                    next += 1;
                }
            }
        }
        w.write_str("]")?;
    }
    Ok(())
}

/// `[[0, 1], [2]]`: groups of dimensions.
pub(crate) fn parse_reassociation(p: &mut crate::parser::cst::parser::Parser) {
    use crate::lexer::tokens::IrTokenKind::{Comma, LBracket, RBracket};
    let outer = p.start();
    if p.expect(LBracket) {
        p.delimited(RBracket, Some(Comma), |p| {
            let group = p.start();
            if p.expect(LBracket) {
                p.delimited(RBracket, Some(Comma), |p| {
                    p.attr_value_untyped();
                });
            }
            group.complete(p, NodeKind::ExprList);
        });
    }
    outer.complete(p, NodeKind::ExprList);
}

/// `[1, 0]` or `[2, %n, 4]`: a value or an integer each.
pub(crate) fn parse_flat_list(p: &mut crate::parser::cst::parser::Parser) {
    use crate::lexer::tokens::IrTokenKind::{Comma, LBracket, Percentage, RBracket};
    let list = p.start();
    if p.expect(LBracket) {
        p.delimited(RBracket, Some(Comma), |p| {
            if p.at(Percentage) {
                p.value_use();
            } else {
                p.attr_value_untyped();
            }
        });
    }
    list.complete(p, NodeKind::ExprList);
}
