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
