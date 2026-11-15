//! The rarer `memref` ops: moving data without the program in the loop (`dma_start`, `dma_wait`), an update by a region
//! (`generic_atomic_rmw`), and taking a `memref` apart (`extract_strided_metadata`, `extract_aligned_pointer_as_index`).
//!
//! ```text
//! memref.dma_start %src[%i], %dst[%j], %n, %tag[%k] : memref<64xf32>, memref<64xf32>, memref<1xi32>
//! memref.dma_wait %tag[%k], %n : memref<1xi32>
//! %r = memref.generic_atomic_rmw %m[%i] : memref<?xf32> {
//! ^bb0(%current: f32):
//!   %new = arith.addf %current, %v : f32
//!   memref.atomic_yield %new : f32
//! }
//! %base, %offset, %size0, %stride0 = memref.extract_strided_metadata %m : memref<?xf32>      (the results are implied)
//! %p = memref.extract_aligned_pointer_as_index %m : memref<?xf32>
//! ```

use std::fmt;

use dark_lang_diagnostics::errors::diganostic_error::{
    OperandTypeMismatch, TypeMismatch, UnexpectedOperandCount,
};

use crate::{
    lexer::tokens::IrTokenKind::*,
    parser::{
        convert::dialect::{CheckCx, ConvertResult, OpConv},
        cst::{dialect::CstParserResult, node::NodeKind, parser::Parser},
        dialects::shaped::{Kind, colon_shaped, indices, op_uses, shaped, uses_of},
        ir::{
            context::Context,
            dumper::Writer,
            ids::{AttrId, OpId, TypeId},
            module::Module,
            op::Op,
            types::Type,
        },
    },
};

pub(super) const OPS: &[&str] = &[
    "memref.dma_start",
    "memref.dma_wait",
    "memref.generic_atomic_rmw",
    "memref.atomic_yield",
    "memref.extract_strided_metadata",
    "memref.extract_aligned_pointer_as_index",
];

pub(super) fn parse(p: &mut Parser, name: &str) -> Option<CstParserResult> {
    match name {
        // memref.dma_start %src[idx], %dst[idx], %n, %tag[idx] : S, D, T
        "memref.dma_start" => {
            p.value_use();
            p.operands_in(LBracket, RBracket);
            p.expect(Comma);
            p.value_use();
            p.operands_in(LBracket, RBracket);
            p.expect(Comma);
            p.value_use();
            p.expect(Comma);
            p.value_use();
            p.operands_in(LBracket, RBracket);
            p.colon_types();
        }
        // memref.dma_wait %tag[idx], %n : T
        "memref.dma_wait" => {
            p.value_use();
            p.operands_in(LBracket, RBracket);
            p.expect(Comma);
            p.value_use();
            p.colon_type();
        }
        // %r = memref.generic_atomic_rmw %m[%i] : memref<…> { ^bb0(%current: T): … memref.atomic_yield %new : T }
        "memref.generic_atomic_rmw" => {
            p.value_use();
            p.operands_in(LBracket, RBracket);
            p.colon_type();
            p.region();
        }
        "memref.atomic_yield" => {
            p.value_use();
            p.colon_type();
        }
        "memref.extract_strided_metadata" | "memref.extract_aligned_pointer_as_index" => {
            p.value_use();
            p.colon_type();
        }
        _ => return None,
    }
    Some(CstParserResult::Success)
}

pub(super) fn convert(cx: &mut OpConv<'_, '_>, name: &str) -> Option<ConvertResult> {
    match name {
        "memref.dma_start" => dma_start(cx),
        "memref.dma_wait" => dma_wait(cx),
        "memref.generic_atomic_rmw" => generic_atomic_rmw(cx),
        "memref.atomic_yield" => {
            let ty = cx.colon_type();
            if let (Some(&v), Some(ty)) = (op_uses(cx).first(), ty) {
                cx.operand(v, Some(ty));
            }
            cx.results(&[]);
        }
        "memref.extract_strided_metadata" => strided_metadata(cx, name),
        "memref.extract_aligned_pointer_as_index" => {
            if let Some((ty, _)) = colon_shaped(cx, name, Kind::Memref) {
                if let Some(&m) = op_uses(cx).first() {
                    cx.operand(m, Some(ty));
                }
                let index = cx.intern_type(Type::Index);
                cx.results(&[index]);
            }
        }
        _ => return None,
    }
    Some(ConvertResult::Success)
}

/// `memref.dma_start %src[i…], %dst[j…], %n, %tag[k…] : S, D, T`
fn dma_start(cx: &mut OpConv<'_, '_>) {
    let tys = cx.colon_types();
    let [src_ty, dst_ty, tag_ty] = tys[..] else {
        let at = cx.at();
        cx.error(
            at,
            UnexpectedOperandCount::diag(
                "memref.dma_start types",
                "3 (source, destination and tag)",
                tys.len(),
            ),
        );
        return;
    };
    let (Some(src), Some(dst), Some(tag)) = (
        shaped(cx.ctx(), src_ty, Kind::Memref),
        shaped(cx.ctx(), dst_ty, Kind::Memref),
        shaped(cx.ctx(), tag_ty, Kind::Memref),
    ) else {
        let (at, found) = (cx.at(), cx.type_string(src_ty));
        cx.error(
            at,
            OperandTypeMismatch::diag("the operands", "memref.dma_start", "memref types", &found),
        );
        return;
    };
    let index = cx.intern_type(Type::Index);
    let uses = op_uses(cx);
    let lists = cx.find_all(NodeKind::OperandList);
    let list_uses =
        |cx: &OpConv, k: usize| lists.get(k).map(|l| uses_of(cx, *l)).unwrap_or_default();
    let (Some(&s), Some(&d), Some(&n), Some(&t)) =
        (uses.first(), uses.get(1), uses.get(2), uses.get(3))
    else {
        return;
    };
    cx.operand(s, Some(src_ty));
    for u in list_uses(cx, 0) {
        cx.operand(u, Some(index));
    }
    cx.operand(d, Some(dst_ty));
    for u in list_uses(cx, 1) {
        cx.operand(u, Some(index));
    }
    cx.operand(n, Some(index));
    cx.operand(t, Some(tag_ty));
    for u in list_uses(cx, 2) {
        cx.operand(u, Some(index));
    }
    for (k, rank) in [(0, src.rank()), (1, dst.rank()), (2, tag.rank())] {
        let got = list_uses(cx, k).len();
        if got != rank {
            let at = cx.at();
            cx.error(
                at,
                UnexpectedOperandCount::diag(
                    "memref.dma_start indices",
                    &format!("{rank} (one per dimension)"),
                    got,
                ),
            );
        }
    }
    if src.elem != dst.elem {
        let (at, to) = (cx.at(), cx.type_string(dst_ty));
        cx.error(
            at,
            TypeMismatch::diag(
                "the destination",
                "memref.dma_start",
                &to,
                "memory of the source's element type",
            ),
        );
    }
    cx.results(&[]);
}

/// `memref.dma_wait %tag[k…], %n : T`
fn dma_wait(cx: &mut OpConv<'_, '_>) {
    let Some((ty, s)) = colon_shaped(cx, "memref.dma_wait", Kind::Memref) else {
        return;
    };
    let index = cx.intern_type(Type::Index);
    let uses = op_uses(cx);
    if let (Some(&t), Some(&n)) = (uses.first(), uses.get(1)) {
        cx.operand(t, Some(ty));
        indices(cx, "memref.dma_wait", s.rank());
        cx.operand(n, Some(index));
    }
    cx.results(&[]);
}

fn generic_atomic_rmw(cx: &mut OpConv<'_, '_>) {
    let Some((ty, s)) = colon_shaped(cx, "memref.generic_atomic_rmw", Kind::Memref) else {
        return;
    };
    if let Some(&m) = op_uses(cx).first() {
        cx.operand(m, Some(ty));
    }
    indices(cx, "memref.generic_atomic_rmw", s.rank());
    if let Some(region) = cx.find(NodeKind::Region) {
        cx.region(region);
    }
    cx.results(&[s.elem]);
}

/// The base buffer (a rank 0 memref of the element), the offset, and a size and a stride for each dimension.
fn strided_metadata(cx: &mut OpConv<'_, '_>, name: &str) {
    let Some((ty, s)) = colon_shaped(cx, name, Kind::Memref) else {
        return;
    };
    if let Some(&m) = op_uses(cx).first() {
        cx.operand(m, Some(ty));
    }
    let index = cx.intern_type(Type::Index);
    let base = cx.intern_type(Type::Memref {
        elem: s.elem,
        dims: Default::default(),
        attrs: AttrId::INVALID,
    });
    let mut results = vec![base, index];
    results.extend(std::iter::repeat(index).take(2 * s.rank()));
    cx.results(&results);
}

/// What an atomic region yields is the element it updates.
pub(super) fn check(cx: &mut CheckCx<'_>, ops: &[OpId]) {
    for &op in ops {
        let m = cx.module();
        if m.get_string(m.op(op).name) != "memref.atomic_yield" {
            continue;
        }
        let Some(block) = m.blocks.get(m.op(op).parent) else {
            continue;
        };
        let Some(owner) = m
            .regions
            .get(block.parent)
            .map(|r| r.parent)
            .and_then(|o| m.ops.get(o))
        else {
            continue;
        };
        if m.get_string(owner.name) != "memref.generic_atomic_rmw" {
            continue;
        }
        let want: Vec<TypeId> = owner.results.iter().map(|(v, _)| m.value(*v).ty).collect();
        let got: Vec<TypeId> = m
            .op(op)
            .operands
            .iter()
            .map(|u| m.value(u.value).ty)
            .collect();
        if want != got {
            let (found, expected) = (
                got.first()
                    .map_or("nothing".to_owned(), |t| cx.type_string(*t)),
                want.first()
                    .map_or("nothing".to_owned(), |t| cx.type_string(*t)),
            );
            cx.error_at_op(
                op,
                dark_lang_diagnostics::errors::diganostic_error::YieldTypeMismatch::diag(
                    0, &found, &expected,
                ),
            );
        }
    }
}

pub(super) fn dump(
    w: &mut Writer<'_>,
    ctx: &Context,
    module: &Module,
    op: &Op,
) -> Option<fmt::Result> {
    let name = module.get_string(op.name);
    // (an op that did not convert has no operands: it is printed as any op is)
    if op.operands.is_empty() {
        return None;
    }
    let ty_of = |i: usize| module.value(op.operands[i].value).ty;
    let rank_of = |i: usize| match ctx.get_type(ty_of(i).base()) {
        Some(Type::Memref { dims, .. }) => dims.len(),
        _ => 0,
    };
    Some((|| match name {
        "memref.dma_start" => {
            let (r1, rest) = (rank_of(0), op.operands.len());
            let d = 1 + r1;
            let r2 = rank_of(d);
            let (n, t) = (d + 1 + r2, d + 2 + r2);
            if t >= rest {
                return Err(fmt::Error);
            }
            w.write_str("memref.dma_start ")?;
            w.write_uses(module, &op.operands[0..1])?;
            w.write_str("[")?;
            w.write_uses(module, &op.operands[1..d])?;
            w.write_str("], ")?;
            w.write_uses(module, &op.operands[d..d + 1])?;
            w.write_str("[")?;
            w.write_uses(module, &op.operands[d + 1..n])?;
            w.write_str("], ")?;
            w.write_uses(module, &op.operands[n..n + 1])?;
            w.write_str(", ")?;
            w.write_uses(module, &op.operands[t..t + 1])?;
            w.write_str("[")?;
            w.write_uses(module, &op.operands[t + 1..])?;
            w.write_str("] : ")?;
            w.write_type(ctx, module, ty_of(0))?;
            w.write_str(", ")?;
            w.write_type(ctx, module, ty_of(d))?;
            w.write_str(", ")?;
            w.write_type(ctx, module, ty_of(t))
        }
        "memref.dma_wait" => {
            let r = rank_of(0);
            w.write_str("memref.dma_wait ")?;
            w.write_uses(module, &op.operands[0..1])?;
            w.write_str("[")?;
            w.write_uses(module, &op.operands[1..1 + r])?;
            w.write_str("], ")?;
            w.write_uses(module, &op.operands[1 + r..])?;
            w.write_str(" : ")?;
            w.write_type(ctx, module, ty_of(0))
        }
        "memref.generic_atomic_rmw" => {
            w.write_str("memref.generic_atomic_rmw ")?;
            w.write_uses(module, &op.operands[0..1])?;
            w.write_str("[")?;
            w.write_uses(module, &op.operands[1..])?;
            w.write_str("] : ")?;
            w.write_type(ctx, module, ty_of(0))?;
            w.write_str(" ")?;
            w.write_region_body(
                ctx,
                module,
                *op.regions.first().ok_or(fmt::Error)?,
                true,
                None,
            )
        }
        "memref.atomic_yield" => {
            w.write_str("memref.atomic_yield ")?;
            w.write_uses(module, &op.operands)?;
            w.write_str(" : ")?;
            w.write_type(ctx, module, ty_of(0))
        }
        "memref.extract_strided_metadata" | "memref.extract_aligned_pointer_as_index" => {
            w.write_str(name)?;
            w.write_str(" ")?;
            w.write_uses(module, &op.operands)?;
            w.write_str(" : ")?;
            w.write_type(ctx, module, ty_of(0))
        }
        _ => Err(fmt::Error),
    })())
    .filter(|_| OPS.contains(&name))
}
