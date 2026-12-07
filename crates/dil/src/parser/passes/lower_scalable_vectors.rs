//! `lower-scalable-vectors`: specializes scalable vectors (`vector<[N]xT>`) and `vector.vscale` to
//! fixed-width vectors (`vector<(N * k)xT>`) and constant `k` on targets without native scalable
//! SIMD (NEON, SSE2/AVX2/AVX-512, Wasm SIMD128, scalar targets).
//!
//! On targets with native scalable SIMD (ARM SVE/SVE2, RISC-V RVV, or a host with hardware
//! streaming SVE/SVE where `vscale() > 1`), scalable vectors are left untouched so LLVM emits
//! native VLA instructions.
//!
//! Placing this pass **early** in `OPT` and `FOR_MLIR` (right after `target-eval` / `specialize`)
//! guarantees that fixed-SIMD targets run every downstream optimization pass (`sroa`, `vrp`,
//! `licm`, `inline`, `hl-egraph`, `niche-simd`, LLVM `-O3`) on plain fixed vectors with constant
//! lane counts, while keeping the exact same Dark source portable across SVE and RVV.

use ahash::AHashMap;
use dark_lang_features::{cpu::CpuModel, target::TargetSpec};

use crate::parser::{
    ir::{
        attr::AttrValue,
        context::Context,
        ids::{AttrId, OpId, TypeId, ValueId},
        loc::TokenSpanIndex,
        types::{Field, GenericArg, Type, TypeSig, VecDim},
        value::ValueDef,
    },
    pass::{Effect, Pass, PassCx, PassResult},
    rewrite::{OpSpec, PatternSet, Rewriter, apply_patterns_once},
};

/// Rewrites scalable vectors and `vector.vscale` to fixed-width equivalents when the target does
/// not support native scalable SIMD.
#[derive(Clone, Copy, Debug, Default)]
pub struct LowerScalableVectorsPass {
    /// Explicit override for `vscale` factor (used by tests and custom pipelines). When `None`,
    /// the pass queries `module.target`.
    pub forced_factor: Option<u32>,
}

impl LowerScalableVectorsPass {
    /// Always lowers scalable vectors using `factor` as the compile-time `vscale` multiplier.
    pub const fn with_factor(factor: u32) -> Self {
        Self {
            forced_factor: Some(factor),
        }
    }
}

/// Returns `Some(k)` when `target` should lower `vector<[N]xT>` to `vector<(N * k)xT>` and
/// `vector.vscale` to `k`, or `None` when the target executes scalable vectors natively.
pub fn target_vscale_factor(target: &TargetSpec) -> Option<u32> {
    if target.vec_ext.is_scalable()
        || target.has_feature("sve")
        || target.has_feature("sve2")
        || target.has_feature("sme")
        || target.has_feature("v")
        || target.has_feature("rvv")
    {
        return None;
    }
    // When compiling for the running host itself, preserve native scalable execution if the host
    // actually has hardware scalable vectors (e.g., Apple M4 SME or Linux SVE with `vscale > 1`).
    if target.cpu == CpuModel::Native
        && target.triple.arch.is_current()
        && crate::vm::memory::vscale() > 1
    {
        return None;
    }
    let bits = target.vec_ext.register_bits().unwrap_or(128);
    Some((bits / 128).max(1))
}

impl Pass for LowerScalableVectorsPass {
    fn name(&self) -> &'static str {
        "lower-scalable-vectors"
    }

    fn effect(&self) -> Effect {
        Effect::Mutates
    }

    fn run(&mut self, cx: &mut PassCx<'_>, target: OpId) -> PassResult {
        let factor = match self.forced_factor {
            Some(k) => k.max(1),
            None => match target_vscale_factor(&cx.module().target) {
                Some(k) => k,
                None => return Ok(()),
            },
        };

        let (module, ctx) = (cx.module(), cx.ctx());

        // Fast path: most modules contain neither scalable vector types nor `vscale` ops.
        let any_scalable = module.values.iter().any(|(_, v)| has_scalable(ctx, v.ty))
            || module
                .regions
                .iter()
                .any(|(_, r)| r.params.iter().any(|p| has_scalable(ctx, p.ty)))
            || module.ops.iter().any(|(_, op)| {
                let name = module.get_string(op.name);
                matches!(name, "vector.vscale" | "llvm.intr.vscale")
                    || attr_has_scalable(ctx, op.attrs)
            });

        if !any_scalable {
            return Ok(());
        }

        let mut conv = Converter::new(factor);
        for (_, v) in module.values.iter() {
            if has_scalable(ctx, v.ty) {
                conv.convert(ctx, v.ty);
            }
        }
        for (_, region) in module.regions.iter() {
            for param in &region.params {
                if has_scalable(ctx, param.ty) {
                    conv.convert(ctx, param.ty);
                }
            }
        }

        let mut attr_edits: Vec<(OpId, String, AttrId)> = Vec::new();
        for (id, op) in module.ops.iter() {
            let Some(AttrValue::Dict(items, _)) = ctx.get_attr(op.attrs) else {
                continue;
            };
            for (key, value) in items {
                let Some(old) = ctx.get_attr(*value) else {
                    continue;
                };
                if let Some(new) = convert_attr(ctx, &mut conv, old) {
                    attr_edits.push((id, module.get_string(*key).to_owned(), ctx.intern_attr(new)));
                }
            }
        }

        let ctx_shared = cx.ctx_shared();
        {
            let mut editor = cx.edit()?;
            if !conv.done.is_empty() {
                editor.retype_values(&mut |ty| conv.done.get(&ty).copied().unwrap_or(ty));
            }
            for (op, key, value) in attr_edits {
                editor.set_attr(ctx_shared, op, &key, value);
            }
        }

        // Replace `vector.vscale` and `llvm.intr.vscale` with `arith.constant <factor> : <ty>`.
        let mut patterns = PatternSet::new();
        let f_val = factor as i128;
        patterns
            .on("vector.vscale")
            .named("lower-vector-vscale")
            .run(move |rw, op| {
                let res_val = rw.module().op(op).results.first()?.0;
                let res_ty = rw.module().value(res_val).ty;
                let iid = rw.module().intern_int(f_val);
                let inner = rw.ctx().intern_attr(AttrValue::Int(iid, TokenSpanIndex::INVALID));
                let typed = rw.ctx().intern_attr(AttrValue::Typed {
                    value: inner,
                    ty: res_ty,
                    span: TokenSpanIndex::INVALID,
                });
                rw.replace_with(
                    op,
                    OpSpec::new("arith.constant")
                        .result(res_ty)
                        .attr("value", typed),
                )
            });
        patterns
            .on("llvm.intr.vscale")
            .named("lower-llvm-vscale")
            .run(move |rw, op| {
                let res_val = rw.module().op(op).results.first()?.0;
                let res_ty = rw.module().value(res_val).ty;
                let iid = rw.module().intern_int(f_val);
                let inner = rw.ctx().intern_attr(AttrValue::Int(iid, TokenSpanIndex::INVALID));
                let typed = rw.ctx().intern_attr(AttrValue::Typed {
                    value: inner,
                    ty: res_ty,
                    span: TokenSpanIndex::INVALID,
                });
                rw.replace_with(
                    op,
                    OpSpec::new("arith.constant")
                        .result(res_ty)
                        .attr("value", typed),
                )
            });
        // Lower scalable-fallback mask reductions (`countOnes`, `firstSet`, `lastSet`) to native
        // bitmask ops (`llvm.bitcast <N x i1> -> iN` + `math.ctpop`/`cttz`/`ctlz`) when `N <= 64`.
        patterns
            .on("vector.reduction")
            .named("lower-fixed-mask-reduction")
            .run(rewrite_fixed_mask_reduction);
        apply_patterns_once(cx, target, patterns)?;
        Ok(())
    }
}

fn dict_kind_str<'a>(
    ctx: &Context,
    module: &'a crate::parser::ir::module::Module,
    op: OpId,
    key: &str,
) -> Option<&'a str> {
    let AttrValue::Dict(items, _) = ctx.get_attr(module.op(op).attrs)? else {
        return None;
    };
    for (k, v) in items {
        if module.get_string(*k) == key {
            return match ctx.get_attr(*v)? {
                AttrValue::Str(s, _) => Some(module.get_string(*s)),
                _ => None,
            };
        }
    }
    None
}

/// If `ty` is a fixed 1D mask vector `vector<Nxi1>` with `1 <= N <= 64`, returns `Some(N)`.
fn fixed_mask_lanes(ctx: &Context, ty: TypeId) -> Option<u32> {
    let Type::Vector { elem, dims } = ctx.get_type(ty.base())? else {
        return None;
    };
    if dims.len() != 1 {
        return None;
    }
    let VecDim::Fixed(n) = dims[0] else {
        return None;
    };
    if n == 0 || n > 64 {
        return None;
    }
    match ctx.get_type(elem.base())? {
        Type::Integer(1) => Some(n),
        _ => None,
    }
}

fn int_bits(ctx: &Context, ty: TypeId) -> Option<u32> {
    match ctx.get_type(ty.base())? {
        Type::Integer(bits) => Some(*bits),
        _ => None,
    }
}

fn emit_mask_to_u64(rw: &mut Rewriter<'_, '_>, anchor: OpId, mask: ValueId, lanes: u32) -> ValueId {
    let i_n = rw.ctx().intern_type(Type::Integer(lanes));
    let bc = rw.create_before(
        anchor,
        OpSpec::new("llvm.bitcast").operand(mask).result(i_n),
    );
    let bits = rw.results(bc)[0];
    if lanes == 64 {
        bits
    } else {
        let i64_ty = rw.ctx().intern_type(Type::Integer(64));
        let ext = rw.create_before(
            anchor,
            OpSpec::new("arith.extui").operand(bits).result(i64_ty),
        );
        rw.results(ext)[0]
    }
}

fn emit_u64_to_int(rw: &mut Rewriter<'_, '_>, anchor: OpId, val: ValueId, dst_ty: TypeId, dst_bits: u32) -> ValueId {
    if dst_bits == 64 {
        val
    } else if dst_bits < 64 {
        let tr = rw.create_before(
            anchor,
            OpSpec::new("arith.trunci").operand(val).result(dst_ty),
        );
        rw.results(tr)[0]
    } else {
        let ext = rw.create_before(
            anchor,
            OpSpec::new("arith.extui").operand(val).result(dst_ty),
        );
        rw.results(ext)[0]
    }
}

fn emit_int_const(rw: &mut Rewriter<'_, '_>, anchor: OpId, ty: TypeId, val: i128) -> ValueId {
    let iid = rw.module().intern_int(val);
    let inner = rw.ctx().intern_attr(AttrValue::Int(iid, TokenSpanIndex::INVALID));
    let typed = rw.ctx().intern_attr(AttrValue::Typed {
        value: inner,
        ty,
        span: TokenSpanIndex::INVALID,
    });
    let c = rw.create_before(
        anchor,
        OpSpec::new("arith.constant").result(ty).attr("value", typed),
    );
    rw.results(c)[0]
}

fn rewrite_fixed_mask_reduction(rw: &mut Rewriter<'_, '_>, op: OpId) -> Option<()> {
    let (kind, src_val, res_ty, res_bits) = {
        let m = rw.module();
        let data = m.op(op);
        if data.operands.len() != 1 || data.results.len() != 1 {
            return None;
        }
        let kind = dict_kind_str(rw.ctx(), m, op, "kind")?.to_owned();
        let src_val = data.operands[0].value;
        let res_ty = m.value(data.results[0].0).ty;
        let res_bits = int_bits(rw.ctx(), res_ty)?;
        (kind, src_val, res_ty, res_bits)
    };

    // Pattern 1: `maskCountOnes` -> `vector.reduction <add> (arith.extui %m : vector<Nxi1> to vector<NxiK>)`
    if kind == "add" {
        let (mask_val, lanes) = {
            let m = rw.module();
            let ValueDef::OpResult { op: def_op } = m.value(src_val).def else {
                return None;
            };
            let def = m.op(def_op);
            if m.get_string(def.name) != "arith.extui" || def.operands.len() != 1 {
                return None;
            }
            let mv = def.operands[0].value;
            let lanes = fixed_mask_lanes(rw.ctx(), m.value(mv).ty)?;
            (mv, lanes)
        };
        let i64_ty = rw.ctx().intern_type(Type::Integer(64));
        let bits64 = emit_mask_to_u64(rw, op, mask_val, lanes);
        let cnt_op = rw.create_before(
            op,
            OpSpec::new("math.ctpop").operand(bits64).result(i64_ty),
        );
        let cnt = rw.results(cnt_op)[0];
        let out = emit_u64_to_int(rw, op, cnt, res_ty, res_bits);
        return rw.replace(op, &[out]);
    }

    // Pattern 2 & 3: `maskFirstSet` / `maskLastSet` ->
    //   `vector.reduction <minui|maxui> (arith.select %m, llvm.intr.stepvector, vector.splat %fallback)`
    if kind == "minui" || kind == "maxui" {
        let (mask_val, fallback_scalar, lanes) = {
            let m = rw.module();
            let ValueDef::OpResult { op: sel_op } = m.value(src_val).def else {
                return None;
            };
            let sel = m.op(sel_op);
            if m.get_string(sel.name) != "arith.select" || sel.operands.len() != 3 {
                return None;
            }
            let mv = sel.operands[0].value;
            let tv = sel.operands[1].value;
            let fv = sel.operands[2].value;
            let lanes = fixed_mask_lanes(rw.ctx(), m.value(mv).ty)?;
            let ValueDef::OpResult { op: step_op } = m.value(tv).def else {
                return None;
            };
            if !matches!(m.get_string(m.op(step_op).name), "llvm.intr.stepvector" | "vector.step") {
                return None;
            }
            let ValueDef::OpResult { op: splat_op } = m.value(fv).def else {
                return None;
            };
            let splat = m.op(splat_op);
            if !matches!(m.get_string(splat.name), "vector.splat" | "vector.broadcast")
                || splat.operands.len() != 1
            {
                return None;
            }
            let fb = splat.operands[0].value;
            if m.value(fb).ty.base() != res_ty.base() {
                return None;
            }
            (mv, fb, lanes)
        };

        let i64_ty = rw.ctx().intern_type(Type::Integer(64));
        let i1_ty = rw.ctx().intern_type(Type::Integer(1));
        let bits64 = emit_mask_to_u64(rw, op, mask_val, lanes);
        let idx64 = if kind == "minui" {
            let tz = rw.create_before(
                op,
                OpSpec::new("math.cttz").operand(bits64).result(i64_ty),
            );
            rw.results(tz)[0]
        } else {
            let lz = rw.create_before(
                op,
                OpSpec::new("math.ctlz").operand(bits64).result(i64_ty),
            );
            let lz_val = rw.results(lz)[0];
            let c63 = emit_int_const(rw, op, i64_ty, 63);
            let sub = rw.create_before(
                op,
                OpSpec::new("arith.subi")
                    .operand(c63)
                    .operand(lz_val)
                    .result(i64_ty),
            );
            rw.results(sub)[0]
        };
        let idx_res = emit_u64_to_int(rw, op, idx64, res_ty, res_bits);
        let c0 = emit_int_const(rw, op, i64_ty, 0);
        let eq_s = rw.module().intern_string("eq");
        let eq_attr = rw.ctx().intern_attr(AttrValue::Str(eq_s, TokenSpanIndex::INVALID));
        let is_zero = rw.create_before(
            op,
            OpSpec::new("arith.cmpi")
                .operand(bits64)
                .operand(c0)
                .result(i1_ty)
                .attr("predicate", eq_attr),
        );
        let is_zero_val = rw.results(is_zero)[0];
        let sel = rw.create_before(
            op,
            OpSpec::new("arith.select")
                .operand(is_zero_val)
                .operand(fallback_scalar)
                .operand(idx_res)
                .result(res_ty),
        );
        let out = rw.results(sel)[0];
        return rw.replace(op, &[out]);
    }

    None
}

/// Returns `true` if `ty` is or recursively contains a scalable vector dimension.
pub fn has_scalable(ctx: &Context, ty: TypeId) -> bool {
    match ctx.get_type(ty.base()) {
        Some(Type::Vector { elem, dims }) => {
            dims.iter().any(|d| matches!(d, VecDim::Scalable(_))) || has_scalable(ctx, *elem)
        }
        Some(Type::Func(sig)) => sig
            .inputs
            .iter()
            .chain(&sig.outputs)
            .any(|t| has_scalable(ctx, *t)),
        Some(Type::Struct { fields, .. }) => fields.iter().any(|f| has_scalable(ctx, f.ty)),
        Some(Type::Array { elem, .. })
        | Some(Type::Memref { elem, .. })
        | Some(Type::Tensor { elem, .. })
        | Some(Type::Unranked { elem, .. })
        | Some(Type::Complex(elem)) => has_scalable(ctx, *elem),
        Some(Type::Apply { args, .. }) => args.iter().any(|a| match a {
            GenericArg::Type(t) => has_scalable(ctx, *t),
            _ => false,
        }),
        _ => false,
    }
}

fn attr_has_scalable(ctx: &Context, id: AttrId) -> bool {
    let Some(attr) = ctx.get_attr(id) else {
        return false;
    };
    attr_val_has_scalable(ctx, attr)
}

fn attr_val_has_scalable(ctx: &Context, attr: &AttrValue) -> bool {
    match attr {
        AttrValue::Type(ty, _)
        | AttrValue::Dense { ty, .. }
        | AttrValue::Sparse { ty, .. }
        | AttrValue::DenseResource { ty, .. } => has_scalable(ctx, *ty),
        AttrValue::Typed { value, ty, .. } => {
            has_scalable(ctx, *ty) || attr_has_scalable(ctx, *value)
        }
        AttrValue::List(items, _) => items.iter().any(|i| attr_val_has_scalable(ctx, i)),
        AttrValue::Dict(items, _) => items.iter().any(|(_, v)| attr_has_scalable(ctx, *v)),
        AttrValue::Distinct { value, .. } => attr_has_scalable(ctx, *value),
        _ => false,
    }
}

struct Converter {
    factor: u32,
    done: AHashMap<TypeId, TypeId>,
}

impl Converter {
    fn new(factor: u32) -> Self {
        Self {
            factor,
            done: AHashMap::new(),
        }
    }

    fn convert(&mut self, ctx: &Context, ty: TypeId) -> TypeId {
        if let Some(&done) = self.done.get(&ty) {
            return done;
        }
        let base = ty.base();
        let new = if !has_scalable(ctx, base) {
            base
        } else {
            match ctx.get_type(base).cloned() {
                Some(Type::Vector { elem, dims }) => {
                    let elem = self.convert(ctx, elem);
                    let dims = dims
                        .into_iter()
                        .map(|d| match d {
                            VecDim::Scalable(n) => VecDim::Fixed(n.saturating_mul(self.factor)),
                            other => other,
                        })
                        .collect();
                    ctx.intern_type(Type::Vector { elem, dims })
                }
                Some(Type::Func(sig)) => ctx.intern_type(Type::Func(TypeSig {
                    inputs: sig.inputs.iter().map(|t| self.convert(ctx, *t)).collect(),
                    outputs: sig.outputs.iter().map(|t| self.convert(ctx, *t)).collect(),
                })),
                Some(Type::Struct { fields, layout }) => ctx.intern_type(Type::Struct {
                    fields: fields
                        .iter()
                        .map(|f| Field {
                            name: f.name,
                            ty: self.convert(ctx, f.ty),
                        })
                        .collect(),
                    layout,
                }),
                Some(Type::Array { elem, len }) => ctx.intern_type(Type::Array {
                    elem: self.convert(ctx, elem),
                    len,
                }),
                Some(Type::Memref { elem, dims, attrs }) => ctx.intern_type(Type::Memref {
                    elem: self.convert(ctx, elem),
                    dims,
                    attrs,
                }),
                Some(Type::Tensor { elem, dims, attrs }) => ctx.intern_type(Type::Tensor {
                    elem: self.convert(ctx, elem),
                    dims,
                    attrs,
                }),
                Some(Type::Unranked { memref, elem }) => ctx.intern_type(Type::Unranked {
                    memref,
                    elem: self.convert(ctx, elem),
                }),
                Some(Type::Complex(elem)) => {
                    ctx.intern_type(Type::Complex(self.convert(ctx, elem)))
                }
                Some(Type::Apply { def, args }) => ctx.intern_type(Type::Apply {
                    def,
                    args: args
                        .into_iter()
                        .map(|a| match a {
                            GenericArg::Type(t) => GenericArg::Type(self.convert(ctx, t)),
                            other => other,
                        })
                        .collect(),
                }),
                _ => base,
            }
        };
        let new = if ty.is_const() { new.with_const() } else { new };
        self.done.insert(ty, new);
        new
    }
}

fn convert_attr(ctx: &Context, cache: &mut Converter, value: &AttrValue) -> Option<AttrValue> {
    match value {
        AttrValue::Type(ty, span) if has_scalable(ctx, *ty) => {
            Some(AttrValue::Type(cache.convert(ctx, *ty), *span))
        }
        AttrValue::Typed { value, ty, span } => {
            let new_ty = if has_scalable(ctx, *ty) {
                Some(cache.convert(ctx, *ty))
            } else {
                None
            };
            let new_val = ctx
                .get_attr(*value)
                .and_then(|inner| convert_attr(ctx, cache, inner))
                .map(|a| ctx.intern_attr(a));
            if new_ty.is_none() && new_val.is_none() {
                None
            } else {
                Some(AttrValue::Typed {
                    value: new_val.unwrap_or(*value),
                    ty: new_ty.unwrap_or(*ty),
                    span: *span,
                })
            }
        }
        AttrValue::Dense { ty, data, span } if has_scalable(ctx, *ty) => Some(AttrValue::Dense {
            ty: cache.convert(ctx, *ty),
            data: data.clone(),
            span: *span,
        }),
        AttrValue::Sparse {
            ty,
            indices,
            values,
            span,
        } if has_scalable(ctx, *ty) => Some(AttrValue::Sparse {
            ty: cache.convert(ctx, *ty),
            indices: *indices,
            values: *values,
            span: *span,
        }),
        AttrValue::DenseResource { name, ty, span } if has_scalable(ctx, *ty) => {
            Some(AttrValue::DenseResource {
                name: *name,
                ty: cache.convert(ctx, *ty),
                span: *span,
            })
        }
        AttrValue::List(items, span) => {
            let converted: Vec<Option<AttrValue>> = items
                .iter()
                .map(|i| convert_attr(ctx, cache, i))
                .collect();
            if converted.iter().all(Option::is_none) {
                return None;
            }
            Some(AttrValue::List(
                converted
                    .into_iter()
                    .zip(items)
                    .map(|(c, old)| c.unwrap_or_else(|| old.clone()))
                    .collect(),
                *span,
            ))
        }
        AttrValue::Dict(items, span) => {
            let converted: Vec<Option<AttrId>> = items
                .iter()
                .map(|(_, v)| {
                    ctx.get_attr(*v)
                        .and_then(|a| convert_attr(ctx, cache, a))
                        .map(|a| ctx.intern_attr(a))
                })
                .collect();
            if converted.iter().all(Option::is_none) {
                return None;
            }
            Some(AttrValue::Dict(
                items
                    .iter()
                    .zip(converted)
                    .map(|((k, old), new)| (*k, new.unwrap_or(*old)))
                    .collect(),
                *span,
            ))
        }
        AttrValue::Distinct { id, value, span } => {
            let inner = ctx.get_attr(*value)?;
            let new_inner = convert_attr(ctx, cache, inner)?;
            Some(AttrValue::Distinct {
                id: *id,
                value: ctx.intern_attr(new_inner),
                span: *span,
            })
        }
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use dark_lang_diagnostics::consumer::StringConsumer;
    use dark_lang_features::{
        cpu::CpuArch, os::OperatingSystem, simd::VecExt, target::TargetSpec, triple::TargetTriple,
    };

    use crate::{
        parser::{
            ir::dumper::{DumpOptions, Writer},
            pass::{PassManager, PassRegistry, Pipeline},
            passes::register_standard,
        },
        testing::convert::run,
    };

    fn run_for_target(src: &str, target: TargetSpec, pass_spec: &str) -> String {
        let mut c = run(src);
        assert!(!c.has_error, "parse failed: {}", c.diagnostics);
        c.module.target = target;
        let capture = StringConsumer::new();
        let consumer: Arc<dyn dark_lang_diagnostics::consumer::Consumer> = capture.clone();
        let codes = dark_lang_diagnostics::code_registry();
        let mut registry = PassRegistry::new();
        register_standard(&mut registry);
        let pipeline = Pipeline::parse(pass_spec, &registry).expect("pipeline parses");
        let mut pm = PassManager::new();
        pm.set_pipeline(pipeline).keep_going(true);
        let res = pm.run(&c.ctx, &mut c.module, &consumer, &codes);
        assert!(res.is_ok(), "pass failed:\n{}", capture.take());
        let mut out = String::new();
        Writer::with_options(&mut out, DumpOptions::default())
            .write_module(&c.ctx, &c.module)
            .unwrap();
        out
    }

    const SCALABLE_IR: &str = "\
func.func @sum_lanes(%x: i32) -> i32 {
  %vs = vector.vscale
  %v = vector.splat %x : vector<[4]xi32>
  %s = vector.reduction add, %v : vector<[4]xi32> into i32
  %vs32 = arith.index_cast %vs : index to i32
  %r = arith.addi %s, %vs32 : i32
  func.return %r : i32
}
";

    #[test]
    fn lowers_to_fixed_128bit_on_neon() {
        let mut target = TargetSpec::new(TargetTriple::new(CpuArch::AArch64, OperatingSystem::Linux));
        target.vec_ext = VecExt::Neon;
        let ir = run_for_target(SCALABLE_IR, target, "lower-scalable-vectors, verify-structure, verify-types");
        assert!(ir.contains("vector<4xi32>"), "expected vector<4xi32>:\n{ir}");
        assert!(!ir.contains("vector<[4]xi32>"), "scalable vector remained:\n{ir}");
        assert!(!ir.contains("vector.vscale"), "vector.vscale remained:\n{ir}");
        assert!(ir.contains("arith.constant 1 : index"), "expected constant 1:\n{ir}");
    }

    #[test]
    fn lowers_to_fixed_256bit_on_avx2() {
        let mut target = TargetSpec::new(TargetTriple::new(CpuArch::X86_64, OperatingSystem::Linux));
        target.vec_ext = VecExt::Avx2;
        let ir = run_for_target(SCALABLE_IR, target, "lower-scalable-vectors, verify-structure, verify-types");
        assert!(ir.contains("vector<8xi32>"), "expected vector<8xi32>:\n{ir}");
        assert!(ir.contains("arith.constant 2 : index"), "expected constant 2:\n{ir}");
    }

    #[test]
    fn lowers_to_fixed_512bit_on_avx512() {
        let mut target = TargetSpec::new(TargetTriple::new(CpuArch::X86_64, OperatingSystem::Linux));
        target.vec_ext = VecExt::Avx512Bw;
        let ir = run_for_target(SCALABLE_IR, target, "lower-scalable-vectors, verify-structure, verify-types");
        assert!(ir.contains("vector<16xi32>"), "expected vector<16xi32>:\n{ir}");
        assert!(ir.contains("arith.constant 4 : index"), "expected constant 4:\n{ir}");
    }

    #[test]
    fn preserves_scalable_on_sve_and_rvv() {
        for (arch, ext) in [(CpuArch::AArch64, VecExt::Sve), (CpuArch::RiscV64, VecExt::RvV)] {
            let mut target = TargetSpec::new(TargetTriple::new(arch, OperatingSystem::Linux));
            target.vec_ext = ext;
            let ir = run_for_target(SCALABLE_IR, target, "lower-scalable-vectors, verify-structure, verify-types");
            assert!(ir.contains("vector<[4]xi32>"), "{ext:?} must keep scalable:\n{ir}");
            assert!(ir.contains("vector.vscale"), "{ext:?} must keep vector.vscale:\n{ir}");
        }
    }

    #[test]
    fn lowers_scalable_inside_structs_and_function_signatures() {
        let src = "\
func.func @pair(%a: vector<[4]xf32>) -> struct<tag: i1, val: vector<[4]xf32>> {
  %t = arith.constant 1 : i1
  %s = struct.make %t, %a : struct<tag: i1, val: vector<[4]xf32>>
  func.return %s : struct<tag: i1, val: vector<[4]xf32>>
}
";
        let mut target = TargetSpec::new(TargetTriple::new(CpuArch::X86_64, OperatingSystem::Linux));
        target.vec_ext = VecExt::Avx2;
        let ir = run_for_target(src, target, "lower-scalable-vectors, verify-structure, verify-types");
        assert!(ir.contains("struct<tag: i1, val: vector<8xf32>>"), "struct field not lowered:\n{ir}");
        assert!(!ir.contains("vector<[4]xf32>"), "scalable vector remained:\n{ir}");
    }

    #[test]
    fn optimizes_lowered_mask_count_first_last_to_bitmask_ops() {
        let src = "\
func.func @mask_ops(%m: vector<[16]xi1>) -> (i32, i16, i16) {
  %e = arith.extui %m : vector<[16]xi1> to vector<[16]xi32>
  %cnt = vector.reduction <add>, %e : vector<[16]xi32> into i32
  %hi = arith.constant 65535 : i16
  %step1 = \"llvm.intr.stepvector\"() : () -> vector<[16]xi16>
  %sent = vector.splat %hi : vector<[16]xi16>
  %c1 = arith.select %m, %step1, %sent : vector<[16]xi16>
  %first = vector.reduction <minui>, %c1 : vector<[16]xi16> into i16
  %z = arith.constant 0 : i16
  %step2 = \"llvm.intr.stepvector\"() : () -> vector<[16]xi16>
  %zeros = vector.splat %z : vector<[16]xi16>
  %c2 = arith.select %m, %step2, %zeros : vector<[16]xi16>
  %last = vector.reduction <maxui>, %c2 : vector<[16]xi16> into i16
  func.return %cnt, %first, %last : i32, i16, i16
}
";
        let mut target = TargetSpec::new(TargetTriple::new(CpuArch::X86_64, OperatingSystem::Linux));
        target.vec_ext = VecExt::Avx2;
        let ir = run_for_target(src, target, "lower-scalable-vectors, verify-structure, verify-types");
        assert!(ir.contains("llvm.bitcast") && ir.contains("to i32"), "expected 32-bit AVX2 bitmask:\n{ir}");
        assert!(ir.contains("math.ctpop"), "expected math.ctpop:\n{ir}");
        assert!(ir.contains("math.cttz"), "expected math.cttz:\n{ir}");
        assert!(ir.contains("math.ctlz"), "expected math.ctlz:\n{ir}");
        assert!(!ir.contains("vector.reduction"), "slow vector.reduction remained:\n{ir}");
    }
}
