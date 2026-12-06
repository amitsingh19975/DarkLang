//! Compile-time evaluation of pure `#ir(...) [-> R] { ... }` snippets in [`Folder`].
//!
//! When [`Folder::fold`] encounters a `#ir` form (directly or inside a comptime-folded function / extension method),
//! it lowers that single snippet into an ephemeral 1-function DIL module using [`Builder::ir_section`], verifies that
//! every op inside the function belongs to a strict pure-value whitelist (rejecting external calls, mutable globals,
//! and raw memory operations with [`Problem::NeedsVm`]), loads and caches the compiled function in
//! [`CompileVm::loaded().ir_folds`], executes it on the session DIL VM, and reads the result back into a [`CtValue`].

use std::sync::Arc;

use dark_lang_common::index::Index;
use dark_lang_common::value_store::IdentifierId;
use dark_lang_diagnostics::basic::Diagnostic;
use dark_lang_diagnostics::consumer::Consumer;
use dark_lang_dil::builder::prelude::*;
use dark_lang_dil::builder::Built;
use dark_lang_dil::parser::convert::Section;
use dark_lang_dil::parser::ir::ids::{OpId, RegionId, TypeId as IrType};
use dark_lang_dil::parser::ir::source::SourceRegistry;
use dark_lang_dil::vm::boxed::{RawValue, from_raw};
use dark_lang_dil::vm::ffi::Kind as FfiKind;
use dark_lang_dil::vm::Value as VmValue;
use smallvec::SmallVec;

use super::fold::{Env, Folder, Problem, Stop};
use super::value::CtValue;
use crate::ids::TypeId;
use crate::session::Session;
use crate::syntax::forms::BuiltinForm;
use crate::syntax::{NodeId, NodeKind as K, Tok};
use crate::types::layout::{SizeStop, Sizer};
use crate::types::ty::{FloatFormat, Type};
use crate::vm::IrFoldKey;

/// Silent diagnostics consumer used while speculatively converting `#ir` snippets during compile-time folding so
/// non-foldable snippets fall back cleanly to [`Problem::NeedsVm`] without emitting noisy internal DIL diagnostics.
struct SilentConsumer;

impl Consumer for SilentConsumer {
    fn consume(&self, _d: Diagnostic) -> std::io::Result<()> {
        Ok(())
    }
}

impl<'a> Folder<'a> {
    /// Evaluates a pure `#ir(%x = v, !T = type) [-> R] { ... }` snippet at compile time on the session DIL VM.
    pub(super) fn fold_ir(&mut self, env: &Env, n: NodeId) -> Result<CtValue, Stop> {
        let tree = self.tree(env.file);
        let tokens = self.tokens(env.file);
        let binds_node = tree.child(n, 0);
        let ret_node = tree.child(n, 1);
        let body_node = tree.child(n, 2);

        // 1. Parse explicit `%x = expr` and `!T = type` bindings from child 0.
        let mut explicit_vals: SmallVec<[(IdentifierId, NodeId); 4]> = SmallVec::new();
        let mut explicit_types: SmallVec<[(IdentifierId, NodeId); 4]> = SmallVec::new();
        if tree.kind(binds_node) != K::None {
            for bind in tree.nodes(binds_node).collect::<SmallVec<[NodeId; 4]>>() {
                let parts: SmallVec<[NodeId; 2]> = tree.nodes(bind).collect();
                if parts.len() < 2 {
                    return self.fail(env, bind, Problem::NeedsVm);
                }
                match tree.builtin_form(bind) {
                    Some(BuiltinForm::IrBind) => {
                        let Some(tok) = tree.tokens(parts[0]).find(|&at| tokens.get_kind(at) == Tok::Identifier) else {
                            return self.fail(env, bind, Problem::NeedsVm);
                        };
                        explicit_vals.push((tokens.get_identifier(tok), parts[1]));
                    }
                    Some(BuiltinForm::IrTypeBind) => {
                        let (name, _) = self.ident(env.file, parts[0]);
                        explicit_types.push((name, parts[1]));
                    }
                    _ => {}
                }
            }
        }

        // 2. Fold explicit type bindings (`!T = type`) to concrete DIL types.
        let mut type_binds: SmallVec<[(IdentifierId, IrType); 4]> = SmallVec::with_capacity(explicit_types.len());
        for (name, ty_node) in explicit_types {
            let ty = self.ty(env, ty_node)?;
            if self.ty_is_generic(ty) {
                if self.generic {
                    return Err(Stop::Generic);
                }
                return self.fail(env, ty_node, Problem::NeedsVm);
            }
            let ir = self.ir_ty_for_fold(env, ty_node, ty)?;
            if let Some(slot) = type_binds.iter_mut().find(|(k, _)| *k == name) {
                slot.1 = ir;
            } else {
                type_binds.push((name, ir));
            }
        }

        // 3. Resolve return `TypeId`: explicit `-> R`, else enclosing function's concrete return type, else `()`.
        let ret_ty = if tree.kind(ret_node) != K::None {
            self.ty(env, ret_node)?
        } else if let Some(expected) = env.expected_ret_ty {
            expected
        } else {
            self.s.types.unit()
        };
        if self.ty_is_generic(ret_ty) {
            if self.generic {
                return Err(Stop::Generic);
            }
            return self.fail(env, n, Problem::NeedsVm);
        }
        let ret_ir: Option<IrType> = if matches!(self.s.types.get(ret_ty), Type::Unit | Type::Never) {
            None
        } else {
            Some(self.ir_ty_for_fold(env, n, ret_ty)?)
        };

        // 4. Collect runtime value bindings: only typed `Env` bindings actually referenced in `body_node`,
        //    plus explicit `%x = expr` overrides. Filtering unused outer locals keeps `IrFoldKey` tight
        //    so callers with different surrounding locals share one compiled VM function.
        let mut referenced_ids: SmallVec<[IdentifierId; 8]> = SmallVec::new();
        if !env.vars.is_empty() {
            let span = tree.span(body_node);
            let start = span.start_index().value();
            let end = span.end_index().value();
            for ti in start..=end {
                let tok = dark_lang_common::lexer::token_buffer::TokenIndex::new(ti);
                if tokens.get_kind(tok) == Tok::Identifier {
                    let id = tokens.get_identifier(tok);
                    if !referenced_ids.contains(&id) {
                        referenced_ids.push(id);
                    }
                }
            }
        }
        let mut val_binds: SmallVec<[(IdentifierId, IrType, VmValue); 4]> = SmallVec::new();
        for (idx, (name, ct_val)) in env.vars.iter().enumerate() {
            if !referenced_ids.contains(name) {
                continue;
            }
            // Keep only the latest shadowing binding for each name.
            if env.vars[idx + 1..].iter().any(|(later, _)| later == name) {
                continue;
            }
            let Some(ty) = env.get_type(*name) else {
                continue;
            };
            if self.ty_is_generic(ty) {
                if self.generic {
                    return Err(Stop::Generic);
                }
                continue;
            }
            if matches!(self.s.types.get(ty), Type::Unit | Type::Never) {
                continue;
            }
            let Some(vm_val) = ct_to_vm(self.s, ty, ct_val) else {
                continue;
            };
            match Sizer::eager(self.s, self.stages).ir(ty) {
                Ok(ir) => val_binds.push((*name, ir, vm_val)),
                Err(SizeStop::Wait(k)) => return Err(Stop::Wait(k)),
                Err(SizeStop::Unsized(..)) => continue,
            }
        }
        for (name, expr_node) in explicit_vals {
            let ct_val = self.fold(env, expr_node)?;
            let hinted_ty = self.last_expr_ty;
            self.generic_stop(std::slice::from_ref(&ct_val))?;
            let Some(ty) = hinted_ty.or_else(|| self.default_scalar_ty(&ct_val)) else {
                return self.fail(env, expr_node, Problem::NeedsVm);
            };
            if self.ty_is_generic(ty) {
                if self.generic {
                    return Err(Stop::Generic);
                }
                return self.fail(env, expr_node, Problem::NeedsVm);
            }
            if matches!(self.s.types.get(ty), Type::Unit | Type::Never) {
                if ret_ir.is_none() {
                    self.last_expr_ty = Some(ret_ty);
                    return Ok(CtValue::Tuple(Box::new([])));
                }
                return self.fail(env, expr_node, Problem::NeedsVm);
            }
            let Some(vm_val) = ct_to_vm(self.s, ty, &ct_val) else {
                return self.fail(env, expr_node, Problem::NeedsVm);
            };
            let ir = self.ir_ty_for_fold(env, expr_node, ty)?;
            if let Some(slot) = val_binds.iter_mut().find(|(k, _, _)| *k == name) {
                slot.1 = ir;
                slot.2 = vm_val;
            } else {
                val_binds.push((name, ir, vm_val));
            }
        }

        // 5. Look up or compile + purity-verify + load the 1-function DIL module for this `(node, types)` signature.
        let key = IrFoldKey {
            file: env.file,
            node: n,
            val_tys: val_binds.iter().map(|&(name, ir, _)| (name, ir)).collect(),
            type_tys: type_binds.iter().copied().collect(),
            ret_ty: ret_ir,
        };
        let cached = self.s.vm.loaded().ir_folds.get(&key).cloned();
        let (sym, built) = match cached {
            Some(pair) => pair,
            None => {
                let Some(cst) = tree.ir_section(body_node) else {
                    return self.fail(env, n, Problem::NeedsVm);
                };
                let (sym, source_id) = {
                    let mut loaded = self.s.vm.loaded();
                    loaded.ir_fold_counter += 1;
                    let sym = format!("__fold_ir${}", loaded.ir_fold_counter);
                    let source_id = *loaded.ir_fold_sources.entry(env.file).or_insert_with(|| {
                        let tokens_arc = self.s.sources.lexed_arc(env.file).clone();
                        self.s.vm.context().extension::<SourceRegistry>().add(tokens_arc)
                    });
                    (sym, source_id)
                };

                let ctx = self.s.vm.context().clone();
                let mut b = Builder::with_context(ctx);
                let ids = self.s.stores.identifiers();
                let arg_specs: SmallVec<[(&str, Ty); 4]> =
                    val_binds.iter().map(|&(name, ir, _)| (ids.get(name), Ty::from_ir(ir))).collect();
                let ret_specs: SmallVec<[Ty; 1]> = ret_ir.map(Ty::from_ir).into_iter().collect();
                let type_specs: SmallVec<[(&str, Ty); 4]> =
                    type_binds.iter().map(|&(name, ir)| (ids.get(name), Ty::from_ir(ir))).collect();
                let consumer: Arc<dyn Consumer> = Arc::new(SilentConsumer);
                let tokens_arc = self.s.sources.lexed_arc(env.file).clone();

                let mut converted = false;
                let mut f = b.func(&sym);
                f.args(&arg_specs).returns(&ret_specs);
                f.define(|b, fn_args| {
                    let bound_vals: SmallVec<[(IdentifierId, dark_lang_dil::builder::Value); 4]> = val_binds
                        .iter()
                        .zip(fn_args.iter().copied())
                        .map(|(&(name, _, _), v)| (name, v))
                        .collect();
                    let section = Section { buf: tokens_arc, cst, source: source_id };
                    if let Some(out) =
                        b.ir_section(section, &bound_vals, &type_specs, &ret_specs, &consumer, self.s.codes.clone())
                    {
                        let out_vals: SmallVec<[dark_lang_dil::builder::Value; 1]> = out.iter().copied().collect();
                        b.ret(&out_vals);
                        converted = true;
                    }
                    Values::new()
                });
                if !converted {
                    return self.fail(env, n, Problem::NeedsVm);
                }
                let Ok(built) = b.finish() else {
                    return self.fail(env, n, Problem::NeedsVm);
                };

                // Enforce strict purity boundary BEFORE loading into the VM.
                if !is_pure_fold_ir(&built, &sym) {
                    return self.fail(env, n, Problem::NeedsVm);
                }

                // Compile & load the pure 1-function DIL module OUTSIDE the global `Mutex<Loaded>`
                // so parallel header/body workers never serialize while lowering `#ir` snippets!
                let vm = self.s.vm.vm();
                vm.set_leak_report(false);
                let built_arc = Arc::new(built);
                if vm.add_pure_ir(built_arc.ctx.clone(), built_arc.module.clone(), &sym).is_err() {
                    return self.fail(env, n, Problem::NeedsVm);
                }
                let mut loaded = self.s.vm.loaded();
                loaded
                    .ir_folds
                    .entry(key)
                    .or_insert_with(|| (sym, built_arc))
                    .clone()
            }
        };

        // 6. Execute the cached pure DIL function on the session VM and decode the return value.
        let vm = self.s.vm.vm();
        let vm_args: SmallVec<[VmValue; 4]> = val_binds.into_iter().map(|(_, _, v)| v).collect();
        let vm_out = match vm.call(&sym, &vm_args) {
            Ok(v) => v,
            Err(msg) => {
                let cleaned = msg
                    .strip_prefix(&sym)
                    .and_then(|s| s.strip_prefix(": "))
                    .unwrap_or(&msg)
                    .to_owned();
                return self.fail(env, n, Problem::ComptimeFailed(cleaned));
            }
        };
        if ret_ir.is_none() {
            self.last_expr_ty = Some(ret_ty);
            return Ok(CtValue::Tuple(Box::new([])));
        }
        match super::run::read_value(self.s, self.stages, vm, &built, ret_ty, &vm_out) {
            Ok(ct) => {
                self.last_expr_ty = Some(ret_ty);
                Ok(ct)
            }
            Err(_) => self.fail(env, n, Problem::NeedsVm),
        }
    }

    #[inline]
    fn ty_is_generic(&self, ty: TypeId) -> bool {
        matches!(
            self.s.types.get(ty),
            Type::Param { .. } | Type::Dependent { .. } | Type::Deferred | Type::Error
        ) || self.s.types.has_param(ty)
    }

    fn ir_ty_for_fold(&mut self, env: &Env, at: NodeId, ty: TypeId) -> Result<IrType, Stop> {
        match Sizer::eager(self.s, self.stages).ir(ty) {
            Ok(ir) => Ok(ir),
            Err(SizeStop::Wait(k)) => Err(Stop::Wait(k)),
            Err(SizeStop::Unsized(..)) => self.fail(env, at, Problem::NeedsVm),
        }
    }

    /// Fallback scalar `TypeId` for untyped compile-time literals (`i64` for ints, `bool` for bools, `f64` for floats).
    pub(super) fn default_scalar_ty(&self, v: &CtValue) -> Option<TypeId> {
        match v {
            CtValue::Int(_) => Some(self.s.types.intern(Type::Int { bits: 64, lanes: 1, signed: true, scalable: false })),
            CtValue::Bool(_) => Some(self.s.types.intern(Type::Mask { lanes: 1, scalable: false })),
            CtValue::Float(_) => Some(self.s.types.intern(Type::Float { format: FloatFormat::F64, lanes: 1, scalable: false })),
            CtValue::Float128(_) => Some(self.s.types.intern(Type::Float { format: FloatFormat::F128, lanes: 1, scalable: false })),
            _ => None,
        }
    }
}

/// Converts a pure compile-time scalar/vector/tuple [`CtValue`] of frontend type `ty` into a DIL [`VmValue`].
fn ct_to_vm(s: &Session, ty: TypeId, v: &CtValue) -> Option<VmValue> {
    match (s.types.get(ty).clone(), v) {
        (Type::Int { bits, lanes: 1, signed, scalable: false }, CtValue::Int(i)) => int_to_vm(*i, u32::from(bits), signed),
        (Type::Index { signed }, CtValue::Int(i)) => int_to_vm(*i, s.rules.pointer_width, signed),
        (Type::Within { base, .. }, _) => ct_to_vm(s, base, v),
        (Type::Mask { lanes: 1, scalable: false }, CtValue::Bool(b)) => Some(VmValue::Int(i64::from(*b))),
        (Type::Float { format: FloatFormat::F128, lanes: 1, scalable: false }, CtValue::Float128(bits)) => {
            let raw = RawValue { lo: *bits as u64, hi: (*bits >> 64) as u64 };
            // SAFETY: `FfiKind::F128` decodes purely from `raw.lo`/`raw.hi` without pointer dereference.
            Some(unsafe { from_raw(FfiKind::F128, raw) })
        }
        (Type::Float { lanes: 1, scalable: false, .. }, CtValue::Float(bits)) => Some(VmValue::Float(f64::from_bits(*bits))),
        (Type::Float { lanes: 1, scalable: false, .. }, CtValue::Int(i)) => Some(VmValue::Float(*i as f64)),
        (Type::Tuple { elems, .. }, CtValue::Tuple(vals)) if elems.len() == vals.len() => {
            let fields = elems
                .iter()
                .zip(vals.iter())
                .map(|(&t, x)| ct_to_vm(s, t, x))
                .collect::<Option<Vec<_>>>()?;
            Some(VmValue::Struct(Arc::new(fields)))
        }
        (Type::Int { bits, lanes, signed, scalable: false }, CtValue::Vector(vals)) if lanes > 1 && vals.len() == lanes as usize => {
            let elem_ty = s.types.intern(Type::Int { bits, lanes: 1, signed, scalable: false });
            let items = vals.iter().map(|x| ct_to_vm(s, elem_ty, x)).collect::<Option<Vec<_>>>()?;
            Some(VmValue::Vector(Arc::new(items)))
        }
        (Type::Float { format, lanes, scalable: false }, CtValue::Vector(vals)) if lanes > 1 && vals.len() == lanes as usize => {
            let elem_ty = s.types.intern(Type::Float { format, lanes: 1, scalable: false });
            let items = vals.iter().map(|x| ct_to_vm(s, elem_ty, x)).collect::<Option<Vec<_>>>()?;
            Some(VmValue::Vector(Arc::new(items)))
        }
        (Type::Mask { lanes, scalable: false }, CtValue::Vector(vals)) if lanes > 1 && vals.len() == lanes as usize => {
            let elem_ty = s.types.intern(Type::Mask { lanes: 1, scalable: false });
            let items = vals.iter().map(|x| ct_to_vm(s, elem_ty, x)).collect::<Option<Vec<_>>>()?;
            Some(VmValue::Vector(Arc::new(items)))
        }
        _ => None,
    }
}

fn int_to_vm(i: i128, bits: u32, signed: bool) -> Option<VmValue> {
    if bits == 0 {
        return None;
    }
    if bits <= 64 {
        let mask = if bits == 64 { u64::MAX } else { (1u64 << bits) - 1 };
        Some(VmValue::Int(((i as u64) & mask) as i64))
    } else if bits <= 128 {
        let u = i as u128;
        let raw = RawValue { lo: u as u64, hi: (u >> 64) as u64 };
        // SAFETY: `bits <= 128` reads only `raw.lo` and `raw.hi` with no pointer dereference.
        Some(unsafe { from_raw(FfiKind::Int { bits, signed }, raw) })
    } else {
        let n_words = (bits as usize).div_ceil(64);
        let fill = if signed && i < 0 { u64::MAX } else { 0 };
        let u = i as u128;
        let mut words = vec![fill; n_words];
        words[0] = u as u64;
        if n_words > 1 {
            words[1] = (u >> 64) as u64;
        }
        let raw = RawValue { lo: words.as_ptr() as u64, hi: 0 };
        // SAFETY: `words` has `ceil(bits / 64)` valid `u64` words and stays alive for the duration of `from_raw`.
        Some(unsafe { from_raw(FfiKind::Int { bits, signed }, raw) })
    }
}

/// Verifies that `built` contains only the single function `root` and every op inside it is a pure value/control op
/// (no calls, no globals, no memory loads/stores/allocas, no FFI).
fn is_pure_fold_ir(built: &Built, root: &str) -> bool {
    let module = &built.module;
    let mut saw_root = false;
    for op in module.block_ops(module.module_block()) {
        let data = module.op(op);
        let kind = module.get_string(data.name);
        if kind != "func.func" {
            return false;
        }
        if !dark_lang_common::index::Index::is_valid(&data.sym_name) {
            return false;
        }
        if module.get_ident(data.sym_name) != root {
            return false;
        }
        saw_root = true;
        for &r in &data.regions {
            if !region_is_pure(built, r) {
                return false;
            }
        }
    }
    saw_root
}

fn region_is_pure(built: &Built, r: RegionId) -> bool {
    let module = &built.module;
    for &block in &module.region(r).blocks {
        for op in module.block_ops(block) {
            if !op_is_pure(built, op) {
                return false;
            }
        }
    }
    true
}

fn op_is_pure(built: &Built, op: OpId) -> bool {
    let module = &built.module;
    let data = module.op(op);
    let kind = module.get_string(data.name);
    if !is_pure_op_name(kind) {
        return false;
    }
    for &r in &data.regions {
        if !region_is_pure(built, r) {
            return false;
        }
    }
    true
}

fn is_pure_op_name(kind: &str) -> bool {
    if kind.starts_with("arith.") || kind.starts_with("math.") || kind.starts_with("scf.") {
        return true;
    }
    if let Some(rest) = kind.strip_prefix("vector.") {
        return !matches!(
            rest,
            "load"
                | "store"
                | "maskedload"
                | "maskedstore"
                | "gather"
                | "scatter"
                | "transfer_read"
                | "transfer_write"
                | "compressstore"
                | "expandload"
        );
    }
    if let Some(intr) = kind.strip_prefix("llvm.intr.") {
        return matches!(
            intr,
            "bitreverse"
                | "bswap"
                | "ctlz"
                | "cttz"
                | "ctpop"
                | "fshl"
                | "fshr"
                | "sadd.with.overflow"
                | "uadd.with.overflow"
                | "ssub.with.overflow"
                | "usub.with.overflow"
                | "smul.with.overflow"
                | "umul.with.overflow"
                | "sadd.sat"
                | "uadd.sat"
                | "ssub.sat"
                | "usub.sat"
                | "abs"
                | "smax"
                | "smin"
                | "umax"
                | "umin"
                | "scmp"
                | "ucmp"
                | "fma"
                | "fmuladd"
                | "fabs"
                | "copysign"
                | "minnum"
                | "maxnum"
                | "minimum"
                | "maximum"
                | "round"
                | "roundeven"
                | "floor"
                | "ceil"
                | "trunc"
                | "rint"
                | "nearbyint"
                | "sqrt"
                | "sin"
                | "cos"
                | "exp"
                | "exp2"
                | "log"
                | "log2"
                | "log10"
                | "pow"
                | "powi"
        );
    }
    matches!(
        kind,
        "cf.assert"
            | "cf.br"
            | "cf.cond_br"
            | "gen.cast"
            | "func.return"
            | "llvm.extractvalue"
            | "llvm.insertvalue"
            | "llvm.mlir.undef"
            | "llvm.mlir.poison"
            | "llvm.select"
            | "llvm.zext"
            | "llvm.sext"
            | "llvm.trunc"
            | "llvm.bitcast"
            | "llvm.fneg"
            | "llvm.sitofp"
            | "llvm.uitofp"
            | "llvm.fptosi"
            | "llvm.fptoui"
            | "llvm.fpext"
            | "llvm.fptrunc"
            | "llvm.icmp"
            | "llvm.fcmp"
            | "llvm.add"
            | "llvm.sub"
            | "llvm.mul"
            | "llvm.udiv"
            | "llvm.sdiv"
            | "llvm.urem"
            | "llvm.srem"
            | "llvm.and"
            | "llvm.or"
            | "llvm.xor"
            | "llvm.shl"
            | "llvm.lshr"
            | "llvm.ashr"
            | "llvm.fadd"
            | "llvm.fsub"
            | "llvm.fmul"
            | "llvm.fdiv"
            | "llvm.frem"
    )
}
