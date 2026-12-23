//! Dynamic dispatch lowering (`MakeDyn`, `DynCall`, `DynField`, `IndirectCall`, `Witness*`, `VTableMeta`).
//!
//! Emits deduplicated static constant vtable globals (`llvm.mlir.global constant` with `relocs`),
//! erased receiver thunks (`func.func`), and `func.call_indirect` dispatch.

use crate::comptime::value::CtPtr;
use dark_lang_common::value_store::IdentifierId;
use dark_lang_dil::builder::prelude::*;
use dark_lang_dil::parser::ir::types::{Type as IrType, TypeSig};
use smallvec::SmallVec;

use super::{FnCx, Instance, Lowerer, Slot};
use crate::comptime::fold::{Folder, Stop};
use crate::comptime::value::{CtValue, KeyPathStep};
use crate::desugar::core::{Arg, CoreId, DynSource, Root};
use crate::ids::{EntityId, FileId, TypeId};
use crate::syntax::NodeId;
use crate::types::header::{Header, ParamKind};
use crate::types::layout::SizeStop;
use crate::types::traits::{VTableLayout, VTableMethod, dyn_container_info, members_of, satisfies_trait, vtable_layout};
use crate::types::ty::Type;

/// True if `ty` can cross a vtable function pointer directly as a scalar or pointer in the DIL VM.
/// Aggregates (structs, slices, tuples, arrays, >64-bit ints) pass via `!llvm.ptr` slots in `DynThunk` / `lower_dyn_call`.
fn is_thunk_scalar(ctx: &dark_lang_dil::parser::ir::context::Context, ty: Ty) -> bool {
    use dark_lang_dil::parser::ir::types::FloatKind;
    match ctx.get_type(ty.ir()) {
        Some(IrType::Integer(w)) => *w <= 64,
        Some(IrType::Float(FloatKind::F16 | FloatKind::BF16 | FloatKind::F32 | FloatKind::F64)) => true,
        Some(IrType::Index | IrType::Ptr) => true,
        _ => false,
    }
}

/// An erased dynamic-dispatch thunk queued for emission at module level.
pub(super) struct DynThunk {
    pub(super) name: String,
    pub(super) receiver_by_ptr: bool,
    pub(super) target_symbol: String,
    /// `(target_arg_ty, thunk_passed_via_ptr, target_expects_ptr)`
    pub(super) arg_tys: Vec<(Ty, bool, bool)>,
    /// `Some((target_ret_ty, returned_via_out_ptr))`
    pub(super) ret_ty: Option<(Ty, bool)>,
    pub(super) concrete_ir: Option<Ty>,
}

impl DynThunk {
    /// Emits this thunk's `func.func` into `b` at module level.
    pub(super) fn emit(&self, b: &mut Builder) {
        let ptr_ty = b.ptr();
        let ret_by_ptr = self.ret_ty.is_some_and(|(_, by_ptr)| by_ptr);
        let mut params: SmallVec<[(&str, Ty); 8]> = SmallVec::with_capacity(2 + self.arg_tys.len());
        params.push(("data", ptr_ty));
        let arg_names = ["a0", "a1", "a2", "a3", "a4", "a5", "a6", "a7"];
        let mut owned_names: Vec<String> = Vec::new();
        for (i, &(ty, thunk_by_ptr, _)) in self.arg_tys.iter().enumerate() {
            let pty = if thunk_by_ptr { ptr_ty } else { ty };
            if i < arg_names.len() {
                params.push((arg_names[i], pty));
            } else {
                owned_names.push(format!("a{i}"));
                // placeholder replaced below
                params.push(("", pty));
            }
        }
        if ret_by_ptr {
            params.push(("ret_out", ptr_ty));
        }
        // Patch any >8 param names safely without lifetime issues
        let owned_refs: Vec<(&str, Ty)> = params
            .iter()
            .enumerate()
            .map(|(idx, &(name, ty))| {
                if name.is_empty() {
                    (owned_names[idx - 1 - arg_names.len()].as_str(), ty)
                } else {
                    (name, ty)
                }
            })
            .collect();
        let thunk_returns: SmallVec<[Ty; 1]> = match self.ret_ty {
            Some((r, false)) => smallvec::smallvec![r],
            _ => SmallVec::new(),
        };
        let target_returns: SmallVec<[Ty; 1]> = self.ret_ty.map(|(r, _)| r).into_iter().collect();
        let receiver_by_ptr = self.receiver_by_ptr;
        let concrete_ir = self.concrete_ir;
        let target_symbol = self.target_symbol.as_str();
        let arg_tys = &self.arg_tys;
        b.func(&self.name)
            .private()
            .args(&owned_refs)
            .returns(&thunk_returns)
            .attr("alwaysinline", Attr::unit())
            .define(|b, values| {
            let data_ptr = values[0];
            let extra_end = 1 + arg_tys.len();
            let extra_args = &values[1..extra_end];
            let ret_out = ret_by_ptr.then(|| values[extra_end]);
            let mut call_args: SmallVec<[Value; 8]> = SmallVec::with_capacity(1 + extra_args.len());

            if let Some(t_ir) = concrete_ir {
                if receiver_by_ptr {
                    // Target expects `!llvm.ptr` (`inout`, `out`, `@pinned`, or `> 16 B`): zero copy!
                    call_args.push(data_ptr);
                } else {
                    let loaded = b
                        .op("llvm.load")
                        .operand(data_ptr)
                        .result(t_ir)
                        .build()
                        .iter()
                        .next()
                        .copied()
                        .expect("llvm.load result");
                    call_args.push(loaded);
                }
            }
            for (&val, &(ty, thunk_by_ptr, target_by_ptr)) in extra_args.iter().zip(arg_tys.iter()) {
                if thunk_by_ptr && !target_by_ptr {
                    let loaded = b
                        .op("llvm.load")
                        .operand(val)
                        .result(ty)
                        .build()
                        .iter()
                        .next()
                        .copied()
                        .expect("llvm.load aggregate arg");
                    call_args.push(loaded);
                } else if !thunk_by_ptr && target_by_ptr {
                    let i64_ty = b.i64();
                    let one = b.const_int(i64_ty, 1);
                    let slot = b
                        .op("llvm.alloca")
                        .operand(one)
                        .attr("elem_type", Attr::ty(ty))
                        .result(ptr_ty)
                        .build()
                        .iter()
                        .next()
                        .copied()
                        .expect("llvm.alloca thunk arg");
                    b.op("llvm.store").operand(val).operand(slot).build();
                    call_args.push(slot);
                } else {
                    call_args.push(val);
                }
            }
            let out = b
                .op("func.call")
                .operands(&call_args)
                .results(&target_returns)
                .attr("callee", Attr::sym(target_symbol))
                .build();
            let ret_val = out.iter().next().copied();
            if let (Some(out_ptr), Some(v)) = (ret_out, ret_val) {
                b.op("llvm.store").operand(v).operand(out_ptr).build();
                b.ret(&[]);
            } else {
                let ret_slice: SmallVec<[Value; 1]> = ret_val.into_iter().collect();
                b.ret(&ret_slice);
            }
            Values::new()
        });
    }
}

impl<'a> FnCx<'a> {
    /// Helper: builds a DIL `Type::Func` `Ty` from `inputs` and `results`.
    pub(super) fn fn_ir_type(&self, inputs: &[Ty], results: &[Ty]) -> Ty {
        let ctx = self.s.vm.context();
        let ir = ctx.intern_type(IrType::Func(TypeSig {
            inputs: inputs.iter().map(|t| t.ir()).collect(),
            outputs: results.iter().map(|t| t.ir()).collect(),
        }));
        Ty::from_ir(ir)
    }

    /// Helper: extracts the word-width integer `Ty` (`i64` on 64-bit, `i32` on 32-bit).
    fn word_int_ty(&self, b: &Builder) -> Ty {
        if self.s.build.target.pointer_width() <= 32 { b.i32() } else { b.i64() }
    }

    /// Canonical trait key attached to vtable globals (`vtable_trait`) and `dyn.*` ops (`trait`).
    fn trait_vtable_key(&self, trait_entity: EntityId) -> String {
        use dark_lang_common::index::Index;
        let name = self
            .s
            .entities
            .get(trait_entity)
            .name
            .map_or("Trait", |id| self.s.stores.identifiers().get(id));
        // a short hash of where the trait is declared: its entity's index differs from build to build
        let entity = self.s.entities.get(trait_entity);
        use dark_lang_dil::parser::ir::source::TokenSource;
        let place = format!("{}:{}", self.s.sources.lexed(entity.file).name(), entity.node.index());
        let number = place.bytes().fold(0x811c_9dc5_u32, |h, b| (h ^ u32::from(b)).wrapping_mul(0x0100_0193));
        format!("{name}${number:08x}")
    }

    /// Helper: loads a `usize` (`index`) word from `vt_ptr[slot]`, emitting `dyn.slot_word` when the
    /// trait entity is known (enabling devirtualization and vtable compaction).
    fn load_vtable_word(
        &self,
        b: &mut Builder,
        at: NodeId,
        vt_ptr: Value,
        trait_entity: Option<EntityId>,
        slot: u32,
    ) -> Result<Value, String> {
        let idx_ty = b.index();
        if let Some(tr) = trait_entity {
            let trait_key = self.trait_vtable_key(tr);
            let idx = b
                .op("dyn.slot_word")
                .operand(vt_ptr)
                .result(idx_ty)
                .attr("trait", Attr::str(&trait_key))
                .attr("slot", Attr::Int(i64::from(slot).into()))
                .build()
                .iter()
                .next()
                .copied()
                .ok_or_else(|| self.not_yet(at, "dyn.slot_word"))?;
            return Ok(idx);
        }
        let ptr_ty = b.ptr();
        let word_ty = self.word_int_ty(b);
        let slot_ptr = b
            .op("llvm.getelementptr")
            .operand(vt_ptr)
            .result(ptr_ty)
            .attr("elem_type", Attr::ty(word_ty))
            .attr("inbounds", Attr::unit())
            .attr("rawConstantIndices", Attr::List(vec![Attr::Int(i64::from(slot).into())]))
            .build()
            .iter()
            .next()
            .copied()
            .ok_or_else(|| self.not_yet(at, "vtable word GEP"))?;
        let raw = b
            .op("llvm.load")
            .operand(slot_ptr)
            .result(word_ty)
            .build()
            .iter()
            .next()
            .copied()
            .ok_or_else(|| self.not_yet(at, "vtable word load"))?;
        let idx = b
            .op("arith.index_cast")
            .operand(raw)
            .result(idx_ty)
            .build()
            .iter()
            .next()
            .copied()
            .ok_or_else(|| self.not_yet(at, "vtable word index_cast"))?;
        Ok(idx)
    }

    /// Computes [`VTableLayout`] for `trait_entity`, recording wait keys in `lw.need` if needed.
    fn get_vtable_layout(&self, lw: &mut Lowerer, at: NodeId, trait_entity: EntityId) -> Result<VTableLayout, String> {
        let mut folder = Folder::new(self.s, self.stages);
        match vtable_layout(&mut folder, trait_entity) {
            Ok(Ok(layout)) => Ok(layout),
            Ok(Err(_)) => Err(self.not_yet(at, "a trait that is not object-safe")),
            Err(Stop::Wait(k)) => {
                if !lw.need.contains(&k) {
                    lw.need.push(k);
                }
                Err(format!("waits on {k:?}"))
            }
            Err(_) => Err(self.not_yet(at, "computing vtable layout")),
        }
    }

    /// Checks whether candidate `(f, ext_args)` has the exact non-generic runtime signature of `method`.
    fn matches_vtable_method(
        &self,
        lw: &mut Lowerer,
        f: EntityId,
        ext_args: &[CtValue],
        method: &VTableMethod,
    ) -> Result<bool, String> {
        let Some(Header::Function(h)) = self.s.entities.header(f) else {
            let k = self.stages.key(crate::units::UnitId::Entity(f), crate::units::EntityStage::Header);
            if !lw.need.contains(&k) {
                lw.need.push(k);
            }
            return Err(format!("waits on {k:?}"));
        };
        if h.has_generic_params || h.params.len() != 1 + method.params.len() {
            return Ok(false);
        }
        let owner = self.s.entities.get(f).owner;
        let subst_ty = |ty: TypeId| match owner {
            Some(ext) if !ext_args.is_empty() => crate::types::subst::subst(self.s, ty, ext, ext_args),
            _ => ty,
        };
        for (hp, &mty) in h.params.iter().skip(1).zip(method.params.iter()) {
            if !matches!(hp.kind, ParamKind::Run | ParamKind::Pack) || subst_ty(hp.ty) != mty {
                return Ok(false);
            }
        }
        let res = h.result.map_or_else(|| self.s.types.unit(), subst_ty);
        Ok(res == method.result)
    }

    /// Finds the concrete method implementing trait method `method` on `concrete`.
    fn find_concrete_method(
        &self,
        lw: &mut Lowerer,
        at: NodeId,
        concrete: TypeId,
        trait_entity: EntityId,
        method: &VTableMethod,
    ) -> Result<(EntityId, Vec<CtValue>), String> {
        let method_name = method.name;
        let trait_file = self.s.entities.get(trait_entity).file;
        let mut search_files: SmallVec<[FileId; 4]> = SmallVec::new();
        search_files.push(self.file);
        if let Type::Nominal { entity, .. } = self.s.types.get(concrete) {
            let def_file = self.s.entities.get(*entity).file;
            if !search_files.contains(&def_file) {
                search_files.push(def_file);
            }
        }
        if !search_files.contains(&trait_file) {
            search_files.push(trait_file);
        }
        let mut generic_fallback: Option<(EntityId, Vec<CtValue>)> = None;
        for &from in &search_files {
            let mut folder = Folder::new(self.s, self.stages);
            match members_of(&mut folder, from, concrete, Some(method_name)) {
                Ok(found) => {
                    for (cand, ext_args) in found {
                        if self.matches_vtable_method(lw, cand, &ext_args, method)? {
                            // Prefer concrete `extend T` overrides over generic blanket `extend $E where ...` defaults.
                            if ext_args.is_empty() {
                                return Ok((cand, ext_args));
                            }
                            if generic_fallback.is_none() {
                                generic_fallback = Some((cand, ext_args));
                            }
                        }
                    }
                }
                Err(Stop::Wait(k)) => {
                    if !lw.need.contains(&k) {
                        lw.need.push(k);
                    }
                    return Err(format!("waits on {k:?}"));
                }
                Err(_) => {}
            }
        }
        // Fallback: scan all loaded files (e.g., `extend i32: Writer` defined in a user file when lowered inside `core/dyn.dk`)
        for idx in 0..self.s.sources.len() {
            let file_id = FileId::new(idx as i32);
            if search_files.contains(&file_id) {
                continue;
            }
            let mut folder = Folder::new(self.s, self.stages);
            match members_of(&mut folder, file_id, concrete, Some(method_name)) {
                Ok(found) => {
                    for (cand, ext_args) in found {
                        if self.matches_vtable_method(lw, cand, &ext_args, method)? {
                            if ext_args.is_empty() {
                                return Ok((cand, ext_args));
                            }
                            if generic_fallback.is_none() {
                                generic_fallback = Some((cand, ext_args));
                            }
                        }
                    }
                }
                Err(Stop::Wait(k)) => {
                    if !lw.need.contains(&k) {
                        lw.need.push(k);
                    }
                    return Err(format!("waits on {k:?}"));
                }
                Err(_) => {}
            }
        }
        if let Some(found) = generic_fallback {
            return Ok(found);
        }
        let mname = self.s.stores.identifiers().get(method_name);
        let tname = crate::types::display::name(self.s, concrete);
        Err(self.not_yet(at, &format!("missing implementation of `{mname}` for `{tname}`")))
    }

    /// Interns (or looks up) the erased receiver thunk for `(concrete, trait_entity, method)`.
    pub(super) fn intern_dyn_thunk(
        &self,
        lw: &mut Lowerer,
        at: NodeId,
        concrete: TypeId,
        trait_entity: EntityId,
        method: &VTableMethod,
    ) -> Result<String, String> {
        let key = (concrete, trait_entity, method.name);
        if let Some(sym) = lw.dyn_thunks.get(&key) {
            return Ok(sym.clone());
        }
        let (target_f, ext_args) = self.find_concrete_method(lw, at, concrete, trait_entity, method)?;
        // Ensure target method's header is ready
        let Some(Header::Function(target_h)) = self.s.entities.header(target_f) else {
            let k = self.stages.key(crate::units::UnitId::Entity(target_f), crate::units::EntityStage::Header);
            if !lw.need.contains(&k) {
                lw.need.push(k);
            }
            return Err(format!("waits on {k:?}"));
        };
        let receiver_mode = target_h.params.first().map_or(method.receiver_mode, |p| p.mode);
        let receiver_by_ptr = super::types::param_mode_by_ptr(self.s, self.stages, target_h, receiver_mode, concrete, self.comptime_vm);
        let target_inst = Instance { f: target_f, binders: Box::new([]), const_binders: Box::new([]), ext: ext_args.into_boxed_slice() };
        let target_symbol = lw.name(self.s, target_inst)?;
        lw.private_fns.insert(target_symbol.clone());
        let concrete_ir = self.ir(lw, at, concrete)?;
        let ctx = self.s.vm.context();
        let mut arg_tys = Vec::with_capacity(method.params.len());
        let extra_hdr_params = target_h.params.iter().skip(1).filter(|p| matches!(p.kind, ParamKind::Run | ParamKind::Pack));
        for (idx, (&pty, hp)) in method.params.iter().zip(extra_hdr_params).enumerate() {
            if let Some(ir) = self.ir(lw, at, pty)? {
                let m_mode = method.param_modes.get(idx).copied().unwrap_or(hp.mode);
                let thunk_by_ptr = matches!(m_mode, crate::types::header::Mode::Inout | crate::types::header::Mode::Out)
                    || !is_thunk_scalar(ctx, ir);
                let target_by_ptr = super::types::param_mode_by_ptr(self.s, self.stages, target_h, hp.mode, pty, self.comptime_vm);
                arg_tys.push((ir, thunk_by_ptr, target_by_ptr));
            }
        }
        let ret_ty = self.ir(lw, at, method.result)?.map(|r| (r, !is_thunk_scalar(ctx, r)));
        // Elide identity forwarding thunks when the concrete target method already has the exact
        // vtable ABI signature: receiver passed by `!llvm.ptr`, every argument matches thunk ABI,
        // return is void or direct scalar (not out-ptr and not `-> inout`), and Dark calling convention.
        let is_identity_thunk = concrete_ir.is_some()
            && receiver_by_ptr
            && arg_tys.iter().all(|&(_, thunk_ptr, target_ptr)| thunk_ptr == target_ptr)
            && ret_ty.is_none_or(|(_, ret_by_ptr)| !ret_by_ptr)
            && !FnCx::uses_c_abi(target_h)
            && !super::types::result_mode_by_ptr(self.s, self.stages, target_h, method.result, self.comptime_vm);
        if is_identity_thunk {
            lw.dyn_thunks.insert(key, target_symbol.clone());
            return Ok(target_symbol);
        }
        let thunk_name = format!("dyn_thunk${}${}", lw.module, lw.dyn_thunks.len());
        lw.dyn_thunks.insert(key, thunk_name.clone());
        lw.pending_thunks.push(DynThunk {
            name: thunk_name.clone(),
            receiver_by_ptr,
            target_symbol,
            arg_tys,
            ret_ty,
            concrete_ir,
        });
        Ok(thunk_name)
    }

    /// Interns (or looks up) the constant vtable global for `(concrete, trait_entity)`.
    pub(super) fn intern_vtable(
        &mut self,
        lw: &mut Lowerer,
        at: NodeId,
        concrete: TypeId,
        trait_entity: EntityId,
    ) -> Result<String, String> {
        let key = (concrete, trait_entity);
        if let Some(sym) = lw.vtables.get(&key) {
            return Ok(sym.clone());
        }
        let layout = self.get_vtable_layout(lw, at, trait_entity)?;
        let sizer = self.sizer_self();
        let obj_layout = match sizer.type_layout(concrete) {
            Ok(l) => l,
            Err(SizeStop::Wait(k)) => {
                if !lw.need.contains(&k) {
                    lw.need.push(k);
                }
                return Err(format!("waits on {k:?}"));
            }
            Err(_) => return Err(self.not_yet(at, "sizing concrete type for vtable")),
        };
        let pw = (self.s.build.target.pointer_width() / 8) as usize;
        let total_words = layout.word_count() as usize;
        let mut bytes = vec![0u8; total_words * pw];
        let mut relocs = Vec::with_capacity(1 + layout.methods.len() + layout.supers.len());

        let write_word = |buf: &mut [u8], slot: u32, val: u64| {
            let off = slot as usize * pw;
            let le = val.to_le_bytes();
            buf[off..off + pw].copy_from_slice(&le[..pw]);
        };
        write_word(&mut bytes, 0, obj_layout.size);
        write_word(&mut bytes, 1, obj_layout.align);
        if self.s.build.info_level != crate::workspace::InfoLevel::None {
            match self.type_info_const(lw, at, concrete)? {
                CtPtr::Symbol { name, offset } => relocs.push((2 * pw as u32, name.to_string(), offset)),
                CtPtr::Vm(record) => write_word(&mut bytes, 2, record as u64),
                _ => return Err(self.not_yet(at, "a vtable's type record")),
            }
        }

        for m in &layout.methods {
            let thunk_sym = self.intern_dyn_thunk(lw, at, concrete, trait_entity, m)?;
            relocs.push((m.slot * pw as u32, thunk_sym, 0));
        }
        for vf in &layout.fields {
            let off = match sizer.keypath_byte_offset(concrete, &[KeyPathStep::Field(vf.name)]) {
                Ok(o) => o,
                Err(_) => return Err(self.not_yet(at, "computing trait field byte offset for vtable")),
            };
            write_word(&mut bytes, vf.slot, off);
        }
        for vs in &layout.supers {
            let super_vt_sym = self.intern_vtable(lw, at, concrete, vs.trait_entity)?;
            relocs.push((vs.slot * pw as u32, super_vt_sym, 0));
        }
        let trait_key = self.trait_vtable_key(trait_entity);
        let thread = self.thread_marks(lw, concrete)?;
        let sym = lw.add_vtable_global(trait_key, bytes, pw as u32, relocs, thread);
        lw.vtables.insert(key, sym.clone());
        Ok(sym)
    }

    /// Which of `Send` / `Sync` `concrete` implements, as its vtables say it (`thread = "send,sync"`): compile-time only. A `Dyn`
    /// erases the type, and the context tree reads this where a handle is made.
    fn thread_marks(&self, lw: &mut Lowerer, concrete: TypeId) -> Result<String, String> {
        let wk = &self.s.well_known;
        let mut marks: Vec<&str> = Vec::new();
        for (tr, mark) in [(wk.send_trait, "send"), (wk.sync_trait, "sync")] {
            let Some(tr) = tr else { continue };
            let mut folder = Folder::new(self.s, self.stages);
            match satisfies_trait(&mut folder, self.s.entities.get(self.me).file, tr, concrete) {
                Ok(true) => marks.push(mark),
                Ok(false) => {}
                Err(Stop::Wait(k)) => {
                    if !lw.need.contains(&k) {
                        lw.need.push(k);
                    }
                    return Err(format!("waits on {k:?}"));
                }
                // a type whose answer cannot be found is not claimed thread-safe
                Err(_) => {}
            }
        }
        Ok(marks.join(","))
    }

    /// Finds the `Type::Param` index belonging to `owner` inside `ty` (including nested binders like `Witness($T, Tr)`).
    fn find_binder_index(&self, owner: EntityId, ty: TypeId) -> Option<u16> {
        match self.s.types.get(ty) {
            Type::Param { owner: o, index } if *o == owner => Some(*index),
            Type::Nominal { args, .. } => {
                for a in args.iter() {
                    if let CtValue::Type(t) = a
                        && let Some(idx) = self.find_binder_index(owner, *t)
                    {
                        return Some(idx);
                    }
                }
                None
            }
            Type::Ptr { pointee } => self.find_binder_index(owner, *pointee),
            Type::MemRef { elem, .. } => self.find_binder_index(owner, *elem),
            Type::Array { elem, .. } => self.find_binder_index(owner, *elem),
            Type::Tuple { elems, .. } => elems.iter().find_map(|&e| self.find_binder_index(owner, e)),
            _ => None,
        }
    }

    /// Lowers `Kind::MakeDyn`: builds the concrete data pointer (or moved value) and calls the container's
    /// `FromDyn.fromDyn(data, $w)` / `FromDynOwned.fromDynOwned(value, $w)`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn lower_make_dyn(
        &mut self,
        lw: &mut Lowerer,
        b: &mut Builder,
        source: u32,
        at: NodeId,
        target_ty: TypeId,
        dyn_source: DynSource,
        concrete: TypeId,
        owned: bool,
    ) -> Result<Option<Value>, String> {
        let concrete = self.concrete(concrete);
        let target_ty = self.concrete(target_ty);
        let info = match dyn_container_info(self.s, self.stages, self.file, target_ty) {
            Ok(Some(i)) => i,
            Ok(None) => return Err(self.not_yet(at, "dynamic coercion into a non-container type")),
            Err(k) => {
                if !lw.need.contains(&k) {
                    lw.need.push(k);
                }
                return Err(format!("waits on {k:?}"));
            }
        };
        let (from_fn, ext_inst) = if owned {
            info.from_owned.ok_or_else(|| self.not_yet(at, "missing `FromDynOwned.fromDynOwned`"))?
        } else {
            info.from_borrowed.ok_or_else(|| self.not_yet(at, "missing `FromDyn.fromDyn`"))?
        };
        let Some(Header::Function(from_h)) = self.s.entities.header(from_fn) else {
            let k = self.stages.key(crate::units::UnitId::Entity(from_fn), crate::units::EntityStage::Header);
            if !lw.need.contains(&k) {
                lw.need.push(k);
            }
            return Err(format!("waits on {k:?}"));
        };
        // Bind `$T` of `fromDyn` / `fromDynOwned` to `concrete`
        let binder_idx = from_h.params.iter().find_map(|p| self.find_binder_index(from_fn, p.ty));
        let binders: Box<[Option<TypeId>]> = match binder_idx {
            Some(idx) => {
                let len = (idx as usize + 1).max(from_h.params.len());
                let mut v = vec![None; len];
                v[idx as usize] = Some(concrete);
                v.into_boxed_slice()
            }
            None => Box::new([]),
        };
        let ext: Box<[CtValue]> = match ext_inst {
            Some((_, args)) => args.into_iter().collect(),
            None => Box::new([]),
        };
        let from_sym = lw.name(self.s, Instance { f: from_fn, binders, const_binders: Box::new([]), ext })?;
        lw.private_fns.insert(from_sym.clone());

        let mut call_args: SmallVec<[Value; 2]> = SmallVec::new();
        if owned {
            let owned_by_ptr = matches!(
                self.s.entities.header(from_fn),
                Some(Header::Function(fh))
                    if fh.params.iter().find(|p| matches!(p.kind, ParamKind::Run | ParamKind::Pack))
                        .is_some_and(|p| super::types::param_mode_by_ptr(self.s, self.stages, fh, p.mode, concrete, self.comptime_vm))
            );
            if owned_by_ptr {
                let data_ptr = self.dyn_source_ptr(lw, b, source, at, dyn_source, concrete)?;
                call_args.push(data_ptr);
            } else {
                let val = match dyn_source {
                    DynSource::Value(cid) => self.lower(lw, b, source, cid)?,
                    DynSource::Place(place) => match place.root {
                        Root::Local(l) => self.read(b, l),
                        Root::Param(i) => self.params.get(i as usize).copied().flatten().and_then(|p| {
                            if self.param_by_ptr(i) {
                                let elem_ir = self.ir(lw, at, concrete).ok()??;
                                b.op("llvm.load").operand(p).result(elem_ir).build().iter().next().copied()
                            } else {
                                Some(p)
                            }
                        }),
                        Root::Global(g) => {
                            let addr = self.global_addr(lw, b, at, g)?;
                            let elem_ir = self.ir(lw, at, concrete)?;
                            elem_ir.and_then(|t| b.op("llvm.load").operand(addr).result(t).build().iter().next().copied())
                        }
                        Root::Expr(e) => self.lower(lw, b, source, e)?,
                    },
                };
                if let Some(v) = val {
                    call_args.push(v);
                }
            }
        } else {
            let data_ptr = self.dyn_source_ptr(lw, b, source, at, dyn_source, concrete)?;
            call_args.push(data_ptr);
        }
        let result: SmallVec<[Ty; 1]> = self.ir(lw, at, target_ty)?.into_iter().collect();
        self.locate(b, source, at);
        let out = b
            .op("func.call")
            .operands(&call_args)
            .results(&result)
            .attr("callee", Attr::sym(from_sym))
            .build();
        Ok(out.iter().next().copied())
    }

    /// Computes `!llvm.ptr` to a borrowed [`DynSource`] (local `Slot::Ptr`, projected field GEP, or scratch stack alloca).
    fn dyn_source_ptr(
        &mut self,
        lw: &mut Lowerer,
        b: &mut Builder,
        source: u32,
        at: NodeId,
        dyn_source: DynSource,
        concrete: TypeId,
    ) -> Result<Value, String> {
        let ptr_ty = b.ptr();
        let concrete_ir = self.ir(lw, at, concrete)?;
        // Zero-sized type: pass a non-null aligned dangling pointer (1)
        let Some(t_ir) = concrete_ir else {
            let word = self.word_int_ty(b);
            let one = b.const_int(word, 1);
            let p = b
                .op("llvm.inttoptr")
                .operand(one)
                .result(ptr_ty)
                .build()
                .iter()
                .next()
                .copied()
                .ok_or_else(|| self.not_yet(at, "ZST dyn pointer"))?;
            return Ok(p);
        };
        match dyn_source {
            DynSource::Place(place) => {
                let base_ptr = match place.root {
                    Root::Global(g) => self.global_addr(lw, b, at, g)?,
                    Root::Local(l) => match self.slots[l.0 as usize] {
                        Slot::Ptr(p, _) => p,
                        Slot::Mem(m) => {
                            let val = b.load(m, &[]);
                            let root_ty = self.concrete(place.ty);
                            let root_ir = self.ir(lw, at, root_ty)?.unwrap_or(t_ir);
                            let slot = self.alloc_local_ptr(b, root_ir)?;
                            b.op("llvm.store").operand(val).operand(slot).build();
                            slot
                        }
                        Slot::Value(v) => {
                            let root_ty = self.concrete(place.ty);
                            let root_ir = self.ir(lw, at, root_ty)?.unwrap_or(t_ir);
                            let slot = self.alloc_local_ptr(b, root_ir)?;
                            b.op("llvm.store").operand(v).operand(slot).build();
                            slot
                        }
                        Slot::None => return Err(self.not_yet(at, "taking address of uninitialized local for `Dyn`")),
                    },
                    Root::Param(i) => {
                        let p = self
                            .params
                            .get(i as usize)
                            .copied()
                            .flatten()
                            .ok_or_else(|| self.not_yet(at, "parameter of no value"))?;
                        if self.param_by_ptr(i) {
                            p
                        } else {
                            let root_ty = self.concrete(place.ty);
                            let root_ir = self.ir(lw, at, root_ty)?.unwrap_or(t_ir);
                            let slot = self.alloc_local_ptr(b, root_ir)?;
                            b.op("llvm.store").operand(p).operand(slot).build();
                            slot
                        }
                    }
                    Root::Expr(e) => self.expr_ptr_or_spill(lw, b, source, e)?,
                };
                if place.fields.is_empty() {
                    return Ok(base_ptr);
                }
                let root_ty = self.concrete(place.ty);
                let steps: SmallVec<[KeyPathStep; 4]> =
                    self.core.fields(place.fields).iter().map(|&f| KeyPathStep::Field(f)).collect();
                let off = self.sizer_self()
                    .keypath_byte_offset(root_ty, &steps)
                    .map_err(|_| self.not_yet(at, "field offset for `Dyn`"))?;
                if off == 0 {
                    return Ok(base_ptr);
                }
                let i8_ty = b.i8();
                let off_val = b.const_index(off as i64);
                let gep = b
                    .op("llvm.getelementptr")
                    .operand(base_ptr)
                    .operand(off_val)
                    .result(ptr_ty)
                    .attr("elem_type", Attr::ty(i8_ty))
                    .attr("inbounds", Attr::unit())
                    .attr("rawConstantIndices", Attr::List(vec![Attr::Int(i64::from(i32::MIN).into())]))
                    .build()
                    .iter()
                    .next()
                    .copied()
                    .ok_or_else(|| self.not_yet(at, "field GEP for `Dyn`"))?;
                Ok(gep)
            }
            DynSource::Value(cid) => {
                let val = self
                    .lower(lw, b, source, cid)?
                    .ok_or_else(|| self.not_yet(at, "coercing zero-sized value to `Dyn`"))?;
                let slot = self.alloc_local_ptr(b, t_ir)?;
                b.op("llvm.store").operand(val).operand(slot).build();
                Ok(slot)
            }
        }
    }

    pub(super) fn alloc_local_ptr(&self, b: &mut Builder, elem_ty: Ty) -> Result<Value, String> {
        let emit = |b: &mut Builder| -> Result<Value, String> {
            let i64_ty = b.i64();
            let one = b.const_int(i64_ty, 1);
            let ptr_ty = b.ptr();
            let slot = b
                .op("llvm.alloca")
                .operand(one)
                .attr("elem_type", Attr::ty(elem_ty))
                .result(ptr_ty)
                .build()
                .iter()
                .next()
                .copied()
                .ok_or_else(|| "llvm.alloca failed".to_owned())?;
            Ok(slot)
        };
        if let Some(entry) = self.entry_block {
            b.in_block_start(entry, emit)
        } else {
            emit(b)
        }
    }

    /// Calls `dynData(recv)` and `dynVTable(recv)` on a container conforming to `DynDispatch(Tr)`.
    fn call_dyn_dispatch_hooks(
        &mut self,
        lw: &mut Lowerer,
        b: &mut Builder,
        source: u32,
        at: NodeId,
        receiver: CoreId,
    ) -> Result<(Value, Value, EntityId), String> {
        let recv_ty = self.concrete(self.core.node(receiver).ty);
        let info = match dyn_container_info(self.s, self.stages, self.file, recv_ty) {
            Ok(Some(i)) => i,
            Ok(None) => return Err(self.not_yet(at, "dynamic dispatch on non-`DynDispatch` type")),
            Err(k) => {
                if !lw.need.contains(&k) {
                    lw.need.push(k);
                }
                return Err(format!("waits on {k:?}"));
            }
        };
        let trait_entity = info.trait_entity;
        let (data_fn, data_ext) = info.dyn_data.ok_or_else(|| self.not_yet(at, "missing `DynDispatch.dynData`"))?;
        let (vt_fn, vt_ext) = info.dyn_vtable.ok_or_else(|| self.not_yet(at, "missing `DynDispatch.dynVTable`"))?;
        let data_ext: Box<[CtValue]> = match data_ext {
            Some((_, a)) => a.into_iter().collect(),
            None => Box::new([]),
        };
        let vt_ext: Box<[CtValue]> = match vt_ext {
            Some((_, a)) => a.into_iter().collect(),
            None => Box::new([]),
        };
        let data_sym = lw.name(self.s, Instance { f: data_fn, binders: Box::new([]), const_binders: Box::new([]), ext: data_ext })?;
        let vt_sym = lw.name(self.s, Instance { f: vt_fn, binders: Box::new([]), const_binders: Box::new([]), ext: vt_ext })?;
        lw.private_fns.insert(data_sym.clone());
        lw.private_fns.insert(vt_sym.clone());
        let fn_self_by_ptr = |fid: EntityId| -> bool {
            matches!(
                self.s.entities.header(fid),
                Some(Header::Function(fh))
                    if fh.params.iter().find(|p| matches!(p.kind, ParamKind::Run | ParamKind::Pack))
                        .is_some_and(|p| super::types::param_mode_by_ptr(self.s, self.stages, fh, p.mode, recv_ty, self.comptime_vm))
            )
        };
        let data_by_ptr = fn_self_by_ptr(data_fn);
        let vt_by_ptr = fn_self_by_ptr(vt_fn);
        let recv_ptr = if data_by_ptr || vt_by_ptr {
            Some(self.lower_as_ptr(lw, b, source, at, receiver)?)
        } else {
            None
        };
        let recv_val = if !data_by_ptr || !vt_by_ptr {
            Some(
                self.lower(lw, b, source, receiver)?
                    .ok_or_else(|| self.not_yet(at, "dynamic dispatch on zero-sized container"))?,
            )
        } else {
            None
        };
        let data_arg = if data_by_ptr { recv_ptr.unwrap() } else { recv_val.unwrap() };
        let vt_arg = if vt_by_ptr { recv_ptr.unwrap() } else { recv_val.unwrap() };
        let ptr_ty = b.ptr();
        self.locate(b, source, at);
        let data_ptr = b
            .op("func.call")
            .operand(data_arg)
            .result(ptr_ty)
            .attr("callee", Attr::sym(data_sym))
            .build()
            .iter()
            .next()
            .copied()
            .ok_or_else(|| self.not_yet(at, "`dynData` call"))?;
        let vt_ptr = b
            .op("func.call")
            .operand(vt_arg)
            .result(ptr_ty)
            .attr("callee", Attr::sym(vt_sym))
            .build()
            .iter()
            .next()
            .copied()
            .ok_or_else(|| self.not_yet(at, "`dynVTable` call"))?;
        Ok((data_ptr, vt_ptr, trait_entity))
    }

    /// Lowers `Kind::DynCall`: emits `dyn.call` for devirtualization & vtable compaction.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn lower_dyn_call(
        &mut self,
        lw: &mut Lowerer,
        b: &mut Builder,
        source: u32,
        at: NodeId,
        result_ty: TypeId,
        receiver: CoreId,
        slot: u32,
        args: &[Arg],
    ) -> Result<Option<Value>, String> {
        let (data_ptr, vt_ptr, trait_entity) = self.call_dyn_dispatch_hooks(lw, b, source, at, receiver)?;
        let ctx = self.s.vm.context();
        let mut call_ops: SmallVec<[Value; 8]> = SmallVec::with_capacity(3 + args.len());
        call_ops.push(data_ptr);
        call_ops.push(vt_ptr);
        for a in args {
            match a {
                Arg::Value(cid) => {
                    if let Some(v) = self.lower(lw, b, source, *cid)? {
                        if !is_thunk_scalar(ctx, v.ty()) {
                            let slot_ptr = self.alloc_local_ptr(b, v.ty())?;
                            b.op("llvm.store").operand(v).operand(slot_ptr).build();
                            call_ops.push(slot_ptr);
                        } else {
                            call_ops.push(v);
                        }
                    }
                }
                Arg::Place(p) => {
                    let ptr = self.place_ptr(lw, b, source, at, p)?;
                    call_ops.push(ptr);
                }
                Arg::Type(_) | Arg::KnownType(_) | Arg::Const { .. } | Arg::DefaultConst(_) | Arg::ModeBind { .. } | Arg::ModeForward { .. } => {}
            }
        }
        let ret_ir = self.ir(lw, at, result_ty)?;
        let ret_out = match ret_ir {
            Some(r) if !is_thunk_scalar(ctx, r) => {
                let slot_ptr = self.alloc_local_ptr(b, r)?;
                call_ops.push(slot_ptr);
                Some((slot_ptr, r))
            }
            _ => None,
        };
        let thunk_ret_tys: SmallVec<[Ty; 1]> = if ret_out.is_some() {
            SmallVec::new()
        } else {
            ret_ir.into_iter().collect()
        };
        let trait_key = self.trait_vtable_key(trait_entity);
        self.locate(b, source, at);
        // what the trait says of this method (`@loans(keep)`, ...) is all a call through `Dyn` has: the implementation is not known
        let layout = self.get_vtable_layout(lw, at, trait_entity)?;
        let method = layout.methods.iter().find(|m| m.slot == slot);
        let facts = method.and_then(|m| {
            let mut folder = Folder::new(self.s, self.stages);
            crate::types::header::trait_method_facts(&mut folder, trait_entity, m.name)
        });
        let mut call = b
            .op("dyn.call")
            .operands(&call_ops)
            .results(&thunk_ret_tys)
            .attr("trait", Attr::str(&trait_key))
            .attr("slot", Attr::Int(i64::from(slot).into()));
        if let Some(m) = method {
            let mode = match m.receiver_mode {
                crate::types::header::Mode::Inout | crate::types::header::Mode::Out => "mut",
                crate::types::header::Mode::Move => "own",
                _ => "borrow",
            };
            call = call.attr("recv", Attr::str(mode));
        }
        if let Some(facts) = &facts {
            for (key, value) in crate::types::header::fact_attrs(facts.loans, &facts.semantics, &facts.contract) {
                call = call.attr(key, Attr::str(&value));
            }
        }
        let out = call.build();
        if let Some((slot_ptr, r)) = ret_out {
            let loaded = b
                .op("llvm.load")
                .operand(slot_ptr)
                .result(r)
                .build()
                .iter()
                .next()
                .copied()
                .ok_or_else(|| self.not_yet(at, "dyn aggregate return load"))?;
            Ok(Some(loaded))
        } else {
            Ok(out.iter().next().copied())
        }
    }

    /// Lowers `Kind::DynField`: loads byte offset from `vtable[slot]`, GEPs `data_ptr`, and loads the field.
    pub(super) fn lower_dyn_field(
        &mut self,
        lw: &mut Lowerer,
        b: &mut Builder,
        source: u32,
        at: NodeId,
        field_ty: TypeId,
        receiver: CoreId,
        slot: u32,
    ) -> Result<Option<Value>, String> {
        let Some(field_ir) = self.ir(lw, at, field_ty)? else {
            return Ok(None);
        };
        let (data_ptr, vt_ptr, trait_entity) = self.call_dyn_dispatch_hooks(lw, b, source, at, receiver)?;
        let off = self.load_vtable_word(b, at, vt_ptr, Some(trait_entity), slot)?;
        let ptr_ty = b.ptr();
        let i8_ty = b.i8();
        let field_ptr = b
            .op("llvm.getelementptr")
            .operand(data_ptr)
            .operand(off)
            .result(ptr_ty)
            .attr("elem_type", Attr::ty(i8_ty))
            .attr("inbounds", Attr::unit())
            .attr("rawConstantIndices", Attr::List(vec![Attr::Int(i64::from(i32::MIN).into())]))
            .build()
            .iter()
            .next()
            .copied()
            .ok_or_else(|| self.not_yet(at, "dyn field GEP"))?;
        let val = b
            .op("llvm.load")
            .operand(field_ptr)
            .result(field_ir)
            .build()
            .iter()
            .next()
            .copied()
            .ok_or_else(|| self.not_yet(at, "dyn field load"))?;
        Ok(Some(val))
    }

    /// Lowers `Kind::IndirectCall`: unpacks `{ fn_ptr, env_ptr }`, casts `fn_ptr`, and calls `func.call_indirect %fn(%env, ...args)`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn lower_indirect_call(
        &mut self,
        lw: &mut Lowerer,
        b: &mut Builder,
        source: u32,
        id: CoreId,
        at: NodeId,
        result_ty: TypeId,
        callee: CoreId,
        args: &[Arg],
    ) -> Result<Option<Value>, String> {
        let callee_ty = self.concrete(self.core.node(callee).ty);
        if matches!(self.s.types.get(callee_ty), Type::SomeFn { .. }) {
            // Direct monomorphic call to concrete value closure (`some fn(...)`): zero `call_indirect`!
            let sf = lw.resolve_some_fn(self.s, self.stages, callee_ty)?;
            let ptr_ty = b.ptr();
            let env_ptr = if sf.env_ty.is_none() {
                let _ = self.lower(lw, b, source, callee)?;
                b.op("llvm.mlir.zero")
                    .result(ptr_ty)
                    .build()
                    .iter()
                    .next()
                    .copied()
                    .ok_or_else(|| self.not_yet(at, "some fn call null env"))?
            } else {
                self.lower_as_ptr(lw, b, source, at, callee)?
            };
            let mut call_vals: SmallVec<[Value; 8]> = SmallVec::with_capacity(1 + args.len());
            call_vals.push(env_ptr);
            for (i, a) in args.iter().enumerate() {
                let exp_pty = sf.params.get(i).copied();
                match a {
                    Arg::Value(cid) => {
                        let arg_ty = self.concrete(self.core.node(*cid).ty);
                        if matches!(self.s.types.get(arg_ty), Type::SomeFn { .. })
                            && exp_pty.is_some_and(|p| matches!(self.s.types.get(p), Type::Fn { .. }))
                        {
                            call_vals.push(self.coerce_some_fn_to_fn(lw, b, source, at, *cid, arg_ty, exp_pty.unwrap())?);
                        } else if self.type_pass_by_ptr(arg_ty) {
                            if self.ir(lw, at, arg_ty)?.is_none() {
                                continue;
                            }
                            call_vals.push(self.lower_as_ptr(lw, b, source, at, *cid)?);
                        } else if let Some(v) = self.lower(lw, b, source, *cid)? {
                            call_vals.push(v);
                        }
                    }
                    Arg::Place(p) => {
                        call_vals.push(self.place_ptr(lw, b, source, at, p)?);
                    }
                    Arg::Type(_) | Arg::KnownType(_) | Arg::Const { .. } | Arg::DefaultConst(_) | Arg::ModeBind { .. } | Arg::ModeForward { .. } => {}
                }
            }
            let ret_tys: SmallVec<[Ty; 1]> = self.ir(lw, at, result_ty)?.into_iter().collect();
            self.locate(b, source, at);
            let out = b
                .op("func.call")
                .attr("callee", Attr::sym(&sf.cl_sym))
                .operands(&call_vals)
                .results(&ret_tys)
                .build();
            return Ok(out.iter().next().copied());
        }

        let closure_val = self
            .lower(lw, b, source, callee)?
            .ok_or_else(|| self.not_yet(at, "indirect call of zero-sized value"))?;
        let ptr_ty = b.ptr();
        if closure_val.ty() == ptr_ty {
            // Thin 8-byte function pointer (`fn.thin(...)` or `cc = .c` callback):
            // call directly with no `%env` argument!
            let is_dark_thin = matches!(self.s.types.get(callee_ty), Type::Fn { thin: true, .. });
            let contextless = matches!(self.s.types.get(callee_ty), Type::Fn { contextless: true, .. });
            let mut call_vals: SmallVec<[Value; 8]> = SmallVec::with_capacity(args.len());
            let mut fn_inputs: SmallVec<[Ty; 8]> = SmallVec::with_capacity(args.len());
            for a in args {
                match a {
                    Arg::Value(cid) => {
                        let arg_ty = self.concrete(self.core.node(*cid).ty);
                        if is_dark_thin && self.type_pass_by_ptr(arg_ty) {
                            if self.ir(lw, at, arg_ty)?.is_none() {
                                continue;
                            }
                            let ptr = self.lower_as_ptr(lw, b, source, at, *cid)?;
                            fn_inputs.push(ptr.ty());
                            call_vals.push(ptr);
                        } else if let Some(v) = self.lower(lw, b, source, *cid)? {
                            fn_inputs.push(v.ty());
                            call_vals.push(v);
                        }
                    }
                    Arg::Place(p) => {
                        let ptr = self.place_ptr(lw, b, source, at, p)?;
                        fn_inputs.push(ptr.ty());
                        call_vals.push(ptr);
                    }
                    Arg::Type(_) | Arg::KnownType(_) | Arg::Const { .. } | Arg::DefaultConst(_) | Arg::ModeBind { .. } | Arg::ModeForward { .. } => {}
                }
            }
            let ret_tys: SmallVec<[Ty; 1]> = self.ir(lw, at, result_ty)?.into_iter().collect();
            let fn_ty = self.fn_ir_type(&fn_inputs, &ret_tys);
            let fn_val = b
                .op("builtin.unrealized_conversion_cast")
                .operand(closure_val)
                .result(fn_ty)
                .build()
                .iter()
                .next()
                .copied()
                .ok_or_else(|| self.not_yet(at, "thin C indirect function cast"))?;
            self.locate(b, source, at);
            let mut call = b.op("func.call_indirect");
            if !is_dark_thin {
                // a C function: it takes no context
                call = call.attr("cc", Attr::str("c"));
            } else if contextless {
                call = call.attr("contextless", Attr::unit());
            }
            match self.core.call_tailcall(id) {
                crate::types::header::TailCallMode::Hint => {
                    call = call.attr("tail", Attr::unit());
                }
                crate::types::header::TailCallMode::Always => {
                    call = call.attr("musttail", Attr::unit());
                }
                crate::types::header::TailCallMode::Never => {
                    call = call.attr("notail", Attr::unit());
                }
                crate::types::header::TailCallMode::Default => {}
            }
            let out = call.operand(fn_val).operands(&call_vals).results(&ret_tys).build();
            return Ok(out.iter().next().copied());
        }
        let raw_fn = b
            .op("struct.extract")
            .operand(closure_val)
            .result(ptr_ty)
            .attr("field", Attr::str("0"))
            .build()
            .iter()
            .next()
            .copied()
            .ok_or_else(|| self.not_yet(at, "closure fn extract"))?;
        let env_ptr = b
            .op("struct.extract")
            .operand(closure_val)
            .result(ptr_ty)
            .attr("field", Attr::str("1"))
            .build()
            .iter()
            .next()
            .copied()
            .ok_or_else(|| self.not_yet(at, "closure env extract"))?;
        let mut call_vals: SmallVec<[Value; 8]> = SmallVec::with_capacity(1 + args.len());
        let mut fn_inputs: SmallVec<[Ty; 8]> = SmallVec::with_capacity(1 + args.len());
        fn_inputs.push(ptr_ty);
        call_vals.push(env_ptr);
        for a in args {
            match a {
                Arg::Value(cid) => {
                    let arg_ty = self.concrete(self.core.node(*cid).ty);
                    if self.type_pass_by_ptr(arg_ty) {
                        if self.ir(lw, at, arg_ty)?.is_none() {
                            continue;
                        }
                        let ptr = self.lower_as_ptr(lw, b, source, at, *cid)?;
                        fn_inputs.push(ptr.ty());
                        call_vals.push(ptr);
                    } else if let Some(v) = self.lower(lw, b, source, *cid)? {
                        fn_inputs.push(v.ty());
                        call_vals.push(v);
                    }
                }
                Arg::Place(p) => {
                    let ptr = self.place_ptr(lw, b, source, at, p)?;
                    fn_inputs.push(ptr.ty());
                    call_vals.push(ptr);
                }
                Arg::Type(_) | Arg::KnownType(_) | Arg::Const { .. } | Arg::DefaultConst(_) | Arg::ModeBind { .. } | Arg::ModeForward { .. } => {}
            }
        }
        let ret_tys: SmallVec<[Ty; 1]> = self.ir(lw, at, result_ty)?.into_iter().collect();
        let fn_ty = self.fn_ir_type(&fn_inputs, &ret_tys);
        let fn_val = b
            .op("builtin.unrealized_conversion_cast")
            .operand(raw_fn)
            .result(fn_ty)
            .build()
            .iter()
            .next()
            .copied()
            .ok_or_else(|| self.not_yet(at, "indirect function cast"))?;
        self.locate(b, source, at);
        let mut call = b.op("func.call_indirect");
        if matches!(self.s.types.get(callee_ty), Type::Fn { contextless: true, .. }) {
            call = call.attr("contextless", Attr::unit());
        }
        match self.core.call_tailcall(id) {
            crate::types::header::TailCallMode::Hint => {
                call = call.attr("tail", Attr::unit());
            }
            crate::types::header::TailCallMode::Always => {
                call = call.attr("musttail", Attr::unit());
            }
            crate::types::header::TailCallMode::Never => {
                call = call.attr("notail", Attr::unit());
            }
            crate::types::header::TailCallMode::Default => {}
        }
        let out = call.operand(fn_val).operands(&call_vals).results(&ret_tys).build();
        Ok(out.iter().next().copied())
    }

    /// Lowers `Kind::WitnessVTable`: returns `llvm.mlir.addressof @vtable_sym : !llvm.ptr`.
    pub(super) fn lower_witness_vtable(
        &mut self,
        lw: &mut Lowerer,
        b: &mut Builder,
        at: NodeId,
        concrete: TypeId,
        trait_ty: TypeId,
    ) -> Result<Option<Value>, String> {
        let concrete = self.concrete(concrete);
        let trait_ty = self.concrete(trait_ty);
        let Type::Nominal { entity: trait_entity, .. } = *self.s.types.get(trait_ty) else {
            return Err(self.not_yet(at, "`Witness.vtable` with non-nominal trait"));
        };
        let sym = self.intern_vtable(lw, at, concrete, trait_entity)?;
        let ptr_ty = b.ptr();
        let addr = b
            .op("llvm.mlir.addressof")
            .attr("global_name", Attr::sym(sym))
            .result(ptr_ty)
            .build()
            .iter()
            .next()
            .copied()
            .ok_or_else(|| self.not_yet(at, "vtable addressof"))?;
        Ok(Some(addr))
    }

    /// Lowers `Kind::WitnessMethod`: returns `!llvm.ptr` pointing to the erased method thunk.
    pub(super) fn lower_witness_method(
        &self,
        lw: &mut Lowerer,
        b: &mut Builder,
        at: NodeId,
        concrete: TypeId,
        trait_ty: TypeId,
        name: IdentifierId,
    ) -> Result<Option<Value>, String> {
        let concrete = self.concrete(concrete);
        let trait_ty = self.concrete(trait_ty);
        let Type::Nominal { entity: trait_entity, .. } = *self.s.types.get(trait_ty) else {
            return Err(self.not_yet(at, "`Witness.method` with non-nominal trait"));
        };
        let layout = self.get_vtable_layout(lw, at, trait_entity)?;
        let method = layout
            .methods
            .iter()
            .find(|m| m.name == name)
            .ok_or_else(|| self.not_yet(at, "trait method not in vtable"))?;
        let thunk_sym = self.intern_dyn_thunk(lw, at, concrete, trait_entity, method)?;
        let ptr_ty = b.ptr();
        let mut inputs: SmallVec<[Ty; 8]> = SmallVec::with_capacity(1 + method.params.len());
        inputs.push(ptr_ty);
        for &pty in method.params.iter() {
            if let Some(ir) = self.ir(lw, at, pty)? {
                inputs.push(ir);
            }
        }
        let ret_tys: SmallVec<[Ty; 1]> = self.ir(lw, at, method.result)?.into_iter().collect();
        let wrap_sym = lw.intern_fn_env_wrapper(&thunk_sym, &inputs, &ret_tys, false);
        let mut env_inputs: SmallVec<[Ty; 8]> = SmallVec::with_capacity(1 + inputs.len());
        env_inputs.push(ptr_ty);
        env_inputs.extend_from_slice(&inputs);
        let fn_ty = self.fn_ir_type(&env_inputs, &ret_tys);
        let fn_val = b
            .op("func.constant")
            .attr("value", Attr::sym(&wrap_sym))
            .result(fn_ty)
            .build()
            .iter()
            .next()
            .copied()
            .ok_or_else(|| self.not_yet(at, "witness method func.constant"))?;
        let raw_ptr = b
            .op("builtin.unrealized_conversion_cast")
            .operand(fn_val)
            .result(ptr_ty)
            .build()
            .iter()
            .next()
            .copied()
            .ok_or_else(|| self.not_yet(at, "witness method ptr cast"))?;
        let null_env = b
            .op("llvm.mlir.zero")
            .result(ptr_ty)
            .build()
            .iter()
            .next()
            .copied()
            .ok_or_else(|| self.not_yet(at, "witness method null env"))?;
        let fn_pair_ty = self.tuple_ir_type(&[ptr_ty, ptr_ty]);
        Ok(Some(b.struct_make(fn_pair_ty, &[raw_ptr, null_env])))
    }

    /// Lowers `Kind::WitnessFieldOffset`: compile-time byte offset of `name` inside `concrete`.
    pub(super) fn lower_witness_field_offset(
        &self,
        b: &mut Builder,
        at: NodeId,
        concrete: TypeId,
        name: IdentifierId,
    ) -> Result<Option<Value>, String> {
        let concrete = self.concrete(concrete);
        let off = self.sizer_self()
            .keypath_byte_offset(concrete, &[KeyPathStep::Field(name)])
            .map_err(|_| self.not_yet(at, "`Witness.fieldOffset`"))?;
        Ok(Some(b.const_int(b.index(), i128::from(off))))
    }

    /// Lowers `Kind::WitnessLayout`: compile-time `size` or `align` of `concrete`.
    pub(super) fn lower_witness_layout(
        &self,
        lw: &mut Lowerer,
        b: &mut Builder,
        at: NodeId,
        concrete: TypeId,
        align: bool,
    ) -> Result<Option<Value>, String> {
        let concrete = self.concrete(concrete);
        let layout = match self.sizer_self().type_layout(concrete) {
            Ok(l) => l,
            Err(SizeStop::Wait(k)) => {
                if !lw.need.contains(&k) {
                    lw.need.push(k);
                }
                return Err(format!("waits on {k:?}"));
            }
            Err(_) => return Err(self.not_yet(at, "`Witness.size` / `Witness.align`")),
        };
        let val = if align { layout.align } else { layout.size };
        Ok(Some(b.const_int(b.index(), i128::from(val))))
    }

    /// Lowers `Kind::VTableMeta`: loads word 0 (`size`), word 1 (`align`), or word 2 (`info: Ptr(TypeInfo)`).
    pub(super) fn lower_vtable_meta(
        &mut self,
        lw: &mut Lowerer,
        b: &mut Builder,
        source: u32,
        at: NodeId,
        vtable: CoreId,
        slot: u32,
    ) -> Result<Option<Value>, String> {
        let mut inner = self.concrete(self.core.node(vtable).ty);
        loop {
            match self.s.types.get(inner) {
                Type::Ptr { pointee } => inner = *pointee,
                Type::Nominal { entity, args } if Some(*entity) == self.s.well_known.ptr => {
                    if let Some(CtValue::Type(pointee)) = args.first() {
                        inner = *pointee;
                    } else {
                        break;
                    }
                }
                _ => break,
            }
        }
        let trait_entity = match self.s.types.get(inner) {
            Type::Nominal { args, .. } => args.first().and_then(|a| match a {
                CtValue::Type(tr_ty) => match self.s.types.get(*tr_ty) {
                    Type::Nominal { entity, .. }
                        if self.s.entities.get(*entity).kind == crate::units::entity::EntityKind::Trait =>
                    {
                        Some(*entity)
                    }
                    _ => None,
                },
                _ => None,
            }),
            _ => None,
        };
        let vt_ptr = self
            .lower(lw, b, source, vtable)?
            .ok_or_else(|| self.not_yet(at, "`VTable` pointer of no value"))?;
        if slot == 2 {
            // Load `Ptr(TypeInfo)` directly as `!llvm.ptr` to preserve pointer provenance.
            // Emit `dyn.slot_word` when the trait entity is known so `compact-vtables` keeps
            // slot 2 alive and remaps its index if earlier header slots are compacted.
            let ptr_ty = b.ptr();
            if let Some(tr) = trait_entity {
                let trait_key = self.trait_vtable_key(tr);
                let info_ptr = b
                    .op("dyn.slot_word")
                    .operand(vt_ptr)
                    .result(ptr_ty)
                    .attr("trait", Attr::str(&trait_key))
                    .attr("slot", Attr::Int(2.into()))
                    .build()
                    .iter()
                    .next()
                    .copied()
                    .ok_or_else(|| self.not_yet(at, "dyn.slot_word info"))?;
                return Ok(Some(info_ptr));
            }
            let slot_ptr = b
                .op("llvm.getelementptr")
                .operand(vt_ptr)
                .result(ptr_ty)
                .attr("elem_type", Attr::ty(ptr_ty))
                .attr("inbounds", Attr::unit())
                .attr("rawConstantIndices", Attr::List(vec![Attr::Int(2.into())]))
                .build()
                .iter()
                .next()
                .copied()
                .ok_or_else(|| self.not_yet(at, "vtable info GEP"))?;
            let info_ptr = b
                .op("llvm.load")
                .operand(slot_ptr)
                .result(ptr_ty)
                .build()
                .iter()
                .next()
                .copied()
                .ok_or_else(|| self.not_yet(at, "vtable info load"))?;
            return Ok(Some(info_ptr));
        }
        let val = self.load_vtable_word(b, at, vt_ptr, trait_entity, slot)?;
        Ok(Some(val))
    }

    /// Lowers `Kind::DynUpcast`: extracts `(data_ptr, sub_vt_ptr)` via `DynDispatch`, loads the
    /// supertrait vtable pointer from `sub_vt_ptr[slot]` via `dyn.slot_word : !llvm.ptr`, and
    /// constructs the target `Dyn(Super)` fat pointer `{ data, vtable }`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn lower_dyn_upcast(
        &mut self,
        lw: &mut Lowerer,
        b: &mut Builder,
        source: u32,
        at: NodeId,
        src_node: CoreId,
        sub_trait: EntityId,
        slot: u32,
        target_ty: TypeId,
    ) -> Result<Option<Value>, String> {
        let (data_ptr, sub_vt_ptr, _) = self.call_dyn_dispatch_hooks(lw, b, source, at, src_node)?;
        let ptr_ty = b.ptr();
        let trait_key = self.trait_vtable_key(sub_trait);
        let super_vt_ptr = b
            .op("dyn.slot_word")
            .operand(sub_vt_ptr)
            .result(ptr_ty)
            .attr("trait", Attr::str(&trait_key))
            .attr("slot", Attr::Int(i64::from(slot).into()))
            .build()
            .iter()
            .next()
            .copied()
            .ok_or_else(|| self.not_yet(at, "dyn.slot_word supertrait vtable"))?;
        let target_ir = self
            .ir(lw, at, target_ty)?
            .ok_or_else(|| self.not_yet(at, "Dyn(Super) upcast target type"))?;
        // Match `Dyn(Super)` field order (`data`, `vtable`).
        let vals = if let Some((_, h, _)) = self.record(target_ty) {
            let mut ordered = SmallVec::<[Value; 2]>::new();
            for f in &h.fields {
                if f.compile_time {
                    continue;
                }
                if self.s.stores.identifiers().get(f.name) == "vtable" {
                    ordered.push(super_vt_ptr);
                } else {
                    ordered.push(data_ptr);
                }
            }
            ordered
        } else {
            smallvec::smallvec![data_ptr, super_vt_ptr]
        };
        Ok(Some(b.struct_make(target_ir, &vals)))
    }
}

/// Suppresses unused import warning if `ParamKind` isn't needed directly here.
const _: Option<ParamKind> = None;
