//! Dynamic dispatch lowering (`MakeDyn`, `DynCall`, `DynField`, `IndirectCall`, `Witness*`, `VTableMeta`).
//!
//! Emits deduplicated static constant vtable globals (`llvm.mlir.global constant` with `relocs`),
//! erased receiver thunks (`func.func`), and `func.call_indirect` dispatch.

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
use crate::types::header::{Header, Mode, ParamKind};
use crate::types::layout::{SizeStop, Sizer};
use crate::types::traits::{VTableLayout, VTableMethod, dyn_container_info, members_of, vtable_layout};
use crate::types::ty::Type;

/// An erased dynamic-dispatch thunk queued for emission at module level.
pub(super) struct DynThunk {
    pub(super) name: String,
    pub(super) receiver_mode: Mode,
    pub(super) target_symbol: String,
    pub(super) arg_tys: Vec<Ty>,
    pub(super) ret_ty: Option<Ty>,
    pub(super) concrete_ir: Option<Ty>,
}

impl DynThunk {
    /// Emits this thunk's `func.func` into `b` at module level.
    pub(super) fn emit(&self, b: &mut Builder) {
        let ptr_ty = b.ptr();
        let mut params: SmallVec<[(&str, Ty); 8]> = SmallVec::with_capacity(1 + self.arg_tys.len());
        params.push(("data", ptr_ty));
        let arg_names = ["a0", "a1", "a2", "a3", "a4", "a5", "a6", "a7"];
        let mut owned_names: Vec<String> = Vec::new();
        for (i, &ty) in self.arg_tys.iter().enumerate() {
            if i < arg_names.len() {
                params.push((arg_names[i], ty));
            } else {
                owned_names.push(format!("a{i}"));
                // placeholder replaced below
                params.push(("", ty));
            }
        }
        // Patch any >8 param names safely without lifetime issues
        let owned_refs: Vec<(&str, Ty)> = params
            .iter()
            .enumerate()
            .map(|(idx, &(name, ty))| {
                if idx > 0 && idx - 1 >= arg_names.len() {
                    (owned_names[idx - 1 - arg_names.len()].as_str(), ty)
                } else {
                    (name, ty)
                }
            })
            .collect();
        let returns: SmallVec<[Ty; 1]> = self.ret_ty.into_iter().collect();
        let receiver_mode = self.receiver_mode;
        let concrete_ir = self.concrete_ir;
        let target_symbol = self.target_symbol.as_str();
        b.func(&self.name).args(&owned_refs).returns(&returns).define(|b, values| {
            let data_ptr = values[0];
            let extra_args = &values[1..];
            let mut call_args: SmallVec<[Value; 8]> = SmallVec::with_capacity(1 + extra_args.len());
            let mut inout_slot: Option<Value> = None;

            if let Some(t_ir) = concrete_ir {
                let loaded = b
                    .op("llvm.load")
                    .operand(data_ptr)
                    .result(t_ir)
                    .build()
                    .iter()
                    .next()
                    .copied()
                    .expect("llvm.load result");
                if receiver_mode == Mode::Inout {
                    let mem_ty = b.memref::<i64>(&[], t_ir);
                    let slot = b.alloca(mem_ty, &[]);
                    b.store(loaded, slot, &[]);
                    call_args.push(slot);
                    inout_slot = Some(slot);
                } else {
                    call_args.push(loaded);
                }
            }
            call_args.extend_from_slice(extra_args);
            let out = b
                .op("func.call")
                .operands(&call_args)
                .results(&returns)
                .attr("callee", Attr::sym(target_symbol))
                .build();
            let ret_val = out.iter().next().copied();
            if let Some(slot) = inout_slot {
                let updated = b.load(slot, &[]);
                b.op("llvm.store").operand(updated).operand(data_ptr).build();
            }
            let ret_slice: SmallVec<[Value; 1]> = ret_val.into_iter().collect();
            b.ret(&ret_slice);
            Values::new()
        });
    }
}

impl<'a> FnCx<'a> {
    /// Helper: builds a DIL `Type::Func` `Ty` from `inputs` and `results`.
    fn fn_ir_type(&self, inputs: &[Ty], results: &[Ty]) -> Ty {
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

    /// Helper: loads a `usize` (`index`) word from `vt_ptr[slot]`.
    fn load_vtable_word(&self, b: &mut Builder, at: NodeId, vt_ptr: Value, slot: u32) -> Result<Value, String> {
        let ptr_ty = b.ptr();
        let word_ty = self.word_int_ty(b);
        let idx_ty = b.index();
        let slot_ptr = b
            .op("llvm.getelementptr")
            .operand(vt_ptr)
            .result(ptr_ty)
            .attr("elem_type", Attr::ty(word_ty))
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

    /// Finds the concrete method implementing trait method `method_name` on `concrete`.
    fn find_concrete_method(
        &self,
        lw: &mut Lowerer,
        at: NodeId,
        concrete: TypeId,
        trait_entity: EntityId,
        method_name: IdentifierId,
    ) -> Result<(EntityId, Vec<CtValue>), String> {
        let trait_file = self.s.entities.get(trait_entity).file;
        let mut search_files: SmallVec<[FileId; 4]> = SmallVec::new();
        search_files.push(self.file);
        if !search_files.contains(&trait_file) {
            search_files.push(trait_file);
        }
        if let Type::Nominal { entity, .. } = self.s.types.get(concrete) {
            let def_file = self.s.entities.get(*entity).file;
            if !search_files.contains(&def_file) {
                search_files.push(def_file);
            }
        }
        for &from in &search_files {
            let mut folder = Folder::new(self.s, self.stages);
            match members_of(&mut folder, from, concrete, Some(method_name)) {
                Ok(found) if !found.is_empty() => return Ok(found.into_iter().next().unwrap()),
                Ok(_) => {}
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
                Ok(found) if !found.is_empty() => return Ok(found.into_iter().next().unwrap()),
                Ok(_) => {}
                Err(Stop::Wait(k)) => {
                    if !lw.need.contains(&k) {
                        lw.need.push(k);
                    }
                    return Err(format!("waits on {k:?}"));
                }
                Err(_) => {}
            }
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
        let (target_f, ext_args) = self.find_concrete_method(lw, at, concrete, trait_entity, method.name)?;
        // Ensure target method's header is ready
        let Some(Header::Function(target_h)) = self.s.entities.header(target_f) else {
            let k = self.stages.key(crate::units::UnitId::Entity(target_f), crate::units::EntityStage::Header);
            if !lw.need.contains(&k) {
                lw.need.push(k);
            }
            return Err(format!("waits on {k:?}"));
        };
        let receiver_mode = target_h.params.first().map_or(method.receiver_mode, |p| p.mode);
        let target_inst = Instance { f: target_f, binders: Box::new([]), ext: ext_args.into_boxed_slice() };
        let target_symbol = lw.name(self.s, target_inst)?;
        let concrete_ir = self.ir(lw, at, concrete)?;
        let mut arg_tys = Vec::with_capacity(method.params.len());
        for &pty in method.params.iter() {
            if let Some(ir) = self.ir(lw, at, pty)? {
                arg_tys.push(ir);
            }
        }
        let ret_ty = self.ir(lw, at, method.result)?;
        let thunk_name = format!("dyn_thunk${}${}", lw.module, lw.dyn_thunks.len());
        lw.dyn_thunks.insert(key, thunk_name.clone());
        lw.pending_thunks.push(DynThunk {
            name: thunk_name.clone(),
            receiver_mode,
            target_symbol,
            arg_tys,
            ret_ty,
            concrete_ir,
        });
        Ok(thunk_name)
    }

    /// Interns (or looks up) the constant vtable global for `(concrete, trait_entity)`.
    pub(super) fn intern_vtable(
        &self,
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
        let sizer = Sizer::eager(self.s, self.stages);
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
        let total_words = crate::types::traits::VTABLE_HEADER_WORDS as usize + layout.methods.len() + layout.fields.len();
        let mut bytes = vec![0u8; total_words * pw];
        let mut relocs = Vec::with_capacity(layout.methods.len());

        let write_word = |buf: &mut [u8], slot: u32, val: u64| {
            let off = slot as usize * pw;
            let le = val.to_le_bytes();
            buf[off..off + pw].copy_from_slice(&le[..pw]);
        };
        write_word(&mut bytes, 0, obj_layout.size);
        write_word(&mut bytes, 1, obj_layout.align);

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
        let sym = lw.add_global(bytes, pw as u32, relocs);
        lw.vtables.insert(key, sym.clone());
        Ok(sym)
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
        let from_sym = lw.name(self.s, Instance { f: from_fn, binders, ext })?;

        let mut call_args: SmallVec<[Value; 2]> = SmallVec::new();
        if owned {
            let val = match dyn_source {
                DynSource::Value(cid) => self.lower(lw, b, source, cid)?,
                DynSource::Place(place) => match place.root {
                    Root::Local(l) => self.read(b, l),
                    Root::Param(i) => self.params.get(i as usize).copied().flatten().map(|m| b.load(m, &[])),
                },
            };
            if let Some(v) = val {
                call_args.push(v);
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
                        let m = self
                            .params
                            .get(i as usize)
                            .copied()
                            .flatten()
                            .ok_or_else(|| self.not_yet(at, "`inout` parameter of no value"))?;
                        let val = b.load(m, &[]);
                        let root_ty = self.concrete(place.ty);
                        let root_ir = self.ir(lw, at, root_ty)?.unwrap_or(t_ir);
                        let slot = self.alloc_local_ptr(b, root_ir)?;
                        b.op("llvm.store").operand(val).operand(slot).build();
                        slot
                    }
                };
                if place.fields.is_empty() {
                    return Ok(base_ptr);
                }
                let root_ty = self.concrete(place.ty);
                let steps: SmallVec<[KeyPathStep; 4]> =
                    self.core.fields(place.fields).iter().map(|&f| KeyPathStep::Field(f)).collect();
                let off = Sizer::eager(self.s, self.stages)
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

    fn alloc_local_ptr(&self, b: &mut Builder, elem_ty: Ty) -> Result<Value, String> {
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
    }

    /// Calls `dynData(recv)` and `dynVTable(recv)` on a container conforming to `DynDispatch(Tr)`.
    fn call_dyn_dispatch_hooks(
        &mut self,
        lw: &mut Lowerer,
        b: &mut Builder,
        source: u32,
        at: NodeId,
        receiver: CoreId,
    ) -> Result<(Value, Value), String> {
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
        let data_sym = lw.name(self.s, Instance { f: data_fn, binders: Box::new([]), ext: data_ext })?;
        let vt_sym = lw.name(self.s, Instance { f: vt_fn, binders: Box::new([]), ext: vt_ext })?;
        let recv_val = self
            .lower(lw, b, source, receiver)?
            .ok_or_else(|| self.not_yet(at, "dynamic dispatch on zero-sized container"))?;
        let ptr_ty = b.ptr();
        self.locate(b, source, at);
        let data_ptr = b
            .op("func.call")
            .operand(recv_val)
            .result(ptr_ty)
            .attr("callee", Attr::sym(data_sym))
            .build()
            .iter()
            .next()
            .copied()
            .ok_or_else(|| self.not_yet(at, "`dynData` call"))?;
        let vt_ptr = b
            .op("func.call")
            .operand(recv_val)
            .result(ptr_ty)
            .attr("callee", Attr::sym(vt_sym))
            .build()
            .iter()
            .next()
            .copied()
            .ok_or_else(|| self.not_yet(at, "`dynVTable` call"))?;
        Ok((data_ptr, vt_ptr))
    }

    /// Lowers `Kind::DynCall`: loads thunk pointer from `vtable[slot]` and calls it via `func.call_indirect`.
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
        let (data_ptr, vt_ptr) = self.call_dyn_dispatch_hooks(lw, b, source, at, receiver)?;
        let ptr_ty = b.ptr();
        let slot_ptr = b
            .op("llvm.getelementptr")
            .operand(vt_ptr)
            .result(ptr_ty)
            .attr("elem_type", Attr::ty(ptr_ty))
            .attr("rawConstantIndices", Attr::List(vec![Attr::Int(i64::from(slot).into())]))
            .build()
            .iter()
            .next()
            .copied()
            .ok_or_else(|| self.not_yet(at, "vtable slot GEP"))?;
        let raw_fn = b
            .op("llvm.load")
            .operand(slot_ptr)
            .result(ptr_ty)
            .build()
            .iter()
            .next()
            .copied()
            .ok_or_else(|| self.not_yet(at, "vtable slot load"))?;
        let mut call_vals: SmallVec<[Value; 8]> = SmallVec::with_capacity(1 + args.len());
        let mut fn_inputs: SmallVec<[Ty; 8]> = SmallVec::with_capacity(1 + args.len());
        call_vals.push(data_ptr);
        fn_inputs.push(ptr_ty);
        for a in args {
            if let Arg::Value(cid) = a
                && let Some(v) = self.lower(lw, b, source, *cid)?
            {
                fn_inputs.push(v.ty());
                call_vals.push(v);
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
            .ok_or_else(|| self.not_yet(at, "dyn function cast"))?;
        self.locate(b, source, at);
        let out = b
            .op("func.call_indirect")
            .operand(fn_val)
            .operands(&call_vals)
            .results(&ret_tys)
            .build();
        Ok(out.iter().next().copied())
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
        let (data_ptr, vt_ptr) = self.call_dyn_dispatch_hooks(lw, b, source, at, receiver)?;
        let off = self.load_vtable_word(b, at, vt_ptr, slot)?;
        let ptr_ty = b.ptr();
        let i8_ty = b.i8();
        let field_ptr = b
            .op("llvm.getelementptr")
            .operand(data_ptr)
            .operand(off)
            .result(ptr_ty)
            .attr("elem_type", Attr::ty(i8_ty))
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

    /// Lowers `Kind::IndirectCall`: casts a `!llvm.ptr` function value and calls it via `func.call_indirect`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn lower_indirect_call(
        &mut self,
        lw: &mut Lowerer,
        b: &mut Builder,
        source: u32,
        at: NodeId,
        result_ty: TypeId,
        callee: CoreId,
        args: &[Arg],
    ) -> Result<Option<Value>, String> {
        let raw_fn = self
            .lower(lw, b, source, callee)?
            .ok_or_else(|| self.not_yet(at, "indirect call of zero-sized value"))?;
        let mut call_vals: SmallVec<[Value; 8]> = SmallVec::with_capacity(args.len());
        let mut fn_inputs: SmallVec<[Ty; 8]> = SmallVec::with_capacity(args.len());
        for a in args {
            if let Arg::Value(cid) = a
                && let Some(v) = self.lower(lw, b, source, *cid)?
            {
                fn_inputs.push(v.ty());
                call_vals.push(v);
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
        let out = b
            .op("func.call_indirect")
            .operand(fn_val)
            .operands(&call_vals)
            .results(&ret_tys)
            .build();
        Ok(out.iter().next().copied())
    }

    /// Lowers `Kind::WitnessVTable`: returns `llvm.mlir.addressof @vtable_sym : !llvm.ptr`.
    pub(super) fn lower_witness_vtable(
        &self,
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
        let fn_ty = self.fn_ir_type(&inputs, &ret_tys);
        let fn_val = b
            .op("func.constant")
            .attr("value", Attr::sym(thunk_sym))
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
        Ok(Some(raw_ptr))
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
        let off = Sizer::eager(self.s, self.stages)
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
        let layout = match Sizer::eager(self.s, self.stages).type_layout(concrete) {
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

    /// Lowers `Kind::VTableMeta`: loads word 0 (`size`) or word 1 (`align`) from a `Ptr(VTable(Tr))`.
    pub(super) fn lower_vtable_meta(
        &mut self,
        lw: &mut Lowerer,
        b: &mut Builder,
        source: u32,
        at: NodeId,
        vtable: CoreId,
        align: bool,
    ) -> Result<Option<Value>, String> {
        let vt_ptr = self
            .lower(lw, b, source, vtable)?
            .ok_or_else(|| self.not_yet(at, "`VTable` pointer of no value"))?;
        let val = self.load_vtable_word(b, at, vt_ptr, u32::from(align))?;
        Ok(Some(val))
    }
}

/// Suppresses unused import warning if `ParamKind` isn't needed directly here.
const _: Option<ParamKind> = None;
