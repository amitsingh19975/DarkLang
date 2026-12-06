//! Running a computed argument at compile time (frontend-syntax.md section 3): `findLib("ssl")` in `@library(...)` is lowered
//! with what it calls, run on the session's VM, and its value read back by its type into a compile-time value (`CtValue`),
//! kept for what reads it (`Session::comptime`). The VM is the session's: what an earlier run loaded is called, not loaded
//! again. A pure call (its value depends on its arguments alone: it reaches no other library's function, unless that is
//! `@pure`, and no mutable global, through anything it calls) is cached by what it calls and with what (`Session::comptime_cache`): written
//! twice, it runs once.
//!
//! Pointers (`Ptr(T)`), pointer-to-pointer, structs/enums/slices containing pointers, shared DAGs, and cyclic graphs are
//! validated against live VM heap/runtime memory (`Vm::validate_read`) and snapshotted into a self-contained relocatable
//! [`ConstArena`] so lowering emits native `llvm.mlir.global` data with relocations.

use std::sync::Arc;

use dark_lang_adt::map::{FastMap, FastSet};
use dark_lang_dil::builder::Built;
use dark_lang_dil::parser::ir::attr::AttrValue;
use dark_lang_dil::parser::ir::ids::{OpId, RegionId, TypeId as IrType};
use dark_lang_dil::parser::ir::layout::{field_offsets, layout_of};
use dark_lang_dil::parser::ir::module::Module;
use dark_lang_dil::parser::ir::types::Type as Ir;
use dark_lang_dil::vm::boxed::to_raw;
use dark_lang_dil::vm::ffi::Kind as FfiKind;
use dark_lang_dil::vm::{Value, Vm, memory};

use crate::comptime::value::{ConstArena, CtPtr, CtValue};
use crate::ids::{EntityId, TypeId};
use crate::session::Session;
use crate::types::header::Header;
use crate::types::layout::Sizer;
use crate::types::ty::{FloatFormat, Type};
use crate::units::Stages;
use crate::units::entity::EntityKind;

/// Maximum snapshotted compile-time arena size (64 MiB) to guard against malformed huge lengths.
const MAX_ARENA_BYTES: usize = 64 * 1024 * 1024;

/// What a computed call is, for the cache: the function, its arguments' types (its instance) and their values.
pub type CallKey = (EntityId, Box<[TypeId]>, Box<[CtValue]>);

/// What a run gave: the value, and whether it is pure (cacheable by the call's arguments).
pub struct Ran {
    pub value: CtValue,
    pub pure: bool,
}

/// Loads the lowered computed argument `e` (its function is `name` in `built`) into the session's VM, runs it, and reads
/// its value as its type says.
pub fn run(s: &Session, stages: &Stages, e: EntityId, built: &Built, name: &str) -> Result<Ran, String> {
    let entity = s.entities.get(e);
    let side = s.sides.get(&entity.file).ok_or("no side table")?;
    let ty = side.ty(entity.node).ok_or("no type")?;
    let vm = s.vm.vm();
    vm.set_leak_report(false);
    // what this module defines, and whether each is pure, before the VM lowers it
    let pure = {
        let mut loaded = s.vm.loaded();
        purity(built, name, &mut loaded.impure)
    };
    vm.add_built_named(built, name).map_err(|e| e.to_string())?;
    let value = vm.call(name, &[])?;
    // read now: pointers, `str`, and slices reference VM memory, which a later run may free and reuse
    let reader = Reader::new(s, stages, vm, built);
    let value = reader.read_root(ty, &value)?;
    Ok(Ran { value, pure })
}

/// Reads a VM return value of frontend type `ty` into a self-contained [`CtValue`].
pub(crate) fn read_value(
    s: &Session,
    stages: &Stages,
    vm: &Vm,
    built: &Built,
    ty: TypeId,
    v: &Value,
) -> Result<CtValue, String> {
    // Zero-allocation fast path for primitive scalars (covers >95% of `#ir` folds and scalar `#run`s).
    let mut cur = ty;
    loop {
        match (s.types.get(cur), v) {
            (Type::Int { bits, lanes: 1, signed, scalable: false }, Value::Int(i)) => {
                return Ok(CtValue::Int(extend(i128::from(*i), u32::from(*bits), *signed)));
            }
            (Type::Index { signed }, Value::Int(i)) => {
                return Ok(CtValue::Int(extend(i128::from(*i), s.rules.pointer_width, *signed)));
            }
            (Type::Mask { lanes: 1, scalable: false }, Value::Int(i)) => return Ok(CtValue::Bool(*i != 0)),
            (Type::Float { format, lanes: 1, scalable: false }, Value::Float(f)) if *format != FloatFormat::F128 => {
                return Ok(CtValue::float(*f));
            }
            (Type::Within { base, .. }, _) => cur = *base,
            (Type::Unit, _) => return Ok(CtValue::Tuple(Box::new([]))),
            _ => break,
        }
    }
    Reader::new(s, stages, vm, built).read_root(ty, v)
}

/// Adds to `impure` what `built` defines that a pure function doesn't reach (other libraries' functions, mutable globals,
/// the functions that reach either, directly or through what they call), and says whether `root` is pure. What the module
/// declares and an earlier one defined is in `impure` already when it isn't pure.
fn purity(built: &Built, root: &str, impure: &mut FastSet<String>) -> bool {
    let module = &built.module;
    let ctx = &built.ctx;
    let (lib, constant, pure) = (module.attr_key("lib"), module.attr_key("constant"), module.attr_key("pure"));
    let mut reaches: FastMap<String, FastSet<String>> = FastMap::default();
    for op in module.block_ops(module.module_block()) {
        let data = module.op(op);
        if !dark_lang_common::index::Index::is_valid(&data.sym_name) {
            continue;
        }
        let symbol = module.get_ident(data.sym_name).to_owned();
        let kind = module.get_string(data.name);
        let defined = data.regions.iter().any(|&r| !module.region(r).blocks.is_empty());
        if kind == "func.func" && defined {
            let mut refs = FastSet::default();
            for &r in &data.regions {
                symbols_in(built, r, &mut refs);
            }
            reaches.insert(symbol, refs);
        } else if kind == "func.func" {
            // another library's function, unless it is said to be `@pure`
            if ctx.get_attr_key(data.attrs, &lib).is_some() && ctx.get_attr_key(data.attrs, &pure).is_none() {
                impure.insert(symbol);
            }
        } else if kind.ends_with(".global") && ctx.get_attr_key(data.attrs, &constant).is_none() {
            impure.insert(symbol);
        }
    }
    // what reaches something impure is impure: to a fixed point over the module's calls
    loop {
        let found: Vec<String> = reaches
            .iter()
            .filter(|(f, refs)| !impure.contains(*f) && refs.iter().any(|r| impure.contains(r)))
            .map(|(f, _)| f.clone())
            .collect();
        if found.is_empty() {
            break;
        }
        impure.extend(found);
    }
    !impure.contains(root)
}

/// The symbols the ops of region `r` name (a callee, a global's address, a table's entries), nested regions too.
fn symbols_in(built: &Built, r: RegionId, out: &mut FastSet<String>) {
    let module = &built.module;
    for &block in &module.region(r).blocks {
        for op in module.block_ops(block) {
            symbols_of(built, op, out);
        }
    }
}

fn symbols_of(built: &Built, op: OpId, out: &mut FastSet<String>) {
    let module = &built.module;
    let data = module.op(op);
    if let Some(attrs) = built.ctx.get_attr(data.attrs) {
        symbols_in_attr(module, attrs, built, out);
    }
    for &r in &data.regions {
        symbols_in(built, r, out);
    }
}

fn symbols_in_attr(module: &Module, a: &AttrValue, built: &Built, out: &mut FastSet<String>) {
    match a {
        AttrValue::SymbolRef(path, _) => {
            let names: Vec<&str> = path.iter().map(|&p| module.get_ident(p)).collect();
            out.insert(names.join("::"));
        }
        AttrValue::List(items, _) => items.iter().for_each(|i| symbols_in_attr(module, i, built, out)),
        AttrValue::Dict(items, _) => {
            for (_, v) in items {
                if let Some(v) = built.ctx.get_attr(*v) {
                    symbols_in_attr(module, v, built, out);
                }
            }
        }
        _ => {}
    }
}

/// Relocatable byte arena built while snapshotting pointers reachable from a compile-time VM return value.
struct ArenaBuilder {
    bytes: Vec<u8>,
    align: u32,
    relocs: Vec<(u32, u32)>,
    /// `(vm_address, pointee_ty) -> arena_byte_offset`: breaks cycles and preserves pointer identity across DAGs.
    visited: FastMap<(usize, TypeId), u32>,
    /// `(vm_address, byte_len) -> arena_byte_offset`: deduplicates byte buffers (`str`, `Slice(u8)`).
    visited_bytes: FastMap<(usize, usize), u32>,
}

impl ArenaBuilder {
    fn new() -> Self {
        ArenaBuilder {
            bytes: Vec::new(),
            align: 1,
            relocs: Vec::new(),
            visited: FastMap::default(),
            visited_bytes: FastMap::default(),
        }
    }

    fn alloc_aligned(&mut self, size: usize, align: usize) -> Result<u32, String> {
        let align = align.max(1);
        let rem = self.bytes.len() % align;
        let pad = if rem == 0 { 0 } else { align - rem };
        let start = self
            .bytes
            .len()
            .checked_add(pad)
            .ok_or_else(|| "compile-time constant arena size overflow".to_owned())?;
        let end = start
            .checked_add(size)
            .ok_or_else(|| "compile-time constant arena size overflow".to_owned())?;
        if end > MAX_ARENA_BYTES {
            return Err(format!(
                "compile-time pointer snapshot exceeds {MAX_ARENA_BYTES}-byte limit"
            ));
        }
        self.bytes.resize(end, 0);
        self.align = self.align.max(align.min(16) as u32);
        u32::try_from(start).map_err(|_| "compile-time constant arena offset exceeds 32 bits".to_owned())
    }

    fn finish(self) -> Arc<ConstArena> {
        Arc::new(ConstArena {
            bytes: self.bytes.into(),
            align: self.align,
            relocs: self.relocs.into(),
        })
    }
}

struct Reader<'a> {
    s: &'a Session,
    stages: &'a Stages,
    vm: &'a Vm,
    built: &'a Built,
    arena: ArenaBuilder,
    placeholder: Option<Arc<ConstArena>>,
    ir_types: std::cell::RefCell<FastMap<TypeId, IrType>>,
    vm_ir_types: std::cell::RefCell<FastMap<IrType, IrType>>,
}

impl<'a> Reader<'a> {
    fn new(s: &'a Session, stages: &'a Stages, vm: &'a Vm, built: &'a Built) -> Self {
        Reader {
            s,
            stages,
            vm,
            built,
            arena: ArenaBuilder::new(),
            placeholder: None,
            ir_types: std::cell::RefCell::new(FastMap::default()),
            vm_ir_types: std::cell::RefCell::new(FastMap::default()),
        }
    }

    fn placeholder_arena(&mut self) -> Arc<ConstArena> {
        self.placeholder
            .get_or_insert_with(|| {
                Arc::new(ConstArena {
                    bytes: Arc::new([]),
                    align: 1,
                    relocs: Box::new([]),
                })
            })
            .clone()
    }

    fn ir_type(&self, ty: TypeId) -> Result<IrType, String> {
        if let Some(&ir) = self.ir_types.borrow().get(&ty) {
            return Ok(ir);
        }
        let ir = Sizer::eager(self.s, self.stages)
            .ir(ty)
            .map_err(|_| format!("`{}` has no run-time memory layout", crate::types::display::name(self.s, ty)))?;
        self.ir_types.borrow_mut().insert(ty, ir);
        Ok(ir)
    }

    fn ir_layout(&self, ir: IrType) -> Result<(usize, usize), String> {
        let l = layout_of(&self.built.module, &self.built.ctx, ir)
            .ok_or_else(|| "a type with no layout in compile-time VM memory".to_owned())?;
        Ok((l.size as usize, l.align as usize))
    }

    fn read_root(mut self, ty: TypeId, v: &Value) -> Result<CtValue, String> {
        let mut ct = self.read(ty, v)?;
        if !self.arena.bytes.is_empty()
            && let Some(ref placeholder) = self.placeholder
        {
            let final_arena = self.arena.finish();
            bind_arena(&mut ct, placeholder, &final_arena);
        }
        Ok(ct)
    }

    /// Reads VM value `v` of frontend type `ty` into a self-contained [`CtValue`].
    fn read(&mut self, ty: TypeId, v: &Value) -> Result<CtValue, String> {
        let cant = |why: &str| format!("its value is a `{}`, {why}", crate::types::display::name(self.s, ty));
        match (self.s.types.get(ty).clone(), v) {
            (Type::Int { bits, lanes: 1, signed, scalable: false }, Value::Int(i)) => {
                Ok(CtValue::Int(extend(i128::from(*i), u32::from(bits), signed)))
            }
            (Type::Int { bits, lanes: 1, signed, scalable: false }, Value::Wide(w)) => {
                let raw = w.to_i128().ok_or_else(|| cant("wider than 128 bits"))?;
                Ok(CtValue::Int(extend(raw, u32::from(bits), signed)))
            }
            (Type::Int { bits, lanes, signed, scalable: false }, Value::Vector(_) | Value::Simd(_)) if lanes > 1 => {
                let elem_ty = self.s.types.intern(Type::Int { bits, lanes: 1, signed, scalable: false });
                let items = v.lanes().ok_or_else(|| cant("not a vector in the VM"))?;
                let out = items
                    .iter()
                    .map(|lane| self.read(elem_ty, lane))
                    .collect::<Result<Box<[_]>, _>>()?;
                Ok(CtValue::Vector(out))
            }
            (Type::Index { signed }, Value::Int(i)) => {
                Ok(CtValue::Int(extend(i128::from(*i), self.s.rules.pointer_width, signed)))
            }
            (Type::Within { base, .. }, _) => self.read(base, v),
            (Type::Mask { lanes: 1, scalable: false }, Value::Int(i)) => Ok(CtValue::Bool(*i != 0)),
            (Type::Mask { lanes, scalable: false }, Value::Vector(_) | Value::Simd(_)) if lanes > 1 => {
                let elem_ty = self.s.types.intern(Type::Mask { lanes: 1, scalable: false });
                let items = v.lanes().ok_or_else(|| cant("not a vector in the VM"))?;
                let out = items
                    .iter()
                    .map(|lane| self.read(elem_ty, lane))
                    .collect::<Result<Box<[_]>, _>>()?;
                Ok(CtValue::Vector(out))
            }
            (Type::Float { format: FloatFormat::F128, lanes: 1, scalable: false }, Value::BigFloat(_)) => {
                let raw = to_raw(FfiKind::F128, v, &mut Vec::new()).map_err(|e| cant(&e))?;
                let bits = u128::from(raw.lo) | (u128::from(raw.hi) << 64);
                Ok(CtValue::Float128(bits))
            }
            (Type::Float { lanes: 1, scalable: false, .. }, Value::Float(f)) => Ok(CtValue::float(*f)),
            (Type::Float { format, lanes, scalable: false }, Value::Vector(_) | Value::Simd(_)) if lanes > 1 => {
                let elem_ty = self.s.types.intern(Type::Float { format, lanes: 1, scalable: false });
                let items = v.lanes().ok_or_else(|| cant("not a vector in the VM"))?;
                let out = items
                    .iter()
                    .map(|lane| self.read(elem_ty, lane))
                    .collect::<Result<Box<[_]>, _>>()?;
                Ok(CtValue::Vector(out))
            }
            (Type::Unit, _) => Ok(CtValue::Tuple(Box::new([]))),
            (Type::Tuple { elems, .. }, Value::Struct(fields)) if elems.len() == fields.len() => {
                let out = elems
                    .iter()
                    .zip(fields.iter())
                    .map(|(&t, f)| self.read(t, f))
                    .collect::<Result<Box<[_]>, _>>()?;
                Ok(CtValue::Tuple(out))
            }
            (Type::Array { elem, .. }, Value::Struct(items)) => {
                if is_byte(self.s, elem) {
                    let bytes: Vec<u8> = items
                        .iter()
                        .map(|i| match i {
                            Value::Int(b) => Ok(*b as u8),
                            _ => Err(cant("whose bytes don't read")),
                        })
                        .collect::<Result<_, _>>()?;
                    return Ok(CtValue::Bytes(bytes.into()));
                }
                let out = items
                    .iter()
                    .map(|i| self.read(elem, i))
                    .collect::<Result<Box<[_]>, _>>()?;
                Ok(CtValue::Array(out))
            }
            (Type::Ptr { pointee }, Value::Int(addr)) => {
                let addr = *addr as u64 as usize;
                if addr == 0 {
                    return Ok(CtValue::Ptr(CtPtr::Null));
                }
                let offset = self.snapshot_pointee(addr, pointee)?;
                Ok(CtValue::Ptr(CtPtr::Arena {
                    arena: self.placeholder_arena(),
                    offset,
                }))
            }
            (Type::Nominal { entity, args }, _) => {
                // a `str` is its UTF-8 bytes
                if Some(ty) == default_string(self.s) {
                    let (ptr, len) = pointer_and_length(v).ok_or_else(|| cant("not a pointer and a length"))?;
                    let bytes = self.read_bytes_checked(ptr, len)?;
                    return Ok(CtValue::Bytes(bytes.into()));
                }
                if Some(entity) == self.s.well_known.slice {
                    let elem = match args.first() {
                        Some(CtValue::Type(t)) => *t,
                        _ => return Err(cant("of no element type")),
                    };
                    let (ptr, len) = pointer_and_length(v).ok_or_else(|| cant("not a pointer and a length"))?;
                    return self.read_slice(elem, ptr, len);
                }
                match (self.s.entities.get(entity).kind, self.s.entities.header(entity)) {
                    (EntityKind::Struct, Some(Header::Record(h))) => {
                        let fields: smallvec::SmallVec<[_; 4]> =
                            h.fields.iter().filter(|f| !f.compile_time).collect();
                        if h.repr.contains(&self.s.common.transparent) {
                            let [only] = fields.as_slice() else {
                                return Err(cant("transparent with other than one field"));
                            };
                            let fty = crate::types::subst::subst(self.s, only.ty, entity, &args);
                            return Ok(CtValue::Record(Box::new([(only.name, self.read(fty, v)?)])));
                        }
                        let Value::Struct(values) = v else {
                            return Err(cant("not a struct in the VM"));
                        };
                        let mut out = Vec::with_capacity(fields.len());
                        for (f, fv) in fields.iter().zip(values.iter()) {
                            let fty = crate::types::subst::subst(self.s, f.ty, entity, &args);
                            out.push((f.name, self.read(fty, fv)?));
                        }
                        Ok(CtValue::Record(out.into()))
                    }
                    (EntityKind::Enum, Some(Header::Enum(h))) => {
                        let el = Sizer::eager(self.s, self.stages)
                            .enum_layout(entity, &args)
                            .map_err(|_| cant("whose enum layout isn't ready"))?;
                        match el {
                            crate::types::layout::EnumLayout::Empty { .. } => {
                                Ok(CtValue::Variant { ty: entity, index: 0 })
                            }
                            crate::types::layout::EnumLayout::SingleVariant { variant, payload_tys, .. } => {
                                let ct_payload = self.read_enum_payload(&payload_tys, v, &cant)?;
                                Ok(CtValue::VariantOf { ty: entity, index: variant, payload: ct_payload })
                            }
                            crate::types::layout::EnumLayout::UnitTag { .. } => {
                                let Value::Int(tag) = v else {
                                    return Err(cant("not a tag in the VM"));
                                };
                                let index = find_variant_by_tag(h, i128::from(*tag))
                                    .ok_or_else(|| cant("a tag no variant has"))?;
                                Ok(CtValue::Variant { ty: entity, index })
                            }
                            crate::types::layout::EnumLayout::Niche { data_variant, payload_tys, niche, unit_niches, .. } => {
                                let leaf_bits = vm_extract_niche_bits(v, &niche)
                                    .ok_or_else(|| cant("malformed niched enum in the VM"))?;
                                if let Some(&(vi, _)) = unit_niches.iter().find(|&&(_, nv)| nv == leaf_bits) {
                                    return Ok(CtValue::Variant { ty: entity, index: vi });
                                }
                                let ct_payload = self.read_enum_payload(&payload_tys, v, &cant)?;
                                Ok(CtValue::VariantOf { ty: entity, index: data_variant, payload: ct_payload })
                            }
                            crate::types::layout::EnumLayout::SingleDataTagged { data_variant, payload_tys, .. } => {
                                let Value::Struct(parts) = v else {
                                    return Err(cant("not an enum struct in the VM"));
                                };
                                let Some(Value::Int(tag)) = parts.first() else {
                                    return Err(cant("malformed payload enum in the VM"));
                                };
                                let index = find_variant_by_tag(h, i128::from(*tag))
                                    .ok_or_else(|| cant("a tag no variant has"))?;
                                if index != data_variant {
                                    return Ok(CtValue::Variant { ty: entity, index });
                                }
                                let mut ct_payload = Vec::with_capacity(payload_tys.len());
                                for (&pt, pv) in payload_tys.iter().zip(parts.iter().skip(1)) {
                                    ct_payload.push(self.read(pt, pv)?);
                                }
                                Ok(CtValue::VariantOf { ty: entity, index, payload: ct_payload.into() })
                            }
                            crate::types::layout::EnumLayout::Tagged { storage_ir, .. } => {
                                let Value::Struct(parts) = v else {
                                    return Err(cant("not an enum struct in the VM"));
                                };
                                let [Value::Int(tag), storage_val] = parts.as_slice() else {
                                    return Err(cant("malformed payload enum in the VM"));
                                };
                                let index = find_variant_by_tag(h, i128::from(*tag))
                                    .ok_or_else(|| cant("a tag no variant has"))?;
                                let var = &h.variants[index as usize];
                                if var.payload.is_empty() {
                                    return Ok(CtValue::Variant { ty: entity, index });
                                }
                                let payload_tys: smallvec::SmallVec<[TypeId; 3]> = var
                                    .payload
                                    .iter()
                                    .map(|&p| crate::types::subst::subst(self.s, p, entity, &args))
                                    .collect();
                                let unpacked = self.unpack_enum_payload(storage_ir, storage_val, &payload_tys)?;
                                let mut ct_payload = Vec::with_capacity(payload_tys.len());
                                for (&pt, pv) in payload_tys.iter().zip(unpacked.iter()) {
                                    ct_payload.push(self.read(pt, pv)?);
                                }
                                Ok(CtValue::VariantOf { ty: entity, index, payload: ct_payload.into() })
                            }
                            crate::types::layout::EnumLayout::TaggedFlat { ir, tag_ir, variants, .. } => {
                                let (tag, raw_buf) = self.load_flat_enum_tag(ir, tag_ir, v)?;
                                let index = find_variant_by_tag(h, i128::from(tag))
                                    .ok_or_else(|| cant("a tag no variant has"))?;
                                let Some(fv) = variants.get(index as usize).and_then(|x| x.as_ref()) else {
                                    return Ok(CtValue::Variant { ty: entity, index });
                                };
                                let loaded = unsafe {
                                    self.vm_load(raw_buf.as_ptr() as usize, fv.struct_ir)?
                                };
                                let Value::Struct(phys_fields) = loaded else {
                                    return Err(cant("malformed flattened enum in the VM"));
                                };
                                let mut logical: Vec<Option<&Value>> = vec![None; fv.payload_tys.len()];
                                for (pos, &fi) in fv.field_order.iter().enumerate() {
                                    logical[fi] = phys_fields.get(1 + pos);
                                }
                                let mut ct_payload = Vec::with_capacity(fv.payload_tys.len());
                                for (&pt, pv) in fv.payload_tys.iter().zip(logical.into_iter()) {
                                    let pv = pv.ok_or_else(|| cant("missing flattened enum field"))?;
                                    ct_payload.push(self.read(pt, pv)?);
                                }
                                Ok(CtValue::VariantOf { ty: entity, index, payload: ct_payload.into() })
                            }
                        }
                    }
                    _ => Err(cant("which can't come back from compile time yet")),
                }
            }
            _ => Err(cant("which can't come back from compile time yet")),
        }
    }

    /// Reads `len` raw bytes from VM memory after verifying `[ptr, ptr + len)` is live VM memory.
    fn read_bytes_checked(&self, ptr: i64, len: i64) -> Result<Vec<u8>, String> {
        if len < 0 {
            return Err(format!("compile-time slice has negative length {len}"));
        }
        let len = len as usize;
        if len == 0 {
            return Ok(Vec::new());
        }
        let addr = ptr as u64 as usize;
        self.vm.validate_read(addr, len)?;
        // SAFETY: `vm.validate_read` verified `[addr, addr + len)` is inside a live VM allocation or runtime global.
        Ok(unsafe { std::slice::from_raw_parts(addr as *const u8, len) }.to_vec())
    }

    /// Reads any `Slice(elem)` from VM memory after strictly validating the entire backing range.
    fn read_slice(&mut self, elem: TypeId, ptr: i64, len: i64) -> Result<CtValue, String> {
        if len < 0 {
            return Err(format!("compile-time slice has negative length {len}"));
        }
        let len_usize = len as usize;
        if is_byte(self.s, elem) {
            return Ok(CtValue::Bytes(self.read_bytes_checked(ptr, len)?.into()));
        }
        if len_usize == 0 {
            return Ok(CtValue::Array(Box::new([])));
        }
        let elem_ir = self.ir_type(elem)?;
        let (elem_size, _) = self.ir_layout(elem_ir)?;
        let total_bytes = len_usize
            .checked_mul(elem_size)
            .ok_or_else(|| "compile-time slice byte size overflow".to_owned())?;
        if total_bytes > MAX_ARENA_BYTES {
            return Err(format!(
                "compile-time slice of {total_bytes} bytes exceeds {MAX_ARENA_BYTES}-byte limit"
            ));
        }
        let base = ptr as u64 as usize;
        self.vm.validate_read(base, total_bytes)?;
        let mut out = Vec::with_capacity(len_usize);
        for i in 0..len_usize {
            let elem_addr = base + i * elem_size;
            // SAFETY: `vm.validate_read(base, total_bytes)` verified every element lies inside live VM memory.
            let vm_val = unsafe { self.vm_load(elem_addr, elem_ir)? };
            out.push(self.read(elem, &vm_val)?);
        }
        Ok(CtValue::Array(out.into()))
    }

    /// Unpacks an enum's raw `storage_val` into typed payload VM `Value`(s) by round-tripping through a local byte buffer.
    fn unpack_enum_payload(
        &self,
        storage_ir: IrType,
        storage_val: &Value,
        payload_tys: &[TypeId],
    ) -> Result<Vec<Value>, String> {
        let (storage_size, _) = self.ir_layout(storage_ir)?;
        let payload_ir = match payload_tys {
            [one] => self.ir_type(*one)?,
            many => {
                let tuple = self.s.types.intern(Type::Tuple {
                    elems: many.iter().copied().collect(),
                    names: Box::new([]),
                });
                self.ir_type(tuple)?
            }
        };
        let (payload_size, _) = self.ir_layout(payload_ir)?;
        let buf_len = storage_size.max(payload_size).max(1);
        let mut buf = vec![0u8; buf_len];
        // SAFETY: `buf` is a valid local writable/readable buffer of `buf_len >= max(storage_size, payload_size)` bytes.
        unsafe {
            self.vm_store(buf.as_mut_ptr() as usize, storage_ir, storage_val)?;
            let loaded = self.vm_load(buf.as_ptr() as usize, payload_ir)?;
            if payload_tys.len() == 1 {
                Ok(vec![loaded])
            } else if let Value::Struct(fields) = loaded {
                Ok((*fields).clone())
            } else {
                Err("malformed multi-value enum payload".into())
            }
        }
    }

    /// Validates `vm_addr` as live VM memory for `pointee`, reserves aligned space in `self.arena`,
    /// records `(vm_addr, pointee)` in `visited` before recursing (to handle cycles and shared DAGs),
    /// and writes the serialized representation (with relocations for nested pointers/slices/strings).
    fn snapshot_pointee(&mut self, vm_addr: usize, pointee: TypeId) -> Result<u32, String> {
        if let Some(&off) = self.arena.visited.get(&(vm_addr, pointee)) {
            return Ok(off);
        }
        let ir = self.ir_type(pointee)?;
        let (size, align) = self.ir_layout(ir)?;
        self.vm.validate_read(vm_addr, size)?;
        let off = self.arena.alloc_aligned(size, align)?;
        // Register BEFORE recursing so self-cycles and mutual cycles terminate immediately!
        self.arena.visited.insert((vm_addr, pointee), off);
        if size == 0 {
            return Ok(off);
        }
        // SAFETY: `vm.validate_read(vm_addr, size)` verified `[vm_addr, vm_addr + size)` is live VM memory.
        let val = unsafe { self.vm_load(vm_addr, ir)? };
        self.write_value_into_arena(off as usize, pointee, ir, &val)?;
        Ok(off)
    }

    /// Copies a validated raw byte buffer from VM memory into `self.arena`, deduplicating by `(vm_addr, len)`.
    fn snapshot_raw_bytes(&mut self, vm_addr: usize, len: usize) -> Result<u32, String> {
        if let Some(&off) = self.arena.visited_bytes.get(&(vm_addr, len)) {
            return Ok(off);
        }
        self.vm.validate_read(vm_addr, len)?;
        let off = self.arena.alloc_aligned(len, 1)?;
        // SAFETY: `vm.validate_read(vm_addr, len)` verified `[vm_addr, vm_addr + len)` is live VM memory.
        let src = unsafe { std::slice::from_raw_parts(vm_addr as *const u8, len) };
        self.arena.bytes[off as usize..off as usize + len].copy_from_slice(src);
        self.arena.visited_bytes.insert((vm_addr, len), off);
        Ok(off)
    }

    /// Writes VM value `v` of type `ty` (IR type `ir`) into `self.arena.bytes[at..]`,
    /// recursively snapshotting any nested pointers, strings, or slices and recording relocations.
    fn write_value_into_arena(&mut self, at: usize, ty: TypeId, ir: IrType, v: &Value) -> Result<(), String> {
        let (size, _) = self.ir_layout(ir)?;
        if size == 0 {
            return Ok(());
        }
        match self.s.types.get(ty).clone() {
            Type::Int { .. } | Type::Index { .. } | Type::Within { .. } | Type::Mask { .. } | Type::Float { .. } => {
                self.write_raw_ir(at, ir, size, v)
            }
            Type::Unit | Type::Never => Ok(()),
            Type::Ptr { pointee } => {
                let addr = v.int()? as u64 as usize;
                if addr != 0 {
                    let target_off = self.snapshot_pointee(addr, pointee)?;
                    self.arena.relocs.push((at as u32, target_off));
                }
                Ok(())
            }
            Type::Tuple { elems, .. } => {
                let Value::Struct(fields) = v else {
                    return Err("expected tuple struct value in VM".into());
                };
                let offsets = field_offsets(&self.built.module, &self.built.ctx, ir)
                    .ok_or_else(|| "tuple IR has no field offsets".to_owned())?;
                for ((&ety, fv), &off) in elems.iter().zip(fields.iter()).zip(offsets.iter()) {
                    let eir = self.ir_type(ety)?;
                    self.write_value_into_arena(at + off as usize, ety, eir, fv)?;
                }
                Ok(())
            }
            Type::Array { elem, .. } => {
                let Value::Struct(items) = v else {
                    return Err("expected array value in VM".into());
                };
                let eir = self.ir_type(elem)?;
                let (esize, _) = self.ir_layout(eir)?;
                for (i, item) in items.iter().enumerate() {
                    self.write_value_into_arena(at + i * esize, elem, eir, item)?;
                }
                Ok(())
            }
            Type::Nominal { entity, args } => {
                if Some(ty) == default_string(self.s) {
                    let (ptr, len) = pointer_and_length(v).ok_or_else(|| "expected str value in VM".to_owned())?;
                    if len < 0 {
                        return Err(format!("compile-time string has negative length {len}"));
                    }
                    let u8_ty = self.s.types.intern(Type::Int { bits: 8, lanes: 1, signed: false, scalable: false });
                    return self.write_slice_into_arena(at, ir, u8_ty, ptr as u64 as usize, len as usize);
                }
                if Some(entity) == self.s.well_known.slice {
                    let elem = match args.first() {
                        Some(CtValue::Type(t)) => *t,
                        _ => return Err("slice with no element type".into()),
                    };
                    let (ptr, len) = pointer_and_length(v).ok_or_else(|| "expected slice value in VM".to_owned())?;
                    if len < 0 {
                        return Err(format!("compile-time slice has negative length {len}"));
                    }
                    return self.write_slice_into_arena(at, ir, elem, ptr as u64 as usize, len as usize);
                }
                match (self.s.entities.get(entity).kind, self.s.entities.header(entity)) {
                    (EntityKind::Struct, Some(Header::Record(h))) => {
                        let fields: smallvec::SmallVec<[_; 4]> =
                            h.fields.iter().filter(|f| !f.compile_time).collect();
                        if h.repr.contains(&self.s.common.transparent) {
                            let [only] = fields.as_slice() else {
                                return Err("transparent struct with other than one field".into());
                            };
                            let fty = crate::types::subst::subst(self.s, only.ty, entity, &args);
                            return self.write_value_into_arena(at, fty, ir, v);
                        }
                        if h.repr.contains(&self.s.common.packed) {
                            return self.write_raw_ir(at, ir, size, v);
                        }
                        let Value::Struct(values) = v else {
                            return Err("expected struct value in VM".into());
                        };
                        let offsets = field_offsets(&self.built.module, &self.built.ctx, ir)
                            .ok_or_else(|| "struct IR has no field offsets".to_owned())?;
                        for ((f, fv), &off) in fields.iter().zip(values.iter()).zip(offsets.iter()) {
                            let fty = crate::types::subst::subst(self.s, f.ty, entity, &args);
                            let fir = self.ir_type(fty)?;
                            self.write_value_into_arena(at + off as usize, fty, fir, fv)?;
                        }
                        Ok(())
                    }
                    (EntityKind::Enum, Some(Header::Enum(h))) => {
                        let el = Sizer::eager(self.s, self.stages)
                            .enum_layout(entity, &args)
                            .map_err(|_| "enum layout not ready".to_owned())?;
                        match el {
                            crate::types::layout::EnumLayout::Empty { .. } => Ok(()),
                            crate::types::layout::EnumLayout::UnitTag { .. } => self.write_raw_ir(at, ir, size, v),
                            crate::types::layout::EnumLayout::SingleVariant { payload_tys, .. } => {
                                self.write_enum_payload_into_arena(at, &payload_tys, ir, v)
                            }
                            crate::types::layout::EnumLayout::Niche { payload_ir, payload_tys, niche, unit_niches, .. } => {
                                let leaf_bits = vm_extract_niche_bits(v, &niche)
                                    .ok_or_else(|| "malformed niched enum in VM".to_owned())?;
                                if unit_niches.iter().any(|&(_, nv)| nv == leaf_bits) {
                                    return self.write_raw_ir(at, ir, size, v);
                                }
                                self.write_enum_payload_into_arena(at, &payload_tys, payload_ir, v)
                            }
                            crate::types::layout::EnumLayout::SingleDataTagged { tag_ir, data_variant, payload_tys, .. } => {
                                let Value::Struct(parts) = v else {
                                    return Err("expected payload enum struct value in VM".into());
                                };
                                let Some(tag_val @ Value::Int(tag)) = parts.first() else {
                                    return Err("malformed payload enum in VM".into());
                                };
                                let offsets = field_offsets(&self.built.module, &self.built.ctx, ir)
                                    .ok_or_else(|| "enum IR has no field offsets".to_owned())?;
                                let (tag_size, _) = self.ir_layout(tag_ir)?;
                                self.write_raw_ir(at + offsets[0] as usize, tag_ir, tag_size, tag_val)?;
                                let index = find_variant_by_tag(h, i128::from(*tag))
                                    .ok_or_else(|| "enum tag matches no variant".to_owned())?;
                                if index == data_variant {
                                    for (fi, (&pt, pv)) in payload_tys.iter().zip(parts.iter().skip(1)).enumerate() {
                                        let pir = self.ir_type(pt)?;
                                        self.write_value_into_arena(at + offsets[1 + fi] as usize, pt, pir, pv)?;
                                    }
                                }
                                Ok(())
                            }
                            crate::types::layout::EnumLayout::Tagged { tag_ir, storage_ir, .. } => {
                                let Value::Struct(parts) = v else {
                                    return Err("expected payload enum struct value in VM".into());
                                };
                                let [tag_val @ Value::Int(tag), storage_val] = parts.as_slice() else {
                                    return Err("malformed payload enum in VM".into());
                                };
                                let offsets = field_offsets(&self.built.module, &self.built.ctx, ir)
                                    .ok_or_else(|| "enum IR has no field offsets".to_owned())?;
                                let (tag_size, _) = self.ir_layout(tag_ir)?;
                                self.write_raw_ir(at + offsets[0] as usize, tag_ir, tag_size, tag_val)?;
                                let index = find_variant_by_tag(h, i128::from(*tag))
                                    .ok_or_else(|| "enum tag matches no variant".to_owned())?;
                                let var = &h.variants[index as usize];
                                if !var.payload.is_empty() {
                                    let payload_tys: smallvec::SmallVec<[TypeId; 3]> = var
                                        .payload
                                        .iter()
                                        .map(|&p| crate::types::subst::subst(self.s, p, entity, &args))
                                        .collect();
                                    let unpacked = self.unpack_enum_payload(storage_ir, storage_val, &payload_tys)?;
                                    let payload_at = at + offsets[1] as usize;
                                    if payload_tys.len() == 1 {
                                        let pty = payload_tys[0];
                                        let pir = self.ir_type(pty)?;
                                        self.write_value_into_arena(payload_at, pty, pir, &unpacked[0])?;
                                    } else {
                                        let tuple_ty = self.s.types.intern(Type::Tuple {
                                            elems: payload_tys.iter().copied().collect(),
                                            names: Box::new([]),
                                        });
                                        let tuple_ir = self.ir_type(tuple_ty)?;
                                        let tuple_val = Value::Struct(Arc::new(unpacked));
                                        self.write_value_into_arena(payload_at, tuple_ty, tuple_ir, &tuple_val)?;
                                    }
                                }
                                Ok(())
                            }
                            crate::types::layout::EnumLayout::TaggedFlat { tag_ir, variants, .. } => {
                                let (tag, raw_buf) = self.load_flat_enum_tag(ir, tag_ir, v)?;
                                let (tag_size, _) = self.ir_layout(tag_ir)?;
                                self.write_raw_ir(at, tag_ir, tag_size, &Value::Int(tag))?;
                                let index = find_variant_by_tag(h, i128::from(tag))
                                    .ok_or_else(|| "enum tag matches no variant".to_owned())?;
                                if let Some(fv) = variants.get(index as usize).and_then(|x| x.as_ref()) {
                                    let v_offsets = field_offsets(&self.built.module, &self.built.ctx, fv.struct_ir)
                                        .ok_or_else(|| "flattened variant IR has no offsets".to_owned())?;
                                    let loaded = unsafe {
                                        self.vm_load(raw_buf.as_ptr() as usize, fv.struct_ir)?
                                    };
                                    let Value::Struct(phys_fields) = loaded else {
                                        return Err("malformed flattened enum in VM".into());
                                    };
                                    for (pos, &fi) in fv.field_order.iter().enumerate() {
                                        let pt = fv.payload_tys[fi];
                                        let pir = self.ir_type(pt)?;
                                        let pv = phys_fields.get(1 + pos).ok_or("missing flattened enum field")?;
                                        self.write_value_into_arena(at + v_offsets[1 + pos] as usize, pt, pir, pv)?;
                                    }
                                }
                                Ok(())
                            }
                        }
                    }
                    _ => Err(format!(
                        "`{}` cannot be snapshotted into compile-time constant memory",
                        crate::types::display::name(self.s, ty)
                    )),
                }
            }
            _ => Err(format!(
                "`{}` cannot be snapshotted into compile-time constant memory",
                crate::types::display::name(self.s, ty)
            )),
        }
    }

    /// Writes a `Slice(elem)` (or `str`, whose single field is `Slice(u8)`) into `self.arena.bytes[at..]`.
    fn write_slice_into_arena(
        &mut self,
        at: usize,
        ir: IrType,
        elem: TypeId,
        vm_ptr: usize,
        len: usize,
    ) -> Result<(), String> {
        // Unwrap single-field wrapper (`str` -> `Slice(u8)`) if needed.
        let slice_ir = match self.built.ctx.get_type(ir) {
            Some(Ir::Struct { fields, .. }) if fields.len() == 1 => fields[0].ty,
            _ => ir,
        };
        if matches!(self.built.ctx.get_type(slice_ir), Some(Ir::Memref { .. })) {
            let word = (self.s.rules.pointer_width / 8) as usize;
            let idx_ir = self.built.ctx.intern_type(Ir::Index);
            let (idx_size, _) = self.ir_layout(idx_ir)?;
            if len > 0 {
                let target_off = if is_byte(self.s, elem) {
                    self.snapshot_raw_bytes(vm_ptr, len)?
                } else {
                    let eir = self.ir_type(elem)?;
                    let (esize, ealign) = self.ir_layout(eir)?;
                    let total = len
                        .checked_mul(esize)
                        .ok_or_else(|| "compile-time slice byte size overflow".to_owned())?;
                    self.vm.validate_read(vm_ptr, total)?;
                    let base_off = self.arena.alloc_aligned(total, ealign)?;
                    for i in 0..len {
                        // SAFETY: `vm.validate_read(vm_ptr, total)` verified every element lies inside live VM memory.
                        let elem_val = unsafe {
                            self.vm_load(vm_ptr + i * esize, eir)?
                        };
                        self.write_value_into_arena(base_off as usize + i * esize, elem, eir, &elem_val)?;
                    }
                    base_off
                };
                // 1D memref descriptor: [alloc, aligned, offset, size0, stride0]
                self.arena.relocs.push((at as u32, target_off));
                self.arena.relocs.push(((at + word) as u32, target_off));
            } else {
                // Non-null dangling pointer for empty slice (matches `Ptr.dangling()` = 8)
                self.write_raw_ir(at, idx_ir, idx_size, &Value::Int(8))?;
                self.write_raw_ir(at + word, idx_ir, idx_size, &Value::Int(8))?;
            }
            self.write_raw_ir(at + 2 * word, idx_ir, idx_size, &Value::Int(0))?;
            self.write_raw_ir(at + 3 * word, idx_ir, idx_size, &Value::Int(len as i64))?;
            return self.write_raw_ir(at + 4 * word, idx_ir, idx_size, &Value::Int(1));
        }
        let offsets = field_offsets(&self.built.module, &self.built.ctx, slice_ir)
            .ok_or_else(|| "slice IR has no field offsets".to_owned())?;
        let slice_entity = self.s.well_known.slice.ok_or("no `Slice` binding")?;
        let Some(Header::Record(h)) = self.s.entities.header(slice_entity) else {
            return Err("`Slice` has no record header".into());
        };
        let mut ptr_off = None;
        let mut len_off = None;
        let c = &self.s.common;
        for (f, &off) in h.fields.iter().filter(|f| !f.compile_time).zip(offsets.iter()) {
            if f.name == c.ptr {
                ptr_off = Some(off as usize);
            } else if f.name == c.len_field {
                len_off = Some(off as usize);
            }
        }
        let (ptr_off, len_off) = (
            ptr_off.ok_or("`Slice` missing `ptr` field")?,
            len_off.ok_or("`Slice` missing `len` field")?,
        );
        if len > 0 {
            let target_off = if is_byte(self.s, elem) {
                self.snapshot_raw_bytes(vm_ptr, len)?
            } else {
                let eir = self.ir_type(elem)?;
                let (esize, ealign) = self.ir_layout(eir)?;
                let total = len
                    .checked_mul(esize)
                    .ok_or_else(|| "compile-time slice byte size overflow".to_owned())?;
                self.vm.validate_read(vm_ptr, total)?;
                let base_off = self.arena.alloc_aligned(total, ealign)?;
                for i in 0..len {
                    // SAFETY: `vm.validate_read(vm_ptr, total)` verified every element lies inside live VM memory.
                    let elem_val = unsafe {
                        memory::load(&self.built.module, &self.built.ctx, vm_ptr + i * esize, eir)?
                    };
                    self.write_value_into_arena(base_off as usize + i * esize, elem, eir, &elem_val)?;
                }
                base_off
            };
            self.arena.relocs.push(((at + ptr_off) as u32, target_off));
        }
        let idx_ir = self.built.ctx.intern_type(Ir::Index);
        let (idx_size, _) = self.ir_layout(idx_ir)?;
        self.write_raw_ir(at + len_off, idx_ir, idx_size, &Value::Int(len as i64))
    }

    /// Serializes a non-pointer IR value into `self.arena.bytes[at..at + size]` via DIL's `memory::store`.
    fn write_raw_ir(&mut self, at: usize, ir: IrType, size: usize, v: &Value) -> Result<(), String> {
        let mut buf = vec![0u8; size];
        // SAFETY: `buf` is a local writable buffer of exact `size` bytes.
        unsafe {
            memory::store(&self.built.module, &self.built.ctx, buf.as_mut_ptr() as usize, ir, v)?;
        }
        self.arena.bytes[at..at + size].copy_from_slice(&buf);
        Ok(())
    }

    fn read_enum_payload(
        &mut self,
        payload_tys: &[TypeId],
        v: &Value,
        cant: &impl Fn(&str) -> String,
    ) -> Result<Box<[CtValue]>, String> {
        if payload_tys.len() == 1 {
            Ok(Box::new([self.read(payload_tys[0], v)?]))
        } else {
            let Value::Struct(fields) = v else {
                return Err(cant("malformed multi-value enum payload in the VM"));
            };
            let mut out = Vec::with_capacity(payload_tys.len());
            for (&pt, pv) in payload_tys.iter().zip(fields.iter()) {
                out.push(self.read(pt, pv)?);
            }
            Ok(out.into())
        }
    }

    fn write_enum_payload_into_arena(
        &mut self,
        at: usize,
        payload_tys: &[TypeId],
        payload_ir: IrType,
        v: &Value,
    ) -> Result<(), String> {
        if payload_tys.len() == 1 {
            self.write_value_into_arena(at, payload_tys[0], payload_ir, v)
        } else {
            let tuple_ty = self.s.types.intern(Type::Tuple {
                elems: payload_tys.iter().copied().collect(),
                names: Box::new([]),
            });
            self.write_value_into_arena(at, tuple_ty, payload_ir, v)
        }
    }

    fn load_flat_enum_tag(&self, ir: IrType, tag_ir: IrType, v: &Value) -> Result<(i64, Vec<u8>), String> {
        let (size, _) = self.ir_layout(ir)?;
        let mut buf = vec![0u8; size.max(1)];
        // SAFETY: `buf` is a local writable buffer of at least `size` bytes.
        let tag_val = unsafe {
            self.vm_store(buf.as_mut_ptr() as usize, ir, v)?;
            self.vm_load(buf.as_ptr() as usize, tag_ir)?
        };
        let Value::Int(tag) = tag_val else {
            return Err("malformed flattened enum tag in VM".into());
        };
        Ok((tag, buf))
    }

    /// Lowers any `Ir::Memref` inside `ir` to its runtime descriptor struct so `memory::load`/`store` can read/write it.
    fn vm_ir_type(&self, ir: IrType) -> IrType {
        if let Some(&cached) = self.vm_ir_types.borrow().get(&ir) {
            return cached;
        }
        use dark_lang_dil::parser::ir::types::{Dim, Field, StructLayout};
        let ctx = &self.built.ctx;
        let module = &self.built.module;
        let Some(ty) = ctx.get_type(ir).cloned() else {
            return ir;
        };
        let out = match ty {
            Ir::Memref { dims, .. } => {
                let ptr = ctx.intern_type(Ir::Ptr);
                let index = ctx.intern_type(Ir::Index);
                let field = |name: &str, ty| Field { name: module.intern_string(name), ty };
                let mut fields = smallvec::smallvec![field("alloc", ptr), field("aligned", ptr), field("offset", index)];
                if !dims.is_empty() {
                    let array = ctx.intern_type(Ir::Array { elem: index, len: Dim::Fixed(dims.len() as u64) });
                    fields.push(field("sizes", array));
                    fields.push(field("strides", array));
                }
                ctx.intern_type(Ir::Struct { fields, layout: StructLayout::empty() })
            }
            Ir::Struct { fields, layout } => {
                let mut changed = false;
                let mut next = smallvec::SmallVec::with_capacity(fields.len());
                for f in fields {
                    let ft = self.vm_ir_type(f.ty);
                    changed |= ft != f.ty;
                    next.push(Field { name: f.name, ty: ft });
                }
                if changed { ctx.intern_type(Ir::Struct { fields: next, layout }) } else { ir }
            }
            Ir::Array { elem, len } => {
                let ne = self.vm_ir_type(elem);
                if ne != elem { ctx.intern_type(Ir::Array { elem: ne, len }) } else { ir }
            }
            _ => ir,
        };
        self.vm_ir_types.borrow_mut().insert(ir, out);
        out
    }

    unsafe fn vm_load(&self, addr: usize, ir: IrType) -> Result<Value, String> {
        let lowered = self.vm_ir_type(ir);
        unsafe { memory::load(&self.built.module, &self.built.ctx, addr, lowered) }
    }

    unsafe fn vm_store(&self, addr: usize, ir: IrType, v: &Value) -> Result<(), String> {
        let lowered = self.vm_ir_type(ir);
        unsafe { memory::store(&self.built.module, &self.built.ctx, addr, lowered, v) }
    }
}

/// Extracts the unsigned bit pattern at `niche.path` from a VM [`Value`].
fn vm_extract_niche_bits(mut v: &Value, niche: &crate::types::layout::Niche) -> Option<u128> {
    for step in &niche.path {
        match step {
            crate::types::layout::NicheStep::Field { index, .. } => {
                let Value::Struct(fields) = v else { return None };
                v = fields.get(*index)?;
            }
            crate::types::layout::NicheStep::ArrayElem0 => {
                let Value::Struct(items) = v else { return None };
                v = items.first()?;
            }
            crate::types::layout::NicheStep::FlatTag { .. } => {
                // `TaggedFlat` storage is either a scalar integer (offset 0 = low bits) or a byte array `Value::Struct`.
                match v {
                    Value::Int(_) => {}
                    Value::Struct(items) => {
                        v = items.first()?;
                    }
                    _ => return None,
                }
            }
        }
    }
    let mask = if niche.storage_bits >= 128 {
        u128::MAX
    } else {
        (1u128 << niche.storage_bits) - 1
    };
    if niche.is_memref {
        let (aligned, _) = pointer_and_length(v)?;
        return Some((aligned as u64 as u128) & mask);
    }
    let Value::Int(bits) = v else { return None };
    Some((*bits as u64 as u128) & mask)
}

/// Replaces every placeholder `Arc<ConstArena>` inside `v` with the finalized `arena`.
fn bind_arena(v: &mut CtValue, placeholder: &Arc<ConstArena>, arena: &Arc<ConstArena>) {
    match v {
        CtValue::Ptr(CtPtr::Arena { arena: slot, .. }) if Arc::ptr_eq(slot, placeholder) => {
            *slot = arena.clone();
        }
        CtValue::Record(fields) => {
            for (_, fv) in fields.iter_mut() {
                bind_arena(fv, placeholder, arena);
            }
        }
        CtValue::Tuple(elems) | CtValue::Array(elems) | CtValue::Vector(elems) => {
            for e in elems.iter_mut() {
                bind_arena(e, placeholder, arena);
            }
        }
        CtValue::VariantOf { payload, .. } => {
            for p in payload.iter_mut() {
                bind_arena(p, placeholder, arena);
            }
        }
        _ => {}
    }
}

fn find_variant_by_tag(h: &crate::types::header::EnumHeader, tag: i128) -> Option<u32> {
    let mut next = 0i128;
    for (index, var) in h.variants.iter().enumerate() {
        let value = var.value.unwrap_or(next);
        if value == tag {
            return Some(index as u32);
        }
        next = value + 1;
    }
    None
}

/// `i` as a value of `bits` bits: sign-extended for a signed type, the bits alone for an unsigned one.
fn extend(i: i128, bits: u32, signed: bool) -> i128 {
    if bits >= 128 {
        return i;
    }
    let mask = (1i128 << bits) - 1;
    let low = i & mask;
    if signed && bits > 0 && low >> (bits - 1) & 1 == 1 { low - (1i128 << bits) } else { low }
}

/// Whether `ty` is a byte (`u8`, `i8`).
fn is_byte(s: &Session, ty: TypeId) -> bool {
    matches!(s.types.get(ty), Type::Int { bits: 8, lanes: 1, scalable: false, .. })
}

/// The default string type (`str`).
fn default_string(s: &Session) -> Option<TypeId> {
    match s.entities.header(s.well_known.default_string?)? {
        Header::Constant(CtValue::Type(t)) => Some(*t),
        _ => None,
    }
}

/// A slice's pointer and length (a `str` is one field holding one): the first pair of integers the value holds.
fn pointer_and_length(v: &Value) -> Option<(i64, i64)> {
    match v {
        Value::Struct(fields) => match fields.as_slice() {
            [Value::Int(p), Value::Int(n)] => Some((*p, *n)),
            // 1D memref descriptor: [alloc, aligned, offset, sizes: [size0], strides: [stride0]]
            [Value::Int(_), Value::Int(aligned), Value::Int(_), Value::Struct(sizes), Value::Struct(_)] => {
                match sizes.as_slice() {
                    [Value::Int(n)] => Some((*aligned, *n)),
                    _ => None,
                }
            }
            [inner] => pointer_and_length(inner),
            _ => None,
        },
        _ => None,
    }
}
