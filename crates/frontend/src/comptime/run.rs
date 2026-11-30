//! Running a computed argument at compile time (frontend-syntax.md section 3): `findLib("ssl")` in `@library(...)` is lowered
//! with what it calls, run on the session's VM, and its value read back by its type into a compile-time value (`CtValue`),
//! kept for what reads it (`Session::comptime`). The VM is the session's: what an earlier run loaded is called, not loaded
//! again. A pure call (its value depends on its arguments alone: it reaches no other library's function, unless that is
//! `fn.pure`, and no mutable global, through anything it calls) is cached by what it calls and with what (`Session::comptime_cache`): written
//! twice, it runs once.

use dark_lang_adt::map::{FastMap, FastSet};
use dark_lang_dil::builder::Built;
use dark_lang_dil::parser::ir::attr::AttrValue;
use dark_lang_dil::parser::ir::module::Module;
use dark_lang_dil::parser::ir::ids::{OpId, RegionId};
use dark_lang_dil::vm::Value;

use crate::comptime::value::CtValue;
use crate::ids::{EntityId, TypeId};
use crate::session::Session;
use crate::types::header::Header;
use crate::types::ty::Type;
use crate::units::entity::EntityKind;

/// What a computed call is, for the cache: the function, its arguments' types (its instance) and their values.
pub type CallKey = (EntityId, Box<[TypeId]>, Box<[CtValue]>);

/// What a run gave: the value, and whether it is pure (cacheable by the call's arguments).
pub struct Ran {
    pub value: CtValue,
    pub pure: bool,
}

/// Loads the lowered computed argument `e` (its function is `name` in `built`) into the session's VM, runs it, and reads
/// its value as its type says.
pub fn run(s: &Session, e: EntityId, built: &Built, name: &str) -> Result<Ran, String> {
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
    // read now: a `str` or a slice points into the VM's memory, which a later run may free and reuse
    let value = read(s, ty, &value)?;
    Ok(Ran { value, pure })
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
            // another library's function, unless it is said to be pure (`fn.pure`)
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

/// The value of type `ty` the VM gave, as a compile-time value.
fn read(s: &Session, ty: TypeId, v: &Value) -> Result<CtValue, String> {
    let name = || crate::types::display::name(s, ty);
    let cant = |why: &str| format!("its value is a `{}`, {why}", name());
    match (s.types.get(ty), v) {
        (Type::Int { bits, lanes: 1, signed }, Value::Int(i)) => Ok(CtValue::Int(extend(i128::from(*i), u32::from(*bits), *signed))),
        (Type::Int { lanes: 1, .. }, Value::Wide(w)) => w.to_i128().map(CtValue::Int).ok_or_else(|| cant("wider than 128 bits")),
        (Type::Index { signed }, Value::Int(i)) => Ok(CtValue::Int(extend(i128::from(*i), 64, *signed))),
        (Type::Mask { lanes: 1 }, Value::Int(i)) => Ok(CtValue::Bool(*i != 0)),
        (Type::Float { lanes: 1, .. }, Value::Float(f)) => Ok(CtValue::float(*f)),
        (Type::Unit, _) => Ok(CtValue::Tuple(Box::new([]))),
        (Type::Tuple { elems, .. }, Value::Struct(fields)) if elems.len() == fields.len() => {
            Ok(CtValue::Tuple(elems.iter().zip(fields.iter()).map(|(&t, f)| read(s, t, f)).collect::<Result<_, _>>()?))
        }
        (Type::Array { elem, .. }, Value::Struct(items)) => {
            if is_byte(s, *elem) {
                let bytes: Vec<u8> = items.iter().map(|i| match i {
                    Value::Int(b) => Ok(*b as u8),
                    _ => Err(cant("whose bytes don't read")),
                }).collect::<Result<_, _>>()?;
                return Ok(CtValue::Bytes(bytes.into()));
            }
            Ok(CtValue::Array(items.iter().map(|i| read(s, *elem, i)).collect::<Result<_, _>>()?))
        }
        (Type::Ptr { .. }, _) => Err(cant("an address in compile-time memory, which doesn't outlive the run")),
        (Type::Nominal { entity, args }, _) => {
            let (entity, args) = (*entity, args.clone());
            // a `str` is its bytes
            if Some(ty) == default_string(s) {
                let (ptr, len) = pointer_and_length(v).ok_or_else(|| cant("not a pointer and a length"))?;
                return Ok(CtValue::Bytes(bytes_at(ptr, len).into()));
            }
            if Some(entity) == s.well_known.slice {
                let elem = match args.first() {
                    Some(CtValue::Type(t)) => *t,
                    _ => return Err(cant("of no element type")),
                };
                let (ptr, len) = pointer_and_length(v).ok_or_else(|| cant("not a pointer and a length"))?;
                return slice(s, elem, ptr, len).ok_or_else(|| cant("of elements that can't be read from memory yet (integers, floats and bytes can)"));
            }
            match (s.entities.get(entity).kind, s.entities.header(entity)) {
                (EntityKind::Struct, Some(Header::Record(h))) => {
                    let fields: Vec<_> = h.fields.iter().filter(|f| !f.compile_time).collect();
                    // `transparent`: the VM's value is its one field's
                    if h.repr.contains(&s.common.transparent) {
                        let [only] = fields.as_slice() else { return Err(cant("transparent with other than one field")) };
                        let fty = crate::types::subst::subst(s, only.ty, entity, &args);
                        return Ok(CtValue::Record(Box::new([(only.name, read(s, fty, v)?)])));
                    }
                    let Value::Struct(values) = v else { return Err(cant("not a struct in the VM")) };
                    let mut out = Vec::with_capacity(fields.len());
                    for (f, fv) in fields.iter().zip(values.iter()) {
                        let fty = crate::types::subst::subst(s, f.ty, entity, &args);
                        out.push((f.name, read(s, fty, fv)?));
                    }
                    Ok(CtValue::Record(out.into()))
                }
                (EntityKind::Enum, Some(Header::Enum(h))) => {
                    if h.variants.iter().any(|v| !v.payload.is_empty()) {
                        return Err(cant("an enum with a payload, which can't come back from compile time yet"));
                    }
                    let Value::Int(tag) = v else { return Err(cant("not a tag in the VM")) };
                    let mut next = 0i128;
                    for (index, var) in h.variants.iter().enumerate() {
                        let value = var.value.unwrap_or(next);
                        if value == i128::from(*tag) {
                            return Ok(CtValue::Variant { ty: entity, index: index as u32 });
                        }
                        next = value + 1;
                    }
                    Err(cant("a tag no variant has"))
                }
                _ => Err(cant("which can't come back from compile time yet")),
            }
        }
        _ => Err(cant("which can't come back from compile time yet")),
    }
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
    matches!(s.types.get(ty), Type::Int { bits: 8, lanes: 1, .. })
}

/// The elements of a slice of `len` values of `elem` at `ptr`: bytes, or integers and floats read in the target's order.
fn slice(s: &Session, elem: TypeId, ptr: i64, len: i64) -> Option<CtValue> {
    if is_byte(s, elem) {
        return Some(CtValue::Bytes(bytes_at(ptr, len).into()));
    }
    let (width, read): (usize, fn(&[u8], &Type) -> CtValue) = match s.types.get(elem) {
        Type::Int { bits, lanes: 1, .. } if bits.is_power_of_two() && *bits >= 8 && *bits <= 64 => (*bits as usize / 8, |b, t| {
            let mut raw = [0u8; 8];
            raw[..b.len()].copy_from_slice(b);
            let Type::Int { bits, signed, .. } = t else { unreachable!() };
            CtValue::Int(extend(i128::from(i64::from_le_bytes(raw)), u32::from(*bits), *signed))
        }),
        Type::Index { .. } => (8, |b, _| CtValue::Int(i128::from(i64::from_le_bytes(b.try_into().expect("8 bytes"))))),
        Type::Float { format: crate::types::ty::FloatFormat::F64, lanes: 1 } => {
            (8, |b, _| CtValue::float(f64::from_le_bytes(b.try_into().expect("8 bytes"))))
        }
        Type::Float { format: crate::types::ty::FloatFormat::F32, lanes: 1 } => {
            (4, |b, _| CtValue::float(f64::from(f32::from_le_bytes(b.try_into().expect("4 bytes")))))
        }
        _ => return None,
    };
    let bytes = bytes_at(ptr, len * width as i64);
    let t = s.types.get(elem).clone();
    Some(CtValue::Array(bytes.chunks(width).map(|c| read(c, &t)).collect()))
}

/// The `len` bytes at `ptr` in the VM's memory (its data, or what it allocated), which lives while the VM does.
fn bytes_at(ptr: i64, len: i64) -> Vec<u8> {
    if len <= 0 || ptr == 0 {
        return Vec::new();
    }
    // SAFETY: a pointer and a length the VM made together (a slice's), read before the VM is dropped
    unsafe { std::slice::from_raw_parts(ptr as *const u8, len as usize) }.to_vec()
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
            [inner] => pointer_and_length(inner),
            _ => None,
        },
        _ => None,
    }
}
