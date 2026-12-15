//! Dark-level variable inspection and pretty-printing:
//! - Resolves local `llvm.alloca` and 0-D `memref.alloca` slots by reading their live value from VM memory.
//! - Formats Dark types (`bool`, `str`, `String`, `Vec`, `Option`, structs, pointers) cleanly for the TUI locals pane,
//!   `print` / `locals` commands, inline source overlays, and DAP `variables`.

use std::sync::Arc;

use dark_lang_dil::{
    parser::ir::{
        attr::AttrValue,
        context::Context,
        ids::{TypeId, ValueId},
        layout,
        module::Module,
        types::{FloatKind, Type},
        value::ValueDef,
    },
    vm::{
        Value,
        debug::{DebugUnit, FrameView},
    },
};

use crate::{command::format_value, memory};

/// One variable in a stopped frame, ready for display.
#[derive(Clone, Debug)]
pub struct LocalEntry {
    pub id: ValueId,
    /// Display name without leading `%` for named Dark locals (or `%N` for unnamed IR temps).
    pub name: String,
    /// True if this value carries a user-facing identifier rather than an auto-generated numeric name.
    pub is_named: bool,
    /// Short human-readable type name.
    pub ty_str: String,
    /// Resolved runtime value (dereferenced if backed by an `alloca` slot).
    pub value: Value,
    /// Pretty-printed value string.
    pub formatted: String,
}

/// True if `raw` (without leading `%`) looks like a user-declared Dark variable name rather than a compiler temp.
pub fn is_user_name(raw: &str) -> bool {
    !raw.is_empty()
        && raw != "_"
        && !raw.bytes().all(|b| b.is_ascii_digit())
        && !raw.starts_with("__")
}

/// Extracts the `elem_type` attribute of an `llvm.alloca` op, if present.
fn alloca_elem_type(module: &Module, ctx: &Context, id: ValueId) -> Option<TypeId> {
    let ValueDef::OpResult { op } = module.value(id).def else {
        return None;
    };
    if module.get_string(module.op(op).name) != "llvm.alloca" {
        return None;
    }
    let AttrValue::Dict(items, _) = ctx.get_attr(module.op(op).attrs)? else {
        return None;
    };
    let (_, attr_id) = items.iter().find(|(k, _)| module.get_string(*k) == "elem_type")?;
    match ctx.get_attr(*attr_id)? {
        AttrValue::Type(ty, _) => Some(*ty),
        _ => None,
    }
}

/// Extracts the element type of a 0-D `memref.alloca` scalar slot (`memref<T>`), if present.
fn scalar_memref_elem_type(module: &Module, ctx: &Context, id: ValueId) -> Option<TypeId> {
    let ValueDef::OpResult { op } = module.value(id).def else {
        return None;
    };
    if module.get_string(module.op(op).name) != "memref.alloca" {
        return None;
    }
    match ctx.get_type(module.value(id).ty.base())? {
        Type::Memref { elem, dims, .. } if dims.is_empty() => Some(*elem),
        _ => None,
    }
}

/// Resolves a frame value: if `id` is a local `llvm.alloca` or 0-D `memref.alloca` slot, reads the
/// current value stored in that slot from memory and returns `(value, elem_type)`. Otherwise returns
/// `(raw.clone(), value_type)`.
pub fn resolve_value(unit: &DebugUnit, id: ValueId, raw: &Value) -> (Value, TypeId) {
    let module = unit.module();
    let ctx = unit.ctx();
    let val_ty = module.value(id).ty;

    if let Some(elem_ty) = alloca_elem_type(module, ctx, id)
        && let Value::Int(addr) = raw
        && *addr != 0
        && let Some(deref) = read_typed(module, ctx, elem_ty, *addr as u64 as usize, 0)
    {
        return (deref, elem_ty);
    }

    if let Some(elem_ty) = scalar_memref_elem_type(module, ctx, id)
        && let Value::Struct(fields) = raw
        && fields.len() >= 2
        && let Value::Int(addr) = fields[1]
        && addr != 0
        && let Some(deref) = read_typed(module, ctx, elem_ty, addr as u64 as usize, 0)
    {
        return (deref, elem_ty);
    }

    (raw.clone(), val_ty)
}

/// Reads a typed value from VM memory at `addr` (bounded recursion depth).
pub fn read_typed(
    module: &Module,
    ctx: &Context,
    ty: TypeId,
    addr: usize,
    depth: u8,
) -> Option<Value> {
    if depth > 4 || addr == 0 {
        return None;
    }
    match ctx.get_type(ty.base())? {
        Type::Integer(1) | Type::Signed(1) | Type::Unsigned(1) => {
            let b = memory::read(addr, 1).ok()?;
            Some(Value::Int((b[0] != 0) as i64))
        }
        Type::Integer(bits) | Type::Signed(bits) => {
            let bytes = (*bits).div_ceil(8) as usize;
            if bytes == 0 || bytes > 8 {
                return None;
            }
            let raw = memory::read(addr, bytes).ok()?;
            let mut buf = [0u8; 8];
            buf[..bytes].copy_from_slice(&raw);
            let n = u64::from_le_bytes(buf);
            let signed = if *bits >= 64 {
                n as i64
            } else {
                ((n << (64 - *bits)) as i64) >> (64 - *bits)
            };
            Some(Value::Int(signed))
        }
        Type::Unsigned(bits) => {
            let bytes = (*bits).div_ceil(8) as usize;
            if bytes == 0 || bytes > 8 {
                return None;
            }
            let raw = memory::read(addr, bytes).ok()?;
            let mut buf = [0u8; 8];
            buf[..bytes].copy_from_slice(&raw);
            Some(Value::Int(u64::from_le_bytes(buf) as i64))
        }
        Type::Index | Type::Ptr => {
            let raw = memory::read(addr, 8).ok()?;
            let mut buf = [0u8; 8];
            buf.copy_from_slice(&raw);
            Some(Value::Int(i64::from_le_bytes(buf)))
        }
        Type::Float(FloatKind::F32) => {
            let raw = memory::read(addr, 4).ok()?;
            let mut buf = [0u8; 4];
            buf.copy_from_slice(&raw);
            Some(Value::Float(f32::from_le_bytes(buf) as f64))
        }
        Type::Float(FloatKind::F64) => {
            let raw = memory::read(addr, 8).ok()?;
            let mut buf = [0u8; 8];
            buf.copy_from_slice(&raw);
            Some(Value::Float(f64::from_le_bytes(buf)))
        }
        Type::Struct { fields, .. } => {
            let offsets = layout::field_offsets_cached(module, ctx, ty)?;
            if offsets.len() != fields.len() || fields.len() > 16 {
                return None;
            }
            let mut vals = Vec::with_capacity(fields.len());
            for (field, &off) in fields.iter().zip(offsets.iter()) {
                let v = read_typed(module, ctx, field.ty, addr.checked_add(off as usize)?, depth + 1)?;
                vals.push(v);
            }
            Some(Value::Struct(Arc::new(vals)))
        }
        _ => None,
    }
}

/// Attempts to read a UTF-8 string preview (up to `max_len` bytes) from `ptr`.
fn preview_utf8(ptr: usize, len: usize, max_len: usize) -> Option<String> {
    if len == 0 {
        return Some("\"\"".into());
    }
    if ptr == 0 || len > 1_000_000 {
        return None;
    }
    let take = len.min(max_len);
    let bytes = memory::read(ptr, take).ok()?;
    let s = std::str::from_utf8(&bytes).ok()?;
    let mut out = String::with_capacity(s.len() + 4);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            c if c.is_control() => out.push('.'),
            c => out.push(c),
        }
    }
    if len > max_len {
        out.push_str("...");
    }
    out.push('"');
    if len > max_len {
        out.push_str(&format!(" (len={len})"));
    }
    Some(out)
}

/// Short human-friendly type string for a `TypeId`.
pub fn short_type(unit: &DebugUnit, ty: TypeId) -> String {
    let ctx = unit.ctx();
    let module = unit.module();
    match ctx.get_type(ty.base()) {
        Some(Type::Integer(1)) => "bool".into(),
        Some(Type::Integer(n)) => format!("i{n}"),
        Some(Type::Signed(n)) => format!("i{n}"),
        Some(Type::Unsigned(n)) => format!("u{n}"),
        Some(Type::Index) => "usize".into(),
        Some(Type::Ptr) => "ptr".into(),
        Some(Type::Float(FloatKind::F32)) => "f32".into(),
        Some(Type::Float(FloatKind::F64)) => "f64".into(),
        Some(Type::Memref { elem, dims, .. })
            if dims.len() == 1
                && matches!(ctx.get_type(elem.base()), Some(Type::Integer(8) | Type::Unsigned(8))) =>
        {
            "str".into()
        }
        Some(Type::Struct { fields, .. }) => {
            let names: Vec<&str> = fields
                .iter()
                .map(|f| module.get_string(f.name))
                .filter(|n| !n.starts_with("__align_pad"))
                .collect();
            if names.len() == 2 && matches!(names.as_slice(), ["ptr" | "data", "len"]) {
                "str/slice".into()
            } else if names.len() == 3 && matches!(names.as_slice(), ["ptr" | "data", "len", "cap"]) {
                "Vec".into()
            } else if names.is_empty() {
                "()".into()
            } else {
                format!("struct{{{}}}", names.iter().take(3).copied().collect::<Vec<_>>().join(", "))
            }
        }
        _ => {
            let mut text = String::new();
            let _ = dark_lang_dil::parser::ir::dumper::Writer::new(&mut text)
                .write_type(ctx, module, ty);
            text
        }
    }
}

/// Formats a resolved runtime `Value` using its DIL `TypeId` for Dark-friendly output.
pub fn format_typed(
    module: &Module,
    ctx: &Context,
    ty: TypeId,
    val: &Value,
    depth: u8,
) -> String {
    if depth > 3 {
        return "...".into();
    }
    match (ctx.get_type(ty.base()), val) {
        (Some(Type::Integer(1) | Type::Signed(1) | Type::Unsigned(1)), Value::Int(n)) => {
            if *n == 0 { "false".into() } else { "true".into() }
        }
        (Some(Type::Ptr), Value::Int(addr)) => {
            if *addr == 0 {
                "null".into()
            } else {
                format!("{:#x}", *addr as u64)
            }
        }
        (Some(Type::Memref { elem, dims, .. }), Value::Struct(fields))
            if dims.len() == 1
                && fields.len() >= 4
                && matches!(ctx.get_type(elem.base()), Some(Type::Integer(8) | Type::Unsigned(8))) =>
        {
            if let (Value::Int(ptr), Value::Int(off), Value::Int(len)) = (&fields[1], &fields[2], &fields[3]) {
                let start = (*ptr as u64 as usize).saturating_add(*off as usize);
                if let Some(s) = preview_utf8(start, (*len).max(0) as usize, 48) {
                    return s;
                }
            }
            format_value(val, None)
        }
        (Some(Type::Struct { fields, .. }), Value::Struct(vals)) if fields.len() == vals.len() => {
            let visible: Vec<(&str, TypeId, &Value)> = fields
                .iter()
                .zip(vals.iter())
                .filter_map(|(f, v)| {
                    let name = module.get_string(f.name);
                    if name.starts_with("__align_pad") {
                        None
                    } else {
                        Some((name, f.ty, v))
                    }
                })
                .collect();

            // `str` / byte-slice: `{ ptr: !llvm.ptr, len: index|i64 }`
            if visible.len() == 2
                && matches!(visible[0].0, "ptr" | "data")
                && visible[1].0 == "len"
                && matches!(ctx.get_type(visible[0].1.base()), Some(Type::Ptr))
                && let (Value::Int(ptr), Value::Int(len)) = (visible[0].2, visible[1].2)
                && *len >= 0
                && let Some(s) = preview_utf8(*ptr as u64 as usize, *len as usize, 48)
            {
                return s;
            }

            // `Vec` / `String` buffer: `{ ptr|data, len, cap, ... }`
            if visible.len() >= 3
                && matches!(visible[0].0, "ptr" | "data")
                && visible[1].0 == "len"
                && matches!(visible[2].0, "cap" | "capacity")
                && let (Value::Int(ptr), Value::Int(len), Value::Int(cap)) =
                    (visible[0].2, visible[1].2, visible[2].2)
            {
                if *len >= 0 && *len <= 256 && *ptr != 0 {
                    if let Some(s) = preview_utf8(*ptr as u64 as usize, *len as usize, 40)
                        && s.len() >= 2
                        && s.chars().all(|c| !c.is_control())
                    {
                        return format!("Vec(len={len}, cap={cap}, {s})");
                    }
                }
                return format!("Vec(len={len}, cap={cap})");
            }

            // `Option`-like `{ tag, payload }` or `{ is_some, value }`
            if visible.len() == 2
                && matches!(visible[0].0, "tag" | "is_some")
                && let Value::Int(tag) = visible[0].2
            {
                if *tag == 0 {
                    return "none".into();
                }
                return format!(
                    "some({})",
                    format_typed(module, ctx, visible[1].1, visible[1].2, depth + 1)
                );
            }

            if visible.is_empty() {
                return "()".into();
            }

            let mut parts = Vec::with_capacity(visible.len().min(6));
            for (name, fty, fval) in visible.iter().take(6) {
                parts.push(format!(
                    "{name}: {}",
                    format_typed(module, ctx, *fty, fval, depth + 1)
                ));
            }
            if visible.len() > 6 {
                parts.push("...".into());
            }
            format!("{{ {} }}", parts.join(", "))
        }
        _ => format_value(val, None),
    }
}

/// Collects displayable locals for `frame`.
/// When `dark_mode` is true (debugging a `.dk` file), user-named Dark locals are sorted first and
/// anonymous numeric IR temps (`%0`, `%1`, ...) are hidden whenever named locals exist.
pub fn frame_locals(frame: &FrameView, dark_mode: bool) -> Vec<LocalEntry> {
    let module = frame.unit.module();
    let ctx = frame.unit.ctx();
    let mut named = Vec::new();
    let mut unnamed = Vec::new();

    for (id, raw_val) in &frame.values {
        let full_name = frame.unit.value_name(*id);
        let bare = full_name.strip_prefix('%').unwrap_or(&full_name);
        let is_named = is_user_name(bare);
        let (value, ty) = resolve_value(&frame.unit, *id, raw_val);
        let formatted = format_typed(module, ctx, ty, &value, 0);
        let entry = LocalEntry {
            id: *id,
            name: if dark_mode && is_named {
                bare.to_owned()
            } else {
                full_name
            },
            is_named,
            ty_str: if dark_mode {
                short_type(&frame.unit, ty)
            } else {
                frame.unit.value_type(*id)
            },
            value,
            formatted,
        };
        if is_named {
            named.push(entry);
        } else {
            unnamed.push(entry);
        }
    }

    if dark_mode && !named.is_empty() {
        named
    } else {
        named.extend(unnamed);
        named
    }
}

/// Looks up a Dark variable by bare name in `frame` (preferring the latest matching SSA value),
/// auto-dereferencing `llvm.alloca` / 0-D `memref.alloca` slots.
pub fn lookup_dark(frame: &FrameView, name: &str) -> Option<(Value, TypeId)> {
    let bare = name.strip_prefix('%').unwrap_or(name);
    for (id, raw_val) in frame.values.iter().rev() {
        let vname = frame.unit.value_name(*id);
        if vname.strip_prefix('%') == Some(bare) {
            return Some(resolve_value(&frame.unit, *id, raw_val));
        }
    }
    None
}

pub use dark_lang_frontend::syntax::highlight::{HighlightKind, highlight_lines};

/// Builds a compact inline value overlay (`  // x = 10, sum = 30`) for Dark locals referenced on `line`,
/// skipping comment/string spans identified by the CST highlighter.
pub fn inline_values_for_line(
    line: &str,
    line_spans: &[(usize, usize, HighlightKind)],
    locals: &[LocalEntry],
) -> Option<String> {
    if locals.is_empty() {
        return None;
    }
    let in_ignored_span = |pos: usize| {
        line_spans.iter().any(|&(s, e, k)| {
            matches!(k, HighlightKind::Comment | HighlightKind::String) && pos >= s && pos < e
        })
    };
    let bytes = line.as_bytes();
    let n = bytes.len();
    let mut parts = Vec::new();
    let mut seen = Vec::new();
    let mut i = 0;
    while i < n {
        if bytes[i].is_ascii_alphabetic() || bytes[i] == b'_' {
            let start = i;
            i += 1;
            while i < n && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                i += 1;
            }
            if in_ignored_span(start) {
                continue;
            }
            let word = &line[start..i];
            if seen.contains(&word) {
                continue;
            }
            if let Some(entry) = locals.iter().rev().find(|l| l.is_named && l.name == word) {
                seen.push(word);
                let val = if entry.formatted.chars().count() > 28 {
                    let mut s: String = entry.formatted.chars().take(25).collect();
                    s.push_str("...");
                    s
                } else {
                    entry.formatted.clone()
                };
                parts.push(format!("{} = {val}", entry.name));
                if parts.len() >= 4 {
                    break;
                }
            }
        } else {
            let ch = line[i..].chars().next().unwrap();
            i += ch.len_utf8();
        }
    }
    if parts.is_empty() {
        None
    } else {
        Some(format!("  // {}", parts.join(", ")))
    }
}
