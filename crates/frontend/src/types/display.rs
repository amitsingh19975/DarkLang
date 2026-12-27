//! A type as a message shows it: by its structure for what the compiler's builders make (`i32`, `u8x16`, `bool`, `f32`,
//! `usize`), by its declaration's name for a declared type (`Pair(i32)`).

use crate::comptime::value::CtValue;
use crate::ids::TypeId;
use crate::session::Session;
use crate::types::header::Mode;
use crate::types::ty::{FloatFormat, FnModes, Type};

/// Formats a `type` value as its Dark declaration (`Point :: struct { x: i32, y: i32 }`,
/// `Color :: enum { red, green, rgb(u8, u8, u8) }`, `Val :: union { a: i32, b: f32 }`, or the Dark
/// type syntax `i64`, `[4]f32`, `(i32, bool)` for non-nominal types).
///
/// Tracks `seen` [`TypeId`]s so self-referential or repeated types print their short name without
/// infinite recursion.
pub fn type_decl(s: &Session, stages: &crate::units::Stages, t: TypeId, pretty: bool) -> String {
    let mut seen = Vec::new();
    type_decl_inner(s, stages, t, pretty, &mut seen)
}

fn resolve_member_ty(
    s: &Session,
    stages: &crate::units::Stages,
    entity: crate::ids::EntityId,
    params: &[crate::types::header::Generic],
    args: &[CtValue],
    self_ty: TypeId,
    ty: TypeId,
) -> TypeId {
    if let Type::Dependent { owner, node } = *s.types.get(ty)
        && owner == entity
        && !args.is_empty()
    {
        let mut env = crate::comptime::fold::Env::new(s.entities.get(entity).file);
        env.bind(s.common.self_type, CtValue::Type(self_ty));
        for (p, a) in params.iter().zip(args.iter()) {
            env.bind(p.name, a.clone());
        }
        let mut folder = crate::comptime::fold::Folder::new(s, stages);
        if let Ok(resolved) = folder.ty(&env, node) {
            return resolved;
        }
    }
    if args.is_empty() {
        ty
    } else {
        crate::types::subst::subst(s, ty, entity, args)
    }
}

fn type_decl_inner(
    s: &Session,
    stages: &crate::units::Stages,
    t: TypeId,
    pretty: bool,
    seen: &mut Vec<TypeId>,
) -> String {
    if seen.contains(&t) {
        return name(s, t);
    }
    seen.push(t);
    let Type::Nominal { entity, args } = s.types.get(t).clone() else {
        return name(s, t);
    };
    let kind = s.entities.get(entity).kind;
    let display_name = name(s, t);
    let ids = s.stores.identifiers();
    match s.entities.header(entity) {
        Some(crate::types::header::Header::Record(rh)) => {
            let kw = if kind == crate::units::entity::EntityKind::Union {
                "union"
            } else {
                "struct"
            };
            let rt_fields: Vec<_> = rh.fields.iter().filter(|f| !f.compile_time).collect();
            if rt_fields.is_empty() {
                return format!("{display_name} :: {kw} {{}}");
            }
            let mut out = String::new();
            out.push_str(&display_name);
            out.push_str(" :: ");
            out.push_str(kw);
            out.push_str(if pretty { " {\n" } else { " { " });
            for (i, fld) in rt_fields.iter().enumerate() {
                if i > 0 {
                    out.push_str(if pretty { ",\n" } else { ", " });
                }
                if pretty {
                    out.push_str("    ");
                }
                out.push_str(ids.get(fld.name));
                out.push_str(": ");
                let fty = resolve_member_ty(s, stages, entity, &rh.params, &args, t, fld.ty);
                out.push_str(&name(s, fty));
            }
            out.push_str(if pretty { ",\n}" } else { " }" });
            out
        }
        Some(crate::types::header::Header::Enum(eh)) => {
            if eh.variants.is_empty() {
                return format!("{display_name} :: enum {{}}");
            }
            let mut out = String::new();
            out.push_str(&display_name);
            out.push_str(if pretty { " :: enum {\n" } else { " :: enum { " });
            for (i, v) in eh.variants.iter().enumerate() {
                if i > 0 {
                    out.push_str(if pretty { ",\n" } else { ", " });
                }
                if pretty {
                    out.push_str("    ");
                }
                out.push_str(ids.get(v.name));
                if !v.payload.is_empty() {
                    out.push('(');
                    for (j, &pty) in v.payload.iter().enumerate() {
                        if j > 0 {
                            out.push_str(", ");
                        }
                        let sub = resolve_member_ty(s, stages, entity, &eh.params, &args, t, pty);
                        out.push_str(&name(s, sub));
                    }
                    out.push(')');
                }
            }
            out.push_str(if pretty { ",\n}" } else { " }" });
            out
        }
        _ => display_name,
    }
}

/// A function type's parameters as written, with their modes.
fn param_names_of(params: &[TypeId], modes: FnModes, name: impl Fn(TypeId) -> String) -> Vec<String> {
    let written = |i: usize| match modes.get(i) {
        Mode::Move => "move ",
        Mode::Inout => "inout ",
        Mode::Out => "out ",
        Mode::Default | Mode::In => "",
    };
    params.iter().enumerate().map(|(i, &p)| format!("{}{}", written(i), name(p))).collect()
}

pub fn name(s: &Session, t: TypeId) -> String {
    let lanes = |n: u32, scalable: bool| {
        if scalable {
            format!("x[{n}]")
        } else if n == 1 {
            String::new()
        } else {
            format!("x{n}")
        }
    };
    match s.types.get(t) {
        Type::Error => "?".into(),
        Type::Type => "type".into(),
        Type::Unit => "()".into(),
        Type::Never => "never".into(),
        Type::Deferred => "(a type known per instance)".into(),
        Type::Int { bits, lanes: n, signed, scalable } => {
            format!("{}{bits}{}", if *signed { 'i' } else { 'u' }, lanes(*n, *scalable))
        }
        Type::Index { signed } => (if *signed { "isize" } else { "usize" }).into(),
        Type::Within { base, lo, hi } => {
            let bound = |v: &CtValue| match v {
                CtValue::Int(i) => i.to_string(),
                CtValue::Param { owner, index } => {
                    name(s, s.types.intern(Type::Param { owner: *owner, index: *index }))
                }
                _ => "?".into(),
            };
            format!("{} within {}..={}", name(s, *base), bound(lo), bound(hi))
        }
        Type::Mask { lanes: 1, scalable: false } => "bool".into(),
        Type::Mask { lanes: n, scalable } => format!("mask{}", lanes(*n, *scalable)),
        Type::Float { format, lanes: n, scalable } => {
            let f = match format {
                FloatFormat::F16 => "f16",
                FloatFormat::BF16 => "bf16",
                FloatFormat::F32 => "f32",
                FloatFormat::F64 => "f64",
                FloatFormat::F128 => "f128",
            };
            format!("{f}{}", lanes(*n, *scalable))
        }
        Type::Nominal { entity, args } => {
            let base = s
                .entities
                .get(*entity)
                .name
                .map(|n| s.stores.identifiers().get(n).to_string())
                .unwrap_or_else(|| "?".into());
            if args.is_empty() {
                return base;
            }
            let args: Vec<String> = args
                .iter()
                .map(|a| match a {
                    CtValue::Type(t) => name(s, *t),
                    CtValue::Int(i) => i.to_string(),
                    CtValue::Bool(b) => b.to_string(),
                    CtValue::Param { owner, index } => {
                        name(s, s.types.intern(Type::Param { owner: *owner, index: *index }))
                    }
                    _ => "?".into(),
                })
                .collect();
            format!("{base}({})", args.join(", "))
        }
        Type::Tuple { elems, names } => {
            let elems: Vec<String> = elems
                .iter()
                .enumerate()
                .map(|(i, &e)| match names.get(i) {
                    Some(&n) => format!("{}: {}", s.stores.identifiers().get(n), name(s, e)),
                    None => name(s, e),
                })
                .collect();
            if elems.len() == 1 && names.is_empty() {
                format!("({},)", elems[0])
            } else {
                format!("({})", elems.join(", "))
            }
        }
        // the compiler's storage, which the library's `FixedArray` and `Ptr` hold
        Type::Array { elem, len } => {
            let len = match len {
                CtValue::Int(n) => n.to_string(),
                CtValue::Param { owner, index } => name(s, s.types.intern(Type::Param { owner: *owner, index: *index })),
                _ => "?".into(),
            };
            format!("array({}, {len})", name(s, *elem))
        }
        Type::Ptr { pointee } => format!("ptr({})", name(s, *pointee)),
        Type::MemRef { elem, dims } => match dims {
            None => format!("memref({})", name(s, *elem)),
            Some(CtValue::Array(elems)) => {
                let ds: Vec<String> = elems
                    .iter()
                    .map(|e| match e {
                        CtValue::Int(-1) => "?".into(),
                        CtValue::Int(n) => n.to_string(),
                        _ => "?".into(),
                    })
                    .collect();
                format!("memref({}, [{}])", name(s, *elem), ds.join(", "))
            }
            Some(CtValue::Param { owner, index }) => {
                let p = name(s, s.types.intern(Type::Param { owner: *owner, index: *index }));
                format!("memref({}, {p})", name(s, *elem))
            }
            Some(_) => format!("memref({}, ?)", name(s, *elem)),
        },
        Type::Fn { params, result, modes, thin, contextless, once } => {
            let kw = match (*thin, *once, *contextless) {
                (true, _, true) => "@contextless fn.thin",
                (true, _, false) => "fn.thin",
                (false, true, true) => "@contextless fn.once",
                (false, true, false) => "fn.once",
                (false, false, true) => "@contextless fn",
                (false, false, false) => "fn",
            };
            let params = param_names_of(params, *modes, |p| name(s, p));
            match s.types.get(*result) {
                Type::Unit => format!("{kw}({})", params.join(", ")),
                _ => format!("{kw}({}) -> {}", params.join(", "), name(s, *result)),
            }
        }
        Type::SomeFn { params, result, modes, .. } => {
            let params = param_names_of(params, *modes, |p| name(s, p));
            match s.types.get(*result) {
                Type::Unit => format!("some fn({})", params.join(", ")),
                _ => format!("some fn({}) -> {}", params.join(", "), name(s, *result)),
            }
        }
        Type::Dependent { owner, node } => {
            let file = s.entities.get(*owner).file;
            let tree = s.sources.tree(file);
            let tokens = s.sources.lexed(file);
            let src = s.sources.get(file).text.as_str();
            let sp = tree.span(*node);
            if sp.is_valid() {
                let start = tokens.get_token_offset(sp.start_index()) as usize;
                let end_tok = sp.end_index();
                let end = (tokens.get_token_offset(end_tok) as usize + tokens.get_token_text(end_tok).len()).min(src.len());
                if let Some(written) = src.get(start..end) {
                    return written.trim().to_owned();
                }
            }
            "(a type of its arguments)".into()
        }
        Type::Param { owner, index } => {
            match s.entities.header(*owner) {
                Some(crate::types::header::Header::Function(h)) => h
                    .params
                    .get(*index as usize)
                    .map(|p| s.stores.identifiers().get(p.name).to_string()),
                Some(crate::types::header::Header::Record(h)) => {
                    h.params.get(*index as usize).map(|p| s.stores.identifiers().get(p.name).to_string())
                }
                Some(crate::types::header::Header::Enum(h)) => {
                    h.params.get(*index as usize).map(|p| s.stores.identifiers().get(p.name).to_string())
                }
                _ => None,
            }
            .unwrap_or_else(|| format!("${index}"))
        }
    }
}
