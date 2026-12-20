//! A type as a message shows it: by its structure for what the compiler's builders make (`i32`, `u8x16`, `bool`, `f32`,
//! `usize`), by its declaration's name for a declared type (`Pair(i32)`).

use crate::comptime::value::CtValue;
use crate::ids::TypeId;
use crate::session::Session;
use crate::types::ty::{FloatFormat, Type};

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
        Type::Fn { params, result, thin, contextless, once } => {
            let kw = match (*thin, *once, *contextless) {
                (true, _, true) => "@contextless fn.thin",
                (true, _, false) => "fn.thin",
                (false, true, true) => "@contextless fn.once",
                (false, true, false) => "fn.once",
                (false, false, true) => "@contextless fn",
                (false, false, false) => "fn",
            };
            let params: Vec<String> = params.iter().map(|&p| name(s, p)).collect();
            match s.types.get(*result) {
                Type::Unit => format!("{kw}({})", params.join(", ")),
                _ => format!("{kw}({}) -> {}", params.join(", "), name(s, *result)),
            }
        }
        Type::SomeFn { params, result, .. } => {
            let params: Vec<String> = params.iter().map(|&p| name(s, p)).collect();
            match s.types.get(*result) {
                Type::Unit => format!("some fn({})", params.join(", ")),
                _ => format!("some fn({}) -> {}", params.join(", "), name(s, *result)),
            }
        }
        Type::Dependent { .. } => "(a type of its arguments)".into(),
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
