//! Compile-time and lowering evaluation of `core.build` `@compiler(Target.*)` hooks.
//!
//! Shared between [`crate::comptime::fold::Folder`] (compile-time `#if`, constants, signatures) and
//! [`crate::lower`] (lowering runtime and `#run` calls directly to DIL constants).

use std::borrow::Cow;
use std::str::FromStr;

use dark_lang_common::value_store::IdentifierId;
use dark_lang_features::abi::Abi;
use dark_lang_features::cpu::CpuArch;
use dark_lang_features::os::OperatingSystem;
use dark_lang_features::target::TargetSpec;

use crate::comptime::fold::Stop;
use crate::comptime::value::CtValue;
use crate::ids::{EntityId, TypeId};
use crate::session::Session;
use crate::types::header::{EnumHeader, Header, RecordHeader};
use crate::types::ty::{FloatFormat, Type};
use crate::units::entity::EntityKind;
use crate::units::{EntityStage, Key, Stages, UnitId};

/// Returns `true` if `f` is one of the `@compiler(Target.*)` well-known hooks.
#[inline]
pub fn is_target_binding(s: &Session, f: EntityId) -> bool {
    let wk = &s.well_known;
    let some = Some(f);
    some == wk.target_current
        || some == wk.target_host
        || some == wk.target_build_info
        || some == wk.target_in_comptime
        || some == wk.target_has_feature
        || some == wk.target_simd_lanes
        || some == wk.target_define
}

/// Fetches the checked header of `e`, returning `Stop::Wait` if it hasn't reached `EntityStage::Header` yet.
#[inline]
fn header_of<'a>(s: &'a Session, stages: &Stages, e: EntityId) -> Result<&'a Header, Stop> {
    match stages.check_stage(UnitId::Entity(e), EntityStage::Header) {
        Ok(()) => s.entities.header(e).ok_or(Stop::Failed),
        Err(None) => Err(Stop::Failed),
        Err(Some(key)) => Err(Stop::Wait(key)),
    }
}

/// Nominal `EntityId` of a `Type::Nominal`, if any.
#[inline]
fn nominal_entity(s: &Session, ty: TypeId) -> Option<EntityId> {
    match s.types.get(ty) {
        Type::Nominal { entity, .. } => Some(*entity),
        _ => None,
    }
}

/// Resolved `Target` struct entity and its field names / enum types.
struct TargetSchema {
    entity: EntityId,
    arch: (IdentifierId, EntityId),
    os: (IdentifierId, EntityId),
    env: (IdentifierId, EntityId),
    abi: (IdentifierId, EntityId),
    endian: (IdentifierId, EntityId),
    pointer_width: IdentifierId,
    cache_line_size: IdentifierId,
    triple: IdentifierId,
}

/// Resolved `BuildInfo` struct entity and its field names / enum types.
struct BuildInfoSchema {
    target: IdentifierId,
    host: IdentifierId,
    mode: (IdentifierId, EntityId),
    opt: (IdentifierId, EntityId),
    output: (IdentifierId, EntityId),
    info_level: (IdentifierId, EntityId),
    lto: IdentifierId,
    hot_reload: IdentifierId,
    link_libc: IdentifierId,
    safety_checks: IdentifierId,
}

fn find_field<'a>(s: &Session, h: &'a RecordHeader, name: &str) -> Result<(IdentifierId, TypeId), Stop> {
    let ids = s.stores.identifiers();
    h.fields
        .iter()
        .find(|f| ids.get(f.name) == name)
        .map(|f| (f.name, f.ty))
        .ok_or(Stop::Failed)
}

fn find_enum_field(s: &Session, stages: &Stages, h: &RecordHeader, name: &str) -> Result<(IdentifierId, EntityId), Stop> {
    let (fname, fty) = find_field(s, h, name)?;
    let entity = nominal_entity(s, fty).ok_or(Stop::Failed)?;
    let _ = header_of(s, stages, entity)?;
    Ok((fname, entity))
}

fn target_schema(s: &Session, stages: &Stages) -> Result<TargetSchema, Stop> {
    let fn_entity = s.well_known.target_current.ok_or(Stop::Failed)?;
    let Header::Function(fh) = header_of(s, stages, fn_entity)? else {
        return Err(Stop::Failed);
    };
    let result_ty = fh.result.ok_or(Stop::Failed)?;
    let entity = nominal_entity(s, result_ty).ok_or(Stop::Failed)?;
    let Header::Record(rh) = header_of(s, stages, entity)? else {
        return Err(Stop::Failed);
    };
    Ok(TargetSchema {
        entity,
        arch: find_enum_field(s, stages, rh, "arch")?,
        os: find_enum_field(s, stages, rh, "os")?,
        env: find_enum_field(s, stages, rh, "env")?,
        abi: find_enum_field(s, stages, rh, "abi")?,
        endian: find_enum_field(s, stages, rh, "endian")?,
        pointer_width: find_field(s, rh, "pointerWidth")?.0,
        cache_line_size: find_field(s, rh, "cacheLineSize")?.0,
        triple: find_field(s, rh, "triple")?.0,
    })
}

fn build_info_schema(s: &Session, stages: &Stages) -> Result<BuildInfoSchema, Stop> {
    let fn_entity = s.well_known.target_build_info.ok_or(Stop::Failed)?;
    let Header::Function(fh) = header_of(s, stages, fn_entity)? else {
        return Err(Stop::Failed);
    };
    let result_ty = fh.result.ok_or(Stop::Failed)?;
    let entity = nominal_entity(s, result_ty).ok_or(Stop::Failed)?;
    let Header::Record(rh) = header_of(s, stages, entity)? else {
        return Err(Stop::Failed);
    };
    Ok(BuildInfoSchema {
        target: find_field(s, rh, "target")?.0,
        host: find_field(s, rh, "host")?.0,
        mode: find_enum_field(s, stages, rh, "mode")?,
        opt: find_enum_field(s, stages, rh, "opt")?,
        output: find_enum_field(s, stages, rh, "output")?,
        info_level: find_enum_field(s, stages, rh, "infoLevel")?,
        lto: find_field(s, rh, "lto")?.0,
        hot_reload: find_field(s, rh, "hotReload")?.0,
        link_libc: find_field(s, rh, "linkLibc")?.0,
        safety_checks: find_field(s, rh, "safetyChecks")?.0,
    })
}

/// Looks up `OsFamily` in `core.build` (the same file as `Target`).
fn os_family_entity(s: &Session, stages: &Stages, target_entity: EntityId) -> Result<EntityId, Stop> {
    let file = s.entities.get(target_entity).file;
    let scope = s.sources.get(file).scope.get().ok_or(Stop::Failed)?;
    let id = s.stores.identifiers().intern("OsFamily");
    let e = scope.get(id).first().copied().ok_or(Stop::Failed)?;
    let _ = header_of(s, stages, e)?;
    Ok(e)
}

/// Builds a compile-time `Target` record value from `spec`.
pub fn build_target_value(s: &Session, stages: &Stages, spec: &TargetSpec) -> Result<CtValue, Stop> {
    let schema = target_schema(s, stages)?;
    let abi = Abi::for_target(&spec.triple);
    let endian_idx = if spec.is_little_endian() { 0 } else { 1 };
    let triple = spec.triple.to_string();
    Ok(CtValue::Record(Box::new([
        (schema.arch.0, CtValue::Variant { ty: schema.arch.1, index: spec.triple.arch as u32 }),
        (schema.os.0, CtValue::Variant { ty: schema.os.1, index: spec.triple.os.target_id() }),
        (schema.env.0, CtValue::Variant { ty: schema.env.1, index: spec.triple.env as u32 }),
        (schema.abi.0, CtValue::Variant { ty: schema.abi.1, index: abi as u32 }),
        (schema.endian.0, CtValue::Variant { ty: schema.endian.1, index: endian_idx }),
        (schema.pointer_width, CtValue::Int(i128::from(spec.pointer_width()))),
        (schema.cache_line_size, CtValue::Int(spec.cache_line_bytes() as i128)),
        (schema.triple, CtValue::Bytes(triple.into_bytes().into())),
    ])))
}

/// Builds a compile-time `BuildInfo` record value from `s.build`.
pub fn build_info_value(s: &Session, stages: &Stages) -> Result<CtValue, Stop> {
    let schema = build_info_schema(s, stages)?;
    let target = build_target_value(s, stages, &s.build.target)?;
    let host = build_target_value(s, stages, &s.build.host)?;
    let b = &s.build;
    Ok(CtValue::Record(Box::new([
        (schema.target, target),
        (schema.host, host),
        (schema.mode.0, CtValue::Variant { ty: schema.mode.1, index: b.mode as u32 }),
        (schema.opt.0, CtValue::Variant { ty: schema.opt.1, index: b.opt as u32 }),
        (schema.output.0, CtValue::Variant { ty: schema.output.1, index: b.output as u32 }),
        (schema.info_level.0, CtValue::Variant { ty: schema.info_level.1, index: b.info_level as u32 }),
        (schema.lto, CtValue::Bool(b.lto)),
        (schema.hot_reload, CtValue::Bool(b.hot_reload)),
        (schema.link_libc, CtValue::Bool(b.link_libc)),
        (schema.safety_checks, CtValue::Bool(b.safety_checks)),
    ])))
}

/// Resolves a `TargetSpec` from a `Target` `CtValue::Record`, preferring `s.build.target` / `s.build.host`
/// when the triple matches so CPU model, vector extension, and explicit `+/-` feature flags are preserved.
pub fn spec_from_target_record<'a>(s: &'a Session, fields: &[(IdentifierId, CtValue)]) -> Cow<'a, TargetSpec> {
    let ids = s.stores.identifiers();
    if let Some((_, CtValue::Bytes(bytes))) = fields.iter().find(|(k, _)| ids.get(*k) == "triple")
        && let Ok(triple) = std::str::from_utf8(bytes)
    {
        if triple == s.build.target.triple.to_string() {
            return Cow::Borrowed(&s.build.target);
        }
        if triple == s.build.host.triple.to_string() {
            return Cow::Borrowed(&s.build.host);
        }
        if let Ok(parsed) = TargetSpec::from_str(triple) {
            return Cow::Owned(parsed);
        }
    }
    Cow::Borrowed(&s.build.target)
}

/// Recommended SIMD lane count for scalar element type `ty` on `spec`.
pub fn simd_lanes(s: &Session, spec: &TargetSpec, ty: TypeId) -> u32 {
    let bits = match s.types.get(ty) {
        Type::Int { bits, lanes: 1, scalable: false, .. } => u32::from(*bits),
        Type::Index { .. } => spec.pointer_width(),
        Type::Within { base, .. } => return simd_lanes(s, spec, *base),
        Type::Float { format, lanes: 1, scalable: false } => match format {
            FloatFormat::F16 | FloatFormat::BF16 => 16,
            FloatFormat::F32 => 32,
            FloatFormat::F64 => 64,
            FloatFormat::F128 => 128,
        },
        Type::Mask { lanes: 1, scalable: false } => 1,
        _ => return 1,
    };
    spec.recommended_lanes(bits)
}

/// Checks whether a user-supplied `CtValue` from `BuildConfig::defines` can be returned as type `ty`.
fn value_matches_type(s: &Session, v: &CtValue, ty: TypeId) -> bool {
    match (s.types.get(ty), v) {
        (Type::Mask { lanes: 1, scalable: false }, CtValue::Bool(_)) => true,
        (Type::Int { lanes: 1, scalable: false, .. } | Type::Index { .. } | Type::Within { .. }, CtValue::Int(_)) => true,
        (Type::Float { lanes: 1, scalable: false, .. }, CtValue::Float(_)) => true,
        (Type::Tuple { elems, .. }, CtValue::Tuple(vs)) => {
            elems.len() == vs.len() && elems.iter().zip(vs.iter()).all(|(&t, x)| value_matches_type(s, x, t))
        }
        (Type::Nominal { entity, args }, CtValue::Bytes(_)) => {
            if Some(*entity) == s.well_known.slice {
                return matches!(
                    args.first(),
                    Some(CtValue::Type(elem)) if matches!(s.types.get(*elem), Type::Int { bits: 8, lanes: 1, signed: false, scalable: false })
                );
            }
            if let Some(default_str) = s.well_known.default_string
                && let Some(Header::Constant(CtValue::Type(str_ty))) = s.entities.header(default_str)
            {
                return ty == *str_ty;
            }
            false
        }
        (Type::Nominal { entity, .. }, CtValue::Variant { ty: e, .. }) => *entity == *e,
        (Type::Nominal { entity, .. }, CtValue::Record(_)) => {
            s.entities.get(*entity).kind == EntityKind::Struct
        }
        _ => false,
    }
}

/// Locates `none` and `some` variant indices on `Option`.
fn option_variants(s: &Session, h: &EnumHeader) -> Result<(u32, u32), Stop> {
    let ids = s.stores.identifiers();
    let none = h
        .variants
        .iter()
        .position(|v| ids.get(v.name) == "none")
        .ok_or(Stop::Failed)? as u32;
    let some = h
        .variants
        .iter()
        .position(|v| ids.get(v.name) == "some")
        .ok_or(Stop::Failed)? as u32;
    Ok((none, some))
}

/// Evaluates `core.build.define($T, name)` to an `Option(T)` `CtValue`.
pub fn eval_define(s: &Session, stages: &Stages, ty: TypeId, name: &str) -> Result<CtValue, Stop> {
    let opt = s.well_known.option.ok_or(Stop::Failed)?;
    let Header::Enum(h) = header_of(s, stages, opt)? else {
        return Err(Stop::Failed);
    };
    let (none_idx, some_idx) = option_variants(s, h)?;
    if let Some(val) = s.build.defines.get(name)
        && value_matches_type(s, val, ty)
    {
        Ok(CtValue::VariantOf {
            ty: opt,
            index: some_idx,
            payload: Box::new([val.clone()]),
        })
    } else {
        Ok(CtValue::Variant { ty: opt, index: none_idx })
    }
}

/// Evaluates a call to any `@compiler(Target.*)` hook with already-folded argument values.
///
/// Returns `Ok(None)` if `f` is not a `Target.*` binding.
pub fn eval_target_binding(
    s: &Session,
    stages: &Stages,
    f: EntityId,
    args: &[CtValue],
    in_comptime: bool,
) -> Result<Option<CtValue>, Stop> {
    let wk = &s.well_known;
    let some = Some(f);
    if some == wk.target_current {
        return build_target_value(s, stages, &s.build.target).map(Some);
    }
    if some == wk.target_host {
        return build_target_value(s, stages, &s.build.host).map(Some);
    }
    if some == wk.target_build_info {
        return build_info_value(s, stages).map(Some);
    }
    if some == wk.target_in_comptime {
        return Ok(Some(CtValue::Bool(in_comptime)));
    }
    if some == wk.target_has_feature {
        if let [CtValue::Record(fields), CtValue::Bytes(name)] = args
            && let Ok(name) = std::str::from_utf8(name)
        {
            let spec = spec_from_target_record(s, fields);
            return Ok(Some(CtValue::Bool(spec.has_feature(name))));
        }
        return Err(Stop::Failed);
    }
    if some == wk.target_simd_lanes {
        if let [CtValue::Record(fields), CtValue::Type(elem_ty)] = args {
            let spec = spec_from_target_record(s, fields);
            return Ok(Some(CtValue::Int(i128::from(simd_lanes(s, &spec, *elem_ty)))));
        }
        return Err(Stop::Failed);
    }
    if some == wk.target_define {
        if let [CtValue::Type(elem_ty), CtValue::Bytes(name)] = args
            && let Ok(name) = std::str::from_utf8(name)
        {
            return eval_define(s, stages, *elem_ty, name).map(Some);
        }
        return Err(Stop::Failed);
    }
    Ok(None)
}

/// `OsFamily` variant index matching `core.build.Os.family`.
fn os_family_index(os_index: u32) -> u32 {
    const UNIX: u32 = 0;
    const WINDOWS: u32 = 1;
    const WASM: u32 = 2;
    const GPU: u32 = 3;
    const BARE_METAL: u32 = 4;
    const UNKNOWN: u32 = 5;
    if os_index == OperatingSystem::Linux.target_id()
        || os_index == OperatingSystem::MacOS.target_id()
        || os_index == OperatingSystem::Darwin.target_id()
        || os_index == OperatingSystem::IOS.target_id()
        || os_index == OperatingSystem::TvOS.target_id()
        || os_index == OperatingSystem::WatchOS.target_id()
        || os_index == OperatingSystem::VisionOS.target_id()
        || os_index == OperatingSystem::Android.target_id()
        || os_index == OperatingSystem::FreeBSD.target_id()
        || os_index == OperatingSystem::OpenBSD.target_id()
        || os_index == OperatingSystem::NetBSD.target_id()
        || os_index == OperatingSystem::DragonFly.target_id()
        || os_index == OperatingSystem::Solaris.target_id()
        || os_index == OperatingSystem::Illumos.target_id()
        || os_index == OperatingSystem::Haiku.target_id()
        || os_index == OperatingSystem::Redox.target_id()
    {
        UNIX
    } else if os_index == OperatingSystem::Windows.target_id() {
        WINDOWS
    } else if os_index == OperatingSystem::Wasi.target_id()
        || os_index == OperatingSystem::Emscripten.target_id()
    {
        WASM
    } else if os_index == OperatingSystem::Cuda.target_id()
        || os_index == OperatingSystem::AmdHsa.target_id()
        || os_index == OperatingSystem::Vulkan.target_id()
        || os_index == OperatingSystem::OpenCl.target_id()
    {
        GPU
    } else if os_index == OperatingSystem::None.target_id()
        || os_index == OperatingSystem::Uefi.target_id()
        || os_index == OperatingSystem::Hermit.target_id()
        || os_index == OperatingSystem::Rtems.target_id()
    {
        BARE_METAL
    } else {
        UNKNOWN
    }
}

fn target_family_index(arch_index: u32, os_index: u32) -> u32 {
    if arch_index == CpuArch::Wasm32 as u32 || arch_index == CpuArch::Wasm64 as u32 {
        return 2; // OsFamily.wasm
    }
    os_family_index(os_index)
}

fn record_variant_index(fields: &[(IdentifierId, CtValue)], field: IdentifierId, expected_ty: EntityId) -> Option<u32> {
    fields.iter().find_map(|(k, v)| match v {
        CtValue::Variant { ty, index } if *k == field && *ty == expected_ty => Some(*index),
        _ => None,
    })
}

/// Evaluates pure helper methods on `Target`, `BuildInfo`, `Os`, and `Option` values inside [`Folder`]
/// so expressions like `target().isUnix()`, `target().hasFeature("avx2")`, `target().simdLanes(f32)`,
/// `info().isDebug()`, `target().os.family()`, and `define(str, "X").unwrapOr("dev")` fold directly in `#if`
/// and constants without invoking the VM.
pub fn eval_build_method(
    s: &Session,
    stages: &Stages,
    base: &CtValue,
    method: IdentifierId,
    args: &[CtValue],
) -> Result<Option<CtValue>, Stop> {
    let mname = s.stores.identifiers().get(method);

    // 1. Option methods (`isSome`, `isNone`, `unwrapOr`) on `define(...)` results
    if let Some(opt) = s.well_known.option {
        match base {
            CtValue::Variant { ty, index } if *ty == opt => {
                let Header::Enum(h) = header_of(s, stages, opt)? else {
                    return Err(Stop::Failed);
                };
                let (none_idx, some_idx) = option_variants(s, h)?;
                return match (mname, args) {
                    ("isSome", []) => Ok(Some(CtValue::Bool(*index == some_idx))),
                    ("isNone", []) => Ok(Some(CtValue::Bool(*index == none_idx))),
                    ("unwrapOr", [default]) if *index == none_idx => Ok(Some(default.clone())),
                    _ => Ok(None),
                };
            }
            CtValue::VariantOf { ty, index, payload } if *ty == opt => {
                let Header::Enum(h) = header_of(s, stages, opt)? else {
                    return Err(Stop::Failed);
                };
                let (none_idx, some_idx) = option_variants(s, h)?;
                return match (mname, args) {
                    ("isSome", []) => Ok(Some(CtValue::Bool(*index == some_idx))),
                    ("isNone", []) => Ok(Some(CtValue::Bool(*index == none_idx))),
                    ("unwrapOr", [_]) if *index == some_idx => Ok(payload.first().cloned()),
                    ("unwrapOr", [default]) if *index == none_idx => Ok(Some(default.clone())),
                    _ => Ok(None),
                };
            }
            _ => {}
        }
    }

    // 2. `Os.family()`
    if let CtValue::Variant { ty, index } = base
        && mname == "family"
        && args.is_empty()
        && s.well_known.target_current.is_some()
    {
        let schema = target_schema(s, stages)?;
        if *ty == schema.os.1 {
            let fam_ty = os_family_entity(s, stages, schema.entity)?;
            return Ok(Some(CtValue::Variant {
                ty: fam_ty,
                index: os_family_index(*index),
            }));
        }
    }

    // 3. `Target` and `BuildInfo` record methods
    let CtValue::Record(fields) = base else {
        return Ok(None);
    };

    if s.well_known.target_current.is_some()
        && matches!(
            mname,
            "family"
                | "isUnix"
                | "isApple"
                | "isBsd"
                | "isWindows"
                | "isWasm"
                | "isGpu"
                | "requiresLibc"
                | "isLittleEndian"
                | "hasFeature"
                | "simdLanes"
        )
    {
        let schema = target_schema(s, stages)?;
        if let (Some(arch_idx), Some(os_idx), Some(endian_idx)) = (
            record_variant_index(fields, schema.arch.0, schema.arch.1),
            record_variant_index(fields, schema.os.0, schema.os.1),
            record_variant_index(fields, schema.endian.0, schema.endian.1),
        ) {
            return match (mname, args) {
                ("family", []) => {
                    let fam_ty = os_family_entity(s, stages, schema.entity)?;
                    Ok(Some(CtValue::Variant {
                        ty: fam_ty,
                        index: target_family_index(arch_idx, os_idx),
                    }))
                }
                ("isUnix", []) => Ok(Some(CtValue::Bool(target_family_index(arch_idx, os_idx) == 0))),
                ("isApple", []) => Ok(Some(CtValue::Bool(
                    os_idx == OperatingSystem::MacOS.target_id()
                        || os_idx == OperatingSystem::Darwin.target_id()
                        || os_idx == OperatingSystem::IOS.target_id()
                        || os_idx == OperatingSystem::TvOS.target_id()
                        || os_idx == OperatingSystem::WatchOS.target_id()
                        || os_idx == OperatingSystem::VisionOS.target_id(),
                ))),
                ("isBsd", []) => Ok(Some(CtValue::Bool(
                    os_idx == OperatingSystem::FreeBSD.target_id()
                        || os_idx == OperatingSystem::OpenBSD.target_id()
                        || os_idx == OperatingSystem::NetBSD.target_id()
                        || os_idx == OperatingSystem::DragonFly.target_id(),
                ))),
                ("isWindows", []) => Ok(Some(CtValue::Bool(os_idx == OperatingSystem::Windows.target_id()))),
                ("isWasm", []) => Ok(Some(CtValue::Bool(
                    arch_idx == CpuArch::Wasm32 as u32 || arch_idx == CpuArch::Wasm64 as u32,
                ))),
                ("isGpu", []) => Ok(Some(CtValue::Bool(target_family_index(arch_idx, os_idx) == 3))),
                ("requiresLibc", []) => Ok(Some(CtValue::Bool(
                    os_idx == OperatingSystem::MacOS.target_id()
                        || os_idx == OperatingSystem::Darwin.target_id()
                        || os_idx == OperatingSystem::IOS.target_id()
                        || os_idx == OperatingSystem::TvOS.target_id()
                        || os_idx == OperatingSystem::WatchOS.target_id()
                        || os_idx == OperatingSystem::VisionOS.target_id()
                        || os_idx == OperatingSystem::OpenBSD.target_id()
                        || os_idx == OperatingSystem::Android.target_id(),
                ))),
                ("isLittleEndian", []) => Ok(Some(CtValue::Bool(endian_idx == 0))),
                ("hasFeature", [CtValue::Bytes(name)]) => {
                    let Ok(name) = std::str::from_utf8(name) else {
                        return Err(Stop::Failed);
                    };
                    let spec = spec_from_target_record(s, fields);
                    Ok(Some(CtValue::Bool(spec.has_feature(name))))
                }
                ("simdLanes", [CtValue::Type(elem_ty)]) => {
                    let spec = spec_from_target_record(s, fields);
                    Ok(Some(CtValue::Int(i128::from(simd_lanes(s, &spec, *elem_ty)))))
                }
                _ => Ok(None),
            };
        }
    }

    if s.well_known.target_build_info.is_some()
        && matches!(mname, "isDebug" | "isRelease" | "isProfile" | "isTest")
    {
        let schema = build_info_schema(s, stages)?;
        if let Some(mode_idx) = record_variant_index(fields, schema.mode.0, schema.mode.1) {
            return match (mname, args) {
                ("isDebug", []) => Ok(Some(CtValue::Bool(mode_idx == 0))),
                ("isRelease", []) => Ok(Some(CtValue::Bool(mode_idx == 1))),
                ("isProfile", []) => Ok(Some(CtValue::Bool(mode_idx == 2))),
                ("isTest", []) => Ok(Some(CtValue::Bool(mode_idx == 3))),
                _ => Ok(None),
            };
        }
    }

    Ok(None)
}

/// Records any unreached type headers needed to lower a `@compiler(Target.*)` call into `need`.
pub fn prewarm_target_binding(s: &Session, stages: &Stages, f: EntityId, need: &mut Vec<Key>) {
    let mut push = |key: Key| {
        if !need.contains(&key) {
            need.push(key);
        }
    };
    let wk = &s.well_known;
    let some = Some(f);
    if some == wk.target_current || some == wk.target_host {
        if let Err(Stop::Wait(k)) = target_schema(s, stages) {
            push(k);
        }
    } else if some == wk.target_build_info {
        if let Err(Stop::Wait(k)) = target_schema(s, stages) {
            push(k);
        }
        if let Err(Stop::Wait(k)) = build_info_schema(s, stages) {
            push(k);
        }
    } else if some == wk.target_define {
        if let Some(opt) = wk.option
            && let Err(Stop::Wait(k)) = header_of(s, stages, opt)
        {
            push(k);
        }
    }
}
