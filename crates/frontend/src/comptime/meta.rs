//! Schema-validated compile-time builders for the plain metadata structs in `core.syntax`,
//! `core.meta`, and `core.compiler` (`Span`, `Package`, `Signature`, `ParamDecl`, `Args`,
//! `Artifact`, `BuildResult`, `Output`, `Symbol`, and AST node descriptors).
//!
//! Each struct stores only O(1) cheap fields directly; expensive data (`Ir.text`,
//! `BuildResult.symbols`, `Signature.paramsType`, `CallNode.args`, `MemberNode.nameSpan`,
//! AST node spans) stays lazy behind methods.

use dark_lang_common::lexer::token_buffer::TokenIndex;
use dark_lang_common::value_store::IdentifierId;

use crate::comptime::fold::Stop;
use crate::comptime::value::CtValue;
use crate::ids::{EntityId, FileId};
use crate::session::Session;
use crate::types::header::{FnHeader, Header, Mode, Param, RecordHeader};
use crate::types::ty::Type;
use crate::units::{EntityStage, Stages, UnitId};

fn header_of<'a>(s: &'a Session, stages: &Stages, e: EntityId) -> Result<&'a Header, Stop> {
    let key = stages.key(UnitId::Entity(e), EntityStage::Header);
    match stages.status(key) {
        (true, _) => s.entities.header(e).ok_or(Stop::Failed),
        (false, true) => Err(Stop::Failed),
        (false, false) => Err(Stop::Wait(key)),
    }
}

fn record_header<'a>(s: &'a Session, stages: &Stages, e: EntityId) -> Result<&'a RecordHeader, Stop> {
    match header_of(s, stages, e)? {
        Header::Record(h) => Ok(h),
        _ => Err(Stop::Failed),
    }
}

fn find_field(s: &Session, h: &RecordHeader, name: &str) -> Result<(IdentifierId, crate::ids::TypeId), Stop> {
    let id = s.stores.identifiers().intern(name);
    h.fields
        .iter()
        .find(|f| f.name == id)
        .map(|f| (f.name, f.ty))
        .ok_or(Stop::Failed)
}

fn nominal_entity(s: &Session, ty: crate::ids::TypeId) -> Option<EntityId> {
    match s.types.get(ty) {
        Type::Nominal { entity, .. } => Some(*entity),
        _ => None,
    }
}

fn option_some(s: &Session, value: CtValue) -> Result<CtValue, Stop> {
    let opt = s.well_known.option.ok_or(Stop::Failed)?;
    Ok(s.ct_enum_payload(opt, s.common.some, [value]))
}

fn option_none(s: &Session) -> Result<CtValue, Stop> {
    let opt = s.well_known.option.ok_or(Stop::Failed)?;
    Ok(s.ct_enum_unit(opt, s.common.none))
}

/// Builds a `core.syntax.Span` (`{ file, line, col }`) value from explicit parts.
pub fn build_span(
    s: &Session,
    stages: &Stages,
    file: &str,
    line: u32,
    col: u32,
) -> Result<CtValue, Stop> {
    let entity = s.well_known.span.ok_or(Stop::Failed)?;
    let rh = record_header(s, stages, entity)?;
    let file_id = find_field(s, rh, "file")?.0;
    let line_id = find_field(s, rh, "line")?.0;
    let col_id = find_field(s, rh, "col")?.0;
    Ok(CtValue::Record(std::sync::Arc::from([
        (file_id, CtValue::Bytes(file.as_bytes().into())),
        (line_id, CtValue::Int(i128::from(line))),
        (col_id, CtValue::Int(i128::from(col))),
    ])))
}

/// Builds a `core.syntax.Span` lazily from a lexed `(FileId, TokenIndex)` using O(1) line/col lookup.
pub fn build_span_at_token(
    s: &Session,
    stages: &Stages,
    file: FileId,
    token: TokenIndex,
) -> Result<CtValue, Stop> {
    let src = s.sources.get(file);
    let tokens = src.lexed.get().ok_or(Stop::Failed)?;
    let line = tokens.get_line_number_from_token_index(token);
    let col = tokens.get_column_number(token);
    build_span(s, stages, src.text.id(), line, col)
}

/// Builds a `core.compiler.Args` (`{ raw }`) value from CLI argument strings.
pub fn build_args(s: &Session, stages: &Stages, raw_args: &[String]) -> Result<CtValue, Stop> {
    let entity = s.well_known.build.args.ok_or(Stop::Failed)?;
    let rh = record_header(s, stages, entity)?;
    let raw_id = find_field(s, rh, "raw")?.0;
    let items: Box<[CtValue]> = raw_args
        .iter()
        .map(|arg| CtValue::Bytes(arg.as_bytes().into()))
        .collect();
    Ok(CtValue::Record(std::sync::Arc::from([(raw_id, CtValue::Array(items.into()))])))
}

/// Builds a `core.compiler.Artifact` (`{ path, target, size }`) value.
pub fn build_artifact(
    s: &Session,
    stages: &Stages,
    path: &str,
    target: &str,
    size: u64,
) -> Result<CtValue, Stop> {
    let entity = s.well_known.build.artifact.ok_or(Stop::Failed)?;
    let rh = record_header(s, stages, entity)?;
    let path_id = find_field(s, rh, "path")?.0;
    let target_id = find_field(s, rh, "target")?.0;
    let size_id = find_field(s, rh, "size")?.0;
    Ok(CtValue::Record(std::sync::Arc::from([
        (path_id, CtValue::Bytes(path.as_bytes().into())),
        (target_id, CtValue::Bytes(target.as_bytes().into())),
        (size_id, CtValue::Int(i128::from(size))),
    ])))
}

/// Builds a `core.compiler.BuildResult` (`{ ok, artifacts, errors, workspace }`) value.
///
/// Linker/binary symbols are intentionally omitted here and queried lazily via `BuildResult.symbols()`.
pub fn build_result(
    s: &Session,
    stages: &Stages,
    ok: bool,
    artifacts: Vec<CtValue>,
    errors: Vec<CtValue>,
    workspace: u32,
) -> Result<CtValue, Stop> {
    let entity = s.well_known.build.result.ok_or(Stop::Failed)?;
    let rh = record_header(s, stages, entity)?;
    let ok_id = find_field(s, rh, "ok")?.0;
    let artifacts_id = find_field(s, rh, "artifacts")?.0;
    let errors_id = find_field(s, rh, "errors")?.0;
    let workspace_id = find_field(s, rh, "workspace")?.0;
    Ok(CtValue::Record(std::sync::Arc::from([
        (ok_id, CtValue::Bool(ok)),
        (artifacts_id, CtValue::Array(artifacts.into())),
        (errors_id, CtValue::Array(errors.into())),
        (workspace_id, CtValue::Int(i128::from(workspace))),
    ])))
}

/// Builds a `core.meta.Package` (`{ name, path, license, grants, usedAt }`) value.
pub fn build_package(
    s: &Session,
    stages: &Stages,
    name: &str,
    path: &str,
    license: &str,
    grants: Vec<CtValue>,
    used_at: Option<CtValue>,
) -> Result<CtValue, Stop> {
    let entity = s.well_known.meta.package.ok_or(Stop::Failed)?;
    let rh = record_header(s, stages, entity)?;
    let name_id = find_field(s, rh, "name")?.0;
    let path_id = find_field(s, rh, "path")?.0;
    let license_id = find_field(s, rh, "license")?.0;
    let grants_id = find_field(s, rh, "grants")?.0;
    let used_at_id = find_field(s, rh, "usedAt")?.0;
    let used_at_val = match used_at {
        Some(span) => option_some(s, span)?,
        None => option_none(s)?,
    };
    Ok(CtValue::Record(std::sync::Arc::from([
        (name_id, CtValue::Bytes(name.as_bytes().into())),
        (path_id, CtValue::Bytes(path.as_bytes().into())),
        (license_id, CtValue::Bytes(license.as_bytes().into())),
        (grants_id, CtValue::Array(grants.into())),
        (used_at_id, used_at_val),
    ])))
}

/// Builds a `core.meta.ParamDecl` (`{ name, ident, type, mode, isComptime, isVariadic, defaultCode, whereClause, bound }`)
/// directly from parts.
#[allow(clippy::too_many_arguments)]
pub fn build_param_decl_parts(
    s: &Session,
    stages: &Stages,
    owner_file: FileId,
    name: IdentifierId,
    ty: crate::ids::TypeId,
    mode: Mode,
    is_comptime: bool,
    is_variadic: bool,
    default_node: Option<(FileId, crate::syntax::NodeId)>,
    where_node: Option<(FileId, crate::syntax::NodeId)>,
    bound: Option<EntityId>,
) -> Result<CtValue, Stop> {
    let entity = s.well_known.meta.param_decl.ok_or(Stop::Failed)?;
    let rh = record_header(s, stages, entity)?;
    let name_id = find_field(s, rh, "name")?.0;
    let ident_id = find_field(s, rh, "ident")?.0;
    let type_id = find_field(s, rh, "type")?.0;
    let (mode_id, mode_ty) = find_field(s, rh, "mode")?;
    let is_ct_id = find_field(s, rh, "isComptime")?.0;
    let is_var_id = find_field(s, rh, "isVariadic")?.0;
    let def_id = find_field(s, rh, "defaultCode")?.0;
    let where_id = find_field(s, rh, "whereClause")?.0;
    let bound_id = find_field(s, rh, "bound")?.0;
    let mode_enum = nominal_entity(s, mode_ty).ok_or(Stop::Failed)?;
    let _ = header_of(s, stages, mode_enum)?;
    let mode_idx = match mode {
        Mode::Default | Mode::In => 0,
        Mode::Inout => 1,
        Mode::Out => 2,
        Mode::Move => 3,
    };
    let name_str = s.stores.identifiers().get(name);
    let _ = owner_file;
    let def_val = match default_node {
        Some((f, n)) => option_some(
            s,
            CtValue::Code(Box::new(super::value::CtCode::Node { file: f, node: n })),
        )?,
        None => option_none(s)?,
    };
    let where_val = match where_node {
        Some((f, n)) => option_some(
            s,
            CtValue::Code(Box::new(super::value::CtCode::Node { file: f, node: n })),
        )?,
        None => option_none(s)?,
    };
    let bound_val = match bound.and_then(|b| s.entities.get(b).name) {
        Some(bid) => option_some(s, CtValue::Bytes(s.stores.identifiers().get(bid).as_bytes().into()))?,
        None => option_none(s)?,
    };
    Ok(CtValue::Record(std::sync::Arc::from([
        (name_id, CtValue::Bytes(name_str.as_bytes().into())),
        (ident_id, CtValue::Ident(name)),
        (type_id, CtValue::Type(ty)),
        (mode_id, CtValue::Variant { ty: mode_enum, index: mode_idx }),
        (is_ct_id, CtValue::Bool(is_comptime)),
        (is_var_id, CtValue::Bool(is_variadic)),
        (def_id, def_val),
        (where_id, where_val),
        (bound_id, bound_val),
    ])))
}

/// Builds a `core.meta.ParamDecl` directly from a [`Param`].
pub fn build_param_decl(s: &Session, stages: &Stages, owner_file: FileId, param: &Param) -> Result<CtValue, Stop> {
    let default_node = param.default.map(|n| (param.default_file.unwrap_or(owner_file), n));
    build_param_decl_parts(
        s,
        stages,
        owner_file,
        param.name,
        param.ty,
        param.mode,
        param.kind != crate::types::header::ParamKind::Run,
        param.variadic.is_some(),
        default_node,
        None,
        param.bound,
    )
}

/// Builds a `core.meta.Signature` (`{ params, resultType }`) directly from a [`FnHeader`]
/// without interning a synthetic tuple type (`paramsType` is lazy).
pub fn build_signature(s: &Session, stages: &Stages, owner_file: FileId, fh: &FnHeader) -> Result<CtValue, Stop> {
    let entity = s.well_known.meta.signature.ok_or(Stop::Failed)?;
    let rh = record_header(s, stages, entity)?;
    let params_id = find_field(s, rh, "params")?.0;
    let result_id = find_field(s, rh, "resultType")?.0;
    let mut params = Vec::with_capacity(fh.params.len());
    for p in &fh.params {
        params.push(build_param_decl(s, stages, owner_file, p)?);
    }
    let result_ty = fh.result.unwrap_or_else(|| s.types.unit());
    Ok(CtValue::Record(std::sync::Arc::from([
        (params_id, CtValue::Array(params.into())),
        (result_id, CtValue::Type(result_ty)),
    ])))
}

/// Builds a `core.meta.Output` (`{ target, symbols }`) value.
pub fn build_output(
    s: &Session,
    stages: &Stages,
    target: &str,
    symbols: Vec<CtValue>,
) -> Result<CtValue, Stop> {
    let entity = s.well_known.meta.output.ok_or(Stop::Failed)?;
    let rh = record_header(s, stages, entity)?;
    let target_id = find_field(s, rh, "target")?.0;
    let symbols_id = find_field(s, rh, "symbols")?.0;
    Ok(CtValue::Record(std::sync::Arc::from([
        (target_id, CtValue::Bytes(target.as_bytes().into())),
        (symbols_id, CtValue::Array(symbols.into())),
    ])))
}

/// Verifies that every updated `@compiler(...)` metadata/build struct resolves to a plain
/// (non-opaque, non-`.comptime`) struct with the exact expected cheap fields, and that `Meta.Ir`
/// remains opaque so DIL IR is formatted lazily.
pub fn verify_struct_schemas(s: &Session, stages: &Stages) -> Result<(), Stop> {
    let c = &s.common;
    let check_plain = |entity: Option<EntityId>, expected_fields: &[&str]| -> Result<(), Stop> {
        let e = entity.ok_or(Stop::Failed)?;
        let rh = record_header(s, stages, e)?;
        if rh.variant == Some(c.opaque) || rh.variant == Some(c.comptime) {
            return Err(Stop::Failed);
        }
        if rh.fields.len() != expected_fields.len() {
            return Err(Stop::Failed);
        }
        let ids = s.stores.identifiers();
        for (f, &expected) in rh.fields.iter().zip(expected_fields.iter()) {
            if ids.get(f.name) != expected {
                return Err(Stop::Failed);
            }
        }
        Ok(())
    };

    let wk = &s.well_known;
    check_plain(wk.span, &["file", "line", "col"])?;
    check_plain(wk.build.args, &["raw"])?;
    check_plain(wk.build.artifact, &["path", "target", "size"])?;
    check_plain(wk.build.result, &["ok", "artifacts", "errors", "workspace"])?;
    check_plain(wk.meta.package, &["name", "path", "license", "grants", "usedAt"])?;
    check_plain(wk.meta.declared, &["decl", "code"])?;
    check_plain(wk.meta.lowered, &["decl", "ir"])?;
    check_plain(wk.meta.missing, &["name", "owner", "span", "package"])?;
    check_plain(wk.meta.diagnostic, &["kind", "code", "level", "message", "span", "name", "owner", "package"])?;
    check_plain(wk.meta.output, &["target", "symbols"])?;
    check_plain(wk.meta.signature, &["params", "resultType"])?;
    check_plain(
        wk.meta.param_decl,
        &["name", "ident", "type", "mode", "isComptime", "isVariadic", "defaultCode", "whereClause", "bound"],
    )?;
    check_plain(wk.meta.local, &["name", "ident", "type", "code"])?;
    check_plain(wk.meta.call_node, &["target", "type", "code"])?;
    check_plain(wk.meta.member_node, &["owner", "name", "base", "code"])?;
    check_plain(wk.meta.assign_node, &["target", "value", "code"])?;
    check_plain(wk.meta.binary_node, &["op", "lhs", "rhs", "type", "code"])?;
    check_plain(wk.meta.unary_node, &["op", "operand", "type", "code"])?;
    check_plain(wk.meta.literal_node, &["type", "code"])?;
    check_plain(wk.meta.name_node, &["target", "local", "type", "code"])?;
    check_plain(wk.meta.block_node, &["code"])?;
    check_plain(wk.meta.other_node, &["type", "code"])?;

    // `Meta.Ir` must stay opaque so DIL IR text is formatted lazily via `Ir.text()`.
    let ir_entity = wk.meta.ir.ok_or(Stop::Failed)?;
    let ir_rh = record_header(s, stages, ir_entity)?;
    if ir_rh.variant != Some(c.opaque) {
        return Err(Stop::Failed);
    }
    Ok(())
}
