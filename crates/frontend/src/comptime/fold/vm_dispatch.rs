//! DIL VM dispatch, runtime-type checks, and builtin comptime calls.

use super::*;

impl<'a> Folder<'a> {
    /// Attempts to execute a concrete runtime-typed function call directly on the session DIL VM instead of
    /// interpreting its AST in `Folder`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn try_run_on_vm(
        &mut self,
        env: &Env,
        n: NodeId,
        f: EntityId,
        h: &crate::types::header::FnHeader,
        param_tys: &[Option<TypeId>],
        values: &[CtValue],
        ext_args: &[CtValue],
        ret_ty: TypeId,
    ) -> Result<Option<(CtValue, bool)>, Stop> {
        self.try_run_on_vm_with_nested(env, n, f, h, param_tys, values, ext_args, &[], ret_ty)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn try_run_on_vm_with_nested(
        &mut self,
        env: &Env,
        n: NodeId,
        f: EntityId,
        h: &crate::types::header::FnHeader,
        param_tys: &[Option<TypeId>],
        values: &[CtValue],
        ext_args: &[CtValue],
        nested_binder_tys: &[Option<TypeId>],
        ret_ty: TypeId,
    ) -> Result<Option<(CtValue, bool)>, Stop> {
        use crate::types::header::{Mode, ParamKind};
        use crate::units::entity::{Flavour, InstanceOf};

        let fn_entity = *self.s.entities.get(f);
        if !matches!(
            fn_entity.kind,
            EntityKind::Function(
                Flavour::Plain | Flavour::Op | Flavour::Suffix | Flavour::Prefix | Flavour::Ir
            )
        ) {
            return Ok(None);
        }
        if h.extern_.is_some()
            || (!h.nested_binders.is_empty() && nested_binder_tys.len() != h.nested_binders.len())
            || matches!(h.result_mode, Mode::Inout)
        {
            return Ok(None);
        }
        let type_ty = self.s.types.type_type();
        let has_run_param = h
            .params
            .iter()
            .any(|p| matches!(p.kind, ParamKind::Run | ParamKind::Pack));
        let has_type_param = h
            .params
            .iter()
            .any(|p| matches!(p.kind, ParamKind::Const | ParamKind::Bake) && p.ty == type_ty);
        // Keep `core`'s type constructors (`SInt`, `UInt`, `Float`, `Mask`, ...) and type
        // predicates/queries (`Signed`, `Unsigned`, `Base`, `Integer`, `LosslessFloat`, ...)
        // on the zero-lowering bootstrap path structurally, with no hardcoded name list.
        let in_core = self.s.workspace.core == Some(self.s.sources.get(fn_entity.file).package);
        let takes_or_returns_type =
            h.result == Some(type_ty) || h.params.iter().any(|p| p.ty == type_ty);
        if in_core && ((h.body.is_some() && takes_or_returns_type) || (!has_run_param && has_type_param)) {
            return Ok(None);
        }
        if ext_args.iter().any(|a| match a {
            CtValue::Param { .. } => true,
            CtValue::Type(t) => self.s.types.is_open(*t),
            CtValue::Array(items) | CtValue::Tuple(items) => {
                items.iter().any(|x| self.is_generic(x))
            }
            _ => false,
        }) {
            return Ok(None);
        }
        if !self.is_vm_runtime_type(ret_ty)? {
            return Ok(None);
        }
        let mut has_type_binder = false;
        let mut binders: Vec<Option<TypeId>> = Vec::with_capacity(h.params.len());
        let mut const_binders: Vec<(u16, CtValue)> = Vec::new();
        for (i, p) in h.params.iter().enumerate() {
            let Some(val) = values.get(i) else {
                return Ok(None);
            };
            match p.kind {
                ParamKind::Run | ParamKind::Pack => {
                    if matches!(p.mode, Mode::Inout | Mode::Out) && !env.vars.is_empty() {
                        return Ok(None);
                    }
                    if let Some(crate::types::header::Variadic::Inferred { count_binder, .. }) =
                        p.variadic
                    {
                        let CtValue::Array(items) = val else {
                            return Ok(None);
                        };
                        const_binders.push((count_binder, CtValue::Int(items.len() as i128)));
                    }
                    let Some(pty) = param_tys.get(i).copied().flatten() else {
                        return Ok(None);
                    };
                    if !self.is_vm_runtime_type(pty)? {
                        return Ok(None);
                    }
                    if p.binder.is_some() {
                        has_type_binder = true;
                        binders.push(Some(pty));
                    } else {
                        binders.push(None);
                    }
                }
                ParamKind::Const | ParamKind::Bake => {
                    if p.value_match.is_some() {
                        binders.push(None);
                    } else if p.ty == type_ty {
                        let CtValue::Type(t) = *val else {
                            return Ok(None);
                        };
                        if self.s.types.is_open(t) {
                            return Ok(None);
                        }
                        has_type_binder = true;
                        binders.push(Some(t));
                    } else {
                        if matches!(val, CtValue::Param { .. }) {
                            return Ok(None);
                        }
                        binders.push(None);
                        const_binders.push((i as u16, val.clone()));
                    }
                }
            }
        }
        if !nested_binder_tys.is_empty() {
            for &nt in nested_binder_tys {
                if let Some(t) = nt {
                    if self.s.types.is_open(t) {
                        return Ok(None);
                    }
                    has_type_binder = true;
                }
                binders.push(nt);
            }
        }
        let binders_box: Box<[Option<TypeId>]> = if has_type_binder {
            binders.into_boxed_slice()
        } else {
            Box::new([])
        };
        let const_binders_box: Box<[(u16, CtValue)]> = const_binders.into_boxed_slice();
        let ext_box: Box<[CtValue]> = ext_args.into();
        let target = if binders_box.is_empty() && const_binders_box.is_empty() && ext_box.is_empty()
        {
            f
        } else {
            let of = InstanceOf {
                f,
                binders: binders_box,
                const_binders: const_binders_box,
                ext: ext_box,
                run: None,
            };
            self.s
                .entities
                .get_or_create_instance(self.stages, of, fn_entity)
        };
        match self
            .stages
            .check_stage(UnitId::Entity(target), EntityStage::Runnable)
        {
            Ok(()) => {}
            Err(Some(key)) => return Err(Stop::Wait(key)),
            Err(None) => return Ok(None),
        }
        // Ensure any top-level function arguments passed into the VM are also lowered and loaded.
        let mut fn_work: Vec<&CtValue> = values.iter().collect();
        while let Some(v) = fn_work.pop() {
            match v {
                CtValue::Function(fn_ent)
                    if matches!(self.s.entities.get(*fn_ent).kind, EntityKind::Function(_) | EntityKind::Instance) =>
                {
                    match self
                        .stages
                        .check_stage(UnitId::Entity(*fn_ent), EntityStage::Runnable)
                    {
                        Ok(()) => {}
                        Err(Some(key)) => return Err(Stop::Wait(key)),
                        Err(None) => return Ok(None),
                    }
                }
                CtValue::Tuple(items) | CtValue::Array(items) | CtValue::VariantOf { payload: items, .. } => {
                    fn_work.extend(items.iter());
                }
                CtValue::Vector(items) => fn_work.extend(items.iter()),
                CtValue::Record(fields) => fn_work.extend(fields.iter().map(|(_, fv)| fv)),
                _ => {}
            }
        }
        let entry = self
            .s
            .vm
            .loaded()
            .fn_entries
            .get(&target)
            .map(|e| e.clone());
        let Some(entry) = entry else {
            return Ok(None);
        };
        let call_at = self.tree(env.file).span(n).start_index();
        match crate::comptime::run::call_loaded_fn(
            self.s,
            self.stages,
            f,
            h,
            &entry,
            param_tys,
            values,
            ret_ty,
            env.file,
            call_at,
        ) {
            Ok((v, emitted)) => {
                let no_diags = emitted.is_empty();
                self.emitted_diags.extend(emitted);
                Ok(Some((v, entry.pure && no_diags)))
            }
            Err(crate::comptime::run::CallError::Wait(key)) => Err(Stop::Wait(key)),
            Err(crate::comptime::run::CallError::Generic) => Err(Stop::Generic),
            Err(crate::comptime::run::CallError::VmTrap(msg, _)) => {
                self.fail(env, n, Problem::ComptimeFailed(msg))?;
                unreachable!()
            }
            Err(crate::comptime::run::CallError::Marshal(_)) => Ok(None),
        }
    }

    /// Returns the cached compile-time `TypeDetail` `CtValue` for `target_ty`, building and caching it once per `TypeId`.
    pub(super) fn cached_type_detail_ct(&self, target_ty: TypeId) -> Result<Option<CtValue>, Stop> {
        use crate::types::layout::SizeStop;
        if let Some(hit) = self.s.type_detail_ct.get(&target_ty) {
            return Ok(hit.clone());
        }
        let detail_opt = match crate::lower::typeinfo::build_type_detail_ct(
            self.s,
            self.stages,
            target_ty,
            |child_ty| {
                Ok(CtValue::Ptr(crate::comptime::value::CtPtr::Value(
                    std::sync::Arc::new(CtValue::Type(child_ty)),
                )))
            },
        ) {
            Ok(v) => v,
            Err(SizeStop::Wait(k)) => return Err(Stop::Wait(k)),
            Err(_) => return Err(Stop::Failed),
        };
        self.s.type_detail_ct.insert(target_ty, detail_opt.clone());
        Ok(detail_opt)
    }

    /// Folds `T.Info.record()` and `T.Info.variants()` directly from `build_type_detail_ct`,
    /// returning `Option(RecordInfo)` / `Option(VariantsInfo)` without constructing a full `TypeInfo` blob.
    pub(super) fn try_type_info_method(
        &mut self,
        env: &Env,
        info_node: NodeId,
        method_name: IdentifierId,
    ) -> Result<Option<CtValue>, Stop> {
        let mname = self.text(method_name);
        let (variant_want, payload_struct) = match mname {
            "record" => ("record", "RecordInfo"),
            "variants" => ("variants", "VariantsInfo"),
            _ => return Ok(None),
        };
        let tree = self.tree(env.file);
        let c = &self.s.common;
        let tok_ident = |node: NodeId| -> Option<IdentifierId> {
            let tok = tree.token(node)?;
            matches!(
                self.tokens(env.file).get_kind(tok),
                Tok::Identifier | Tok::RawIdentifier
            )
            .then(|| self.tokens(env.file).get_identifier(tok))
        };
        let ty_node = match tree.kind(info_node) {
            K::Member if tok_ident(tree.child(info_node, 1)) == Some(c.info) => tree.child(info_node, 0),
            K::Call => {
                let callee = tree.child(info_node, 0);
                let mut args = tree.nodes(info_node).skip(1);
                let (Some(lookup), Some(arg), None) = (self.s.well_known.type_info, args.next(), args.next()) else {
                    return Ok(None);
                };
                if tree.kind(callee) != K::Name || tok_ident(callee) != self.s.entities.get(lookup).name {
                    return Ok(None);
                }
                if !matches!(self.fold(env, callee)?, CtValue::Function(f) if f == lookup) {
                    return Ok(None);
                }
                arg
            }
            _ => return Ok(None),
        };
        let CtValue::Type(target_ty) = self.fold(env, ty_node)? else {
            return Ok(None);
        };
        if self.s.types.has_param(target_ty)
            || matches!(
                self.s.types.get(target_ty),
                Type::Dependent { .. } | Type::Deferred
            )
        {
            if self.generic {
                return Err(Stop::Generic);
            }
            return Err(Stop::Failed);
        }
        let Some(opt_ent) = self.s.well_known.option else {
            return Err(Stop::Failed);
        };
        let detail_opt = self.cached_type_detail_ct(target_ty)?;
        let (none_idx, some_idx) = match self.header(opt_ent)? {
            Header::Enum(eh) => {
                let none = eh
                    .variants
                    .iter()
                    .position(|v| self.s.stores.identifiers().get(v.name) == "none")
                    .unwrap_or(0) as u32;
                let some = eh
                    .variants
                    .iter()
                    .position(|v| self.s.stores.identifiers().get(v.name) == "some")
                    .unwrap_or(1) as u32;
                (none, some)
            }
            _ => (0, 1),
        };
        if let Some(payload_ent) = crate::lower::typeinfo::reflection_entity(self.s, payload_struct) {
            let pty = self.s.entities.nominal_type(payload_ent, &self.s.types);
            self.last_expr_ty = Some(self.s.types.intern(Type::Nominal {
                entity: opt_ent,
                args: Box::new([CtValue::Type(pty)]),
            }));
        }
        if let Some(CtValue::VariantOf { ty, index, payload }) = detail_opt
            && let Some(Header::Enum(eh)) = self.s.entities.header(ty)
            && eh.variants.get(index as usize).is_some_and(|v| self.s.stores.identifiers().get(v.name) == variant_want)
            && let Some(inner) = payload.first()
        {
            return Ok(Some(CtValue::VariantOf {
                ty: opt_ent,
                index: some_idx,
                payload: std::sync::Arc::from([inner.clone()]),
            }));
        }
        Ok(Some(CtValue::Variant { ty: opt_ent, index: none_idx }))
    }

    /// Folds `T.Info.{size, align, bits, lanes, kind, format, name}` and `T.Info.flags.*`
    /// directly from `type_prim_info` / the cached `TypeSummary` in O(1) with zero blob construction.
    pub(super) fn try_type_info_field(
        &mut self,
        env: &Env,
        _n: NodeId,
        base_node: NodeId,
        fname: IdentifierId,
    ) -> Result<Option<CtValue>, Stop> {
        use crate::types::layout::{SizeStop, TypeFlags, type_prim_info, type_summary};
        let c = &self.s.common;
        let is_direct = fname == c.size
            || fname == c.align
            || fname == c.bits
            || fname == c.lanes
            || fname == c.kind
            || fname == c.format
            || fname == c.name
            || fname == c.detail;
        let is_flag = fname == c.copy
            || fname == c.needs_drop
            || fname == c.zero_valid
            || fname == c.no_padding
            || fname == c.all_bits_valid
            || fname == c.sized
            || fname == c.pinned
            || fname == c.signed
            || fname == c.scalable
            || fname == c.is_packed
            || fname == c.is_transparent
            || fname == c.comptime_only
            || fname == c.explicit_drop;
        if !is_direct && !is_flag {
            return Ok(None);
        }
        let tree = self.tree(env.file);
        let tok_ident = |node: NodeId| -> Option<IdentifierId> {
            let tok = tree.token(node)?;
            matches!(
                self.tokens(env.file).get_kind(tok),
                Tok::Identifier | Tok::RawIdentifier
            )
            .then(|| self.tokens(env.file).get_identifier(tok))
        };
        let info_node = if is_direct {
            base_node
        } else {
            if tree.kind(base_node) != K::Member
                || tok_ident(tree.child(base_node, 1)) != Some(c.flags)
            {
                return Ok(None);
            }
            tree.child(base_node, 0)
        };
        let ty_node = match tree.kind(info_node) {
            K::Member if tok_ident(tree.child(info_node, 1)) == Some(c.info) => tree.child(info_node, 0),
            // `typeInfo(T)` is `T.Info` written as a call
            K::Call => {
                let callee = tree.child(info_node, 0);
                let mut args = tree.nodes(info_node).skip(1);
                let (Some(lookup), Some(arg), None) = (self.s.well_known.type_info, args.next(), args.next()) else {
                    return Ok(None);
                };
                // (the name first: folding any other callee here would report its problems twice)
                if tree.kind(callee) != K::Name || tok_ident(callee) != self.s.entities.get(lookup).name {
                    return Ok(None);
                }
                if !matches!(self.fold(env, callee)?, CtValue::Function(f) if f == lookup) {
                    return Ok(None);
                }
                arg
            }
            _ => return Ok(None),
        };
        let CtValue::Type(target_ty) = self.fold(env, ty_node)? else {
            return Ok(None);
        };
        if self.s.types.has_param(target_ty)
            || matches!(
                self.s.types.get(target_ty),
                Type::Dependent { .. } | Type::Deferred
            )
        {
            if self.generic {
                return Err(Stop::Generic);
            }
            return Err(Stop::Failed);
        }

        // Fast path: name, detail & primitive fields.
        if fname == c.detail {
            let Some(opt_ent) = self.s.well_known.option else {
                return Err(Stop::Failed);
            };
            let detail_opt = self.cached_type_detail_ct(target_ty)?;
            let (none_idx, some_idx) = match self.s.entities.header(opt_ent) {
                Some(Header::Enum(eh)) => {
                    let none = eh
                        .variants
                        .iter()
                        .position(|v| self.s.stores.identifiers().get(v.name) == "none")
                        .unwrap_or(0) as u32;
                    let some = eh
                        .variants
                        .iter()
                        .position(|v| self.s.stores.identifiers().get(v.name) == "some")
                        .unwrap_or(1) as u32;
                    (none, some)
                }
                _ => (0, 1),
            };
            if let Some(detail_ent) = crate::lower::typeinfo::reflection_entity(self.s, "TypeDetail")
                && let Some(ptr_ent) = self.s.well_known.ptr
            {
                let dty = self.s.entities.nominal_type(detail_ent, &self.s.types);
                let pty = self.s.types.intern(Type::Nominal {
                    entity: ptr_ent,
                    args: Box::new([CtValue::Type(dty)]),
                });
                self.last_expr_ty = Some(self.s.types.intern(Type::Nominal {
                    entity: opt_ent,
                    args: Box::new([CtValue::Type(pty)]),
                }));
            }
            return Ok(Some(match detail_opt {
                Some(dval) => CtValue::VariantOf {
                    ty: opt_ent,
                    index: some_idx,
                    payload: std::sync::Arc::from([CtValue::Ptr(crate::comptime::value::CtPtr::Value(
                        std::sync::Arc::new(dval),
                    ))]),
                },
                None => CtValue::Variant { ty: opt_ent, index: none_idx },
            }));
        }
        if fname == c.name {
            let display = crate::types::display::name(self.s, target_ty);
            if let Some(wk) = self.s.well_known.default_string
                && let Some(Header::Constant(CtValue::Type(str_ty))) = self.s.entities.header(wk)
            {
                self.last_expr_ty = Some(*str_ty);
            }
            return Ok(Some(CtValue::Bytes(std::sync::Arc::from(display.as_bytes()))));
        }
        if fname == c.bits
            || fname == c.lanes
            || fname == c.kind
            || fname == c.format
            || fname == c.signed
            || fname == c.scalable
        {
            let p = type_prim_info(self.s, target_ty);
            if fname == c.bits {
                self.last_expr_ty = Some(self.s.types.intern(Type::Index { signed: false }));
                return Ok(Some(CtValue::Int(i128::from(p.bits))));
            }
            if fname == c.lanes {
                self.last_expr_ty = Some(self.s.types.intern(Type::Index { signed: false }));
                return Ok(Some(CtValue::Int(i128::from(p.lanes))));
            }
            if fname == c.signed {
                self.last_expr_ty = Some(self.s.types.intern(Type::Mask { lanes: 1, scalable: false }));
                return Ok(Some(CtValue::Bool(p.signed)));
            }
            if fname == c.scalable {
                self.last_expr_ty = Some(self.s.types.intern(Type::Mask { lanes: 1, scalable: false }));
                return Ok(Some(CtValue::Bool(p.scalable)));
            }
            if fname == c.kind {
                if let Some(tk) = self.s.well_known.type_kind {
                    self.last_expr_ty = Some(self.s.entities.nominal_type(tk, &self.s.types));
                    return Ok(Some(CtValue::Variant {
                        ty: tk,
                        index: u32::from(p.kind as u8),
                    }));
                }
                return Err(Stop::Failed);
            }
            // `fname == c.format`
            let fmt_id = match p.format {
                0 => c.f16,
                1 => c.bf16,
                2 => c.f32,
                3 => c.f64,
                _ => c.f128,
            };
            if let Some(ff) = self.s.well_known.float_format {
                self.last_expr_ty = Some(self.s.entities.nominal_type(ff, &self.s.types));
                return Ok(Some(CtValue::Variant {
                    ty: ff,
                    index: u32::from(p.format),
                }));
            }
            return Ok(Some(CtValue::Member(fmt_id)));
        }

        // Cached O(1) `TypeSummary` lookup for layout, alignment, hash id, and all remaining flags.
        let summary = match type_summary(self.s, self.stages, target_ty) {
            Ok(s) => s,
            Err(SizeStop::Wait(k)) => return Err(Stop::Wait(k)),
            Err(_) => return Err(Stop::Failed),
        };
        if (fname == c.size || fname == c.align) && !summary.flags.contains(TypeFlags::SIZED) {
            return Err(Stop::Failed);
        }
        if fname == c.size {
            self.last_expr_ty = Some(self.s.types.intern(Type::Index { signed: false }));
            return Ok(Some(CtValue::Int(i128::from(summary.size))));
        }
        if fname == c.align {
            if let Some(align_ent) = self.s.well_known.align_ty {
                self.last_expr_ty = Some(self.s.entities.nominal_type(align_ent, &self.s.types));
            }
            return Ok(Some(CtValue::Record(std::sync::Arc::from([(
                c.log2,
                CtValue::Int(i128::from(summary.align_log2)),
            )]))));
        }
        self.last_expr_ty = Some(self.s.types.intern(Type::Mask {
            lanes: 1,
            scalable: false,
        }));
        let flag = if fname == c.copy {
            TypeFlags::COPY
        } else if fname == c.needs_drop {
            TypeFlags::NEEDS_DROP
        } else if fname == c.zero_valid {
            TypeFlags::ZERO_VALID
        } else if fname == c.no_padding {
            TypeFlags::NO_PADDING
        } else if fname == c.all_bits_valid {
            TypeFlags::ALL_BITS_VALID
        } else if fname == c.sized {
            TypeFlags::SIZED
        } else if fname == c.pinned {
            TypeFlags::PINNED
        } else if fname == c.is_packed {
            TypeFlags::IS_PACKED
        } else if fname == c.is_transparent {
            TypeFlags::IS_TRANSPARENT
        } else if fname == c.explicit_drop {
            TypeFlags::EXPLICIT_DROP
        } else {
            TypeFlags::COMPTIME_ONLY
        };
        Ok(Some(CtValue::Bool(summary.flags.contains(flag))))
    }

    /// Whether `ty` is a concrete runtime-representable type that can be marshaled across the DIL VM boundary.
    pub(super) fn is_vm_runtime_type(&mut self, root: TypeId) -> Result<bool, Stop> {
        // Zero-allocation fast path for primitive/leaf types (the common case for params and returns).
        match self.s.types.get(root) {
            Type::Int { .. }
            | Type::Index { .. }
            | Type::Mask { .. }
            | Type::Float { .. }
            | Type::Type
            | Type::Unit
            | Type::Never
            | Type::Fn { .. } => return Ok(true),
            Type::Ptr { pointee } => return Ok(!self.s.types.is_open(*pointee)),
            _ => {}
        }
        let mut seen = SmallVec::<[TypeId; 16]>::new();
        let mut work = SmallVec::<[TypeId; 8]>::new();
        work.push(root);
        while let Some(ty) = work.pop() {
            if seen.contains(&ty) {
                continue;
            }
            seen.push(ty);
            match self.s.types.get(ty).clone() {
                Type::Int { .. }
                | Type::Index { .. }
                | Type::Mask { .. }
                | Type::Float { .. }
                | Type::Type
                | Type::Unit
                | Type::Never
                | Type::Fn { .. } => {}
                Type::SomeFn { owner, closure, .. } => {
                    let Some(caps) = self.s.closure_captures.get(&(owner, closure)) else {
                        let body_key = self.stages.key(UnitId::Entity(owner), EntityStage::Body);
                        match self.stages.status(body_key) {
                            (false, false) => return Err(Stop::Wait(body_key)),
                            _ => return Ok(false),
                        }
                    };
                    let caps = caps.clone();
                    for cap in caps.iter() {
                        if !cap.by_val {
                            return Ok(false);
                        }
                        work.push(cap.ty);
                    }
                }
                Type::Within { base, .. } => work.push(base),
                Type::Tuple { elems, .. } => work.extend(elems.iter().copied()),
                Type::Array { elem, len } => {
                    if !matches!(len, CtValue::Int(_)) {
                        return Ok(false);
                    }
                    work.push(elem);
                }
                Type::Ptr { pointee } => {
                    // Any concrete pointer is a 64-bit address in DIL VM; only reject open/generic pointees.
                    if self.s.types.is_open(pointee) {
                        return Ok(false);
                    }
                }
                Type::MemRef { elem, .. } => work.push(elem),
                Type::Nominal { entity, args } => {
                    if self.s.types.has_param(ty) {
                        return Ok(false);
                    }
                    if let Some(wk) = self.s.well_known.default_string
                        && let Some(Header::Constant(CtValue::Type(str_ty))) =
                            self.s.entities.header(wk)
                        && *str_ty == ty
                    {
                        continue;
                    }
                    if Some(entity) == self.s.well_known.slice {
                        match args.first() {
                            Some(CtValue::Type(elem)) => {
                                work.push(*elem);
                                continue;
                            }
                            _ => return Ok(false),
                        }
                    }
                    if Some(entity) == self.s.well_known.diag.diag
                        || Some(entity) == self.s.well_known.span
                        || Some(entity) == self.s.well_known.code
                        || Some(entity) == self.s.well_known.loc
                        || Some(entity) == self.s.well_known.token_stream.stream
                        || Some(entity) == self.s.well_known.token_stream.token
                        || Some(entity) == self.s.well_known.schema.schema
                        || Some(entity) == self.s.well_known.schema.ct_val
                        || Some(entity) == self.s.well_known.meta.decl
                    {
                        continue;
                    }
                    let kind = self.s.entities.get(entity).kind;
                    if !matches!(kind, EntityKind::Struct | EntityKind::Enum | EntityKind::Union) {
                        return Ok(false);
                    }
                    let header = match self.header(entity) {
                        Ok(h) => h,
                        Err(Stop::Wait(k)) => return Err(Stop::Wait(k)),
                        Err(_) => return Ok(false),
                    };
                    match (kind, header) {
                        (EntityKind::Struct | EntityKind::Union, Header::Record(h)) => {
                            let fields = match self.s.resolve_record_fields_cached(self.stages, entity, &args, h) {
                                Ok(fields) => fields,
                                Err(Stop::Wait(k)) => return Err(Stop::Wait(k)),
                                Err(_) => return Ok(false),
                            };
                            for f in fields.iter().filter(|f| !f.compile_time) {
                                work.push(crate::types::subst::subst(self.s, f.ty, entity, &args));
                            }
                        }
                        (EntityKind::Enum, Header::Enum(h)) => {
                            for p in h.variants.iter().flat_map(|v| v.payload.iter().copied()) {
                                work.push(crate::types::subst::subst(self.s, p, entity, &args));
                            }
                        }
                        _ => return Ok(false),
                    }
                }
                _ => return Ok(false),
            }
        }
        Ok(true)
    }

    /// Resolves a signature parameter or return `TypeId` against bound extension and call arguments, folding
    /// `Type::Dependent` nodes in `inner` and substituting `Type::Param` references. Returns `Ok(None)` when the type
    /// remains non-concrete (e.g. an open generic parameter or non-runtime type).
    pub(super) fn resolve_sig_type(
        &mut self,
        inner: &Env,
        f: EntityId,
        ext_owner: Option<EntityId>,
        ext_args: &[CtValue],
        values: &[CtValue],
        raw_ty: TypeId,
    ) -> Result<Option<TypeId>, Stop> {
        let resolved = match self.s.types.get(raw_ty) {
            Type::Dependent { node, .. } => {
                let node = *node;
                let saved_problems = self.problems.len();
                match self.fold(inner, node) {
                    Ok(CtValue::Type(t)) => t,
                    Err(Stop::Wait(k)) => return Err(Stop::Wait(k)),
                    Err(Stop::Generic) => return Err(Stop::Generic),
                    _ => {
                        self.problems.truncate(saved_problems);
                        return Ok(None);
                    }
                }
            }
            _ => {
                let mut t = raw_ty;
                if !values.is_empty() {
                    t = crate::types::subst::subst(self.s, t, f, values);
                }
                if let Some(ext) = ext_owner
                    && !ext_args.is_empty()
                {
                    t = crate::types::subst::subst(self.s, t, ext, ext_args);
                }
                t
            }
        };
        if matches!(
            self.s.types.get(resolved),
            Type::Param { .. } | Type::Dependent { .. } | Type::Deferred | Type::Error
        ) || self.s.types.has_param(resolved)
        {
            Ok(None)
        } else {
            Ok(Some(resolved))
        }
    }

    /// The compiler's type builders: `builtin.integer.make(bits, lanes, sign)`, `builtin.index.make(sign)`,
    /// `builtin.mask.make(lanes)`, `builtin.float.make(format, lanes)`. A sign or a format is an enum variant whose
    /// `@compiler(...)` binding names it (`Integer.signed`, `Float.f32`), or a bare `.member`.
    pub(super) fn builtin(
        &mut self,
        env: &Env,
        n: NodeId,
        path: &[IdentifierId],
        args: &[CtValue],
    ) -> Result<CtValue, Stop> {
        let c = &self.s.common;
        // the compound builders hold their parts as they are: an extension's `Ptr($T)` is a pointer to its parameter
        if let &[ns, op] = path
            && op == c.make
            && (ns == c.array || ns == c.ptr || ns == c.memref)
        {
            if self.binders.is_none() {
                self.generic_stop(args)?;
            }
            if ns == c.memref {
                return match args {
                    [CtValue::Type(t)] => {
                        if crate::types::layout::type_contains_scalable(self.s, *t) {
                            return self.bad(
                                env,
                                n,
                                "a sized element type (scalable SIMD vectors cannot be stored in a Slice; use a fixed width like `Simd(T, .fixed(N))`)",
                            );
                        }
                        Ok(CtValue::Type(
                            self.s.types.intern(Type::MemRef { elem: *t, dims: None }),
                        ))
                    }
                    [CtValue::Type(t), dims @ (CtValue::Param { .. } | CtValue::Array(_))] => {
                        if crate::types::layout::type_contains_scalable(self.s, *t) {
                            return self.bad(
                                env,
                                n,
                                "a sized element type (scalable SIMD vectors cannot be stored in a Tensor; use a fixed width like `Simd(T, .fixed(N))`)",
                            );
                        }
                        if let CtValue::Array(elems) = dims {
                            if elems.is_empty() {
                                return self.bad(env, n, "a non-empty shape array (rank >= 1)");
                            }
                            for e in elems.iter() {
                                match e {
                                    CtValue::Int(d) if *d >= -1 => {}
                                    _ => return self.bad(env, n, "dimension sizes >= 0 or -1 for dynamic"),
                                }
                            }
                        }
                        Ok(CtValue::Type(
                            self.s.types.intern(Type::MemRef { elem: *t, dims: Some(dims.clone()) }),
                        ))
                    }
                    _ => self.bad(env, n, "memref.make(a type) or memref.make(a type, dims)"),
                };
            }
            if ns == c.array
                && let Some(CtValue::Type(t)) = args.first()
                && crate::types::layout::type_contains_scalable(self.s, *t)
            {
                return self.bad(
                    env,
                    n,
                    "a sized element type (scalable SIMD vectors cannot be stored in an array; use a fixed width like `Simd(T, .fixed(N))`)",
                );
            }
            return match (ns == c.ptr, args) {
                (true, [CtValue::Type(t)]) => Ok(CtValue::Type(
                    self.s.types.intern(Type::Ptr { pointee: *t }),
                )),
                (false, [CtValue::Type(t), len @ CtValue::Int(0..)]) => {
                    Ok(CtValue::Type(self.s.types.intern(Type::Array {
                        elem: *t,
                        len: len.clone(),
                    })))
                }
                // a length that is a parameter, in a generic declaration's own types (`$N` of an extension's target too)
                (false, [CtValue::Type(t), len @ CtValue::Param { .. }]) => {
                    Ok(CtValue::Type(self.s.types.intern(Type::Array {
                        elem: *t,
                        len: len.clone(),
                    })))
                }
                (false, [CtValue::Type(t), CtValue::Type(p)])
                    if matches!(self.s.types.get(*p), Type::Param { .. }) =>
                {
                    let Type::Param { owner, index } = *self.s.types.get(*p) else {
                        unreachable!()
                    };
                    let len = CtValue::Param { owner, index };
                    Ok(CtValue::Type(
                        self.s.types.intern(Type::Array { elem: *t, len }),
                    ))
                }
                (false, [CtValue::Type(t), CtValue::Type(d)])
                    if self.allow_infer && *d == self.s.types.deferred() =>
                {
                    Ok(CtValue::Type(self.s.types.intern(Type::Array {
                        elem: *t,
                        len: CtValue::Type(*d),
                    })))
                }
                (true, _) => self.bad(env, n, "ptr.make(a type)"),
                (false, _) => self.bad(env, n, "array.make(a type, a length of 0 or more)"),
            };
        }
        // `builtin.never.make()`: the type of what doesn't return (`panic`'s result)
        if let &[ns, op] = path
            && ns == c.never
            && op == c.make
            && args.is_empty()
        {
            return Ok(CtValue::Type(self.s.types.never()));
        }
        self.generic_stop(args)?;
        let int = |v: &CtValue| match v {
            CtValue::Int(i) => Some(*i),
            _ => None,
        };
        let of = |v: &CtValue| match v {
            CtValue::Type(t) => Some(self.s.types.get(*t)),
            _ => None,
        };
        // the queries: what a type is, and its description (integer-id match, zero allocation)
        if let &[ns, op] = path {
            if ns == c.integer {
                if op == c.is
                    && let [t] = args
                {
                    if self.is_generic(t) {
                        return self.fail(env, n, Problem::NeedsVm);
                    }
                    return Ok(CtValue::Bool(matches!(
                        of(t),
                        Some(Type::Int { .. } | Type::Index { .. } | Type::Within { .. })
                    )));
                }
                if op == c.base
                    && let [t] = args
                {
                    self.generic_stop(args)?;
                    return match of(t) {
                        Some(Type::Int { .. } | Type::Index { .. }) => Ok(t.clone()),
                        Some(Type::Within { base, .. }) => Ok(CtValue::Type(*base)),
                        _ => self.bad(env, n, "integer.base(an integer type)"),
                    };
                }
                if (op == c.low || op == c.high)
                    && let [CtValue::Type(t)] = args
                {
                    self.generic_stop(args)?;
                    let Some((lo, hi)) = crate::types::ty::int_bounds(self.s, *t) else {
                        return self.bad(env, n, "a scalar integer type");
                    };
                    return Ok(CtValue::Int(if op == c.low { lo } else { hi }));
                }
                if op == c.within
                    && let [CtValue::Type(t), CtValue::Int(lo), CtValue::Int(hi)] = args
                {
                    return match crate::types::ty::make_within(self.s, *t, *lo, *hi, false) {
                        Ok(ty) => Ok(CtValue::Type(ty)),
                        Err(e) => self.bad(env, n, &e.to_string()),
                    };
                }
                if op == c.make && (args.len() == 3 || args.len() == 4) {
                    let (bits, lanes, sign) = (&args[0], &args[1], &args[2]);
                    let scalable = match args.get(3) {
                        None => false,
                        Some(CtValue::Bool(b)) => *b,
                        Some(_) => {
                            return self.bad(
                                env,
                                n,
                                "integer.make(bits, lanes, sign[, scalable: bool])",
                            );
                        }
                    };
                    let (Some(bits), Some(lanes), Some(sign)) =
                        (int(bits), int(lanes), self.word(sign))
                    else {
                        return self.bad(
                            env,
                            n,
                            "integer.make(bits, lanes, .signed or .unsigned[, scalable])",
                        );
                    };
                    let signed = match sign {
                        "signed" => true,
                        "unsigned" => false,
                        _ => return self.bad(env, n, "a sign: .signed or .unsigned"),
                    };
                    let ty = match (u16::try_from(bits), u32::try_from(lanes)) {
                        (Ok(bits @ 1..), Ok(lanes @ 1..)) => Type::Int {
                            bits,
                            lanes,
                            signed,
                            scalable,
                        },
                        _ => return self.bad(env, n, "at least 1 bit and 1 lane"),
                    };
                    return Ok(CtValue::Type(self.s.types.intern(ty)));
                }
            } else if ns == c.mask {
                if op == c.is
                    && let [t] = args
                {
                    if self.is_generic(t) {
                        return self.fail(env, n, Problem::NeedsVm);
                    }
                    return Ok(CtValue::Bool(matches!(of(t), Some(Type::Mask { .. }))));
                }
                if op == c.make && (args.len() == 1 || args.len() == 2) {
                    let lanes = &args[0];
                    let scalable = match args.get(1) {
                        None => false,
                        Some(CtValue::Bool(b)) => *b,
                        Some(_) => return self.bad(env, n, "mask.make(lanes[, scalable: bool])"),
                    };
                    return match int(lanes).and_then(|l| u32::try_from(l).ok()) {
                        Some(lanes @ 1..) => Ok(CtValue::Type(
                            self.s.types.intern(Type::Mask { lanes, scalable }),
                        )),
                        _ => self.bad(env, n, "mask.make(lanes[, scalable]), at least 1 lane"),
                    };
                }
            } else if ns == c.float {
                if op == c.is
                    && let [t] = args
                {
                    if self.is_generic(t) {
                        return self.fail(env, n, Problem::NeedsVm);
                    }
                    return Ok(CtValue::Bool(matches!(of(t), Some(Type::Float { .. }))));
                }
                if op == c.make && (args.len() == 2 || args.len() == 3) {
                    let (format, lanes) = (&args[0], &args[1]);
                    let scalable = match args.get(2) {
                        None => false,
                        Some(CtValue::Bool(b)) => *b,
                        Some(_) => {
                            return self.bad(
                                env,
                                n,
                                "float.make(a format, lanes[, scalable: bool])",
                            );
                        }
                    };
                    let format = match self.word(format) {
                        Some("f16") => FloatFormat::F16,
                        Some("bf16") => FloatFormat::BF16,
                        Some("f32") => FloatFormat::F32,
                        Some("f64") => FloatFormat::F64,
                        Some("f128") => FloatFormat::F128,
                        _ => return self.bad(env, n, "float.make(a format, lanes[, scalable])"),
                    };
                    return match int(lanes).and_then(|l| u32::try_from(l).ok()) {
                        Some(lanes @ 1..) => Ok(CtValue::Type(self.s.types.intern(Type::Float {
                            format,
                            lanes,
                            scalable,
                        }))),
                        _ => self.bad(env, n, "at least 1 lane"),
                    };
                }
            } else if ns == c.index
                && op == c.make
                && let [sign] = args
            {
                let ty = match self.word(sign) {
                    Some("signed") => Type::Index { signed: true },
                    Some("unsigned") => Type::Index { signed: false },
                    _ => return self.bad(env, n, "index.make(.signed or .unsigned)"),
                };
                return Ok(CtValue::Type(self.s.types.intern(ty)));
            }
        }
        let mut full = String::from("builtin");
        for &p in path {
            full.push('.');
            full.push_str(self.text(p));
        }
        self.fail(env, n, Problem::UnknownBuilder { path: full })
    }

    /// The word a builder reads from a variant (the last segment of its binding, or its name) or a `.member`.
    pub(super) fn word(&self, v: &CtValue) -> Option<&'a str> {
        match v {
            CtValue::Member(name) => Some(self.text(*name)),
            CtValue::Variant { ty, index } => {
                let Some(Header::Enum(h)) = self.s.entities.header(*ty) else {
                    return None;
                };
                let v = h.variants.get(*index as usize)?;
                Some(match &v.binding {
                    Some(b) => b.rsplit('.').next().unwrap_or(b),
                    None => self.text(v.name),
                })
            }
            _ => None,
        }
    }

    pub(crate) fn bad<T>(&mut self, env: &Env, n: NodeId, what: &str) -> Result<T, Stop> {
        self.fail(
            env,
            n,
            Problem::BadArguments {
                what: what.to_string(),
            },
        )
    }
}
