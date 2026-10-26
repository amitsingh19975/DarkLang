use ahash::AHashMap;
use dark_lang_common::{index::Index, value_store::IdentifierId};
use dark_lang_diagnostics::{
    annotated_string::AnnotatedString,
    errors::diganostic_error::{
        AliasArity, DuplicateAlias, FirstAlias, InfiniteType, UnknownAlias, WrongAliasKind,
    },
    span::Span,
};
use smallvec::SmallVec;

use crate::parser::{
    ir::{
        alias::{AliasKind, AliasValue},
        attr::{AttrDict, AttrValue},
        context::Context,
        ids::{AttrId, BlockId, OpId, RegionId, TypeId},
        ids::{FuncId, ValueId},
        loc::TokenSpanIndex,
        module::Module,
        op::{Op, OpDetail},
        operand::Operand,
        types::{AggregateField, Dim, Type, TypeArg, TypeParam, TypeSig},
    },
    op_flags::OpFlags,
    pass::{
        Analysis, AnalysisManager, IrDiagnosticLoc, Pass, PassDiagnostics, PassFailure, PassResult,
        PassSession,
    },
    rewrite::ChangeSet,
    utils::closest_match,
};

#[derive(Debug, Default, Clone, Copy)]
pub struct AliasResolver;

impl Pass for AliasResolver {
    fn name(&self) -> &'static str {
        "alias-resolver"
    }

    fn run(&mut self, target: OpId, session: &mut PassSession<'_>) -> PassResult {
        let table = session.analysis::<AliasTables>(target)?;
        let alias_tables: &AliasTables = &table;
        let has_errors = {
            let module = session.module();
            let mut state = AliasResolverState {
                ctx: session.ctx(),
                module,
                alias_tables,
                diagnostics: session.diagnostic(),
                errors: 0,
            };

            if target == module.root {
                self.validate_alias_declarations(&mut state);
            }
            self.validate_op_tree(&mut state, target);
            state.errors != 0
        };

        if has_errors {
            Err(PassFailure)
        } else {
            let plan = {
                let mut resolver =
                    AliasResolution::new(session.ctx(), session.module(), alias_tables);
                if target == session.module().root {
                    resolver.resolve_alias_declarations();
                }
                resolver.resolve_op_tree(target);
                resolver.plan
            };
            let module = session.rewriter().module_mut();
            plan.apply(module);
            Ok(())
        }
    }
}

#[derive(Clone, Copy)]
struct AliasInfo {
    index: usize,
    name_token: TokenSpanIndex,
}

#[derive(Clone, Copy)]
struct DuplicateAliasInfo {
    kind: AliasKind,
    name: IdentifierId,
    first: AliasInfo,
    duplicate: AliasInfo,
}

#[derive(Default)]
struct AliasScope {
    type_aliases: AHashMap<IdentifierId, AliasInfo>,
    attr_aliases: AHashMap<IdentifierId, AliasInfo>,
    children: AHashMap<IdentifierId, OpId>,
}

/// The alias scope tree: name → declaration per scope, plus nesting links.
///
/// Cached as an [`Analysis`] so the generic-alias resolver (monomorphization /
/// type inference) can reuse it to expand deferred `Generic(name, args)` uses
/// without rebuilding. Rebuilt after any symbol or structural edit.
#[derive(Default)]
pub struct AliasTables {
    scopes: AHashMap<OpId, AliasScope>,
    parent_scope: AHashMap<OpId, OpId>,
    duplicates: Vec<DuplicateAliasInfo>,
}

impl Analysis for AliasTables {
    const INVALIDATED_BY: ChangeSet = ChangeSet::SYMBOLS.union(ChangeSet::STRUCTURE);

    fn name() -> &'static str {
        "alias-tables"
    }

    fn compute(
        module: &Module,
        _target: OpId,
        _analyses: &mut AnalysisManager,
    ) -> PassResult<Self> {
        Ok(Self::build(module))
    }
}

impl AliasTables {
    fn build(module: &Module) -> Self {
        let mut tables = Self::default();
        tables.ensure_scope(module.root);
        tables.collect_scope_tree(module, module.root, module.root);

        for (index, alias) in module.aliases.iter().enumerate() {
            let info = AliasInfo {
                index,
                name_token: alias.name_token,
            };
            let scope = tables.ensure_scope(alias.owner);
            let table = match alias.kind {
                AliasKind::Type => &mut scope.type_aliases,
                AliasKind::Attr => &mut scope.attr_aliases,
            };

            if let Some(&first) = table.get(&alias.name) {
                tables.duplicates.push(DuplicateAliasInfo {
                    kind: alias.kind,
                    name: alias.name,
                    first,
                    duplicate: info,
                });
            } else {
                table.insert(alias.name, info);
            }
        }
        tables
    }

    fn collect_scope_tree(&mut self, module: &Module, op: OpId, current_scope: OpId) {
        let mut next_scope = current_scope;
        if op != current_scope && module.op(op).flags.contains(OpFlags::SYMBOL_TABLE) {
            next_scope = op;
            self.ensure_scope(op);
            self.parent_scope.insert(op, current_scope);
            if module.op(op).sym_name.is_valid() {
                self.ensure_scope(current_scope)
                    .children
                    .insert(module.op(op).sym_name, op);
            }
        }

        for &region in &module.op(op).regions {
            for &block in &module.region(region).blocks {
                for child in module.block_ops(block) {
                    self.collect_scope_tree(module, child, next_scope);
                }
            }
        }
    }

    fn lookup(&self, kind: AliasKind, scope: OpId, name: IdentifierId) -> Option<AliasInfo> {
        self.scopes
            .get(&scope)
            .and_then(|scope| match kind {
                AliasKind::Type => scope.type_aliases.get(&name),
                AliasKind::Attr => scope.attr_aliases.get(&name),
            })
            .copied()
    }

    fn lookup_visible(
        &self,
        kind: AliasKind,
        mut scope: OpId,
        name: IdentifierId,
    ) -> Option<AliasInfo> {
        loop {
            if let Some(alias) = self.lookup(kind, scope, name) {
                return Some(alias);
            }
            scope = *self.parent_scope.get(&scope)?;
        }
    }

    fn get(
        &self,
        module: &Module,
        kind: AliasKind,
        scope: OpId,
        name: IdentifierId,
    ) -> Option<AliasInfo> {
        let path = alias_path(module, name);
        let (&leaf, namespaces) = path.segments.split_last()?;
        let scope = self.resolve_alias_scope(scope, &path, namespaces)?;
        if namespaces.is_empty() && !path.absolute {
            self.lookup_visible(kind, scope, leaf)
        } else {
            self.lookup(kind, scope, leaf)
        }
    }

    fn get_other(
        &self,
        module: &Module,
        kind: AliasKind,
        scope: OpId,
        name: IdentifierId,
    ) -> Option<AliasInfo> {
        self.get(module, other_alias_kind(kind), scope, name)
    }

    fn resolve_alias_scope(
        &self,
        current: OpId,
        path: &AliasPath,
        namespaces: &[IdentifierId],
    ) -> Option<OpId> {
        let mut scope = if path.absolute {
            self.root_scope(current)
        } else {
            current
        };
        if namespaces.is_empty() {
            return Some(scope);
        }

        for &namespace in namespaces {
            scope = *self.scopes.get(&scope)?.children.get(&namespace)?;
        }
        Some(scope)
    }

    fn root_scope(&self, mut scope: OpId) -> OpId {
        while let Some(&parent) = self.parent_scope.get(&scope) {
            scope = parent;
        }
        scope
    }

    fn ensure_scope(&mut self, owner: OpId) -> &mut AliasScope {
        self.scopes.entry(owner).or_default()
    }

    fn suggestions(
        &self,
        module: &Module,
        kind: AliasKind,
        scope: OpId,
        name: IdentifierId,
    ) -> Vec<String> {
        let mut suggestions = Vec::new();
        self.push_visible_alias_suggestions(module, kind, scope, &mut suggestions);
        self.push_absolute_alias_suggestions(module, kind, &mut suggestions);

        let text = module.get_ident(name);
        if !text.starts_with("::") && text.contains("::") {
            let rooted = format!("::{text}");
            let rooted_id = module.intern_ident(&rooted);
            if self.get(module, kind, scope, rooted_id).is_some() {
                suggestions.push(format!("{}{}", alias_sigil(kind), rooted));
            }
        }

        suggestions.sort();
        suggestions.dedup();
        suggestions
    }

    fn push_visible_alias_suggestions(
        &self,
        module: &Module,
        kind: AliasKind,
        mut scope: OpId,
        suggestions: &mut Vec<String>,
    ) {
        loop {
            if let Some(alias_scope) = self.scopes.get(&scope) {
                let aliases = match kind {
                    AliasKind::Type => &alias_scope.type_aliases,
                    AliasKind::Attr => &alias_scope.attr_aliases,
                };
                suggestions.extend(
                    aliases
                        .values()
                        .map(|info| self.alias_display_name(module, kind, info.index)),
                );
            }

            let Some(&parent) = self.parent_scope.get(&scope) else {
                break;
            };
            scope = parent;
        }
    }

    fn push_absolute_alias_suggestions(
        &self,
        module: &Module,
        kind: AliasKind,
        suggestions: &mut Vec<String>,
    ) {
        let root = self.root_scope(module.root);
        self.push_absolute_alias_suggestions_from(module, kind, root, String::new(), suggestions);
    }

    fn push_absolute_alias_suggestions_from(
        &self,
        module: &Module,
        kind: AliasKind,
        scope: OpId,
        path: String,
        suggestions: &mut Vec<String>,
    ) {
        let Some(alias_scope) = self.scopes.get(&scope) else {
            return;
        };

        let aliases = match kind {
            AliasKind::Type => &alias_scope.type_aliases,
            AliasKind::Attr => &alias_scope.attr_aliases,
        };
        suggestions.extend(aliases.values().map(|info| {
            let alias = &module.aliases[info.index];
            format!(
                "{}::{}{}",
                alias_sigil(kind),
                path,
                module.get_ident(alias.name)
            )
        }));

        for (&name, &child) in &alias_scope.children {
            let child_path = format!("{}{namespace}::", path, namespace = module.get_ident(name));
            self.push_absolute_alias_suggestions_from(module, kind, child, child_path, suggestions);
        }
    }

    fn alias_display_name(&self, module: &Module, kind: AliasKind, index: usize) -> String {
        let alias = &module.aliases[index];
        format!("{}{}", alias_sigil(kind), module.get_ident(alias.name))
    }
}

struct AliasPath {
    absolute: bool,
    segments: SmallVec<[IdentifierId; 2]>,
}

fn alias_path(module: &Module, name: IdentifierId) -> AliasPath {
    let text = module.get_ident(name);
    AliasPath {
        absolute: text.starts_with("::"),
        segments: text
            .split("::")
            .filter(|segment| !segment.is_empty())
            .map(|segment| module.intern_ident(segment))
            .collect(),
    }
}

pub(crate) fn alias_scope_for_op(module: &Module, op: OpId) -> OpId {
    let mut current = op;
    loop {
        if module.op(current).flags.contains(OpFlags::SYMBOL_TABLE) {
            return current;
        }

        let block = module.op(current).parent;
        if !block.is_valid() {
            return module.root;
        }
        current = module.region(module.block(block).parent).parent;
    }
}

pub(crate) fn alias_scope_for_region(module: &Module, region: RegionId) -> OpId {
    alias_scope_for_op(module, module.region(region).parent)
}

pub(crate) fn alias_scope_for_block(module: &Module, block: BlockId) -> OpId {
    alias_scope_for_region(module, module.block(block).parent)
}

struct AliasResolverState<'a> {
    ctx: &'a Context,
    module: &'a Module,
    alias_tables: &'a AliasTables,
    diagnostics: PassDiagnostics<'a>,
    errors: usize,
}

#[derive(Default)]
struct AliasResolutionPlan {
    op_attrs: Vec<(OpId, AttrId)>,
    op_type_sigs: Vec<(OpId, TypeSig)>,
    op_operands: Vec<(OpId, Vec<Operand>)>,
    func_attrs: Vec<(FuncId, AttrId)>,
    func_params: Vec<(FuncId, Vec<crate::parser::ir::op::Param>)>,
    func_returns: Vec<(FuncId, Vec<TypeId>)>,
    region_params: Vec<(RegionId, Vec<crate::parser::ir::op::Param>)>,
    region_returns: Vec<(RegionId, Vec<TypeId>)>,
    block_attrs: Vec<(BlockId, AttrId)>,
    value_types: Vec<(ValueId, TypeId)>,
    aliases: Vec<(usize, AliasValue)>,
    remove_resolved_aliases: bool,
}

impl AliasResolutionPlan {
    fn apply(self, module: &mut Module) {
        let remove_resolved_aliases = self.remove_resolved_aliases;
        for (index, value) in self.aliases {
            module.aliases[index].value = value;
        }
        if remove_resolved_aliases {
            module
                .aliases
                .retain(|alias| matches!(alias.value, AliasValue::Dialect { .. }));
        }
        for (op, attrs) in self.op_attrs {
            module.op_mut(op).attrs = attrs;
        }
        for (op, signature) in self.op_type_sigs {
            module.op_mut(op).type_sig = Some(signature);
        }
        for (op, operands) in self.op_operands {
            module.op_mut(op).operands = operands;
        }
        for (func, attrs) in self.func_attrs {
            module.func_mut(func).attrs = attrs;
        }
        for (func, params) in self.func_params {
            module.func_mut(func).params = params;
        }
        for (func, ret_ty) in self.func_returns {
            module.func_mut(func).ret_ty = ret_ty;
        }
        for (region, params) in self.region_params {
            module.region_mut(region).params = params;
        }
        for (region, ret) in self.region_returns {
            module.region_mut(region).ret = ret;
        }
        for (block, attrs) in self.block_attrs {
            module.block_mut(block).attrs = attrs;
        }
        for (value, ty) in self.value_types {
            module.value_mut(value).ty = ty;
        }
    }
}

struct AliasResolution<'a> {
    ctx: &'a Context,
    module: &'a Module,
    alias_tables: &'a AliasTables,
    plan: AliasResolutionPlan,
    alias_stack: Vec<usize>,
}

impl<'a> AliasResolution<'a> {
    fn new(ctx: &'a Context, module: &'a Module, alias_tables: &'a AliasTables) -> Self {
        Self {
            ctx,
            module,
            alias_tables,
            plan: AliasResolutionPlan::default(),
            alias_stack: Vec::new(),
        }
    }

    fn resolve_alias_declarations(&mut self) {
        self.plan.remove_resolved_aliases = true;
        for (index, alias) in self.module.aliases.iter().enumerate() {
            // Parameters are free variables inside their own declaration body:
            // seed them as `TypeParam` placeholders so the stored body stays
            // symbolic (`!T` → `TypeParam("T")`) until a use site binds them.
            let subst = self.param_placeholders(&alias.params);
            let resolved = match &alias.value {
                AliasValue::Type(ty, span) => {
                    AliasValue::Type(self.resolve_type(alias.owner, *ty, &subst), *span)
                }
                AliasValue::AttrValue(value, span) => AliasValue::AttrValue(
                    self.resolve_attr_value(alias.owner, value, &subst),
                    *span,
                ),
                AliasValue::Global(..) | AliasValue::Dialect { .. } => continue,
            };
            self.plan.aliases.push((index, resolved));
        }
    }

    fn resolve_op_tree(&mut self, op_id: OpId) {
        self.resolve_op(op_id);
        for &region in &self.module.op(op_id).regions {
            self.resolve_region(region);
        }
    }

    fn resolve_region(&mut self, region_id: RegionId) {
        let region = self.module.region(region_id);
        let alias_scope = alias_scope_for_region(self.module, region_id);

        let params: Vec<_> = region
            .params
            .iter()
            .cloned()
            .map(|mut param| {
                param.ty = self.resolve_type(alias_scope, param.ty, &AHashMap::new());
                param.attrs = self.resolve_attr_dict(alias_scope, param.attrs);
                param
            })
            .collect();
        self.plan.region_params.push((region_id, params));

        let ret = region
            .ret
            .iter()
            .map(|&ty| self.resolve_type(alias_scope, ty, &AHashMap::new()))
            .collect();
        self.plan.region_returns.push((region_id, ret));

        for &block in &region.blocks {
            self.resolve_block(block);
        }
    }

    fn resolve_block(&mut self, block_id: BlockId) {
        let block = self.module.block(block_id);
        let alias_scope = alias_scope_for_block(self.module, block_id);
        let attrs = block.attrs;
        let args = block.args.clone();
        let children: Vec<_> = self.module.block_ops(block_id).collect();

        let resolved_attrs = self.resolve_attr_dict(alias_scope, attrs);
        self.plan.block_attrs.push((block_id, resolved_attrs));

        for arg in args {
            if let Some(value) = self.module.values.get(arg) {
                let resolved_ty = self.resolve_type(alias_scope, value.ty, &AHashMap::new());
                self.plan.value_types.push((arg, resolved_ty));
            }
        }

        for child in children {
            self.resolve_op_tree(child);
        }
    }

    fn resolve_op(&mut self, op_id: OpId) {
        let op = self.module.op(op_id);
        let alias_scope = alias_scope_for_op(self.module, op_id);
        let attrs = op.attrs;
        let signature = op.type_sig.clone();
        let detail = op.detail;
        let operands = op.operands.clone();
        let results = op.results.clone();

        let resolved_attrs = self.resolve_attr_dict(alias_scope, attrs);
        self.plan.op_attrs.push((op_id, resolved_attrs));

        if let Some(signature) = &signature {
            let resolved_signature = self.resolve_type_sig(alias_scope, signature);
            self.plan.op_type_sigs.push((op_id, resolved_signature));
        }

        if let OpDetail::Func(func_id) = detail {
            let func = self.module.func(func_id);
            let func_attrs = func.attrs;
            let func_params = func.params.clone();
            let func_ret_ty = func.ret_ty.clone();

            let resolved_attrs = self.resolve_attr_dict(alias_scope, func_attrs);
            self.plan.func_attrs.push((func_id, resolved_attrs));
            let params: Vec<_> = func_params
                .iter()
                .cloned()
                .map(|mut param| {
                    param.ty = self.resolve_type(alias_scope, param.ty, &AHashMap::new());
                    param.attrs = self.resolve_attr_dict(alias_scope, param.attrs);
                    param
                })
                .collect();
            self.plan.func_params.push((func_id, params));
            let ret = func_ret_ty
                .iter()
                .map(|&ty| self.resolve_type(alias_scope, ty, &AHashMap::new()))
                .collect();
            self.plan.func_returns.push((func_id, ret));
        }

        let operands: Vec<_> = operands
            .iter()
            .map(|operand| self.resolve_operand(alias_scope, operand))
            .collect();
        self.plan.op_operands.push((op_id, operands));

        for result in results {
            if let Some(value) = self.module.values.get(result) {
                let resolved_ty = self.resolve_type(alias_scope, value.ty, &AHashMap::new());
                self.plan.value_types.push((result, resolved_ty));
            }
        }
    }

    fn resolve_type_sig(&mut self, alias_scope: OpId, signature: &TypeSig) -> TypeSig {
        TypeSig {
            inputs: signature
                .inputs
                .iter()
                .map(|&ty| self.resolve_type(alias_scope, ty, &AHashMap::new()))
                .collect(),
            outputs: signature
                .outputs
                .iter()
                .map(|&ty| self.resolve_type(alias_scope, ty, &AHashMap::new()))
                .collect(),
        }
    }

    fn resolve_operand(&mut self, alias_scope: OpId, operand: &Operand) -> Operand {
        match operand {
            Operand::IntLit { id, ty, radix, neg } => Operand::IntLit {
                id: *id,
                ty: self.resolve_type(alias_scope, *ty, &AHashMap::new()),
                radix: *radix,
                neg: *neg,
            },
            Operand::RealLit { id, ty, neg } => Operand::RealLit {
                id: *id,
                ty: self.resolve_type(alias_scope, *ty, &AHashMap::new()),
                neg: *neg,
            },
            Operand::TypeVal(ty) => {
                Operand::TypeVal(self.resolve_type(alias_scope, *ty, &AHashMap::new()))
            }
            Operand::BlockRef {
                label,
                args,
                arg_spans,
            } => Operand::BlockRef {
                label: *label,
                args: args
                    .iter()
                    .map(|arg| self.resolve_operand(alias_scope, arg))
                    .collect(),
                arg_spans: arg_spans.clone(),
            },
            _ => operand.clone(),
        }
    }

    fn resolve_type(
        &mut self,
        alias_scope: OpId,
        ty: TypeId,
        subst: &AHashMap<IdentifierId, TypeArg>,
    ) -> TypeId {
        // `!const` is a transparent bit on the id: resolve the base type, then
        // re-apply the qualifier (idempotent).
        if ty.is_const() {
            return self
                .resolve_type(alias_scope, ty.base(), subst)
                .with_const();
        }
        let Some(ty_data) = self.ctx.get_type(ty).cloned() else {
            return ty;
        };

        match ty_data {
            Type::Named(name) => {
                // A `!T` that names a bound parameter substitutes; otherwise it is
                // a (possibly parametric) alias reference.
                if let Some(TypeArg::Type(bound)) = subst.get(&name) {
                    return *bound;
                }
                self.resolve_type_alias(alias_scope, name, &[], subst)
                    .unwrap_or(ty)
            }
            Type::Generic(name, args) => {
                if let Some(resolved) = self.resolve_type_alias(alias_scope, name, &args, subst) {
                    return resolved;
                }

                let args = args
                    .iter()
                    .map(|arg| self.resolve_type_arg(alias_scope, arg, subst))
                    .collect();
                self.ctx.intern_type(Type::Generic(name, args))
            }
            Type::TypeParam(name) => match subst.get(&name) {
                Some(TypeArg::Type(ty)) => *ty,
                _ => ty,
            },
            Type::Ptr(inner) => {
                self.ctx
                    .intern_type(Type::Ptr(self.resolve_type(alias_scope, inner, subst)))
            }
            Type::Array(inner, dim) => self.ctx.intern_type(Type::Array(
                self.resolve_type(alias_scope, inner, subst),
                self.resolve_dim(dim, subst),
            )),
            Type::Vec(inner, dim) => self
                .ctx
                .intern_type(Type::Vec(self.resolve_type(alias_scope, inner, subst), dim)),
            Type::Memref(inner, dims, attrs) => self.ctx.intern_type(Type::Memref(
                self.resolve_type(alias_scope, inner, subst),
                dims.into_iter()
                    .map(|d| self.resolve_dim(d, subst))
                    .collect(),
                self.resolve_attr_dict_with_subst(alias_scope, attrs, subst),
            )),
            Type::Tensor(inner, dims) => self.ctx.intern_type(Type::Tensor(
                self.resolve_type(alias_scope, inner, subst),
                dims.into_iter()
                    .map(|d| self.resolve_dim(d, subst))
                    .collect(),
            )),
            Type::Tuple(types) => self.ctx.intern_type(Type::Tuple(
                types
                    .into_iter()
                    .map(|ty| self.resolve_type(alias_scope, ty, subst))
                    .collect(),
            )),
            Type::Complex(inner) => {
                self.ctx
                    .intern_type(Type::Complex(self.resolve_type(alias_scope, inner, subst)))
            }
            Type::FuncType(signature) => {
                let signature = TypeSig {
                    inputs: signature
                        .inputs
                        .into_iter()
                        .map(|ty| self.resolve_type(alias_scope, ty, subst))
                        .collect(),
                    outputs: signature
                        .outputs
                        .into_iter()
                        .map(|ty| self.resolve_type(alias_scope, ty, subst))
                        .collect(),
                };
                self.ctx.intern_type(Type::FuncType(signature))
            }
            Type::Aggregate { kind, fields } => {
                let fields = fields
                    .into_iter()
                    .map(|field| AggregateField {
                        name: field.name,
                        ty: self.resolve_type(alias_scope, field.ty, subst),
                    })
                    .collect();
                self.ctx.intern_type(Type::Aggregate { kind, fields })
            }
            other => self.ctx.intern_type(other),
        }
    }

    fn resolve_type_alias(
        &mut self,
        alias_scope: OpId,
        name: IdentifierId,
        args: &[TypeArg],
        subst: &AHashMap<IdentifierId, TypeArg>,
    ) -> Option<TypeId> {
        let alias = self
            .alias_tables
            .get(self.module, AliasKind::Type, alias_scope, name)?;
        if self.alias_stack.contains(&alias.index) {
            return None;
        }
        let declaration = &self.module.aliases[alias.index];
        if declaration.params.len() != args.len() {
            return None;
        }

        let AliasValue::Type(body, _) = declaration.value else {
            return None;
        };

        let mut alias_subst = subst.clone();
        let mut all_args_known = true;
        for (param, arg) in declaration.params.iter().zip(args) {
            let resolved = self.resolve_type_arg(alias_scope, arg, subst);
            // A body may not be inlined while any argument is still a free type
            // parameter: the substitution would bake in an unbound name. Defer —
            // keep the `Generic` and let an enclosing binding resolve it later.
            if self.type_arg_has_param(&resolved) {
                all_args_known = false;
            }
            alias_subst.insert(param.name, resolved);
        }
        if !all_args_known {
            return None;
        }

        self.alias_stack.push(alias.index);
        let resolved = self.resolve_type(declaration.owner, body, &alias_subst);
        self.alias_stack.pop();
        Some(resolved)
    }

    /// A `{ param → TypeParam placeholder }` map so an alias body can be resolved
    /// with its own parameters left symbolic.
    fn param_placeholders(&self, params: &[TypeParam]) -> AHashMap<IdentifierId, TypeArg> {
        params
            .iter()
            .map(|param| {
                (
                    param.name,
                    TypeArg::Type(self.ctx.intern_type(Type::TypeParam(param.name))),
                )
            })
            .collect()
    }

    /// Substitute a symbolic `Dim::Param` with the const argument bound to it.
    /// Anything not bound to an integer stays symbolic for a later pass.
    fn resolve_dim(&self, dim: Dim, subst: &AHashMap<IdentifierId, TypeArg>) -> Dim {
        let Dim::Param(name) = dim else {
            return dim;
        };
        match subst.get(&name) {
            Some(TypeArg::Attr(AttrValue::Int(id, _))) => self
                .module
                .get_int(*id)
                .map(|value| Dim::Fixed(value.max(0) as u64))
                .unwrap_or(Dim::Param(name)),
            _ => Dim::Param(name),
        }
    }

    fn type_arg_has_param(&self, arg: &TypeArg) -> bool {
        match arg {
            TypeArg::Type(ty) => self.type_has_param(*ty),
            // A bare `%N` const argument is itself an unbound value parameter.
            TypeArg::Attr(AttrValue::Id(..)) => true,
            TypeArg::Attr(_) => false,
        }
    }

    /// Whether `ty` still mentions an unbound `TypeParam` anywhere in its tree.
    fn type_has_param(&self, ty: TypeId) -> bool {
        match self.ctx.get_type(ty) {
            Some(Type::TypeParam(_)) => true,
            Some(
                Type::Ptr(inner)
                | Type::Complex(inner)
                | Type::Array(inner, _)
                | Type::Vec(inner, _)
                | Type::Tensor(inner, _)
                | Type::Memref(inner, _, _),
            ) => self.type_has_param(*inner),
            Some(Type::Tuple(types)) => types.iter().any(|&t| self.type_has_param(t)),
            Some(Type::Aggregate { fields, .. }) => {
                fields.iter().any(|field| self.type_has_param(field.ty))
            }
            Some(Type::FuncType(sig)) => sig
                .inputs
                .iter()
                .chain(&sig.outputs)
                .any(|&t| self.type_has_param(t)),
            Some(Type::Generic(_, args)) => args.iter().any(|arg| self.type_arg_has_param(arg)),
            _ => false,
        }
    }

    fn resolve_type_arg(
        &mut self,
        alias_scope: OpId,
        arg: &TypeArg,
        subst: &AHashMap<IdentifierId, TypeArg>,
    ) -> TypeArg {
        match arg {
            TypeArg::Type(ty) => TypeArg::Type(self.resolve_type(alias_scope, *ty, subst)),
            TypeArg::Attr(value) => {
                TypeArg::Attr(self.resolve_attr_value(alias_scope, value, subst))
            }
        }
    }

    fn resolve_attr_dict(&mut self, alias_scope: OpId, attrs: AttrId) -> AttrId {
        self.resolve_attr_dict_with_subst(alias_scope, attrs, &AHashMap::new())
    }

    fn resolve_attr_dict_with_subst(
        &mut self,
        alias_scope: OpId,
        attrs: AttrId,
        subst: &AHashMap<IdentifierId, TypeArg>,
    ) -> AttrId {
        if !attrs.is_valid() {
            return attrs;
        }

        let Some(dict) = self.ctx.get_attr(attrs) else {
            return attrs;
        };

        let resolved: AttrDict = dict
            .iter()
            .map(|(key, value)| {
                (
                    key.clone(),
                    self.resolve_attr_value(alias_scope, value, subst),
                )
            })
            .collect::<Vec<_>>()
            .into_boxed_slice();
        self.ctx.intern_attr(resolved)
    }

    fn resolve_attr_value(
        &mut self,
        alias_scope: OpId,
        value: &AttrValue,
        subst: &AHashMap<IdentifierId, TypeArg>,
    ) -> AttrValue {
        match value {
            AttrValue::Type(ty, span) => {
                AttrValue::Type(self.resolve_type(alias_scope, *ty, subst), *span)
            }
            AttrValue::Alias(name, span) => {
                let Some(alias) =
                    self.alias_tables
                        .get(self.module, AliasKind::Attr, alias_scope, *name)
                else {
                    return value.clone();
                };
                if self.alias_stack.contains(&alias.index) {
                    return value.clone();
                }
                let declaration = &self.module.aliases[alias.index];
                self.alias_stack.push(alias.index);
                let resolved = match &declaration.value {
                    AliasValue::AttrValue(value, _) => {
                        self.resolve_attr_value(declaration.owner, value, subst)
                    }
                    AliasValue::Global(name, _) => AttrValue::Global(*name, *span),
                    _ => value.clone(),
                };
                self.alias_stack.pop();
                resolved
            }
            AttrValue::List(values, span) => AttrValue::List(
                values
                    .iter()
                    .map(|value| self.resolve_attr_value(alias_scope, value, subst))
                    .collect(),
                *span,
            ),
            AttrValue::Dict(attrs, span) => AttrValue::Dict(
                self.resolve_attr_dict_with_subst(alias_scope, *attrs, subst),
                *span,
            ),
            AttrValue::Dialect {
                name,
                dialect,
                body,
                payload,
            } => AttrValue::Dialect {
                name: *name,
                dialect: *dialect,
                body: self.resolve_attr_dict_with_subst(alias_scope, *body, subst),
                payload: *payload,
            },
            _ => value.clone(),
        }
    }
}

impl AliasResolver {
    fn validate_alias_declarations(&mut self, state: &mut AliasResolverState<'_>) {
        for duplicate in &state.alias_tables.duplicates {
            state.errors += 1;
            let name = self.alias_name(state, duplicate.name, duplicate.kind);
            self.emit_duplicate_alias(
                state,
                &name,
                duplicate.duplicate.name_token,
                duplicate.first.name_token,
            );
        }

        for (index, alias) in state.module.aliases.iter().enumerate() {
            match (&alias.kind, &alias.value) {
                (AliasKind::Type, AliasValue::Type(ty, span)) => {
                    self.validate_type(state, alias.owner, *ty, *span);
                    // A by-value cycle back to this alias has no finite size.
                    if self.reaches_self_by_value(state, index, *ty, alias.owner, &mut Vec::new()) {
                        state.errors += 1;
                        let name = self.alias_name(state, alias.name, alias.kind);
                        self.emit_infinite_type(state, alias.name_token, &name);
                    }
                }
                (AliasKind::Attr, AliasValue::AttrValue(value, _)) => {
                    self.validate_attr_value(state, alias.owner, value);
                }
                (AliasKind::Attr, AliasValue::Global(..)) => {}
                (_, AliasValue::Dialect { .. }) => {}
                (expected, value) => {
                    state.errors += 1;
                    let name = self.alias_name(state, alias.name, alias.kind);
                    self.emit(
                        state,
                        alias.name_token,
                        WrongAliasKind::diag(
                            &name,
                            alias_kind_name(*expected),
                            alias_value_kind_name(value),
                        ),
                    );
                }
            }
        }
    }

    /// Whether alias `start`'s body reaches `start` again by value — i.e. a
    /// self-cycle NOT broken by indirection (`is_indirection`: ptr, func, memref,
    /// dynamically-sized array/tensor). Such a type has no finite size.
    fn reaches_self_by_value(
        &self,
        state: &AliasResolverState<'_>,
        start: usize,
        ty: TypeId,
        scope: OpId,
        visiting: &mut Vec<usize>,
    ) -> bool {
        let Some(t) = state.ctx.get_type(ty) else {
            return false;
        };
        if t.is_indirection() {
            return false;
        }
        match t {
            Type::Named(name) | Type::Generic(name, _) => {
                let Some(alias) =
                    state
                        .alias_tables
                        .get(state.module, AliasKind::Type, scope, *name)
                else {
                    return false;
                };
                if alias.index == start {
                    return true;
                }
                if visiting.contains(&alias.index) {
                    return false;
                }
                let AliasValue::Type(body, _) = &state.module.aliases[alias.index].value else {
                    return false;
                };
                let (body, owner) = (*body, state.module.aliases[alias.index].owner);
                visiting.push(alias.index);
                let reached = self.reaches_self_by_value(state, start, body, owner, visiting);
                visiting.pop();
                reached
            }
            Type::Aggregate { fields, .. } => fields
                .iter()
                .any(|field| self.reaches_self_by_value(state, start, field.ty, scope, visiting)),
            Type::Tuple(types) => types
                .iter()
                .any(|&t| self.reaches_self_by_value(state, start, t, scope, visiting)),
            Type::Complex(inner)
            | Type::Array(inner, _)
            | Type::Vec(inner, _)
            | Type::Tensor(inner, _) => {
                self.reaches_self_by_value(state, start, *inner, scope, visiting)
            }
            _ => false,
        }
    }

    fn emit_infinite_type(&self, state: &AliasResolverState<'_>, loc: TokenSpanIndex, name: &str) {
        state
            .diagnostics
            .error_with(loc, InfiniteType::diag(name), |diagnostic| {
                diagnostic.help(
                    AnnotatedString::builder()
                        .plain("break the cycle with indirection — wrap the recursive field in ")
                        .expected("!ptr(…)")
                        .build(),
                )
            });
    }

    fn validate_op_tree(&mut self, state: &mut AliasResolverState<'_>, op_id: OpId) {
        self.validate_op_aliases(state, op_id, state.module.op(op_id));
        for &region in &state.module.op(op_id).regions {
            self.validate_region(state, region);
        }
    }

    fn validate_region(&mut self, state: &mut AliasResolverState<'_>, region_id: RegionId) {
        let region = state.module.region(region_id);
        let alias_scope = alias_scope_for_region(state.module, region_id);

        for param in &region.params {
            self.validate_type(state, alias_scope, param.ty, param.ty_token);
            self.validate_attr_dict(state, alias_scope, param.attrs, param.name_token);
        }
        for &ty in &region.ret {
            self.validate_type(state, alias_scope, ty, TokenSpanIndex::INVALID);
        }

        for &block in &region.blocks {
            let block_data = state.module.block(block);
            let block_alias_scope = alias_scope_for_block(state.module, block);
            self.validate_attr_dict(
                state,
                block_alias_scope,
                block_data.attrs,
                block_data.label_token,
            );
            for &arg in &block_data.args {
                if let Some(value) = state.module.values.get(arg) {
                    self.validate_type(state, block_alias_scope, value.ty, value.name_token);
                }
            }

            for child in state.module.block_ops(block) {
                self.validate_op_tree(state, child);
            }
        }
    }

    fn validate_op_aliases(&mut self, state: &mut AliasResolverState<'_>, op_id: OpId, op: &Op) {
        let alias_scope = alias_scope_for_op(state.module, op_id);
        self.validate_attr_dict(state, alias_scope, op.attrs, op.src_token);
        if let Some(signature) = &op.type_sig {
            self.validate_type_sig(state, alias_scope, signature, op.src_token);
        }

        if let Some(func) = state.module.op_func(op_id) {
            self.validate_attr_dict(state, alias_scope, func.attrs, op.src_token);
            for param in &func.params {
                self.validate_type(state, alias_scope, param.ty, param.ty_token);
                self.validate_attr_dict(state, alias_scope, param.attrs, param.name_token);
            }
            for &ty in &func.ret_ty {
                self.validate_type(state, alias_scope, ty, op.src_token);
            }
        }

        for (index, operand) in op.operands.iter().enumerate() {
            let span = op.operand_spans.get(index).copied().unwrap_or(op.src_token);
            self.validate_operand_types(state, alias_scope, operand, span);
        }

        for &result in &op.results {
            if let Some(value) = state.module.values.get(result) {
                self.validate_type(state, alias_scope, value.ty, value.name_token);
            }
        }
    }

    fn validate_operand_types(
        &mut self,
        state: &mut AliasResolverState<'_>,
        alias_scope: OpId,
        operand: &Operand,
        span: TokenSpanIndex,
    ) {
        match operand {
            Operand::IntLit { ty, .. } | Operand::RealLit { ty, .. } | Operand::TypeVal(ty) => {
                self.validate_type(state, alias_scope, *ty, span);
            }
            Operand::BlockRef {
                args, arg_spans, ..
            } => {
                for (index, arg) in args.iter().enumerate() {
                    self.validate_operand_types(
                        state,
                        alias_scope,
                        arg,
                        arg_spans.get(index).copied().unwrap_or(span),
                    );
                }
            }
            _ => {}
        }
    }

    fn validate_type_sig(
        &mut self,
        state: &mut AliasResolverState<'_>,
        alias_scope: OpId,
        signature: &TypeSig,
        span: TokenSpanIndex,
    ) {
        for &ty in &signature.inputs {
            self.validate_type(state, alias_scope, ty, span);
        }
        for &ty in &signature.outputs {
            self.validate_type(state, alias_scope, ty, span);
        }
    }

    fn validate_type(
        &mut self,
        state: &mut AliasResolverState<'_>,
        alias_scope: OpId,
        ty: TypeId,
        span: TokenSpanIndex,
    ) {
        let Some(ty) = state.ctx.get_type(ty) else {
            return;
        };

        match ty {
            Type::Ptr(inner) | Type::Complex(inner) => {
                self.validate_type(state, alias_scope, *inner, span)
            }
            Type::Array(inner, _) | Type::Vec(inner, _) | Type::Tensor(inner, _) => {
                self.validate_type(state, alias_scope, *inner, span);
            }
            Type::Memref(inner, _, attrs) => {
                self.validate_type(state, alias_scope, *inner, span);
                self.validate_attr_dict(state, alias_scope, *attrs, span);
            }
            Type::Tuple(types) => {
                for &ty in types {
                    self.validate_type(state, alias_scope, ty, span);
                }
            }
            Type::Aggregate { fields, .. } => {
                for field in fields {
                    self.validate_type(state, alias_scope, field.ty, span);
                }
            }
            Type::FuncType(signature) => {
                self.validate_type_sig(state, alias_scope, signature, span)
            }
            Type::Named(name) => {
                self.validate_alias_ref(state, alias_scope, *name, AliasKind::Type, span, 0)
            }
            Type::Generic(name, args) => {
                self.validate_alias_ref(
                    state,
                    alias_scope,
                    *name,
                    AliasKind::Type,
                    span,
                    args.len(),
                );
                for arg in args {
                    match arg {
                        TypeArg::Type(ty) => self.validate_type(state, alias_scope, *ty, span),
                        TypeArg::Attr(value) => self.validate_attr_value(state, alias_scope, value),
                    }
                }
            }
            _ => {}
        }
    }

    fn validate_attr_dict(
        &mut self,
        state: &mut AliasResolverState<'_>,
        alias_scope: OpId,
        attrs: AttrId,
        span: TokenSpanIndex,
    ) {
        if !attrs.is_valid() {
            return;
        }

        let Some(attrs) = state.ctx.get_attr(attrs) else {
            return;
        };

        for (_, value) in attrs.iter() {
            self.validate_attr_value_with_fallback(state, alias_scope, value, span);
        }
    }

    fn validate_attr_value(
        &mut self,
        state: &mut AliasResolverState<'_>,
        alias_scope: OpId,
        value: &AttrValue,
    ) {
        self.validate_attr_value_with_fallback(state, alias_scope, value, TokenSpanIndex::INVALID);
    }

    fn validate_attr_value_with_fallback(
        &mut self,
        state: &mut AliasResolverState<'_>,
        alias_scope: OpId,
        value: &AttrValue,
        fallback: TokenSpanIndex,
    ) {
        match value {
            AttrValue::Type(ty, span) => {
                self.validate_type(state, alias_scope, *ty, loc_or(*span, fallback))
            }
            AttrValue::Alias(name, span) => {
                self.validate_alias_ref(
                    state,
                    alias_scope,
                    *name,
                    AliasKind::Attr,
                    loc_or(*span, fallback),
                    0,
                );
            }
            AttrValue::List(values, _) => {
                for value in values {
                    self.validate_attr_value_with_fallback(state, alias_scope, value, fallback);
                }
            }
            AttrValue::Dict(attrs, span) => {
                self.validate_attr_dict(state, alias_scope, *attrs, loc_or(*span, fallback))
            }
            AttrValue::Dialect { body, .. } => {
                self.validate_attr_dict(state, alias_scope, *body, fallback)
            }
            _ => {}
        }
    }

    fn validate_alias_ref(
        &mut self,
        state: &mut AliasResolverState<'_>,
        alias_scope: OpId,
        name: IdentifierId,
        expected: AliasKind,
        span: TokenSpanIndex,
        arg_count: usize,
    ) {
        if !name.is_valid() {
            return;
        }

        let display_name = self.alias_name(state, name, expected);
        if let Some(alias) = self
            .alias_tables(state)
            .get(state.module, expected, alias_scope, name)
        {
            let expected_args = state.module.aliases[alias.index].params.len();
            if expected_args != arg_count {
                state.errors += 1;
                self.emit(
                    state,
                    span,
                    AliasArity::diag(&display_name, expected_args, arg_count),
                );
            }
            return;
        }

        if self
            .alias_tables(state)
            .get_other(state.module, expected, alias_scope, name)
            .is_some()
        {
            state.errors += 1;
            self.emit(
                state,
                span,
                WrongAliasKind::diag(
                    &display_name,
                    alias_kind_name(expected),
                    alias_kind_name(other_alias_kind(expected)),
                ),
            );
            return;
        }

        // No alias of either kind matches. In type position this is not an
        // error: the name may denote a dialect type or a nominal type that is
        // only bound during type inference, so leave it untouched and let a
        // later phase decide. In attribute position `#name` is unambiguously an
        // alias reference, so an unknown one is still reported.
        if expected == AliasKind::Attr {
            state.errors += 1;
            self.emit_unknown_alias(state, span, alias_scope, name, expected, &display_name);
        }
    }

    fn alias_tables<'a>(&self, state: &'a AliasResolverState<'_>) -> &'a AliasTables {
        state.alias_tables
    }

    fn alias_name(
        &self,
        state: &AliasResolverState<'_>,
        name: IdentifierId,
        kind: AliasKind,
    ) -> String {
        format!("{}{}", alias_sigil(kind), state.module.get_ident(name))
    }

    fn emit(
        &self,
        state: &AliasResolverState<'_>,
        loc: impl Into<IrDiagnosticLoc>,
        diagnostic: impl dark_lang_diagnostics::errors::IntoDiag,
    ) {
        state.diagnostics.error(loc, diagnostic);
    }

    fn emit_unknown_alias(
        &self,
        state: &AliasResolverState<'_>,
        span: TokenSpanIndex,
        alias_scope: OpId,
        name: IdentifierId,
        expected: AliasKind,
        display_name: &str,
    ) {
        let suggestions =
            self.alias_tables(state)
                .suggestions(state.module, expected, alias_scope, name);
        let candidates: Vec<_> = suggestions.iter().map(String::as_str).collect();

        state.diagnostics.error_with(
            span,
            UnknownAlias::diag(display_name, alias_kind_name(expected)),
            |mut diagnostic| {
                if let Some((suggested, dist)) = closest_match(display_name, &candidates, 3) {
                    let confidence = match dist {
                        1 => "1 character off",
                        2 => "2 characters off",
                        _ => "similar name",
                    };
                    diagnostic = diagnostic.help_relative(
                        Span::new(0, display_name.len()),
                        AnnotatedString::builder()
                            .plain("did you mean ")
                            .expected(format!("`{suggested}`"))
                            .plain("? (")
                            .emphasis(confidence)
                            .plain(")")
                            .build(),
                    );
                }

                diagnostic
            },
        );
    }

    fn emit_duplicate_alias(
        &self,
        state: &AliasResolverState<'_>,
        name: &str,
        duplicate_source: TokenSpanIndex,
        first_source: TokenSpanIndex,
    ) {
        state
            .diagnostics
            .error_with(duplicate_source, DuplicateAlias::diag(name), |builder| {
                builder.group(|g| {
                    g.note_at_loc(
                        IrDiagnosticLoc::from(first_source),
                        FirstAlias::diag(name).message,
                    )
                })
            });
    }
}

fn alias_sigil(kind: AliasKind) -> &'static str {
    match kind {
        AliasKind::Type => "!",
        AliasKind::Attr => "#",
    }
}

fn alias_kind_name(kind: AliasKind) -> &'static str {
    match kind {
        AliasKind::Type => "type",
        AliasKind::Attr => "attribute",
    }
}

fn other_alias_kind(kind: AliasKind) -> AliasKind {
    match kind {
        AliasKind::Type => AliasKind::Attr,
        AliasKind::Attr => AliasKind::Type,
    }
}

fn alias_value_kind_name(value: &AliasValue) -> &'static str {
    match value {
        AliasValue::Type(..) => "type",
        AliasValue::AttrValue(..) => "attribute",
        AliasValue::Global(..) => "global",
        AliasValue::Dialect { .. } => "dialect",
    }
}

fn loc_or(loc: TokenSpanIndex, fallback: TokenSpanIndex) -> TokenSpanIndex {
    if loc.is_valid() { loc } else { fallback }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use dark_lang_diagnostics::{
        code_registry,
        consumer::{Consumer, StringConsumer},
    };

    use crate::{
        parser::{
            ir::{
                attr::AttrValue,
                types::{FloatKind, Type},
            },
            pass::PassManager,
            passes::AliasResolver,
        },
        testing::compile,
    };

    fn resolve(source: &str) -> crate::testing::Compiled {
        let compiled = compile(source);
        assert!(
            compiled.diagnostics.is_empty(),
            "parse diagnostics before alias resolution:\n{}",
            compiled.diagnostics
        );

        let mut module = compiled.module;
        let capture = StringConsumer::new();
        let consumer: Arc<dyn Consumer> = capture.clone();
        let mut passes = PassManager::new();
        passes.add_pass(AliasResolver);
        passes
            .run(compiled.ctx.clone(), &mut module, consumer, code_registry())
            .expect("alias resolution should pass");
        assert!(
            capture.take().is_empty(),
            "unexpected alias diagnostics emitted"
        );

        crate::testing::Compiled {
            ctx: compiled.ctx,
            module,
            diagnostics: String::new(),
        }
    }

    #[test]
    fn resolves_type_alias_in_function_parameter() {
        let compiled = resolve(
            "!I = !i32
func.def @f(%a: !I) { ^entry: ctrl.unreachable }",
        );

        let function = compiled
            .module
            .body_ops(compiled.module.root)
            .find_map(|op| compiled.module.op_func(op))
            .expect("function op");
        assert_eq!(
            compiled.ctx.get_type(function.params[0].ty),
            Some(&Type::Integer(32))
        );
    }

    #[test]
    fn named_struct_resolves_to_a_structural_aggregate() {
        use crate::parser::ir::types::AggregateKind;
        let compiled = resolve(
            "!Point = struct.def { x: !i32, y: !f32 }
func.def @f(%p: !Point) { ^entry: ctrl.unreachable }",
        );
        let Type::Aggregate { kind, fields } = single_param_type(&compiled) else {
            panic!("expected an aggregate");
        };
        assert_eq!(kind, AggregateKind::Struct);
        let names: Vec<&str> = fields
            .iter()
            .map(|f| compiled.module.get_ident(f.name))
            .collect();
        assert_eq!(names, ["x", "y"]);
        assert_eq!(
            compiled.ctx.get_type(fields[0].ty),
            Some(&Type::Integer(32))
        );
        assert_eq!(
            compiled.ctx.get_type(fields[1].ty),
            Some(&Type::Float(FloatKind::F32))
        );
    }

    #[test]
    fn generic_struct_instantiates_its_field_types() {
        let compiled = resolve(
            "!Pair(!T, !U) = struct.def { first: !T, second: !U }
func.def @f(%p: !Pair<!i32, !f32>) { ^entry: ctrl.unreachable }",
        );
        let Type::Aggregate { fields, .. } = single_param_type(&compiled) else {
            panic!("expected an aggregate");
        };
        assert_eq!(
            (
                compiled.ctx.get_type(fields[0].ty),
                compiled.ctx.get_type(fields[1].ty)
            ),
            (Some(&Type::Integer(32)), Some(&Type::Float(FloatKind::F32)))
        );
    }

    #[test]
    fn union_def_resolves_to_a_union_aggregate() {
        use crate::parser::ir::types::AggregateKind;
        let compiled = resolve(
            "!S = union.def { i: !i64, f: !f64 }
func.def @f(%s: !S) { ^entry: ctrl.unreachable }",
        );
        let Type::Aggregate { kind, .. } = single_param_type(&compiled) else {
            panic!("expected an aggregate");
        };
        assert_eq!(kind, AggregateKind::Union);
    }

    #[test]
    fn duplicate_struct_field_reports_e061() {
        // Emitted at conversion, so it shows up in the compile diagnostics.
        let compiled = compile("!Dup = struct.def { x: !i32, x: !f32 }");
        assert!(
            compiled.diagnostics.contains("E061"),
            "{}",
            compiled.diagnostics
        );
    }

    #[test]
    fn by_value_recursive_struct_reports_e062() {
        let compiled = compile("!Bad = struct.def { self: !Bad }");
        assert!(compiled.diagnostics.is_empty(), "{}", compiled.diagnostics);
        let capture = StringConsumer::new();
        let consumer: Arc<dyn Consumer> = capture.clone();
        let mut module = compiled.module;
        let mut passes = PassManager::new();
        passes.add_pass(AliasResolver);
        let _ = passes.run(compiled.ctx, &mut module, consumer, code_registry());
        let diagnostics = capture.take();
        assert!(diagnostics.contains("E062"), "{diagnostics}");
    }

    #[test]
    fn mutually_recursive_structs_through_ptr_are_finite() {
        // A ↔ B by pointer has finite size — no E062.
        let compiled = resolve(
            "!A = struct.def { b: !ptr(!B) }
!B = struct.def { a: !ptr(!A) }
func.def @f(%a: !A) { ^entry: ctrl.unreachable }",
        );
        // `resolve` asserts no diagnostics; just confirm the aggregate resolved.
        assert!(matches!(
            single_param_type(&compiled),
            Type::Aggregate { .. }
        ));
    }

    #[test]
    fn recursive_struct_through_ptr_resolves_finitely() {
        // The self-reference `!Node` sits behind `!ptr`, so resolution keeps it
        // nominal (unexpanded) and terminates. `resolve` asserts no diagnostics.
        let compiled = resolve(
            "!Node = struct.def { val: !i32, next: !ptr(!Node) }
func.def @f(%n: !Node) { ^entry: ctrl.unreachable }",
        );
        let Type::Aggregate { fields, .. } = single_param_type(&compiled) else {
            panic!("expected an aggregate");
        };
        // The recursive field stays a `Ptr` to an unexpanded `Named` handle.
        assert!(matches!(
            compiled.ctx.get_type(fields[1].ty),
            Some(Type::Ptr(_))
        ));
    }

    #[test]
    fn tuple_builtin_is_not_treated_as_alias() {
        let compiled = resolve(
            "!Pair(!T, !U) = !tuple<!T, !U>
func.def @f(%a: !tuple<!i32, !f32>) { ^entry: ctrl.unreachable }",
        );

        let function = compiled
            .module
            .body_ops(compiled.module.root)
            .find_map(|op| compiled.module.op_func(op))
            .expect("function op");
        let Some(Type::Tuple(elements)) = compiled.ctx.get_type(function.params[0].ty) else {
            panic!(
                "expected tuple type, got {:?}",
                compiled.ctx.get_type(function.params[0].ty)
            );
        };
        assert_eq!(elements.len(), 2);
    }

    /// The element type of the single param of `@f`, expected to be a resolved
    /// parametric-alias instantiation.
    fn single_param_type(compiled: &crate::testing::Compiled) -> Type {
        let function = compiled
            .module
            .body_ops(compiled.module.root)
            .find_map(|op| compiled.module.op_func(op))
            .expect("function op");
        compiled
            .ctx
            .get_type(function.params[0].ty)
            .expect("param type")
            .clone()
    }

    #[test]
    fn type_parameter_alias_inlines_at_use_site() {
        // `!Pair<!i32, !f32>` substitutes the type parameters into the body.
        let compiled = resolve(
            "!Pair(!T, !U) = !tuple<!T, !U>
func.def @f(%a: !Pair<!i32, !f32>) { ^entry: ctrl.unreachable }",
        );
        let Type::Tuple(elements) = single_param_type(&compiled) else {
            panic!("expected tuple");
        };
        assert_eq!(
            (
                compiled.ctx.get_type(elements[0]),
                compiled.ctx.get_type(elements[1])
            ),
            (Some(&Type::Integer(32)), Some(&Type::Float(FloatKind::F32)))
        );
    }

    #[test]
    fn value_param_typed_type_is_accepted_as_a_type_param() {
        // `%T: !type` is the long-hand spelling of the canonical `!T`.
        let compiled = resolve(
            "!Pair(%T: !type, %U: !type) = !tuple<%T, %U>
func.def @f(%a: !Pair<!i32, !f32>) { ^entry: ctrl.unreachable }",
        );
        let Type::Tuple(elements) = single_param_type(&compiled) else {
            panic!("expected tuple");
        };
        assert_eq!(
            (
                compiled.ctx.get_type(elements[0]),
                compiled.ctx.get_type(elements[1])
            ),
            (Some(&Type::Integer(32)), Some(&Type::Float(FloatKind::F32)))
        );
    }

    #[test]
    fn type_parameter_shadows_a_same_named_alias() {
        // Inside `!Alias`, `!T` is the parameter, not the global `!T = !i32`;
        // outside it, `!T` still resolves to the global alias.
        let compiled = resolve(
            "!T = !i32
!Alias(!T) = !tuple<!T>
func.def @f(%a: !Alias<!f32>, %b: !T) { ^entry: ctrl.unreachable }",
        );
        let function = compiled
            .module
            .body_ops(compiled.module.root)
            .find_map(|op| compiled.module.op_func(op))
            .expect("function op");
        let Some(Type::Tuple(elements)) = compiled.ctx.get_type(function.params[0].ty) else {
            panic!("expected tuple for %a");
        };
        assert_eq!(
            compiled.ctx.get_type(elements[0]),
            Some(&Type::Float(FloatKind::F32)),
            "the parameter must win inside the alias body"
        );
        assert_eq!(
            compiled.ctx.get_type(function.params[1].ty),
            Some(&Type::Integer(32)),
            "the global alias must still resolve outside the parameter scope"
        );
    }

    #[test]
    fn nested_parametric_alias_defers_until_all_args_known() {
        // `!Wrap` mentions `!Pair<!T, !i32>` with `!T` still free; `!Pair` must
        // not inline there. It inlines once `!Wrap<!f64>` binds `!T`.
        let compiled = resolve(
            "!Pair(!T, !U) = !tuple<!T, !U>
!Wrap(!T) = !Pair<!T, !i32>
func.def @f(%a: !Wrap<!f64>) { ^entry: ctrl.unreachable }",
        );
        let Type::Tuple(elements) = single_param_type(&compiled) else {
            panic!("expected tuple");
        };
        assert_eq!(
            (
                compiled.ctx.get_type(elements[0]),
                compiled.ctx.get_type(elements[1])
            ),
            (Some(&Type::Float(FloatKind::F64)), Some(&Type::Integer(32)))
        );
    }

    #[test]
    fn const_parameter_binds_a_symbolic_array_dim() {
        // The `%N` dim in the body is bound to the const argument `3`.
        use crate::parser::ir::types::Dim;
        let compiled = resolve(
            "!Array(!T, %N: const(i32)) = !array<!T, %N>
func.def @f(%a: !Array<!i32, 3>) { ^entry: ctrl.unreachable }",
        );
        let Type::Array(elem, dim) = single_param_type(&compiled) else {
            panic!("expected array");
        };
        assert_eq!(compiled.ctx.get_type(elem), Some(&Type::Integer(32)));
        assert_eq!(dim, Dim::Fixed(3));
    }

    #[test]
    fn parametric_alias_arity_is_reported() {
        let compiled = compile(
            "!Pair(!T, !U) = !tuple<!T, !U>
func.def @f(%a: !Pair<!i32>) { ^entry: ctrl.unreachable }",
        );
        let capture = StringConsumer::new();
        let consumer: Arc<dyn Consumer> = capture.clone();
        let mut module = compiled.module;
        let mut passes = PassManager::new();
        passes.add_pass(AliasResolver);
        let _ = passes.run(compiled.ctx, &mut module, consumer, code_registry());
        assert!(capture.take().contains("E084"));
    }

    #[test]
    fn structural_builtin_types_are_not_treated_as_aliases() {
        let compiled = resolve(
            "func.def @f(
  %p: !ptr<!i32>,
  %z: !complex<!f32>,
  %o: !opaque<\"llvm\", \"ptr\">,
  %c: !const(!i32)
) { ^entry: ctrl.unreachable }",
        );

        let function = compiled
            .module
            .body_ops(compiled.module.root)
            .find_map(|op| compiled.module.op_func(op))
            .expect("function op");
        assert!(matches!(
            compiled.ctx.get_type(function.params[0].ty),
            Some(Type::Ptr(_))
        ));
        assert!(matches!(
            compiled.ctx.get_type(function.params[1].ty),
            Some(Type::Complex(_))
        ));
        assert!(matches!(
            compiled.ctx.get_type(function.params[2].ty),
            Some(Type::Opaque { .. })
        ));
        // `!const(!T)` is a transparent qualifier — a bit on the base type id.
        assert!(function.params[3].ty.is_const());
    }

    #[test]
    fn unknown_type_names_are_left_untouched_not_rejected() {
        // `!fn` and `!const(..)` are not aliases; the resolver defers instead of
        // reporting E082, since a dialect or type inference may bind them later.
        // `resolve` asserts the pass succeeds and emits no diagnostics.
        resolve(
            "func.def @adder() -> !fn {
^entry:
  %r = func.ref @adder : !fn
  ctrl.ret %r : !fn
}
func.def @cm(%x: !const(!i32)) -> !i32 { ^e: ctrl.ret %x : !i32 }",
        );
    }

    #[test]
    fn resolves_attr_alias_in_function_attrs() {
        let compiled = resolve(
            "#flag = true
func.def @f() #{ tag = #flag } { ^entry: ctrl.unreachable }",
        );

        let function = compiled
            .module
            .body_ops(compiled.module.root)
            .find_map(|op| compiled.module.op_func(op))
            .expect("function op");
        let attrs = compiled
            .ctx
            .get_attr(function.attrs)
            .expect("function attrs");
        assert!(
            attrs
                .iter()
                .any(|(_, value)| matches!(value, AttrValue::Bool(true, _))),
            "expected #flag to resolve to true, got {attrs:?}"
        );
    }

    #[test]
    fn resolves_quoted_absolute_attr_alias_path_in_alias_declaration() {
        let compiled = resolve(
            "#root_attr = #{level = 0, name = \"root\"}
module @a {
  #from_root = #\"::root_attr\"
  func.def @f() #{root = #from_root} { ^entry: ctrl.unreachable }
}",
        );

        assert!(
            compiled.module.aliases.is_empty(),
            "resolved native aliases should be removed"
        );

        let function = compiled
            .module
            .body_ops(compiled.module.root)
            .flat_map(|op| compiled.module.body_ops(op))
            .find_map(|op| compiled.module.op_func(op))
            .expect("nested function op");
        let attrs = compiled
            .ctx
            .get_attr(function.attrs)
            .expect("function attrs");
        assert!(
            attrs
                .iter()
                .any(|(_, value)| matches!(value, AttrValue::Dict(_, _))),
            "expected quoted alias path to resolve to root dictionary, got {attrs:?}"
        );
    }
}
