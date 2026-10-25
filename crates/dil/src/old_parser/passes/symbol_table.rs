use ahash::AHashMap;
use dark_lang_common::{index::Index, lexer::token_buffer::TokenIndex, value_store::IdentifierId};
use dark_lang_diagnostics::{
    annotated_string::AnnotatedString,
    emitter::Emitter,
    errors::diganostic_error::{
        CallArityMismatch, CallTypeMismatch, DuplicateSymbol, UnresolvedSymbol,
    },
};
use smallvec::SmallVec;

use crate::old_parser::{
    ir::{
        block::Op,
        context::Context,
        func::{FuncFlags, FuncInfo},
        ids::{OpId, TypeId},
        module::IrModule,
        operand::IrOperand,
        types::{IrType, IrTypeSig},
    },
    op::{CallTarget, OpFlags},
    pass::{
        AnalysisPreservation, OpAnchor, OpRefMut, Pass, PassContext, PassResult,
        analysis::AnalysisManager,
    },
    passes::{
        subtype::{Subst, assignable, assignable_cost},
        type_inference::fmt_ty,
    },
    state::diag,
    utils::closest_match,
};

#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct SymbolTables {
    tables: AHashMap<OpId, AHashMap<IdentifierId, OpId>>,
    parent_table: AHashMap<OpId, OpId>,
}

/// Two symbols share a name in one scope.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Collision {
    pub table: OpId,
    pub name: IdentifierId,
    pub first: OpId,
    pub second: OpId,
}

impl SymbolTables {
    pub fn build(module: &IrModule) -> (Self, Vec<Collision>) {
        let mut st = SymbolTables::default();
        let mut dups = Vec::new();
        st.visit_table(module, module.root, &mut dups);
        (st, dups)
    }

    /// Populate one scope's table from its direct members, recursing into any
    /// nested `IS_SYMBOL_TABLE` children.
    fn visit_table(&mut self, module: &IrModule, table_op: OpId, dups: &mut Vec<Collision>) {
        self.tables.entry(table_op).or_default();

        for member in module.body_ops(table_op) {
            let op = module.op(member);

            if op.flags.contains(OpFlags::IS_SYMBOL) && op.sym_name.is_valid() {
                let map = self.tables.get_mut(&table_op).expect("table just inserted");
                if let Some(prev) = map.insert(op.sym_name, member) {
                    dups.push(Collision {
                        table: table_op,
                        name: op.sym_name,
                        first: prev,
                        second: member,
                    });
                }
            }

            if op.flags.contains(OpFlags::IS_SYMBOL_TABLE) {
                self.parent_table.insert(member, table_op);
                self.visit_table(module, member, dups);
            }
        }
    }

    /// Direct lookup in one table only (no ancestor walk).
    pub fn lookup_in(&self, table: OpId, name: IdentifierId) -> Option<OpId> {
        self.tables.get(&table)?.get(&name).copied()
    }

    /// Look up `name` from `table`, walking up enclosing scopes. Inner shadows
    /// outer (MLIR `lookupNearestSymbolFrom`).
    pub fn lookup_nearest(&self, mut table: OpId, name: IdentifierId) -> Option<OpId> {
        loop {
            if let Some(op) = self.lookup_in(table, name) {
                return Some(op);
            }
            table = *self.parent_table.get(&table)?; // up one scope
        }
    }

    /// Resolve a nested path `@a::@b::@c` from `table` — each leading segment
    /// must name a nested table; the last names the symbol.
    pub fn lookup_path(&self, mut table: OpId, path: &[IdentifierId]) -> Option<OpId> {
        let (last, mid) = path.split_last()?;
        for seg in mid {
            table = self.lookup_nearest(table, *seg)?;
        }
        self.lookup_nearest(table, *last)
    }

    /// Names defined directly in one table.
    pub fn table_names(&self, table: OpId) -> impl Iterator<Item = IdentifierId> + '_ {
        self.tables
            .get(&table)
            .into_iter()
            .flat_map(|m| m.keys().copied())
    }

    /// (name, defining op) entries of one table.
    pub fn table_entries(&self, table: OpId) -> impl Iterator<Item = (IdentifierId, OpId)> + '_ {
        self.tables
            .get(&table)
            .into_iter()
            .flat_map(|m| m.iter().map(|(&n, &o)| (n, o)))
    }

    /// All symbol names visible from `table`, walking up enclosing scopes.
    pub fn visible_names(&self, mut table: OpId) -> Vec<IdentifierId> {
        let mut out = Vec::new();
        loop {
            out.extend(self.table_names(table));
            match self.parent_table.get(&table) {
                Some(&up) => table = up,
                None => break,
            }
        }
        out
    }

    /// All (name, op) entries visible from `table`, walking up enclosing scopes.
    pub fn visible_entries(&self, mut table: OpId) -> SmallVec<[(IdentifierId, OpId); 8]> {
        let mut out = SmallVec::new();
        loop {
            out.extend(self.table_entries(table));
            match self.parent_table.get(&table) {
                Some(&up) => table = up,
                None => break,
            }
        }
        out
    }

    /// The table that should hold the LAST segment of a path (resolving all the
    /// leading segments). For a bare name this is `table` itself. `None` if a
    /// leading segment fails to resolve to a nested table.
    pub fn enclosing_for_path(&self, table: OpId, segs: &[IdentifierId]) -> Option<OpId> {
        if segs.len() <= 1 {
            return Some(table);
        }
        let mut cur = table;
        for seg in &segs[..segs.len() - 1] {
            cur = self.lookup_nearest(cur, *seg)?;
        }
        Some(cur)
    }
}

/// Pass: build scoped symbol tables, report duplicate symbols (E064), and
/// resolve every `@`-reference (`IrOperand::Global`) against its enclosing
/// scope (E063 on miss).
pub struct SymbolResolutionPass;

impl Pass for SymbolResolutionPass {
    fn name(&self) -> &'static str {
        "symbol-resolution"
    }

    fn anchor(&self) -> OpAnchor {
        OpAnchor::Module
    }

    fn run(
        &mut self,
        op: OpRefMut<'_>,
        _am: &mut AnalysisManager,
        ctx: &mut PassContext,
        emitter: &Emitter<'_, TokenIndex>,
    ) -> PassResult {
        let ir_ctx = ctx.ir_ctx.clone();
        let module = op.module();
        let (tables, dups) = SymbolTables::build(module);

        // Duplicate symbols — point at the redefinition, note the original.
        for c in &dups {
            let name = module.get_ident(c.name);
            let tok = module.op(c.second).op_name_token;
            if !tok.is_valid() {
                continue;
            }
            let span = module.get_token_span(tok);
            let mut b = emitter
                .error(span.start_index(), DuplicateSymbol::message(name))
                .code(DuplicateSymbol::CODE)
                .set_primary_marker_len(span.len());
            // Secondary annotation at the first definition.
            let first_tok = module.op(c.first).op_name_token;
            if first_tok.is_valid() {
                let first_loc = module.get_token_span(first_tok).start_index();
                // Marker covers the whole `@name` (`@` + identifier).
                let marker_len = name.chars().count() + 1;
                b = b
                    .begin_annotation()
                    .note(
                        Some(first_loc),
                        AnnotatedString::builder()
                            .styled(format!("@{name}"), diag::EXAMPLE)
                            .plain(" first defined here")
                            .build(),
                    )
                    .set_marker_len(marker_len)
                    .end_annotation();
            }
            b.emit().ok();
        }

        // Resolve every `@ref`, threading the enclosing symbol table.
        let mut unresolved = 0usize;
        resolve_refs(
            &ir_ctx,
            module,
            module.root,
            module.root,
            &tables,
            emitter,
            &mut unresolved,
        );

        if dups.is_empty() && unresolved == 0 {
            PassResult::Success
        } else {
            PassResult::Failure
        }
    }

    fn preserved_analyses(&self) -> AnalysisPreservation {
        AnalysisPreservation::none()
    }
}

/// Walk the op tree, threading the nearest enclosing `IS_SYMBOL_TABLE` op as
/// `table`. For each `Global` operand, resolve against `table`; emit E063 on
/// miss.
fn resolve_refs(
    ctx: &Context,
    module: &IrModule,
    op_id: OpId,
    table: OpId,
    tables: &SymbolTables,
    emitter: &Emitter<'_, TokenIndex>,
    unresolved: &mut usize,
) {
    let op = module.op(op_id);

    // Entering a symbol-table op switches the current scope.
    let table = if op.flags.contains(OpFlags::IS_SYMBOL_TABLE) {
        op_id
    } else {
        table
    };

    for (i, operand) in op.operands.iter().enumerate() {
        if let IrOperand::Global(name) = operand {
            // A `@a::b::c` ref collapses to one ident `"a::b::c"`. Split into
            // segments and resolve as a nested path; a bare name walks scopes.
            let name_str = module.get_ident(*name);
            let is_path = name_str.contains("::");
            // Path segments — almost always 1–3 deep, inline.
            let segs: SmallVec<[IdentifierId; 4]> = if is_path {
                name_str
                    .split("::")
                    .map(|s| module.intern_ident(s))
                    .collect()
            } else {
                smallvec::smallvec![*name]
            };
            let resolved = if is_path {
                tables.lookup_path(table, &segs)
            } else {
                tables.lookup_nearest(table, *name)
            };
            if resolved.is_none() {
                *unresolved += 1;
                if let Some(&idx) = op.operand_spans.get(i).filter(|i| i.is_valid()) {
                    let span = module.get_token_span(idx);
                    let suggestion = suggest_symbol(
                        ctx,
                        module,
                        tables,
                        table,
                        name_str,
                        &segs,
                        op.type_sig.as_ref(),
                    );
                    let mut b = emitter
                        .error(span.start_index(), UnresolvedSymbol::message(name_str))
                        .code(UnresolvedSymbol::CODE)
                        .set_primary_marker_len(span.len());
                    match suggestion {
                        Some(Suggestion::Name(sugg)) => {
                            b = b.help(
                                AnnotatedString::builder()
                                    .plain("a symbol named ")
                                    .styled(format!("@{sugg}"), diag::EXAMPLE)
                                    .plain(" exists — did you mean that?")
                                    .build(),
                            );
                        }
                        Some(Suggestion::TypeMatches(names)) => {
                            let mut ab = AnnotatedString::builder().plain(
                                "no similarly-named symbol; these have a matching signature: ",
                            );
                            let n = names.len();
                            for (k, name) in names.iter().enumerate() {
                                // Oxford "or": "a or b", "a, b, or c".
                                if k > 0 {
                                    ab = ab.plain(if k == n - 1 {
                                        if n > 2 { ", or " } else { " or " }
                                    } else {
                                        ", "
                                    });
                                }
                                ab = ab.styled(format!("@{name}"), diag::EXAMPLE);
                            }
                            b = b.help(ab.build());
                        }
                        None => {}
                    }
                    b.emit().ok();
                }
            }
        }
    }

    // Call-check: any `IS_CALL` op (func/async/llvm) — decode via the owning
    // dialect, resolve callee, verify arity + arg/return types.
    if op.flags.contains(OpFlags::IS_CALL) {
        check_call(ctx, module, op, table, tables, emitter, unresolved);
    }

    // Recurse into child ops.
    for &region in &op.regions {
        for &block in &module.region(region).blocks {
            for child in module.block_ops(block) {
                resolve_refs(ctx, module, child, table, tables, emitter, unresolved);
            }
        }
    }
}

/// Resolve a callee name (`@a` or `@a::b`) to its defining op within `table`.
fn resolve_callee(
    module: &IrModule,
    tables: &SymbolTables,
    table: OpId,
    name: IdentifierId,
) -> Option<OpId> {
    let s = module.get_ident(name);
    if s.contains("::") {
        let segs: SmallVec<[IdentifierId; 4]> =
            s.split("::").map(|x| module.intern_ident(x)).collect();
        tables.lookup_path(table, &segs)
    } else {
        tables.lookup_nearest(table, name)
    }
}

/// Verify one call op: arity (variadic-aware) + each arg assignable to the
/// callee's param, returns to expected outputs. Bumps `errors` per diagnostic.
fn check_call(
    ctx: &Context,
    module: &IrModule,
    op: &Op,
    table: OpId,
    tables: &SymbolTables,
    emitter: &Emitter<'_, TokenIndex>,
    errors: &mut usize,
) {
    let Some(dialect) = op.dialect.and_then(|d| ctx.dialects.read().find_dialect(d)) else {
        return;
    };
    let Some(ci) = dialect.call_info(module, op) else {
        return;
    };

    // Callee signature. `param_tys` must be owned — `Direct` projects `.ty` out
    // of `IrParam`, so both arms unify on `Vec<TypeId>`. `callee_name` is an
    // interned `&'static str` (no alloc).
    let (param_tys, ret_tys, callee_flags, callee_name): (
        Vec<TypeId>,
        Vec<TypeId>,
        FuncFlags,
        &str,
    ) = match ci.callee {
        CallTarget::Direct(name) => {
            let Some(opid) = resolve_callee(module, tables, table, name) else {
                return; // unresolved → already E063'd
            };
            let Some(f) = module.op_func(opid) else {
                return; // resolved to a non-func symbol → not callable (skip for now)
            };
            (
                f.params.iter().map(|p| p.ty).collect(),
                f.ret_ty.clone(),
                f.flags,
                module.get_ident(name),
            )
        }
        CallTarget::Indirect(vid) => {
            let ty = module.value(vid).ty;
            match ctx.get_type(ty) {
                Some(IrType::FuncType { inputs, outputs }) => (
                    inputs.clone(),
                    outputs.clone(),
                    FuncFlags::empty(),
                    "<indirect>",
                ),
                _ => return, // not a function value — a type pass catches this
            }
        }
    };

    let fixed = param_tys.len();
    let n_args = ci.arg_operands.len();
    let variadic = callee_flags.contains(FuncFlags::VARIADIC);

    // Diagnostics that aren't tied to a specific argument point at the callee
    // (`@name` operand), not the `func.call` keyword.
    let callee_span = op
        .operand_spans
        .first()
        .filter(|s| s.is_valid())
        .map(|&s| module.get_token_span(s))
        .unwrap_or_else(|| module.get_token_span(op.src_token));

    // Arity.
    let arity_bad = if variadic {
        n_args < fixed
    } else {
        n_args != fixed
    };
    if arity_bad {
        *errors += 1;
        let expected = if variadic {
            format!("at least {fixed}")
        } else {
            fixed.to_string()
        };
        let span = callee_span;
        emitter
            .error(
                span.start_index(),
                CallArityMismatch::message(callee_name, &expected, n_args),
            )
            .code(CallArityMismatch::CODE)
            .set_primary_marker_len(span.len())
            .emit()
            .ok();
        return; // arity wrong → positional type-check meaningless
    }

    // Types — one shared subst for generic consistency. Only the fixed prefix is
    // checked; the variadic tail is unchecked.
    let mut subst = Subst::default();
    for (k, &operand_idx) in ci.arg_operands.iter().enumerate().take(fixed) {
        let IrOperand::Ssa(vid) = op.operands[operand_idx] else {
            continue;
        };
        let arg_ty = module.value(vid).ty;
        let param_ty = param_tys[k];
        if !arg_ty.is_valid() || !param_ty.is_valid() {
            continue; // Pending/Poison/unresolved — defer
        }
        if !assignable(ctx, arg_ty, param_ty, &mut subst) {
            *errors += 1;
            let arg_name = format!("%{}", module.get_ident(module.value(vid).name));
            let span = module.get_token_span(op.operand_spans[operand_idx]);
            emitter
                .error(
                    span.start_index(),
                    CallTypeMismatch::message(
                        &arg_name,
                        callee_name,
                        &fmt_ty(ctx, module, param_ty),
                        &fmt_ty(ctx, module, arg_ty),
                    ),
                )
                .code(CallTypeMismatch::CODE)
                .set_primary_marker_len(span.len())
                .emit()
                .ok();
        }
    }

    // Return assignability (callee output → expected output, same subst).
    if let Some(sig) = op.type_sig.as_ref() {
        for (i, (&ret, &expected)) in ret_tys.iter().zip(sig.outputs.iter()).enumerate() {
            if ret.is_valid() && expected.is_valid() && !assignable(ctx, ret, expected, &mut subst)
            {
                *errors += 1;
                // Name the bound result if present, else a positional label.
                let what = op
                    .results
                    .get(i)
                    .map(|&v| format!("%{}", module.get_ident(module.value(v).name)))
                    .unwrap_or_else(|| format!("result {i}"));
                let span = callee_span;
                emitter
                    .error(
                        span.start_index(),
                        CallTypeMismatch::message(
                            &what,
                            callee_name,
                            &fmt_ty(ctx, module, expected),
                            &fmt_ty(ctx, module, ret),
                        ),
                    )
                    .code(CallTypeMismatch::CODE)
                    .set_primary_marker_len(span.len())
                    .emit()
                    .ok();
            }
        }
    }
}

/// Total assignability cost of calling `f` with signature `sig` (sum of per-arg
/// + per-return costs, one shared subst for generic consistency). `None` if any
/// position is unassignable. Lower = tighter match.
fn sig_cost(ctx: &Context, f: &FuncInfo, sig: &IrTypeSig, subst: &mut Subst) -> Option<u32> {
    let mut total = 0u32;
    for (p, &arg) in f.params.iter().zip(sig.inputs.iter()) {
        total = total.saturating_add(assignable_cost(ctx, arg, p.ty, subst)?);
    }
    for (&ret, &expected) in f.ret_ty.iter().zip(sig.outputs.iter()) {
        total = total.saturating_add(assignable_cost(ctx, ret, expected, subst)?);
    }
    Some(total)
}

/// A "did you mean?" hint for an unresolved `@ref`.
enum Suggestion {
    /// Closest spelling — one corrected full ref string.
    Name(String),
    /// No close name; symbols whose signature matches the call (full ref strings).
    /// Capped at `MAX_TYPE_MATCHES`, so it never spills to the heap.
    TypeMatches(SmallVec<[String; MAX_TYPE_MATCHES]>),
}

/// Max signature-matched symbols to list when spelling is too far.
const MAX_TYPE_MATCHES: usize = 3;

/// Suggest a fix for an unresolved `@ref`. First try the closest spelling among
/// candidate symbols; if none is close enough and the use site carries a type
/// signature (e.g. `func.call`), fall back to the symbols whose own signature
/// matches that one. Path prefixes (`a::b::`) are preserved; only the last
/// segment varies.
fn suggest_symbol(
    ctx: &Context,
    module: &IrModule,
    tables: &SymbolTables,
    table: OpId,
    name_str: &str,
    segs: &[IdentifierId],
    call_sig: Option<&IrTypeSig>,
) -> Option<Suggestion> {
    let last = *segs.last()?;
    let last_str = module.get_ident(last);

    // Candidate (name, op) entries + the path prefix to re-prepend. For a path,
    // entries of the table that should hold the last segment; for a bare name,
    // everything visible from `table`.
    let (entries, prefix): (SmallVec<[(IdentifierId, OpId); 8]>, &str) =
        match tables.enclosing_for_path(table, segs) {
            Some(parent) if segs.len() > 1 => (
                tables.table_entries(parent).collect(),
                &name_str[..name_str.rfind("::").unwrap() + 2],
            ),
            _ => (tables.visible_entries(table), ""),
        };

    // 1. Closest spelling. Threshold scales with name length (1..=3 edits).
    let names: SmallVec<[&str; 8]> = entries.iter().map(|&(n, _)| module.get_ident(n)).collect();
    let threshold = (last_str.chars().count() / 3).clamp(1, 3);
    if let Some((best, _)) = closest_match(last_str, &names, threshold) {
        return Some(Suggestion::Name(format!("{prefix}{best}")));
    }

    // 2. Type-match fallback — only when the use site has a signature.
    // Score every candidate by total assignability cost (exact < generic < any),
    // sort best-first, take the top MAX.
    let sig = call_sig?;
    let mut ranked: Vec<(u32, String)> = Vec::new();
    for &(n, op) in &entries {
        let Some(f) = module.op_func(op) else {
            continue;
        };
        if f.params.len() != sig.inputs.len() || f.ret_ty.len() != sig.outputs.len() {
            continue;
        }
        let mut subst = Subst::default();
        let Some(cost) = sig_cost(ctx, f, sig, &mut subst) else {
            continue;
        };
        ranked.push((cost, format!("{prefix}{}", module.get_ident(n))));
    }
    if ranked.is_empty() {
        return None;
    }
    ranked.sort_by_key(|(cost, _)| *cost); // best (lowest cost) first
    ranked.truncate(MAX_TYPE_MATCHES);
    Some(Suggestion::TypeMatches(
        ranked.into_iter().map(|(_, name)| name).collect(),
    ))
}
