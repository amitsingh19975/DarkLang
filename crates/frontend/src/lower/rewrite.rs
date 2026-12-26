//! Lowers Dark `rewrite(...) { ... }`, `@fact`, and `@cost` declarations into DIL `"rewrite.fact"`
//! and `"rewrite.rule"` metadata ops for the Stage 1 high-level e-graph pass (`hl-egraph`).
//!
//! Supports both concrete monomorphic rules and generic / `extend` rules: each rewrite clause is
//! specialized via type-directed unification against all lowered concrete function instances in
//! `lw.fn_sigs`, ensuring LHS and RHS have identical concrete Dark & DIL types and demand-lowering
//! missing concrete RHS specializations (plain or generic `extend` methods).

use std::collections::{HashMap, HashSet};

use dark_lang_dil::builder::prelude::*;

use super::{FnSigInfo, Instance, LowerStop, Lowerer};
use crate::comptime::value::CtValue;
use crate::ids::{EntityId, FileId, TypeId};
use crate::session::Session;
use crate::units::stages::Stages;
use crate::units::{EntityStage, Key, UnitId};
use crate::syntax::{NodeId, NodeKind as K, Tok};
use crate::types::header::{FnCost, Header};
use crate::types::ty::Type;
use crate::units::entity::EntityKind;

/// Converts a function's [`FnCost`] annotation into a DIL `cost = { ... }` dict attribute.
pub(super) fn cost_attr(cost: &FnCost) -> Option<Attr> {
    let mut entries: Vec<(&str, Attr)> = Vec::new();
    if let Some(a) = cost.alloc {
        entries.push(("alloc", Attr::int(i128::from(a))));
    }
    if let Some(w) = &cost.work {
        entries.push(("work", Attr::str(w.as_str())));
    }
    if let Some(c) = cost.cycles {
        entries.push(("cycles", Attr::int(i128::from(c))));
    }
    (!entries.is_empty()).then(|| Attr::dict(entries))
}

/// Collects all `FileId`s that contain at least one lowered function in `lw.names`.
fn touched_files(s: &Session, lw: &Lowerer) -> Vec<FileId> {
    let mut seen = HashSet::new();
    let mut files = Vec::new();
    for inst in lw.names.keys() {
        let f = s.entities.get(inst.f).file;
        if seen.insert(f) {
            files.push(f);
        }
    }
    files
}

/// A `K::Rewrite` node plus optional enclosing `K::Extend` restriction (e.g., integer-only laws).
struct FileRewrite {
    node: NodeId,
    /// When `true`, only specialize clauses whose outer result type is an integer type (used for
    /// integer-associative reductions inside `extend $T where ... Integer(...)`).
    require_int_ret: bool,
}

/// Collects all `K::Rewrite` nodes in `file` (top-level, `name :: rewrite(...)`, and inside `extend`).
fn file_rewrites(s: &Session, file: FileId) -> Vec<FileRewrite> {
    let tree = s.sources.tree(file);
    let toks = s.sources.lexed(file);
    let ids = s.stores.identifiers();
    let mut out = Vec::new();
    let root = tree.root();
    for item in tree.nodes(root) {
        match tree.kind(item) {
            K::Rewrite => out.push(FileRewrite { node: item, require_int_ret: false }),
            K::Const => {
                let val = tree.child(item, 3);
                if tree.kind(val) == K::Rewrite {
                    out.push(FileRewrite { node: val, require_int_ret: false });
                }
            }
            K::Extend => {
                let where_node = tree.child(item, 2);
                let require_int_ret = tree.tokens(where_node).any(|t| {
                    toks.get_kind(t) == Tok::Identifier && ids.get(toks.get_identifier(t)) == "Integer"
                });
                for m in tree.nodes(item).skip(3) {
                    match tree.kind(m) {
                        K::Rewrite => out.push(FileRewrite { node: m, require_int_ret }),
                        K::Const if tree.kind(tree.child(m, 3)) == K::Rewrite => {
                            out.push(FileRewrite { node: tree.child(m, 3), require_int_ret });
                        }
                        _ => {}
                    }
                }
            }
            _ => {}
        }
    }
    out
}

/// Collects all `@fact` function declarations in `files`: `(name, join_str)` directly from the CST
/// (so bodyless `@fact` declarations work even when never called at runtime).
fn collect_facts(s: &Session, files: &[FileId]) -> HashMap<String, String> {
    let ids = s.stores.identifiers();
    let c = &s.common;
    let mut facts = HashMap::new();
    for &file in files {
        let tree = s.sources.tree(file);
        let toks = s.sources.lexed(file);
        let mut scan_decl = |item: NodeId| {
            if tree.kind(item) != K::Const {
                return;
            }
            let attrs = tree.child(item, 0);
            if tree.kind(attrs) != K::Attrs {
                return;
            }
            let attr_node = tree.nodes(attrs).filter(|&a| tree.kind(a) == K::Attr).find(|&a| {
                tree.nodes(a).next().is_some_and(|p| {
                    tree.kind(p) == K::Name
                        && tree.token(p).is_some_and(|at| {
                            toks.get_kind(at) == Tok::Identifier && toks.get_identifier(at) == c.fact
                        })
                })
            });
            let Some(attr_node) = attr_node else { return };
            let Some(name) = node_ident(s, file, tree.child(item, 1)) else { return };
            let mut join = "or".to_owned();
            for arg in tree.nodes(attr_node).skip(1) {
                if tree.kind(arg) != K::NamedArg {
                    continue;
                }
                let name_node = tree.child(arg, 0);
                let val_node = tree.child(arg, 1);
                let Some(tok) = tree.tokens(name_node).next() else { continue };
                if toks.get_kind(tok) == Tok::Identifier && toks.get_identifier(tok) == c.join {
                    for vt in tree.tokens(val_node) {
                        match toks.get_kind(vt) {
                            Tok::Identifier => {
                                join = ids.get(toks.get_identifier(vt)).to_owned();
                                break;
                            }
                            Tok::Operator => {
                                join = match ids.get(toks.get_identifier(vt)) {
                                    "&&" => "and".to_owned(),
                                    _ => "or".to_owned(),
                                };
                                break;
                            }
                            Tok::StringLiteral => {
                                join = s.stores.string_literals().get(toks.get_string_literal(vt)).to_owned();
                                break;
                            }
                            _ => {}
                        }
                    }
                }
            }
            facts.insert(name, join);
        };
        for &(item, _) in &tree.block_members {
            scan_decl(item);
        }
        for item in tree.nodes(tree.root()) {
            match tree.kind(item) {
                K::Const => scan_decl(item),
                K::Extend => {
                    for m in tree.nodes(item).skip(3) {
                        scan_decl(m);
                    }
                }
                _ => {}
            }
        }
    }
    facts
}

#[derive(Clone, Debug)]
struct LoweredFn {
    inst: Instance,
    sym: String,
    sig: Option<FnSigInfo>,
}

/// Maps bare function/method names to all their lowered concrete instances, declared functions, and `@fact`s.
struct SymbolMap {
    /// All lowered concrete instances grouped by bare function/method name (sorted by symbol for determinism).
    by_name: HashMap<String, Vec<LoweredFn>>,
    /// All declared functions & `extend` methods in touched files (plain or generic, excluding `@fact`s),
    /// for demand-lowering RHS callees like `binarySearch(xs, k)` or `binarySearch(xs: Slice($T), k: T)`.
    declared_by_name: HashMap<String, Vec<EntityId>>,
    /// Declared `@fact` names in touched files.
    facts: HashMap<String, String>,
}

impl SymbolMap {
    fn build(s: &Session, lw: &Lowerer, files: &[FileId], facts: HashMap<String, String>) -> Self {
        let ids = s.stores.identifiers();
        let file_set: HashSet<FileId> = files.iter().copied().collect();
        let mut by_name: HashMap<String, Vec<LoweredFn>> = HashMap::new();
        for (inst, sym) in &lw.names {
            if let Some(name) = s.entities.get(inst.f).name {
                by_name
                    .entry(ids.get(name).to_owned())
                    .or_default()
                    .push(LoweredFn {
                        inst: inst.clone(),
                        sym: sym.clone(),
                        sig: lw.fn_sigs.get(inst).cloned(),
                    });
            }
        }
        for list in by_name.values_mut() {
            list.sort_by(|a, b| a.sym.cmp(&b.sym));
        }
        let mut declared_by_name: HashMap<String, Vec<EntityId>> = HashMap::new();
        for i in 0..s.entities.len() {
            let e = EntityId::new(i as i32);
            let ent = s.entities.get(e);
            if !file_set.contains(&ent.file) || !matches!(ent.kind, EntityKind::Function(_)) {
                continue;
            }
            let Some(name) = ent.name else { continue };
            let name_str = ids.get(name).to_owned();
            if facts.contains_key(&name_str) {
                continue;
            }
            if let Some(Header::Function(h)) = s.entities.header(e)
                && h.fact_join.is_some()
            {
                continue;
            }
            declared_by_name.entry(name_str).or_default().push(e);
        }
        Self { by_name, declared_by_name, facts }
    }

    fn matches_sig(&self, f: &LoweredFn, arity: usize, want_ty: Option<ValTy>) -> bool {
        let Some(sig) = &f.sig else {
            return true;
        };
        if sig.dark_params.len() != arity {
            return false;
        }
        if let Some(w) = want_ty {
            if let Some(wd) = w.dark
                && sig.dark_ret != wd
            {
                return false;
            }
            if w.dark.is_none()
                && let Some(wi) = w.dil
                && sig.dil_ret != Some(wi)
            {
                return false;
            }
        }
        true
    }
}

/// Concrete Dark + DIL type pair tracked during type-directed pattern unification.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
struct ValTy {
    dark: Option<TypeId>,
    dil: Option<Ty>,
}

impl ValTy {
    fn merge(self, other: Self) -> Option<Self> {
        let dark = match (self.dark, other.dark) {
            (Some(a), Some(b)) if a != b => return None,
            (Some(a), _) | (_, Some(a)) => Some(a),
            (None, None) => None,
        };
        let dil = match (self.dil, other.dil) {
            // When Dark types match exactly, allow DIL ABI differences (e.g. large struct returned as
            // `struct<...>` and passed to the next call by pointer as `!llvm.ptr`).
            (Some(a), Some(b)) if a != b && dark.is_none() => return None,
            (Some(a), _) | (_, Some(a)) => Some(a),
            (None, None) => None,
        };
        Some(Self { dark, dil })
    }
}

#[derive(Clone, Debug)]
struct ExprMatch {
    sexpr: String,
    ty: ValTy,
    var_tys: HashMap<String, ValTy>,
}

/// Extracts parameter names from a `K::Rewrite`'s `Params` child (`child(rw, 1)`).
fn rewrite_params(s: &Session, file: FileId, rw: NodeId) -> HashSet<String> {
    let tree = s.sources.tree(file);
    let toks = s.sources.lexed(file);
    let ids = s.stores.identifiers();
    let mut vars = HashSet::new();
    let params = tree.child(rw, 1);
    if tree.kind(params) != K::Params {
        return vars;
    }
    for p in tree.nodes(params) {
        if tree.kind(p) != K::Param {
            continue;
        }
        let name_node = tree.child(p, 2);
        for tok in tree.tokens(name_node) {
            if toks.get_kind(tok) == Tok::Identifier {
                vars.insert(ids.get(toks.get_identifier(tok)).to_owned());
                break;
            }
        }
    }
    vars
}

fn node_ident(s: &Session, file: FileId, n: NodeId) -> Option<String> {
    let tree = s.sources.tree(file);
    let toks = s.sources.lexed(file);
    let ids = s.stores.identifiers();
    for tok in tree.tokens(n) {
        if toks.get_kind(tok) == Tok::Identifier {
            return Some(ids.get(toks.get_identifier(tok)).to_owned());
        }
    }
    None
}

fn node_op(s: &Session, file: FileId, n: NodeId) -> Option<String> {
    let tree = s.sources.tree(file);
    let toks = s.sources.lexed(file);
    let ids = s.stores.identifiers();
    for tok in tree.tokens(n) {
        if toks.get_kind(tok) == Tok::Operator {
            return Some(ids.get(toks.get_identifier(tok)).to_owned());
        }
    }
    None
}

fn is_dark_int(s: &Session, ty: TypeId) -> bool {
    matches!(
        s.types.get(ty),
        Type::Int { .. } | Type::Index { .. } | Type::Within { .. }
    )
}

fn is_dark_float(s: &Session, ty: TypeId) -> bool {
    matches!(s.types.get(ty), Type::Float { .. })
}

fn dil_binop(s: &Session, op: &str, operand_ty: ValTy) -> Option<&'static str> {
    let is_float = operand_ty.dark.is_some_and(|t| is_dark_float(s, t));
    match (op, is_float) {
        ("+", false) => Some("arith.addi"),
        ("-", false) => Some("arith.subi"),
        ("*", false) => Some("arith.muli"),
        ("+", true) => Some("arith.addf"),
        ("-", true) => Some("arith.subf"),
        ("*", true) => Some("arith.mulf"),
        ("&", false) => Some("arith.andi"),
        ("|", false) => Some("arith.ori"),
        ("^", false) => Some("arith.xori"),
        _ => None,
    }
}

/// Decomposes a `K::Call` into `(callee_name, arg_nodes)` (putting receiver first for method syntax `x.f(a)`,
/// while omitting static type receivers like `Vec(T).fromIter(it)`).
fn call_parts(s: &Session, file: FileId, n: NodeId) -> Option<(String, Vec<NodeId>)> {
    let tree = s.sources.tree(file);
    let callee = tree.child(n, 0);
    let mut args = Vec::new();
    let fn_name = match tree.kind(callee) {
        K::Name => node_ident(s, file, callee)?,
        K::Member => {
            let recv = tree.child(callee, 0);
            let is_type_recv = match tree.kind(recv) {
                K::Name => node_ident(s, file, recv)
                    .is_some_and(|id| id.chars().next().is_some_and(|c| c.is_ascii_uppercase())),
                K::Call => node_ident(s, file, tree.child(recv, 0))
                    .is_some_and(|id| id.chars().next().is_some_and(|c| c.is_ascii_uppercase())),
                _ => false,
            };
            if !is_type_recv {
                args.push(recv);
            }
            node_ident(s, file, tree.child(callee, 1))?
        }
        _ => return None,
    };
    args.extend(tree.nodes(n).skip(1));
    Some((fn_name, args))
}

/// Matches a pattern expression `n` against all consistent lowered concrete specializations in `syms`.
fn match_lhs_expr(
    s: &Session,
    file: FileId,
    n: NodeId,
    vars: &HashSet<String>,
    syms: &SymbolMap,
    want_ty: Option<ValTy>,
    env: &HashMap<String, ValTy>,
) -> Vec<ExprMatch> {
    let tree = s.sources.tree(file);
    let toks = s.sources.lexed(file);
    match tree.kind(n) {
        K::Paren => match_lhs_expr(s, file, tree.child(n, 0), vars, syms, want_ty, env),
        K::Name => {
            let Some(name) = node_ident(s, file, n) else { return Vec::new() };
            if vars.contains(&name) {
                let existing = env.get(&name).copied().unwrap_or_default();
                let merged = match want_ty {
                    Some(w) => match existing.merge(w) {
                        Some(m) => m,
                        None => return Vec::new(),
                    },
                    None => existing,
                };
                let mut out_env = env.clone();
                out_env.insert(name.clone(), merged);
                return vec![ExprMatch {
                    sexpr: format!("?{name}"),
                    ty: merged,
                    var_tys: out_env,
                }];
            }
            if let Some(list) = syms.by_name.get(&name) {
                return list
                    .iter()
                    .take(1)
                    .map(|f| ExprMatch {
                        sexpr: format!("@\"{}\"", f.sym),
                        ty: ValTy::default(),
                        var_tys: env.clone(),
                    })
                    .collect();
            }
            Vec::new()
        }
        K::Int => {
            let Some(tok) = tree.tokens(n).next() else { return Vec::new() };
            let Some(v) = toks.value_store.get_int(&toks.get_int_literal(tok)).to_i128() else {
                return Vec::new();
            };
            vec![ExprMatch {
                sexpr: v.to_string(),
                ty: want_ty.unwrap_or_default(),
                var_tys: env.clone(),
            }]
        }
        K::Bool => {
            let Some(tok) = tree.tokens(n).next() else { return Vec::new() };
            let lit = if toks.get_kind(tok) == Tok::TrueLiteral { "true" } else { "false" };
            vec![ExprMatch {
                sexpr: lit.to_owned(),
                ty: want_ty.unwrap_or_default(),
                var_tys: env.clone(),
            }]
        }
        K::Call => {
            let Some((fn_name, arg_nodes)) = call_parts(s, file, n) else { return Vec::new() };
            if syms.facts.contains_key(&fn_name) {
                let mut states = vec![(Vec::<String>::new(), env.clone())];
                for &an in &arg_nodes {
                    let mut next = Vec::new();
                    for (acc_args, cur_env) in states {
                        for m in match_lhs_expr(s, file, an, vars, syms, None, &cur_env) {
                            let mut a = acc_args.clone();
                            a.push(m.sexpr);
                            next.push((a, m.var_tys));
                        }
                    }
                    states = next;
                }
                return states
                    .into_iter()
                    .map(|(a, e)| ExprMatch {
                        sexpr: format!("({fn_name} {})", a.join(" ")),
                        ty: ValTy::default(),
                        var_tys: e,
                    })
                    .collect();
            }
            let Some(cands) = syms.by_name.get(&fn_name) else { return Vec::new() };
            let mut out = Vec::new();
            for cand in cands {
                if !syms.matches_sig(cand, arg_nodes.len(), want_ty) {
                    continue;
                }
                let mut states = vec![(Vec::<String>::new(), env.clone())];
                for (i, &an) in arg_nodes.iter().enumerate() {
                    let arg_want = cand.sig.as_ref().map(|sig| ValTy {
                        dark: sig.dark_params.get(i).copied(),
                        dil: sig.dil_params.get(i).copied(),
                    });
                    let mut next = Vec::new();
                    for (acc_args, cur_env) in states {
                        for m in match_lhs_expr(s, file, an, vars, syms, arg_want, &cur_env) {
                            let mut a = acc_args.clone();
                            a.push(m.sexpr);
                            next.push((a, m.var_tys));
                        }
                    }
                    states = next;
                    if states.is_empty() {
                        break;
                    }
                }
                let ret_ty = cand.sig.as_ref().map_or_else(ValTy::default, |sig| ValTy {
                    dark: Some(sig.dark_ret),
                    dil: sig.dil_ret,
                });
                for (a, e) in states {
                    let sexpr = if a.is_empty() {
                        format!("(@\"{}\")", cand.sym)
                    } else {
                        format!("(@\"{}\" {})", cand.sym, a.join(" "))
                    };
                    out.push(ExprMatch { sexpr, ty: ret_ty, var_tys: e });
                }
            }
            out
        }
        K::Binary => {
            let Some(op) = node_op(s, file, n) else { return Vec::new() };
            let mut out = Vec::new();
            for am in match_lhs_expr(s, file, tree.child(n, 0), vars, syms, want_ty, env) {
                let b_want = want_ty.or(Some(am.ty));
                for bm in match_lhs_expr(s, file, tree.child(n, 1), vars, syms, b_want, &am.var_tys) {
                    let Some(ty) = am.ty.merge(bm.ty) else { continue };
                    let Some(dil_op) = dil_binop(s, &op, ty) else { continue };
                    out.push(ExprMatch {
                        sexpr: format!("({dil_op} {} {})", am.sexpr, bm.sexpr),
                        ty,
                        var_tys: bm.var_tys,
                    });
                }
            }
            out
        }
        _ => Vec::new(),
    }
}

/// Resolves an RHS expression using concrete types bound in `var_tys` and expected result type `want_ty`.
fn resolve_rhs_expr(
    s: &Session,
    file: FileId,
    n: NodeId,
    vars: &HashSet<String>,
    var_tys: &HashMap<String, ValTy>,
    locals: &HashMap<String, (String, ValTy)>,
    syms: &SymbolMap,
    want_ty: Option<ValTy>,
) -> Option<(String, ValTy)> {
    let tree = s.sources.tree(file);
    let toks = s.sources.lexed(file);
    match tree.kind(n) {
        K::Paren => resolve_rhs_expr(s, file, tree.child(n, 0), vars, var_tys, locals, syms, want_ty),
        K::Name => {
            let name = node_ident(s, file, n)?;
            if let Some((subst, ty)) = locals.get(&name) {
                let merged = match want_ty {
                    Some(w) => ty.merge(w)?,
                    None => *ty,
                };
                return Some((subst.clone(), merged));
            }
            if vars.contains(&name) {
                let ty = var_tys.get(&name).copied().unwrap_or_default();
                let merged = match want_ty {
                    Some(w) => ty.merge(w)?,
                    None => ty,
                };
                return Some((format!("?{name}"), merged));
            }
            let cand = syms.by_name.get(&name)?.first()?;
            Some((format!("@\"{}\"", cand.sym), ValTy::default()))
        }
        K::Int => {
            let tok = tree.tokens(n).next()?;
            let v = toks.value_store.get_int(&toks.get_int_literal(tok)).to_i128()?;
            Some((v.to_string(), want_ty.unwrap_or_default()))
        }
        K::Bool => {
            let tok = tree.tokens(n).next()?;
            let lit = if toks.get_kind(tok) == Tok::TrueLiteral { "true" } else { "false" };
            Some((lit.to_owned(), want_ty.unwrap_or_default()))
        }
        K::Member => {
            let (base, _) = resolve_rhs_expr(s, file, tree.child(n, 0), vars, var_tys, locals, syms, None)?;
            let field_node = tree.child(n, 1);
            let field = if let Some(ident) = node_ident(s, file, field_node) {
                ident
            } else {
                let tok = tree.tokens(field_node).next()?;
                if toks.get_kind(tok) == Tok::IntLiteral {
                    toks.value_store.get_int(&toks.get_int_literal(tok)).to_i128()?.to_string()
                } else {
                    return None;
                }
            };
            Some((format!("(struct.extract {base} {field})"), want_ty.unwrap_or_default()))
        }
        K::Call => {
            if let Some((g_name, f_name)) = detect_compose_call(s, file, n, vars) {
                let g_ty = var_tys.get(&g_name).copied()?;
                let f_ty = var_tys.get(&f_name).copied()?;
                let cands = syms.by_name.get("compose")?;
                let chosen = cands.iter().find(|cand| {
                    let Some(sig) = &cand.sig else { return false };
                    if sig.dark_params.len() != 2 {
                        return false;
                    }
                    let p0 = ValTy { dark: Some(sig.dark_params[0]), dil: sig.dil_params.first().copied() };
                    let p1 = ValTy { dark: Some(sig.dark_params[1]), dil: sig.dil_params.get(1).copied() };
                    g_ty.merge(p0).is_some() && f_ty.merge(p1).is_some()
                })?;
                let ret_ty = chosen.sig.as_ref().map_or_else(ValTy::default, |sig| ValTy {
                    dark: Some(sig.dark_ret),
                    dil: sig.dil_ret,
                });
                return Some((format!("(@\"{}\" ?{g_name} ?{f_name})", chosen.sym), ret_ty));
            }
            let (fn_name, arg_nodes) = call_parts(s, file, n)?;
            let mut resolved_args: Vec<(String, ValTy)> = Vec::with_capacity(arg_nodes.len());
            for &an in &arg_nodes {
                resolved_args.push(resolve_rhs_expr(s, file, an, vars, var_tys, locals, syms, None)?);
            }
            if syms.facts.contains_key(&fn_name) {
                let arg_strs: Vec<&str> = resolved_args.iter().map(|(x, _)| x.as_str()).collect();
                return Some((format!("({fn_name} {})", arg_strs.join(" ")), ValTy::default()));
            }
            let cands = syms.by_name.get(&fn_name)?;
            let chosen = cands.iter().find(|cand| {
                if !syms.matches_sig(cand, resolved_args.len(), want_ty) {
                    return false;
                }
                let Some(sig) = &cand.sig else { return true };
                resolved_args.iter().enumerate().all(|(i, (_, aty))| {
                    let pty = ValTy {
                        dark: sig.dark_params.get(i).copied(),
                        dil: sig.dil_params.get(i).copied(),
                    };
                    aty.merge(pty).is_some()
                })
            })?;
            let ret_ty = chosen.sig.as_ref().map_or_else(ValTy::default, |sig| ValTy {
                dark: Some(sig.dark_ret),
                dil: sig.dil_ret,
            });
            let arg_strs: Vec<&str> = resolved_args.iter().map(|(x, _)| x.as_str()).collect();
            let sexpr = if arg_strs.is_empty() {
                format!("(@\"{}\")", chosen.sym)
            } else {
                format!("(@\"{}\" {})", chosen.sym, arg_strs.join(" "))
            };
            Some((sexpr, ret_ty))
        }
        K::Binary => {
            let op = node_op(s, file, n)?;
            let (a_s, a_ty) = resolve_rhs_expr(s, file, tree.child(n, 0), vars, var_tys, locals, syms, want_ty)?;
            let (b_s, b_ty) = resolve_rhs_expr(s, file, tree.child(n, 1), vars, var_tys, locals, syms, want_ty.or(Some(a_ty)))?;
            let ty = a_ty.merge(b_ty)?;
            let dil_op = dil_binop(s, &op, ty)?;
            Some((format!("({dil_op} {a_s} {b_s})"), ty))
        }
        _ => None,
    }
}

/// Matches nested placeholder composition `g(f(_))` on a rewrite RHS where `g` and `f` are
/// rewrite rule parameters, returning `(g_name, f_name)`.
fn detect_compose_call(s: &Session, file: FileId, n: NodeId, vars: &HashSet<String>) -> Option<(String, String)> {
    let tree = s.sources.tree(file);
    let mut cur = n;
    while tree.kind(cur) == K::Paren {
        cur = tree.child(cur, 0);
    }
    if tree.kind(cur) != K::Call {
        return None;
    }
    let mut kids = tree.nodes(cur);
    let g_node = kids.next()?;
    let inner = kids.next()?;
    if kids.next().is_some() || tree.kind(g_node) != K::Name || tree.kind(inner) != K::Call {
        return None;
    }
    let g_name = node_ident(s, file, g_node)?;
    if !vars.contains(&g_name) {
        return None;
    }
    let mut inner_kids = tree.nodes(inner);
    let f_node = inner_kids.next()?;
    let hole = inner_kids.next()?;
    if inner_kids.next().is_some() || tree.kind(f_node) != K::Name || tree.kind(hole) != K::Hole {
        return None;
    }
    let f_name = node_ident(s, file, f_node)?;
    if !vars.contains(&f_name) {
        return None;
    }
    Some((g_name, f_name))
}

/// Computes the Dark `TypeId` of `g(f(_))` given `g: fn(U) -> V` and `f: fn(T) -> U`.
fn composed_fn_ty(s: &Session, g_ty: Option<TypeId>, f_ty: Option<TypeId>) -> Option<TypeId> {
    let (g_ty, f_ty) = (g_ty?, f_ty?);
    let Type::Fn { params: gp, result: gr, moves: _, thin: gt, contextless: gc, once: go } = s.types.get(g_ty).clone() else {
        return None;
    };
    let Type::Fn { params: fp, result: fr, moves: fm, .. } = s.types.get(f_ty).clone() else {
        return None;
    };
    if gp.len() != 1 || fp.len() != 1 || fr != gp[0] {
        return None;
    }
    Some(s.types.intern(Type::Fn {
        params: fp,
        result: gr,
        moves: fm,
        thin: gt,
        contextless: gc,
        once: go,
    }))
}

/// Collects missing concrete RHS call targets `(fn_name, arg_tys)` from an RHS subtree so
/// `demand_rhs_callees` can instantiate both plain functions and generic 1-binder `extend` methods.
fn collect_rhs_demand(
    s: &Session,
    file: FileId,
    n: NodeId,
    vars: &HashSet<String>,
    var_tys: &HashMap<String, ValTy>,
    syms: &SymbolMap,
    out: &mut Vec<(String, Vec<ValTy>)>,
) -> Option<ValTy> {
    let tree = s.sources.tree(file);
    match tree.kind(n) {
        K::Paren => collect_rhs_demand(s, file, tree.child(n, 0), vars, var_tys, syms, out),
        K::Name => {
            let name = node_ident(s, file, n)?;
            vars.contains(&name).then(|| var_tys.get(&name).copied().unwrap_or_default())
        }
        K::Call => {
            if let Some((g_name, f_name)) = detect_compose_call(s, file, n, vars) {
                let g_ty = var_tys.get(&g_name).copied().unwrap_or_default();
                let f_ty = var_tys.get(&f_name).copied().unwrap_or_default();
                let arg_tys = vec![g_ty, f_ty];
                if let Some(cands) = syms.by_name.get("compose") {
                    if let Some(hit) = cands.iter().find(|cand| {
                        let Some(sig) = &cand.sig else { return false };
                        sig.dark_params.len() == 2
                            && arg_tys.iter().enumerate().all(|(i, aty)| {
                                let pty = ValTy {
                                    dark: sig.dark_params.get(i).copied(),
                                    dil: sig.dil_params.get(i).copied(),
                                };
                                aty.merge(pty).is_some()
                            })
                    }) {
                        return Some(hit.sig.as_ref().map_or_else(ValTy::default, |sig| ValTy {
                            dark: Some(sig.dark_ret),
                            dil: sig.dil_ret,
                        }));
                    }
                }
                out.push(("compose".to_owned(), arg_tys));
                let composed_dark = composed_fn_ty(s, g_ty.dark, f_ty.dark);
                return Some(ValTy { dark: composed_dark, dil: None });
            }
            let (fn_name, arg_nodes) = call_parts(s, file, n)?;
            let mut arg_tys = Vec::with_capacity(arg_nodes.len());
            for &an in &arg_nodes {
                arg_tys.push(
                    collect_rhs_demand(s, file, an, vars, var_tys, syms, out).unwrap_or_default(),
                );
            }
            if syms.facts.contains_key(&fn_name) {
                return Some(ValTy::default());
            }
            if let Some(cands) = syms.by_name.get(&fn_name) {
                if let Some(existing) = cands.iter().find(|cand| {
                    let Some(sig) = &cand.sig else { return true };
                    sig.dark_params.len() == arg_tys.len()
                        && arg_tys.iter().enumerate().all(|(i, aty)| {
                            let pty = ValTy {
                                dark: sig.dark_params.get(i).copied(),
                                dil: sig.dil_params.get(i).copied(),
                            };
                            aty.merge(pty).is_some()
                        })
                }) {
                    return Some(existing.sig.as_ref().map_or_else(ValTy::default, |sig| ValTy {
                        dark: Some(sig.dark_ret),
                        dil: sig.dil_ret,
                    }));
                }
            }
            out.push((fn_name, arg_tys));
            None
        }
        K::Binary => {
            let a = collect_rhs_demand(s, file, tree.child(n, 0), vars, var_tys, syms, out);
            let b = collect_rhs_demand(s, file, tree.child(n, 1), vars, var_tys, syms, out);
            a.or(b)
        }
        K::Block => {
            for stmt in tree.nodes(n) {
                match tree.kind(stmt) {
                    K::Var => {
                        let _ = collect_rhs_demand(s, file, tree.child(stmt, 3), vars, var_tys, syms, out);
                    }
                    K::RewriteClause => {
                        let _ = collect_rhs_demand(s, file, tree.child(stmt, 2), vars, var_tys, syms, out);
                    }
                    _ => {}
                }
            }
            None
        }
        _ => None,
    }
}

/// Unifies a generic parameter type `pat` (which may contain `Type::Param` / `CtValue::Param` owned by `fn_ent` or
/// `ext_owner`) against a concrete Dark `TypeId`, recording inferred bindings into `fn_binders`, `fn_consts`, and
/// `ext_binders`.
fn unify_generic_param(
    s: &Session,
    fn_ent: EntityId,
    ext_owner: Option<EntityId>,
    pat: TypeId,
    concrete: TypeId,
    fn_binders: &mut HashMap<u16, TypeId>,
    fn_consts: &mut HashMap<u16, CtValue>,
    ext_binders: &mut HashMap<u16, CtValue>,
) -> bool {
    let unify_ct = |p: &CtValue,
                    c: &CtValue,
                    fb: &mut HashMap<u16, TypeId>,
                    fc: &mut HashMap<u16, CtValue>,
                    eb: &mut HashMap<u16, CtValue>|
     -> bool {
        match (p, c) {
            (CtValue::Type(pt), CtValue::Type(ct)) => {
                unify_generic_param(s, fn_ent, ext_owner, *pt, *ct, fb, fc, eb)
            }
            (CtValue::Param { owner, index }, val) if *owner == fn_ent => match fc.get(index) {
                Some(prev) => prev == val,
                None => {
                    fc.insert(*index, val.clone());
                    true
                }
            },
            (CtValue::Param { owner, index }, val) if Some(*owner) == ext_owner => match eb.get(index) {
                Some(prev) => prev == val,
                None => {
                    eb.insert(*index, val.clone());
                    true
                }
            },
            _ => p == c,
        }
    };
    match (s.types.get(pat).clone(), s.types.get(concrete).clone()) {
        (Type::Param { owner, index }, _) if owner == fn_ent => match fn_binders.get(&index) {
            Some(&prev) => prev == concrete,
            None => {
                fn_binders.insert(index, concrete);
                true
            }
        },
        (Type::Param { owner, index }, _) if Some(owner) == ext_owner => {
            let val = CtValue::Type(concrete);
            match ext_binders.get(&index) {
                Some(prev) => *prev == val,
                None => {
                    ext_binders.insert(index, val);
                    true
                }
            }
        }
        (
            Type::Nominal { entity: e1, args: a1 },
            Type::Nominal { entity: e2, args: a2 },
        ) if e1 == e2 && a1.len() == a2.len() => a1
            .iter()
            .zip(a2.iter())
            .all(|(p, c)| unify_ct(p, c, fn_binders, fn_consts, ext_binders)),
        (Type::Ptr { pointee: p1 }, Type::Ptr { pointee: p2 }) => {
            unify_generic_param(s, fn_ent, ext_owner, p1, p2, fn_binders, fn_consts, ext_binders)
        }
        (Type::MemRef { elem: e1, dims: d1 }, Type::MemRef { elem: e2, dims: d2 }) => {
            unify_generic_param(s, fn_ent, ext_owner, e1, e2, fn_binders, fn_consts, ext_binders)
                && match (&d1, &d2) {
                    (None, None) => true,
                    (Some(a), Some(b)) => unify_ct(a, b, fn_binders, fn_consts, ext_binders),
                    _ => false,
                }
        }
        (Type::Array { elem: e1, len: l1 }, Type::Array { elem: e2, len: l2 }) => {
            unify_generic_param(s, fn_ent, ext_owner, e1, e2, fn_binders, fn_consts, ext_binders)
                && unify_ct(&l1, &l2, fn_binders, fn_consts, ext_binders)
        }
        (
            Type::Tuple { elems: e1, names: n1 },
            Type::Tuple { elems: e2, names: n2 },
        ) if e1.len() == e2.len() && n1 == n2 => e1.iter().zip(e2.iter()).all(|(&p, &c)| {
            unify_generic_param(s, fn_ent, ext_owner, p, c, fn_binders, fn_consts, ext_binders)
        }),
        (
            Type::Fn { params: p1, result: r1, moves: m1, thin: t1, contextless: c1, once: o1 },
            Type::Fn { params: p2, result: r2, moves: m2, thin: t2, contextless: c2, once: o2 },
        ) if p1.len() == p2.len() && m1 == m2 && t1 == t2 && c1 == c2 && o1 == o2 => {
            p1.iter().zip(p2.iter()).all(|(&a, &b)| {
                unify_generic_param(s, fn_ent, ext_owner, a, b, fn_binders, fn_consts, ext_binders)
            }) && unify_generic_param(s, fn_ent, ext_owner, r1, r2, fn_binders, fn_consts, ext_binders)
        }
        (
            Type::Within { base: b1, lo: l1, hi: h1 },
            Type::Within { base: b2, lo: l2, hi: h2 },
        ) => {
            unify_generic_param(s, fn_ent, ext_owner, b1, b2, fn_binders, fn_consts, ext_binders)
                && unify_ct(&l1, &l2, fn_binders, fn_consts, ext_binders)
                && unify_ct(&h1, &h2, fn_binders, fn_consts, ext_binders)
        }
        _ => pat == concrete,
    }
}

/// Attempts to instantiate a declared generic function or `extend` method `ent` for concrete runtime `arg_tys`.
fn instantiate_generic_rhs(s: &Session, ent: EntityId, arg_tys: &[ValTy]) -> Option<Instance> {
    let Header::Function(h) = s.entities.header(ent)? else {
        return None;
    };
    let run_params: Vec<&crate::types::header::Param> = h
        .params
        .iter()
        .filter(|p| p.kind == crate::types::header::ParamKind::Run)
        .collect();
    if run_params.len() != arg_tys.len() {
        return None;
    }
    let ext_owner = s.entities.get(ent).owner;
    let ext_len = ext_owner
        .and_then(|o| match s.entities.header(o) {
            Some(Header::Extension { binders, .. }) => Some(binders.len()),
            _ => None,
        })
        .unwrap_or(0);
    let mut fn_binders: HashMap<u16, TypeId> = HashMap::new();
    let mut fn_consts: HashMap<u16, CtValue> = HashMap::new();
    let mut ext_binders: HashMap<u16, CtValue> = HashMap::new();
    for (p, aty) in run_params.iter().zip(arg_tys.iter()) {
        let concrete = aty.dark?;
        if s.types.is_open(concrete) {
            return None;
        }
        if !unify_generic_param(
            s,
            ent,
            ext_owner,
            p.ty,
            concrete,
            &mut fn_binders,
            &mut fn_consts,
            &mut ext_binders,
        ) {
            return None;
        }
    }
    // Build `binders` vector sized to the highest bound index.
    let binders: Box<[Option<TypeId>]> = if let Some(&max_idx) = fn_binders.keys().max() {
        let mut v = vec![None; max_idx as usize + 1];
        for (idx, ty) in fn_binders {
            v[idx as usize] = Some(ty);
        }
        v.into_boxed_slice()
    } else {
        Box::new([])
    };
    let mut const_binders: Vec<(u16, CtValue)> = fn_consts.into_iter().collect();
    const_binders.sort_by_key(|(k, _)| *k);
    // Build `ext` vector if owned by a generic `extend`.
    let ext: Box<[CtValue]> = if ext_len > 0 {
        let mut v = Vec::with_capacity(ext_len);
        for i in 0..ext_len {
            v.push(ext_binders.remove(&(i as u16))?);
        }
        v.into_boxed_slice()
    } else {
        Box::new([])
    };
    Some(Instance {
        f: ent,
        binders,
        const_binders: const_binders.into_boxed_slice(),
        ext,
    })
}

/// Demand-enqueues RHS target callees (plain functions such as `binarySearch`/`mapInPlace`/`sincos`,
/// generic top-level functions such as `binarySearch(xs: Slice($T), k: T)`, AND generic `extend`
/// method specializations such as `xs.sum()` from `xs.rev().sum()`) into `lw.queue` whenever an
/// active rewrite rule's LHS matches lowered instances.
pub(super) fn demand_rhs_callees(
    s: &Session,
    stages: &Stages,
    lw: &mut Lowerer,
) -> Result<bool, LowerStop> {
    let files = touched_files(s, lw);
    if files.is_empty() {
        return Ok(false);
    }
    let mut all_rewrites: Vec<(FileId, Vec<FileRewrite>)> = Vec::new();
    for &file in &files {
        let rws = file_rewrites(s, file);
        if !rws.is_empty() {
            all_rewrites.push((file, rws));
        }
    }
    if all_rewrites.is_empty() {
        return Ok(false);
    }
    let facts = collect_facts(s, &files);
    let syms = SymbolMap::build(s, lw, &files, facts);
    let mut enqueued = false;
    let mut need_headers: Vec<Key> = Vec::new();

    for (file, rws) in all_rewrites {
        let tree = s.sources.tree(file);
        for frw in rws {
            let vars = rewrite_params(s, file, frw.node);
            let clauses: Vec<NodeId> = tree.nodes(frw.node).skip(3).collect();
            for cl in clauses {
                if tree.kind(cl) != K::RewriteClause {
                    continue;
                }
                let lhs_tuple = tree.child(cl, 0);
                let rhs = tree.child(cl, 2);
                let lhs_pats: Vec<NodeId> = tree.nodes(lhs_tuple).collect();
                if lhs_pats.is_empty() {
                    continue;
                }
                let empty_env = HashMap::new();
                // Match LHS patterns to get concrete `var_tys` environments.
                let mut envs: Vec<HashMap<String, ValTy>> = Vec::new();
                if lhs_pats.len() == 1 {
                    let pat = lhs_pats[0];
                    let target_pat = if tree.kind(pat) == K::Call
                        && node_ident(s, file, tree.child(pat, 0))
                            .is_some_and(|fn_name| syms.facts.contains_key(&fn_name))
                    {
                        match tree.nodes(pat).nth(1) {
                            Some(a) => a,
                            None => continue,
                        }
                    } else {
                        pat
                    };
                    for m in match_lhs_expr(s, file, target_pat, &vars, &syms, None, &empty_env) {
                        if frw.require_int_ret && !m.ty.dark.is_some_and(|t| is_dark_int(s, t)) {
                            continue;
                        }
                        envs.push(m.var_tys);
                    }
                } else {
                    let mut states = vec![empty_env];
                    for &pat in &lhs_pats {
                        if tree.kind(pat) != K::Var {
                            states.clear();
                            break;
                        }
                        let expr = tree.child(pat, 3);
                        let mut next = Vec::new();
                        for cur_env in states {
                            for m in match_lhs_expr(s, file, expr, &vars, &syms, None, &cur_env) {
                                next.push(m.var_tys);
                            }
                        }
                        states = next;
                    }
                    envs = states;
                }

                for var_tys in envs {
                    let mut missing = Vec::new();
                    let _ = collect_rhs_demand(s, file, rhs, &vars, &var_tys, &syms, &mut missing);
                    for (rc, arg_tys) in missing {
                        // 1. Declared plain or generic function / `extend` method in touched files.
                        if let Some(cands) = syms.declared_by_name.get(&rc) {
                            let mut matched_any = false;
                            for &ent in cands {
                                // Ensure candidate's header (and enclosing `extend` header) is built before matching.
                                let mut waiting = false;
                                if let Some(owner) = s.entities.get(ent).owner
                                    && s.entities.header(owner).is_none()
                                {
                                    if let Err(Some(k)) = stages.check_stage(UnitId::Entity(owner), EntityStage::Header) {
                                        if !need_headers.contains(&k) {
                                            need_headers.push(k);
                                        }
                                        waiting = true;
                                    }
                                }
                                if s.entities.header(ent).is_none() {
                                    if let Err(Some(k)) = stages.check_stage(UnitId::Entity(ent), EntityStage::Header) {
                                        if !need_headers.contains(&k) {
                                            need_headers.push(k);
                                        }
                                        waiting = true;
                                    }
                                }
                                if waiting {
                                    continue;
                                }
                                let Some(Header::Function(h)) = s.entities.header(ent) else {
                                    continue;
                                };
                                if h.fact_join.is_some() {
                                    continue;
                                }
                                let has_ext_binders = s.entities.get(ent).owner.is_some_and(|o| {
                                    matches!(s.entities.header(o), Some(Header::Extension { binders, .. }) if !binders.is_empty())
                                });
                                if !h.has_generic_params && !has_ext_binders {
                                    let inst = Instance {
                                        f: ent,
                                        binders: Box::new([]),
                                        const_binders: Box::new([]),
                                        ext: Box::new([]),
                                    };
                                    if !lw.names.contains_key(&inst) {
                                        let _ = lw.name(s, inst).map_err(LowerStop::Fail)?;
                                        enqueued = true;
                                    }
                                    matched_any = true;
                                    break;
                                }
                                if let Some(cand) = instantiate_generic_rhs(s, ent, &arg_tys) {
                                    if !lw.names.contains_key(&cand) {
                                        let _ = lw.name(s, cand).map_err(LowerStop::Fail)?;
                                        enqueued = true;
                                    }
                                    matched_any = true;
                                    break;
                                }
                            }
                            if matched_any {
                                continue;
                            }
                        }
                        // 2. Fallback: generic 1-binder `extend $T` method specialization from an already-lowered sibling.
                        if let Some(Some(recv_dark)) = arg_tys.first().map(|t| t.dark)
                            && !s.types.is_open(recv_dark)
                            && let Some(existing_list) = syms.by_name.get(&rc)
                        {
                            for orig in existing_list {
                                if orig.inst.ext.len() == 1
                                    && orig.inst.binders.is_empty()
                                    && orig.inst.const_binders.is_empty()
                                    && matches!(orig.inst.ext[0], CtValue::Type(_))
                                    && orig.sig.as_ref().is_some_and(|sig| {
                                        sig.dark_params.len() == arg_tys.len()
                                            && sig.dark_params.iter().skip(1).zip(arg_tys.iter().skip(1)).all(
                                                |(&p, aty)| aty.dark.is_none_or(|d| d == p),
                                            )
                                    })
                                {
                                    let cand = Instance {
                                        f: orig.inst.f,
                                        binders: Box::new([]),
                                        const_binders: Box::new([]),
                                        ext: Box::new([CtValue::Type(recv_dark)]),
                                    };
                                    if !lw.names.contains_key(&cand) {
                                        let _ = lw.name(s, cand).map_err(LowerStop::Fail)?;
                                        enqueued = true;
                                    }
                                    break;
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    if !need_headers.is_empty() {
        return Err(LowerStop::Need(need_headers));
    }
    Ok(enqueued)
}

fn guard_val_to_sexpr(s: &Session, file: FileId, n: NodeId, vars: &HashSet<String>, syms: &SymbolMap) -> Option<String> {
    let tree = s.sources.tree(file);
    let toks = s.sources.lexed(file);
    match tree.kind(n) {
        K::Paren => guard_val_to_sexpr(s, file, tree.child(n, 0), vars, syms),
        K::Int => {
            let tok = tree.tokens(n).next()?;
            toks.value_store.get_int(&toks.get_int_literal(tok)).to_i128().map(|v| v.to_string())
        }
        K::Name => {
            let name = node_ident(s, file, n)?;
            vars.contains(&name).then(|| format!("?{name}"))
        }
        K::Member => {
            // `Range(x).lo` / `Range(x).hi`
            let base = tree.child(n, 0);
            let field = node_ident(s, file, tree.child(n, 1))?;
            if tree.kind(base) == K::Call
                && node_ident(s, file, tree.child(base, 0)).as_deref() == Some("Range")
                && let Some(arg) = tree.nodes(base).nth(1)
                && let Some(vname) = node_ident(s, file, arg)
            {
                return Some(format!("(Range.{field} ?{vname})"));
            }
            None
        }
        K::Call => {
            let fname = node_ident(s, file, tree.child(n, 0))?;
            let arg = tree.nodes(n).nth(1)?;
            let vname = node_ident(s, file, arg)?;
            if fname == "Const" || syms.facts.contains_key(&fname) {
                Some(format!("({fname} ?{vname})"))
            } else {
                None
            }
        }
        _ => None,
    }
}

fn guard_to_sexpr(s: &Session, file: FileId, n: NodeId, vars: &HashSet<String>, syms: &SymbolMap) -> Option<String> {
    let tree = s.sources.tree(file);
    match tree.kind(n) {
        K::None => None,
        K::Paren => guard_to_sexpr(s, file, tree.child(n, 0), vars, syms),
        K::Prefix => {
            if node_op(s, file, n).as_deref() == Some("!") {
                let inner = guard_to_sexpr(s, file, tree.child(n, 0), vars, syms)?;
                return Some(format!("(not {inner})"));
            }
            None
        }
        K::Binary => {
            let op = node_op(s, file, n)?;
            match op.as_str() {
                "&&" => {
                    let a = guard_to_sexpr(s, file, tree.child(n, 0), vars, syms)?;
                    let b = guard_to_sexpr(s, file, tree.child(n, 1), vars, syms)?;
                    Some(format!("(and {a} {b})"))
                }
                "||" => {
                    let a = guard_to_sexpr(s, file, tree.child(n, 0), vars, syms)?;
                    let b = guard_to_sexpr(s, file, tree.child(n, 1), vars, syms)?;
                    Some(format!("(or {a} {b})"))
                }
                "==" | "!=" | "<" | "<=" | ">" | ">=" => {
                    let a = guard_val_to_sexpr(s, file, tree.child(n, 0), vars, syms)?;
                    let b = guard_val_to_sexpr(s, file, tree.child(n, 1), vars, syms)?;
                    Some(format!("({op} {a} {b})"))
                }
                _ => None,
            }
        }
        K::Call => {
            let fname = node_ident(s, file, tree.child(n, 0))?;
            let arg = tree.nodes(n).nth(1)?;
            let vname = node_ident(s, file, arg)?;
            if matches!(fname.as_str(), "Pure" | "Unique" | "Const") || syms.facts.contains_key(&fname) {
                Some(format!("({fname} ?{vname})"))
            } else {
                None
            }
        }
        _ => None,
    }
}

/// Emits `"rewrite.fact"` and `"rewrite.rule"` metadata ops into the DIL [`Builder`] for all
/// active concrete and generic-specialized rewrite rules in files touched by `lw`.
pub(super) fn emit_rewrites(s: &Session, lw: &Lowerer, b: &mut Builder) {
    let files = touched_files(s, lw);
    if files.is_empty() {
        return;
    }
    let mut all_rewrites: Vec<(FileId, Vec<FileRewrite>)> = Vec::new();
    for &file in &files {
        let rws = file_rewrites(s, file);
        if !rws.is_empty() {
            all_rewrites.push((file, rws));
        }
    }
    let facts = collect_facts(s, &files);
    if all_rewrites.is_empty() && facts.is_empty() {
        return;
    }

    // 1. Emit `"rewrite.fact"` declarations (sorted for determinism).
    let mut fact_list: Vec<(&String, &String)> = facts.iter().collect();
    fact_list.sort_by_key(|(k, _)| *k);
    for (name, join) in fact_list {
        b.op("rewrite.fact")
            .attr("name", Attr::str(name.as_str()))
            .attr("join", Attr::str(join.as_str()))
            .build();
    }
    if all_rewrites.is_empty() {
        return;
    }

    let syms = SymbolMap::build(s, lw, &files, facts);

    // 2. Emit specialized `"rewrite.rule"` clauses for every `K::Rewrite` in touched files.
    let mut rule_idx = 0usize;
    let mut emitted: HashSet<(String, String, Option<String>)> = HashSet::new();

    for (file, rws) in all_rewrites {
        let tree = s.sources.tree(file);
        for frw in rws {
            let vars = rewrite_params(s, file, frw.node);
            for cl in tree.nodes(frw.node).skip(3) {
                if tree.kind(cl) != K::RewriteClause {
                    continue;
                }
                let flags = tree.cst.node(cl).data.map_or(0, |d| d.get());
                let bidir = (flags & 1) != 0;
                let has_post_guard = (flags & 2) != 0;
                let lhs_tuple = tree.child(cl, 0);
                let guard_node = if has_post_guard { tree.child(cl, 3) } else { tree.child(cl, 1) };
                let rhs_node = tree.child(cl, 2);
                let lhs_pats: Vec<NodeId> = tree.nodes(lhs_tuple).collect();
                if lhs_pats.is_empty() {
                    continue;
                }
                let empty_env = HashMap::new();
                let empty_locals: HashMap<String, (String, ValTy)> = HashMap::new();

                // Case A: Fact propagation clause `Sorted(sort(xs)) => true` or `Sorted(filter(xs, p)) => Sorted(xs)`.
                if lhs_pats.len() == 1
                    && tree.kind(lhs_pats[0]) == K::Call
                    && let Some(fname) = node_ident(s, file, tree.child(lhs_pats[0], 0))
                    && syms.facts.contains_key(&fname)
                {
                    if let Some(arg) = tree.nodes(lhs_pats[0]).nth(1) {
                        for m in match_lhs_expr(s, file, arg, &vars, &syms, None, &empty_env) {
                            if let Some((val_s, _)) = resolve_rhs_expr(
                                s,
                                file,
                                rhs_node,
                                &vars,
                                &m.var_tys,
                                &empty_locals,
                                &syms,
                                None,
                            ) {
                                let key = (format!("fact:{fname}:{}", m.sexpr), val_s.clone(), None);
                                if emitted.insert(key) {
                                    b.op("rewrite.rule")
                                        .attr("fact", Attr::str(fname.as_str()))
                                        .attr("lhs", Attr::str(m.sexpr.as_str()))
                                        .attr("value", Attr::str(val_s.as_str()))
                                        .build();
                                }
                            }
                        }
                    }
                    continue;
                }

                let guard_s = guard_to_sexpr(s, file, guard_node, &vars, &syms);

                // Case B: Multi-pattern join `a := sin(x), b := cos(x) => { p := sincos(x); a => p.0; b => p.1 }`.
                if lhs_pats.len() >= 2 && tree.kind(rhs_node) == K::Block {
                    let mut bind_order: Vec<String> = Vec::new();
                    let mut expr_nodes: Vec<NodeId> = Vec::new();
                    let mut ok = true;
                    for &pat in &lhs_pats {
                        if tree.kind(pat) == K::Var {
                            let Some(bname) = node_ident(s, file, tree.child(pat, 1)) else {
                                ok = false;
                                break;
                            };
                            bind_order.push(bname);
                            expr_nodes.push(tree.child(pat, 3));
                        } else {
                            ok = false;
                            break;
                        }
                    }
                    if !ok {
                        continue;
                    }
                    let mut states: Vec<(Vec<String>, HashMap<String, ValTy>)> = vec![(Vec::new(), empty_env)];
                    for &en in &expr_nodes {
                        let mut next = Vec::new();
                        for (acc, cur_env) in states {
                            for m in match_lhs_expr(s, file, en, &vars, &syms, None, &cur_env) {
                                let mut a = acc.clone();
                                a.push(m.sexpr);
                                next.push((a, m.var_tys));
                            }
                        }
                        states = next;
                    }
                    for (lhs_strs, var_tys) in states {
                        let mut locals: HashMap<String, (String, ValTy)> = HashMap::new();
                        let mut rhs_map: HashMap<String, String> = HashMap::new();
                        for stmt in tree.nodes(rhs_node) {
                            match tree.kind(stmt) {
                                K::Var => {
                                    if let Some(lname) = node_ident(s, file, tree.child(stmt, 1))
                                        && let Some(res) = resolve_rhs_expr(
                                            s,
                                            file,
                                            tree.child(stmt, 3),
                                            &vars,
                                            &var_tys,
                                            &locals,
                                            &syms,
                                            None,
                                        )
                                    {
                                        locals.insert(lname, res);
                                    }
                                }
                                K::RewriteClause => {
                                    let tgt_tuple = tree.child(stmt, 0);
                                    if let Some(tgt) = tree.nodes(tgt_tuple).next()
                                        && let Some(tname) = node_ident(s, file, tgt)
                                        && let Some((es, _)) = resolve_rhs_expr(
                                            s,
                                            file,
                                            tree.child(stmt, 2),
                                            &vars,
                                            &var_tys,
                                            &locals,
                                            &syms,
                                            None,
                                        )
                                    {
                                        rhs_map.insert(tname, es);
                                    }
                                }
                                _ => {}
                            }
                        }
                        let rhs_strs: Option<Vec<String>> =
                            bind_order.iter().map(|bn| rhs_map.get(bn).cloned()).collect();
                        if let Some(rhs_strs) = rhs_strs {
                            let key = (lhs_strs.join(","), rhs_strs.join(","), guard_s.clone());
                            if !emitted.insert(key) {
                                continue;
                            }
                            let rname = format!("rw_{rule_idx}");
                            rule_idx += 1;
                            let lhs_attr = Attr::List(lhs_strs.iter().map(|x| Attr::str(x.as_str())).collect());
                            let rhs_attr = Attr::List(rhs_strs.iter().map(|x| Attr::str(x.as_str())).collect());
                            let mut op = b
                                .op("rewrite.rule")
                                .attr("name", Attr::str(rname.as_str()))
                                .attr("lhs", lhs_attr)
                                .attr("rhs", rhs_attr);
                            if let Some(gs) = &guard_s {
                                op = op.attr("guard", Attr::str(gs.as_str()));
                            }
                            op.build();
                        }
                    }
                    continue;
                }

                // Case C: Single-pattern rewrite `lhs => rhs` or `lhs <=> rhs`.
                if lhs_pats.len() == 1 {
                    for m in match_lhs_expr(s, file, lhs_pats[0], &vars, &syms, None, &empty_env) {
                        if frw.require_int_ret && !m.ty.dark.is_some_and(|t| is_dark_int(s, t)) {
                            continue;
                        }
                        if let Some((rhs_s, _)) = resolve_rhs_expr(
                            s,
                            file,
                            rhs_node,
                            &vars,
                            &m.var_tys,
                            &empty_locals,
                            &syms,
                            Some(m.ty),
                        ) {
                            let key = (m.sexpr.clone(), rhs_s.clone(), guard_s.clone());
                            if !emitted.insert(key) {
                                continue;
                            }
                            let rname = format!("rw_{rule_idx}");
                            rule_idx += 1;
                            let mut op = b
                                .op("rewrite.rule")
                                .attr("name", Attr::str(rname.as_str()))
                                .attr("lhs", Attr::str(m.sexpr.as_str()))
                                .attr("rhs", Attr::str(rhs_s.as_str()))
                                .attr("dir", Attr::str(if bidir { "<->" } else { "->" }));
                            if let Some(gs) = &guard_s {
                                op = op.attr("guard", Attr::str(gs.as_str()));
                            }
                            op.build();
                        }
                    }
                }
            }
        }
    }
}
