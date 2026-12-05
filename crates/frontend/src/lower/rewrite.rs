//! Lowers Dark `rewrite(...) { ... }`, `@fact`, and `@cost` declarations into DIL `"rewrite.fact"`
//! and `"rewrite.rule"` metadata ops for the Stage 1 high-level e-graph pass (`hl-egraph`).

use std::collections::{HashMap, HashSet};

use dark_lang_dil::builder::prelude::*;

use super::{Instance, Lowerer};
use crate::ids::{EntityId, FileId};
use crate::session::Session;
use crate::syntax::{NodeId, NodeKind as K, Tok, Tree};
use crate::types::header::{FnCost, Header};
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

/// Collects all `K::Rewrite` nodes in `file` (top-level, `name :: rewrite(...)`, and inside `extend`).
fn file_rewrites(tree: &Tree) -> Vec<NodeId> {
    let mut out = Vec::new();
    let root = tree.root();
    for item in tree.nodes(root) {
        match tree.kind(item) {
            K::Rewrite => out.push(item),
            K::Const => {
                let val = tree.child(item, 3);
                if tree.kind(val) == K::Rewrite {
                    out.push(val);
                }
            }
            K::Extend => {
                for m in tree.nodes(item).skip(3) {
                    match tree.kind(m) {
                        K::Rewrite => out.push(m),
                        K::Const if tree.kind(tree.child(m, 3)) == K::Rewrite => {
                            out.push(tree.child(m, 3));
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

/// Maps plain function/method names to their lowered DIL symbol names, and to declared plain `EntityId`s.
struct SymbolMap {
    /// Lowered DIL symbol name for a plain function name (e.g. `"sort"` -> `"sort$12"`).
    lowered: HashMap<String, String>,
    /// All non-generic declared functions in touched files (for demand-lowering RHS callees like `binarySearch`).
    declared_plain: HashMap<String, EntityId>,
    /// Declared `@fact` names in touched files.
    facts: HashMap<String, String>,
}

impl SymbolMap {
    fn build(s: &Session, lw: &Lowerer, files: &[FileId]) -> Self {
        let ids = s.stores.identifiers();
        let file_set: HashSet<FileId> = files.iter().copied().collect();
        let mut lowered = HashMap::new();
        for (inst, sym) in &lw.names {
            if let Some(name) = s.entities.get(inst.f).name {
                lowered.entry(ids.get(name).to_owned()).or_insert_with(|| sym.clone());
            }
        }
        let mut declared_plain = HashMap::new();
        for i in 0..s.entities.len() {
            let e = EntityId::new(i as i32);
            let ent = s.entities.get(e);
            if !file_set.contains(&ent.file) || !matches!(ent.kind, EntityKind::Function(_)) {
                continue;
            }
            let Some(name) = ent.name else { continue };
            let name_str = ids.get(name).to_owned();
            // Skip `@fact` bodyless declarations and generic functions.
            if let Some(Header::Function(h)) = s.entities.header(e) {
                if h.fact_join.is_some() || h.has_generic_params {
                    continue;
                }
            }
            declared_plain.entry(name_str).or_insert(e);
        }
        let facts = collect_facts(s, files);
        Self { lowered, declared_plain, facts }
    }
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

/// Collects all called function/method names in an expression subtree (for head-symbol indexing & RHS demand lowering).
fn collect_callees(s: &Session, file: FileId, n: NodeId, out: &mut Vec<String>) {
    let tree = s.sources.tree(file);
    match tree.kind(n) {
        K::Call => {
            let callee = tree.child(n, 0);
            match tree.kind(callee) {
                K::Name => {
                    if let Some(name) = node_ident(s, file, callee) {
                        out.push(name);
                    }
                }
                K::Member => {
                    collect_callees(s, file, tree.child(callee, 0), out);
                    if let Some(mname) = node_ident(s, file, tree.child(callee, 1)) {
                        out.push(mname);
                    }
                }
                _ => collect_callees(s, file, callee, out),
            }
            for arg in tree.nodes(n).skip(1) {
                collect_callees(s, file, arg, out);
            }
        }
        K::Var => {
            collect_callees(s, file, tree.child(n, 3), out);
        }
        K::RewriteClause => {
            collect_callees(s, file, tree.child(n, 0), out);
            collect_callees(s, file, tree.child(n, 2), out);
        }
        _ => {
            for ch in tree.nodes(n) {
                collect_callees(s, file, ch, out);
            }
        }
    }
}

/// Demand-enqueues RHS target callees (such as `binarySearch`, `mapInPlace`, `sincos`) into `lw.queue`
/// whenever an active rewrite rule's LHS callees are already lowered in `lw.names`.
/// Returns `true` if any new function was enqueued.
pub(super) fn demand_rhs_callees(s: &Session, lw: &mut Lowerer) -> Result<bool, String> {
    let files = touched_files(s, lw);
    if files.is_empty() {
        return Ok(false);
    }
    let syms = SymbolMap::build(s, lw, &files);
    let mut enqueued = false;

    for &file in &files {
        let tree = s.sources.tree(file);
        let rws = file_rewrites(tree);
        for rw in rws {
            let clauses: Vec<NodeId> = tree.nodes(rw).skip(3).collect();
            for cl in clauses {
                if tree.kind(cl) != K::RewriteClause {
                    continue;
                }
                let lhs = tree.child(cl, 0);
                let rhs = tree.child(cl, 2);
                let mut lhs_calls = Vec::new();
                collect_callees(s, file, lhs, &mut lhs_calls);
                // Active if at least one non-fact LHS callee is lowered and all non-fact LHS callees exist.
                let non_fact_lhs: Vec<&String> =
                    lhs_calls.iter().filter(|c| !syms.facts.contains_key(c.as_str())).collect();
                if non_fact_lhs.is_empty()
                    || !non_fact_lhs.iter().all(|c| syms.lowered.contains_key(c.as_str()))
                {
                    continue;
                }
                let mut rhs_calls = Vec::new();
                collect_callees(s, file, rhs, &mut rhs_calls);
                for rc in rhs_calls {
                    if syms.facts.contains_key(&rc) || syms.lowered.contains_key(&rc) {
                        continue;
                    }
                    if let Some(&ent) = syms.declared_plain.get(&rc) {
                        let inst = Instance {
                            f: ent,
                            binders: Box::new([]),
                            const_binders: Box::new([]),
                            ext: Box::new([]),
                        };
                        if !lw.names.contains_key(&inst) {
                            let _ = lw.name(s, inst)?;
                            enqueued = true;
                        }
                    }
                }
            }
        }
    }
    Ok(enqueued)
}

/// Serializes a Dark expression AST node in a `rewrite` pattern or RHS into an `hl-egraph` S-expression.
fn expr_to_sexpr(
    s: &Session,
    file: FileId,
    n: NodeId,
    vars: &HashSet<String>,
    locals: &HashMap<String, String>,
    syms: &SymbolMap,
) -> Option<String> {
    let tree = s.sources.tree(file);
    let toks = s.sources.lexed(file);
    match tree.kind(n) {
        K::Paren => expr_to_sexpr(s, file, tree.child(n, 0), vars, locals, syms),
        K::Name => {
            let name = node_ident(s, file, n)?;
            if let Some(subst) = locals.get(&name) {
                return Some(subst.clone());
            }
            if vars.contains(&name) {
                return Some(format!("?{name}"));
            }
            if let Some(sym) = syms.lowered.get(&name) {
                return Some(format!("@\"{sym}\""));
            }
            None
        }
        K::Int => {
            let tok = tree.tokens(n).next()?;
            toks.value_store.get_int(&toks.get_int_literal(tok)).to_i128().map(|v| v.to_string())
        }
        K::Bool => {
            let tok = tree.tokens(n).next()?;
            Some(if toks.get_kind(tok) == Tok::TrueLiteral { "true" } else { "false" }.to_owned())
        }
        K::Member => {
            let base = expr_to_sexpr(s, file, tree.child(n, 0), vars, locals, syms)?;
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
            Some(format!("(struct.extract {base} {field})"))
        }
        K::Call => {
            let callee = tree.child(n, 0);
            let mut arg_strs: Vec<String> = Vec::new();
            let fn_name = match tree.kind(callee) {
                K::Name => node_ident(s, file, callee)?,
                K::Member => {
                    let recv = expr_to_sexpr(s, file, tree.child(callee, 0), vars, locals, syms)?;
                    arg_strs.push(recv);
                    node_ident(s, file, tree.child(callee, 1))?
                }
                _ => return None,
            };
            for arg in tree.nodes(n).skip(1) {
                arg_strs.push(expr_to_sexpr(s, file, arg, vars, locals, syms)?);
            }
            if syms.facts.contains_key(&fn_name) {
                return Some(format!("({fn_name} {})", arg_strs.join(" ")));
            }
            let sym = syms.lowered.get(&fn_name)?;
            if arg_strs.is_empty() {
                Some(format!("(@\"{sym}\")"))
            } else {
                Some(format!("(@\"{sym}\" {})", arg_strs.join(" ")))
            }
        }
        K::Binary => {
            let op = node_op(s, file, n)?;
            let a = expr_to_sexpr(s, file, tree.child(n, 0), vars, locals, syms)?;
            let b = expr_to_sexpr(s, file, tree.child(n, 1), vars, locals, syms)?;
            let dil_op = match op.as_str() {
                "+" => "arith.addi",
                "-" => "arith.subi",
                "*" => "arith.muli",
                "&" => "arith.andi",
                "|" => "arith.ori",
                "^" => "arith.xori",
                _ => return None,
            };
            Some(format!("({dil_op} {a} {b})"))
        }
        _ => None,
    }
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
/// active rewrite rules in files touched by `lw`.
pub(super) fn emit_rewrites(s: &Session, lw: &Lowerer, b: &mut Builder) {
    let files = touched_files(s, lw);
    if files.is_empty() {
        return;
    }
    let syms = SymbolMap::build(s, lw, &files);

    // 1. Emit `"rewrite.fact"` declarations (sorted for determinism).
    let mut fact_list: Vec<(&String, &String)> = syms.facts.iter().collect();
    fact_list.sort_by_key(|(k, _)| *k);
    for (name, join) in fact_list {
        b.op("rewrite.fact")
            .attr("name", Attr::str(name.as_str()))
            .attr("join", Attr::str(join.as_str()))
            .build();
    }

    // 2. Emit `"rewrite.rule"` clauses for every `K::Rewrite` in touched files.
    let mut rule_idx = 0usize;
    for &file in &files {
        let tree = s.sources.tree(file);
        for rw in file_rewrites(tree) {
            let vars = rewrite_params(s, file, rw);
            for cl in tree.nodes(rw).skip(3) {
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
                let empty_locals = HashMap::new();

                // Case A: Fact propagation clause `Sorted(sort(xs)) => true` or `Sorted(filter(xs, p)) => Sorted(xs)`.
                if lhs_pats.len() == 1
                    && tree.kind(lhs_pats[0]) == K::Call
                    && let Some(fname) = node_ident(s, file, tree.child(lhs_pats[0], 0))
                    && syms.facts.contains_key(&fname)
                {
                    if let Some(arg) = tree.nodes(lhs_pats[0]).nth(1)
                        && let Some(lhs_s) = expr_to_sexpr(s, file, arg, &vars, &empty_locals, &syms)
                        && let Some(val_s) = expr_to_sexpr(s, file, rhs_node, &vars, &empty_locals, &syms)
                    {
                        b.op("rewrite.rule")
                            .attr("fact", Attr::str(fname.as_str()))
                            .attr("lhs", Attr::str(lhs_s.as_str()))
                            .attr("value", Attr::str(val_s.as_str()))
                            .build();
                    }
                    continue;
                }

                let guard_s = guard_to_sexpr(s, file, guard_node, &vars, &syms);

                // Case B: Multi-pattern join `a := sin(x), b := cos(x) => { p := sincos(x); a => p.0; b => p.1 }`.
                if lhs_pats.len() >= 2 && tree.kind(rhs_node) == K::Block {
                    let mut bind_order: Vec<String> = Vec::new();
                    let mut lhs_strs: Vec<String> = Vec::new();
                    let mut ok = true;
                    for &pat in &lhs_pats {
                        if tree.kind(pat) == K::Var {
                            let Some(bname) = node_ident(s, file, tree.child(pat, 1)) else {
                                ok = false;
                                break;
                            };
                            let Some(es) = expr_to_sexpr(s, file, tree.child(pat, 3), &vars, &empty_locals, &syms) else {
                                ok = false;
                                break;
                            };
                            bind_order.push(bname);
                            lhs_strs.push(es);
                        } else {
                            ok = false;
                            break;
                        }
                    }
                    if !ok {
                        continue;
                    }
                    let mut locals: HashMap<String, String> = HashMap::new();
                    let mut rhs_map: HashMap<String, String> = HashMap::new();
                    for stmt in tree.nodes(rhs_node) {
                        match tree.kind(stmt) {
                            K::Var => {
                                if let Some(lname) = node_ident(s, file, tree.child(stmt, 1))
                                    && let Some(es) =
                                        expr_to_sexpr(s, file, tree.child(stmt, 3), &vars, &locals, &syms)
                                {
                                    locals.insert(lname, es);
                                }
                            }
                            K::RewriteClause => {
                                let tgt_tuple = tree.child(stmt, 0);
                                if let Some(tgt) = tree.nodes(tgt_tuple).next()
                                    && let Some(tname) = node_ident(s, file, tgt)
                                    && let Some(es) =
                                        expr_to_sexpr(s, file, tree.child(stmt, 2), &vars, &locals, &syms)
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
                    continue;
                }

                // Case C: Single-pattern rewrite `lhs => rhs` or `lhs <=> rhs`.
                if lhs_pats.len() == 1
                    && let Some(lhs_s) = expr_to_sexpr(s, file, lhs_pats[0], &vars, &empty_locals, &syms)
                    && let Some(rhs_s) = expr_to_sexpr(s, file, rhs_node, &vars, &empty_locals, &syms)
                {
                    let rname = format!("rw_{rule_idx}");
                    rule_idx += 1;
                    let mut op = b
                        .op("rewrite.rule")
                        .attr("name", Attr::str(rname.as_str()))
                        .attr("lhs", Attr::str(lhs_s.as_str()))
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
