//! A `rewrite` law that names something that does not exist would simply never match, so its names are checked: each
//! is a variable of the law, a pattern's binding, a built-in fact or a declaration the file can see.

use dark_lang_common::cst::NodeId;
use dark_lang_common::value_store::IdentifierId;

use crate::comptime::fold::{Located, Problem};
use crate::ids::FileId;
use crate::names::scope::{Lookup, lookup};
use crate::session::Session;
use crate::syntax::{NodeKind as K, Tok};

/// Facts the optimizer knows without a `@fact` declaration.
const BUILTIN_FACTS: [&str; 4] = ["Pure", "Unique", "Const", "Range"];

/// Reports the unknown names in the laws of every file of the program that isn't a trusted library's.
pub(crate) fn check_rewrite_names(s: &mut Session) {
    let mut problems = Vec::new();
    for file in (0..s.sources.len()).map(|i| FileId::new(i as i32)) {
        let source = s.sources.get(file);
        if s.workspace.trusted.contains(&source.package) || source.lookup_scope().is_none() {
            continue;
        }
        check_file(s, file, &mut problems);
    }
    crate::report::report_fold_problems(s, problems);
}

fn check_file(s: &Session, file: FileId, problems: &mut Vec<Located>) {
    let tree = s.sources.tree(file);
    let law = |item: NodeId| match tree.kind(item) {
        K::Rewrite => Some(item),
        K::Const if tree.kind(tree.child(item, 3)) == K::Rewrite => Some(tree.child(item, 3)),
        _ => None,
    };
    for item in tree.nodes(tree.root()) {
        if let Some(rw) = law(item) {
            check_law(s, file, rw, &[], problems);
        } else if tree.kind(item) == K::Extend {
            // the type's binders and members are names inside its laws
            let mut inside = Vec::new();
            dollar_names(s, file, item, &mut inside);
            inside.extend(tree.nodes(item).skip(3).filter(|&m| tree.kind(m) == K::Const).filter_map(|m| ident(s, file, tree.child(m, 1))));
            for rw in tree.nodes(item).skip(3).filter_map(law) {
                check_law(s, file, rw, &inside, problems);
            }
        }
    }
}

fn check_law(s: &Session, file: FileId, rw: NodeId, inside: &[IdentifierId], problems: &mut Vec<Located>) {
    let tree = s.sources.tree(file);
    let ids = s.stores.identifiers();
    let mut known: Vec<IdentifierId> = inside.to_vec();
    let params = tree.child(rw, 1);
    if tree.kind(params) == K::Params {
        known.extend(tree.nodes(params).filter(|&p| tree.kind(p) == K::Param).filter_map(|p| ident(s, file, tree.child(p, 2))));
    }
    dollar_names(s, file, rw, &mut known);
    for clause in tree.nodes(rw).skip(3).filter(|&c| tree.kind(c) == K::RewriteClause) {
        let mut names = Vec::new();
        let mut bound = known.clone();
        let mut stack = vec![clause];
        while let Some(n) = stack.pop() {
            match tree.kind(n) {
                // `a := e` in a join's patterns, `p := e` in its block
                K::Var => bound.extend(ident(s, file, tree.child(n, 1))),
                K::Name => names.push(n),
                _ => {}
            }
            // the name after a `.` is a member, which only the receiver's type can tell
            let take = if tree.kind(n) == K::Member { 1 } else { usize::MAX };
            stack.extend(tree.nodes(n).take(take));
        }
        for n in names {
            let Some(at) = tree.token(n) else { continue };
            let lexed = s.sources.lexed(file);
            if !matches!(lexed.get_kind(at), Tok::Identifier | Tok::RawIdentifier) {
                continue;
            }
            let id = lexed.get_identifier(at);
            let name = ids.get(id);
            if bound.contains(&id)
                || name == "_"
                || name == "Self"
                || BUILTIN_FACTS.contains(&name)
                || !matches!(lookup(&s.sources, &s.entities, file, id), Lookup::Missing)
            {
                continue;
            }
            problems.push(Located {
                file,
                at,
                node: Some(n),
                problem: Problem::UnknownName { name: name.to_owned(), suggestion: None },
            });
        }
    }
}

/// The names written `$T` under `n`.
fn dollar_names(s: &Session, file: FileId, n: NodeId, out: &mut Vec<IdentifierId>) {
    let lexed = s.sources.lexed(file);
    let mut after_dollar = false;
    for at in s.sources.tree(file).tokens(n) {
        let kind = lexed.get_kind(at);
        if after_dollar && matches!(kind, Tok::Identifier | Tok::RawIdentifier) {
            out.push(lexed.get_identifier(at));
        }
        after_dollar = kind == Tok::Dollar;
    }
    for child in s.sources.tree(file).nodes(n) {
        dollar_names(s, file, child, out);
    }
}

fn ident(s: &Session, file: FileId, n: NodeId) -> Option<IdentifierId> {
    let lexed = s.sources.lexed(file);
    s.sources
        .tree(file)
        .tokens(n)
        .find(|&t| matches!(lexed.get_kind(t), Tok::Identifier | Tok::RawIdentifier))
        .map(|t| lexed.get_identifier(t))
}
