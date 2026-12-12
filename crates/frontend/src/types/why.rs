//! Why a `where` clause was false: the parts of it that failed, and what their sides were, as a failed `assert` says.

use crate::comptime::fold::{Env, Folder};
use crate::comptime::value::CtValue;
use crate::ids::{EntityId, FileId};
use crate::syntax::{NodeId, NodeKind as K};
use crate::types::header::Header;

/// One line for each part of `w` that made it false, given `env`'s bindings: `` `sizeOf(T) == 4` is false: `sizeOf(T)`
/// is 8 ``. `from` is where the clause is asked from, `env.file` where it is written. Empty when it can't be worked out.
pub(crate) fn why_false(f: &mut Folder<'_>, from: FileId, env: &Env, w: NodeId) -> Vec<String> {
    let mut lines = Vec::new();
    // asking again must leave no diagnostics of its own behind
    let problems = f.problems.len();
    explain(f, from, env, w, &mut lines, 0);
    f.problems.truncate(problems);
    lines
}

fn explain(f: &mut Folder<'_>, from: FileId, env: &Env, w: NodeId, lines: &mut Vec<String>, depth: u32) {
    let tree = f.tree(env.file);
    let tokens = f.tokens(env.file);
    let token = |n: NodeId| tree.token(n).map(|at| tokens.get_token_text(at).to_string());
    if depth > 8 {
        return;
    }
    let operator = matches!(tree.kind(w), K::Binary | K::Prefix).then(|| token(w)).flatten();
    match (tree.kind(w), operator.as_deref()) {
        (K::Paren, _) => explain(f, from, env, tree.child(w, 0), lines, depth + 1),
        // either side would have done: say why neither did
        (K::Binary, Some("||")) => {
            explain(f, from, env, tree.child(w, 0), lines, depth + 1);
            explain(f, from, env, tree.child(w, 1), lines, depth + 1);
        }
        // the first side that is false is the reason
        (K::Binary, Some("&&")) => {
            for side in [tree.child(w, 0), tree.child(w, 1)] {
                if !holds(f, from, env, side) {
                    explain(f, from, env, side, lines, depth + 1);
                    return;
                }
            }
        }
        (K::Prefix, Some("!")) => lines.push(format!("`{}` is false: `{}` holds", source(f, env.file, w), source(f, env.file, tree.child(w, 0)))),
        (K::Binary, Some("==" | "!=" | "<" | ">" | "<=" | ">=")) => {
            let sides: Vec<String> = [tree.child(w, 0), tree.child(w, 1)]
                .into_iter()
                // `1 | 2` there is a choice, not a number to work out
                .filter_map(|side| {
                    if f.alternatives(env.file, side).is_some() {
                        return None;
                    }
                    let written = source(f, env.file, side);
                    let value = value(f, env, side)?;
                    (value != written).then(|| format!("`{written}` is {value}"))
                })
                .collect();
            let mut line = format!("`{}` is false", source(f, env.file, w));
            if !sides.is_empty() {
                line.push_str(": ");
                line.push_str(&sides.join(", "));
            }
            lines.push(line);
        }
        // a trait or a predicate asked of something: say what it was asked of
        (K::Call, _) => {
            let given: Vec<String> = tree
                .nodes(w)
                .skip(1)
                .filter_map(|arg| {
                    let written = source(f, env.file, arg);
                    let value = value(f, env, arg)?;
                    (value != written).then(|| format!("`{written}` is {value}"))
                })
                .collect();
            let mut line = format!("`{}` is false", source(f, env.file, w));
            if !given.is_empty() {
                line.push_str(": ");
                line.push_str(&given.join(", "));
            }
            lines.push(line);
        }
        (K::Param, _) if let Some((name, choice)) = f.param_alternatives(env.file, w) => {
            let name = f.text(name).to_owned();
            let choice: Vec<String> = choice.into_iter().map(|n| format!("`{}`", source(f, env.file, n))).collect();
            let given = f.s.stores.identifiers().intern(&format!("{name}.Type"));
            if let Some(&CtValue::Type(given)) = env.get(given) {
                let given = crate::types::display::name(f.s, given);
                lines.push(format!("`{name}` is {given}, not {}", choice.join(" or ")));
            }
        }
        _ => lines.push(format!("`{}` is false", source(f, env.file, w))),
    }
}

fn holds(f: &mut Folder<'_>, from: FileId, env: &Env, w: NodeId) -> bool {
    !matches!(crate::types::traits::eval_where_node(f, from, env, w), Ok(false))
}

/// The expression `n` as it is written.
fn source(f: &Folder<'_>, file: FileId, n: NodeId) -> String {
    let tree = f.tree(file);
    let tokens = f.tokens(file);
    let span = tree.span(n);
    let start = tokens.get_token_offset(span.start_index()) as usize;
    let last = span.end_index();
    let end = tokens.get_token_offset(last) as usize + tokens.get_token_text(last).len();
    tokens.source.as_str().get(start..end).map(|s| s.split_whitespace().collect::<Vec<_>>().join(" ")).unwrap_or_default()
}

/// What `n` comes to, as it would be written: a type, a number, a `bool` or text.
fn value(f: &mut Folder<'_>, env: &Env, n: NodeId) -> Option<String> {
    let value = f.fold_constant(env, n);
    Some(match value.ok()? {
        CtValue::Type(ty) => crate::types::display::name(f.s, ty),
        CtValue::Int(i) => i.to_string(),
        CtValue::Bool(b) => b.to_string(),
        CtValue::Bytes(bytes) => format!("{:?}", String::from_utf8_lossy(&bytes)),
        CtValue::Variant { ty, index } => format!(".{}", variant_name(f, ty, index)?),
        _ => return None,
    })
}

fn variant_name<'a>(f: &mut Folder<'a>, ty: EntityId, index: u32) -> Option<&'a str> {
    let Header::Enum(h) = f.header(ty).ok()? else { return None };
    h.variants.get(index as usize).map(|v| f.text(v.name))
}
