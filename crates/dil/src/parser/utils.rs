use rapidfuzz::distance::levenshtein;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ListKind {
    /// And
    Conjunction,
    /// Or
    Disjunction,
}

pub(crate) fn humanize_list<'a>(
    l: impl Iterator<Item = impl Into<String>>,
    kind: ListKind,
) -> String {
    let mut v: Vec<String> = l.map(|s| s.into()).collect();
    let sep = match kind {
        ListKind::Conjunction => "and",
        ListKind::Disjunction => "or",
    };
    match v.len() {
        0 => String::new(),
        1 => v.pop().unwrap(),
        2 => format!("{} {} {}", v[0], sep, v[1]),
        _ => {
            let (last, rest) = v.split_last().unwrap();
            format!("{}, {} {}", rest.join(", "), sep, last)
        }
    }
}

/// Like humanize_list but truncates to `max_shown` items with "... N more" in the middle.
/// Shows first `head` items, then "... N more ...", then last `tail` items.
///
/// humanize_list_truncated(["a","b","c","d","e","f","g"], Disjunction, 4, 2, 2)
/// -> "`a`, `b`, ... 3 more ..., `f`, `g`"
pub(crate) fn humanize_list_truncated(
    items: impl ExactSizeIterator<Item = impl AsRef<str>>,
    kind: ListKind,
    max_shown: usize,
    head: usize,
    tail: usize,
) -> String {
    let items: Vec<_> = items.map(|s| s.as_ref().to_string()).collect();
    let total = items.len();

    if total <= max_shown {
        return humanize_list(items.into_iter(), kind);
    }

    let hidden = total - head - tail;
    let mut parts: Vec<String> = Vec::with_capacity(head + 1 + tail);

    parts.extend(items[..head].iter().cloned());

    parts.push(format!("... {} more ...", hidden));

    parts.extend(items[total - tail..].iter().cloned());

    humanize_list(parts.into_iter(), kind)
}

/// The candidate closest to `input` within `threshold` edits (Levenshtein), if it isn't `input` itself: a
/// did-you-mean.
pub fn closest_match<'c>(
    input: &str,
    candidates: &[&'c str],
    threshold: usize,
) -> Option<(&'c str, usize)> {
    if let Some((s, d)) = candidates
        .iter()
        .filter_map(|&c| {
            let d = levenshtein::distance(input.chars(), c.chars());
            if d <= threshold { Some((c, d)) } else { None }
        })
        .min_by_key(|&(_, d)| d)
    {
        if d == 0 { None } else { Some((s, d)) }
    } else {
        None
    }
}

/// How a message names an operand: `operand %s` when the value has a name, `operand 2` (counting
/// from one) when it has none.
pub fn operand_label(
    module: &crate::parser::ir::module::Module,
    value: crate::parser::ir::ids::ValueId,
    index: usize,
) -> String {
    use dark_lang_common::index::Index;
    let v = module.value(value);
    if v.name.is_valid() {
        format!("operand %{}", module.get_ident(v.name))
    } else {
        format!("operand {}", index + 1)
    }
}

/// An edit replacing the source text from the first token to the end of the last with `text`;
/// none when the tokens are not valid (the IR was not read from text).
pub fn replace_tokens_fix(
    module: &crate::parser::ir::module::Module,
    first: dark_lang_common::lexer::token_buffer::TokenIndex,
    last: dark_lang_common::lexer::token_buffer::TokenIndex,
    text: &str,
    description: String,
) -> Option<dark_lang_diagnostics::basic::Fix> {
    use dark_lang_common::index::Index;
    if !first.is_valid() {
        return None;
    }
    let last = if last.is_valid() && last.value() >= first.value() {
        last
    } else {
        first
    };
    let start = module.buf.get_token_offset(first) as usize;
    let end = module.buf.get_token_offset(last) as usize + module.buf.get_token_text(last).len();
    Some(dark_lang_diagnostics::basic::Fix::replace(
        dark_lang_diagnostics::span::Span::new(start, end),
        text.to_owned(),
        Some(description),
    ))
}
