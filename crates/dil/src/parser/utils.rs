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
/// → "`a`, `b`, ... 3 more ..., `f`, `g`"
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
        // Short enough — show everything
        return humanize_list(items.into_iter(), kind);
    }

    let hidden = total - head - tail;
    let mut parts: Vec<String> = Vec::with_capacity(head + 1 + tail);

    // First `head` items
    parts.extend(items[..head].iter().cloned());

    // Middle ellipsis
    parts.push(format!("... {} more ...", hidden));

    // Last `tail` items
    parts.extend(items[total - tail..].iter().cloned());

    humanize_list(parts.into_iter(), kind)
}

pub(crate) fn closest_match<'c>(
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

pub fn pack_ids(a: i32, b: i32) -> u64 {
    ((a as u64) << 32) | (b as u32 as u64)
}

pub fn unpack_ids(v: u64) -> (i32, i32) {
    ((v >> 32) as i32, v as i32)
}
