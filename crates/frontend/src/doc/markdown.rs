//! Span-exact CommonMark/GFM scanner for documentation comments.
//!
//! Extracts:
//! - fenced code blocks (```` ``` ```` / `~~~`) with typed Dark fence modifiers and per-line `LineMap`s;
//! - inline intra-doc links (`` [`target`] `` and `` [label][`target`] ``) outside code fences and
//!   inline code spans, mapped back to exact source byte spans via [`LineMap`].

use dark_lang_diagnostics::span::Span;

use super::model::{DocCodeBlock, DocLink, FenceModifier, LineMap};

/// Scans normalized Markdown `md` (with `line_map` back to the original source file) and extracts
/// all fenced code blocks and intra-doc links.
pub fn scan_markdown(md: &str, line_map: &LineMap) -> (Vec<DocLink>, Vec<DocCodeBlock>) {
    let mut links = Vec::new();
    let mut code_blocks = Vec::new();

    let lines: Vec<(usize, &str)> = {
        let mut out = Vec::new();
        let mut off = 0usize;
        for piece in md.split_inclusive('\n') {
            out.push((off, piece.trim_end_matches(['\r', '\n'])));
            off += piece.len();
        }
        out
    };

    let mut i = 0usize;
    while i < lines.len() {
        let (line_off, line) = lines[i];
        let trimmed_start = line.trim_start();
        if let Some((fence_char, fence_len, info)) = parse_fence_open(trimmed_start) {
            let open_off = line_off;
            let (lang, modifiers) = parse_fence_info(info);
            i += 1;
            let mut code = String::new();
            let mut block_line_map = LineMap::default();
            let mut end_off = line_off + line.len();

            while i < lines.len() {
                let (lo, l) = lines[i];
                if is_fence_close(l.trim_start(), fence_char, fence_len) {
                    end_off = lo + l.len();
                    i += 1;
                    break;
                }
                if !code.is_empty() {
                    code.push('\n');
                }
                let c_start = code.len();
                code.push_str(l);
                let c_end = code.len();
                let src_span = line_map
                    .source_span(lo..lo + l.len())
                    .unwrap_or(Span::new(0, 0));
                block_line_map.push(c_start, c_end, src_span);
                end_off = lo + l.len();
                i += 1;
            }

            let span = line_map
                .source_span(open_off..end_off)
                .unwrap_or(Span::new(0, 0));
            code_blocks.push(DocCodeBlock {
                lang,
                modifiers,
                code,
                span,
                line_map: block_line_map,
            });
            continue;
        }

        // Scan non-fence line for intra-doc links outside inline backtick spans.
        scan_line_links(line, line_off, line_map, &mut links);
        i += 1;
    }

    (links, code_blocks)
}

fn parse_fence_open(trimmed: &str) -> Option<(u8, usize, &str)> {
    let first = *trimmed.as_bytes().first()?;
    if first != b'`' && first != b'~' {
        return None;
    }
    let count = trimmed.bytes().take_while(|&b| b == first).count();
    if count < 3 {
        return None;
    }
    let info = trimmed[count..].trim();
    // Backtick fences cannot contain backticks in their info string (CommonMark §4.5).
    if first == b'`' && info.contains('`') {
        return None;
    }
    Some((first, count, info))
}

fn is_fence_close(trimmed: &str, fence_char: u8, min_len: usize) -> bool {
    let count = trimmed.bytes().take_while(|&b| b == fence_char).count();
    count >= min_len && trimmed[count..].trim().is_empty()
}

/// Parses a fence info string such as:
/// - `dark` -> `("dark", [])`
/// - `dark check` -> `("dark", [Check])`
/// - `dark error(E270)` -> `("dark", [Error(Some("E270"))])`
/// - `dark panic("out of bounds")` -> `("dark", [Panic(Some("out of bounds"))])`
/// - `dark exit(1)` -> `("dark", [Exit(1)])`
/// - `dark abort` -> `("dark", [Abort])`
/// - `dark ignore` -> `("dark", [Ignore])`
/// - `dark setup` -> `("dark", [Setup])`
pub fn parse_fence_info(info: &str) -> (String, Vec<FenceModifier>) {
    let tokens = split_fence_tokens(info);
    if tokens.is_empty() {
        return (String::new(), Vec::new());
    }
    let first_lower = tokens[0].to_ascii_lowercase();
    let (lang, rest) = if matches!(
        first_lower.as_str(),
        "check" | "no_run" | "ignore" | "abort" | "setup" | "error" | "panic"
    ) || first_lower.starts_with("error(")
        || first_lower.starts_with("panic(")
        || first_lower.starts_with("exit(")
    {
        ("dark".to_owned(), &tokens[..])
    } else {
        (first_lower, &tokens[1..])
    };

    let mut modifiers = Vec::new();
    for tok in rest {
        if let Some(m) = parse_modifier(tok) {
            modifiers.push(m);
        }
    }
    (lang, modifiers)
}

/// Splits fence info string on whitespace or commas, keeping `(...)` and `"..."` intact.
fn split_fence_tokens(info: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let bytes = info.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        while i < bytes.len() && matches!(bytes[i], b' ' | b'\t' | b',') {
            i += 1;
        }
        if i >= bytes.len() {
            break;
        }
        let start = i;
        let mut paren_depth = 0u32;
        let mut in_quotes = false;
        while i < bytes.len() {
            match bytes[i] {
                b'"' => in_quotes = !in_quotes,
                b'(' if !in_quotes => paren_depth += 1,
                b')' if !in_quotes && paren_depth > 0 => paren_depth -= 1,
                b' ' | b'\t' | b',' if !in_quotes && paren_depth == 0 => break,
                _ => {}
            }
            i += 1;
        }
        out.push(&info[start..i]);
    }
    out
}

fn parse_modifier(tok: &str) -> Option<FenceModifier> {
    let lower = tok.to_ascii_lowercase();
    match lower.as_str() {
        "check" | "no_run" => return Some(FenceModifier::Check),
        "ignore" => return Some(FenceModifier::Ignore),
        "abort" => return Some(FenceModifier::Abort),
        "setup" => return Some(FenceModifier::Setup),
        "error" => return Some(FenceModifier::Error(None)),
        "panic" => return Some(FenceModifier::Panic(None)),
        _ => {}
    }
    if let Some(inner) = strip_call(tok, "error") {
        let code = unquote(inner.trim());
        return Some(FenceModifier::Error((!code.is_empty()).then_some(code)));
    }
    if let Some(inner) = strip_call(tok, "panic") {
        let msg = unquote(inner.trim());
        return Some(FenceModifier::Panic((!msg.is_empty()).then_some(msg)));
    }
    if let Some(inner) = strip_call(tok, "exit")
        && let Ok(code) = inner.trim().parse::<i32>()
    {
        return Some(FenceModifier::Exit(code));
    }
    None
}

fn strip_call<'a>(tok: &'a str, name: &str) -> Option<&'a str> {
    let rest = tok
        .get(..name.len())
        .filter(|p| p.eq_ignore_ascii_case(name))
        .map(|_| &tok[name.len()..])?;
    rest.strip_prefix('(')?.strip_suffix(')')
}

fn unquote(s: &str) -> String {
    if s.len() >= 2 && s.starts_with('"') && s.ends_with('"') {
        s[1..s.len() - 1].to_owned()
    } else {
        s.to_owned()
    }
}

/// Scans a single Markdown line for `` [`target`] `` and `` [label][`target`] `` links outside
/// inline backtick code spans.
fn scan_line_links(line: &str, line_off: usize, line_map: &LineMap, out: &mut Vec<DocLink>) {
    let bytes = line.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        // Skip escaped characters (`\[`, `` \` ``).
        if bytes[i] == b'\\' {
            i = (i + 2).min(bytes.len());
            continue;
        }
        // Skip inline code spans (`` `...` `` or `` ``...`` ``).
        if bytes[i] == b'`' {
            let ticks = bytes[i..].iter().take_while(|&&b| b == b'`').count();
            i += ticks;
            while i < bytes.len() {
                if bytes[i] == b'`' {
                    let close = bytes[i..].iter().take_while(|&&b| b == b'`').count();
                    i += close;
                    if close == ticks {
                        break;
                    }
                } else {
                    i += 1;
                }
            }
            continue;
        }

        if bytes[i] == b'[' {
            // Case 1: `[`target`]` (shorthand intra-doc link, not followed by `(` URL link)
            if let Some((target, target_start, target_end, after_bracket)) =
                parse_bracketed_code_target(line, i)
            {
                let followed_by_url = bytes.get(after_bracket) == Some(&b'(');
                // `` [`label`][`target`] ``: a code-styled label, read by case 2
                let followed_by_target = bytes.get(after_bracket) == Some(&b'[')
                    && parse_bracketed_code_target(line, after_bracket).is_some();
                if !followed_by_url && !followed_by_target {
                    let span = line_map
                        .source_span(line_off + target_start..line_off + target_end)
                        .unwrap_or(Span::new(0, 0));
                    out.push(DocLink {
                        raw_target: target.to_owned(),
                        label: None,
                        span,
                    });
                    i = after_bracket;
                    continue;
                }
            }

            // Case 2: `[custom label][`target`]`
            if let Some(close_label) = find_closing_bracket(line, i)
                && bytes.get(close_label + 1) == Some(&b'[')
                && let Some((target, target_start, target_end, after_bracket)) =
                    parse_bracketed_code_target(line, close_label + 1)
            {
                let label = line[i + 1..close_label].trim();
                let span = line_map
                    .source_span(line_off + target_start..line_off + target_end)
                    .unwrap_or(Span::new(0, 0));
                out.push(DocLink {
                    raw_target: target.to_owned(),
                    label: (!label.is_empty()).then(|| label.to_owned()),
                    span,
                });
                i = after_bracket;
                continue;
            }
        }
        i += 1;
    }
}

/// Parses `` [`target`] `` starting at `pos` (`bytes[pos] == b'['`), returning
/// `(target_str, target_start_in_line, target_end_in_line, byte_after_closing_bracket)`.
fn parse_bracketed_code_target(line: &str, pos: usize) -> Option<(&str, usize, usize, usize)> {
    let bytes = line.as_bytes();
    if bytes.get(pos) != Some(&b'[') || bytes.get(pos + 1) != Some(&b'`') {
        return None;
    }
    let mut j = pos + 2;
    while j < bytes.len() && bytes[j] != b'`' {
        j += 1;
    }
    if bytes.get(j) != Some(&b'`') || bytes.get(j + 1) != Some(&b']') {
        return None;
    }
    let target = line[pos + 2..j].trim();
    if target.is_empty() {
        return None;
    }
    Some((target, pos + 2, j, j + 2))
}

fn find_closing_bracket(line: &str, open: usize) -> Option<usize> {
    let bytes = line.as_bytes();
    let mut j = open + 1;
    while j < bytes.len() {
        match bytes[j] {
            b'\\' => j += 2,
            b'[' => return None,
            b']' => return Some(j),
            _ => j += 1,
        }
    }
    None
}
