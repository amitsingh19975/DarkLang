//! Comment- and alias-preserving document formatter (`textDocument/formatting`).
//!
//! Normalizes indentation around `{ ... }` regions/blocks, dedents `^label:` block headers to match
//! idiomatic DIL style, trims trailing whitespace, and ensures a trailing newline — without ever
//! stripping comments, blank-line grouping, or `#`/`!` aliases.

use lsp_types::{FormattingOptions, Position, Range, TextEdit};

use crate::analysis::Analysis;

pub fn handle(analysis: &Analysis, options: &FormattingOptions) -> Option<Vec<TextEdit>> {
    let formatted = format_dil(&analysis.source, options);
    if formatted == analysis.source.as_ref() {
        return Some(Vec::new());
    }
    let end = analysis
        .line_index
        .position(&analysis.source, analysis.source.len());
    Some(vec![TextEdit {
        range: Range::new(Position::new(0, 0), end),
        new_text: formatted,
    }])
}

/// Formats DIL source text while preserving all comments, aliases, and structure.
pub fn format_dil(source: &str, options: &FormattingOptions) -> String {
    let unit = if options.insert_spaces {
        " ".repeat(options.tab_size.max(1) as usize)
    } else {
        "\t".to_owned()
    };

    let mut out = String::with_capacity(source.len());
    let mut brace_depth: usize = 0;

    for raw_line in source.lines() {
        let trimmed = raw_line.trim();
        if trimmed.is_empty() {
            out.push('\n');
            continue;
        }

        let (leading_closes, net_delta) = scan_braces(trimmed);
        let eff_depth = brace_depth.saturating_sub(leading_closes);
        let indent_level = if is_block_header_line(trimmed) {
            eff_depth.saturating_sub(1)
        } else {
            eff_depth
        };

        for _ in 0..indent_level {
            out.push_str(&unit);
        }
        out.push_str(trimmed);
        out.push('\n');

        let next = (brace_depth as isize + net_delta).max(0) as usize;
        brace_depth = next;
    }

    if source.is_empty() {
        return String::new();
    }
    out
}

/// Returns `(leading_close_braces, net_brace_delta)` for a trimmed line, ignoring string literals
/// and `//` line comments.
fn scan_braces(line: &str) -> (usize, isize) {
    let bytes = line.as_bytes();
    let mut i = 0;
    let mut in_string = false;
    let mut escaped = false;
    let mut leading_closes = 0usize;
    let mut seen_non_close = false;
    let mut net: isize = 0;

    while i < bytes.len() {
        let b = bytes[i];
        if in_string {
            if escaped {
                escaped = false;
            } else if b == b'\\' {
                escaped = true;
            } else if b == b'"' {
                in_string = false;
            }
            i += 1;
            continue;
        }
        if b == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'/' {
            break;
        }
        if b == b'"' {
            in_string = true;
            seen_non_close = true;
            i += 1;
            continue;
        }
        match b {
            b'{' => {
                net += 1;
                seen_non_close = true;
            }
            b'}' => {
                net -= 1;
                if !seen_non_close {
                    leading_closes += 1;
                }
            }
            b' ' | b'\t' => {}
            _ => {
                seen_non_close = true;
            }
        }
        i += 1;
    }

    (leading_closes, net)
}

/// True when `trimmed` starts a labeled basic block header (`^bb0:` or `^loop(%i: i64):`).
fn is_block_header_line(trimmed: &str) -> bool {
    if !trimmed.starts_with('^') {
        return false;
    }
    // Strip trailing `// ...` comment before checking for ending `:`.
    let code = strip_line_comment(trimmed).trim_end();
    code.ends_with(':')
}

fn strip_line_comment(line: &str) -> &str {
    let bytes = line.as_bytes();
    let mut in_string = false;
    let mut escaped = false;
    let mut i = 0;
    while i < bytes.len() {
        let b = bytes[i];
        if in_string {
            if escaped {
                escaped = false;
            } else if b == b'\\' {
                escaped = true;
            } else if b == b'"' {
                in_string = false;
            }
            i += 1;
            continue;
        }
        if b == b'"' {
            in_string = true;
        } else if b == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'/' {
            return &line[..i];
        }
        i += 1;
    }
    line
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn preserves_comments_aliases_and_block_indentation() {
        let src = "\
// header comment
#attr = 42 : i32

func.func @f(%x: i64) -> i64 {
%one = arith.constant 1 : i64
    cf.br ^done(%one : i64)
  ^done(%r: i64):
      // inside block
  func.return %r : i64
}
";
        let opts = FormattingOptions {
            tab_size: 2,
            insert_spaces: true,
            ..Default::default()
        };
        let got = format_dil(src, &opts);
        let expected = "\
// header comment
#attr = 42 : i32

func.func @f(%x: i64) -> i64 {
  %one = arith.constant 1 : i64
  cf.br ^done(%one : i64)
^done(%r: i64):
  // inside block
  func.return %r : i64
}
";
        assert_eq!(got, expected);
    }
}
