//! CST-driven source code formatter for Dark (`.dk`) files.
//!
//! Uses Dark's real lexer (`syntax::lex`) and CST parser (`syntax::parse`) so every token's
//! syntactic role (`K::Prefix`, `K::Postfix`, `K::Binary`, `K::Call`, `K::Index`, `K::Member`,
//! `K::Use`, `Tok::IrFnBegin..IrFnEnd`, `Tok::FormatBegin..FormatEnd`, and `tokens.comments`)
//! comes directly from the CST rather than ad-hoc string scanning.
//!
//! Shared by both `dark fmt` (`std.build.plugin.FmtPlugin`) and `dark-lsp`
//! (`textDocument/formatting`) so CLI and editor formatting stay byte-for-byte identical.

use std::sync::{Arc, OnceLock};

use dark_lang_common::index::Index;
use dark_lang_common::lexer::source_manager::SourceManager;
use dark_lang_common::lexer::token_buffer::TokenIndex;
use dark_lang_common::value_store::SharedValueStores;
use dark_lang_diagnostics::basic::Diagnostic;
use dark_lang_diagnostics::code_registry::DiagnosticCodeRegistry;
use dark_lang_diagnostics::consumer::Consumer;

use crate::ids::FileId;
use crate::syntax::forms::Forms;
use crate::syntax::parse::Words;
use crate::syntax::{NodeId, NodeKind as K, Operators, ParseCx, Tok, Tokens, Tree, lex, parse};
use crate::vm::CompileVm;

/// Formatting configuration for `.dk` source files.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FormatOptions {
    /// Number of spaces per indentation level when `use_tabs` is `false` (default `4`).
    pub indent: usize,
    /// Target maximum line width (default `100`).
    pub max_width: usize,
    /// Use a tab character (`\t`) instead of spaces for indentation (default `false`).
    pub use_tabs: bool,
}

impl Default for FormatOptions {
    fn default() -> Self {
        Self {
            indent: 4,
            max_width: 100,
            use_tabs: false,
        }
    }
}

struct SilentConsumer;
impl Consumer for SilentConsumer {
    fn consume(&self, _diagnostic: Diagnostic) -> Result<(), std::io::Error> {
        Ok(())
    }
}

struct FmtEnv {
    stores: Arc<SharedValueStores>,
    ops: Operators,
    words: Words,
    forms: Arc<Forms>,
    codes: Arc<DiagnosticCodeRegistry>,
    consumer: Arc<dyn Consumer>,
}

fn fmt_env() -> &'static FmtEnv {
    static ENV: OnceLock<FmtEnv> = OnceLock::new();
    ENV.get_or_init(|| {
        let stores = Arc::new(SharedValueStores::new());
        let ops = Operators::standard(&stores);
        let words = Words::new(&stores);
        let vm = CompileVm::new(stores.clone());
        let codes = Arc::new(DiagnosticCodeRegistry::new());
        let consumer: Arc<dyn Consumer> = Arc::new(SilentConsumer);
        let empty_forms = Arc::new(Forms::default());

        // Parse std/core/syntax.dk once so `if`, `for`, `while`, `match`, `#ir`, etc. form real CST nodes.
        let syntax_src = include_str!("stdlib/std/core/syntax.dk");
        let sm = Arc::new(SourceManager::from_string("core/syntax.dk", syntax_src.to_owned()));
        let syn_toks = lex::lex(stores.clone(), &sm, consumer.clone(), codes.clone());
        let (syn_tree, _) = parse(
            &syn_toks,
            ParseCx {
                ops: &ops,
                words: &words,
                forms: &empty_forms,
                vm: &vm,
                consumer: consumer.clone(),
                codes: codes.clone(),
            },
        );
        let mut forms = Forms::default();
        forms.add_file(FileId::new(0), &syn_tree, &syn_toks, 0, false);

        FmtEnv {
            stores,
            ops,
            words,
            forms: Arc::new(forms),
            codes,
            consumer,
        }
    })
}

/// Formats a Dark source string by lexing and parsing it into a CST and running [`format_tree`].
pub fn format_source(source: &str, opts: &FormatOptions) -> String {
    if source.is_empty() {
        return String::new();
    }
    let env = fmt_env();
    let vm = CompileVm::new(env.stores.clone());
    let sm = Arc::new(SourceManager::from_string("fmt.dk", source.to_owned()));
    let tokens = lex::lex(env.stores.clone(), &sm, env.consumer.clone(), env.codes.clone());
    let (tree, _) = parse(
        &tokens,
        ParseCx {
            ops: &env.ops,
            words: &env.words,
            forms: &env.forms,
            vm: &vm,
            consumer: env.consumer.clone(),
            codes: env.codes.clone(),
        },
    );
    format_tree(&tokens, &tree, opts)
}

#[derive(Clone, Copy)]
struct TokInfo {
    kind: Tok,
    node_kind: K,
    start: usize,
    end: usize,
    line: u32,
}

/// Formats a Dark source file directly from its lexed [`Tokens`] and parsed CST [`Tree`].
pub fn format_tree(tokens: &Tokens, tree: &Tree, opts: &FormatOptions) -> String {
    let src = tokens.source.source();
    if src.is_empty() {
        return String::new();
    }
    let unit = if opts.use_tabs {
        "\t".to_owned()
    } else {
        " ".repeat(opts.indent.max(1))
    };

    // Map each TokenIndex to its owning CST NodeKind (e.g. K::Prefix, K::Postfix, K::Binary, K::Call).
    let n_toks = tokens.size();
    let mut tok_node_kind = vec![K::None; n_toks];
    for ni in 0..tree.len() {
        let node = NodeId::new(ni as i32);
        let nk = tree.kind(node);
        for tok in tree.tokens(node) {
            let ti = tok.index();
            if ti < tok_node_kind.len() {
                tok_node_kind[ti] = nk;
            }
        }
    }

    // Build flat token info list (excluding FileStart / FileEnd / synthetic zero-width tokens).
    let mut infos: Vec<TokInfo> = Vec::with_capacity(n_toks);
    for ti in 0..n_toks {
        let idx = TokenIndex::new(ti as i32);
        let kind = tokens.get_kind(idx);
        if matches!(kind, Tok::FileStart | Tok::FileEnd) {
            continue;
        }
        let start = tokens.get_token_offset(idx) as usize;
        let text = tokens.get_token_text(idx);
        let end = (start + text.len()).min(src.len());
        let line = tokens.get_line_number_from_token_index(idx);
        infos.push(TokInfo {
            kind,
            node_kind: tok_node_kind[ti],
            start,
            end,
            line,
        });
    }

    let comments = &tokens.comments;
    let mut ci = 0usize;
    let mut out = String::with_capacity(src.len() + 32);
    let mut depth: isize = 0;
    let mut at_line_start = true;
    let mut last_emitted_end: usize = 0;
    let mut prev_tok: Option<TokInfo> = None;
    let mut prev2_tok: Option<TokInfo> = None;

    let count_newlines = |from: usize, to: usize| -> usize {
        if to <= from || from >= src.len() {
            return 0;
        }
        src[from..to.min(src.len())].bytes().filter(|&b| b == b'\n').count()
    };

    let mut ti = 0usize;
    while ti < infos.len() {
        let tok = infos[ti];

        // Emit any comments that appear before this token.
        while ci < comments.len() && (comments[ci].span.start() as usize) < tok.start {
            let c = &comments[ci];
            let c_start = c.span.start() as usize;
            let c_end = (c.span.end() as usize).min(src.len());
            let c_text = src[c_start..c_end].trim_end();
            let nl = count_newlines(last_emitted_end, c_start);

            if !c.own_line && !at_line_start && nl == 0 {
                out.push(' ');
                out.push_str(c_text);
                if c_text.starts_with("//") {
                    out.push('\n');
                    at_line_start = true;
                    prev_tok = None;
                    prev2_tok = None;
                }
            } else {
                if !at_line_start {
                    out.push('\n');
                }
                if !out.is_empty() && nl >= 2 && !out.ends_with("\n\n") {
                    out.push('\n');
                }
                push_indent(&mut out, &unit, depth.max(0));
                out.push_str(c_text);
                out.push('\n');
                at_line_start = true;
                prev_tok = None;
                prev2_tok = None;
            }
            last_emitted_end = c_end;
            ci += 1;
        }

        // Handle line break between previous token/comment and `tok`.
        let nl = if last_emitted_end > 0 {
            count_newlines(last_emitted_end, tok.start)
        } else {
            0
        };
        if nl > 0 {
            if !at_line_start {
                out.push('\n');
                at_line_start = true;
            }
            if !out.is_empty() && nl >= 2 && !out.ends_with("\n\n") {
                out.push('\n');
            }
            prev_tok = None;
            prev2_tok = None;
        }

        // Verbatim IR section (`IrFnBegin ..= IrFnEnd` or `IrSnippetBegin ..= IrSnippetEnd`).
        if matches!(tok.kind, Tok::IrFnBegin | Tok::IrSnippetBegin) {
            let end_kind = if tok.kind == Tok::IrFnBegin {
                Tok::IrFnEnd
            } else {
                Tok::IrSnippetEnd
            };
            let mut end_ti = ti;
            while end_ti + 1 < infos.len() && infos[end_ti].kind != end_kind {
                end_ti += 1;
            }
            let raw_start = tok.start;
            let raw_end = infos[end_ti].end;
            let raw_slice = &src[raw_start..raw_end];
            if at_line_start {
                push_indent(&mut out, &unit, depth.max(0));
                at_line_start = false;
            } else if prev_tok.is_some() {
                out.push(' ');
            }
            let raw_lines: Vec<&str> = raw_slice.lines().collect();
            for (li, rl) in raw_lines.iter().enumerate() {
                if li == 0 {
                    out.push_str(rl.trim());
                } else if li + 1 == raw_lines.len() && rl.trim() == "}" {
                    out.push('\n');
                    push_indent(&mut out, &unit, depth.max(0));
                    out.push('}');
                } else {
                    out.push('\n');
                    out.push_str(rl.trim_end());
                }
            }
            // Skip any comments inside the IR span.
            while ci < comments.len() && (comments[ci].span.start() as usize) < raw_end {
                ci += 1;
            }
            last_emitted_end = raw_end;
            prev2_tok = prev_tok;
            prev_tok = Some(infos[end_ti]);
            ti = end_ti + 1;
            continue;
        }

        // Verbatim interpolated string (`FormatBegin ..= FormatEnd`, e.g. `f"x={v:.2}"`).
        if tok.kind == Tok::FormatBegin {
            let mut end_ti = ti;
            let mut fdepth = 1usize;
            while end_ti + 1 < infos.len() && fdepth > 0 {
                end_ti += 1;
                match infos[end_ti].kind {
                    Tok::FormatBegin => fdepth += 1,
                    Tok::FormatEnd => fdepth -= 1,
                    _ => {}
                }
            }
            let raw_start = tok.start;
            let raw_end = infos[end_ti].end;
            if at_line_start {
                let leading = leading_closes_on_line(&infos, ti);
                push_indent(&mut out, &unit, (depth - leading).max(0));
                at_line_start = false;
            } else if let Some(p) = prev_tok
                && cst_needs_space(src, prev2_tok, p, tok, infos.get(ti + 1).copied())
            {
                out.push(' ');
            }
            out.push_str(&src[raw_start..raw_end]);
            last_emitted_end = raw_end;
            prev2_tok = prev_tok;
            prev_tok = Some(infos[end_ti]);
            ti = end_ti + 1;
            continue;
        }

        // Normal token: emit indentation at line start or CST-driven space mid-line.
        let next_tok = infos.get(ti + 1).copied();
        if at_line_start {
            let leading = leading_closes_on_line(&infos, ti);
            push_indent(&mut out, &unit, (depth - leading).max(0));
            at_line_start = false;
        } else if let Some(p) = prev_tok
            && cst_needs_space(src, prev2_tok, p, tok, next_tok)
        {
            out.push(' ');
        }

        let text = &src[tok.start..tok.end];
        out.push_str(text);

        match tok.kind {
            Tok::LBrace | Tok::LParen | Tok::LBracket => depth += 1,
            Tok::RBrace | Tok::RParen | Tok::RBracket => depth = (depth - 1).max(0),
            _ => {}
        }

        last_emitted_end = tok.end;
        prev2_tok = prev_tok;
        prev_tok = Some(tok);
        ti += 1;
    }

    // Emit any trailing comments at EOF.
    while ci < comments.len() {
        let c = &comments[ci];
        let c_start = c.span.start() as usize;
        let c_end = (c.span.end() as usize).min(src.len());
        let c_text = src[c_start..c_end].trim_end();
        let nl = count_newlines(last_emitted_end, c_start);
        if !c.own_line && !at_line_start && nl == 0 {
            out.push(' ');
            out.push_str(c_text);
        } else {
            if !at_line_start {
                out.push('\n');
            }
            if !out.is_empty() && nl >= 2 && !out.ends_with("\n\n") {
                out.push('\n');
            }
            push_indent(&mut out, &unit, depth.max(0));
            out.push_str(c_text);
            out.push('\n');
            at_line_start = true;
        }
        last_emitted_end = c_end;
        ci += 1;
    }

    while out.ends_with("\n\n") {
        out.pop();
    }
    if !out.is_empty() && !out.ends_with('\n') {
        out.push('\n');
    }
    out
}

/// Counts consecutive closing brackets (`}`, `)`, `]`) at the start of `infos[start]`'s line.
fn leading_closes_on_line(infos: &[TokInfo], start: usize) -> isize {
    let line = infos[start].line;
    let mut n = 0isize;
    for tok in &infos[start..] {
        if tok.line != line {
            break;
        }
        if matches!(tok.kind, Tok::RBrace | Tok::RParen | Tok::RBracket) {
            n += 1;
        } else {
            break;
        }
    }
    n
}

fn push_indent(out: &mut String, unit: &str, level: isize) {
    for _ in 0..level {
        out.push_str(unit);
    }
}

fn is_control_keyword(s: &str) -> bool {
    matches!(
        s,
        "if" | "else" | "while" | "for" | "in" | "match" | "return" | "break" | "continue"
            | "use" | "extend" | "struct" | "enum" | "union" | "trait" | "where" | "is"
            | "from" | "as" | "out" | "inout" | "move" | "unsafe" | "defer" | "loop"
    )
}

fn is_prefix_context(src: &str, tok: TokInfo) -> bool {
    let text = &src[tok.start..tok.end];
    matches!(
        tok.kind,
        Tok::LParen
            | Tok::LBracket
            | Tok::LBrace
            | Tok::Comma
            | Tok::Semi
            | Tok::Colon
            | Tok::ColonColon
            | Tok::Eq
            | Tok::Arrow
            | Tok::FatArrow
            | Tok::Operator
    ) || (tok.kind == Tok::Identifier && is_control_keyword(text))
}

/// Determines canonical horizontal spacing between two adjacent tokens on the same line,
/// using their CST `NodeKind`s (`K::Prefix`, `K::Postfix`, `K::Binary`, `K::Call`, `K::Index`, etc.).
fn cst_needs_space(
    src: &str,
    prev2: Option<TokInfo>,
    prev: TokInfo,
    cur: TokInfo,
    next: Option<TokInfo>,
) -> bool {
    let p_text = &src[prev.start..prev.end];
    let c_text = &src[cur.start..cur.end];

    // `:=` is lexed as adjacent `Tok::Colon` + `Tok::Eq`: space before `:`, NO space between `:` and `=`.
    if prev.kind == Tok::Colon && cur.kind == Tok::Eq && prev.end == cur.start {
        return false;
    }
    if cur.kind == Tok::Colon
        && next.is_some_and(|nx| nx.kind == Tok::Eq && cur.end == nx.start)
    {
        return true;
    }

    // Never space before tight closing punctuation.
    if matches!(cur.kind, Tok::Comma | Tok::Semi | Tok::RParen | Tok::RBracket | Tok::Colon) {
        return false;
    }
    // Never space after tight opening/prefix sigils.
    if matches!(
        prev.kind,
        Tok::LParen | Tok::LBracket | Tok::At | Tok::Hash | Tok::Dollar | Tok::Backslash
    ) {
        return false;
    }
    // Range operators `..` and `..=` stay tight (`0..n`, `0..=10`).
    if matches!(p_text, ".." | "..=") || matches!(c_text, ".." | "..=") {
        return false;
    }
    // Member access & implicit member/struct `.`: `a.b`, `p.*`, `.some(1)`, `.{ x = 1 }`.
    if prev.kind == Tok::Dot {
        return false;
    }
    if cur.kind == Tok::Dot {
        return is_prefix_context(src, prev)
            && !matches!(prev.kind, Tok::LParen | Tok::LBracket | Tok::LBrace | Tok::Dot);
    }
    // Braces: `{}` tight; single-line `{ a, b }` gets inner spaces; space before `{` unless `.{`, `({`, `[{`.
    if prev.kind == Tok::LBrace {
        return cur.kind != Tok::RBrace;
    }
    if cur.kind == Tok::RBrace {
        return prev.kind != Tok::LBrace;
    }
    if cur.kind == Tok::LBrace {
        return !matches!(prev.kind, Tok::Dot | Tok::LParen | Tok::LBracket);
    }
    // CST-exact prefix & postfix operators!
    if prev.node_kind == K::Prefix && prev.kind == Tok::Operator {
        return false;
    }
    if cur.node_kind == K::Postfix && cur.kind == Tok::Operator {
        return false;
    }
    // Fallback for prefix/postfix `?` or unary `-`/`!`/`&`/`*` inside error-recovered or form nodes.
    if cur.kind == Tok::Operator && c_text == "?" && !is_prefix_context(src, prev) {
        return false;
    }
    if prev.kind == Tok::Operator
        && matches!(p_text, "-" | "+" | "!" | "&" | "*" | "~" | "?")
        && prev.node_kind != K::Binary
        && prev2.is_none_or(|p2| is_prefix_context(src, p2))
    {
        return false;
    }
    // Calls and indexing: `foo(x)`, `xs[i]`, `fn(a: i64)` stay tight; `if (x)` / `return (a, b)` get a space.
    if matches!(cur.kind, Tok::LParen | Tok::LBracket) {
        return match prev.kind {
            Tok::Identifier => is_control_keyword(p_text),
            Tok::Operator => prev.node_kind != K::Prefix,
            Tok::Comma | Tok::Semi | Tok::Colon | Tok::LBrace | Tok::Eq | Tok::ColonColon | Tok::Arrow | Tok::FatArrow => true,
            _ => false,
        };
    }
    // Space after `,`, `;`, `:`.
    if matches!(prev.kind, Tok::Comma | Tok::Semi | Tok::Colon) {
        return true;
    }
    // Space around declaration, arrow, and binary operators (`::`, `:=`, `=`, `->`, `=>`, `+`, `==`, etc.).
    if matches!(
        prev.kind,
        Tok::ColonColon | Tok::Eq | Tok::Arrow | Tok::FatArrow | Tok::Operator
    ) || matches!(
        cur.kind,
        Tok::ColonColon | Tok::Eq | Tok::Arrow | Tok::FatArrow | Tok::Operator
    ) {
        return true;
    }
    true
}

/// Renders a compact line-by-line diff between `old` and `new` for `dark fmt --diff`.
pub fn unified_diff(path: &str, old: &str, new: &str) -> String {
    let old_lines: Vec<&str> = old.lines().collect();
    let new_lines: Vec<&str> = new.lines().collect();
    let mut out = format!("--- {path}\n+++ {path}\n");
    let max_len = old_lines.len().max(new_lines.len());
    for i in 0..max_len {
        let o = old_lines.get(i).copied();
        let n = new_lines.get(i).copied();
        if o != n {
            out.push_str(&format!("@@ line {} @@\n", i + 1));
            if let Some(ol) = o {
                out.push_str(&format!("-{ol}\n"));
            }
            if let Some(nl) = n {
                out.push_str(&format!("+{nl}\n"));
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn formats_functions_operators_structs_and_comments_idempotently() {
        let ugly = "\n\nuse std.io.{println}\n\n\n\nadd::fn(a:i64,b:i64)->i64{\nres:=a+b\nif !false&&res>0{\nreturn -res+2*res // keep comment\n}\nreturn 0\n}\n";
        let expected = "\
use std.io.{ println }

add :: fn(a: i64, b: i64) -> i64 {
    res := a + b
    if !false && res > 0 {
        return -res + 2 * res // keep comment
    }
    return 0
}
";
        let once = format_source(ugly, &FormatOptions::default());
        assert_eq!(once, expected);
        let twice = format_source(&once, &FormatOptions::default());
        assert_eq!(twice, once);
    }

    #[test]
    fn preserves_strings_ranges_attributes_and_custom_indent() {
        let src = "@private\nrun::fn(w:inout Workspace){\nfor i in 0..10{\ns:=f\"a+b={i}\"\n_ = w.dependency(\"x\",.path(\"../x\"))\n}\n}\n";
        let formatted = format_source(
            src,
            &FormatOptions {
                indent: 2,
                max_width: 100,
                use_tabs: false,
            },
        );
        let expected = "\
@private
run :: fn(w: inout Workspace) {
  for i in 0..10 {
    s := f\"a+b={i}\"
    _ = w.dependency(\"x\", .path(\"../x\"))
  }
}
";
        assert_eq!(formatted, expected);
    }

    #[test]
    fn preserves_ir_blocks_verbatim() {
        let src = "add :: fn(a: i32, b: i32) -> i32 {\n#ir {\n  %r = arith.addi %a, %b : i32\n  func.return %r : i32\n}\n}\n";
        let formatted = format_source(src, &FormatOptions::default());
        assert!(formatted.contains("  %r = arith.addi %a, %b : i32\n"));
        assert!(formatted.contains("  func.return %r : i32\n"));
    }
}
