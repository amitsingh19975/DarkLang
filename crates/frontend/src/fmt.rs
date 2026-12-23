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

impl FormatOptions {
    /// Loads formatting options for `path` (a file or directory) by walking up parent
    /// directories for `.darkfmt.toml` / `darkfmt.toml` and `.editorconfig`.
    ///
    /// Recognized keys:
    /// - `.darkfmt.toml` / `darkfmt.toml`: `max_width`, `max_cols`, `indent`, `use_tabs`
    /// - `.editorconfig` (`[*]` or `[*.dk]`): `max_line_length`, `indent_size`, `indent_style`
    pub fn for_path(path: &std::path::Path) -> Self {
        let mut opts = Self::default();
        let start_dir = if path.is_dir() {
            path
        } else {
            path.parent().unwrap_or(path)
        };
        let mut dirs: Vec<&std::path::Path> = start_dir.ancestors().collect();
        dirs.reverse();
        for dir in dirs {
            let ec = dir.join(".editorconfig");
            if ec.is_file()
                && let Ok(text) = std::fs::read_to_string(&ec)
            {
                opts.apply_editorconfig(&text);
            }
            for name in [".darkfmt.toml", "darkfmt.toml"] {
                let cfg = dir.join(name);
                if cfg.is_file()
                    && let Ok(text) = std::fs::read_to_string(&cfg)
                {
                    opts.apply_toml(&text);
                }
            }
        }
        opts
    }

    fn apply_toml(&mut self, text: &str) {
        for raw_line in text.lines() {
            let line = raw_line.split('#').next().unwrap_or("").trim();
            let Some((k, v)) = line.split_once('=') else {
                continue;
            };
            let key = k.trim();
            let val = v.trim().trim_matches('"');
            match key {
                "max_width" | "max_cols" | "maxCols" | "maxWidth" | "print_width" | "printWidth" => {
                    if let Ok(n) = val.parse::<usize>() {
                        self.max_width = n.max(20);
                    }
                }
                "indent" | "indent_size" | "tab_size" => {
                    if let Ok(n) = val.parse::<usize>() {
                        self.indent = n.max(1);
                    }
                }
                "use_tabs" | "useTabs" => {
                    if let Ok(b) = val.parse::<bool>() {
                        self.use_tabs = b;
                    }
                }
                _ => {}
            }
        }
    }

    fn apply_editorconfig(&mut self, text: &str) {
        let mut active = false;
        for raw_line in text.lines() {
            let line = raw_line.split(['#', ';']).next().unwrap_or("").trim();
            if line.is_empty() {
                continue;
            }
            if line.starts_with('[') && line.ends_with(']') {
                let sec = line[1..line.len() - 1].trim();
                active = sec == "*"
                    || sec == "*.dk"
                    || sec.split(',').any(|p| matches!(p.trim(), "*" | "*.dk" | "{*.dk}"));
                continue;
            }
            if !active {
                continue;
            }
            let Some((k, v)) = line.split_once('=') else {
                continue;
            };
            let key = k.trim().to_ascii_lowercase();
            let val = v.trim().to_ascii_lowercase();
            match key.as_str() {
                "max_line_length" => {
                    if let Ok(n) = val.parse::<usize>() {
                        self.max_width = n.max(20);
                    }
                }
                "indent_size" => {
                    if let Ok(n) = val.parse::<usize>() {
                        self.indent = n.max(1);
                    }
                }
                "indent_style" => {
                    if val == "tab" {
                        self.use_tabs = true;
                    } else if val == "space" {
                        self.use_tabs = false;
                    }
                }
                _ => {}
            }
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
        let codes = dark_lang_diagnostics::code_registry();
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
                import_groups: &[],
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
            import_groups: &[],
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
        let mut raw_len = text.len();
        if src.as_bytes().get(start) == Some(&b'`') && !text.starts_with('`') {
            raw_len += 2;
        }
        let end = (start + raw_len).min(src.len());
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
    let plan = plan_line_breaks(src, &infos, tokens, opts);
    let mut ci = 0usize;
    let mut out = String::with_capacity(src.len() + 32);
    // Stack of open brackets `(output_line, incremented_indent)`: at most one indent level per line
    // (so `foo(.{\n    x = 1,\n})` indents once, not twice).
    let mut open_stack: Vec<(u32, bool)> = Vec::new();
    let mut out_line: u32 = 1;
    let mut depth: isize = 0;
    let mut at_line_start = true;
    let mut last_emitted_end: usize = 0;
    let mut prev_tok: Option<TokInfo> = None;
    let mut prev2_tok: Option<TokInfo> = None;
    let mut last_tok: Option<TokInfo> = None;
    let mut expr_cont_depth: Option<isize> = None;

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
                    out_line += 1;
                    at_line_start = true;
                    prev_tok = None;
                    prev2_tok = None;
                }
            } else {
                if !at_line_start {
                    out.push('\n');
                    out_line += 1;
                }
                if !out.is_empty() && nl >= 2 && !out.ends_with("\n\n") {
                    out.push('\n');
                    out_line += 1;
                }
                push_indent(&mut out, &unit, depth.max(0));
                out.push_str(c_text);
                out.push('\n');
                out_line += 1;
                at_line_start = true;
                prev_tok = None;
                prev2_tok = None;
            }
            last_emitted_end = c_start + c_text.len();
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
                out_line += 1;
                at_line_start = true;
            }
            if !out.is_empty() && nl >= 2 && !out.ends_with("\n\n") {
                out.push('\n');
                out_line += 1;
                expr_cont_depth = None;
            }
            prev_tok = None;
            prev2_tok = None;
        }

        // Apply planned trailing comma / line break before `tok` (from `max_width` wrapping).
        if plan.trailing_comma_before[ti] {
            out.push(',');
        }
        if plan.break_before[ti] && !at_line_start {
            out.push('\n');
            out_line += 1;
            at_line_start = true;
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
                    out_line += 1;
                    push_indent(&mut out, &unit, depth.max(0));
                    out.push('}');
                } else {
                    out.push('\n');
                    out_line += 1;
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
            last_tok = prev_tok;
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
                let leading = leading_close_dedent(&infos, ti, &open_stack, &plan);
                let extra = line_continuation_indent(
                    depth,
                    leading,
                    last_tok,
                    tok,
                    &mut expr_cont_depth,
                );
                push_indent(&mut out, &unit, (depth - leading + extra).max(0));
                at_line_start = false;
            } else if let Some(p) = prev_tok
                && cst_needs_space(src, &infos, ti, prev2_tok, p, tok, infos.get(ti + 1).copied())
            {
                out.push(' ');
            }
            out.push_str(&src[raw_start..raw_end]);
            last_emitted_end = raw_end;
            prev2_tok = prev_tok;
            prev_tok = Some(infos[end_ti]);
            last_tok = prev_tok;
            ti = end_ti + 1;
            continue;
        }

        // Normal token: emit indentation at line start or CST-driven space mid-line.
        let next_tok = infos.get(ti + 1).copied();
        if at_line_start {
            let leading = leading_close_dedent(&infos, ti, &open_stack, &plan);
            let extra = line_continuation_indent(
                depth,
                leading,
                last_tok,
                tok,
                &mut expr_cont_depth,
            );
            push_indent(&mut out, &unit, (depth - leading + extra).max(0));
            at_line_start = false;
        } else if let Some(p) = prev_tok
            && cst_needs_space(src, &infos, ti, prev2_tok, p, tok, next_tok)
        {
            out.push(' ');
        }

        let text = &src[tok.start..tok.end];
        out.push_str(text);

        match tok.kind {
            Tok::LBrace | Tok::LParen | Tok::LBracket => {
                let already_indented_line = open_stack
                    .iter()
                    .rev()
                    .any(|&(line, ind)| line == out_line && ind);
                let inc = !already_indented_line;
                open_stack.push((out_line, inc));
                if inc {
                    depth += 1;
                }
            }
            Tok::RBrace | Tok::RParen | Tok::RBracket => {
                if let Some((_, inc)) = open_stack.pop() {
                    if inc {
                        depth = (depth - 1).max(0);
                    }
                }
            }
            _ => {}
        }

        last_emitted_end = tok.end;
        last_tok = Some(tok);
        if plan.break_after[ti] {
            out.push('\n');
            out_line += 1;
            at_line_start = true;
            prev_tok = None;
            prev2_tok = None;
        } else {
            prev2_tok = prev_tok;
            prev_tok = Some(tok);
        }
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
        last_emitted_end = c_start + c_text.len();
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

struct BreakPlan {
    break_before: Vec<bool>,
    break_after: Vec<bool>,
    trailing_comma_before: Vec<bool>,
}

/// Plans `rustfmt`-style line wraps for single-line delimited groups (`.{ ... }`, `(...)`, `[...]`,
/// `{ ... }`) on lines that exceed `opts.max_width`.
fn plan_line_breaks(
    src: &str,
    infos: &[TokInfo],
    tokens: &Tokens,
    opts: &FormatOptions,
) -> BreakPlan {
    let n = infos.len();
    let mut plan = BreakPlan {
        break_before: vec![false; n],
        break_after: vec![false; n],
        trailing_comma_before: vec![false; n],
    };
    if n == 0 || opts.max_width == 0 {
        return plan;
    }

    // 1. Mark verbatim spans (`#ir { ... }`, `fn.ir { ... }`, `f"..."`) and match bracket pairs.
    let mut in_verbatim = vec![false; n];
    let mut matching_close: Vec<Option<usize>> = vec![None; n];
    let mut bracket_stack: Vec<(Tok, usize)> = Vec::new();
    let mut i = 0;
    while i < n {
        let k = infos[i].kind;
        if matches!(k, Tok::IrFnBegin | Tok::IrSnippetBegin) {
            let end_kind = if k == Tok::IrFnBegin { Tok::IrFnEnd } else { Tok::IrSnippetEnd };
            in_verbatim[i] = true;
            while i + 1 < n && infos[i].kind != end_kind {
                i += 1;
                in_verbatim[i] = true;
            }
            i += 1;
            continue;
        }
        if k == Tok::FormatBegin {
            let mut fdepth = 1usize;
            in_verbatim[i] = true;
            while i + 1 < n && fdepth > 0 {
                i += 1;
                in_verbatim[i] = true;
                match infos[i].kind {
                    Tok::FormatBegin => fdepth += 1,
                    Tok::FormatEnd => fdepth -= 1,
                    _ => {}
                }
            }
            i += 1;
            continue;
        }
        match k {
            Tok::LParen | Tok::LBracket | Tok::LBrace => bracket_stack.push((k, i)),
            Tok::RParen | Tok::RBracket | Tok::RBrace => {
                let want = match k {
                    Tok::RParen => Tok::LParen,
                    Tok::RBracket => Tok::LBracket,
                    _ => Tok::LBrace,
                };
                if let Some(&(ok, oi)) = bracket_stack.last()
                    && ok == want
                {
                    bracket_stack.pop();
                    matching_close[oi] = Some(i);
                }
            }
            _ => {}
        }
        i += 1;
    }

    let indent_w = opts.indent.max(1);
    let has_comment_in = |lo: usize, hi: usize| -> bool {
        tokens.comments.iter().any(|c| {
            let cs = c.span.start() as usize;
            cs >= lo && cs < hi
        })
    };

    let rendered_width = |start: usize, end: usize, base_indent: usize| -> usize {
        let mut w = base_indent;
        let mut prev: Option<TokInfo> = None;
        let mut prev2: Option<TokInfo> = None;
        let mut j = start;
        while j < end {
            let tok = infos[j];
            if tok.kind == Tok::FormatBegin {
                let mut e = j;
                let mut fd = 1usize;
                while e + 1 < end && fd > 0 {
                    e += 1;
                    match infos[e].kind {
                        Tok::FormatBegin => fd += 1,
                        Tok::FormatEnd => fd -= 1,
                        _ => {}
                    }
                }
                if let Some(p) = prev
                    && cst_needs_space(src, infos, j, prev2, p, tok, infos.get(j + 1).copied())
                {
                    w += 1;
                }
                w += infos[e].end.saturating_sub(tok.start);
                prev2 = prev;
                prev = Some(infos[e]);
                j = e + 1;
                continue;
            }
            if let Some(p) = prev
                && cst_needs_space(src, infos, j, prev2, p, tok, infos.get(j + 1).copied())
            {
                w += 1;
            }
            w += tok.end.saturating_sub(tok.start);
            prev2 = prev;
            prev = Some(tok);
            j += 1;
        }
        w
    };

    // 2. Walk source lines, tracking indent depth, and wrap any line exceeding `opts.max_width`.
    let mut open_stack: Vec<(u32, bool)> = Vec::new();
    let mut depth: isize = 0;
    let mut line_start = 0usize;
    while line_start < n {
        if in_verbatim[line_start] {
            line_start += 1;
            continue;
        }
        let line_no = infos[line_start].line;
        let mut line_end = line_start + 1;
        while line_end < n && !in_verbatim[line_end] && infos[line_end].line == line_no {
            line_end += 1;
        }

        // Compute leading dedent for this source line.
        let mut lead_closes = 0usize;
        for tok in &infos[line_start..line_end] {
            if matches!(tok.kind, Tok::RBrace | Tok::RParen | Tok::RBracket) {
                lead_closes += 1;
            } else {
                break;
            }
        }
        let lead_dedent: isize = open_stack
            .iter()
            .rev()
            .take(lead_closes)
            .filter(|&&(_, inc)| inc)
            .count() as isize;
        let base_indent = ((depth - lead_dedent).max(0) as usize) * indent_w;

        // Worklist of `(seg_start, seg_end, cur_indent)` on this source line.
        let mut work: Vec<(usize, usize, usize)> = vec![(line_start, line_end, base_indent)];
        while let Some((s_start, s_end, cur_indent)) = work.pop() {
            if s_start >= s_end || rendered_width(s_start, s_end, cur_indent) <= opts.max_width {
                continue;
            }

            // Collect top-level commas inside an open..close span.
            let top_commas = |open: usize, close: usize| -> Vec<usize> {
                let mut res = Vec::new();
                let mut k = open + 1;
                while k < close {
                    if let Some(mc) = matching_close[k]
                        && mc < close
                    {
                        k = mc + 1;
                        continue;
                    }
                    if infos[k].kind == Tok::Comma {
                        res.push(k);
                    }
                    k += 1;
                }
                res
            };

            // Pick best outermost single-line group in `s_start..s_end`:
            // Tier 1: `{ ... }` with commas (struct literal `.{ ... }`, `use .{ ... }`, `match { ... }`)
            // Tier 2: widest `[ ... ]` or `( ... )` with commas (params, calls, arrays)
            // Tier 3: `{ ... }` block without commas (`if cond { return ... }`)
            let mut tier1: Option<(usize, usize, Vec<usize>)> = None;
            let mut tier2: Option<(usize, usize, Vec<usize>)> = None;
            let mut tier3: Option<(usize, usize)> = None;

            let mut k = s_start;
            while k < s_end {
                if !in_verbatim[k]
                    && let Some(close) = matching_close[k]
                    && close < s_end
                    && close > k + 1
                    && !has_comment_in(infos[k].start, infos[close].end)
                {
                    let is_ir_header = k >= 2
                        && infos[k - 2].kind == Tok::Hash
                        && &src[infos[k - 1].start..infos[k - 1].end] == "ir";
                    let is_from_clause = k >= 1
                        && &src[infos[k - 1].start..infos[k - 1].end] == "from";
                    if !is_ir_header && !is_from_clause {
                        let commas = top_commas(k, close);
                        match infos[k].kind {
                            Tok::LBrace if !commas.is_empty() => {
                                if tier1.is_none() {
                                    tier1 = Some((k, close, commas));
                                }
                            }
                            Tok::LBracket | Tok::LParen if !commas.is_empty() => {
                                let span_w = infos[close].end.saturating_sub(infos[k].start);
                                let better = tier2
                                    .as_ref()
                                    .is_none_or(|&(bo, bc, _)| span_w > infos[bc].end.saturating_sub(infos[bo].start));
                                if better {
                                    tier2 = Some((k, close, commas));
                                }
                            }
                            Tok::LBrace => {
                                if tier3.is_none() {
                                    tier3 = Some((k, close));
                                }
                            }
                            _ => {}
                        }
                    }
                    k = close + 1;
                    continue;
                }
                k += 1;
            }

            let chosen = if let Some((o, c, commas)) = tier1 {
                Some((o, c, commas))
            } else if let Some((o, c, commas)) = tier2 {
                Some((o, c, commas))
            } else {
                tier3.map(|(o, c)| (o, c, Vec::new()))
            };

            if let Some((open, close, commas)) = chosen {
                let inner_indent = cur_indent + indent_w;
                if !commas.is_empty() {
                    plan.break_after[open] = true;
                    plan.break_before[close] = true;
                    let mut item_start = open + 1;
                    for &cm in &commas {
                        plan.break_after[cm] = true;
                        work.push((item_start, cm + 1, inner_indent));
                        item_start = cm + 1;
                    }
                    if item_start < close {
                        let extra = if infos[close - 1].kind != Tok::Comma {
                            plan.trailing_comma_before[close] = true;
                            1
                        } else {
                            0
                        };
                        work.push((item_start, close, inner_indent + extra));
                    }
                } else {
                    // For a block with closure captures `{ |a, b| body }`, break after the closing `|`.
                    let mut break_open = open;
                    if infos[open].kind == Tok::LBrace
                        && open + 2 < close
                        && infos[open + 1].kind == Tok::Operator
                        && &src[infos[open + 1].start..infos[open + 1].end] == "|"
                    {
                        let mut p = open + 2;
                        while p < close {
                            if infos[p].kind == Tok::Operator && &src[infos[p].start..infos[p].end] == "|" {
                                break_open = p;
                                break;
                            }
                            p += 1;
                        }
                    }
                    plan.break_after[break_open] = true;
                    plan.break_before[close] = true;
                    if break_open + 1 < close {
                        work.push((break_open + 1, close, inner_indent));
                    }
                }
                if open > s_start {
                    work.push((s_start, open + 1, cur_indent));
                }
                if close + 1 < s_end {
                    work.push((close, s_end, cur_indent));
                }
            }
        }

        // Advance `open_stack` / `depth` across this source line.
        for tok in &infos[line_start..line_end] {
            match tok.kind {
                Tok::LBrace | Tok::LParen | Tok::LBracket => {
                    let already = open_stack.iter().rev().any(|&(l, ind)| l == line_no && ind);
                    let inc = !already;
                    open_stack.push((line_no, inc));
                    if inc {
                        depth += 1;
                    }
                }
                Tok::RBrace | Tok::RParen | Tok::RBracket => {
                    if let Some((_, inc)) = open_stack.pop()
                        && inc
                    {
                        depth = (depth - 1).max(0);
                    }
                }
                _ => {}
            }
        }

        line_start = line_end;
    }

    plan
}

/// Computes how many indent levels the leading closing brackets (`}`, `)`, `]`) on `infos[start]`'s
/// output line pop from `open_stack`.
fn leading_close_dedent(
    infos: &[TokInfo],
    start: usize,
    open_stack: &[(u32, bool)],
    plan: &BreakPlan,
) -> isize {
    let line = infos[start].line;
    let mut count = 0usize;
    for (offset, tok) in infos[start..].iter().enumerate() {
        let idx = start + offset;
        if tok.line != line {
            break;
        }
        if offset > 0 && (plan.break_before[idx] || plan.break_after[idx - 1]) {
            break;
        }
        if matches!(tok.kind, Tok::RBrace | Tok::RParen | Tok::RBracket) {
            count += 1;
        } else {
            break;
        }
    }
    let mut dedent = 0isize;
    for &(_, inc) in open_stack.iter().rev().take(count) {
        if inc {
            dedent += 1;
        }
    }
    dedent
}

fn push_indent(out: &mut String, unit: &str, level: isize) {
    for _ in 0..level {
        out.push_str(unit);
    }
}

fn is_trailing_cont_tok(tok: TokInfo) -> bool {
    matches!(tok.kind, Tok::Eq | Tok::ColonColon | Tok::FatArrow)
        || (tok.kind == Tok::Operator && tok.node_kind == K::Binary)
}

fn is_leading_cont_tok(tok: TokInfo) -> bool {
    (tok.kind == Tok::Operator && tok.node_kind == K::Binary)
        || (tok.kind == Tok::Dot && tok.node_kind == K::Member)
}

fn line_continuation_indent(
    depth: isize,
    leading: isize,
    last_tok: Option<TokInfo>,
    tok: TokInfo,
    expr_cont_depth: &mut Option<isize>,
) -> isize {
    let base = (depth - leading).max(0);
    if leading > 0 {
        if let Some(d) = *expr_cont_depth {
            if base < d {
                *expr_cont_depth = None;
                return 0;
            }
            return 1;
        }
        return 0;
    }
    if last_tok.is_some_and(is_trailing_cont_tok) {
        if expr_cont_depth.is_none_or(|d| base > d) {
            *expr_cont_depth = Some(base);
        }
        return 1;
    }
    if is_leading_cont_tok(tok) {
        return if *expr_cont_depth == Some(base) { 2 } else { 1 };
    }
    if let Some(d) = *expr_cont_depth {
        if base > d {
            return 1;
        }
        *expr_cont_depth = None;
    }
    0
}

fn is_control_keyword(s: &str) -> bool {
    matches!(
        s,
        "if" | "else" | "while" | "for" | "in" | "match" | "return" | "break" | "continue"
            | "use" | "extend" | "struct" | "enum" | "union" | "trait" | "where" | "is"
            | "from" | "as" | "out" | "inout" | "move" | "unsafe" | "defer" | "loop"
    )
}

fn is_paren_spaced_keyword(s: &str) -> bool {
    matches!(
        s,
        "if" | "else" | "while" | "for" | "in" | "match" | "return" | "break" | "continue"
            | "where" | "is" | "from" | "as" | "out" | "inout" | "move" | "unsafe" | "defer"
            | "loop"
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
    infos: &[TokInfo],
    cur_ti: usize,
    prev2: Option<TokInfo>,
    prev: TokInfo,
    cur: TokInfo,
    next: Option<TokInfo>,
) -> bool {
    let p_text = &src[prev.start..prev.end];
    let c_text = &src[cur.start..cur.end];

    // Typed literal suffixes (`0usize`, `45u8`, `1.0f32`) and prefixed string literals (`c"hi"`, `b"hi"`).
    if matches!(
        prev.kind,
        Tok::IntLiteral | Tok::RealLiteral | Tok::StringLiteral | Tok::CharLiteral
    ) && cur.kind == Tok::Identifier
        && prev.end == cur.start
    {
        return false;
    }
    if prev.kind == Tok::Identifier
        && matches!(cur.kind, Tok::StringLiteral | Tok::FormatBegin)
        && prev.end == cur.start
    {
        return false;
    }

    // Never fuse two distinct operator tokens that were separated by whitespace (e.g. `1..= ~0`).
    if prev.kind == Tok::Operator && cur.kind == Tok::Operator && prev.end < cur.start {
        return true;
    }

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
    // Label targets attached to control keywords (`return@ret .none`, `break@outer`).
    if cur.kind == Tok::At
        && prev.kind == Tok::Identifier
        && is_control_keyword(p_text)
        && prev.end == cur.start
    {
        return false;
    }
    // Range operators `..` and `..=` stay tight (`0..n`, `0..=10`), except next to another operator;
    // pack/variadic prefix `...` stays tight before its operand (`...i`, `...[N]`).
    if prev.kind == Tok::Operator && p_text == "..." && cur.kind != Tok::Operator {
        return false;
    }
    if (matches!(p_text, ".." | "..=") && cur.kind != Tok::Operator)
        || (matches!(c_text, ".." | "..=") && prev.kind != Tok::Operator)
    {
        return false;
    }
    // Member access & implicit member/struct `.`: `a.b`, `p.*`, `.some(1)`, `.{ x = 1 }`.
    // Also preserve `use.export .int` / `use.syntax .syntax` (modifier attached to `use`, space before relative `.path`).
    if prev.kind == Tok::Dot {
        return false;
    }
    if cur.kind == Tok::Dot {
        if prev.kind == Tok::Identifier && is_control_keyword(p_text) && prev.end == cur.start {
            return false;
        }
        if prev2.is_some_and(|p2| p2.kind == Tok::At) {
            return true;
        }
        if prev2.is_some_and(|p2| p2.kind == Tok::Dot)
            && cur_ti >= 3
            && infos[cur_ti - 3].kind == Tok::Identifier
            && &src[infos[cur_ti - 3].start..infos[cur_ti - 3].end] == "use"
            && infos[cur_ti - 3].end == infos[cur_ti - 2].start
        {
            return true;
        }
        if prev2.is_some_and(|p2| p2.kind == Tok::Dot) {
            return false;
        }
        return is_prefix_context(src, prev)
            && !matches!(prev.kind, Tok::LParen | Tok::LBracket | Tok::Dot);
    }
    // Always space before `::` (including operator declarations like `! :: fn.op.prefix(...)`).
    if cur.kind == Tok::ColonColon {
        return true;
    }
    // Block/closure capture parameters `{ |err| ... }` / `{ |a, b| ... }`: keep `|` tight to params.
    if prev.kind == Tok::Operator
        && p_text == "|"
        && prev2.is_some_and(|p2| p2.kind == Tok::LBrace)
    {
        return false;
    }
    if cur.kind == Tok::Operator && c_text == "|" {
        let mut k = cur_ti;
        while k > 0 {
            k -= 1;
            let t = infos[k];
            if t.line != cur.line {
                break;
            }
            if t.kind == Tok::Operator && &src[t.start..t.end] == "|" {
                if k > 0 && infos[k - 1].kind == Tok::LBrace && infos[k - 1].line == cur.line {
                    return false;
                }
                break;
            }
            if matches!(t.kind, Tok::LBrace | Tok::RBrace | Tok::Semi) {
                break;
            }
        }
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
    // Fallback for prefix/postfix `?` or unary `-`/`!`/`&`/`*`/`~`/`%` inside error-recovered or form nodes.
    if cur.kind == Tok::Operator && c_text == "?" && !is_prefix_context(src, prev) {
        return false;
    }
    if prev.kind == Tok::Operator
        && matches!(p_text, "-" | "+" | "!" | "&" | "*" | "~" | "?" | "%")
        && prev.node_kind != K::Binary
        && prev2.is_none_or(|p2| is_prefix_context(src, p2))
    {
        return false;
    }
    // Calls and indexing: `foo(x)`, `xs[i]`, `out[i]`, `fn(a: i64)`, `enum($T)`, `@unsafe(c)`, `builtin.mask.is(T)`
    // stay tight; `if (x)`, `return (a, b)`, `out []u8` get a space.
    if matches!(cur.kind, Tok::LParen | Tok::LBracket) {
        if matches!(cur.node_kind, K::Index | K::Call) && prev.kind == Tok::Identifier {
            return false;
        }
        return match prev.kind {
            Tok::Identifier => {
                is_paren_spaced_keyword(p_text)
                    && !prev2.is_some_and(|p2| matches!(p2.kind, Tok::Dot | Tok::At))
            }
            Tok::Operator => prev.node_kind != K::Prefix && p_text != "...",
            Tok::Comma | Tok::Semi | Tok::Colon | Tok::LBrace | Tok::Eq | Tok::ColonColon | Tok::Arrow | Tok::FatArrow => true,
            _ => false,
        };
    }
    // Slice and fixed-array types: `[]T`, `[4]i32`, `[]$T`, `[]*T`, `[]?T` (not `...[N] i: usize`).
    // (`#[test] name`: the `]` that closes a tag is no slice type's)
    if prev.kind == Tok::RBracket && prev.node_kind != K::MetaAttrs {
        if (cur.kind == Tok::Identifier
            && !is_control_keyword(c_text)
            && next.is_none_or(|nx| nx.kind != Tok::Colon))
            || cur.kind == Tok::Dollar
            || (cur.kind == Tok::Operator && cur.node_kind == K::Prefix)
        {
            return false;
        }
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
    fn a_name_after_an_attribute_keeps_its_space() {
        let src = "#[test] adds :: fn() {}\n";
        assert_eq!(format_source(src, &FormatOptions::default()), src);
    }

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

    #[test]
    fn wraps_long_struct_literals_and_params_at_max_width_like_rustfmt() {
        let src = "opt :: fn(key: str, value: str) -> PackageOption from (key, value) = .{ key, kind = 0u8, textVal = value, intVal = 0i64, boolVal = false }\n";
        let expected = "\
opt :: fn(key: str, value: str) -> PackageOption from (key, value) = .{
    key,
    kind = 0u8,
    textVal = value,
    intVal = 0i64,
    boolVal = false,
}
";
        let once = format_source(src, &FormatOptions::default());
        assert_eq!(once, expected);
        assert_eq!(format_source(&once, &FormatOptions::default()), once);
    }

    #[test]
    fn wraps_long_call_arguments_at_configured_max_cols() {
        let src = "\
foo :: fn() {
    out.pushQuad(rect, f32x4.new(0.0, 0.0, 1.0, 1.0), col, curT, curClip, .solidWhite)
}
";
        let opts80 = FormatOptions {
            indent: 4,
            max_width: 80,
            use_tabs: false,
        };
        let wrapped = format_source(src, &opts80);
        let expected = "\
foo :: fn() {
    out.pushQuad(
        rect,
        f32x4.new(0.0, 0.0, 1.0, 1.0),
        col,
        curT,
        curClip,
        .solidWhite,
    )
}
";
        assert_eq!(wrapped, expected);
        assert_eq!(format_source(&wrapped, &opts80), wrapped);

        let mut cfg = FormatOptions::default();
        cfg.apply_toml("max_cols = 80\nindent = 2\nuse_tabs = true\n");
        assert_eq!(cfg, FormatOptions { indent: 2, max_width: 80, use_tabs: true });

        let mut ec = FormatOptions::default();
        ec.apply_editorconfig("[*.dk]\nmax_line_length = 88\nindent_size = 2\n");
        assert_eq!(ec, FormatOptions { indent: 2, max_width: 88, use_tabs: false });
    }

    #[test]
    fn preserves_use_modifiers_slice_types_member_keywords_and_comment_blank_lines() {
        let src = "//! Module doc.\n\nuse.export .int\nuse.syntax .syntax\nuse .ops\n\n// section\n\nMaskType :: fn(T: type) -> bool = builtin.mask.is(T)\nxs :: fn(a: []T, b: [4]i32, c: []$U) -> []T = a\n! :: fn.op.prefix(a: bool) -> bool {\n    return #ir(%t = true) {\n        %r = arith.xori %a, %t : i1\n        scf.yield %r : i1\n    }\n}\nToken :: struct.opaque\nOption :: enum($T: type) { none, some(T), `union` }\nIndex :: trait($mode: Access = .in) {\n    @unsafe(mode == .inout)\n    index :: fn(mode self, ...[Self.Rank] i: usize) -> mode Self.Elem = item.index(...i)\n}\nisSome :: fn(self) -> bool = match self { .some(_) => true, .none => return@ret .none }\nrun :: fn() {\n    n := 0usize + 45u8 + 1.0f32\n    s := c\"hello\"\n    flags := parse(Flags, .{\n        name = \"fmt\",\n    }) ?? { |err| return report(err) }\n}\n";
        let once = format_source(src, &FormatOptions::default());
        assert_eq!(once, src);
    }

    #[test]
    fn indents_multiline_expr_bodies_and_keeps_contextual_keyword_indexing_tight() {
        let src = "\
SignalTreeValid :: fn($Nodes: usize, $Word: type) -> bool =
Nodes.isPowerOfTwo()
&& AtomicInt(Word)
&& !Word.Info.flags.signed
&& treeLevels(Nodes) <= Word.Info.bits.to(usize)

fill :: fn(n: usize) -> [4]usize {
    out: [4]usize = [0, 0, 0, 0]
    out[0] = n
    return out
}

takeOut :: fn(buf: out []u8) {
    _ = buf
}
";
        let expected = "\
SignalTreeValid :: fn($Nodes: usize, $Word: type) -> bool =
    Nodes.isPowerOfTwo()
        && AtomicInt(Word)
        && !Word.Info.flags.signed
        && treeLevels(Nodes) <= Word.Info.bits.to(usize)

fill :: fn(n: usize) -> [4]usize {
    out: [4]usize = [0, 0, 0, 0]
    out[0] = n
    return out
}

takeOut :: fn(buf: out []u8) {
    _ = buf
}
";
        let once = format_source(src, &FormatOptions::default());
        assert_eq!(once, expected);
        assert_eq!(format_source(&once, &FormatOptions::default()), once);
    }

    #[test]
    fn stdlib_formatting_is_idempotent() {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src/stdlib/std");
        fn walk(dir: &std::path::Path, out: &mut Vec<std::path::PathBuf>) {
            for entry in std::fs::read_dir(dir).unwrap().flatten() {
                let p = entry.path();
                if p.is_dir() {
                    walk(&p, out);
                } else if p.extension().and_then(|e| e.to_str()) == Some("dk") {
                    out.push(p);
                }
            }
        }
        let mut files = Vec::new();
        walk(&root, &mut files);
        files.sort();
        assert!(!files.is_empty());
        let opts = FormatOptions::default();
        for f in files {
            let src = std::fs::read_to_string(&f).unwrap();
            let once = format_source(&src, &opts);
            let twice = format_source(&once, &opts);
            assert_eq!(
                once,
                twice,
                "formatter is not idempotent on {}:\n{}",
                f.display(),
                unified_diff(&f.display().to_string(), &once, &twice)
            );
        }
    }
}
