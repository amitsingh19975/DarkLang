//! LSP hover and context-aware completion for `asm.block` and its inline assembly body.
//!
//! Uses the real ISA tables in `dark-lang-isa` (`IsaArch`) and the SPIR-V grammar table so
//! completions cover every registered architecture's mnemonics, operand signatures, registers,
//! prefixes, shifts, and virtual register bindings.

use dark_lang_adt::map::FastSet;

use crate::parser::{
    cst::asm::AsmArchs,
    ir::{
        dialect::lsp::{DialectLsp, LspCompletionItem, LspCompletionKind, LspContext},
        ids::OpId,
    },
};

use super::{AsmDialect, arch::IsaArch, spirv, verify::SPECIAL_CLOBBERS};

const MAX_ASM_COMPLETIONS: usize = 64;

const ASM_DIRECTIVES: &[(&str, &str)] = &[
    (".align", "align location counter"),
    (".p2align", "align to power-of-two byte boundary"),
    (".balign", "align to byte boundary"),
    (".byte", "emit 8-bit integer value(s)"),
    (".short", "emit 16-bit integer value(s)"),
    (".word", "emit 16/32-bit word value(s)"),
    (".long", "emit 32-bit integer value(s)"),
    (".quad", "emit 64-bit integer value(s)"),
    (".ascii", "emit string bytes without NUL terminator"),
    (".asciz", "emit NUL-terminated string bytes"),
    (".zero", "emit zero-filled bytes"),
    (".space", "reserve bytes"),
    (".inst", "emit raw encoded instruction word(s)"),
    (".reg", "declare PTX virtual register(s)"),
    (".section", "switch active assembler section"),
    (".globl", "mark symbol globally visible"),
    (".local", "mark symbol local"),
];

impl DialectLsp for AsmDialect {
    fn hover_op(&self, lsp: &LspContext<'_>, op: OpId, op_name: &str) -> Option<String> {
        match op_name {
            "asm.block" => {
                let mut lines =
                    vec!["Inline assembly block with explicit register interface.".to_owned()];
                if let Some(arch) = lsp.op_attr_str(op, "arch") {
                    lines.push(format!("Architecture: `{arch}`"));
                }
                if lsp.has_op_attr(op, "volatile") {
                    lines.push(
                        "Marked `volatile` (prevents elimination or reordering).".to_owned(),
                    );
                }
                Some(lines.join("\n\n"))
            }
            "asm.inst" => hover_asm_inst(lsp, op),
            _ => None,
        }
    }

    fn completions(
        &self,
        lsp: &LspContext<'_>,
        offset: usize,
        line_prefix: &str,
        token: &str,
        out: &mut Vec<LspCompletionItem>,
    ) {
        let Some(ctx) = enclosing_asm_block(lsp.source, offset) else {
            return;
        };

        match ctx {
            AsmCursor::Header { arch } => {
                complete_header(lsp, arch.as_deref(), token, out);
            }
            AsmCursor::HeaderClause { arch, clause } => {
                complete_header_clause(lsp, arch.as_deref(), clause, line_prefix, token, out);
            }
            AsmCursor::Attributes => {
                // Let the core attribute dictionary completer handle `attributes { ... }`.
            }
            AsmCursor::Body { arch, virtual_regs } => {
                complete_body(lsp, arch.as_deref(), &virtual_regs, line_prefix, token, out);
            }
        }
    }
}

fn hover_asm_inst(lsp: &LspContext<'_>, op: OpId) -> Option<String> {
    let mnemonic = lsp.op_attr_str(op, "mnemonic")?;
    let parent_block = lsp.module.op(op).parent;
    let parent_region = if parent_block.is_valid() {
        lsp.module.block(parent_block).parent
    } else {
        return None;
    };
    let asm_block = if parent_region.is_valid() {
        lsp.module.region(parent_region).parent
    } else {
        return None;
    };
    let arch_name = if asm_block.is_valid() {
        lsp.op_attr_str(asm_block, "arch")
    } else {
        None
    };

    let mut lines = Vec::new();
    match arch_name {
        Some(arch) => lines.push(format!("**`{mnemonic}`** (`{arch}` instruction)")),
        None => lines.push(format!("**`{mnemonic}`** (assembly instruction)")),
    }

    if let Some(arch) = arch_name {
        if arch == "spirv" {
            if let Some(class) = spirv::try_opcode_class(mnemonic) {
                lines.push(format!("SPIR-V class: `{class}`"));
            }
        } else if let Some(arch_obj) = lsp.ctx.extension::<AsmArchs>().try_get_or_preload(arch)
            && let Some(isa_arch) = arch_obj.isa_arch()
        {
            let forms = isa_arch.isa().describe_forms(mnemonic, 6);
            if !forms.is_empty() {
                lines.push(format!("```asm\n{}\n```", forms.join("\n")));
            }
        }
    }
    Some(lines.join("\n\n"))
}

#[derive(Debug, PartialEq, Eq)]
enum HeaderClauseKind {
    Ins,
    Outs,
    Clobbers,
}

#[derive(Debug)]
enum AsmCursor {
    Header {
        arch: Option<String>,
    },
    HeaderClause {
        arch: Option<String>,
        clause: HeaderClauseKind,
    },
    Attributes,
    Body {
        arch: Option<String>,
        virtual_regs: Vec<String>,
    },
}

/// Scans from the nearest enclosing `asm.block` before `offset` to determine whether the cursor
/// is inside the header, a header clause (`ins`/`outs`/`clobbers`), `attributes { ... }`, or
/// the assembly `{ ... }` body, along with the selected architecture and declared virtual regs.
fn enclosing_asm_block(source: &str, offset: usize) -> Option<AsmCursor> {
    let prefix = &source[..offset.min(source.len())];
    let bytes = prefix.as_bytes();

    // Find the last whole-word occurrence of `asm.block` before `offset`.
    let mut search_end = prefix.len();
    let header_start = loop {
        let pos = prefix[..search_end].rfind("asm.block")?;
        let before_ok = pos == 0 || !is_ident_char(bytes[pos - 1]);
        let after_idx = pos + "asm.block".len();
        let after_ok = after_idx == bytes.len() || !is_ident_char(bytes[after_idx]);
        if before_ok && after_ok {
            break pos;
        }
        search_end = pos;
    };

    let mut i = header_start + "asm.block".len();
    i = skip_ws_and_comments(bytes, i);

    // Optional architecture identifier right after `asm.block`.
    let arch = if i < bytes.len() && is_ident_start(bytes[i]) {
        let start = i;
        while i < bytes.len() && is_ident_char(bytes[i]) {
            i += 1;
        }
        let word = &prefix[start..i];
        // If the cursor is still typing this word or it is a clause keyword, treat as arch only
        // when it is not a clause keyword and is followed by whitespace/delimiter.
        if i == bytes.len()
            || matches!(
                word,
                "ins" | "outs" | "clobbers" | "volatile" | "pure" | "readonly" | "attributes"
            )
        {
            return Some(AsmCursor::Header { arch: None });
        }
        Some(word.to_owned())
    } else {
        None
    };

    let mut virtual_regs = Vec::new();
    let mut active_clause: Option<HeaderClauseKind> = None;
    let mut paren_depth: u32 = 0;
    let mut attr_brace_depth: u32 = 0;
    let mut in_body = false;
    let mut body_depth: u32 = 0;
    let mut pending_attr_dict = false;

    while i < bytes.len() {
        let b = bytes[i];
        // Skip `// ...` line comments.
        if b == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'/' {
            i += 2;
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        // Skip `"..."` string literals.
        if b == b'"' {
            i += 1;
            while i < bytes.len() {
                if bytes[i] == b'\\' && i + 1 < bytes.len() {
                    i += 2;
                } else if bytes[i] == b'"' {
                    i += 1;
                    break;
                } else {
                    i += 1;
                }
            }
            continue;
        }

        if in_body {
            match b {
                b'{' => body_depth += 1,
                b'}' => {
                    body_depth -= 1;
                    if body_depth == 0 {
                        // This `asm.block` already closed before `offset`.
                        return None;
                    }
                }
                _ => {}
            }
            i += 1;
            continue;
        }

        if attr_brace_depth > 0 {
            match b {
                b'{' => attr_brace_depth += 1,
                b'}' => attr_brace_depth -= 1,
                _ => {}
            }
            i += 1;
            continue;
        }

        if paren_depth > 0 {
            match b {
                b'(' => paren_depth += 1,
                b')' => {
                    paren_depth -= 1;
                    if paren_depth == 0 {
                        active_clause = None;
                    }
                }
                b'$' => {
                    let start = i;
                    i += 1;
                    while i < bytes.len() && is_ident_char(bytes[i]) {
                        i += 1;
                    }
                    if i > start + 1 {
                        let reg = &prefix[start..i];
                        if !virtual_regs.iter().any(|r| r == reg) {
                            virtual_regs.push(reg.to_owned());
                        }
                    }
                    continue;
                }
                _ => {}
            }
            i += 1;
            continue;
        }

        if is_ident_start(b) {
            let start = i;
            while i < bytes.len() && is_ident_char(bytes[i]) {
                i += 1;
            }
            match &prefix[start..i] {
                "ins" => active_clause = Some(HeaderClauseKind::Ins),
                "outs" => active_clause = Some(HeaderClauseKind::Outs),
                "clobbers" => active_clause = Some(HeaderClauseKind::Clobbers),
                "attributes" => pending_attr_dict = true,
                _ => {}
            }
            continue;
        }

        match b {
            b'#' if i + 1 < bytes.len() && bytes[i + 1] == b'{' => {
                attr_brace_depth = 1;
                i += 2;
                continue;
            }
            b'(' => {
                paren_depth = 1;
            }
            b'{' => {
                if pending_attr_dict {
                    pending_attr_dict = false;
                    attr_brace_depth = 1;
                } else {
                    in_body = true;
                    body_depth = 1;
                }
            }
            b'}' => {
                // Hit an enclosing block's closer before opening any asm body.
                return None;
            }
            _ => {}
        }
        i += 1;
    }

    if in_body {
        Some(AsmCursor::Body { arch, virtual_regs })
    } else if attr_brace_depth > 0 {
        Some(AsmCursor::Attributes)
    } else if paren_depth > 0
        && let Some(clause) = active_clause
    {
        Some(AsmCursor::HeaderClause { arch, clause })
    } else {
        Some(AsmCursor::Header { arch })
    }
}

fn skip_ws_and_comments(bytes: &[u8], mut i: usize) -> usize {
    while i < bytes.len() {
        if bytes[i].is_ascii_whitespace() {
            i += 1;
        } else if bytes[i] == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'/' {
            i += 2;
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
        } else {
            break;
        }
    }
    i
}

fn is_ident_start(b: u8) -> bool {
    b.is_ascii_alphabetic() || b == b'_'
}

fn is_ident_char(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

fn complete_header(
    lsp: &LspContext<'_>,
    arch: Option<&str>,
    token: &str,
    out: &mut Vec<LspCompletionItem>,
) {
    if arch.is_none() {
        for name in lsp.ctx.extension::<AsmArchs>().names() {
            if token.is_empty() || name.starts_with(token) {
                out.push(
                    LspCompletionItem::new(name, LspCompletionKind::EnumMember)
                        .with_detail("registered assembly architecture"),
                );
            }
        }
    }
    for &(kw, snippet, desc) in &[
        ("ins", "ins(${1:reg} = %${2:val})", "input register bindings"),
        (
            "outs",
            "outs(${1:reg} : ${2:i64})",
            "output register bindings",
        ),
        (
            "clobbers",
            "clobbers(${1:memory})",
            "additional clobbered registers",
        ),
        (
            "volatile",
            "volatile",
            "prevent dead-code elimination or reordering",
        ),
        ("pure", "pure", "mark asm block side-effect free"),
        ("readonly", "readonly", "mark asm block read-only"),
        ("attributes", "attributes {${1}}", "extra op attributes"),
    ] {
        if token.is_empty() || kw.starts_with(token) {
            out.push(
                LspCompletionItem::new(kw, LspCompletionKind::Keyword)
                    .with_detail(desc)
                    .with_snippet(snippet),
            );
        }
    }
}

fn complete_header_clause(
    lsp: &LspContext<'_>,
    arch: Option<&str>,
    clause: HeaderClauseKind,
    line_prefix: &str,
    token: &str,
    out: &mut Vec<LspCompletionItem>,
) {
    // Let `%` SSA completion or `: type` completion take over in value/type positions.
    if token.starts_with('%') {
        return;
    }
    let before = line_prefix[..line_prefix.len().saturating_sub(token.len())].trim_end();
    if before.ends_with(':') || before.ends_with('=') {
        return;
    }

    let archs = lsp.ctx.extension::<AsmArchs>();
    let isa_arch = arch.and_then(|a| archs.try_get_or_preload(a));
    let isa = isa_arch.as_deref().and_then(|a| a.isa_arch());

    match clause {
        HeaderClauseKind::Ins | HeaderClauseKind::Outs => {
            if let Some(isa) = isa {
                let mut seen: FastSet<String> = FastSet::default();
                let lower = token.to_ascii_lowercase();
                for class in isa.class_words() {
                    if (lower.is_empty() || class.to_ascii_lowercase().starts_with(&lower))
                        && seen.insert(class.to_owned())
                    {
                        out.push(
                            LspCompletionItem::new(class, LspCompletionKind::Type)
                                .with_detail("virtual register class"),
                        );
                    }
                }
                complete_arch_registers(isa, arch.unwrap_or(""), token, out);
            }
        }
        HeaderClauseKind::Clobbers => {
            let lower = token.to_ascii_lowercase();
            for &special in SPECIAL_CLOBBERS {
                if lower.is_empty() || special.starts_with(&lower) {
                    out.push(
                        LspCompletionItem::new(special, LspCompletionKind::Keyword)
                            .with_detail("special clobber"),
                    );
                }
            }
            if let Some(isa) = isa {
                complete_arch_registers(isa, arch.unwrap_or(""), token, out);
            }
        }
    }
}

fn complete_body(
    lsp: &LspContext<'_>,
    arch: Option<&str>,
    virtual_regs: &[String],
    line_prefix: &str,
    token: &str,
    out: &mut Vec<LspCompletionItem>,
) {
    let arch_name = arch.unwrap_or("");
    let archs = lsp.ctx.extension::<AsmArchs>();
    let arch_obj = if arch_name.is_empty() {
        None
    } else {
        archs.try_get_or_preload(arch_name)
    };
    let isa_arch = arch_obj.as_deref().and_then(|a| a.isa_arch());

    // Isolate the current instruction text on this line (after `{`, `;`, optional `label:`,
    // optional SPIR-V `%r = `, and optional arch prefixes like `lock ` / `rep `).
    let stmt = current_asm_stmt(line_prefix, token, isa_arch);

    // 1. Assembler directives when starting with `.` in mnemonic position.
    if stmt.is_empty() && token.starts_with('.') {
        let lower = token.to_ascii_lowercase();
        for &(dir, desc) in ASM_DIRECTIVES {
            if dir.starts_with(&lower) {
                out.push(
                    LspCompletionItem::new(dir, LspCompletionKind::Keyword).with_detail(desc),
                );
            }
        }
        return;
    }

    // 2. Virtual register completion when typing `$...`.
    if token.starts_with('$') {
        for vreg in virtual_regs {
            if vreg.starts_with(token) {
                out.push(
                    LspCompletionItem::new(vreg.clone(), LspCompletionKind::Register)
                        .with_detail("virtual register binding"),
                );
            }
        }
        return;
    }

    // 3. Mnemonic position vs operand position.
    if stmt.is_empty() {
        if arch_name == "spirv" {
            complete_spirv_opcodes(token, out);
        } else if let Some(isa) = isa_arch {
            complete_arch_mnemonics(isa, arch_name, token, out);
        }
    } else {
        // Operand position: virtual regs, physical regs, shifts, symbolic immediates.
        if token.is_empty() {
            for vreg in virtual_regs {
                out.push(
                    LspCompletionItem::new(vreg.clone(), LspCompletionKind::Register)
                        .with_detail("virtual register binding"),
                );
            }
        }
        if let Some(isa) = isa_arch {
            complete_arch_registers(isa, arch_name, token, out);
            complete_arch_operand_keywords(isa, token, out);
        }
    }
}

/// Returns the part of the current assembly instruction *before* `token` (empty when `token` is
/// in mnemonic position).
fn current_asm_stmt<'a>(line_prefix: &'a str, token: &str, isa: Option<&IsaArch>) -> &'a str {
    let before_tok = &line_prefix[..line_prefix.len().saturating_sub(token.len())];
    // Split after the last `{` or `;` on this line.
    let mut s = match before_tok.rfind(['{', ';']) {
        Some(idx) => &before_tok[idx + 1..],
        None => before_tok,
    }
    .trim_start();

    // Strip a leading label `name:` on the same line (e.g. `loop: add ...`).
    if let Some(colon) = s.find(':') {
        let label = s[..colon].trim();
        if !label.is_empty() && !label.contains(char::is_whitespace) {
            s = s[colon + 1..].trim_start();
        }
    }

    // Strip a leading SPIR-V result binding `%r = `.
    if s.starts_with('%')
        && let Some(eq) = s.find('=')
    {
        let lhs = s[..eq].trim();
        if !lhs.contains(char::is_whitespace) {
            s = s[eq + 1..].trim_start();
        }
    }

    // Strip leading architecture instruction prefixes (`lock `, `rep `, ...).
    if let Some(isa) = isa {
        let prefixes = isa.prefix_words();
        if !prefixes.is_empty() {
            loop {
                let first_end = s.find(char::is_whitespace).unwrap_or(s.len());
                let word = &s[..first_end];
                if !word.is_empty()
                    && first_end < s.len()
                    && prefixes.iter().any(|p| p.eq_ignore_ascii_case(word))
                {
                    s = s[first_end..].trim_start();
                } else {
                    break;
                }
            }
        }
    }

    s.trim()
}

fn complete_arch_mnemonics(
    isa_arch: &IsaArch,
    arch_name: &str,
    token: &str,
    out: &mut Vec<LspCompletionItem>,
) {
    let lower = token.to_ascii_lowercase();

    for &prefix in isa_arch.prefix_words() {
        if lower.is_empty() || prefix.starts_with(&lower) {
            out.push(
                LspCompletionItem::new(prefix, LspCompletionKind::Keyword)
                    .with_detail(format!("{arch_name} instruction prefix")),
            );
        }
    }

    let isa = isa_arch.isa();
    for mnemonic in isa_arch.matching_mnemonics(token, MAX_ASM_COMPLETIONS) {
        let forms = isa.describe_forms(mnemonic, 4);
        let detail = forms
            .first()
            .cloned()
            .unwrap_or_else(|| format!("{arch_name} instruction"));
        let mut item = LspCompletionItem::new(mnemonic, LspCompletionKind::Op).with_detail(detail);
        if forms.len() > 1 {
            item = item.with_doc(format!("```asm\n{}\n```", forms.join("\n")));
        }
        out.push(item);
    }
}

fn complete_spirv_opcodes(token: &str, out: &mut Vec<LspCompletionItem>) {
    for (name, class) in spirv::try_matching_opcodes(token, MAX_ASM_COMPLETIONS) {
        out.push(
            LspCompletionItem::new(name, LspCompletionKind::Op)
                .with_detail(format!("SPIR-V {class}")),
        );
    }
}

fn complete_arch_registers(
    isa_arch: &IsaArch,
    arch_name: &str,
    token: &str,
    out: &mut Vec<LspCompletionItem>,
) {
    for reg in isa_arch.matching_registers(token, MAX_ASM_COMPLETIONS) {
        out.push(
            LspCompletionItem::new(reg, LspCompletionKind::Register)
                .with_detail(format!("{arch_name} register")),
        );
    }
}

fn complete_arch_operand_keywords(
    isa_arch: &IsaArch,
    token: &str,
    out: &mut Vec<LspCompletionItem>,
) {
    if token.is_empty() {
        return;
    }
    for shift in isa_arch.matching_shifts(token, 16) {
        out.push(
            LspCompletionItem::new(shift, LspCompletionKind::EnumMember).with_detail("shift/extend"),
        );
    }
    for sym in isa_arch.matching_symbols(token, 16) {
        out.push(
            LspCompletionItem::new(sym, LspCompletionKind::EnumMember)
                .with_detail("symbolic immediate"),
        );
    }
}
