//! `textDocument/semanticTokens/full` highlighting driven by DIL's lexer, lossless CST, IR
//! semantic index, and `DialectLsp` hooks.
//!
//! Uses standard LSP token types and modifiers so modern colorschemes (TokyoNight, Catppuccin,
//! Kanagawa, Gruvbox, RosePine, etc.) highlight `.dil` with the same visual hierarchy as Rust.

use dark_lang_common::{index::Index, lexer::token_buffer::TokenIndex};
use dark_lang_diagnostics::span::Span;
use dark_lang_dil::{
    lexer::tokens::IrTokenKind,
    parser::{
        cst::{Cst, CstChild, NodeId, node::NodeKind},
        ir::{flags::OpFlags, value::ValueDef},
    },
};
use lsp_types::{
    SemanticToken, SemanticTokenModifier, SemanticTokenType, SemanticTokens, SemanticTokensLegend,
};

use crate::{
    analysis::Analysis,
    index::{SymbolKindTag, token_byte_span},
};

pub const TOKEN_TYPES: &[SemanticTokenType] = &[
    SemanticTokenType::COMMENT,      // 0
    SemanticTokenType::KEYWORD,      // 1 (control-flow/decl ops, visibility, structural keywords)
    SemanticTokenType::NAMESPACE,    // 2 (dialect prefix)
    SemanticTokenType::FUNCTION,     // 3 (op name / @func symbol)
    SemanticTokenType::VARIABLE,     // 4 (%ssa local value / @global)
    SemanticTokenType::TYPE,         // 5 (types / !type / @type.def)
    SemanticTokenType::new("label"), // 6 (^block header & branch target)
    SemanticTokenType::DECORATOR,    // 7 (#attr / alias)
    SemanticTokenType::NUMBER,       // 8
    SemanticTokenType::STRING,       // 9
    SemanticTokenType::OPERATOR,     // 10
    SemanticTokenType::MACRO,        // 11 (asm mnemonic/directive, dense/sparse)
    SemanticTokenType::PARAMETER,    // 12 (func/block params, asm registers)
    SemanticTokenType::PROPERTY,     // 13 (attribute dictionary keys)
    SemanticTokenType::ENUM_MEMBER,  // 14 (comparison predicates, reduction/atomic kinds)
];

pub const TOKEN_MODIFIERS: &[SemanticTokenModifier] = &[
    SemanticTokenModifier::DECLARATION,     // bit 0
    SemanticTokenModifier::READONLY,        // bit 1
    SemanticTokenModifier::STATIC,          // bit 2
    SemanticTokenModifier::DEFAULT_LIBRARY, // bit 3
];

const TT_COMMENT: u32 = 0;
const TT_KEYWORD: u32 = 1;
const TT_NAMESPACE: u32 = 2;
const TT_FUNCTION: u32 = 3;
const TT_VARIABLE: u32 = 4;
const TT_TYPE: u32 = 5;
const TT_LABEL: u32 = 6;
const TT_DECORATOR: u32 = 7;
const TT_NUMBER: u32 = 8;
const TT_STRING: u32 = 9;
const TT_OPERATOR: u32 = 10;
const TT_MACRO: u32 = 11;
const TT_PARAMETER: u32 = 12;
const TT_PROPERTY: u32 = 13;
const TT_ENUM_MEMBER: u32 = 14;

const MOD_DECLARATION: u32 = 1 << 0;
const MOD_READONLY: u32 = 1 << 1;
const MOD_STATIC: u32 = 1 << 2;
const MOD_DEFAULT_LIBRARY: u32 = 1 << 3;

pub fn legend() -> SemanticTokensLegend {
    SemanticTokensLegend {
        token_types: TOKEN_TYPES.to_vec(),
        token_modifiers: TOKEN_MODIFIERS.to_vec(),
    }
}

#[derive(Clone, Copy)]
struct RawToken {
    start: usize,
    end: usize,
    ty: u32,
    mods: u32,
    /// Higher priority wins when two spans start at the same byte offset (e.g. semantic index
    /// overrides generic CST fallback).
    priority: u8,
}

pub fn handle(analysis: &Analysis) -> SemanticTokens {
    let mut raw: Vec<RawToken> = Vec::with_capacity(analysis.buf.token_infos.len() + 64);

    // 1. Comments from the lexer buffer.
    for &cspan in &analysis.buf.comments {
        if !cspan.is_empty() {
            raw.push(RawToken {
                start: cspan.start(),
                end: cspan.end(),
                ty: TT_COMMENT,
                mods: 0,
                priority: 10,
            });
        }
    }

    // 2. Semantic highlights from the resolved IR index (higher priority than raw CST):
    //    - Function/block parameters (`%a`, `%i`, `%acc`) get `parameter` at defs AND all uses.
    //    - Local SSA defs get `variable` + `declaration`.
    //    - `@symbols` get distinct roles by kind (`function`, `type`, `variable+static`, `namespace`).
    //    - `^blocks` get `label` (+ `declaration` on headers).
    collect_semantic_index_tokens(analysis, &mut raw);

    // 3. Walk the CST to assign rich syntactic roles for ops, types, numbers, strings, attr keys,
    //    predicates, keywords, operators, and inline `asm.block` constructs.
    walk_cst(analysis, analysis.cst.root, None, &mut raw);

    // 4. Let dialects implementing `DialectLsp` contribute custom semantic highlights.
    {
        use dark_lang_dil::parser::ir::dialect::lsp::LspTokenKind;
        let lsp_ctx = analysis.lsp_context();
        let mut extra = Vec::new();
        for entry in &analysis.index.ops {
            let op_dialect = analysis.module.op(entry.op).dialect;
            if let Some(d) = analysis.module.resolve_dialect(&analysis.ctx, op_dialect) {
                if let Some(ext) = d.as_lsp() {
                    ext.semantic_tokens(&lsp_ctx, entry.op, &entry.name, &mut extra);
                }
            }
        }
        for tok in extra {
            if tok.span.is_empty() {
                continue;
            }
            let ty = match tok.kind {
                LspTokenKind::Comment => TT_COMMENT,
                LspTokenKind::Keyword => TT_KEYWORD,
                LspTokenKind::Namespace => TT_NAMESPACE,
                LspTokenKind::Function => TT_FUNCTION,
                LspTokenKind::Variable => TT_VARIABLE,
                LspTokenKind::Type => TT_TYPE,
                LspTokenKind::Label => TT_LABEL,
                LspTokenKind::Decorator => TT_DECORATOR,
                LspTokenKind::Number => TT_NUMBER,
                LspTokenKind::String => TT_STRING,
                LspTokenKind::Operator => TT_OPERATOR,
                LspTokenKind::Macro => TT_MACRO,
                LspTokenKind::Parameter => TT_PARAMETER,
            };
            raw.push(RawToken {
                start: tok.span.start(),
                end: tok.span.end(),
                ty,
                mods: 0,
                priority: 9,
            });
        }
    }

    // Sort by `(start asc, priority desc, len asc)` so higher-priority semantic entries win cleanly.
    raw.sort_by(|a, b| {
        a.start
            .cmp(&b.start)
            .then_with(|| b.priority.cmp(&a.priority))
            .then_with(|| a.end.cmp(&b.end))
    });

    let mut data: Vec<SemanticToken> = Vec::with_capacity(raw.len());
    let mut prev_line = 0u32;
    let mut prev_col = 0u32;
    let mut last_end = 0usize;

    for tok in raw {
        if tok.start < last_end || tok.end <= tok.start {
            continue;
        }
        last_end = tok.end;

        // Split multi-line tokens (e.g. multi-line strings) per line as required by LSP.
        let mut cur = tok.start;
        while cur < tok.end {
            let line_end = analysis.source[cur..tok.end]
                .find('\n')
                .map(|rel| cur + rel)
                .unwrap_or(tok.end);
            if line_end > cur {
                let start_pos = analysis.line_index.position(&analysis.source, cur);
                let end_pos = analysis.line_index.position(&analysis.source, line_end);
                let length = end_pos.character.saturating_sub(start_pos.character);
                if length > 0 {
                    let delta_line = start_pos.line - prev_line;
                    let delta_start = if delta_line == 0 {
                        start_pos.character - prev_col
                    } else {
                        start_pos.character
                    };
                    data.push(SemanticToken {
                        delta_line,
                        delta_start,
                        length,
                        token_type: tok.ty,
                        token_modifiers_bitset: tok.mods,
                    });
                    prev_line = start_pos.line;
                    prev_col = start_pos.character;
                }
            }
            cur = (line_end + 1).min(tok.end);
        }
    }

    SemanticTokens {
        result_id: None,
        data,
    }
}

fn collect_semantic_index_tokens(analysis: &Analysis, out: &mut Vec<RawToken>) {
    // 1. SSA values: distinguish block/func parameters from local op results.
    for v in analysis.index.values.values() {
        let is_param = matches!(v.def, ValueDef::BlockArg { .. } | ValueDef::FuncParam { .. });
        let ty = if is_param { TT_PARAMETER } else { TT_VARIABLE };
        if let Some(span) = v.def_span {
            push(out, span, ty, MOD_DECLARATION, 8);
        }
        for &span in &v.use_spans {
            push(out, span, ty, 0, 8);
        }
    }

    // 2. Basic blocks: headers (`declaration`) and branch targets (`^head`, `^step`, `^exit`).
    for b in analysis.index.blocks.values() {
        if let Some(span) = b.header_span {
            push(out, span, TT_LABEL, MOD_DECLARATION, 8);
        }
        for &span in &b.use_spans {
            push(out, span, TT_LABEL, 0, 8);
        }
    }

    // 3. Symbols: classify by what they define (`@fn`, `@Type`, `@global`, `@mod`).
    for sym in analysis.index.symbols.values() {
        let (ty, base_mods) = match sym.kind {
            SymbolKindTag::Function => (TT_FUNCTION, 0),
            SymbolKindTag::TypeDef => (TT_TYPE, 0),
            SymbolKindTag::Global => (TT_VARIABLE, MOD_STATIC | MOD_READONLY),
            SymbolKindTag::Module => (TT_NAMESPACE, 0),
            SymbolKindTag::Other => (TT_FUNCTION, 0),
        };
        if let Some(span) = sym.def_span {
            push(out, span, ty, base_mods | MOD_DECLARATION, 8);
        }
        for &span in &sym.use_spans {
            push(out, span, ty, base_mods, 8);
        }
    }

    // 4. Aliases (`#attr` and `!type`).
    for alias in analysis.index.aliases.values() {
        let ty = match alias.kind {
            crate::index::AliasKind::Attr => TT_DECORATOR,
            crate::index::AliasKind::Type => TT_TYPE,
        };
        push(out, alias.def_span, ty, MOD_DECLARATION, 8);
        for &span in &alias.use_spans {
            push(out, span, ty, 0, 8);
        }
    }
}

fn walk_cst(
    analysis: &Analysis,
    node_id: NodeId,
    parent_role: Option<(u32, u32)>,
    out: &mut Vec<RawToken>,
) {
    let cst: &Cst = &analysis.cst;
    let node = cst.node(node_id);

    // Op name tokens:
    // - Control-flow & declaration ops (`func.func`, `func.return`, `cf.br`, `cf.cond_br`,
    //   `scf.for`, `type.def`, `module`, `target.if`, `llvm.mlir.global`) highlight as `keyword`
    //   so structural control flow pops just like Rust's `fn` / `return` / `for` / `if`.
    // - Computation/memory/call ops highlight dialect prefix as `namespace` and op name as `function`.
    if let Some(op_info) = cst.op_info(node_id) {
        let start = op_info.name.start_index().value();
        let end = op_info.name.end_index().value();
        if start >= 0 && end >= start {
            let full_name = analysis
                .ctx
                .value_store()
                .string_literals()
                .get(op_info.kind.name());
            let is_kw_op = is_keyword_op(analysis, full_name);

            let mut dot_pos: Option<i32> = None;
            for i in start..=end {
                if analysis.buf.try_get_kind(TokenIndex::new(i)) == Some(IrTokenKind::Dot) {
                    dot_pos = Some(i);
                    break;
                }
            }
            for i in start..=end {
                let ti = TokenIndex::new(i);
                let Some(span) = token_byte_span(&analysis.buf, ti) else {
                    continue;
                };
                let is_dot = analysis.buf.try_get_kind(ti) == Some(IrTokenKind::Dot);
                let (ty, mods) = if is_dot {
                    (TT_OPERATOR, 0)
                } else if is_kw_op {
                    (TT_KEYWORD, 0)
                } else {
                    match dot_pos {
                        Some(d) if i < d => (TT_NAMESPACE, 0),
                        _ => (TT_FUNCTION, 0),
                    }
                };
                push(out, span, ty, mods, 7);
            }
        }
    }

    let role = match node.kind {
        NodeKind::ValueDef => Some((TT_VARIABLE, MOD_DECLARATION)),
        NodeKind::ValueUse => Some((TT_VARIABLE, 0)),
        NodeKind::SymboldRef => Some((TT_FUNCTION, 0)),
        NodeKind::SymbolType => Some((TT_TYPE, 0)),
        NodeKind::BlockLabel => Some((TT_LABEL, MOD_DECLARATION)),
        NodeKind::BlockRef => Some((TT_LABEL, 0)),
        NodeKind::Type | NodeKind::TypeRef => Some((TT_TYPE, 0)),
        NodeKind::BuiltinType | NodeKind::ShapeDims => Some((TT_TYPE, MOD_DEFAULT_LIBRARY)),
        NodeKind::AttrKey => Some((TT_PROPERTY, 0)),
        NodeKind::AttrRef => Some((TT_DECORATOR, 0)),
        NodeKind::AttrAlias | NodeKind::TypeAlias => None,
        NodeKind::Visibility => Some((TT_KEYWORD, 0)),
        NodeKind::RegName => Some((TT_PARAMETER, 0)),
        NodeKind::AsmDirective | NodeKind::AsmPrefix => Some((TT_MACRO, 0)),
        NodeKind::AsmLabel => Some((TT_LABEL, 0)),
        NodeKind::AsmSymImm => Some((TT_ENUM_MEMBER, 0)),
        _ => parent_role,
    };

    let is_asm_inst = node.kind == NodeKind::AsmInst;

    for child in cst.children_of(node_id) {
        match child {
            CstChild::Node(child_id) => {
                let child_role = if is_asm_inst && cst.node(child_id).kind == NodeKind::Name {
                    Some((TT_MACRO, 0))
                } else {
                    role
                };
                walk_cst(analysis, child_id, child_role, out);
            }
            CstChild::Token(tok) => {
                let Some(span) = token_byte_span(&analysis.buf, tok) else {
                    continue;
                };
                let Some(kind) = analysis.buf.try_get_kind(tok) else {
                    continue;
                };
                let text = analysis.buf.get_token_text(tok);
                if let Some((ty, mods)) = classify_token(kind, role, &text) {
                    push(out, span, ty, mods, 5);
                }
            }
        }
    }
}

fn is_keyword_op(analysis: &Analysis, name: &str) -> bool {
    if matches!(
        name,
        "module"
            | "builtin.module"
            | "func.func"
            | "func.return"
            | "cf.br"
            | "cf.cond_br"
            | "cf.switch"
            | "cf.assert"
            | "cf.panic"
            | "scf.for"
            | "scf.while"
            | "scf.condition"
            | "scf.yield"
            | "scf.execute_region"
            | "scf.index_switch"
            | "scf.parallel"
            | "scf.forall"
            | "scf.reduce"
            | "scf.reduce.return"
            | "scf.forall.in_parallel"
            | "affine.for"
            | "affine.parallel"
            | "affine.if"
            | "affine.yield"
            | "type.def"
            | "type.trait"
            | "type.if"
            | "type.yield"
            | "target.if"
            | "target.yield"
            | "gpu.launch"
            | "gpu.terminator"
            | "llvm.mlir.global"
            | "llvm.unreachable"
            | "memref.global"
            | "tensor.yield"
            | "linalg.yield"
            | "asm.block"
    ) {
        return true;
    }
    // Any dialect terminator/symbol-table op also reads best as a keyword.
    let reg = analysis.ctx.registry.read();
    if let Some(dialect_name) = name.split('.').next() {
        if let Some(d) = reg.by_name(dialect_name) {
            let flags = d.op_flags(name);
            return flags.intersects(OpFlags::TERMINATOR | OpFlags::SYMBOL_TABLE);
        }
    }
    false
}

fn classify_token(
    kind: IrTokenKind,
    role: Option<(u32, u32)>,
    text: &str,
) -> Option<(u32, u32)> {
    match kind {
        IrTokenKind::IntLiteral | IrTokenKind::FloatLiteral => {
            if let Some((TT_VARIABLE | TT_PARAMETER | TT_LABEL, _)) = role {
                role
            } else {
                Some((TT_NUMBER, 0))
            }
        }
        IrTokenKind::StringLiteral
        | IrTokenKind::CharLiteral
        | IrTokenKind::FormatBegin
        | IrTokenKind::FormatText
        | IrTokenKind::FormatEnd => {
            if let Some((TT_FUNCTION, m)) = role {
                Some((TT_FUNCTION, m))
            } else {
                Some((TT_STRING, 0))
            }
        }
        IrTokenKind::TrueBoolLiteral | IrTokenKind::FalseBoolLiteral => {
            Some((TT_ENUM_MEMBER, MOD_READONLY))
        }
        IrTokenKind::Hash => Some((TT_DECORATOR, 0)),
        IrTokenKind::Bang => Some((TT_TYPE, 0)),
        IrTokenKind::At => Some((TT_FUNCTION, 0)),
        IrTokenKind::Percentage => Some(role.unwrap_or((TT_VARIABLE, 0))),
        IrTokenKind::Caret => Some(role.unwrap_or((TT_LABEL, 0))),
        IrTokenKind::Arrow
        | IrTokenKind::FatArrow
        | IrTokenKind::Eq
        | IrTokenKind::Plus
        | IrTokenKind::Minus
        | IrTokenKind::Star
        | IrTokenKind::Divide => Some((TT_OPERATOR, 0)),
        IrTokenKind::Identifier => {
            if let Some((r, m)) = role {
                // Inside `AttrKey`, keep property; inside `Type`, keep type; etc.
                return Some((r, m));
            }
            if is_macro_word(text) {
                Some((TT_MACRO, 0))
            } else if is_ir_keyword(text) {
                Some((TT_KEYWORD, 0))
            } else if is_enum_predicate_word(text) {
                Some((TT_ENUM_MEMBER, 0))
            } else if is_builtin_type_word(text) {
                Some((TT_TYPE, MOD_DEFAULT_LIBRARY))
            } else {
                None
            }
        }
        _ => None,
    }
}

fn is_macro_word(s: &str) -> bool {
    matches!(s, "dense" | "sparse" | "dense_resource" | "loc" | "opaque" | "distinct")
}

fn is_ir_keyword(s: &str) -> bool {
    matches!(
        s,
        "module"
            | "attributes"
            | "to"
            | "into"
            | "from"
            | "step"
            | "iter_args"
            | "shared_outs"
            | "init"
            | "in"
            | "out"
            | "ins"
            | "outs"
            | "clobbers"
            | "volatile"
            | "exact"
            | "where"
            | "else"
            | "if"
            | "then"
            | "do"
            | "case"
            | "default"
            | "yield"
            | "private"
            | "public"
            | "nested"
            | "constant"
            | "internal"
            | "external"
            | "label"
            | "blocks"
            | "threads"
            | "buffers"
            | "stream"
            | "low"
            | "high"
            | "dim"
            | "unit"
            | "unknown"
            | "callsite"
            | "fused"
            | "at"
    )
}

fn is_enum_predicate_word(s: &str) -> bool {
    matches!(
        s,
        // `arith.cmpi` / `index.cmp`
        "eq" | "ne" | "slt" | "sle" | "sgt" | "sge" | "ult" | "ule" | "ugt" | "uge"
        // `arith.cmpf`
        | "oeq" | "ogt" | "oge" | "olt" | "ole" | "one" | "ord"
        | "ueq" | "une" | "uno"
        // `vector.reduction` / `memref.atomic_rmw` / `prefetch`
        | "add" | "mul" | "minui" | "minsi" | "maxui" | "maxsi" | "and" | "or" | "xor"
        | "minnumf" | "maxnumf" | "minimumf" | "maximumf"
        | "addf" | "addi" | "assign" | "maxs" | "maxu" | "mins" | "minu" | "mulf" | "muli"
        | "ori" | "andi" | "read" | "write" | "data" | "instr"
    )
}

fn is_builtin_type_word(s: &str) -> bool {
    matches!(
        s,
        "index"
            | "f16"
            | "bf16"
            | "f32"
            | "f64"
            | "f80"
            | "f128"
            | "tensor"
            | "memref"
            | "vector"
            | "complex"
            | "tuple"
            | "struct"
            | "union"
            | "array"
            | "ptr"
            | "none"
    ) || ((s.starts_with('i') && s.len() > 1 && s[1..].bytes().all(|b| b.is_ascii_digit()))
        || ((s.starts_with("si") || s.starts_with("ui"))
            && s.len() > 2
            && s[2..].bytes().all(|b| b.is_ascii_digit())))
}

fn push(out: &mut Vec<RawToken>, span: Span, ty: u32, mods: u32, priority: u8) {
    if !span.is_empty() {
        out.push(RawToken {
            start: span.start(),
            end: span.end(),
            ty,
            mods,
            priority,
        });
    }
}
