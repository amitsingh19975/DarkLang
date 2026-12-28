//! Context-aware completion (`textDocument/completion`) driven by DIL's live dialect registry,
//! `DialectLsp` hooks, `OpSpec` metadata, SSA/block/symbol/alias tables, and workspace index.

use std::sync::{Arc, OnceLock};

use dark_lang_adt::{map::FastSet, radix_trie::RadixTrie};
use dark_lang_dil::parser::{
    declarative::OpSpec,
    ir::dialect::lsp::{LspCompletionItem, LspCompletionKind},
};
use lsp_types::{
    CompletionItem, CompletionItemKind, CompletionList, CompletionResponse, CompletionTextEdit,
    Documentation, InsertTextFormat, MarkupContent, MarkupKind, Position, Range, TextEdit,
};

use crate::{
    analysis::{Analysis, shared_context},
    handlers::hover::{describe_constraint, format_op_spec},
    index::{AliasKind, SymbolKindTag},
    workspace::WorkspaceIndex,
};

struct OpTrieEntry {
    full_name: &'static str,
    dialect_name: &'static str,
    spec: Option<&'static OpSpec>,
}

struct DialectTrieEntry {
    name: &'static str,
    op_count: usize,
}

struct AttrKeyTrieEntry {
    key: &'static str,
    snippet: Option<&'static str>,
    detail: &'static str,
    priority: u8,
}

/// Process-wide SIMD `RadixTrie` indices built once for static/registered completion tables.
struct CompletionTries {
    ops: RadixTrie<OpTrieEntry>,
    dialects: RadixTrie<DialectTrieEntry>,
    dialect_types: RadixTrie<(&'static str, &'static str)>,
    attr_keys: RadixTrie<AttrKeyTrieEntry>,
    mlir_dialect_attrs: RadixTrie<(&'static str, &'static str, &'static str)>,
    scalar_types: RadixTrie<(&'static str, &'static str)>,
}

fn completion_tries() -> &'static CompletionTries {
    static TRIES: OnceLock<CompletionTries> = OnceLock::new();
    TRIES.get_or_init(|| {
        let ctx = shared_context();
        let reg = ctx.registry.read();

        let mut ops = RadixTrie::new();
        let mut dialects = RadixTrie::new();
        let mut dialect_types = RadixTrie::new();

        for dialect in reg.dialects() {
            let dname = dialect.name();
            let valid = dialect.valid_ops();
            dialects.insert_str(
                dname,
                DialectTrieEntry {
                    name: dname,
                    op_count: valid.len(),
                },
            );
            for &full_name in valid {
                ops.insert_str(
                    full_name,
                    OpTrieEntry {
                        full_name,
                        dialect_name: dname,
                        spec: dialect.op_spec(full_name),
                    },
                );
            }
            for &ty_name in dialect.builtin_types() {
                let full = format!("{dname}.{ty_name}");
                dialect_types.insert_str(&full, (dname, ty_name));
            }
        }

        let mut attr_keys = RadixTrie::new();
        let mut seen_keys: FastSet<&'static str> = FastSet::default();
        for &key in dark_lang_dil::parser::ir::keys::Keys::NAMES {
            if seen_keys.insert(key) {
                attr_keys.insert_str(
                    key,
                    AttrKeyTrieEntry {
                        key,
                        snippet: None,
                        detail: known_attr_doc(key),
                        priority: 1,
                    },
                );
            }
        }
        for &(key, snippet, detail) in MLIR_LLVM_PASSTHROUGH_ATTRS {
            if seen_keys.insert(key) {
                attr_keys.insert_str(
                    key,
                    AttrKeyTrieEntry {
                        key,
                        snippet,
                        detail,
                        priority: 2,
                    },
                );
            }
        }

        let mut mlir_dialect_attrs = RadixTrie::new();
        for &(name, snippet, desc) in MLIR_DIALECT_ATTRS {
            mlir_dialect_attrs.insert_str(name, (name, snippet, desc));
        }

        let mut scalar_types = RadixTrie::new();
        for &(name, doc) in BUILTIN_SCALAR_TYPES {
            scalar_types.insert_str(&name.to_ascii_lowercase(), (name, doc));
        }
        for kind in dark_lang_dil::parser::ir::types::FloatKind::ALL {
            let name = kind.name();
            scalar_types.insert_str(&name.to_ascii_lowercase(), (name, float_kind_doc(kind)));
        }

        CompletionTries {
            ops,
            dialects,
            dialect_types,
            attr_keys,
            mlir_dialect_attrs,
            scalar_types,
        }
    })
}

const BUILTIN_SCALAR_TYPES: &[(&str, &str)] = &[
    ("i1", "1-bit signless integer (boolean)"),
    ("i8", "8-bit signless integer"),
    ("i16", "16-bit signless integer"),
    ("i32", "32-bit signless integer"),
    ("i64", "64-bit signless integer"),
    ("i128", "128-bit signless integer"),
    ("si8", "8-bit signed integer"),
    ("si16", "16-bit signed integer"),
    ("si32", "32-bit signed integer"),
    ("si64", "64-bit signed integer"),
    ("ui8", "8-bit unsigned integer"),
    ("ui16", "16-bit unsigned integer"),
    ("ui32", "32-bit unsigned integer"),
    ("ui64", "64-bit unsigned integer"),
    ("mxi8", "OCP MXINT8 8-bit fixed-point integer (6 fractional bits)"),
    ("index", "target pointer-sized index integer"),
    ("token", "synchronization/ordering token type"),
    ("none", "unit/none type"),
    ("tensor", "tensor<shape x elem>"),
    ("memref", "memref<shape x elem>"),
    ("vector", "vector<shape x elem>"),
    ("array", "array<len x elem>"),
    ("complex", "complex<elem>"),
    ("tuple", "tuple<t0, t1, ...>"),
    ("struct", "struct<field: ty, ...>"),
    ("opaque", "opaque<\"dialect\", \"text\">"),
];

fn float_kind_doc(kind: dark_lang_dil::parser::ir::types::FloatKind) -> &'static str {
    use dark_lang_dil::parser::ir::types::FloatKind;
    match kind {
        FloatKind::F16 => "IEEE 754 16-bit half-precision float",
        FloatKind::BF16 => "bfloat16 16-bit floating-point type",
        FloatKind::F32 => "IEEE 754 32-bit single-precision float",
        FloatKind::F64 => "IEEE 754 64-bit double-precision float",
        FloatKind::F80 => "x86 80-bit extended-precision float",
        FloatKind::F128 => "IEEE 754 128-bit quadruple-precision float",
        FloatKind::PpcF128 => "PowerPC 128-bit double-double float",
        FloatKind::TF32 => "NVIDIA TensorFloat-32 (19-bit: 8 exp, 10 mantissa)",
        FloatKind::F8E3M4 => "8-bit float (3 exp, 4 mantissa, IEEE)",
        FloatKind::F8E4M3 => "8-bit float (4 exp, 3 mantissa, IEEE)",
        FloatKind::F8E4M3FN => "OCP FP8 E4M3FN (finite + NaN, no Inf)",
        FloatKind::F8E4M3FNUZ => "FP8 E4M3FNUZ (finite, no Inf, no -0)",
        FloatKind::F8E4M3B11FNUZ => "FP8 E4M3B11FNUZ (bias 11, no Inf, no -0)",
        FloatKind::F8E5M2 => "OCP FP8 E5M2 (5 exp, 2 mantissa, IEEE)",
        FloatKind::F8E5M2FNUZ => "FP8 E5M2FNUZ (finite, no Inf, no -0)",
        FloatKind::F8E8M0FNU => "OCP MX FP8 E8M0FNU unsigned scale exponent",
        FloatKind::F8E5M3FNU => "unsigned 8-bit float (5 exp, 3 mantissa)",
        FloatKind::F6E2M3FN => "OCP MX FP6 E2M3FN (6-bit finite float)",
        FloatKind::F6E3M2FN => "OCP MX FP6 E3M2FN (6-bit finite float)",
        FloatKind::F4E2M1FN => "OCP MX FP4 E2M1FN (4-bit finite float)",
    }
}

pub fn handle(
    analysis: &Analysis,
    workspace: &WorkspaceIndex,
    pos: Position,
) -> Option<CompletionResponse> {
    handle_with_options(analysis, workspace, pos, true)
}

pub fn handle_with_options(
    analysis: &Analysis,
    workspace: &WorkspaceIndex,
    pos: Position,
    snippet_support: bool,
) -> Option<CompletionResponse> {
    let offset = analysis.line_index.offset(&analysis.source, pos);
    let prefix = line_prefix(&analysis.source, offset);
    let token = current_token(prefix);
    let token_start = offset.saturating_sub(token.len());
    let token_range = analysis.line_index.range(
        &analysis.source,
        dark_lang_diagnostics::span::Span::new(token_start, offset),
    );

    let mut items = Vec::new();

    // 1. Let dialects implementing `DialectLsp` contribute context-specific completions first
    //    (e.g., `arith.cmpi` predicates, `asm.block` architectures/clauses, `index.` ops).
    collect_dialect_lsp_completions(
        analysis,
        offset,
        prefix,
        token,
        token_range,
        snippet_support,
        &mut items,
    );

    // 2. Core DIL sigil / syntactic context completions.
    if token.starts_with('%') {
        complete_values(analysis, &token[1..], token_range, &mut items);
    } else if token.starts_with('^') {
        complete_blocks(analysis, &token[1..], token_range, &mut items);
    } else if token.starts_with('@') {
        complete_symbols(analysis, workspace, &token[1..], token_range, &mut items);
    } else if token.starts_with('#') {
        complete_attr_hash(analysis, &token[1..], token_range, snippet_support, &mut items);
    } else if token.starts_with('!') {
        complete_type_bang(analysis, &token[1..], token_range, &mut items);
    } else if let Some(attr_ctx) = attr_dict_context(prefix, token) {
        match attr_ctx {
            AttrDictContext::Value { key, filter } => {
                complete_known_attr_values(key, filter, token_range, &mut items);
            }
            AttrDictContext::Key => {
                complete_known_and_mlir_attr_keys(
                    prefix,
                    token,
                    token_range,
                    snippet_support,
                    &mut items,
                );
            }
        }
    } else if let Some((dialect_prefix, op_filter)) = token.split_once('.') {
        if !dialect_prefix.is_empty() {
            complete_dialect_ops(
                analysis,
                dialect_prefix,
                op_filter,
                token_range,
                snippet_support,
                &mut items,
            );
        }
    } else if items.is_empty() && is_type_context(prefix, token) {
        complete_types(analysis, token, token_range, &mut items);
    } else if items.is_empty() {
        complete_dialects_and_keywords(analysis, token, token_range, snippet_support, &mut items);
    }

    if items.is_empty() {
        None
    } else {
        Some(CompletionResponse::List(CompletionList {
            is_incomplete: true,
            items,
        }))
    }
}

fn collect_dialect_lsp_completions(
    analysis: &Analysis,
    offset: usize,
    line_prefix: &str,
    token: &str,
    token_range: Range,
    snippet_support: bool,
    out: &mut Vec<CompletionItem>,
) {
    let lsp_ctx = analysis.lsp_context();
    let mut extra = Vec::new();
    let reg = analysis.ctx.registry.read();
    for dialect in reg.dialects() {
        if let Some(ext) = dialect.as_lsp() {
            ext.completions(&lsp_ctx, offset, line_prefix, token, &mut extra);
        }
    }
    for (idx, item) in extra.into_iter().enumerate() {
        out.push(convert_dialect_item(idx, item, token_range, snippet_support));
    }
}

fn convert_dialect_item(
    idx: usize,
    item: LspCompletionItem,
    token_range: Range,
    snippet_support: bool,
) -> CompletionItem {
    let kind = match item.kind {
        LspCompletionKind::Op => CompletionItemKind::FUNCTION,
        LspCompletionKind::Keyword => CompletionItemKind::KEYWORD,
        LspCompletionKind::Type => CompletionItemKind::TYPE_PARAMETER,
        LspCompletionKind::Attribute => CompletionItemKind::CONSTANT,
        LspCompletionKind::Register => CompletionItemKind::VARIABLE,
        LspCompletionKind::EnumMember => CompletionItemKind::ENUM_MEMBER,
        LspCompletionKind::Snippet => CompletionItemKind::SNIPPET,
    };
    let use_snippet = item.is_snippet && snippet_support;
    let new_text = if !use_snippet && item.is_snippet {
        item.label.clone()
    } else {
        match item.kind {
            LspCompletionKind::Op => {
                if let Some(insert) = item.insert_text {
                    if insert.contains('.') {
                        insert
                    } else if let Some((dialect, _)) = item.label.split_once('.') {
                        format!("{dialect}.{insert}")
                    } else {
                        insert
                    }
                } else {
                    item.label.clone()
                }
            }
            _ => item.insert_text.unwrap_or_else(|| item.label.clone()),
        }
    };
    CompletionItem {
        filter_text: Some(item.label.clone()),
        sort_text: Some(format!("{idx:04}")),
        label: item.label,
        kind: Some(kind),
        detail: item.detail,
        documentation: item.documentation.map(|value| {
            Documentation::MarkupContent(MarkupContent {
                kind: MarkupKind::Markdown,
                value,
            })
        }),
        text_edit: Some(CompletionTextEdit::Edit(TextEdit {
            range: token_range,
            new_text,
        })),
        insert_text_format: Some(if use_snippet {
            InsertTextFormat::SNIPPET
        } else {
            InsertTextFormat::PLAIN_TEXT
        }),
        ..Default::default()
    }
}

fn line_prefix(source: &str, offset: usize) -> &str {
    let end = offset.min(source.len());
    let start = source[..end].rfind('\n').map(|i| i + 1).unwrap_or(0);
    &source[start..end]
}

fn current_token(prefix: &str) -> &str {
    let bytes = prefix.as_bytes();
    let mut start = bytes.len();
    while start > 0 {
        let b = bytes[start - 1];
        if b.is_ascii_alphanumeric()
            || matches!(
                b,
                b'_' | b'.' | b':' | b'%' | b'^' | b'@' | b'#' | b'!' | b'$' | b'-'
            )
        {
            start -= 1;
            if matches!(b, b'%' | b'^' | b'@' | b'#' | b'!' | b'$') {
                break;
            }
        } else {
            break;
        }
    }
    &prefix[start..]
}

fn is_type_context(prefix: &str, token: &str) -> bool {
    let before = prefix[..prefix.len() - token.len()].trim_end();
    before.ends_with(':') || before.ends_with("->") || before.ends_with(" to")
}

enum AttrDictContext<'a> {
    Key,
    Value { key: &'a str, filter: &'a str },
}

/// Detects whether the cursor sits inside an attribute dictionary `{ ... }` on the current line
/// (distinguishing it from a region body `{` such as `func.func @f() {`).
fn attr_dict_context<'a>(prefix: &'a str, token: &'a str) -> Option<AttrDictContext<'a>> {
    let brace = prefix.rfind('{')?;
    let inside = &prefix[brace + 1..];
    if inside.contains('}') {
        return None;
    }

    // Heuristic to exclude region-opening `{` on block headers (`func.func ... {`, `scf.for ... {`,
    // `module ... {`, `else {`, `do {`, `default {`) unless explicitly preceded by `attributes` or `#`
    // or inside parameter parens `(...)`.
    let pre = prefix[..brace].trim_end();
    let in_parens = pre
        .rfind('(')
        .is_some_and(|lp| pre.rfind(')').is_none_or(|rp| rp < lp));
    let is_explicit_attr = pre.ends_with("attributes")
        || pre.ends_with('#')
        || pre.ends_with('=')
        || pre.ends_with('[')
        || pre.ends_with(',')
        || in_parens
        || pre.contains("target.if")
        || pre.contains("else if");
    let looks_like_region = !is_explicit_attr
        && (pre.contains("func.func")
            || pre.contains("module")
            || pre.contains("scf.")
            || pre.contains("affine.for")
            || pre.contains("affine.if")
            || pre.contains("affine.parallel")
            || pre.contains("gpu.launch")
            || pre.contains("asm.block")
            || pre.ends_with("else")
            || pre.ends_with("do")
            || pre.ends_with("default"));
    if looks_like_region {
        return None;
    }

    // Examine the current entry after the last `,` inside `{ ... }`.
    let entry = inside.rsplit(',').next().unwrap_or(inside);
    if let Some((lhs, rhs)) = entry.split_once('=') {
        let key = lhs.trim().trim_matches('"');
        if !key.is_empty() {
            let rhs_trim = rhs.trim_start();
            let filter = rhs_trim
                .strip_prefix('"')
                .map(|s| s.rsplit(',').next().unwrap_or(s).trim_start())
                .unwrap_or(token);
            return Some(AttrDictContext::Value { key, filter });
        }
    }
    Some(AttrDictContext::Key)
}

fn complete_known_attr_values(
    key: &str,
    filter: &str,
    token_range: Range,
    out: &mut Vec<CompletionItem>,
) {
    let values: &[(&str, &str)] = match key {
        "fastmath" => &[
            ("fast", "enable all fast-math flags"),
            ("reassoc", "allow algebraic reassociation"),
            ("nnan", "assume no NaN inputs/results"),
            ("ninf", "assume no +/-Inf inputs/results"),
            ("nsz", "ignore sign of zero"),
            ("arcp", "allow reciprocal multiplication instead of division"),
            ("contract", "allow floating-point contraction (e.g. FMA)"),
            ("afn", "allow approximate math functions"),
            ("none", "strict IEEE 754 semantics"),
        ],
        "overflowFlags" => &[
            ("nsw", "no signed wrap (#arith.overflow<nsw>)"),
            ("nuw", "no unsigned wrap (#arith.overflow<nuw>)"),
            ("nsw,nuw", "no signed or unsigned wrap (#arith.overflow<nsw, nuw>)"),
            ("none", "wrapping two's-complement arithmetic"),
        ],
        "ordering" | "success_ordering" | "failure_ordering" => &[
            ("not_atomic", "non-atomic access (0)"),
            ("unordered", "unordered atomic (1)"),
            ("monotonic", "relaxed / monotonic atomic (2)"),
            ("acquire", "acquire load ordering (4)"),
            ("release", "release store ordering (5)"),
            ("acq_rel", "acquire-release RMW ordering (6)"),
            ("seq_cst", "sequentially consistent ordering (7)"),
        ],
        "memory" => &[
            ("none", "reads/writes no memory (LLVM memory(none))"),
            ("read", "reads memory only (LLVM memory(read))"),
        ],
        "sym_visibility" => &[
            ("public", "visible outside this module"),
            ("private", "private to this module"),
            ("nested", "visible to nested symbol tables"),
        ],
        "dim" => &[
            ("x", "X axis"),
            ("y", "Y axis"),
            ("z", "Z axis"),
        ],
        "op" => &[
            ("add", "addition reduction"),
            ("mul", "multiplication reduction"),
            ("min", "minimum reduction"),
            ("max", "maximum reduction"),
            ("and", "bitwise AND reduction"),
            ("or", "bitwise OR reduction"),
            ("xor", "bitwise XOR reduction"),
        ],
        "mode" => &[
            ("xor", "butterfly XOR shuffle"),
            ("idx", "indexed lane shuffle"),
            ("up", "shift lane index up"),
            ("down", "shift lane index down"),
        ],
        _ => return,
    };

    for &(val, desc) in values {
        if !filter.is_empty() && !val.starts_with(filter) {
            continue;
        }
        out.push(CompletionItem {
            label: val.to_owned(),
            kind: Some(CompletionItemKind::ENUM_MEMBER),
            detail: Some(desc.to_owned()),
            filter_text: Some(val.to_owned()),
            text_edit: Some(CompletionTextEdit::Edit(TextEdit {
                range: token_range,
                new_text: val.to_owned(),
            })),
            insert_text_format: Some(InsertTextFormat::PLAIN_TEXT),
            ..Default::default()
        });
    }
}

const MLIR_DIALECT_ATTRS: &[(&str, &str, &str)] = &[
    ("arith.fastmath", "#arith.fastmath<${1|fast,reassoc,nnan,ninf,nsz,arcp,contract,afn,none|}>", "MLIR arith fast-math flags attribute"),
    ("arith.overflow", "#arith.overflow<${1|nsw,nuw,nsw, nuw,none|}>", "MLIR arith integer overflow flags attribute"),
    ("llvm.linkage", "#llvm.linkage<${1|external,internal,private,linkonce,weak,common,appending,extern_weak,linkonce_odr,weak_odr,available_externally|}>", "MLIR LLVM symbol linkage attribute"),
    ("llvm.visibility", "#llvm.visibility<${1|default,hidden,protected|}>", "MLIR LLVM symbol visibility attribute"),
    ("llvm.cconv", "#llvm.cconv<${1|ccc,fastcc,coldcc,webkit_jscc,anyregcc,preserve_mostcc,preserve_allcc,swiftcc,tailcc|}>", "MLIR LLVM calling convention attribute"),
    ("llvm.unnamed_addr", "#llvm.unnamed_addr<${1|none,local_unnamed_addr,unnamed_addr|}>", "MLIR LLVM address significance attribute"),
    ("llvm.fastmath", "#llvm.fastmath<${1|fast,reassoc,nnan,ninf,nsz,arcp,contract,afn,none|}>", "MLIR LLVM fast-math flags attribute"),
    ("llvm.overflow", "#llvm.overflow<${1|none,nsw,nuw|}>", "MLIR LLVM integer overflow flags attribute"),
    ("llvm.tailcallkind", "#llvm.tailcallkind<${1|none,tail,musttail,notail|}>", "MLIR LLVM tail-call kind attribute"),
    ("llvm.framePointerKind", "#llvm.framePointerKind<${1|none,non-leaf,all,reserved|}>", "MLIR LLVM frame-pointer preservation kind"),
    ("llvm.uwtableKind", "#llvm.uwtableKind<${1|none,sync,async|}>", "MLIR LLVM unwind table kind"),
    ("llvm.memory_effects", "#llvm.memory_effects<other = ${1|none,read,write,readwrite|}, argMem = ${2|none,read,write,readwrite|}, inaccessibleMem = ${3|none,read,write,readwrite|}>", "MLIR LLVM function memory effects"),
    ("affine.map", "#affine.map<(${1:d0}) -> (${2:d0})>", "MLIR affine map attribute"),
    ("affine.set", "#affine.set<(${1:d0}) : (${2:d0 >= 0})>", "MLIR integer affine set attribute"),
    ("linalg.elementwise_kind", "#linalg.elementwise_kind<${1|add,sub,mul,div,exp,log,abs,negf,maximumf,minimumf|}>", "MLIR linalg elementwise op kind"),
    ("vector.kind", "#vector.kind<${1|add,mul,minui,minsi,maxui,maxsi,and,or,xor,minnumf,maxnumf,minimumf,maximumf|}>", "MLIR vector combining kind"),
    ("vector.iterator_type", "#vector.iterator_type<${1|parallel,reduction|}>", "MLIR vector contract iterator type"),
    ("gpu.address_space", "#gpu.address_space<${1|global,workgroup,private|}>", "MLIR GPU memory address space"),
];

/// MLIR & LLVM pass-through attributes without a separate DIL-specific alias.
const MLIR_LLVM_PASSTHROUGH_ATTRS: &[(&str, Option<&str>, &str)] = &[
    // Function & parameter LLVM/MLIR attributes
    ("llvm.emit_c_interface", None, "MLIR: emit C-ABI wrapper function"),
    ("llvm.noalias", None, "LLVM param attr: pointer does not alias other params"),
    ("llvm.nocapture", None, "LLVM param attr: callee does not capture pointer"),
    ("llvm.readonly", None, "LLVM param/fn attr: does not write through pointer"),
    ("llvm.writeonly", None, "LLVM param attr: only writes through pointer"),
    ("llvm.readnone", None, "LLVM param/fn attr: does not access memory"),
    ("llvm.nonnull", None, "LLVM param/result attr: pointer is never null"),
    ("llvm.noundef", None, "LLVM param/result attr: value is never undef/poison"),
    ("llvm.align", Some("llvm.align = ${1:8} : i64"), "LLVM param attr: pointer alignment in bytes"),
    ("llvm.byval", Some("llvm.byval = ${1:i64}"), "LLVM param attr: pass aggregate by value"),
    ("llvm.sret", Some("llvm.sret = ${1:i64}"), "LLVM param attr: hidden struct-return pointer"),
    ("llvm.dereferenceable", Some("llvm.dereferenceable = ${1:8} : i64"), "LLVM param attr: dereferenceable bytes"),
    ("llvm.signext", None, "LLVM param/result attr: sign-extend integer"),
    ("llvm.zeroext", None, "LLVM param/result attr: zero-extend integer"),
    ("llvm.inreg", None, "LLVM param/result attr: pass in register"),
    ("llvm.frame_pointer", Some("llvm.frame_pointer = #llvm.framePointerKind<${1|all,non-leaf,none|}>"), "LLVM fn attr: frame pointer mode"),
    ("llvm.target_cpu", Some("llvm.target_cpu = \"${1:generic}\""), "LLVM fn attr: target CPU name"),
    ("llvm.target_features", Some("llvm.target_features = \"${1:+neon}\""), "LLVM fn attr: target CPU feature list"),
    ("llvm.uwtable_kind", Some("llvm.uwtable_kind = #llvm.uwtableKind<${1|async,sync,none|}>"), "LLVM fn attr: unwind table mode"),
    // LLVM memory / metadata / op attributes
    ("llvm.tbaa", Some("llvm.tbaa = [${1:#tbaa}]"), "LLVM memory op: type-based alias analysis tags"),
    ("llvm.access_groups", Some("llvm.access_groups = [${1:#group}]"), "LLVM memory op: parallel loop access groups"),
    ("llvm.alias_scopes", Some("llvm.alias_scopes = [${1:#scope}]"), "LLVM memory op: scoped noalias domains"),
    ("llvm.noalias_scopes", Some("llvm.noalias_scopes = [${1:#scope}]"), "LLVM memory op: non-aliasing domains"),
    ("llvm.loop_annotation", Some("llvm.loop_annotation = ${1:#loop}"), "LLVM branch: loop optimization metadata"),
    ("volatile_", None, "MLIR llvm op attr: volatile memory access (UnitAttr)"),
    ("invariant_group", None, "MLIR llvm load/store attr: invariant group metadata"),
    ("fastmathFlags", Some("fastmathFlags = #llvm.fastmath<${1|fast,reassoc,nnan,ninf,nsz,arcp,contract,afn,none|}>"), "MLIR llvm float op fast-math flags"),
    ("isVolatile", Some("isVolatile = ${1|false,true|}"), "MLIR llvm.intr.memcpy/memset/memmove volatility"),
    ("tailCallKind", Some("tailCallKind = #llvm.tailcallkind<${1|tail,musttail,notail,none|}>"), "MLIR llvm.call tail-call annotation"),
    ("cconv", Some("cconv = #llvm.cconv<${1|ccc,fastcc,coldcc,tailcc|}>"), "MLIR llvm.func/call calling convention"),
    ("linkage", Some("linkage = #llvm.linkage<${1|external,internal,private,linkonce_odr|}>"), "MLIR llvm.mlir.global/func linkage"),
    ("visibility_", Some("visibility_ = #llvm.visibility<${1|default,hidden,protected|}>"), "MLIR llvm symbol visibility"),
    ("dso_local", None, "MLIR llvm.mlir.global/func: symbol resolves within DSO"),
    ("unnamed_addr", Some("unnamed_addr = #llvm.unnamed_addr<${1|unnamed_addr,local_unnamed_addr,none|}>"), "MLIR llvm global address significance"),
    ("addr_space", Some("addr_space = ${1:0} : i32"), "MLIR llvm.mlir.global address space"),
    ("section", Some("section = \"${1:.rodata}\""), "MLIR llvm.mlir.global/func linker section"),
    ("comdat", Some("comdat = @${1:group}"), "MLIR llvm COMDAT group reference"),
    ("elem_type", Some("elem_type = ${1:i64}"), "MLIR llvm.getelementptr/alloca element type"),
    ("rawConstantIndices", Some("rawConstantIndices = array<i32: ${1:0}>"), "MLIR llvm.getelementptr constant index array"),
    ("position", Some("position = array<i64: ${1:0}>"), "MLIR llvm.extractvalue/insertvalue index path"),
    ("bin_op", Some("bin_op = ${1:1} : i64"), "MLIR llvm.atomicrmw binary operation enum"),
    ("success_ordering", Some("success_ordering = \"${1|seq_cst,acq_rel,acquire,release,monotonic|}\""), "MLIR llvm.cmpxchg success atomic ordering"),
    ("failure_ordering", Some("failure_ordering = \"${1|seq_cst,acquire,monotonic|}\""), "MLIR llvm.cmpxchg failure atomic ordering"),
    ("passthrough", Some("passthrough = [\"${1|noinline,alwaysinline,cold,nounwind,noreturn,optnone,optsize|}\"]"), "MLIR func/llvm.func raw LLVM attribute passthrough"),
    ("operandSegmentSizes", Some("operandSegmentSizes = array<i32: ${1:1, 0}>"), "MLIR variadic operand segment sizes"),
    ("resultSegmentSizes", Some("resultSegmentSizes = array<i32: ${1:1, 0}>"), "MLIR variadic result segment sizes"),
    ("vtable_trait", Some("vtable_trait = \"${1:Trait}\""), "DIL `dyn` vtable global trait family tag for devirtualization and compaction"),
    ("relocs", Some("relocs = [{offset = ${1:0} : i64, symbol = @${2:fn}, addend = 0 : i64}]"), "DIL `llvm.mlir.global` runtime pointer relocations"),
    ("cost", Some("cost = {alloc = ${1:0}, work = \"${2|const,logN,linear,nLogN,quad|}\", cycles = ${3:10}}"), "DIL `hl-egraph` cost model annotation on `func.func` (stripped before MLIR)"),
];

fn complete_attr_hash(
    analysis: &Analysis,
    filter: &str,
    token_range: Range,
    snippet_support: bool,
    out: &mut Vec<CompletionItem>,
) {
    complete_aliases(analysis, AliasKind::Attr, filter, token_range, out);

    for &(name, snippet, desc) in completion_tries()
        .mlir_dialect_attrs
        .prefix_search_str(filter, 64)
    {
        let label = format!("#{name}");
        let use_snippet = snippet_support;
        out.push(CompletionItem {
            filter_text: Some(label.clone()),
            text_edit: Some(CompletionTextEdit::Edit(TextEdit {
                range: token_range,
                new_text: if use_snippet {
                    snippet.to_owned()
                } else {
                    label.clone()
                },
            })),
            insert_text_format: Some(if use_snippet {
                InsertTextFormat::SNIPPET
            } else {
                InsertTextFormat::PLAIN_TEXT
            }),
            label,
            kind: Some(CompletionItemKind::CONSTANT),
            detail: Some(desc.to_owned()),
            ..Default::default()
        });
    }
}

fn complete_known_and_mlir_attr_keys(
    _prefix: &str,
    filter: &str,
    token_range: Range,
    snippet_support: bool,
    out: &mut Vec<CompletionItem>,
) {
    // Preserve priority for dialect-specific items already added by `DialectLsp`.
    let mut seen: FastSet<String> = FastSet::default();
    for item in out.iter_mut() {
        seen.insert(item.label.clone());
        item.sort_text = Some(format!("0_{}", item.label));
    }

    // Lookup canonical DIL known attributes + direct MLIR/LLVM pass-through attributes via SIMD RadixTrie.
    for entry in completion_tries().attr_keys.prefix_search_str(filter, 128) {
        if !seen.insert(entry.key.to_owned()) {
            continue;
        }
        let use_snippet = snippet_support && entry.snippet.is_some();
        out.push(CompletionItem {
            label: entry.key.to_owned(),
            kind: Some(CompletionItemKind::PROPERTY),
            detail: Some(entry.detail.to_owned()),
            filter_text: Some(entry.key.to_owned()),
            sort_text: Some(format!("{}_{}", entry.priority, entry.key)),
            text_edit: Some(CompletionTextEdit::Edit(TextEdit {
                range: token_range,
                new_text: match (use_snippet, entry.snippet) {
                    (true, Some(s)) => s.to_owned(),
                    _ => entry.key.to_owned(),
                },
            })),
            insert_text_format: Some(if use_snippet {
                InsertTextFormat::SNIPPET
            } else {
                InsertTextFormat::PLAIN_TEXT
            }),
            ..Default::default()
        });
    }
}

fn known_attr_doc(key: &str) -> &'static str {
    match key {
        "sym_name" => "symbol name attribute",
        "sym_visibility" => "symbol visibility (public, private, nested)",
        "function_type" => "function signature type",
        "arg_attrs" => "per-parameter attribute dictionaries",
        "res_attrs" => "per-result attribute dictionaries",
        "callee" => "symbol reference to called function",
        "generics" => "generic parameter declarations",
        "bindings" => "explicit generic type/value argument bindings on a generic call",
        "drops" => "what each type argument of a generic call is dropped with: a drop function, `\"explicit\"` (may not be dropped) or `unit` (nothing)",
        "fn" => "on an instance's `gen.drop`: the drop function it calls",
        "target_type" => "target type operand for `gen.sizeof` / `gen.alignof`",
        "unsigned" => "unsigned integer semantics for `gen.cast`, `gen.div`, `gen.rem`, `gen.shr`, and `gen.lt`/`le`/`gt`/`ge`",
        "value" => "constant literal value",
        "predicate" => "comparison predicate",
        "fastmath" => "float fast-math flags (maps to #arith.fastmath<...>)",
        "overflowFlags" => "integer overflow flags (maps to #arith.overflow<...>)",
        "elem" => "element type",
        "alignment" => "alignment in bytes (i64)",
        "volatile" => "volatile memory access (maps to MLIR llvm `volatile_`)",
        "nontemporal" => "non-temporal cache hint",
        "ordering" => "LLVM atomic memory ordering",
        "syncscope" => "LLVM atomic synchronization scope",
        "inbounds" => "in-bounds GEP pointer arithmetic",
        "noinline" => "forbid function inlining (LLVM passthrough)",
        "alwaysinline" => "force function inlining (LLVM passthrough)",
        "inlinehint" => "inline hint (raises threshold; LLVM passthrough `inlinehint`)",
        "inline" => "force DIL inlining / inline hint (LLVM passthrough `inlinehint`)",
        "tailcall" => "request DIL TCO and LLVM `tail call` sibling optimization",
        "musttail" => "require guaranteed LLVM `musttail call` and O(1)-stack TCO",
        "notail" => "disable DIL TCO and LLVM tail-call marking",
        "tail" => "eligible tail call marked by `tco` / `@tailcall`",
        "cold" => "cold function hint (LLVM passthrough)",
        "liftBegin" => "the leading asserts after this count as the function's `pre` (`verify-contracts`)",
        "liftEnd" => "the leading asserts that count as a `pre` end here",
        "contract_pre" => "the function that holds this one's `pre`, for verified callers",
        "contract_post" => "the function that holds this one's `post`, for verified callers",
        "contract_of" => "a contract of the named function, erased once `verify-contracts` has read it",
        "oldsRead" => "in a `post` function: memory read after this is as the call left it (`verify-contracts`)",
        "contract_measure" => "the function that computes this one's `decreases` or `increases`, for verified recursion",
        "loopChecks" => "marks the region holding what a loop's header checks",
        "measureDown" => "the side of this comparison that a loop says `decreases`",
        "measureUp" => "a loop says the first side of this comparison `increases`",
        "measureUpTo" => "a loop says the first side of this comparison `increases`, up to the second",
        "increases" => "this measure goes up, not down",
        "measureBounded" => "a counted loop, which ends without a measure",
        "owedBegin" => "the `pre` after this is a spliced callee's, to be proved (`verify-contracts`)",
        "owedEnd" => "the spliced callee's `pre` ends here",
        "liftUnchecked" => "this build leaves those asserts out, so the `post` checks stay",
        "debugCheck" => "a check only debug builds keep (`strip-checks`)",
        "safetyCheck" => "a check only builds with safety checks keep (`strip-checks`)",
        "contractCheck" => "a contract clause's check, which `contracts = .off` leaves out (`strip-checks`)",
        "nounwind" => "function never unwinds (LLVM passthrough)",
        "noreturn" => "function never returns (LLVM passthrough)",
        "pure" => "pure function (LLVM memory(none)/memory(read))",
        "readonly" => "read-only memory access (LLVM memory(read) / invariant load)",
        "memory" => "function memory effect (\"none\" or \"read\")",
        "runtime" => "host runtime function dispatched through entry cell",
        "passthrough" => "LLVM function passthrough attributes list",
        "invariant" => "invariant LLVM load (`!invariant.load`)",
        "target" => "compile-time target predicate dictionary",
        "arch" => "target architecture name",
        "vtable_trait" => "trait family tag on a constant vtable global (`dyn` devirtualization & compaction)",
        "relocs" => "static pointer relocations on an `llvm.mlir.global`",
        "cost" => "lexicographic `(alloc, work, cycles)` cost model for Stage 1 `hl-egraph` extraction (stripped before MLIR)",
        _ => "known DIL attribute",
    }
}

fn complete_values(
    analysis: &Analysis,
    filter: &str,
    token_range: Range,
    out: &mut Vec<CompletionItem>,
) {
    let mut seen: FastSet<&str> = FastSet::default();
    let mut entries: Vec<_> = analysis.index.values.values().collect();
    entries.sort_by(|a, b| a.name.cmp(&b.name));
    for v in entries {
        if !filter.is_empty() && !v.name.starts_with(filter) {
            continue;
        }
        if !seen.insert(v.name.as_str()) {
            continue;
        }
        let label = format!("%{}", v.name);
        out.push(CompletionItem {
            filter_text: Some(label.clone()),
            text_edit: Some(CompletionTextEdit::Edit(TextEdit {
                range: token_range,
                new_text: label.clone(),
            })),
            label,
            kind: Some(CompletionItemKind::VARIABLE),
            detail: Some(v.ty_text.clone()),
            ..Default::default()
        });
    }
}

fn complete_blocks(
    analysis: &Analysis,
    filter: &str,
    token_range: Range,
    out: &mut Vec<CompletionItem>,
) {
    let mut seen: FastSet<&str> = FastSet::default();
    let mut blocks: Vec<_> = analysis.index.blocks.values().collect();
    blocks.sort_by(|a, b| a.label.cmp(&b.label));
    for blk in blocks {
        if blk.header_span.is_none() {
            continue;
        }
        if !filter.is_empty() && !blk.label.starts_with(filter) {
            continue;
        }
        if !seen.insert(blk.label.as_str()) {
            continue;
        }
        let detail = if blk.args.is_empty() {
            "block".to_owned()
        } else {
            let args = blk
                .args
                .iter()
                .map(|(n, t)| format!("{n}: {t}"))
                .collect::<Vec<_>>()
                .join(", ");
            format!("({args})")
        };
        let label = format!("^{}", blk.label);
        out.push(CompletionItem {
            filter_text: Some(label.clone()),
            text_edit: Some(CompletionTextEdit::Edit(TextEdit {
                range: token_range,
                new_text: label.clone(),
            })),
            label,
            kind: Some(CompletionItemKind::CONSTANT),
            detail: Some(detail),
            ..Default::default()
        });
    }
}

fn complete_symbols(
    analysis: &Analysis,
    workspace: &WorkspaceIndex,
    filter: &str,
    token_range: Range,
    out: &mut Vec<CompletionItem>,
) {
    let mut seen: FastSet<String> = FastSet::default();

    let mut local: Vec<_> = analysis.index.symbols.values().collect();
    local.sort_by(|a, b| a.qualified.cmp(&b.qualified));
    for sym in local {
        for candidate in [&sym.name, &sym.qualified] {
            if !filter.is_empty() && !candidate.starts_with(filter) {
                continue;
            }
            if !seen.insert(candidate.clone()) {
                continue;
            }
            let label = format!("@{candidate}");
            out.push(CompletionItem {
                filter_text: Some(label.clone()),
                text_edit: Some(CompletionTextEdit::Edit(TextEdit {
                    range: token_range,
                    new_text: label.clone(),
                })),
                label,
                kind: Some(symbol_completion_kind(sym.kind)),
                detail: Some(sym.signature.clone()),
                ..Default::default()
            });
        }
    }

    for ws in workspace.all_symbols() {
        if !filter.is_empty() && !ws.name.starts_with(filter) && !ws.qualified.starts_with(filter) {
            continue;
        }
        let candidate = if ws.qualified.starts_with(filter) && ws.qualified.contains("::") {
            ws.qualified
        } else {
            ws.name
        };
        if !seen.insert(candidate.clone()) {
            continue;
        }
        let label = format!("@{candidate}");
        out.push(CompletionItem {
            filter_text: Some(label.clone()),
            text_edit: Some(CompletionTextEdit::Edit(TextEdit {
                range: token_range,
                new_text: label.clone(),
            })),
            label,
            kind: Some(symbol_completion_kind(ws.kind)),
            detail: Some(ws.signature),
            ..Default::default()
        });
    }
}

fn symbol_completion_kind(kind: SymbolKindTag) -> CompletionItemKind {
    match kind {
        SymbolKindTag::Module => CompletionItemKind::MODULE,
        SymbolKindTag::Function => CompletionItemKind::FUNCTION,
        SymbolKindTag::TypeDef => CompletionItemKind::STRUCT,
        SymbolKindTag::Global => CompletionItemKind::VARIABLE,
        SymbolKindTag::Other => CompletionItemKind::REFERENCE,
    }
}

fn complete_aliases(
    analysis: &Analysis,
    kind: AliasKind,
    filter: &str,
    token_range: Range,
    out: &mut Vec<CompletionItem>,
) {
    let mut aliases: Vec<_> = analysis
        .index
        .aliases
        .values()
        .filter(|a| a.kind == kind)
        .collect();
    aliases.sort_by(|a, b| a.name.cmp(&b.name));
    for a in aliases {
        if !filter.is_empty() && !a.name.starts_with(filter) {
            continue;
        }
        let label = format!("{}{}", kind.sigil(), a.name);
        out.push(CompletionItem {
            filter_text: Some(label.clone()),
            text_edit: Some(CompletionTextEdit::Edit(TextEdit {
                range: token_range,
                new_text: label.clone(),
            })),
            label,
            kind: Some(match kind {
                AliasKind::Attr => CompletionItemKind::CONSTANT,
                AliasKind::Type => CompletionItemKind::TYPE_PARAMETER,
            }),
            detail: Some(a.rhs_text.clone()),
            ..Default::default()
        });
    }
}

fn complete_type_bang(
    analysis: &Analysis,
    filter: &str,
    token_range: Range,
    out: &mut Vec<CompletionItem>,
) {
    complete_aliases(analysis, AliasKind::Type, filter, token_range, out);

    let lsp_ctx = analysis.lsp_context();
    let reg = analysis.ctx.registry.read();
    if Arc::ptr_eq(&analysis.ctx, &shared_context()) {
        for &(dname, ty_name) in completion_tries().dialect_types.prefix_search_str(filter, 128) {
            let doc = reg
                .by_name(dname)
                .and_then(|d| d.as_lsp().and_then(|ext| ext.hover_type(&lsp_ctx, ty_name)));
            let label = format!("!{dname}.{ty_name}");
            out.push(CompletionItem {
                filter_text: Some(label.clone()),
                text_edit: Some(CompletionTextEdit::Edit(TextEdit {
                    range: token_range,
                    new_text: label.clone(),
                })),
                label,
                kind: Some(CompletionItemKind::CLASS),
                detail: Some(format!("{dname} dialect type")),
                documentation: doc.map(|value| {
                    Documentation::MarkupContent(MarkupContent {
                        kind: MarkupKind::Markdown,
                        value,
                    })
                }),
                ..Default::default()
            });
        }
        return;
    }

    for dialect in reg.dialects() {
        let lsp_ext = dialect.as_lsp();
        for &ty_name in dialect.builtin_types() {
            let full = format!("{}.{ty_name}", dialect.name());
            if !filter.is_empty() && !full.starts_with(filter) {
                continue;
            }
            let doc = lsp_ext.and_then(|ext| ext.hover_type(&lsp_ctx, ty_name));
            let label = format!("!{full}");
            out.push(CompletionItem {
                filter_text: Some(label.clone()),
                text_edit: Some(CompletionTextEdit::Edit(TextEdit {
                    range: token_range,
                    new_text: label.clone(),
                })),
                label,
                kind: Some(CompletionItemKind::CLASS),
                detail: Some(format!("{} dialect type", dialect.name())),
                documentation: doc.map(|value| {
                    Documentation::MarkupContent(MarkupContent {
                        kind: MarkupKind::Markdown,
                        value,
                    })
                }),
                ..Default::default()
            });
        }
    }
}

fn complete_types(
    analysis: &Analysis,
    filter: &str,
    token_range: Range,
    out: &mut Vec<CompletionItem>,
) {
    let lower = filter.to_ascii_lowercase();
    for &(name, doc) in completion_tries().scalar_types.prefix_search_str(&lower, 64) {
        out.push(CompletionItem {
            label: name.to_owned(),
            kind: Some(CompletionItemKind::TYPE_PARAMETER),
            detail: Some(doc.to_owned()),
            filter_text: Some(name.to_owned()),
            text_edit: Some(CompletionTextEdit::Edit(TextEdit {
                range: token_range,
                new_text: name.to_owned(),
            })),
            ..Default::default()
        });
    }

    for a in analysis.index.aliases.values() {
        if a.kind != AliasKind::Type {
            continue;
        }
        let label = format!("!{}", a.name);
        if !filter.is_empty() && !label.starts_with(filter) {
            continue;
        }
        out.push(CompletionItem {
            filter_text: Some(label.clone()),
            text_edit: Some(CompletionTextEdit::Edit(TextEdit {
                range: token_range,
                new_text: label.clone(),
            })),
            label,
            kind: Some(CompletionItemKind::TYPE_PARAMETER),
            detail: Some(a.rhs_text.clone()),
            ..Default::default()
        });
    }
    for sym in analysis.index.symbols.values() {
        if sym.kind != SymbolKindTag::TypeDef {
            continue;
        }
        let label = format!("@{}", sym.name);
        if !filter.is_empty() && !label.starts_with(filter) {
            continue;
        }
        out.push(CompletionItem {
            filter_text: Some(label.clone()),
            text_edit: Some(CompletionTextEdit::Edit(TextEdit {
                range: token_range,
                new_text: label.clone(),
            })),
            label,
            kind: Some(CompletionItemKind::STRUCT),
            detail: Some(sym.signature.clone()),
            ..Default::default()
        });
    }
}

fn push_op_completion(
    full_name: &str,
    dialect_name: &str,
    spec: Option<&OpSpec>,
    token_range: Range,
    snippet_support: bool,
    out: &mut Vec<CompletionItem>,
) {
    let (detail, doc, snippet) = match spec {
        Some(spec) => (
            Some(spec_signature_summary(spec)),
            Some(format_op_spec(spec)),
            snippet_support.then(|| spec_snippet(full_name, spec)),
        ),
        None => (Some(format!("{dialect_name} op")), None, None),
    };
    let (new_text, insert_text_format) = match snippet {
        Some(s) => (s, Some(InsertTextFormat::SNIPPET)),
        None => (full_name.to_owned(), Some(InsertTextFormat::PLAIN_TEXT)),
    };
    out.push(CompletionItem {
        label: full_name.to_owned(),
        kind: Some(CompletionItemKind::FUNCTION),
        detail,
        documentation: doc.map(|value| {
            Documentation::MarkupContent(MarkupContent {
                kind: MarkupKind::Markdown,
                value,
            })
        }),
        text_edit: Some(CompletionTextEdit::Edit(TextEdit {
            range: token_range,
            new_text,
        })),
        insert_text_format,
        filter_text: Some(full_name.to_owned()),
        ..Default::default()
    });
}

fn complete_dialect_ops(
    analysis: &Analysis,
    dialect_name: &str,
    op_filter: &str,
    token_range: Range,
    snippet_support: bool,
    out: &mut Vec<CompletionItem>,
) {
    let full_prefix = format!("{dialect_name}.{op_filter}");
    if Arc::ptr_eq(&analysis.ctx, &shared_context()) {
        for entry in completion_tries().ops.prefix_search_str(&full_prefix, 128) {
            push_op_completion(
                entry.full_name,
                entry.dialect_name,
                entry.spec,
                token_range,
                snippet_support,
                out,
            );
        }
        return;
    }

    let prefix_dot = format!("{dialect_name}.");
    let reg = analysis.ctx.registry.read();
    let dialect = reg.by_name(dialect_name).or_else(|| {
        reg.dialects()
            .iter()
            .find(|d| {
                d.matches(
                    &prefix_dot,
                    dark_lang_dil::parser::ir::dialect::dialect::ParseContext::OpBody,
                )
            })
            .cloned()
    });
    let Some(dialect) = dialect else {
        return;
    };

    for &full_name in dialect.valid_ops() {
        let Some(short) = full_name.strip_prefix(&prefix_dot) else {
            continue;
        };
        if !op_filter.is_empty() && !short.starts_with(op_filter) {
            continue;
        }
        push_op_completion(
            full_name,
            dialect_name,
            dialect.op_spec(full_name),
            token_range,
            snippet_support,
            out,
        );
    }
}

fn complete_dialects_and_keywords(
    analysis: &Analysis,
    filter: &str,
    token_range: Range,
    snippet_support: bool,
    out: &mut Vec<CompletionItem>,
) {
    if Arc::ptr_eq(&analysis.ctx, &shared_context()) {
        for entry in completion_tries().dialects.prefix_search_str(filter, 128) {
            let label = format!("{}.", entry.name);
            out.push(CompletionItem {
                filter_text: Some(label.clone()),
                text_edit: Some(CompletionTextEdit::Edit(TextEdit {
                    range: token_range,
                    new_text: label.clone(),
                })),
                label,
                kind: Some(CompletionItemKind::MODULE),
                detail: Some(format!("dialect ({} ops)", entry.op_count)),
                ..Default::default()
            });
        }
    } else {
        let reg = analysis.ctx.registry.read();
        for dialect in reg.dialects() {
            let name = dialect.name();
            if !filter.is_empty() && !name.starts_with(filter) {
                continue;
            }
            let label = format!("{name}.");
            out.push(CompletionItem {
                filter_text: Some(label.clone()),
                text_edit: Some(CompletionTextEdit::Edit(TextEdit {
                    range: token_range,
                    new_text: label.clone(),
                })),
                label,
                kind: Some(CompletionItemKind::MODULE),
                detail: Some(format!("dialect ({} ops)", dialect.valid_ops().len())),
                ..Default::default()
            });
        }
    }

    for &(kw, snippet, desc) in &[
        ("module", "module @${1:name} {\n  $0\n}", "module container"),
        (
            "func.func",
            "func.func @${1:name}(%${2:arg0}: ${3:i64}) -> ${4:i64} {\n  $0\n}",
            "function definition",
        ),
        (
            "type.def",
            "type.def @${1:Name} = ${2:tuple<i64>}",
            "named type definition",
        ),
        ("public", "public", "public symbol visibility"),
        ("private", "private", "private symbol visibility"),
        ("nested", "nested", "nested symbol visibility"),
        ("attributes", "attributes {${1:key = value}}", "trailing attribute dictionary"),
        ("loc", "loc(\"${1:file}\", ${2:1}, ${3:1})", "source location"),
    ] {
        if !filter.is_empty() && !kw.starts_with(filter) {
            continue;
        }
        let use_snippet = snippet_support && snippet.contains('$');
        out.push(CompletionItem {
            label: kw.to_owned(),
            kind: Some(CompletionItemKind::KEYWORD),
            detail: Some(desc.to_owned()),
            text_edit: Some(CompletionTextEdit::Edit(TextEdit {
                range: token_range,
                new_text: if use_snippet {
                    snippet.to_owned()
                } else {
                    kw.to_owned()
                },
            })),
            insert_text_format: Some(if use_snippet {
                InsertTextFormat::SNIPPET
            } else {
                InsertTextFormat::PLAIN_TEXT
            }),
            ..Default::default()
        });
    }
}

fn spec_signature_summary(spec: &OpSpec) -> String {
    let ops = spec
        .operands
        .iter()
        .map(|o| format!("{}: {}", o.name, describe_constraint(o.constraint)))
        .collect::<Vec<_>>()
        .join(", ");
    let res = spec
        .results
        .iter()
        .map(|r| describe_constraint(r.constraint))
        .collect::<Vec<_>>()
        .join(", ");
    if res.is_empty() {
        format!("({ops})")
    } else {
        format!("({ops}) -> {res}")
    }
}

fn spec_snippet(short_name: &str, spec: &OpSpec) -> String {
    if spec.operands.is_empty() {
        return short_name.to_owned();
    }
    let mut s = String::from(short_name);
    s.push(' ');
    for (i, op) in spec.operands.iter().enumerate() {
        if i > 0 {
            s.push_str(", ");
        }
        s.push_str(&format!("%${{{}:{}}}", i + 1, op.name));
    }
    if !spec.results.is_empty() {
        let next = spec.operands.len() + 1;
        s.push_str(&format!(" : ${{{next}:i64}}"));
    }
    s
}
