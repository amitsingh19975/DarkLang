//! The IR's pages: its Markdown reference, taken from `dil/src/doc`, and a page per dialect made from what the
//! registered dialects say of their ops (the text the language server shows, and the syntax the parser reads).

use std::borrow::Cow;
use std::collections::{BTreeMap, HashMap};
use std::fmt::Write as _;
use std::sync::Arc;

use dark_lang_dil::parser::ir::context::Context;
use dark_lang_dil::parser::ir::dialect::builtin_registry;
use dark_lang_dil::parser::ir::dialect::lsp::{DialectLsp, LspContext};
use dark_lang_dil::parser::ir::flags::OpFlags;

macro_rules! reference {
    ($($name:literal),* $(,)?) => {
        &[$(($name, include_str!(concat!("../../../dil/src/doc/", $name, ".md")))),*]
    };
}

/// The reference's chapters, in reading order.
const REFERENCE: &[(&str, &str)] = reference![
    "overview", "lexical", "types", "attributes", "aliases", "operations", "grammar", "affine", "panics", "generics",
    "asm", "gpu", "stdlib", "verify", "verification", "declarative", "dialects", "builder", "converter", "recovery",
    "testing", "vm", "jit", "differences", "leftovers",
];

/// `(page, Markdown)` of the reference.
pub(super) fn reference_chapters() -> Vec<(Cow<'static, str>, Cow<'static, str>)> {
    REFERENCE.iter().map(|&(name, md)| (format!("irref-{name}").into(), mark_dil(&web_links(md)).into())).collect()
}

/// Marks the blocks of IR so they are highlighted: the files write them as `text` or with no language.
fn mark_dil(md: &str) -> String {
    let is_ir = |block: &str| {
        block.contains("func.func") || block.lines().map(str::trim_start).any(|l| {
            l.starts_with('%') || l.starts_with('^') || (l.starts_with(['!', '#']) && l.contains(" = "))
        })
    };
    let mut out = String::with_capacity(md.len());
    let mut lines = md.split_inclusive('\n');
    while let Some(line) = lines.next() {
        let Some(info) = line.trim_start().strip_prefix("```") else {
            out.push_str(line);
            continue;
        };
        let mut block = String::new();
        let mut close = "";
        for l in lines.by_ref() {
            if l.trim_start().starts_with("```") {
                close = l;
                break;
            }
            block.push_str(l);
        }
        let info = info.trim();
        if info == "mlir" || (matches!(info, "" | "text") && is_ir(&block)) {
            out.push_str(&line[..line.len() - line.trim_start().len()]);
            out.push_str("```dil\n");
        } else {
            out.push_str(line);
        }
        out.push_str(&block);
        out.push_str(close);
    }
    out
}

/// The files link to each other as rustdoc modules (`self::types`); here they are pages. A link to a Rust item
/// keeps only its text.
fn web_links(md: &str) -> String {
    let mut out = String::with_capacity(md.len());
    let mut rest = md;
    while let Some(at) = rest.find("](") {
        let Some(len) = rest[at + 2..].find(')') else { break };
        let target = &rest[at + 2..at + 2 + len];
        let page = ["self::", "crate::doc::", "super::"]
            .iter()
            .find_map(|p| target.strip_prefix(p))
            .filter(|n| REFERENCE.iter().any(|(r, _)| r == n));
        if let Some(name) = page {
            out.push_str(&rest[..at]);
            let _ = write!(out, "](irref-{name}.html)");
        } else if target.contains("::") {
            let open = rest[..at].rfind('[');
            match open {
                Some(open) => {
                    out.push_str(&rest[..open]);
                    out.push_str(&rest[open + 1..at]);
                }
                None => out.push_str(&rest[..at + 3 + len]),
            }
        } else {
            out.push_str(&rest[..at + 3 + len]);
        }
        rest = &rest[at + 3 + len..];
    }
    out.push_str(rest);
    out
}

/// What each dialect is for: a `# name` section per dialect.
const ABOUT: &str = include_str!("dialects/about.md");

/// The hand-written dialects' operations: a `## dialect.op` section with what it does and a use of it. A leading
/// `dil setup` block declares what the examples use, so the tests can check them.
const WRITTEN: &[&str] = &[
    include_str!("dialects/affine.md"),
    include_str!("dialects/arith.md"),
    include_str!("dialects/array.md"),
    include_str!("dialects/asm.md"),
    include_str!("dialects/builtin.md"),
    include_str!("dialects/cf.md"),
    include_str!("dialects/complex.md"),
    include_str!("dialects/contract.md"),
    include_str!("dialects/coro.md"),
    include_str!("dialects/dyn.md"),
    include_str!("dialects/func.md"),
    include_str!("dialects/gen.md"),
    include_str!("dialects/gpu.md"),
    include_str!("dialects/index.md"),
    include_str!("dialects/layout.md"),
    include_str!("dialects/math.md"),
    include_str!("dialects/memref.md"),
    include_str!("dialects/rewrite.md"),
    include_str!("dialects/scf.md"),
    include_str!("dialects/struct.md"),
    include_str!("dialects/target.md"),
    include_str!("dialects/tensor.md"),
    include_str!("dialects/type.md"),
    include_str!("dialects/ub.md"),
    include_str!("dialects/vector.md"),
];

/// The text under each line that starts with `mark`, by the rest of that line.
fn sections<'a>(md: &'a str, mark: &str) -> Vec<(&'a str, &'a str)> {
    let mut heads = Vec::new();
    let mut at = 0;
    for line in md.split_inclusive('\n') {
        if let Some(head) = line.strip_prefix(mark) {
            heads.push((head.trim(), at, at + line.len()));
        }
        at += line.len();
    }
    let ends = heads.iter().skip(1).map(|h| h.1).chain([md.len()]);
    heads.iter().zip(ends).map(|(&(head, _, start), end)| (head, md[start..end].trim())).collect()
}

/// `(page, Markdown)` of every dialect's operations.
pub(super) fn dialect_chapters() -> Vec<(Cow<'static, str>, Cow<'static, str>)> {
    let ctx = Arc::new(Context::new());
    // the hooks that describe an op are given one of a document; an op with no attributes gets the general text
    let text = "func.func private @probe()\n";
    let consumer: Arc<dyn dark_lang_diagnostics::consumer::Consumer> = dark_lang_diagnostics::consumer::StringConsumer::new();
    let codes = dark_lang_diagnostics::code_registry();
    let source = Arc::new(dark_lang_common::lexer::source_manager::SourceManager::from_string("probe.dil", text.to_owned()));
    let buf = dark_lang_dil::lexer::lex::lex(ctx.value_store().clone(), source, consumer.clone(), codes.clone());
    let bump = dark_lang_adt::sync_bump::SyncBump::new();
    let parsed = dark_lang_dil::parser::cst::parse_cst(ctx.clone(), &buf, &consumer, codes.clone(), &bump);
    let converted = dark_lang_dil::parser::convert::convert(&ctx, Arc::new(buf), &parsed.cst, parsed.registry, &consumer, codes);
    let module = converted.module;
    let Some(probe) = module.block_ops(module.module_block()).next() else {
        return Vec::new();
    };
    let lsp = LspContext { ctx: &ctx, module: &module, cst: &parsed.cst, source: text };

    let about: HashMap<&str, &str> = sections(ABOUT, "# ").into_iter().collect();
    let written: HashMap<&str, &str> = WRITTEN.iter().flat_map(|md| sections(md, "## ")).collect();
    // a page per prefix: `struct` and `array` come from one registered dialect
    let dialects = builtin_registry(&ctx).dialects().to_vec();
    let mut pages: BTreeMap<&str, BTreeMap<&str, usize>> = BTreeMap::new();
    for (at, d) in dialects.iter().enumerate() {
        for &op in d.valid_ops().iter().chain(d.op_names()) {
            // `#affine.map<..>` and `#affine.set<..>` are attributes, not operations
            if let Some((prefix, _)) = op.split_once('.')
                && !matches!(op, "affine.map" | "affine.set")
            {
                pages.entry(prefix).or_default().insert(op, at);
            }
        }
    }
    let mut chapters = Vec::new();
    for (name, ops) in pages {
        let intro = about.get(name).copied().unwrap_or_default();
        let mut md = format!("# {name}\n\n{intro}\n\n{} operations.\n\n", ops.len());
        for (op, at) in ops {
            let d = &dialects[at];
            let _ = writeln!(md, "## {op}\n");
            let hover = d.as_lsp().and_then(|l| l.hover_op(&lsp, probe, op)).unwrap_or_default();
            let section = written.get(op).copied().unwrap_or_default();
            let (text, example) = match section.split_once("```dil\n") {
                Some((text, example)) => (text.trim(), example.split_once("```").map(|(e, _)| e)),
                None => (section, None),
            };
            let said = if text.is_empty() { hover.as_str() } else { text };
            if !said.is_empty() {
                let _ = writeln!(md, "{said}\n");
            }
            // the dialect's own syntax: the parser's description, else what the editor offers while it is typed.
            // Every operation can also be written in the generic form, which is shown when there is nothing else
            let custom = match d.op_spec(op) {
                Some(spec) => Some(format!("{} {}", spec.name, spec.format)),
                None => d.as_lsp().and_then(|l| editor_syntax(l, &lsp, op)),
            };
            let shown = match custom {
                Some(custom) => Some(("Custom syntax", custom)),
                None if example.is_none() => Some(("Generic form", generic_form(op, &hover, d.op_flags(op)))),
                None => None,
            };
            if let Some((label, syntax)) = shown {
                let _ = writeln!(md, "{label}:\n\n```dil\n{syntax}\n```\n");
            }
            if let Some(example) = example {
                let _ = writeln!(md, "Example:\n\n```dil\n{example}```\n");
            }
            let flags = d.op_flags(op);
            let said: Vec<&str> = [
                (OpFlags::PURE, "pure"),
                (OpFlags::COMMUTATIVE, "commutative"),
                (OpFlags::TERMINATOR, "terminator"),
                (OpFlags::MAY_LOAD, "reads memory"),
                (OpFlags::SYMBOL_TABLE, "symbol table"),
                (OpFlags::ISOLATED_FROM_ABOVE, "isolated from above"),
            ]
            .iter()
            .filter(|(f, _)| flags.contains(*f))
            .map(|&(_, s)| s)
            .collect();
            if !said.is_empty() {
                let _ = writeln!(md, "Flags: {}.\n", said.join(", "));
            }
        }
        chapters.push((format!("op-{name}").into(), md.into()));
    }
    chapters
}

/// The op's signature help, or else the snippet its completion inserts.
fn editor_syntax(dialect: &dyn DialectLsp, lsp: &LspContext<'_>, op: &str) -> Option<String> {
    let line = format!("{op} %");
    if let Some(help) = dialect.signature_help(lsp, line.len(), &line)
        && help.label.contains(op)
        // a table-made dialect names the operands only: the generic form below says it in full
        && !help.label.starts_with('"')
    {
        return Some(help.label);
    }
    let mut items = Vec::new();
    dialect.completions(lsp, op.len(), op, op, &mut items);
    let snippet = items.into_iter().find(|i| i.label == op)?.insert_text?;
    (snippet.trim() != op && !snippet.starts_with('"')).then(|| plain_snippet(&snippet))
}

/// A snippet as text: `${1:name}` and `${1|a,b|}` become `name` and `a`, a bare `$0` nothing.
fn plain_snippet(snippet: &str) -> String {
    let mut out = String::new();
    let mut rest = snippet;
    while let Some(at) = rest.find('$') {
        out.push_str(&rest[..at]);
        rest = &rest[at + 1..];
        if let Some(body) = rest.strip_prefix('{') {
            let Some(end) = body.find('}') else { break };
            let inside = body[..end].trim_start_matches(|c: char| c.is_ascii_digit());
            match inside.strip_prefix('|') {
                Some(choices) => out.push_str(choices.split([',', '|']).next().unwrap_or_default()),
                None => out.push_str(inside.strip_prefix(':').unwrap_or(inside)),
            }
            rest = &body[end + 1..];
        } else {
            let digits = rest.len() - rest.trim_start_matches(|c: char| c.is_ascii_digit()).len();
            if digits == 0 {
                out.push('$');
            }
            rest = &rest[digits..];
        }
    }
    out.push_str(rest);
    out.trim_end().to_owned()
}

/// MLIR's generic form, with the operand and result names a table-made dialect records in its description
/// (``Operands: `a b?` ``).
fn generic_form(op: &str, about: &str, flags: OpFlags) -> String {
    let names = |title: &str| {
        let list = about.lines().find_map(|l| l.strip_prefix(title)?.trim().strip_prefix('`')?.strip_suffix('`'));
        list.map(|l| l.split([',', ' ']).filter(|n| !n.is_empty()).map(str::to_owned).collect::<Vec<_>>())
    };
    let (operands, results) = (names("Operands:"), names("Results:"));
    let join = |list: &[String], sigil: &str| list.iter().map(|n| format!("{sigil}{n}")).collect::<Vec<_>>().join(", ");
    // only a table-made dialect says what an op takes and gives; of any other op it is left open
    if operands.is_none() && results.is_none() && !about.ends_with("dialect operation.") {
        return format!("%results = \"{op}\"(%operands) <{{properties}}> ({{regions}}) {{attributes}} : (types) -> (types)");
    }
    let operands = operands.unwrap_or_default();
    let results = results.unwrap_or_default();
    let mut out = String::new();
    if !results.is_empty() {
        let _ = write!(out, "{} = ", join(&results, "%"));
    }
    let types = |list: &[String]| list.iter().map(|n| format!("type-of-{n}")).collect::<Vec<_>>().join(", ");
    let _ = write!(out, "\"{op}\"({})", join(&operands, "%"));
    if flags.contains(OpFlags::TERMINATOR) && results.is_empty() && operands.is_empty() {
        out.push_str(" : () -> ()");
    } else {
        let _ = write!(out, " : ({}) -> ({})", types(&operands), types(&results));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reference_links_become_pages() {
        let md = "[`types`](self::types), [ownership](crate::doc::loans_nowhere), [web](https://x.y)";
        assert_eq!(web_links(md), "[`types`](irref-types.html), ownership, [web](https://x.y)");
    }

    #[test]
    fn only_blocks_of_ir_are_marked() {
        let md = "```text\n%a = arith.constant 1 : i32\n```\n```text\ntype ::= a | b\n```\n```rust\nlet x = 1;\n```\n";
        assert_eq!(mark_dil(md), md.replacen("```text", "```dil", 1));
    }

    #[test]
    fn every_operation_shows_how_it_is_written() {
        for (page, md) in dialect_chapters() {
            for section in md.split("\n## ").skip(1) {
                assert!(section.contains("```dil\n"), "{page}: {section}");
            }
        }
        assert_eq!(plain_snippet("a.b ${1:%x} : ${2|i32,i64|}$0"), "a.b %x : i32");
        assert_eq!(generic_form("x.y", "Operands: `a`\n\nResults: `r`", OpFlags::empty()), "%r = \"x.y\"(%a) : (type-of-a) -> (type-of-r)");
    }

    #[test]
    fn every_dialect_says_what_it_is_for_and_only_real_ops_are_written_up() {
        let chapters = dialect_chapters();
        let about = sections(ABOUT, "# ");
        for (page, _) in &chapters {
            assert!(about.iter().any(|(name, text)| *page == format!("op-{name}") && !text.is_empty()), "{page} has no introduction");
        }
        for (op, _) in WRITTEN.iter().flat_map(|md| sections(md, "## ")) {
            assert!(chapters.iter().any(|(_, md)| md.contains(&format!("## {op}\n"))), "{op} is no operation");
        }
    }

    #[test]
    fn every_arith_operation_says_what_it_does() {
        let chapters = dialect_chapters();
        let (_, arith) = chapters.iter().find(|(page, _)| page == "op-arith").expect("an arith page");
        for section in arith.split("\n## ").skip(1) {
            let body = section.split_once('\n').map_or("", |(_, b)| b.trim_start());
            assert!(!body.starts_with("```") && !body.starts_with("Flags:") && !body.is_empty(), "no description: {section}");
        }
    }
}
