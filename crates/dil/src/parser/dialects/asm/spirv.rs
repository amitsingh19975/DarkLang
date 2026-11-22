//! SPIR-V: instructions checked against the Khronos grammar.
//!
//! LLVM has no SPIR-V assembler and its tables lack the result-first instructions, so the
//! instruction set comes from `spirv.core.grammar.json` (SPIRV-Headers), turned into
//! `isa_gen/out/spirv.table` by `isa_gen/tools/spirv_table.py` and read on first use.
//!
//! An instruction is written either result-first, as the SPIR-V assembler does, or with its
//! operands in the order of the binary form:
//!
//! ```text
//! %r = OpIAdd %int %a %b              result, then the opcode, then the operands
//! OpIAdd %int, %r, %a, %b             the operand order of the grammar; commas are optional
//! OpStore %ptr %value Aligned 4       no result
//! ```
//!
//! Operands may be separated by spaces or commas. An id is `%name`; an enumerant (`Function`,
//! `Uniform`, `Block`) is a bare word; a literal is a number or a string.
//!
//! What is checked: the opcode exists (nearest name suggested), the number of operands, and that
//! each operand is the kind the grammar says (an id where an id goes, a number where a literal
//! goes, a value of the enum where an enum goes), and that an instruction without a result is not
//! given one. After an enumerant that takes parameters of its own (`Decoration`, `ExecutionMode`,
//! `MemoryAccess`) the rest is not checked.
//!
//! Not checked: that an id is defined before it is used, types of operands, capabilities and
//! extensions, the module layout rules, and extended instruction sets (`OpExtInst`).

use std::{
    collections::HashMap,
    sync::{
        OnceLock,
        atomic::{AtomicBool, Ordering},
    },
};

use dark_lang_adt::radix_trie::RadixTrie;
use dark_lang_diagnostics::errors::{
    Diag,
    diganostic_error::{
        SpirvBadEnumerant, SpirvIdBeforeDefinition, SpirvIdSyntax, SpirvNoResult,
        SpirvOperandCount, SpirvOperandKind, SpirvResultNeverDefined, SpirvUndefinedId,
        SpirvUnknownOpcode,
    },
};

use crate::parser::cst::asm::{AsmArch, AsmArg, AsmWord, BlockInst, BlockProblem};

const TABLE: &str = include_str!("../../../../../isa/isa_gen/out/spirv.table");

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Kind {
    ResultType,
    Result,
    Id,
    Int,
    /// An integer or a float, depending on a type the grammar cannot see.
    Number,
    Str,
    /// An enum: index into `Table::enums`.
    Enum(usize),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Count {
    One,
    Optional,
    Any,
}

#[derive(Debug)]
struct Item {
    /// One kind, or the kinds of a group that repeats as a unit.
    kinds: Vec<Kind>,
    /// The enumerant of the (single) kind takes parameters of its own.
    params: bool,
    count: Count,
}

#[derive(Debug)]
struct Inst {
    /// The grammar's class (`Arithmetic`, `Type-Declaration`, `Annotation`, ...).
    class: &'static str,
    items: Vec<Item>,
}

#[derive(Debug)]
struct EnumInfo {
    name: &'static str,
    words: Vec<&'static str>,
}

#[derive(Debug, Default)]
struct Table {
    insts: HashMap<&'static str, Inst>,
    names: Vec<&'static str>,
    enums: Vec<EnumInfo>,
    opcodes_trie: RadixTrie<(&'static str, &'static str)>,
}

static TABLE_CELL: OnceLock<Table> = OnceLock::new();
static TABLE_LOADING: AtomicBool = AtomicBool::new(false);

fn table() -> &'static Table {
    TABLE_CELL.get_or_init(|| parse(TABLE))
}

/// Returns the parsed SPIR-V grammar table if already loaded. Otherwise spawns a one-time
/// background thread to parse it and returns `None` immediately without blocking the caller.
fn try_table_or_preload() -> Option<&'static Table> {
    if let Some(t) = TABLE_CELL.get() {
        return Some(t);
    }
    if !TABLE_LOADING.swap(true, Ordering::AcqRel) {
        let _ = std::thread::Builder::new()
            .name("dark-isa-spirv".to_owned())
            .spawn(|| {
                let _ = TABLE_CELL.get_or_init(|| parse(TABLE));
            });
    }
    None
}

/// Non-blocking prefix search of SPIR-V opcodes via `RadixTrie`; returns empty while the table
/// is still loading in the background.
pub(super) fn try_matching_opcodes(prefix: &str, limit: usize) -> Vec<(&'static str, &'static str)> {
    let Some(t) = try_table_or_preload() else {
        return Vec::new();
    };
    let lower = prefix.to_ascii_lowercase();
    let window = limit.saturating_mul(4).max(limit);
    let mut matches: Vec<(&'static str, &'static str)> = t
        .opcodes_trie
        .prefix_search_str(&lower, window)
        .into_iter()
        .copied()
        .collect();
    matches.sort_unstable_by(|a, b| a.0.len().cmp(&b.0.len()).then_with(|| a.0.cmp(b.0)));
    matches.truncate(limit);
    matches
}

/// Grammar class of a single SPIR-V opcode if the table is already loaded (triggers background
/// preload if not).
pub(super) fn try_opcode_class(name: &str) -> Option<&'static str> {
    try_table_or_preload()?.insts.get(name).map(|inst| inst.class)
}

fn parse(text: &'static str) -> Table {
    let mut t = Table::default();
    let mut index: HashMap<&'static str, usize> = HashMap::new();
    // enums first: instructions refer to them by name
    for line in text.lines() {
        let mut words = line.split_whitespace();
        if matches!(words.next(), Some("@enum" | "@bits")) {
            let name = words.next().unwrap_or("");
            index.insert(name, t.enums.len());
            t.enums.push(EnumInfo {
                name,
                words: words.collect(),
            });
        }
    }
    let kind_of = |name: &str| match name {
        "IdResultType" => Kind::ResultType,
        "IdResult" => Kind::Result,
        "IdRef" | "IdScope" | "IdMemorySemantics" => Kind::Id,
        "LiteralInteger" | "LiteralExtInstInteger" | "LiteralSpecConstantOpInteger" => Kind::Int,
        "LiteralContextDependentNumber" => Kind::Number,
        "LiteralString" => Kind::Str,
        other => index.get(other).map_or(Kind::Id, |&i| Kind::Enum(i)),
    };
    for line in text.lines() {
        if line.starts_with(['#', '@']) || line.trim().is_empty() {
            continue;
        }
        let mut tokens = line.split_whitespace();
        let (Some(name), Some(_opcode), Some(class)) =
            (tokens.next(), tokens.next(), tokens.next())
        else {
            continue;
        };
        let mut items: Vec<Item> = Vec::new();
        let mut group: Option<Vec<Kind>> = None;
        for token in tokens {
            let (open, close) = (token.starts_with('('), token.contains(')'));
            let bare = token.trim_start_matches('(');
            let (bare, count) = match bare.trim_end_matches(['?', '*']).len() {
                n if n == bare.len() => (bare, Count::One),
                n => (
                    &bare[..n],
                    if bare.ends_with('?') {
                        Count::Optional
                    } else {
                        Count::Any
                    },
                ),
            };
            let bare = bare.trim_end_matches(')');
            let params = bare.starts_with('^');
            let kind = kind_of(bare.trim_start_matches('^'));
            if open {
                group = Some(vec![kind]);
            } else if let Some(g) = group.as_mut() {
                g.push(kind);
            }
            if close {
                items.push(Item {
                    kinds: group.take().unwrap_or_default(),
                    params: false,
                    count,
                });
            } else if group.is_none() {
                items.push(Item {
                    kinds: vec![kind],
                    params,
                    count,
                });
            }
        }
        t.names.push(name);
        t.opcodes_trie
            .insert_str(&name.to_ascii_lowercase(), (name, class));
        t.insts.insert(name, Inst { class, items });
    }
    t
}

pub struct SpirvArch;

impl SpirvArch {
    fn describe(kind: Kind, t: &Table) -> String {
        match kind {
            Kind::ResultType => "the type of the result (`%type`)".into(),
            Kind::Result => "the result id (`%name`)".into(),
            Kind::Id => "an id (`%name`)".into(),
            Kind::Int => "an integer".into(),
            Kind::Number => "an integer or a float".into(),
            Kind::Str => "a string".into(),
            Kind::Enum(i) => format!("a {}", t.enums[i].name),
        }
    }

    fn fits(kind: Kind, arg: AsmArg<'_>) -> bool {
        match kind {
            Kind::ResultType | Kind::Result | Kind::Id => matches!(arg, AsmArg::Reg(_)),
            Kind::Int => matches!(arg, AsmArg::Int),
            Kind::Number => matches!(arg, AsmArg::Int | AsmArg::Real),
            Kind::Str => matches!(arg, AsmArg::Str),
            Kind::Enum(_) => matches!(arg, AsmArg::Word(_) | AsmArg::Int),
        }
    }

    /// Why `arg`, the `at`-th operand of `mnemonic`, is not a `kind`.
    fn mismatch(kind: Kind, arg: AsmArg<'_>, mnemonic: &str, at: usize, t: &Table) -> Option<Diag> {
        if let (Kind::Enum(i), AsmArg::Word(w)) = (kind, arg) {
            let e = &t.enums[i];
            if e.words.contains(&w) {
                return None;
            }
            let near = crate::parser::utils::closest_match(w, &e.words, 2)
                .map(|(n, _)| format!("did you mean `{n}`? "))
                .unwrap_or_default();
            let sample = e
                .words
                .iter()
                .take(8)
                .copied()
                .collect::<Vec<_>>()
                .join(", ");
            let options = format!(
                "{near}values include {sample}{}",
                if e.words.len() > 8 { ", ..." } else { "" }
            );
            return Some(SpirvBadEnumerant::diag(w, e.name, &options));
        }
        if let AsmArg::Reg(r) = arg {
            if matches!(kind, Kind::ResultType | Kind::Result | Kind::Id)
                && !r.starts_with(['%', '$'])
            {
                return Some(SpirvIdSyntax::diag(mnemonic, at + 1, r));
            }
        }
        if Self::fits(kind, arg) {
            return None;
        }
        Some(SpirvOperandKind::diag(
            mnemonic,
            at + 1,
            &Self::describe(kind, t),
        ))
    }
}

/// Classes of instruction whose ids may name something defined further down: debug names and
/// annotations come before the types they name, branches and `OpPhi` name later blocks, a call
/// may name a function defined later.
const FORWARD_CLASSES: &[&str] = &[
    "Annotation",
    "Debug",
    "Mode-Setting",
    "Control-Flow",
    "Function",
    "Extension",
    "Miscellaneous",
];

/// What each operand of an instruction written with `args` (in the grammar's order) is, as far as
/// it can be told.
fn kinds_of(inst: &Inst, ordered: &[AsmArg<'_>]) -> Vec<Option<Kind>> {
    let mut out = vec![None; ordered.len()];
    let mut at = 0;
    for item in &inst.items {
        match item.count {
            Count::One => {
                for &kind in &item.kinds {
                    if at < ordered.len() {
                        out[at] = Some(kind);
                        at += 1;
                    }
                    if item.params {
                        return out; // the enumerant's own parameters follow: not told apart
                    }
                }
            }
            Count::Optional | Count::Any => loop {
                let take = item.kinds.len();
                if at + take > ordered.len()
                    || !item
                        .kinds
                        .iter()
                        .enumerate()
                        .all(|(k, &kind)| SpirvArch::fits(kind, ordered[at + k]))
                {
                    break;
                }
                for (k, &kind) in item.kinds.iter().enumerate() {
                    out[at + k] = Some(kind);
                }
                at += take;
                if item.params {
                    return out;
                }
                if item.count == Count::Optional {
                    break;
                }
            },
        }
    }
    out
}

/// `args` in the grammar's order (the result type before the result): `%r = Op %t ...` writes the
/// result first. `None` when the instruction has no result to move.
fn in_grammar_order<'a>(
    inst: &Inst,
    args: &[AsmArg<'a>],
    result_first: bool,
) -> Option<Vec<AsmArg<'a>>> {
    let mut ordered = args.to_vec();
    if result_first {
        let at = inst
            .items
            .iter()
            .position(|i| i.kinds == [Kind::Result] && i.count == Count::One)?;
        if ordered.is_empty() {
            return None;
        }
        let result = ordered.remove(0);
        ordered.insert(at.min(ordered.len()), result);
    }
    Some(ordered)
}

impl AsmArch for SpirvArch {
    fn block_problems(
        &self,
        insts: &[BlockInst<'_>],
        inputs: &[&str],
        outputs: &[&str],
    ) -> Vec<BlockProblem> {
        use std::collections::HashSet;
        let t = table();
        struct Row<'a> {
            uses: Vec<&'a str>,
            def: Option<&'a str>,
            forward_ok: bool,
        }
        let mut rows: Vec<Row<'_>> = Vec::with_capacity(insts.len());
        for inst in insts {
            let mut row = Row {
                uses: Vec::new(),
                def: None,
                forward_ok: true,
            };
            if let Some(info) = t.insts.get(inst.mnemonic) {
                row.forward_ok = FORWARD_CLASSES.contains(&info.class);
                if let Some(ordered) = in_grammar_order(info, &inst.args, inst.result_first) {
                    for (arg, kind) in ordered.iter().zip(kinds_of(info, &ordered)) {
                        let (AsmArg::Reg(name), Some(kind)) = (arg, kind) else {
                            continue;
                        };
                        if !name.starts_with('%') {
                            continue;
                        }
                        match kind {
                            Kind::Result => row.def = Some(name),
                            Kind::ResultType | Kind::Id => row.uses.push(name),
                            _ => {}
                        }
                    }
                }
            }
            rows.push(row);
        }

        let all_defs: HashSet<&str> = inputs
            .iter()
            .copied()
            .chain(rows.iter().filter_map(|r| r.def))
            .collect();
        let mut defined: HashSet<&str> = inputs.iter().copied().collect();
        let mut problems = Vec::new();
        for (i, row) in rows.iter().enumerate() {
            for &name in &row.uses {
                if defined.contains(name) {
                    continue;
                }
                if !all_defs.contains(name) {
                    problems.push(BlockProblem {
                        inst: Some(i),
                        error: true,
                        message: SpirvUndefinedId::diag(name),
                    });
                } else if !row.forward_ok {
                    problems.push(BlockProblem {
                        inst: Some(i),
                        error: false,
                        message: SpirvIdBeforeDefinition::diag(name),
                    });
                }
            }
            if let Some(def) = row.def {
                defined.insert(def);
            }
        }
        for &out in outputs {
            if out.starts_with('%') && !all_defs.contains(out) {
                problems.push(BlockProblem {
                    inst: None,
                    error: true,
                    message: SpirvResultNeverDefined::diag(out),
                });
            }
        }
        problems
    }

    fn name(&self) -> &str {
        "spirv"
    }

    /// `%name` is an id.
    fn classify(&self, word: &str) -> AsmWord {
        if word.len() > 1 && word.starts_with('%') {
            AsmWord::Register
        } else {
            AsmWord::Name
        }
    }

    fn result_first(&self) -> bool {
        true
    }

    fn known_opcodes(&self) -> &[&'static str] {
        &table().names
    }

    fn mnemonic_problem(&self, mnemonic: &str) -> Option<Diag> {
        (!table().insts.contains_key(mnemonic)).then(|| SpirvUnknownOpcode::diag(mnemonic))
    }

    fn operand_problem(
        &self,
        mnemonic: &str,
        args: &[AsmArg<'_>],
        result_first: bool,
    ) -> Option<Diag> {
        let t = table();
        let inst = t.insts.get(mnemonic)?;

        // the grammar lists the result type, then the result; `%r = Op %t ...` writes the result first
        let mut ordered: Vec<AsmArg<'_>> = args.to_vec();
        if result_first {
            let at = inst
                .items
                .iter()
                .position(|i| i.kinds == [Kind::Result] && i.count == Count::One);
            let Some(at) = at else {
                return Some(SpirvNoResult::diag(mnemonic));
            };
            let result = ordered.remove(0);
            ordered.insert(at.min(ordered.len()), result);
        }

        let required = inst
            .items
            .iter()
            .filter(|i| i.count == Count::One)
            .map(|i| i.kinds.len())
            .sum::<usize>();
        let signature = || {
            inst.items
                .iter()
                .map(|i| {
                    let names = i
                        .kinds
                        .iter()
                        .map(|&k| Self::describe(k, t))
                        .collect::<Vec<_>>()
                        .join(" ");
                    match i.count {
                        Count::One => names,
                        Count::Optional => format!("[{names}]"),
                        Count::Any => format!("[{names}]..."),
                    }
                })
                .collect::<Vec<_>>()
                .join(", ")
        };
        if ordered.len() < required {
            return Some(SpirvOperandCount::diag(
                mnemonic,
                &format!("at least {required}"),
                ordered.len(),
                &signature(),
            ));
        }

        let mut at = 0;
        for item in &inst.items {
            match item.count {
                Count::One => {
                    for &kind in &item.kinds {
                        let arg = ordered[at];
                        if let Some(p) = Self::mismatch(kind, arg, mnemonic, at, t) {
                            return Some(p);
                        }
                        at += 1;
                        if item.params {
                            return None; // the enumerant's own parameters follow
                        }
                    }
                }
                Count::Optional | Count::Any => loop {
                    let take = item.kinds.len();
                    if at + take > ordered.len()
                        || !item
                            .kinds
                            .iter()
                            .enumerate()
                            .all(|(k, &kind)| Self::fits(kind, ordered[at + k]))
                    {
                        break;
                    }
                    for (k, &kind) in item.kinds.iter().enumerate() {
                        if let Some(p) = Self::mismatch(kind, ordered[at + k], mnemonic, at + k, t)
                        {
                            return Some(p);
                        }
                    }
                    at += take;
                    if item.params {
                        return None;
                    }
                    if item.count == Count::Optional {
                        break;
                    }
                },
            }
        }
        (at < ordered.len()).then(|| {
            SpirvOperandCount::diag(mnemonic, &at.to_string(), ordered.len(), &signature())
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A finding as plain text: code, message and help.
    fn text(diag: Diag) -> String {
        let help = diag.help.map(|h| h.to_plain_string()).unwrap_or_default();
        format!("{} {} {help}", diag.code, diag.message.to_plain_string())
    }

    fn problem(mnemonic: &str, args: &[AsmArg<'_>], result_first: bool) -> Option<String> {
        SpirvArch
            .operand_problem(mnemonic, args, result_first)
            .map(text)
    }

    #[test]
    fn the_grammar_loads() {
        let t = table();
        assert!(t.insts.len() > 800, "{}", t.insts.len());
        assert!(t.insts.contains_key("OpIAdd") && t.insts.contains_key("OpTypeInt"));
        assert!(
            t.enums
                .iter()
                .any(|e| e.name == "StorageClass" && e.words.contains(&"Uniform"))
        );
    }

    #[test]
    fn operands_fit_or_are_explained() {
        use AsmArg::*;
        // both spellings of the same instruction
        assert_eq!(
            problem(
                "OpIAdd",
                &[Reg("%r"), Reg("%t"), Reg("%a"), Reg("%b")],
                true
            ),
            None
        );
        assert_eq!(
            problem(
                "OpIAdd",
                &[Reg("%t"), Reg("%r"), Reg("%a"), Reg("%b")],
                false
            ),
            None
        );
        assert_eq!(problem("OpTypeInt", &[Reg("%t"), Int, Int], false), None);
        assert_eq!(
            problem(
                "OpTypePointer",
                &[Reg("%p"), Word("Function"), Reg("%t")],
                false
            ),
            None
        );
        assert_eq!(problem("OpStore", &[Reg("%p"), Reg("%v")], false), None);
        // optional operands and a repeated group
        assert_eq!(
            problem("OpLoad", &[Reg("%t"), Reg("%r"), Reg("%p")], false),
            None
        );
        assert_eq!(
            problem(
                "OpLoad",
                &[Reg("%t"), Reg("%r"), Reg("%p"), Word("Aligned"), Int],
                false
            ),
            None
        );
        assert_eq!(
            problem(
                "OpSwitch",
                &[Reg("%s"), Reg("%d"), Int, Reg("%a"), Int, Reg("%b")],
                false
            ),
            None
        );
        assert_eq!(
            problem("OpDecorate", &[Reg("%x"), Word("Location"), Int], false),
            None
        );

        let too_few = problem("OpIAdd", &[Reg("%t"), Reg("%r"), Reg("%a")], false).unwrap();
        assert!(
            too_few.contains("E115") && too_few.contains("takes at least 4 operand(s), found 3"),
            "{too_few}"
        );
        let too_many = problem(
            "OpStore",
            &[Reg("%p"), Reg("%v"), Reg("%w"), Reg("%x")],
            false,
        )
        .unwrap();
        assert!(
            too_many.contains("takes 2 operand(s), found 4"),
            "{too_many}"
        );
        let not_id = problem("OpIAdd", &[Reg("%t"), Reg("%r"), Int, Reg("%b")], false).unwrap();
        assert!(
            not_id.contains("E116") && not_id.contains("operand 3") && not_id.contains("an id"),
            "{not_id}"
        );
        let bad_enum = problem(
            "OpTypePointer",
            &[Reg("%p"), Word("Fucntion"), Reg("%t")],
            false,
        )
        .unwrap();
        assert!(
            bad_enum.contains("E117") && bad_enum.contains("did you mean `Function`"),
            "{bad_enum}"
        );
        let no_result = problem("OpStore", &[Reg("%r"), Reg("%p"), Reg("%v")], true).unwrap();
        assert!(
            no_result.contains("E118") && no_result.contains("has no result"),
            "{no_result}"
        );
        let physical = problem(
            "OpIAdd",
            &[Reg("%t"), Reg("r1"), Reg("%a"), Reg("%b")],
            false,
        )
        .unwrap();
        assert!(
            physical.contains("E120") && physical.contains("written %name"),
            "{physical}"
        );
    }

    #[test]
    fn unknown_opcodes_are_suggested() {
        assert!(SpirvArch.mnemonic_problem("OpIAdd").is_none());
        assert!(
            text(SpirvArch.mnemonic_problem("OpIAd").unwrap())
                .contains("E119 OpIAd is not a SPIR-V instruction")
        );
        assert!(SpirvArch.known_opcodes().contains(&"OpIAdd"));
    }
}
