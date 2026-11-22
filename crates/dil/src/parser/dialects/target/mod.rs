//! The `target` dialect: code that exists only for some targets, selected when the module is
//! compiled.
//!
//! ```text
//! target.if {arch = "aarch64"} {
//!   asm.block aarch64 ... { ... }
//! } else if {arch = "x86_64", os = "linux"} {
//!   asm.block x86_64 ... { ... }
//! } else {
//!   // the portable version
//! }
//! ```
//!
//! The first query that holds for the target decides: the `target-eval` pass replaces the
//! `target.if` by the ops of that arm and erases the others with everything in them, so the
//! assembly or intrinsics for another target disappear before anything checks them (a mistake in
//! code for another target is not held against the module). `else if` and `else` are optional; with
//! no arm taken and no `else`, nothing is left. A body produces no values and does not end the
//! block (no `func.return` as its last op): there is no branch on a target at run time, and so no
//! value that is one thing on one target and another on the next.
//!
//! Each attribute is a property of the target and the value it must have; with several, all must
//! hold. Queries are answered by the `features` crate's predicates, against the whole target (the
//! triple, the core it names and its features), so a cross-compile asks about the target, not the
//! machine it runs on. The properties:
//!
//! | property | value | holds when |
//! |---|---|---|
//! | `arch` | `aarch64`, `x86_64`, `riscv64`, ... | the target's architecture is that one |
//! | `os` | `linux`, `macos`, `windows`, ... | the target's operating system is that one |
//! | `env` | `gnu`, `musl`, `msvc`, ... | the target's environment is that one |
//! | `pointer_width` | `32`, `64` | a pointer of the target has that many bits |
//! | `endian` | `little`, `big` | the target has that byte order |
//! | `family` | `x86`, `arm`, `riscv`, `wasm`, `air`, ... | the architecture is of that family (both widths) |
//! | `cpu` | `apple-m4`, `znver4`, `sm_90`, `gfx942`, ... | the target names that core or chip |
//! | `feature` | `avx2`, `sse4.2`, `neon`, `fp16`, ... | the core, its vector extension or `:cpu,+feature` gives it |
//! | `abi` | `sysv`, `microsoft`, `aapcs`, `eabi` | calls follow that ABI |
//! | `gpu` | `any`, `nvidia`, `amd`, `apple` (`metal`), `khronos` (`spirv`) | the target is a GPU of that vendor |
//! | `gpu_feature` | `tensor_cores`, `bf16`, `fp8`, `mfma`, `wmma`, `simdgroup_matrix`, ... | the chip the target names can do that |
//! | `compute_capability` | `">=8.0"`, `"<9"`, `"8.6"` | the NVIDIA chip's compute capability compares so |
//!
//! A value may be a list, any of which may hold (`arch = ["aarch64", "x86_64"]`), and may start
//! with `!` to ask the opposite (`os = "!windows"`).
//!
//! A function can name its targets itself: `func.func @f() #{target = {arch = "aarch64"}}`
//! (`#{...}` is short for `attributes {...}`). `target-eval` answers the dictionary the same way
//! and erases the function when it does not hold, so it needs no `scf.if` around it. A call to a
//! function removed that way is reported by the dialect verifier.
//!
//! An unknown property, or a value that cannot be that property's (`{arch = "x87"}`), is not
//! answered: the dialect verifier reports it, with the properties and values there are.

use dark_lang_features::{
    abi::Abi,
    cpu::CpuArch,
    gpu::{Cmp, GpuInfo, GpuVendor},
    os::OperatingSystem,
    predicate::{Predicate, PredicateContext},
    target::TargetSpec,
};

use crate::parser::{
    convert::dialect::{ConvertResult, IrConverter, OpConv},
    cst::{
        dialect::{CstParserResult, IrCstParser},
        parser::Parser,
    },
    ir::{
        attr::AttrValue,
        dialect::{dialect::IrDialect, match_rule::MatchRule},
        flags::OpFlags,
        ids::OpId,
        loc::TokenSpanIndex,
    },
    verify::{DialectVerify, VerifyCx},
};

#[derive(Debug, Default)]
pub struct TargetDialect;

impl IrDialect for TargetDialect {
    /// A `target.if` the VM meets is one inside a kernel (`target-eval` leaves those): the arm is chosen now, against the device the kernel runs on.
    fn vm_exec(
        &self,
        frame: &mut crate::vm::VmFrame<'_>,
        op: OpId,
    ) -> Result<Option<crate::vm::Flow>, String> {
        match frame.op_name() {
            "target.yield" => Ok(Some(crate::vm::Flow::Return(None))),
            "target.if" => {
                let spec = crate::vm::gpu::current()
                    .map(|here| (*here.target).clone())
                    .unwrap_or_else(|_| frame.module.target.clone());
                let arm = answer_if(frame.module, frame.ctx, op, &spec)
                    .map_err(|e| format!("a target.if that cannot be answered: {e:?}"))?;
                if arm < frame.module.op(op).regions.len() {
                    frame.run_region(op, arm)?;
                }
                Ok(Some(crate::vm::Flow::Next))
            }
            _ => Ok(None),
        }
    }

    fn name(&self) -> &'static str {
        "target"
    }

    fn match_rules(&self) -> &'static [MatchRule] {
        &[MatchRule::Prefix("target.")]
    }

    fn valid_ops(&self) -> &'static [&'static str] {
        &["target.if", "target.yield"]
    }

    fn op_flags(&self, name: &str) -> OpFlags {
        if name == "target.yield" {
            OpFlags::TERMINATOR | OpFlags::YIELD
        } else {
            OpFlags::empty()
        }
    }

    fn as_cst_parser(&self) -> Option<&dyn IrCstParser> {
        Some(self)
    }

    fn as_converter(&self) -> Option<&dyn IrConverter> {
        Some(self)
    }

    fn as_verifier(&self) -> Option<&dyn DialectVerify> {
        Some(self)
    }

    fn as_lsp(&self) -> Option<&dyn crate::parser::ir::dialect::lsp::DialectLsp> {
        Some(self)
    }

    fn dump(
        &self,
        w: &mut crate::parser::ir::dumper::Writer<'_>,
        ctx: &crate::parser::ir::context::Context,
        module: &crate::parser::ir::module::Module,
        item: crate::parser::ir::dumper::DumpItem<'_>,
    ) -> Option<std::fmt::Result> {
        let crate::parser::ir::dumper::DumpItem::Operation(op) = item else {
            return None;
        };
        (module.get_string(op.name) == "target.if")
            .then(|| dump_if(w, ctx, module, op))
            .flatten()
    }
}

impl IrCstParser for TargetDialect {
    fn parse_op(&self, p: &mut Parser, name: &str) -> CstParserResult {
        // target.if {query} { … } [else if {query} { … }]… [else { … }]
        if name == "target.if" {
            loop {
                p.attr_dict();
                p.region();
                if !p.opt_keyword("else") {
                    break;
                }
                if !p.opt_keyword("if") {
                    p.region();
                    break;
                }
            }
            return CstParserResult::Success;
        }
        if name == "target.yield" {
            return CstParserResult::Success;
        }
        CstParserResult::Skip
    }
}

const TARGET_PROPERTIES: &[(&str, &str)] = &[
    ("arch", "CPU architecture (aarch64, x86_64, riscv64, ...)"),
    ("os", "operating system (linux, macos, windows, ...)"),
    ("env", "C library / ABI environment (gnu, musl, msvc, ...)"),
    ("pointer_width", "pointer width in bits (32 or 64)"),
    ("endian", "byte order (little or big)"),
    ("family", "architecture family (x86, arm, riscv, wasm, air, ...)"),
    ("cpu", "target core or chip (apple-m4, znver4, sm_90, ...)"),
    ("feature", "target CPU feature (avx2, neon, fp16, ...)"),
    ("abi", "calling convention ABI (sysv, microsoft, aapcs, eabi)"),
    ("gpu", "GPU vendor (any, nvidia, amd, apple, metal, khronos, spirv)"),
    ("gpu_feature", "GPU capability (tensor_cores, bf16, fp8, mfma, wmma, simdgroup_matrix)"),
    ("compute_capability", "NVIDIA compute capability comparison (\">=8.0\", \"<9\", \"8.6\")"),
];

impl crate::parser::ir::dialect::lsp::DialectLsp for TargetDialect {
    fn hover_op(
        &self,
        _lsp: &crate::parser::ir::dialect::lsp::LspContext<'_>,
        _op: OpId,
        op_name: &str,
    ) -> Option<String> {
        let doc = match op_name {
            "target.if" => "Compile-time target-conditional block evaluated by `target-eval` (first matching predicate arm is kept; other arms are erased).",
            "target.yield" => "Terminator for a `target.if` arm.",
            _ => return None,
        };
        Some(doc.to_owned())
    }

    fn completions(
        &self,
        _lsp: &crate::parser::ir::dialect::lsp::LspContext<'_>,
        _offset: usize,
        line_prefix: &str,
        token: &str,
        out: &mut Vec<crate::parser::ir::dialect::lsp::LspCompletionItem>,
    ) {
        use crate::parser::ir::dialect::lsp::{
            LspCompletionKind, push_matching_items, push_matching_snippets,
        };
        if line_prefix.contains("target.if") || line_prefix.contains("else if") {
            if line_prefix.contains('{') {
                push_matching_items(TARGET_PROPERTIES, LspCompletionKind::Attribute, token, out);
            } else {
                push_matching_snippets(
                    &[
                        ("else if", "else if {${1:arch} = \"${2:x86_64}\"} {\n  $0\n}", "additional target arm"),
                        ("else", "else {\n  $0\n}", "fallback target arm"),
                    ],
                    LspCompletionKind::Keyword,
                    token,
                    out,
                );
            }
        }
    }
}

impl IrConverter for TargetDialect {
    fn convert_op(&self, cx: &mut OpConv<'_, '_>, name: &str) -> ConvertResult {
        if name == "target.yield" {
            return ConvertResult::Success;
        }
        if name == "target.if" {
            // the queries, in order, are kept as a list; the regions are the bodies, and one more
            // than there are queries is the `else`
            let mut arms = Vec::new();
            for dict in cx.find_all(crate::parser::cst::node::NodeKind::AttrDict) {
                let id = cx.attr_node_id(dict);
                if let Some(value) = cx.ctx().get_attr(id).cloned() {
                    arms.push(value);
                }
            }
            for region in cx.find_all(crate::parser::cst::node::NodeKind::Region) {
                let r = cx.region(region);
                cx.ensure_terminator(r, "target.yield");
            }
            let list = cx.intern_attr(AttrValue::List(arms, TokenSpanIndex::INVALID));
            cx.set_attr("arms", list);
            return ConvertResult::Success;
        }
        ConvertResult::Skip
    }
}

/// Why a query cannot be answered.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum QueryError {
    /// The op lists no property at all.
    Empty,
    /// The value of this property is neither a string nor a number.
    NotAValue(String),
    UnknownKey(String),
    /// The property is known; the value cannot be one of its values.
    BadValue {
        key: &'static str,
        value: String,
    },
}

/// The keys a query can ask about.
pub const KEYS: &[&str] = &[
    "arch",
    "family",
    "os",
    "env",
    "pointer_width",
    "endian",
    "cpu",
    "feature",
    "abi",
    "gpu",
    "gpu_feature",
    "compute_capability",
];

/// The environments `env` takes (the empty one is a target that names none).
const ENVS: &[&str] = &["gnu", "musl", "msvc", "android", "eabi", "eabihf", ""];

/// The `features` predicate for `key = value`, or why it is not one. The value is as the user wrote
/// it, without a leading `!`.
pub fn predicate(key: &str, value: &str) -> Result<Predicate, QueryError> {
    let key_name = KEYS
        .iter()
        .copied()
        .find(|k| *k == key)
        .ok_or_else(|| QueryError::UnknownKey(key.to_owned()))?;
    let bad = || QueryError::BadValue {
        key: key_name,
        value: value.to_owned(),
    };
    Ok(match key_name {
        "arch" => {
            CpuArch::from_str(value).ok_or_else(bad)?;
            Predicate::Cpu(value.to_owned())
        }
        "family" => {
            if !CpuArch::FAMILIES
                .iter()
                .any(|f| f.eq_ignore_ascii_case(value))
            {
                return Err(bad());
            }
            Predicate::Family(value.to_owned())
        }
        "os" => {
            OperatingSystem::from_str(value).ok_or_else(bad)?;
            Predicate::Os(value.to_owned())
        }
        "env" => {
            if !ENVS.contains(&value) {
                return Err(bad());
            }
            Predicate::Env(value.to_owned())
        }
        "pointer_width" => {
            let bits = value
                .parse::<u32>()
                .ok()
                .filter(|w| matches!(w, 16 | 32 | 64 | 128))
                .ok_or_else(bad)?;
            Predicate::Arch(bits)
        }
        "endian" => {
            if !matches!(value, "little" | "big") {
                return Err(bad());
            }
            Predicate::Endian(value.to_owned())
        }
        // any name: a core the table does not know is still a core
        "cpu" => Predicate::Model(value.to_owned()),
        "feature" => {
            if !TargetSpec::knows_feature(value) {
                return Err(bad());
            }
            Predicate::Feature(value.to_owned())
        }
        "abi" => {
            Abi::from_str(value).ok_or_else(bad)?;
            Predicate::Abi(value.to_owned())
        }
        // `any`, or the vendor of the GPUs: `nvidia`, `amd`, `apple`, `khronos`
        "gpu" => {
            if !value.eq_ignore_ascii_case("any") {
                GpuVendor::from_name(value).ok_or_else(bad)?;
            }
            Predicate::Gpu(value.to_owned())
        }
        "gpu_feature" => {
            if !GpuInfo::knows(value) {
                return Err(bad());
            }
            Predicate::GpuFeature(value.to_owned())
        }
        // `">=8.0"`: the compute capability of an NVIDIA chip
        "compute_capability" => {
            let (cmp, major, minor) = Cmp::parse(value).ok_or_else(bad)?;
            Predicate::ComputeCapability(cmp, major, minor)
        }
        _ => unreachable!("every key is matched"),
    })
}

/// Whether the target `spec` has the property `key = value`, as the `features` predicates answer
/// it. A value starting with `!` asks the opposite (`os = "!windows"`).
pub fn evaluate(key: &str, value: &str, spec: &TargetSpec) -> Result<bool, QueryError> {
    let (negated, value) = match value.strip_prefix('!') {
        Some(rest) => (true, rest),
        None => (false, value),
    };
    let holds = PredicateContext::for_spec(spec.clone()).evaluate(&predicate(key, value)?);
    Ok(holds != negated)
}

/// The dictionary `dict` read as a query: `{arch = "aarch64", os = "linux"}`.
pub fn answer_dict(
    module: &crate::parser::ir::module::Module,
    ctx: &crate::parser::ir::context::Context,
    dict: crate::parser::ir::ids::AttrId,
    spec: &TargetSpec,
) -> Result<bool, QueryError> {
    use crate::parser::ir::attr::AttrValue;
    use std::borrow::Cow;
    let Some(AttrValue::Dict(items, _)) = ctx.get_attr(dict) else {
        return Err(QueryError::Empty);
    };
    if items.is_empty() {
        return Err(QueryError::Empty);
    }
    let text = |value: &AttrValue, key: &str| -> Result<Cow<'static, str>, QueryError> {
        match value {
            AttrValue::Str(s, _) => Ok(module.get_string(*s).into()),
            AttrValue::Int(id, _) => Ok(module
                .integer(*id)
                .map(|n| n.to_string())
                .unwrap_or_default()
                .into()),
            _ => Err(QueryError::NotAValue(key.to_owned())),
        }
    };
    let mut holds = true;
    for (key, value) in items {
        let key = module.get_string(*key);
        let value = ctx.get_attr(*value);
        // every property (and every alternative) is checked, so a mistake is found even when an
        // earlier one decides the answer
        let mut any = false;
        match value {
            Some(AttrValue::List(alternatives, _)) => {
                if alternatives.is_empty() {
                    return Err(QueryError::NotAValue(key.to_owned()));
                }
                for alternative in alternatives {
                    any |= evaluate(key, &text(alternative, key)?, spec)?;
                }
            }
            Some(value) => any = evaluate(key, &text(value, key)?, spec)?,
            None => return Err(QueryError::NotAValue(key.to_owned())),
        }
        holds &= any;
    }
    Ok(holds)
}

/// The queries of a `target.if`, one per arm, in order.
fn arms(
    module: &crate::parser::ir::module::Module,
    ctx: &crate::parser::ir::context::Context,
    op: OpId,
) -> Vec<crate::parser::ir::attr::AttrValue> {
    use crate::parser::ir::attr::AttrValue;
    let key = module.keys.arms;
    match ctx.get_attr(module.op(op).attrs) {
        Some(AttrValue::Dict(items, _)) => items
            .iter()
            .find(|(k, _)| *k == key)
            .and_then(|(_, v)| match ctx.get_attr(*v) {
                Some(AttrValue::List(values, _)) => Some(values.clone()),
                _ => None,
            })
            .unwrap_or_default(),
        _ => Vec::new(),
    }
}

/// The region of a `target.if` the target takes: that of the first query that holds, else the
/// one after the last (the `else`, which there may not be).
pub fn answer_if(
    module: &crate::parser::ir::module::Module,
    ctx: &crate::parser::ir::context::Context,
    op: OpId,
    spec: &TargetSpec,
) -> Result<usize, QueryError> {
    let arms = arms(module, ctx, op);
    // a malformed op (no query) is not answered
    if arms.is_empty() {
        return Err(QueryError::Empty);
    }
    for (i, arm) in arms.iter().enumerate() {
        if answer_dict(module, ctx, ctx.intern_attr(arm.clone()), spec)? {
            return Ok(i);
        }
    }
    Ok(arms.len())
}

fn dump_if(
    w: &mut crate::parser::ir::dumper::Writer<'_>,
    ctx: &crate::parser::ir::context::Context,
    module: &crate::parser::ir::module::Module,
    op: &crate::parser::ir::op::Op,
) -> Option<std::fmt::Result> {
    let dict = ctx.get_attr(op.attrs)?;
    let AttrValue::Dict(items, _) = dict else {
        return None;
    };
    let key = module.keys.arms;
    let (_, list) = items.iter().find(|(k, _)| *k == key)?;
    let Some(AttrValue::List(arms, _)) = ctx.get_attr(*list) else {
        return None;
    };
    if arms.is_empty() || !(arms.len()..=arms.len() + 1).contains(&op.regions.len()) {
        return None;
    }
    const YIELD: Option<&str> = Some("target.yield");
    Some((|| {
        w.write_str("target.if ")?;
        for (i, arm) in arms.iter().enumerate() {
            if i != 0 {
                w.write_str(" else if ")?;
            }
            w.write_attr_value(ctx, module, arm, true)?;
            w.write_str(" ")?;
            w.write_region_body(ctx, module, op.regions[i], false, YIELD)?;
        }
        if let Some(&other) = op.regions.get(arms.len()) {
            w.write_str(" else ")?;
            w.write_region_body(ctx, module, other, false, YIELD)?;
        }
        Ok(())
    })())
}

/// The `target = {...}` attribute of an op, if it has one: the op exists only for targets that
/// satisfy it (`func.func @f() attributes {target = {arch = "aarch64"}}`).
pub fn target_attribute(
    module: &crate::parser::ir::module::Module,
    ctx: &crate::parser::ir::context::Context,
    op: OpId,
) -> Option<crate::parser::ir::ids::AttrId> {
    use crate::parser::ir::attr::AttrValue;
    let key = module.keys.target;
    match ctx.get_attr(module.op(op).attrs)? {
        AttrValue::Dict(items, _) => items.iter().find(|(k, _)| *k == key).map(|(_, v)| *v),
        _ => None,
    }
}

/// Says what is wrong with a query that cannot be answered, and for a misspelled property or
/// value, offers the nearest one.
pub fn report_query_error(cx: &VerifyCx<'_>, op: OpId, error: QueryError) {
    use crate::parser::verify::{Severity, report_diag, with_detail};
    use dark_lang_diagnostics::errors::diganostic_error::{
        QueryBadValue, QueryEmpty, QueryNotAValue, QueryUnknownKey,
    };
    let help = describe_keys();
    let diag = match error {
        QueryError::Empty => with_detail(QueryEmpty::diag(), help),
        QueryError::NotAValue(key) => with_detail(QueryNotAValue::diag(&key), help),
        QueryError::UnknownKey(key) => {
            let nearest = crate::parser::utils::closest_match(&key, KEYS, 2).map(|(n, _)| n);
            let diag = QueryUnknownKey::diag(&key);
            let diag = match nearest {
                Some(n) => with_detail(diag, format!("did you mean `{n}`?")),
                None => diag,
            };
            with_detail(diag, help)
        }
        QueryError::BadValue { key, value } => with_detail(QueryBadValue::diag(key, &value), help),
    };
    report_diag(cx, op, Severity::Error, diag);
}

impl DialectVerify for TargetDialect {
    /// A query still here after `target-eval` cannot be answered: say why. Every query of every
    /// arm is asked, so each mistake is found.
    fn verify(&self, cx: &VerifyCx<'_>, ops: &[OpId]) {
        for &op in ops {
            if cx.module().get_string(cx.module().op(op).name) != "target.if" {
                continue;
            }
            for arm in arms(cx.module(), cx.ctx(), op) {
                let id = cx.ctx().intern_attr(arm);
                if let Err(error) = answer_dict(cx.module(), cx.ctx(), id, &cx.module().target) {
                    report_query_error(cx, op, error);
                }
            }
        }
    }
}

fn describe_keys() -> String {
    "properties and values: arch (aarch64, x86_64, riscv64, ...), family (x86, arm, riscv, ...), os (linux, macos, windows, ...), env (gnu, musl, msvc, ...), pointer_width (32, 64), endian (little, big), cpu (apple-m4, znver4, sm_90, gfx942, ...), feature (avx2, neon, sse4.2, ...), abi (sysv, aapcs, ...), gpu (any, nvidia, amd, apple, khronos), gpu_feature (tensor_cores, bf16, mfma, simdgroup_matrix, ...), compute_capability (>=8.0). A value may be a list (any of them) or start with `!` (not)".to_owned()
}

#[cfg(test)]
mod tests {
    use super::*;
    use dark_lang_features::{cpu::CpuArch, os::OperatingSystem, triple::TargetTriple};

    fn linux(arch: CpuArch) -> TargetSpec {
        TargetSpec::new(TargetTriple::new(arch, OperatingSystem::Linux))
    }

    #[test]
    fn queries_are_answered_for_the_target() {
        let arm = linux(CpuArch::AArch64);
        assert_eq!(evaluate("arch", "aarch64", &arm), Ok(true));
        assert_eq!(
            evaluate("arch", "arm64", &arm),
            Ok(true),
            "a spelling of the same architecture"
        );
        assert_eq!(evaluate("arch", "x86_64", &arm), Ok(false));
        assert_eq!(evaluate("os", "linux", &arm), Ok(true));
        assert_eq!(evaluate("os", "windows", &arm), Ok(false));
        assert_eq!(evaluate("env", "gnu", &arm), Ok(true));
        assert_eq!(evaluate("pointer_width", "64", &arm), Ok(true));
        assert_eq!(evaluate("pointer_width", "32", &arm), Ok(false));
        assert_eq!(evaluate("endian", "little", &arm), Ok(true));
        assert_eq!(evaluate("endian", "big", &linux(CpuArch::Ppc64)), Ok(true));
        assert_eq!(
            evaluate(
                "os",
                "macos",
                &TargetSpec::new(TargetTriple::new(CpuArch::AArch64, OperatingSystem::Darwin))
            ),
            Ok(true),
            "macos and darwin are one system"
        );
    }

    #[test]
    fn what_cannot_be_answered_says_why() {
        let t = linux(CpuArch::X86_64);
        assert_eq!(
            evaluate("flavour", "x", &t),
            Err(QueryError::UnknownKey("flavour".into()))
        );
        assert!(matches!(
            evaluate("arch", "x87", &t),
            Err(QueryError::BadValue { key: "arch", .. })
        ));
        assert!(matches!(
            evaluate("pointer_width", "63", &t),
            Err(QueryError::BadValue { .. })
        ));
        assert!(matches!(
            evaluate("endian", "middle", &t),
            Err(QueryError::BadValue { .. })
        ));
    }

    #[test]
    fn the_op_parses_and_prints() {
        let text = crate::testing::convert::round_trip(
            "func.func @f() {\n  target.if {arch = \"aarch64\", os = \"linux\"} {\n    \"x.y\"() : () -> ()\n  }\n  func.return\n}",
        );
        assert!(
            text.contains(r#"target.if {arch = "aarch64", os = "linux"} {"#),
            "{text}"
        );
    }

    fn spec(text: &str) -> TargetSpec {
        text.parse().unwrap()
    }

    #[test]
    fn cpu_family_feature_and_model_are_answered_for_the_target() {
        let m4 = spec("aarch64-apple-darwin:apple-m4");
        assert_eq!(evaluate("family", "arm", &m4), Ok(true));
        assert_eq!(evaluate("family", "x86", &m4), Ok(false));
        assert_eq!(evaluate("cpu", "apple-m4", &m4), Ok(true));
        assert_eq!(evaluate("feature", "neon", &m4), Ok(true));
        assert_eq!(evaluate("feature", "fp16", &m4), Ok(true));
        assert_eq!(
            evaluate("feature", "avx2", &m4),
            Ok(false),
            "the target's features, not the host's"
        );
        assert_eq!(evaluate("abi", "aapcs", &m4), Ok(true));
        let zen = spec("x86_64-unknown-linux-gnu:znver4");
        assert_eq!(evaluate("feature", "avx512bw", &zen), Ok(true));
        assert_eq!(evaluate("feature", "sse4.2", &zen), Ok(true));
        assert_eq!(evaluate("feature", "amx-tile", &zen), Ok(false));
        let plain = spec("x86_64-unknown-linux-gnu");
        assert_eq!(evaluate("feature", "avx2", &plain), Ok(false));
        // asked for by name, and taken away again
        let with = spec("x86_64-unknown-linux-gnu:generic,+avx2,-sse2");
        assert_eq!(evaluate("feature", "avx2", &with), Ok(true));
        assert_eq!(evaluate("feature", "sse2", &with), Ok(false));
        assert!(matches!(
            evaluate("feature", "flux-capacitor", &plain),
            Err(QueryError::BadValue { key: "feature", .. })
        ));
    }

    #[test]
    fn a_value_may_be_negated() {
        let linux = spec("x86_64-unknown-linux-gnu");
        assert_eq!(evaluate("os", "!windows", &linux), Ok(true));
        assert_eq!(evaluate("os", "!linux", &linux), Ok(false));
        assert_eq!(evaluate("feature", "!avx2", &linux), Ok(true));
    }

    #[test]
    fn gpu_chips_answer_for_themselves() {
        let hopper = spec("nvptx64-nvidia-cuda:sm_90");
        assert_eq!(evaluate("gpu", "nvidia", &hopper), Ok(true));
        assert_eq!(evaluate("gpu", "any", &hopper), Ok(true));
        assert_eq!(evaluate("gpu", "amd", &hopper), Ok(false));
        assert_eq!(evaluate("compute_capability", ">=8.0", &hopper), Ok(true));
        assert_eq!(evaluate("compute_capability", "<9", &hopper), Ok(false));
        assert_eq!(evaluate("compute_capability", "!=9.0", &hopper), Ok(false));
        assert_eq!(evaluate("gpu_feature", "tensor_cores", &hopper), Ok(true));
        assert_eq!(evaluate("gpu_feature", "fp8", &hopper), Ok(true));
        assert_eq!(
            evaluate("cpu", "sm_90", &hopper),
            Ok(true),
            "the chip is the cpu name"
        );
        let cpu = spec("x86_64-unknown-linux-gnu");
        assert_eq!(evaluate("gpu", "any", &cpu), Ok(false));
        assert_eq!(evaluate("gpu_feature", "tensor_cores", &cpu), Ok(false));

        let mi300 = spec("amdgcn-amd-amdhsa:gfx942");
        assert_eq!(evaluate("gpu", "amd", &mi300), Ok(true));
        assert_eq!(evaluate("gpu_feature", "mfma", &mi300), Ok(true));
        assert_eq!(evaluate("gpu_feature", "wmma", &mi300), Ok(false));

        let apple = spec("air64-apple-macosx14.0:apple9");
        assert_eq!(evaluate("gpu", "apple", &apple), Ok(true));
        assert_eq!(
            evaluate("gpu", "metal", &apple),
            Ok(true),
            "a name for the same vendor"
        );
        assert_eq!(
            evaluate("gpu_feature", "simdgroup_matrix", &apple),
            Ok(true)
        );
        assert_eq!(evaluate("gpu_feature", "hw_ray_tracing", &apple), Ok(true));
        assert_eq!(evaluate("os", "macos", &apple), Ok(true));
        assert_eq!(evaluate("family", "air", &apple), Ok(true));
        assert!(matches!(
            evaluate("gpu", "matrox", &cpu),
            Err(QueryError::BadValue { key: "gpu", .. })
        ));
        assert!(matches!(
            evaluate("compute_capability", "big", &hopper),
            Err(QueryError::BadValue { .. })
        ));
    }
}
