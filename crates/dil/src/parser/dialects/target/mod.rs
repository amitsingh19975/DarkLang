//! The `target` dialect: questions about the target that are answered when the module is compiled.
//!
//! ```text
//! %on_arm = target.is {arch = "aarch64"}
//! %arm_linux = target.is {arch = "aarch64", os = "linux"}
//! scf.if %on_arm {
//!   asm.block aarch64 ... { ... }
//! } else {
//!   // the portable version
//! }
//! ```
//!
//! `target.is` is a boolean (`i1`) that depends on the compilation target and on nothing at run
//! time. The `target-eval` pass replaces each by an `arith.constant true` or `false`; constant
//! folding and the removal of `scf.if` branches that cannot be taken then make the branch for
//! another target disappear, with the assembly or intrinsics in it, before anything checks it.
//!
//! Each attribute is a property of the target and the value it must have; with several, all must
//! hold. The properties:
//!
//! | property | value | holds when |
//! |---|---|---|
//! | `arch` | `aarch64`, `x86_64`, `riscv64`, ... | the target's architecture is that one |
//! | `os` | `linux`, `macos`, `windows`, ... | the target's operating system is that one |
//! | `env` | `gnu`, `musl`, `msvc`, ... | the target's environment is that one |
//! | `pointer_width` | `32`, `64` | a pointer of the target has that many bits |
//! | `endian` | `little`, `big` | the target has that byte order |
//!
//! A function can name its targets itself: `func.func @f() #{target = {arch = "aarch64"}}`
//! (`#{...}` is short for `attributes {...}`). `target-eval` answers the dictionary the same way
//! and erases the function when it does not hold, so it needs no `scf.if` around it. A call to a
//! function removed that way is reported by the dialect verifier.
//!
//! An unknown property, or a value that cannot be that property's (`{arch = "x87"}`), is not
//! answered: the dialect verifier reports it, with the properties and values there are.

use dark_lang_features::{cpu::CpuArch, os::OperatingSystem, triple::TargetTriple};

use crate::parser::{
    cst::{
        dialect::{CstParserResult, IrCstParser},
        parser::Parser,
    },
    convert::dialect::{ConvertResult, IrConverter, OpConv},
    declarative::{Declarative, OpSpec, ResultSpec, TypeRule, convert, dump, parse},
    ir::{
        dialect::{dialect::IrDialect, match_rule::MatchRule},
        flags::OpFlags,
        ids::OpId,
    },
    verify::{DialectVerify, VerifyCx},
};

/// `%t = target.is {arch = "aarch64"}`
static IS: OpSpec = OpSpec {
    name: "target.is",
    operands: &[],
    results: &[ResultSpec { name: "result", ty: TypeRule::I1 }],
    format: "attr-dict",
    flags: OpFlags::PURE,
    hidden: &[],
};

#[derive(Debug, Default)]
pub struct TargetDialect;

impl Declarative for TargetDialect {
    fn spec(&self, name: &str) -> Option<&'static OpSpec> {
        (name == IS.name).then_some(&IS)
    }
}

impl IrDialect for TargetDialect {
    fn name(&self) -> &'static str {
        "target"
    }

    fn match_rules(&self) -> &'static [MatchRule] {
        &[MatchRule::Prefix("target.")]
    }

    fn valid_ops(&self) -> &'static [&'static str] {
        &["target.is"]
    }

    fn op_flags(&self, name: &str) -> OpFlags {
        self.spec(name).map_or(OpFlags::empty(), |s| s.flags)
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

    fn dump(
        &self,
        w: &mut crate::parser::ir::dumper::Writer<'_>,
        ctx: &crate::parser::ir::context::Context,
        module: &crate::parser::ir::module::Module,
        item: crate::parser::ir::dumper::DumpItem<'_>,
    ) -> Option<std::fmt::Result> {
        let crate::parser::ir::dumper::DumpItem::Operation(op) = item else { return None };
        let spec = self.spec(module.get_string(op.name))?;
        dump(w, ctx, module, op, spec)
    }
}

impl IrCstParser for TargetDialect {
    fn parse_op(&self, p: &mut Parser, name: &str) -> CstParserResult {
        match self.spec(name) {
            Some(spec) => parse(p, spec),
            None => CstParserResult::Skip,
        }
    }
}

impl IrConverter for TargetDialect {
    fn convert_op(&self, cx: &mut OpConv<'_, '_>, name: &str) -> ConvertResult {
        match self.spec(name) {
            Some(spec) => {
                convert(cx, spec);
                ConvertResult::Success
            }
            None => ConvertResult::Skip,
        }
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
    BadValue { key: &'static str, value: String },
}

/// The keys a query can ask about.
pub const KEYS: &[&str] = &["arch", "os", "env", "pointer_width", "endian"];

/// Whether the target `triple` has the property `key = value`.
pub fn evaluate(key: &str, value: &str, triple: &TargetTriple) -> Result<bool, QueryError> {
    match key {
        "arch" => CpuArch::from_str(value)
            .map(|arch| arch == triple.arch)
            .ok_or_else(|| QueryError::BadValue { key: "arch", value: value.to_owned() }),
        "os" => OperatingSystem::from_str(value)
            .map(|os| os == triple.os || (is_apple_desktop(os) && is_apple_desktop(triple.os)))
            .ok_or_else(|| QueryError::BadValue { key: "os", value: value.to_owned() }),
        "env" => {
            const ENVS: &[&str] = &["gnu", "musl", "msvc", "android", "eabi", "eabihf", ""];
            if ENVS.contains(&value) {
                Ok(triple.env.as_str() == value)
            } else {
                Err(QueryError::BadValue { key: "env", value: value.to_owned() })
            }
        }
        "pointer_width" => value
            .parse::<u32>()
            .ok()
            .filter(|w| matches!(w, 16 | 32 | 64 | 128))
            .map(|w| w == triple.pointer_width())
            .ok_or_else(|| QueryError::BadValue { key: "pointer_width", value: value.to_owned() }),
        "endian" => match value {
            "little" => Ok(triple.arch.is_little_endian()),
            "big" => Ok(!triple.arch.is_little_endian()),
            _ => Err(QueryError::BadValue { key: "endian", value: value.to_owned() }),
        },
        other => Err(QueryError::UnknownKey(other.to_owned())),
    }
}

/// `macos` and `darwin` are the same system.
fn is_apple_desktop(os: OperatingSystem) -> bool {
    matches!(os, OperatingSystem::MacOS | OperatingSystem::Darwin)
}

/// The query a `target.is` op asks, answered for `triple`: true when every property it lists
/// holds. A value may be a string or, for `pointer_width`, a number.
pub fn answer(
    module: &crate::parser::ir::module::Module,
    ctx: &crate::parser::ir::context::Context,
    op: OpId,
    triple: &TargetTriple,
) -> Result<bool, QueryError> {
    answer_dict(module, ctx, module.op(op).attrs, triple)
}

/// The dictionary `dict` read as a query: `{arch = "aarch64", os = "linux"}`.
pub fn answer_dict(
    module: &crate::parser::ir::module::Module,
    ctx: &crate::parser::ir::context::Context,
    dict: crate::parser::ir::ids::AttrId,
    triple: &TargetTriple,
) -> Result<bool, QueryError> {
    use crate::parser::ir::attr::AttrValue;
    let Some(AttrValue::Dict(items, _)) = ctx.get_attr(dict) else {
        return Err(QueryError::Empty);
    };
    if items.is_empty() {
        return Err(QueryError::Empty);
    }
    let mut holds = true;
    for (key, value) in items {
        let key = module.get_string(*key);
        let value: std::borrow::Cow<'_, str> = match ctx.get_attr(*value) {
            Some(AttrValue::Str(s, _)) => module.get_string(*s).into(),
            Some(AttrValue::Int(id, _)) => module.integer(*id).map(|n| n.to_string()).unwrap_or_default().into(),
            _ => return Err(QueryError::NotAValue(key.to_owned())),
        };
        // every property is checked, so a mistake is found even when an earlier one is false
        holds &= evaluate(key, &value, triple)?;
    }
    Ok(holds)
}

/// The `target = {...}` attribute of an op, if it has one: the op exists only for targets that
/// satisfy it (`func.func @f() attributes {target = {arch = "aarch64"}}`).
pub fn target_attribute(
    module: &crate::parser::ir::module::Module,
    ctx: &crate::parser::ir::context::Context,
    op: OpId,
) -> Option<crate::parser::ir::ids::AttrId> {
    use crate::parser::ir::attr::AttrValue;
    let key = module.intern_string("target");
    match ctx.get_attr(module.op(op).attrs)? {
        AttrValue::Dict(items, _) => items.iter().find(|(k, _)| *k == key).map(|(_, v)| *v),
        _ => None,
    }
}

/// Says what is wrong with a query that cannot be answered.
pub fn report_query_error(cx: &VerifyCx<'_>, op: OpId, error: QueryError) {
    let help = describe_keys();
    match error {
        QueryError::Empty => cx.error_with_help(
            op,
            "this target query asks nothing",
            "list what the target must be: `{arch = \"aarch64\"}`, or several, which must all hold: `{arch = \"aarch64\", os = \"linux\"}`; ".to_owned() + &help,
        ),
        QueryError::NotAValue(key) => cx.error_with_help(
            op,
            format!("the value of `{key}` must be a string (or a number for `pointer_width`)"),
            help,
        ),
        QueryError::UnknownKey(key) => cx.error_with_help(op, format!("`{key}` is not a property of the target"), help),
        QueryError::BadValue { key, value } => {
            cx.error_with_help(op, format!("`{value}` is not a value of the target property `{key}`"), help)
        }
    }
}

impl DialectVerify for TargetDialect {
    /// A query still here after `target-eval` cannot be answered: say why.
    fn verify(&self, cx: &VerifyCx<'_>, ops: &[OpId]) {
        for &op in ops {
            if cx.module().get_string(cx.module().op(op).name) != "target.is" {
                continue;
            }
            // answerable: the pass that resolves queries did not run, or this is a tool that does
            // not need it
            if let Err(error) = answer(cx.module(), cx.ctx(), op, &cx.module().target) {
                report_query_error(cx, op, error);
            }
        }
    }
}

fn describe_keys() -> String {
    "properties and values: arch (aarch64, x86_64, riscv64, ...), os (linux, macos, windows, ...), env (gnu, musl, msvc, ...), pointer_width (32, 64), endian (little, big)".to_owned()
}

#[cfg(test)]
mod tests {
    use super::*;
    use dark_lang_features::{cpu::CpuArch, os::OperatingSystem};

    fn linux(arch: CpuArch) -> TargetTriple {
        TargetTriple::new(arch, OperatingSystem::Linux)
    }

    #[test]
    fn queries_are_answered_for_the_target() {
        let arm = linux(CpuArch::AArch64);
        assert_eq!(evaluate("arch", "aarch64", &arm), Ok(true));
        assert_eq!(evaluate("arch", "arm64", &arm), Ok(true), "a spelling of the same architecture");
        assert_eq!(evaluate("arch", "x86_64", &arm), Ok(false));
        assert_eq!(evaluate("os", "linux", &arm), Ok(true));
        assert_eq!(evaluate("os", "windows", &arm), Ok(false));
        assert_eq!(evaluate("env", "gnu", &arm), Ok(true));
        assert_eq!(evaluate("pointer_width", "64", &arm), Ok(true));
        assert_eq!(evaluate("pointer_width", "32", &arm), Ok(false));
        assert_eq!(evaluate("endian", "little", &arm), Ok(true));
        assert_eq!(evaluate("endian", "big", &linux(CpuArch::Ppc64)), Ok(true));
        assert_eq!(
            evaluate("os", "macos", &TargetTriple::new(CpuArch::AArch64, OperatingSystem::Darwin)),
            Ok(true),
            "macos and darwin are one system"
        );
    }

    #[test]
    fn what_cannot_be_answered_says_why() {
        let t = linux(CpuArch::X86_64);
        assert_eq!(evaluate("flavour", "x", &t), Err(QueryError::UnknownKey("flavour".into())));
        assert!(matches!(evaluate("arch", "x87", &t), Err(QueryError::BadValue { key: "arch", .. })));
        assert!(matches!(evaluate("pointer_width", "63", &t), Err(QueryError::BadValue { .. })));
        assert!(matches!(evaluate("endian", "middle", &t), Err(QueryError::BadValue { .. })));
    }

    #[test]
    fn the_op_parses_and_prints() {
        let text = crate::testing::convert::round_trip(
            "func.func @f() -> i1 {\n  %t = target.is {arch = \"aarch64\", os = \"linux\"}\n  func.return %t : i1\n}",
        );
        assert!(text.contains(r#"%t = target.is {arch = "aarch64", os = "linux"}"#), "{text}");
    }
}
