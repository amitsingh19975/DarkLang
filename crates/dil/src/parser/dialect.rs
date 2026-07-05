use dark_lang_features::cpu::CpuArch;

use super::{ir::context::Context, op_flags::OpFlags};

pub trait IrDialect: std::fmt::Debug + Send + Sync + 'static {
    fn name(&self) -> &'static str;

    fn match_rules(&self) -> &'static [MatchRule];

    /// Whether this dialect handles `op_name` in `ctx`.
    ///
    /// Default implementation: context-agnostic string match against `match_rules()`.
    /// Override to restrict handling to specific `ParseContext` values.
    fn matches(&self, op_name: &str, _ctx: ParseContext) -> bool {
        self.match_rules().iter().any(|rule| {
            rule.keys().iter().any(|k| match rule {
                MatchRule::Exact(_) | MatchRule::Exacts(_) => op_name == *k,
                MatchRule::Prefix(_) | MatchRule::Prefixes(_) => op_name.starts_with(k),
            })
        })
    }

    /// All valid op names this dialect exposes - used in error suggestions.
    /// Default: empty (no suggestions).
    fn valid_ops(&self) -> &'static [&'static str] {
        &[]
    }

    /// Structural hints — lets the state machine optimise without
    /// calling parse at all in some contexts.
    fn flags(&self, _name: &str) -> OpFlags {
        OpFlags::empty()
    }

    /// Called once when the dialect is registered into a `Context`.
    /// Dialects that need a per-context store should initialise it here.
    /// Default: no-op.
    fn init_store(&self, _ctx: &Context) {}

    /// This dialect as a CST op-parser, if it defines the parse hook. Dialects
    /// that parse ops override with `Some(self)`. Default: not a parser.
    fn as_cst_parser(&self) -> Option<&dyn crate::parser::cst::dialect::IrCstParser> {
        None
    }

    /// This dialect as a custom CST→IR lowering, if it overrides the generic
    /// converter. Dialects that lower their own ops return `Some(self)`.
    /// Default: use the generic conversion.
    fn as_ir_lowering(&self) -> Option<&dyn crate::parser::cst::converter::IrLowering> {
        None
    }

    /// Writes a dialect-specific IR item.
    ///
    /// Return `None` when the dialect does not provide custom syntax for this
    /// item. The IR dumper will then use its generic, round-trippable form.
    fn dump(
        &self,
        _writer: &mut crate::parser::ir::dumper::Writer<'_>,
        _ctx: &Context,
        _module: &crate::parser::ir::module::Module,
        _item: crate::parser::ir::dumper::DumpItem<'_>,
    ) -> Option<std::fmt::Result> {
        None
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MatchRule {
    /// Exact match: only "ctrl.ret" matches Ctrl::Ret.
    Exact(&'static str),

    /// Prefix match: "arith." matches all arith.* ops.
    Prefix(&'static str),

    /// Match any of multiple prefixes: one handler owns all of them
    /// e.g. ["omp.", "omp_rt."] for the OMP dialect
    Prefixes(&'static [&'static str]),

    /// Match any of multiple exact names
    /// e.g. ["call", "call.tail", "call.indirect"]
    Exacts(&'static [&'static str]),
}

impl MatchRule {
    pub fn keys(&self) -> &[&'static str] {
        match self {
            Self::Exact(k) => std::slice::from_ref(k),
            Self::Prefix(k) => std::slice::from_ref(k),
            Self::Exacts(ks) => ks,
            Self::Prefixes(ks) => ks,
        }
    }
    pub fn is_prefix(&self) -> bool {
        matches!(self, Self::Prefix(_) | Self::Prefixes(_))
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ParseContext {
    /// Top level decl
    ModuleItem,

    Op,
    /// '#name = HERE'
    AttrAlias,
    /// '!name = HERE'
    TypeAlias,
    /// '{ key = HERE }'
    AttrValue,
    /// '!' + HERE
    TypeInner,

    /// Inside an asm block
    AsmBody(CpuArch),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[repr(C)]
pub struct DialectPayload(u64);

impl DialectPayload {
    pub const INVALID: DialectPayload = DialectPayload(u64::MAX);

    pub fn new() -> Self {
        Self(0)
    }

    pub fn is_valid(&self) -> bool {
        self.0 != u64::MAX
    }

    pub fn from_i32s(a: i32, b: i32) -> Self {
        Self(u64::from_ne_bytes(
            [a.to_ne_bytes(), b.to_ne_bytes()]
                .concat()
                .try_into()
                .expect("two i32 values occupy eight bytes"),
        ))
    }

    pub fn to_i32s(self) -> (i32, i32) {
        let bytes = self.0.to_ne_bytes();
        (
            i32::from_ne_bytes(bytes[..4].try_into().unwrap()),
            i32::from_ne_bytes(bytes[4..].try_into().unwrap()),
        )
    }

    pub fn from_u32s(a: u32, b: u32) -> Self {
        Self(u64::from_ne_bytes(
            [a.to_ne_bytes(), b.to_ne_bytes()]
                .concat()
                .try_into()
                .expect("two u32 values occupy eight bytes"),
        ))
    }

    pub fn to_u32s(self) -> (u32, u32) {
        let bytes = self.0.to_ne_bytes();
        (
            u32::from_ne_bytes(bytes[..4].try_into().unwrap()),
            u32::from_ne_bytes(bytes[4..].try_into().unwrap()),
        )
    }

    /// The raw 8-byte payload.
    pub fn bits(self) -> u64 {
        self.0
    }

    /// Wrap a raw 8-byte payload.
    pub fn from_bits(bits: u64) -> Self {
        Self(bits)
    }
}
