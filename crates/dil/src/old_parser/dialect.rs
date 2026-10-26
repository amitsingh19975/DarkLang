use dark_lang_features::cpu::CpuArch;
use smallvec::SmallVec;

use super::{
    ir::{
        context::Context,
        ids::{OpId, TypeId},
        module::Module,
        op::Op,
    },
    op_flags::OpFlags,
    pass::PassDiagnostics,
};

/// Result of asking a dialect to validate an op's input types and infer outputs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum InferOutcome {
    /// The dialect accepted the current operand types and inferred its semantic
    /// output tuple. This normally maps one-to-one to SSA results; resultless
    /// terminators use it for values returned or yielded to their consumer.
    Inferred { outputs: SmallVec<[TypeId; 2]> },
    /// Some operand type is not resolved yet; retry once more types are known.
    Deferred,
    /// The operand types are invalid. The hook has already emitted its precise
    /// diagnostic via [`InferCtx::diagnostics`].
    Failed,
}

/// Everything a [`TypeInfer`] hook is allowed to see.
///
/// Deliberately *not* a `PassSession`: no rewriter, no analyses, no symbol table.
/// The engine resolves every operand to a type up front — `Ssa` from the running
/// inference, `Global` from the symbol's `FuncType`, literals from their
/// annotation — and hands the hook that positional slice. So a hook is a pure
/// typing rule plus a diagnostics channel, which both the inference pass and
/// monomorphization can supply.
pub struct InferCtx<'a> {
    /// The operation being typed (its id, for diagnostic locations).
    pub op_id: OpId,
    pub op: &'a Op,
    /// Resolved operand types, one per `op.operands`; `TypeId::INVALID` where a
    /// type is not yet known.
    pub operands: &'a [TypeId],
    pub ctx: &'a Context,
    /// Read-only, for resolving names when formatting diagnostics (field/symbol
    /// names live in the value store, not the context). Both the inference pass
    /// and monomorphization have a module, so this stays mono-reusable.
    pub module: &'a Module,
    /// Emit precise, dialect-specific type errors here (e.g. "arith.addi
    /// requires matching integer operands") instead of the generic fallback.
    pub diagnostics: &'a PassDiagnostics<'a>,
}

/// Per-op hook for dialect-owned type validation and output inference.
///
/// Return `Deferred` when a required operand type is still `INVALID`, `Failed`
/// (after emitting a diagnostic) on a type error, or `Inferred` with the op's
/// semantic output tuple.
pub trait TypeInfer: Send + Sync {
    fn infer(&self, cx: &InferCtx<'_>) -> InferOutcome;
}

/// Read-only context supplied to dialect-owned semantic verification.
/// `position` describes the structural role of the item; verification is the
/// phase, so `ParseContext` does not need a parallel set of `Verify*` variants.
pub struct VerifyCtx<'a> {
    pub position: ParseContext,
    pub op_id: OpId,
    pub op: &'a Op,
    pub module: &'a Module,
    pub ctx: &'a Context,
    pub diagnostics: &'a PassDiagnostics<'a>,
}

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

    /// Type validation and result inference for a dialect-owned op.
    ///
    /// The core pass handles fixed-point scheduling, explicit result
    /// annotations, region-yield results, and generic `type_sig.inputs` checks.
    /// Dialects return a hook here when an op has richer typing rules or can
    /// infer result types from operand types.
    fn type_infer(&self, _op_name: &str) -> Option<&dyn TypeInfer> {
        None
    }

    /// Constant-folding hooks implemented by this dialect, when available.
    ///
    /// Like [`IrDialect::type_infer`], this keeps the generic pass independent
    /// of concrete dialect types. Dialects that support folding return their
    /// shared hook implementation here.
    fn as_fold(&self) -> Option<&dyn crate::parser::passes::fold::basic::DialectFold> {
        None
    }

    /// How this dialect's region-carrying ops execute their regions, when it
    /// declares that. Default: not declared, so callers must assume the most
    /// restrictive answer.
    fn as_region_semantics(&self) -> Option<&dyn RegionSemantics> {
        None
    }

    /// Verify dialect-specific semantics after generic IR invariants have been
    /// checked. Return `false` after emitting one or more diagnostics.
    fn verify(&self, _cx: &VerifyCtx<'_>) -> bool {
        true
    }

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

    /// Register canonicalization and simplification patterns owned by this
    /// dialect. The shared rewriter remains responsible for IR consistency.
    fn populate_rewrite_patterns(
        &self,
        _patterns: &mut crate::parser::rewrite::PatternSet,
        _ctx: &Context,
    ) {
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

/// How an operation's region executes relative to the operation itself.
///
/// This is what a transform needs in order to move a definition across a region
/// boundary. Reaching-definition reasoning requires knowing whether the region
/// runs, when it runs, and how many times — questions only the owning dialect
/// can answer.
///
/// The conservative answer is [`RegionExecution::Unordered`]; a dialect that
/// does not implement [`RegionSemantics`] is treated as such.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RegionExecution {
    /// Runs exactly once, where the operation sits. A definition flows in, and a
    /// definition made inside can flow back out through the op's results.
    Once,

    /// Runs at most once, and the operation's regions are mutually exclusive
    /// alternatives (`scf.if`'s arms). A definition can still flow out, but
    /// *every* sibling region must supply one — including arms that did not
    /// modify it, which yield the incoming definition unchanged.
    ExclusiveAlternatives,

    /// May or may not run, and there is no sibling region covering the other
    /// case — a one-armed `scf.if`. A definition can flow in, but one made
    /// inside has no path on which to flow out, since the skipped case has no
    /// region to yield from.
    Conditional,

    /// Runs zero or more times (a loop body). A definition modified inside must
    /// become loop-carried — block arguments on the region plus a result on the
    /// operation — so simple flow-out is wrong here.
    Repeated,

    /// Runs at some unspecified later time: a closure body, a coroutine resume.
    /// The operation's position says nothing about when the region executes, so
    /// no definition may be assumed to have happened first.
    Deferred,

    /// The region has no dominance relation at all ([`RegionKind::Graph`]), so
    /// "the definition that reaches this use" is not a well-formed question.
    ///
    /// [`RegionKind::Graph`]: crate::parser::ir::op::RegionKind::Graph
    Unordered,
}

impl RegionExecution {
    /// Whether a definition from outside is guaranteed to have happened before
    /// the region body runs, and so may be referenced inside it.
    pub fn accepts_incoming(self) -> bool {
        matches!(
            self,
            Self::Once | Self::ExclusiveAlternatives | Self::Conditional | Self::Repeated
        )
    }

    /// Whether a definition created inside the region can be handed back to the
    /// enclosing block by growing the operation's results.
    pub fn yields_outgoing(self) -> bool {
        matches!(self, Self::Once | Self::ExclusiveAlternatives)
    }
}

/// What a graph region's def-use edges *mean* to whoever consumes it.
///
/// A graph region ([`RegionKind::Graph`]) states dependencies, not a schedule:
/// the same region can be realized three incompatible ways depending on the
/// enclosing scope, so the interpretation is *ambient* — set by an enclosing op
/// via [`RegionSemantics::graph_context`], inherited otherwise — not a property
/// of the graph op itself, which is identical in every context.
///
/// The dividing line is cycle-legality: the first two contexts *execute* (a
/// cycle is a deadlock), the third is *spatial* (a cycle is a register).
///
/// [`RegionKind::Graph`]: crate::parser::ir::op::RegionKind::Graph
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum GraphContext {
    /// Executes, ordered — a `func` body bound for the VM. Edges are
    /// happens-before; the region is topologically sorted into a linear
    /// instruction stream. A cycle has no schedule and is rejected (E094).
    /// The only context the VM path realizes today, and the default.
    #[default]
    Schedule,

    /// Executes, concurrent — a parallel executor (`gpu`, `async`). Edges are
    /// concurrency constraints only; nodes with no edge run at once, so
    /// serializing is legal-but-wrong. Lowered to fork/join. A cycle is still
    /// rejected — the region runs, it just runs in parallel.
    Concurrent,

    /// Does not execute — a spatial netlist (`hw`, `firrtl`, `handshake`).
    /// Nodes coexist as wires; there is no "when". A cycle is a register /
    /// feedback loop and is **legal**. This pass leaves the DAG intact for a
    /// backend to assign timing later.
    Structural,
}

/// A dialect's declaration of how its region-carrying operations execute.
pub trait RegionSemantics {
    /// Execution behaviour of `op`'s region at index `region`.
    fn region_execution(&self, op: &Op, region: usize, module: &Module) -> RegionExecution;

    /// The [`GraphContext`] this op imposes on every graph region nested
    /// (transitively) within it. `None` — the default — inherits the context
    /// from the enclosing scope. An op only overrides when it establishes a new
    /// execution mode (a parallel executor, a hardware module).
    fn graph_context(&self, _op: &Op, _module: &Module) -> Option<GraphContext> {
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
