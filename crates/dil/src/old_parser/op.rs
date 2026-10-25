use std::{cell::RefCell, sync::Arc};

use ahash::AHashMap;
use dark_lang_adt::radix_trie::RadixTrie;
use dark_lang_common::{lexer::token_buffer::TokenIndex, value_store::IdentifierId};
use dark_lang_diagnostics::emitter::Emitter;
use smallvec::SmallVec;

use crate::lexer::tokens::IrTokenKind;

use super::{
    ir::{
        block::Op,
        context::Context,
        dumper::Writer,
        ids::{TypeId, ValueId},
        module::IrModule,
        operand::IrOperand,
    },
    ir_op_conv::IrDialectConverter,
    state::{Parser, State},
};

// ── Dialect type-inference hook ───────────────────────────────────────────────

/// Result returned by a dialect's type-inference hook.
#[derive(Debug)]
pub enum InferResult {
    /// Result types were inferred — store these.
    Inferred(SmallVec<[TypeId; 1]>),
    /// Operand types not yet resolved — retry on next fixed-point iteration.
    Deferred,
    /// Inference failed — error already emitted, do not retry.
    Failed,
}

/// Per-op hook for inferring result types from operand types.
///
/// Returned by `IrDialect::get_type_infer`. Implementations are typically
/// zero-sized structs stored as `'static` references so no allocation occurs.
pub trait IrTypeInfer: Send + Sync {
    /// Given the resolved types of SSA operands, infer result types.
    ///
    /// `operand_types` contains one entry per `IrOperand::Ssa` in `op.operands`,
    /// in order. Non-SSA operands (immediates, labels) are excluded.
    fn infer(
        &self,
        op: &Op,
        module: &IrModule,
        operand_types: &[TypeId],
        ctx: &Context,
        emitter: &Emitter<'_, TokenIndex>,
    ) -> InferResult;
}

// ── ParseContext ───────────────────────────────────────────────────────────────

/// Where in the grammar a dialect is being asked to parse.
///
/// Passed to both `IrDialect::matches` and `IrCstParser::parse` so dialects
/// can restrict themselves to specific grammatical positions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ParseContext {
    /// A declaration-shaped top-level item with bespoke syntax (not generic op
    /// form): `func.def`, `memref.global`, `module @name { }`.
    ModuleItem,

    /// An op in generic form — `%r = dialect.op operands : types` — anywhere ops
    /// live: a `^block:` body OR module level. Scope (module vs block) does not
    /// change parsing; it's a verification concern, decided by the container.
    Op,

    /// RHS of a `#name = HERE` attribute alias definition.
    /// e.g. `dense<[1,2,3]>`, `#llvm.tbaa_root<"custom">`
    AttrAlias,

    /// RHS of a `!name = HERE` type alias definition.
    /// Full type expressions allowed, including CT calls.
    TypeAlias,

    /// A value inside `{ key = HERE }` in an attr dict.
    /// e.g. `dense<...>`, `affine.map<...>`, `42`, `"str"`
    AttrValue,

    /// After `!` in a type position.
    /// e.g. `!llvm.ptr`, `!gpu.async.token`, `!@Slice(%T)`
    TypeInner,

    /// Inside an `asm.block` body of the given target arch. Bare mnemonics
    /// (`add`, `ldr`) dispatch to that arch's dialect (no `arm64.` prefix).
    AsmBody(dark_lang_features::cpu::CpuArch),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MatchRule {
    /// Exact match — only "ctrl.ret" matches Ctrl::Ret.
    Exact(&'static str),

    /// Prefix match — "arith." matches all arith.* ops.
    /// The handler receives the full name and dispatches internally.
    Prefix(&'static str),

    /// Match any of multiple prefixes — one handler owns all of them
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

bitflags::bitflags! {
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Hash)]
    pub struct OpFlags: u32 {
        // ── Structural ────────────────────────────────────────────────────────
        /// Op has one or more SsaCfg regions: { ^entry: ... }
        const HAS_REGION          = 1 << 0;
        /// Op has a type signature: : (!T, !U) -> !V
        const HAS_TYPE_SIG        = 1 << 1;
        /// Op has an attr dict: { key = val }
        const HAS_ATTR_DICT       = 1 << 2;
        /// Op is a block terminator — must be last in its block.
        const IS_TERMINATOR       = 1 << 3;
        /// Op has no observable side effects — may be freely reordered/DCE'd.
        /// Implies !MAY_LOAD && !MAY_STORE && !WRITES_FLAGS && !IS_CALL &&
        ///          !IS_TRAP && !MAY_RAISE_FP_EXC.
        const PURE                = 1 << 4;
        /// Op takes variadic operands.
        const VARIADIC            = 1 << 5;
        /// Op is a phi node.
        const PHI                 = 1 << 6;
        /// Op never returns to any continuation (trap / diverge / unreachable).
        /// Distinct from IS_RETURN — `ret` returns to caller, not NORETURN.
        const NORETURN            = 1 << 7;
        /// Op has one or more Graph regions (no dominance, dataflow).
        const HAS_GRAPH_REGION    = 1 << 8;
        /// Op has one or more Callable regions (first-class function body).
        const HAS_CALLABLE_REGION = 1 << 9;

        // ── Memory ────────────────────────────────────────────────────────────
        /// Op may read from memory.
        /// Essential for alias analysis, LICM, and instruction scheduling.
        const MAY_LOAD            = 1 << 10;
        /// Op may write to memory.
        /// Essential for alias analysis, store-to-load forwarding, scheduling.
        const MAY_STORE           = 1 << 11;

        // ── Control flow ──────────────────────────────────────────────────────
        /// Op is a function call — transfers control and returns.
        const IS_CALL             = 1 << 12;
        /// Op is a branch (conditional or unconditional) to another block.
        const IS_BRANCH           = 1 << 13;
        /// Op is a function return — transfers control back to caller.
        const IS_RETURN           = 1 << 14;
        /// Op is an indirect branch — target computed at runtime (br x1, jalr, …).
        const IS_INDIRECT_BRANCH  = 1 << 15;

        // ── Side effects ──────────────────────────────────────────────────────
        /// Op implicitly writes a condition-flag register (NZCV, EFLAGS, CPSR).
        /// Covers both pure-comparison ops (`cmp`, `tst`) and flag-setting
        /// arithmetic (`adds`, `subs`, `ands`, …).
        const WRITES_FLAGS        = 1 << 16;
        /// Op is a trap, syscall, or undefined-behaviour instruction.
        /// Control never reaches the next op — implies IS_TERMINATOR | NORETURN.
        const IS_TRAP             = 1 << 17;
        /// Op may raise an IEEE 754 floating-point exception
        /// (invalid operand, division by zero, overflow, …).
        const MAY_RAISE_FP_EXC   = 1 << 18;

        // ── Optimisation hints ────────────────────────────────────────────────
        /// Op's source operands may be swapped without changing semantics
        /// (e.g. `add x0, x1, x2` ↔ `add x0, x2, x1`).
        /// Used by canonicalisation and instruction-selection passes.
        const IS_COMMUTABLE       = 1 << 19;

        // ── Scoping ─────────────────────────────────────────────────────────────
        /// Op is `IsolatedFromAbove`: SSA values defined in enclosing regions are
        /// NOT visible inside this op's regions (the function boundary). Used by
        /// SSA-scope verification, pass nesting, parallel scheduling, and to stop
        /// code motion / hoisting at the boundary.
        const ISOLATED_FROM_ABOVE = 1 << 20;

        /// Op is a region-result terminator — hands values to the **enclosing
        /// op** (loop iter-args, `scf.if` merge, comptime-region result), NOT to
        /// a caller. Distinct from IS_RETURN: yield → parent op, ret → function
        /// caller. Operands must match the enclosing op's result types.
        const IS_YIELD            = 1 << 21;

        /// Op defines a **symbol scope** (MLIR `SymbolTable`): its region holds
        /// named `IS_SYMBOL` children keyed by `Op::sym_name`. Lookup walks up to
        /// the nearest `IS_SYMBOL_TABLE` ancestor; inner shadows outer. Set on the
        /// root `builtin.module` and nested `module` ops — NOT on every region.
        const IS_SYMBOL_TABLE     = 1 << 22;

        /// Op **is a symbol**: name-addressable (`@name`) within its enclosing
        /// `IS_SYMBOL_TABLE`. Name lives in `Op::sym_name`. Set per-dialect by any
        /// op that declares a symbol (`func.def`, global ops, nested `module`).
        const IS_SYMBOL           = 1 << 23;

        /// Op has an inline-assembly region (`asm.block`): physical-register
        /// machine code, not SSA. Region becomes `RegionKind::Asm`.
        const HAS_ASM_REGION      = 1 << 24;
    }
}

impl OpFlags {
    /// Effects that make an op unsafe to erase even when none of its results are
    /// used — stores, calls, traps, flag writes, FP exceptions, and anything
    /// control-flow (terminators/branches/returns/noreturn). A loitering `MAY_LOAD`
    /// is *not* here: a load whose result is dead is removable. The greedy DCE
    /// predicate is "no `SIDE_EFFECTING` flag AND no live results".
    pub const SIDE_EFFECTING: OpFlags = OpFlags::MAY_STORE
        .union(OpFlags::IS_CALL)
        .union(OpFlags::IS_TRAP)
        .union(OpFlags::WRITES_FLAGS)
        .union(OpFlags::MAY_RAISE_FP_EXC)
        .union(OpFlags::IS_TERMINATOR)
        .union(OpFlags::IS_BRANCH)
        .union(OpFlags::IS_RETURN)
        .union(OpFlags::IS_INDIRECT_BRANCH)
        .union(OpFlags::NORETURN);
}

impl std::fmt::Display for OpFlags {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if self.is_empty() {
            return f.write_str("none");
        }

        const NAMES: &[(OpFlags, &str)] = &[
            (OpFlags::HAS_REGION, "has_region"),
            (OpFlags::HAS_GRAPH_REGION, "has_graph_region"),
            (OpFlags::HAS_CALLABLE_REGION, "has_callable_region"),
            (OpFlags::HAS_TYPE_SIG, "has_type_sig"),
            (OpFlags::HAS_ATTR_DICT, "has_attr_dict"),
            (OpFlags::IS_TERMINATOR, "is_terminator"),
            (OpFlags::PURE, "pure"),
            (OpFlags::VARIADIC, "variadic"),
            (OpFlags::PHI, "phi"),
            (OpFlags::NORETURN, "noreturn"),
            (OpFlags::MAY_LOAD, "may_load"),
            (OpFlags::MAY_STORE, "may_store"),
            (OpFlags::IS_CALL, "is_call"),
            (OpFlags::IS_BRANCH, "is_branch"),
            (OpFlags::IS_RETURN, "is_return"),
            (OpFlags::IS_INDIRECT_BRANCH, "is_indirect_branch"),
            (OpFlags::WRITES_FLAGS, "writes_flags"),
            (OpFlags::IS_TRAP, "is_trap"),
            (OpFlags::MAY_RAISE_FP_EXC, "may_raise_fp_exc"),
            (OpFlags::IS_COMMUTABLE, "is_commutable"),
            (OpFlags::ISOLATED_FROM_ABOVE, "isolated_from_above"),
            (OpFlags::IS_YIELD, "is_yield"),
            (OpFlags::IS_SYMBOL_TABLE, "is_symbol_table"),
            (OpFlags::IS_SYMBOL, "is_symbol"),
        ];

        let mut first = true;
        for &(flag, name) in NAMES {
            if self.contains(flag) {
                if !first {
                    f.write_str(" | ")?;
                }
                f.write_str(name)?;
                first = false;
            }
        }
        Ok(())
    }
}

pub struct CallInterface {
    /// Indices into `op.operands` that are call arguments (excl. callee).
    pub callee: CallTarget,

    // returns: read from op.results' types or op.type_sig.outputs
    pub arg_operands: SmallVec<[usize; 4]>,
}

pub enum CallTarget {
    Direct(IdentifierId), // `@callee` / `@a::b` — resolve via symbol table
    Indirect(ValueId),    // `func.call_indirect %f` — sig from %f's FuncType
}

impl CallInterface {
    /// Decode a generic-form call op: `operands[0]` = callee (`@g` → Direct,
    /// `%v` → Indirect); the remaining **SSA** operands are arguments. Non-SSA
    /// trailing operands (e.g. `llvm.invoke`'s `^normal`/`^unwind` block refs)
    /// are skipped. Shared by every dialect whose call lowers to this shape.
    pub fn from_generic(op: &Op) -> Option<Self> {
        let callee = match op.operands.first()? {
            IrOperand::Global(n) => CallTarget::Direct(*n),
            IrOperand::Ssa(v) => CallTarget::Indirect(*v),
            _ => return None,
        };
        let arg_operands = op
            .operands
            .iter()
            .enumerate()
            .skip(1)
            .filter(|(_, o)| matches!(o, IrOperand::Ssa(_)))
            .map(|(i, _)| i)
            .collect();
        Some(Self {
            callee,
            arg_operands,
        })
    }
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

    /// All valid op names this dialect exposes — used in error suggestions.
    /// Default: empty (no suggestions).
    fn valid_ops(&self) -> &'static [&'static str] {
        &[]
    }

    /// Structural hints — lets the state machine optimise without
    /// calling parse at all in some contexts.
    fn flags(&self, _name: &str) -> OpFlags {
        OpFlags::empty()
    }

    fn get_cst_parser(&self) -> Option<&dyn IrCstParser> {
        None
    }

    fn get_ir_converter(&self) -> Option<&dyn IrDialectConverter> {
        None
    }

    /// Return a type-inference hook for `op_name`, or `None` if the dialect
    /// cannot infer result types for that op without explicit annotation.
    ///
    /// Implementations should return `'static` references to zero-sized
    /// structs to avoid allocation on every call.
    fn get_type_infer(&self, _op_name: &str) -> Option<&'static dyn IrTypeInfer> {
        None
    }

    /// Comptime lowering: map this op to its `vm` opcode, or `None` to leave it
    /// unchanged. Called by the vm-lowering pass on `#const` (comptime) function
    /// bodies — the result swaps the op in place (`OpDetail::Vm`, `vm.*` name,
    /// vm flags); operands/results/type_sig are untouched. Given the whole op +
    /// module + ctx so a dialect can consult operand types (e.g. to pick a
    /// fast-vs-bignum variant) — though most mappings key only on the op name.
    /// Default: not vm-lowerable.
    fn to_vm(
        &self,
        _op: &crate::old_parser::ir::block::Op,
        _module: &crate::old_parser::ir::module::IrModule,
        _ctx: &crate::old_parser::ir::context::Context,
    ) -> Option<crate::old_parser::ops::vm::VmOp> {
        None
    }

    /// If `op_name` (e.g. `"union.def"`) is a nominal-aggregate type definition
    /// this dialect owns, return its `AggregateKind`. The core type-alias parser
    /// consults this — instead of hardcoding `struct`/`union` — to decide
    /// whether `!Name(...) = <op> { ... }` is an aggregate def, and the
    /// converter uses it to set the kind. Default: not an aggregate.
    fn aggregate_kind(&self, _op_name: &str) -> Option<crate::old_parser::ir::block::AggregateKind> {
        None
    }

    /// For a dialect-defined type (`IrType::Dialect`) this dialect owns: does a
    /// value live behind a pointer/descriptor — i.e. is it **indirection** that
    /// breaks size-recursion? (The core `IrType::is_indirection` covers built-in
    /// types; this is its dialect-type counterpart, consulted by the alias /
    /// recursion pass.) Default: not indirection (opaque inline leaf).
    fn type_is_indirection(&self, _ty: &crate::old_parser::ir::types::IrType) -> bool {
        false
    }

    /// Inner types a dialect-defined type references (the dialect decodes its
    /// own `payload`), so the recursion/alias pass can descend into them.
    /// Default: none (opaque leaf — no reachable inner types).
    fn type_inner_types(
        &self,
        _ty: &crate::old_parser::ir::types::IrType,
    ) -> Vec<crate::old_parser::ir::ids::TypeId> {
        Vec::new()
    }

    /// MLIR `CallOpInterface` analog. If `op` is a call this dialect owns, decode
    /// it into callee + arg-operand indices. Lets call-check stay
    /// dialect-agnostic: filter on `IS_CALL`, then ask the owning dialect.
    /// `module` is needed to resolve `op.op_name` to a string. Default: not a call.
    fn call_info(
        &self,
        _module: &crate::old_parser::ir::module::IrModule,
        _op: &Op,
    ) -> Option<CallInterface> {
        None
    }

    /// Dialect-specific structural verification for one of this dialect's ops
    /// (e.g. struct/union accessor field/member checks). Called by the verify
    /// pass for every op. Emit diagnostics and bump `errors`. Default: no checks.
    fn verify_op(
        &self,
        _op: &Op,
        _module: &crate::old_parser::ir::module::IrModule,
        _ctx: &Context,
        _emitter: &Emitter<'_, TokenIndex>,
        _errors: &mut usize,
    ) {
    }

    /// Called once when the dialect is registered into a `Context`.
    /// Dialects that need a per-context store should initialise it here.
    /// Default: no-op.
    fn init_store(&self, _ctx: &Context) {}

    fn dump_alias(
        &self,
        writer: &mut Writer<'_, '_>,
        ctx: &Context,
        module: &IrModule,
        kind: &str,
        payload: u64,
    ) -> std::fmt::Result {
        writer.write_generic_alias_value(ctx, module, kind, payload)
    }

    fn dump_op(
        &self,
        writer: &mut Writer<'_, '_>,
        ctx: &Context,
        module: &IrModule,
        op: &Op,
    ) -> std::fmt::Result {
        writer.write_generic_op(ctx, module, op)
    }

    fn dump_ty(
        &self,
        writer: &mut Writer<'_, '_>,
        ctx: &Context,
        module: &IrModule,
        kind: &str,
        payload: u64,
    ) -> std::fmt::Result {
        writer.write_generic_type_inner(ctx, module, kind, payload)
    }

    fn dump_attr_value(
        &self,
        writer: &mut Writer<'_, '_>,
        ctx: &Context,
        module: &IrModule,
        kind: &str,
        payload: u64,
    ) -> std::fmt::Result {
        writer.write_generic_attr_value(ctx, module, kind, payload)
    }
}

pub trait IrCstParser: IrDialect {
    /// Parse the current grammar position described by `ctx`.
    ///
    /// The parser position is AFTER the op/attr/type name has been consumed by
    /// the state machine.  Use `p.current_op_name()` to retrieve the name.
    ///
    /// Returns `true` if handled successfully, `false` on error (caller
    /// may then attempt recovery).
    fn parse(&self, p: &mut Parser, ctx: ParseContext, e: &Emitter<'_, TokenIndex>) -> bool;

    /// Consume optional tail tokens after the op-specific body, then close
    /// the `OpBody` node.
    ///
    /// Each boolean flag says whether this op *can* carry that construct.
    /// Annotations (`!meta`, `#loc`) are always checked regardless of flags.
    ///
    /// Call at the end of `parse()` instead of pushing `GenericOpTail`.
    fn parse_tail(
        &self,
        p: &mut Parser,
        has_type_sig: bool,
        has_regions: bool,
        e: &Emitter<'_, TokenIndex>,
    ) {
        let mut type_sig_remaining = has_type_sig;
        loop {
            // Attr dict: `{ key = val }` or `#{ key = val }` — always checked
            if p.at_attr_dict() {
                p.parse_native(State::AttrDict, e);
                continue;
            }
            // Type sig: : T  or  : (T, T) -> T  (only once)
            if type_sig_remaining && p.at(IrTokenKind::Colon) {
                p.parse_native(State::GenericOpTypeSig, e);
                type_sig_remaining = false;
                continue;
            }
            // #loc(...)
            if p.at(IrTokenKind::Hash) && p.peek_text_at(1) == "loc" {
                p.parse_native(State::LocAnnot, e);
                continue;
            }
            // Region: { ^label: ... }  or  #graph { }  or  #callable { }
            if has_regions {
                if p.at(IrTokenKind::LBrace) && !p.at_attr_dict() {
                    p.parse_native(State::GenericOpRegions, e);
                    continue;
                }
                if p.at(IrTokenKind::Hash)
                    && matches!(p.peek_text_at(1).as_ref(), "graph" | "callable")
                {
                    p.parse_native(State::GenericOpRegions, e);
                    continue;
                }
            }
            break;
        }
        p.eat_semi();
        p.close_and_add_child(); // OpBody
    }
}

pub type ArcDialect = Arc<dyn IrDialect + Send + Sync>;

#[derive(Debug)]
pub struct DialectRegistry {
    /// All registered dialects in insertion order.
    dialects: Vec<ArcDialect>,

    /// RadixTrie for O(prefix-length) cold lookup.
    op_trie: RadixTrie<usize>,

    /// Cache: interned op name string → handler index.
    /// Populated on first lookup — O(1) on subsequent calls.
    /// Context is NOT included in the cache key; `matches(name, ctx)` is
    /// re-checked on each call to handle context-sensitive overrides.
    op_cache: RefCell<AHashMap<String, Option<usize>>>,
}

impl DialectRegistry {
    pub fn new() -> Self {
        Self {
            dialects: Vec::new(),
            op_trie: RadixTrie::new(),
            op_cache: Default::default(),
        }
    }

    pub fn register(&mut self, handler: ArcDialect) {
        let idx = self.dialects.len();

        for rule in handler.match_rules() {
            for &key in rule.keys() {
                self.op_trie.insert_str(key, idx);
            }
        }

        self.dialects.push(handler);
        self.op_cache.borrow_mut().clear();
    }

    pub fn register_all(&mut self, handlers: Vec<ArcDialect>) {
        for h in handlers {
            self.register(h);
        }
    }

    pub fn drain(&mut self) -> Vec<ArcDialect> {
        self.op_trie = RadixTrie::new();
        self.op_cache.borrow_mut().clear();
        std::mem::take(&mut self.dialects)
    }

    /// Look up a dialect by op name and parse context.
    ///
    /// Uses the trie for O(prefix-length) candidate narrowing, then checks
    /// `dialect.matches(name, ctx)` for context filtering.
    pub fn lookup(&self, op_name: &str, ctx: ParseContext) -> Option<ArcDialect> {
        // Strip leading sigils (`#` for attrs, `!` for types) — always trimmed
        // before dialect lookup regardless of context.
        let op_name = op_name.trim_start_matches(['#', '!']);
        // Check cache — but re-validate ctx since cache ignores it
        {
            if let Some(&cached_idx) = self.op_cache.borrow().get(op_name) {
                if let Some(i) = cached_idx {
                    let d = &self.dialects[i];
                    if d.matches(op_name, ctx) {
                        return Some(d.clone());
                    }
                    // Cached dialect doesn't match this ctx — fall through to full search
                } else {
                    // Cached as "no dialect" — still re-check with ctx in case a different
                    // dialect handles this context (rare but correct)
                }
            }
        }

        let mut buf = SmallVec::new();
        for &id in self.op_trie.longest_prefix_str(op_name, &mut buf) {
            let handler = self.dialects[id as usize].clone();
            if handler.matches(op_name, ctx) {
                self.op_cache
                    .borrow_mut()
                    .insert(op_name.to_string(), Some(id));
                return Some(handler);
            }
        }

        self.op_cache.borrow_mut().insert(op_name.to_string(), None);
        None
    }

    /// Linear scan: find first dialect that matches `name` in `ctx`.
    ///
    /// Used as fallback when a name-based trie lookup is insufficient
    /// (e.g. attr values, type inner, where the name is a keyword not in trie).
    pub fn scan_for_handler(&self, name: &str, ctx: ParseContext) -> Option<ArcDialect> {
        let name = name.trim_start_matches(['#', '!']);
        self.dialects
            .iter()
            .find(|d| d.matches(name, ctx))
            .map(Arc::clone)
    }

    pub fn find_dialect(&self, dialect_name: &str) -> Option<ArcDialect> {
        self.dialects
            .iter()
            .find(|d| d.name() == dialect_name)
            .cloned()
    }

    // == Converter lookups

    pub fn find_converter(&self, dialect_name: &str) -> Option<&dyn IrDialectConverter> {
        self.dialects
            .iter()
            .find(|d| d.name() == dialect_name)
            .and_then(|d| d.get_ir_converter())
    }

    pub fn all_converters(&self) -> impl Iterator<Item = &dyn IrDialectConverter> {
        self.dialects.iter().filter_map(|d| d.get_ir_converter())
    }

    pub fn len(&self) -> usize {
        self.dialects.len()
    }
    pub fn is_empty(&self) -> bool {
        self.dialects.is_empty()
    }
}

impl Default for DialectRegistry {
    fn default() -> Self {
        Self::new()
    }
}
