use crate::parser::ir::context::Context;

use super::match_rule::MatchRule;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ParseContext {
    /// An op name: resolves the dialect whose `parse_op` owns the custom syntax
    OpBody,

    /// `#name = HERE`
    AttrAlias,

    /// { key = HERE }
    AttrValue,

    /// '!' + HERE
    TypeInner,
}

/// What a dialect type is for what runs here (see [`IrDialect::builtin_type`]).
pub enum Builtin {
    /// A type that already exists (`!async.value<f32>` is the `f32`).
    Of(crate::parser::ir::ids::TypeId),
    New(crate::parser::ir::types::Type),
    /// A buffer of no dimensions that holds one value of this type (`!async.group` is a counter).
    Cell(crate::parser::ir::types::Type),
    /// A struct whose fields have no names but their positions (`!llvm.struct<(i32, f32)>`).
    Tuple(Vec<crate::parser::ir::ids::TypeId>),
    /// A fixed number of elements of one type (`!llvm.array<4 x i32>`).
    Array(crate::parser::ir::ids::TypeId, u64),
    /// A tensor of `index` of unknown length (`!shape.shape` is an extent tensor).
    Extents,
    /// A tensor of `index` of this length (`!tosa.shape<4>`).
    IndexTensor(u64),
    /// A buffer of these sizes of this element (`!emitc.array<2x3xi32>`).
    Shaped(crate::parser::ir::types::Type, Vec<u64>),
}

pub trait IrDialect: std::fmt::Debug + Send + Sync + 'static {
    fn name(&self) -> &'static str;
    fn match_rules(&self) -> &'static [MatchRule];

    /// The version of the dialect: how its ops are named and what attributes they have. It goes up when that changes in a way that a `.dilm` file written
    /// before could not be read as it is; an upgrader (`dilm::UpgraderRegistry`) for the version it leaves says how to read such a file.
    fn version(&self) -> u32 {
        1
    }

    /// The oldest version of the dialect whose files are read as they are. A version that only adds (an op, an attribute) does not break a file made
    /// before it, so it leaves this where it was; one that renames or removes sets it to its own number, and the files of the versions before need an
    /// upgrader for each step up to it. At most [`IrDialect::version`], which is the default (every bump is a break).
    fn compatible_from(&self) -> u32 {
        self.version()
    }

    /// This method tells the parser if the op can be handled by this
    /// dialect or not.
    fn matches(&self, op: &str, _ctx: ParseContext) -> bool {
        self.match_rules().iter().any(|rule| {
            rule.keys().iter().any(|k| match rule {
                MatchRule::Exact(_) | MatchRule::Exacts(_) => op == *k,
                MatchRule::Prefix(_) | MatchRule::Prefixes(_) => op.starts_with(k),
            })
        })
    }

    /// Properties of op `name` that the core needs without knowing the dialect: whether it
    /// owns a symbol table, is isolated from above, and so on. Applied to every op of the
    /// dialect, whichever syntax it is written in.
    fn op_flags(&self, _name: &str) -> crate::parser::ir::flags::OpFlags {
        crate::parser::ir::flags::OpFlags::empty()
    }

    /// What `op` is equal to, when its operands decide it: one of them (`x + 0` is `x`) or an integer constant
    /// (`x - x` is `0`). Only for an op with one result and no effect: `gvn` replaces the result. The dialect
    /// decides what an identity is, because it knows the semantics (`x * 1` is `x` for integers, not for a float
    /// that may be NaN).
    fn identity(
        &self,
        _m: &crate::parser::rewrite::Matchers<'_>,
        _op: crate::parser::ir::ids::OpId,
    ) -> Option<Identity> {
        None
    }

    /// All the valid ops this dialect can handle.
    fn valid_ops(&self) -> &'static [&'static str] {
        &[]
    }

    /// Unique fixed dialect ID for packed [`DialectOpId`](super::op_id::DialectOpId) encoding (`0` = dynamic/custom).
    fn op_dialect_id(&self) -> u16 {
        0
    }

    /// Static op name table indexed by 1-based `op_id` (`1..=len`).
    fn op_names(&self) -> &'static [&'static str] {
        &[]
    }

    /// Resolves a full op name (e.g. `"arith.addi"`) owned by this dialect to its packed `DialectOpId`.
    fn lookup_op(&self, _name: &str) -> super::op_id::DialectOpId {
        super::op_id::DialectOpId::CUSTOM
    }

    fn init_store(&self, _ctx: &Context) {}

    fn dump(
        &self,
        _writer: &mut crate::parser::ir::dumper::Writer<'_>,
        _ctx: &Context,
        _module: &crate::parser::ir::module::Module,
        _item: crate::parser::ir::dumper::DumpItem<'_>,
    ) -> Option<std::fmt::Result> {
        None
    }

    fn as_cst_parser(&self) -> Option<&dyn crate::parser::cst::dialect::IrCstParser> {
        None
    }

    /// The part of the dialect that builds IR from the CST of its custom-syntax ops.
    fn as_converter(&self) -> Option<&dyn crate::parser::convert::dialect::IrConverter> {
        None
    }

    /// How the dialect reports the symbols its ops refer to when they are not in attributes (see
    /// [`SymbolRefs`](crate::parser::ir::symbols::SymbolRefs)). Called by the symbol analysis once
    /// per op of the dialect.
    /// How the dialect checks its own ops once everything else has been checked and the target is
    /// settled (see [`DialectVerify`](crate::parser::verify::DialectVerify)).
    /// The dialect types that are builtin ones for what runs here: `!async.value<f32>` is an `f32`, `!async.token` an `i1`. They are read as
    /// [`Self::builtin_type`] says.
    fn builtin_types(&self) -> &'static [&'static str] {
        &[]
    }

    /// The type that the dialect type `name` (one of [`Self::builtin_types`]) is, given the types written in its `<…>` and the text of what is written there (without spaces).
    fn builtin_type(
        &self,
        _name: &str,
        _params: &[crate::parser::ir::ids::TypeId],
        _text: &str,
    ) -> Option<Builtin> {
        None
    }

    fn as_verifier(&self) -> Option<&dyn crate::parser::verify::DialectVerify> {
        None
    }

    /// Optional LSP participation hooks (hover docs, completions, signature help, inlay hints,
    /// code actions, and semantic tokens) for this dialect.
    fn as_lsp(&self) -> Option<&dyn super::lsp::DialectLsp> {
        None
    }

    /// The declarative description of an op of this dialect (see `parser::declarative`), if it has
    /// one: its operand constraints and how its result types follow from its operand types.
    fn op_spec(&self, _name: &str) -> Option<&'static crate::parser::declarative::OpSpec> {
        None
    }

    /// The dialects this one can be lowered into, the one to prefer first; empty when it is not
    /// lowered (its ops are what a backend takes). The `lower` pass lowers every dialect that
    /// names one here, over and over, until no op of such a dialect is left: what `scf` lowers
    /// to may itself be lowered further.
    fn lowers_to(&self) -> &'static [&'static str] {
        &[]
    }

    /// The ops of a dialect that has a lowering which no lowering of it removes: a backend takes
    /// them (`memref.alloca` is a place in a frame, `memref.dim` reads a descriptor). The `lower`
    /// pass does not count them as left over.
    fn backend_ops(&self) -> &'static [&'static str] {
        &[]
    }

    /// Adds to `patterns` the rewrites that turn this dialect's ops into ops of dialect `to` (one
    /// of [`Self::lowers_to`]). Returns false when the dialect does not lower to `to`. Each
    /// pattern removes the op it is rooted at.
    fn lowering_patterns(
        &self,
        _to: &str,
        _patterns: &mut crate::parser::rewrite::PatternSet,
    ) -> bool {
        false
    }

    // ── lowering for the JIT (MLIR) ─────────────────────────────────────────────────────────────────────────────
    // `lowers_to` / `lowering_patterns` above are the lowering for the VM. The JIT takes the IR as it is and hands it to MLIR, so
    // a dialect says here how its ops (and the types it owns) become what MLIR has: the two lowerings are independent, and a
    // dialect may have either, both or neither.

    /// The ops of this dialect that MLIR has: they cross to MLIR as they are (with the attributes of [`Self::mlir_op_attrs`]). An op of the
    /// dialect that is not listed (ours, such as `memref.field`) must have been lowered by `Self::lower_to_mlir` or by the normal lowering
    /// before the module is built, and one left is reported. Empty for a dialect MLIR does not have.
    /// Interprets `op` in the VM: reads its operands and attributes from `frame`, sets its results, and says how the function goes on. `Ok(None)` when
    /// this dialect has no interpretation of the op. The VM names no op: what an op does is its dialect's, so a new dialect brings its own.
    fn vm_exec(
        &self,
        _frame: &mut crate::vm::VmFrame<'_>,
        _op: crate::parser::ir::ids::OpId,
    ) -> Result<Option<crate::vm::Flow>, String> {
        Ok(None)
    }

    /// Called for each top-level op of a source added to the VM, after lowering: a dialect that defines things the VM must hold (the data of a
    /// `llvm.mlir.global`) puts them in the runtime.
    fn vm_define(
        &self,
        _ctx: &crate::parser::ir::context::Context,
        _module: &crate::parser::ir::module::Module,
        _op: crate::parser::ir::ids::OpId,
        _runtime: &dark_lang_common::runtime::Runtime,
    ) -> Result<(), String> {
        Ok(())
    }

    /// Called for each top-level op of a source added to the VM, once every function of it is there: a dialect whose data holds the address of a function or of other
    /// data (a table of function pointers) writes them in. `resolve` gives the address of the function or the data a symbol names.
    fn vm_relocate(
        &self,
        _ctx: &crate::parser::ir::context::Context,
        _module: &crate::parser::ir::module::Module,
        _op: crate::parser::ir::ids::OpId,
        _runtime: &dark_lang_common::runtime::Runtime,
        _resolve: &mut dyn FnMut(&str) -> Result<usize, String>,
    ) -> Result<(), String> {
        Ok(())
    }

    fn mlir_ops(&self) -> &'static [&'static str] {
        &[]
    }

    /// The dialects an op of this dialect that MLIR does not have is lowered to first, in the order of preference, before it goes through
    /// `Self::lower_to_mlir` again. By default the lowering the VM gets ([`Self::lowers_to`]); a dialect says otherwise when a target
    /// that suits MLIR better than the VM's is available (one MLIR has, or that it optimizes better).
    fn mlir_lowers_to(&self) -> &'static [&'static str] {
        self.lowers_to()
    }

    /// The operands MLIR gets for `op`, when they are not the ones the op has (a bound of a loop that is written into the loop).
    fn mlir_operands(
        &self,
        _ctx: &crate::parser::ir::context::Context,
        _module: &crate::parser::ir::module::Module,
        _op: crate::parser::ir::ids::OpId,
    ) -> Option<Vec<crate::parser::ir::ids::ValueId>> {
        None
    }

    /// Converts `op` (an op of this dialect) into the ops MLIR gets in its place, without touching the IR: the bridge builds what is
    /// emitted. `Ok(true)` when it emitted them (and said what the results are, `MlirEmit::replace_with`); `Ok(false)` when the op crosses
    /// as it is (its dialect lists it in [`Self::mlir_ops`]). The types are the IR's own; the bridge converts them ([`Self::mlir_type`]).
    fn mlir_convert(
        &self,
        _ctx: &Context,
        _module: &crate::parser::ir::module::Module,
        _op: crate::parser::ir::ids::OpId,
        _emit: &mut crate::parser::ir::mlir::MlirEmit,
    ) -> Result<bool, String> {
        Ok(false)
    }

    /// Whether `op`, which MLIR has (listed in [`Self::mlir_ops`]), still needs the normal lowering first because MLIR cannot lower this one: an atomic
    /// product (`memref.atomic_rmw muli`) that MLIR has no `atomicrmw` for becomes a loop of compare and swap.
    fn mlir_needs_lowering(
        &self,
        _ctx: &Context,
        _module: &crate::parser::ir::module::Module,
        _op: crate::parser::ir::ids::OpId,
    ) -> bool {
        false
    }

    /// How a type is written for MLIR, when this dialect knows (`ptr` is `!llvm.ptr`); `None` leaves it to the others and to the
    /// structure of the type. `convert` converts a type nested in this one.
    fn mlir_type(
        &self,
        _ctx: &Context,
        _module: &crate::parser::ir::module::Module,
        _ty: crate::parser::ir::ids::TypeId,
        _convert: &dyn Fn(crate::parser::ir::ids::TypeId) -> crate::parser::ir::ids::TypeId,
    ) -> Option<crate::parser::ir::ids::TypeId> {
        None
    }

    /// Edits the attributes MLIR gets on `op` (an op of this dialect). They start as the op's own, as they are (`MlirAttr::Ir`); the
    /// dialect replaces, adds or removes what MLIR wants otherwise: a comparison's predicate as an integer, the segment sizes of an op with
    /// several variadic operand groups, the maps of a loop. The types are the ones `lower-to-mlir` left (a `ptr` is `!llvm.ptr`).
    fn mlir_op_attrs(
        &self,
        _ctx: &Context,
        _module: &crate::parser::ir::module::Module,
        _op: crate::parser::ir::ids::OpId,
        _attrs: &mut crate::parser::ir::mlir::MlirAttrs,
    ) -> Result<(), String> {
        Ok(())
    }

    /// Whether MLIR's version of `op` has the last region of the IR's first (`scf.index_switch` has its default region first; ours is written last).
    fn mlir_last_region_first(&self, _module: &crate::parser::ir::module::Module, _op: crate::parser::ir::ids::OpId) -> bool {
        false
    }

    /// How many regions MLIR's version of `op` (an op of this dialect) has: the IR's own, unless MLIR wants more (a function without a body
    /// still has an empty one).
    fn mlir_region_count(
        &self,
        _ctx: &Context,
        module: &crate::parser::ir::module::Module,
        op: crate::parser::ir::ids::OpId,
    ) -> usize {
        module.op(op).regions.len()
    }

    /// The name MLIR builds `op` (an op of this dialect) under, when it is not the op's own: a call of a generic function is `gen.call`, since
    /// MLIR's `func.call` checks its types against the callee's parameters. `None` keeps the op's name.
    fn mlir_name(
        &self,
        _ctx: &Context,
        _module: &crate::parser::ir::module::Module,
        _op: crate::parser::ir::ids::OpId,
    ) -> Option<&'static str> {
        None
    }

    /// How the dialect checks the types of its ops, right after the structure is (see
    /// [`TypeVerify`](crate::parser::verify::TypeVerify)).
    fn as_type_verifier(&self) -> Option<&dyn crate::parser::verify::TypeVerify> {
        None
    }

    fn as_symbol_refs(&self) -> Option<&dyn crate::parser::ir::symbols::SymbolRefs> {
        None
    }
}

/// What an op with one result is equal to (see `IrDialect::identity`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Identity {
    /// One of its operands.
    Operand(crate::parser::ir::ids::ValueId),
    /// This integer, in the type of the result (a boolean is 0 or 1).
    Int(i128),
}

/// What `resolve` of [`IrDialect::vm_relocate`] says (as the start of its error) when a symbol is not defined *yet*: a source added later may define it, so the
/// address is written then (`Runtime::defer_relocation`) and the source is not refused for it.
pub const UNDEFINED_SYMBOL: &str = "undefined symbol";

