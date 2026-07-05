//! # CST → IR converter — reference impl
//!
//! **Reference only** (the folder is `ref`, a reserved word, never `mod`-compiled).
//! Read it, then write your own. Aligned to the real IR in `parser/ir/*`
//! (`Module`, `Op`, `Operand`, `Value`, `Region`, `Block`, `Type`, `AttrDict`,
//! `Context`, `FuncInfo`) and the CST in `parser/cst/*`.
//!
//! ## What it does
//! Walk the lossless `Cst` → build the `Module` (arenas of `Op`/`Region`/`Block`/
//! `Value`, interned `Type`s/`AttrDict`s). **Single structural pass** — the old
//! parser's per-region pre-passes existed only for use-def/forward-ref
//! resolution, which we DEFER.
//!
//! ## What it does NOT do (later passes own these)
//! - **name → def resolution** — operands become `Ssa(vid)` pointing at a
//!   name-keyed `Value` whose `def` may be `Undefined`; a resolution pass links
//!   it (works for hand-built IR too), verify reports E054.
//! - **alias / dialect-type resolution** — a type/attr name stays a candidate
//!   (`Type::Named` / `Type::Generic`); the resolution pass applies **alias-high**
//!   priority (a module alias shadows a dialect type of the same name) and emits
//!   the **shadow warning** on collision.
//! - **type inference** (`Value.ty = TypeId::INVALID`), **@symbol resolution**,
//!   **verify**, **const-fold**.
//!
//! ## Diagnostics — only what a single structural pass can decide
//! The converter creates the value *definitions* (result binds, block args,
//! params), so **duplicate definition (E053)** is a structural fact it owns and
//! reports richly here (primary on the redefinition + a grouped "first defined
//! here" note + a rename help). Everything that needs cross-reference resolution
//! is DEFERRED so we neither guess nor double-report:
//! - **E054** undefined SSA use → resolution/verify (a forward use is legal until
//!   proven otherwise; see `use_value`).
//! - **shadow warning** (alias vs dialect type) → resolution pass (it's the one
//!   that applies alias-high priority, so it's the one that sees the collision).
//! - **E051/E059** operand/type mismatch, **E063/E064** symbol errors → verify.
//!   Those need the two-span `expected ═ / found ╍` label roles (`expected_at_loc`
//!   / `found_at_loc`); shown as a commented pattern at the bottom.
//!
//! The parser already emitted diagnostics for `Error` nodes, so the converter
//! stays silent on them — no double-reporting.
//!
//! ## Generic — no per-dialect converter (Option A)
//! Every op is converted by walking its child nodes and mapping BY NODE KIND.
//! The semantic CST kinds (`ResultBindList`, `OperandList`, `TypeSign`,
//! `ArithPredicate`, `Region`, …) are self-describing. (Optional escape hatch: a
//! `to_ir` hook on `IrDialect`, default = this generic mapping.)

use std::collections::HashMap;

use dark_lang_common::{
    lexer::token_buffer::TokenIndex,
    value_store::{IdentifierId, StringLiteralId},
};

use dark_lang_diagnostics::{
    diag_msg,
    emitter::Emitter,
    errors::diganostic_error::DuplicateSsaDefinition,
};

use crate::parser::{
    cst::{Cst, CstChild, NodeId, kind::NodeKind},
    dialect_reg::DialectRegistry,
    ir::{
        attr::{AttrDict, AttrKey, AttrValue},
        ids::{AttrId, BlockId, OpId, RegionId, TypeId, ValueId},
        loc::{TokenSpan, TokenSpanIndex},
        module::Module,
        op::{Block, Op, OpDetail, Region, RegionKind},
        operand::Operand,
        types::{Type, TypeArg},
        value::{Value, ValueDef},
    },
};
use crate::parser::ir::context::Context;
use crate::lexer::lex::TokenizedBuffer;

// ─────────────────────────────────────────────────────────────────────────────
// Converter
// ─────────────────────────────────────────────────────────────────────────────

pub struct Converter<'a> {
    ctx: &'a Context,
    cst: &'a Cst,
    /// Owns the token buffer (`self.module.buf`) — no separate handle.
    module: Module,

    /// Value name → id, for THIS pass only (dedup uses of the same `%name` into
    /// one `Value`). NOT scope/dominance resolution — that's a later pass. One
    /// map per value-namespace frame (function / region); pushed/popped.
    scope: Vec<HashMap<IdentifierId, ValueId>>,

    /// Location = `TokenIndex` (same convert used by the parser). The converter
    /// only reports structural errors (E053); everything cross-referential is
    /// deferred to a later pass, so this handle is used sparingly.
    emitter: &'a Emitter<'a, TokenIndex>,
}

/// Entry point: lossless CST → structural IR. Downstream passes resolve.
pub fn convert(
    cst: &Cst,
    buf: TokenizedBuffer,
    ctx: &Context,
    reg: DialectRegistry,
    emitter: &Emitter<'_, TokenIndex>,
) -> Module {
    let mut c = Converter {
        ctx,
        cst,
        module: Module::new(buf, reg), // module now owns the buffer
        scope: vec![HashMap::new()],
        emitter,
    };
    c.convert_module(cst.root);
    c.module
}

impl<'a> Converter<'a> {
    // ── module ────────────────────────────────────────────────────────────────

    fn convert_module(&mut self, root: NodeId) {
        // The root `Moduel` node is itself the top-level `<module_body>` op; its
        // children are the module items. Build the root op + its block, then
        // append each item op.
        let root_block = self.module.module_block(); // pre-made by Module::new
        for child in self.children(root) {
            if let CstChild::Node(item) = child {
                match self.cst.node(item).kind {
                    NodeKind::AttrAlias | NodeKind::TypeAlias => self.convert_alias(item),
                    NodeKind::Moduel => self.convert_nested_module(item, root_block),
                    NodeKind::Op => {
                        let op = self.convert_op(item, root_block);
                        self.module.append_op(root_block, op);
                    }
                    _ => {} // Error nodes etc. — skip (parser already reported)
                }
            }
        }
    }

    // ── op (the generic core) ───────────────────────────────────────────────────

    fn convert_op(&mut self, node: NodeId, parent: BlockId) -> OpId {
        let n = self.cst.node(node);

        // Reserve the id FIRST so result `Value`s can point back at this op.
        let mut op = Op::new(op_name_of(n.op_kind));
        op.dialect = dialect_of(n.op_kind);
        op.flags = n.op_flags; // same `op_flags::OpFlags` type on the CST node + IR Op
        op.parent = parent;
        op.src_token = self.span(n.first_token, n.last_token);
        let op_id = self.module.add_op(op);

        let mut operands: Vec<Operand> = Vec::new();
        let mut operand_spans: Vec<TokenSpanIndex> = Vec::new();
        let mut results: Vec<ValueId> = Vec::new();
        let mut regions: Vec<RegionId> = Vec::new();

        for child in self.children(node) {
            match child {
                CstChild::Node(cn) => match self.cst.node(cn).kind {
                    // `%a, %b =` — bind results (create the Values, name them).
                    NodeKind::ResultBindList => {
                        // Every child is a `ValueId` node — pull each `%name` token.
                        for (i, r) in self.child_nodes(cn).enumerate() {
                            let vid = self.new_value(
                                self.name_token_of(r),
                                ValueDef::OpResult { op: op_id, index: i as u32 },
                            );
                            results.push(vid);
                        }
                    }
                    // operands (either bare or in an OperandList)
                    NodeKind::ValueId | NodeKind::GlobalRef | NodeKind::Literal
                    | NodeKind::BlockRef | NodeKind::Type | NodeKind::ArithPredicate => {
                        operands.push(self.convert_operand(cn));
                        operand_spans.push(self.node_span(cn));
                    }
                    NodeKind::OperandList => {
                        for item in self.child_nodes(cn) {
                            operands.push(self.convert_operand(item));
                            operand_spans.push(self.node_span(item));
                        }
                    }
                    // trailing constructs
                    NodeKind::TypeSign | NodeKind::CastTypeSig => {
                        self.module.ops[op_id].type_sig = Some(self.convert_type_sig(cn));
                    }
                    NodeKind::AttrDict => {
                        self.module.ops[op_id].attrs = self.convert_attr(cn);
                    }
                    NodeKind::LocAnnot => {
                        self.module.ops[op_id].loc = Some(self.convert_loc(cn));
                    }
                    NodeKind::Region => regions.push(self.convert_region(cn, op_id, region_kind_for(op_name_of(n.op_kind)))),
                    // func.def bespoke children — handled by the func lowering path
                    NodeKind::Visibility | NodeKind::ParamList => { /* see convert_func */ }
                    _ => {}
                },
                CstChild::Token(_) => {} // op-name tokens — identity already in op_kind
            }
        }

        // func-like ops (`func.def`, nested module) get a `FuncInfo` + `Callable`
        // body; see `convert_func`. Detected by op name.
        if is_func_like(op_name_of(n.op_kind)) {
            self.module.ops[op_id].detail = OpDetail::Func(self.convert_func(node, op_id));
        }

        let op = &mut self.module.ops[op_id];
        op.operands = operands;
        op.operand_spans = operand_spans;
        op.results = results;
        op.regions = regions;
        op_id
    }

    // ── operands ────────────────────────────────────────────────────────────────

    fn convert_operand(&mut self, node: NodeId) -> Operand {
        match self.cst.node(node).kind {
            NodeKind::ValueId => {
                // A USE: dedup by name into a shared `Value`; `def` filled at the
                // def-site, or left `Undefined` for the resolution pass / E054.
                let name = self.ident(self.name_token(node));
                Operand::Ssa(self.use_value(name, self.node_span(node)))
            }
            NodeKind::GlobalRef => Operand::Global(self.global_path(node)),
            NodeKind::Literal => self.convert_literal(node),
            NodeKind::BlockRef => self.convert_block_ref(node),
            NodeKind::Type => {
                // a TYPE operand (`type.const !i32`) — carry as a typed immediate
                // via the type id; here shown as an int-like placeholder. Encode
                // however your IR represents a type-value operand.
                Operand::TypeVal(self.convert_type(node))
            }
            NodeKind::ArithPredicate => Operand::SymImm(self.ident(self.first_token(node))),
            _ => Operand::Ssa(ValueId::INVALID), // Error — parser reported
        }
    }

    fn convert_block_ref(&mut self, node: NodeId) -> Operand {
        // `^label(%a, %b)` — successor: label + value args (deferred resolution).
        let label = self.ident(self.label_token(node));
        let mut args = Vec::new();
        let mut arg_spans = Vec::new();
        for v in self.child_nodes(node) {
            // Every child is a `%arg` ValueId node — keep its span for per-arg
            // branch diagnostics (E068/E069 in verify).
            let name = self.ident(self.name_token_of(v));
            let span = self.node_span(v);
            args.push(Operand::Ssa(self.use_value(name, span)));
            arg_spans.push(span);
        }
        Operand::BlockRef { label, args, arg_spans }
    }

    fn convert_literal(&self, node: NodeId) -> Operand {
        let t = self.first_token(node);
        match self.module.buf.get_kind(t) {
            k if k.is_integer_literal() => Operand::IntLit { id: self.int_id(t), ty: TypeId::INVALID, neg: false },
            k if k.is_real_literal() => Operand::RealLit { id: self.real_id(t), ty: TypeId::INVALID, neg: false },
            k if k.is_bool_literal() => Operand::BoolLit(self.bool_val(t)),
            _ => Operand::StrLit(self.str_id(t)),
        }
    }

    // ── values (deferred resolution — just name-dedup here) ──────────────────────

    /// A definition site (`%r =`, block arg, param). Three cases against the
    /// current frame:
    ///   1. name unseen            → fresh defining `Value`.
    ///   2. name seen, `Undefined` → a forward *use* placeholder made earlier by
    ///      `use_value`; patch it in place into the real def (SAME `ValueId`, so
    ///      operands recorded before the def already point at it). No diagnostic.
    ///   3. name seen, real def    → **duplicate definition** → E053 (rich), then
    ///      a fresh shadowing `Value` so downstream result indices stay valid.
    fn new_value(&mut self, name_tok: TokenIndex, def: ValueDef) -> ValueId {
        let name = self.ident(name_tok);
        let def_span = self.span(name_tok, name_tok);

        if let Some(&existing) = self.scope.last().unwrap().get(&name) {
            match self.module.values[existing].def {
                // (2) forward-referenced use → this token is its definition.
                ValueDef::Undefined => {
                    let v = &mut self.module.values[existing];
                    v.def = def;
                    v.name_token = def_span; // move the anchor to the def site
                    return existing;
                }
                // (3) genuine redefinition in the same frame.
                _ => {
                    let first_tok = self.def_token(existing);
                    self.emit_duplicate_ssa(name, name_tok, first_tok);
                    // fall through: bind a fresh value so this def still resolves.
                }
            }
        }

        let vid = self.module.add_value(Value {
            ty: TypeId::INVALID, // filled by type inference
            def,
            name,
            is_const: false,
            name_token: def_span,
        });
        self.scope.last_mut().unwrap().insert(name, vid);
        vid
    }

    /// `%x` bound twice in one region → **E053**. Rich: underline the whole
    /// `%name` at the redefinition (primary), group a "first defined here" note
    /// on the original site, and offer a rename help. `redef`/`first` are the two
    /// `%name` tokens.
    fn emit_duplicate_ssa(&self, name: IdentifierId, redef: TokenIndex, first: TokenIndex) {
        let text = self.module.get_ident(name); // e.g. "x" (no leading `%`)
        let marker = 1 + text.len(); // widen the underline over the `%`
        self.emitter
            .error(redef, DuplicateSsaDefinition::diag(text))
            .set_primary_marker_len(marker)
            .group(|g| {
                g.note_at_loc(
                    first,
                    diag_msg!("first definition of " ident(format!("%{text}")) " is here"),
                )
            })
            .help(diag_msg!(
                "SSA names are unique within a region; rename one binding (e.g. "
                code(format!("%{text}1")) ")"
            ))
            .emit()
            .ok();
    }

    /// The source `%name` token of a value's definition — for "first defined
    /// here". Recovered from the interned def span.
    fn def_token(&self, v: ValueId) -> TokenIndex {
        self.module
            .get_token_span(self.module.values[v].name_token)
            .start_index()
    }

    /// A use site: reuse the name's `Value` if seen, else create an `Undefined`
    /// placeholder. NO dominance/order check — the resolution pass links defs.
    fn use_value(&mut self, name: IdentifierId, span: TokenSpanIndex) -> ValueId {
        if let Some(&vid) = self.scope.last().unwrap().get(&name) {
            return vid;
        }
        let vid = self.module.add_value(Value {
            ty: TypeId::INVALID,
            def: ValueDef::Undefined, // resolution pass fills, or verify → E054
            name,
            is_const: false,
            name_token: span,
        });
        self.scope.last_mut().unwrap().insert(name, vid);
        vid
    }

    // ── regions / blocks ────────────────────────────────────────────────────────

    fn convert_region(&mut self, node: NodeId, parent: OpId, kind: RegionKind) -> RegionId {
        let region = Region { blocks: Vec::new(), kind, parent, params: Vec::new(), ret: Vec::new() };
        let rid = self.module.add_region(region);
        // A new value-namespace frame per region (block args + results are local).
        self.scope.push(HashMap::new());
        for child in self.child_nodes(node) {
            if self.cst.node(child).kind == NodeKind::Block {
                let bid = self.convert_block(child, rid);
                self.module.regions[rid].blocks.push(bid);
            }
        }
        self.scope.pop();
        rid
    }

    fn convert_block(&mut self, node: NodeId, parent: RegionId) -> BlockId {
        let mut block = Block {
            label: IdentifierId::INVALID,
            label_token: TokenSpanIndex::INVALID,
            args: Vec::new(),
            first: OpId::INVALID,
            last: OpId::INVALID,
            preds: Vec::new(),
            attrs: AttrId::INVALID,
            parent,
        };
        let bid = self.module.add_block(block_from(&mut block));
        // `^label(%a: !i32, …):` — label + typed args (BlockArg values).
        for child in self.child_nodes(node) {
            match self.cst.node(child).kind {
                NodeKind::BlockLabel => {
                    self.module.blocks[bid].label = self.ident(self.first_ident(child));
                }
                NodeKind::BlockArgList => {
                    for (i, arg) in self.child_nodes(child).enumerate() {
                        // BlockArg = `%name : !type`
                        let name_tok = self.arg_name_token(arg);
                        let vid = self.new_value(name_tok, ValueDef::BlockArg { block: bid, index: i as u32 });
                        // record the declared type for inference: values[vid].ty
                        self.module.values[vid].ty = self.convert_type(self.arg_type_node(arg));
                        self.module.blocks[bid].args.push(vid);
                    }
                }
                NodeKind::Op => {
                    let op = self.convert_op(child, bid);
                    self.module.append_op(bid, op); // intrusive prev/next linking
                }
                _ => {}
            }
        }
        bid
    }

    // ── types (the big sub-converter) → interned TypeId ──────────────────────────

    fn convert_type(&mut self, node: NodeId) -> TypeId {
        let n = self.cst.node(node);
        let ty = match n.kind {
            NodeKind::Type => {
                let name = self.type_name(node); // interned dotted name string
                let args = self.generic_args(node); // Vec<TypeArg> ([] if none)
                // BUILTINS resolve now (keyword names); `!name`/`!dotted` stay a
                // candidate for the alias-high resolution pass.
                match builtin(&name) {
                    Some(bt) => bt, // Integer(32) / Bool / Index / Float(..) / …
                    None if args.is_empty() => Type::Named(self.intern_ident(&name)),
                    None => Type::Generic(self.intern_ident(&name), args), // !array<!T,N>, !ptr<T>, dialect, …
                }
            }
            NodeKind::FuncType => Type::FuncType(self.convert_fn_type(node)),
            NodeKind::TypeCall => { /* `!@Func(args)` — comptime type transformer */ return self.convert_type_call(node); }
            _ => Type::Poison,
        };
        self.ctx.intern_type(ty)
    }

    fn generic_args(&mut self, node: NodeId) -> Vec<TypeArg> {
        // Walk the `GenericArgList` child (if any): each arg is a nested type
        // (`TypeArg::Type`) or a value/literal → an attr (`TypeArg::Attr`).
        // (Dims, `%N`, `?`, ints.) Left as a helper — one per your type grammar.
        Vec::new()
    }

    // ── attributes → interned AttrId ─────────────────────────────────────────────

    fn convert_attr(&mut self, node: NodeId) -> AttrId {
        let mut entries: Vec<(AttrKey, AttrValue)> = Vec::new();
        for entry in self.child_nodes(node) {
            // AttrEntry = `name` (flag → true) | `name = value`.
            let key = self.attr_key(entry);
            let val = match self.attr_value_node(entry) {
                Some(v) => self.convert_attr_value(v),
                None => AttrValue::Bool(true, self.node_span(entry)), // bare flag ≡ true
            };
            entries.push((key, val));
        }
        self.ctx.intern_attr(entries.into_boxed_slice() as AttrDict)
    }

    fn convert_attr_value(&mut self, node: NodeId) -> AttrValue {
        let span = self.node_span(node);
        match self.cst.node(node).kind {
            NodeKind::Literal => match self.module.buf.get_kind(self.first_token(node)) {
                k if k.is_integer_literal() => AttrValue::Int(self.int_id(self.first_token(node)), span),
                k if k.is_real_literal() => AttrValue::Real(self.real_id(self.first_token(node)), span),
                k if k.is_bool_literal() => AttrValue::Bool(self.bool_val(self.first_token(node)), span),
                _ => AttrValue::Str(self.str_id(self.first_token(node)), span),
            },
            // `%a` — a comptime value ref (no arithmetic in attrs; const-fold
            // substitutes the value). Carried as an id here.
            NodeKind::ValueId => AttrValue::Id(self.ident(self.name_token(node)), span),
            NodeKind::GlobalRef => AttrValue::Global(self.first_ident(node), span),
            NodeKind::Type => AttrValue::Type(self.convert_type(node), span),
            NodeKind::AttrDict => AttrValue::Dict(self.convert_attr(node), span),
            // `[..]` list; `#ref`/`#dialect.attr` → AttrRef / Dialect (resolution
            // pass applies alias-high priority + shadow warning).
            _ => AttrValue::Unit(span),
        }
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// Helpers left as named calls (faithful to real APIs, thin to write):
//   op_name_of / dialect_of        — decode `CstNode.op_kind` (OpKind::Resolved / Plugin)
//   region_kind_for / is_func_like — by op name (`func.graph`→Graph, closure→Callable, …)
//   builtin(name)                  — keyword type names → `Type::Integer`/`Bool`/`Index`/…
//   self.span(a, b)                — intern a `TokenSpan` (`module.intern_token_span`)
//   self.node_span(n)              — span of a node (first..last token)
//   self.ident / self.intern_ident — token/str → `IdentifierId` (value store)
//   self.int_id/real_id/str_id/bool_val — parsed literal → `IntId`/`RealId`/`StringLiteralId`/bool
//   self.name_token_of(n) -> TokenIndex — a `ValueId` node's `%name` token
//   self.child_nodes(n) / children(n) — node-only / all CST child iteration
//     (result binds + block-ref args are all `ValueId` nodes, so `child_nodes`
//      already yields exactly them — no `ValueId`-filtering helper needed)
//   self.type_name / global_path / label_token / name_token / first_token / first_ident
//   convert_type_sig / convert_fn_type / convert_type_call / convert_loc / convert_func /
//   convert_alias / convert_nested_module / attr_key / attr_value_node / arg_*
//   self.def_token(v)              — a value's def `%name` token (E053 "first defined here")
// ─────────────────────────────────────────────────────────────────────────────
//
// DEFERRED two-span pattern (verify pass, NOT the converter). When a later pass
// has both types + both source tokens, it uses the `═`/`╍` label ROLES so the
// two sides of a mismatch read differently (see `diag.rs::err_type_mismatch`):
//
//   self.emitter
//       .error(op_tok, OperandTypeMismatch::diag(idx, op, expected, found))
//       .expected_at_loc(expected_tok, diag_msg!("expected " code(expected)))
//       .found_at_loc(found_tok, diag_msg!("found " code(found)))
//       .emit().ok();
//
//   error[E051]: operand 1 of `arith.addi` must be !i32, found !f32
//    4 │   %r = arith.addi %a, %b : !i32
//      │                   ══        expected !i32
//      │                       ╍╍    found !f32
//
// The converter can't produce this: it hasn't resolved either type yet.
