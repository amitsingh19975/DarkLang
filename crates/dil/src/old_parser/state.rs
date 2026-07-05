use std::{
    borrow::{Borrow, Cow},
    sync::Arc,
};

use dark_lang_common::{index::Index, lexer::token_buffer::TokenIndex};
use dark_lang_diagnostics::{
    Color, Style,
    annotated_string::AnnotatedString,
    basic::Fix,
    emitter::Emitter,
    errors::diganostic_error::{
        ExpectedToken, UnexpectedModuleItem, UnexpectedToken, UnknownOp, Unterminated,
    },
    span::Span,
};

use crate::lexer::tokens::IrTokenKind;

use super::{
    TokenizedBuffer,
    cst::{Cst, CstChild, CstNode, IrNodeIndex, NodeKind, OpKind},
    ir::context::Context,
    op::{ArcDialect, DialectRegistry, IrDialect, OpFlags, ParseContext},
    utils::{ListKind, closest_match, humanize_list_truncated},
};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum State {
    Module,

    // == Decls
    FileDecl,
    TypeAlias,   // !name = !type
    AttrAlias,   // #name = <attr>
    AliasFinish, // shared close: eat ';', close node
    ImportDecl,
    AggregateDefBody, // `struct.def { ... }` / `union.def #{..} { ... }` as alias RHS
    AggregateDefAfterAttrs, // body `{` after an optional def-header attr dict
    AggregateFields,
    StructFieldAnnot,
    StructFieldFinish,

    // == Functions
    FuncDefAfterParams, // runs after param list pops
    FuncDefFinish,      // runs after optional return type pops
    FuncDefClose,

    ParamList,
    ParamListNext,
    Param,
    ParamTypeAnnot,
    ParamFinish,

    // == func.closure params (same shape as ParamList* but chains to ClosureAfterParams)
    ClosureParamList,
    ClosureParamListNext,
    ClosureParamFinish,
    ClosureAfterParams, // handles `-> !RetType` then chains to GenericOpTail

    // == Block / Region
    Region,
    RegionBody, // loop: block* until }
    Block,
    BlockArg,
    BlockArgNext,
    BlockArgFinish,
    BlockOps, // loop: op* until ^ or }

    // == Ops
    Op,
    OpResultBind, // %name = ...
    OpBody,       // dispatch by dialect prefix
    OpFinish,     // fold body + tail into Op node

    // == Module-level ops  (`%c = arith.constant 0 : i32` outside functions)
    ModuleOp,           // entry: open Op node, handle optional %result =
    ModuleOpResultBind, // %name = at module level (recovers to RecoverToModule)
    ModuleOpBody,       // dispatch by dialect prefix with ParseContext::Op

    GenericOpOperands,    // %a, %b, ...
    GenericOpTail,        // attr_dict → type_sig → !meta → #loc → regions → close
    GenericOpTypeSig,     // : (T, T) -> T  or  : T
    GenericOpTypeSigNext, // loop over input types
    GenericOpTypeSigClose,
    GenericOpTypeSigOutput,
    GenericOpTypeSigOutputNext,
    GenericOpTypeSigDone,
    GenericOpRegions, // { ^entry: ... }*

    // Types
    Type,         // expects leading !
    TypeInner,    // dispatches on type name
    PtrTypeClose, // runs after inner type pops → expect >
    ArrayTypeDim, // runs after element type pops → , dim >
    MemrefTypeDims,
    MemrefTypeNextDim,
    MemrefTypeAttrList,
    TensorTypeDims,
    TensorTypeNextDim,
    ComplexTypeClose,
    TupleTypeNext,
    OpaqueTypeComma,
    OpaqueTypeClose,
    VecTypeClose,
    RegTypeClose,
    FuncTypeClose,
    FuncTypeNext, // loop over !fn<T1, T2, ...> args
    AngleClose,   // shared > consumer for simple types
    GenericArgs,
    GenericArg,
    GenericArgsNext,
    GenericTypeClose,

    // == Attrs / Metadata
    AttrDict,
    AttrDictEntries,
    AttrArrayItems,
    AttrArrayItemNext,
    AttrDictNested,
    AttrDictNestedNext,
    AttrValue,
    AttrEntryFinish,
    AttrValueClose,
    LocAnnot,

    // == Nested module  (`module @name { attrs } { ... }`)
    NestedModuleItems, // loop: module items until } or EOF
    NestedModuleClose, // expect }, eat ;, close_and_add_child

    // == Extend attr alias  (`#new = extend(#base) { extra = val }`)
    ExtendAttr, // parse extend(...) { ... } RHS

    // == Error Recovery
    RecoverToModule,
    RecoverToBlock,
}

#[derive(Clone, Copy, Debug)]
pub struct SavedToken(pub TokenIndex);

/// Dialect that owns an arch's bare-mnemonic grammar inside an `asm.block` body.
fn asm_arch_dialect(arch: dark_lang_features::cpu::CpuArch) -> &'static str {
    use dark_lang_features::cpu::CpuArch;
    match arch {
        CpuArch::AArch64 => "arm64",
        _ => "arm64",
    }
}

pub struct Parser<'buf> {
    pub ctx: Arc<Context>,
    pub buf: &'buf TokenizedBuffer,
    pub pos: TokenIndex,

    state_stack: Vec<State>,
    node_stack: Vec<IrNodeIndex>, // completed nodes waiting to be folded
    token_stack: Vec<SavedToken>, // saved position (span start, brackets)

    pub cst: Cst,

    children: Vec<CstChild>,
    checkpoints: Vec<Checkpoint>,

    local_registry: DialectRegistry,

    arena: bumpalo::Bump,

    pub has_error: bool,

    /// Name of the op currently being dispatched — set by handle_op_body and
    /// handle_module before calling `IrCstParser::parse`.  Dialects read this
    /// via `Parser::op_name()`.
    current_op_name: Option<&'buf str>,

    /// Source span of the op name tokens (for diagnostics).
    current_op_span: Span,

    /// First token of the op name currently being dispatched — for diagnostics
    /// that should point at the op (e.g. arm64 operand-count errors).
    current_op_token: TokenIndex,

    /// Set while parsing an `asm.block` body region: bare body mnemonics (`add`)
    /// dispatch to this arch's dialect (`ParseContext::AsmBody`) and canonicalize
    /// to `arm64.add`. `None` everywhere else.
    asm_arch: Option<dark_lang_features::cpu::CpuArch>,
}

#[derive(Clone, Copy, Debug)]
struct Checkpoint {
    child_start: u32,
    kind: NodeKind,
    first_token: TokenIndex,
    op_name_hint: Option<OpKind>,
    op_flags_hint: OpFlags,
}

impl<'buf> Parser<'buf> {
    pub fn new(context: Arc<Context>, buf: &'buf TokenizedBuffer) -> Self {
        Self {
            ctx: context,
            buf,
            pos: TokenIndex::new(0),
            state_stack: Vec::with_capacity(64),
            node_stack: Vec::with_capacity(64),
            token_stack: Vec::with_capacity(16),
            cst: Cst::new(),
            children: Vec::with_capacity(1024),
            checkpoints: Vec::with_capacity(64),
            local_registry: DialectRegistry::new(),
            arena: bumpalo::Bump::new(),
            has_error: false,
            current_op_name: None,
            current_op_span: Span::new(0, 0),
            current_op_token: TokenIndex::new(0),
            asm_arch: None,
        }
    }

    /// Name of the op currently being dispatched to a dialect.
    /// Valid only inside `IrCstParser::parse`.
    pub fn op_name(&self) -> &str {
        self.current_op_name.unwrap_or("")
    }

    /// Source span covering the op name tokens — for diagnostics.
    pub fn op_span(&self) -> Span {
        self.current_op_span
    }

    /// First token of the op currently being dispatched — point diagnostics at
    /// the op itself (the mnemonic), not whatever the cursor reached.
    pub fn op_name_token(&self) -> TokenIndex {
        self.current_op_token
    }

    fn dispatch(&mut self, state: State, emitter: &Emitter<'_, TokenIndex>) {
        // dbg!(&self.state_stack, state);
        // let mut tmp = String::new();
        // let _ = std::io::stdin().read_line(&mut tmp);
        // dbg!(self.peek_text_at(0), self.peek_text_at(1));

        match state {
            State::Module => self.handle_module(emitter),
            State::FileDecl => self.handle_file_decl(emitter),
            State::TypeAlias => self.handle_type_alias(emitter),
            State::AttrAlias => self.handle_attr_alias(emitter),
            State::AliasFinish => self.handle_alias_finish(emitter),
            State::ImportDecl => self.handle_import_decl(emitter),
            State::AggregateDefBody => self.handle_aggregate_def_body(emitter),
            State::AggregateDefAfterAttrs => self.handle_aggregate_def_after_attrs(emitter),
            State::AggregateFields => self.handle_aggregate_fields(emitter),
            State::StructFieldAnnot => self.handle_struct_field_annot(emitter),
            State::StructFieldFinish => self.handle_struct_field_finish(emitter),
            State::FuncDefAfterParams => self.handle_func_def_after_params(emitter),
            State::FuncDefFinish => self.handle_func_def_finish(emitter),
            State::FuncDefClose => self.handle_func_def_close(emitter),
            State::ParamList => self.handle_param_list(emitter),
            State::ParamListNext => self.handle_param_list_next(emitter),
            State::Param => self.handle_param(emitter),
            State::ParamTypeAnnot => self.handle_param_type_annot(emitter),
            State::ParamFinish => self.handle_param_finish(emitter),
            State::ClosureParamList => self.handle_closure_param_list(emitter),
            State::ClosureParamListNext => self.handle_closure_param_list_next(emitter),
            State::ClosureParamFinish => self.handle_closure_param_finish(emitter),
            State::ClosureAfterParams => self.handle_closure_after_params(emitter),

            State::Region => self.handle_region(emitter),
            State::RegionBody => self.handle_region_body(emitter),
            State::Block => self.handle_block(emitter),
            State::BlockArg => self.handle_block_arg(emitter),
            State::BlockArgNext => self.handle_block_arg_next(emitter),
            State::BlockArgFinish => self.handle_block_arg_finish(emitter),
            State::BlockOps => self.handle_block_ops(emitter),
            State::Op => self.handle_op(emitter),
            State::OpResultBind => self.handle_op_result_bind(emitter),
            State::OpBody => self.handle_op_body(emitter),
            State::OpFinish => self.handle_op_finish(emitter),
            State::ModuleOp => self.handle_module_op(emitter),
            State::ModuleOpResultBind => self.handle_module_op_result_bind(emitter),
            State::ModuleOpBody => self.handle_module_op_body(emitter),
            State::GenericOpOperands => self.handle_generic_op_operands(emitter),
            State::GenericOpTail => self.handle_generic_op_tail(emitter),
            State::GenericOpTypeSig => self.handle_generic_op_type_sig(emitter),
            State::GenericOpTypeSigNext => self.handle_generic_op_type_sig_next(emitter),
            State::GenericOpTypeSigClose => self.handle_generic_op_type_sig_close(emitter),
            State::GenericOpTypeSigOutput => self.handle_generic_op_type_sig_output(emitter),
            State::GenericOpTypeSigOutputNext => {
                self.handle_generic_op_type_sig_output_next(emitter)
            }
            State::GenericOpTypeSigDone => self.handle_generic_op_type_sig_done(emitter),
            State::GenericOpRegions => self.handle_generic_op_regions(emitter),
            State::Type => self.handle_type(emitter),
            State::TypeInner => self.handle_type_inner(emitter),
            State::PtrTypeClose => self.handle_ptr_type_close(emitter),
            State::ArrayTypeDim => self.handle_array_type_dim(emitter),
            State::MemrefTypeDims => self.handle_memref_type_dims(emitter),
            State::MemrefTypeNextDim => self.handle_memref_type_next_dim(emitter),
            State::MemrefTypeAttrList => self.handle_memref_type_attr_list(emitter),
            State::TensorTypeDims => self.handle_tensor_type_dims(emitter),
            State::TensorTypeNextDim => self.handle_tensor_type_next_dim(emitter),
            State::ComplexTypeClose => self.handle_complex_type_close(emitter),
            State::TupleTypeNext => self.handle_tuple_type_next(emitter),
            State::OpaqueTypeComma => self.handle_opaque_type_comma(emitter),
            State::OpaqueTypeClose => self.handle_opaque_type_close(emitter),
            State::VecTypeClose => self.handle_vec_type_close(emitter),
            State::RegTypeClose => self.handle_reg_type_close(emitter),
            State::FuncTypeClose => self.handle_func_type_close(emitter),
            State::FuncTypeNext => self.handle_func_type_next(emitter),
            State::AngleClose => self.handle_angle_close(emitter),
            State::GenericArgs => self.handle_generic_args(emitter),
            State::GenericArg => self.handle_generic_arg(emitter),
            State::GenericArgsNext => self.handle_generic_args_next(emitter),
            State::GenericTypeClose => self.handle_generic_type_close(emitter),
            State::AttrDict => self.handle_attr_dict(emitter),
            State::AttrDictEntries => self.handle_attr_dict_entries(emitter),
            State::AttrArrayItems => self.handle_attr_array_items(emitter),
            State::AttrArrayItemNext => self.handle_attr_array_item_next(emitter),
            State::AttrDictNested => self.handle_attr_dict_nested(emitter),
            State::AttrDictNestedNext => self.handle_attr_dict_nested_next(emitter),
            State::AttrValue => self.handle_attr_value(emitter),
            State::AttrEntryFinish => self.handle_attr_entry_finish(emitter),
            State::AttrValueClose => self.handle_attr_value_close(emitter),

            State::LocAnnot => self.handle_loc_annot(emitter),
            State::NestedModuleItems => self.handle_nested_module_items(emitter),
            State::NestedModuleClose => self.handle_nested_module_close(emitter),
            State::ExtendAttr => self.handle_extend_attr(emitter),
            State::RecoverToModule => self.handle_recover_to_module(emitter),
            State::RecoverToBlock => self.handle_recover_to_block(emitter),
        }
    }

    pub fn parse_native(&mut self, state: State, emitter: &Emitter<'_, TokenIndex>) {
        // Push a sentinel so we know when to stop
        let depth = self.state_stack.len();
        self.push(state);

        while self.state_stack.len() > depth {
            let s = self.state_stack.pop().unwrap();
            self.dispatch(s, emitter);
        }
    }

    pub fn parse(mut self, emitter: &Emitter<'_, TokenIndex>) -> (Cst, DialectRegistry, bool) {
        self.open_node(NodeKind::Module);

        self.push(State::Module);
        self.eat(IrTokenKind::FileStart);

        while let Some(state) = self.state_stack.pop() {
            self.dispatch(state, emitter);
        }

        if let Some(root) = self.node_stack.last().copied() {
            self.cst.root = root;
        }

        (self.cst, self.local_registry, self.has_error)
    }

    /// Emit a contextual "unknown op" error with Levenshtein suggestion.
    ///
    /// - `name`    — the op name that was not recognised
    /// - `dialect` — short dialect prefix for the error message: "mem", "own", "arith"
    /// - `valid`   — slice of all valid op names in this dialect
    /// - `emitter` — diagnostic emitter
    ///
    /// Example output:
    ///   error: unknown `mem` op `mem.laod`
    ///   help:  Did you mean `mem.load`?
    pub fn emit_unknown_op(
        &mut self,
        name: &str,
        name_span: Span,
        dialect: &str,
        valid: &[&str],
        emitter: &Emitter<'_, TokenIndex>,
    ) {
        self.mark_error();
        let pos = self
            .token_stack
            .last()
            .copied()
            .unwrap_or(SavedToken(self.pos()))
            .0;

        // Primary message — "unknown `mem` op `mem.laod`"
        // Style: dialect in cyan, op name in red+bold
        let message = AnnotatedString::builder()
            .plain("unknown ")
            .styled(
                format!("`{}`", dialect),
                Style::new().with_fg(Some(Color::Cyan)),
            )
            .plain(" op ")
            .styled(
                format!("`{}`", name),
                Style::new().with_fg(Some(Color::Red)).with_bold(true),
            )
            .build();

        let mut b = emitter.error(pos, message).code(UnknownOp::CODE);
        b = b.set_primary_marker_len(name_span.size());

        if let Some((suggested, dist)) = closest_match(name, valid, 3) {
            // Close match — show suggestion with confidence hint
            let confidence = match dist {
                0 => unreachable!("exact match should not reach here"),
                1 => AnnotatedString::builder()
                    .styled("1 character off", Style::new().with_dimmed(true))
                    .build(),
                2 => AnnotatedString::builder()
                    .styled("2 characters off", Style::new().with_dimmed(true))
                    .build(),
                _ => AnnotatedString::builder()
                    .styled("similar name", Style::new().with_dimmed(true))
                    .build(),
            };

            let suggestion = AnnotatedString::builder()
                .plain("Did you mean ")
                .styled(
                    format!("`{}`", suggested),
                    Style::new().with_fg(Some(Color::Green)).with_bold(true),
                )
                .plain("? (")
                .extend(confidence)
                .plain(")")
                .build();

            b = b
                .begin_annotation()
                .help_rel_span(Span::new(0, name_span.size()), suggestion)
                .end_annotation();
        } else {
            // No close match — list all valid ops grouped by sub-namespace
            // e.g. mem.atomic.* grouped separately from mem.*
            let (prefixed, direct): (Vec<&str>, Vec<&str>) =
                valid.iter().copied().partition(|op| {
                    // Count dots — ops with more dots than "dialect.name" are sub-namespaced
                    op.chars().filter(|&c| c == '.').count() > 1
                });

            let mut help = AnnotatedString::builder()
                .plain("Valid ")
                .styled(
                    format!("`{}`", dialect),
                    Style::new().with_fg(Some(Color::Cyan)),
                )
                .plain(" ops:");

            if !direct.is_empty() {
                help = help
                    .plain("\n  ")
                    .styled("base:     ", Style::new().with_dimmed(true))
                    .styled(
                        humanize_list_truncated(
                            direct.iter().map(|s| format!("`{s}`")),
                            ListKind::Disjunction,
                            6, // max before truncating
                            3, // head
                            2, // tail
                        ),
                        Style::new().with_fg(Some(Color::Yellow)),
                    );
            }

            if !prefixed.is_empty() {
                // Group by sub-prefix: mem.atomic.* → atomic
                let mut groups: std::collections::BTreeMap<&str, Vec<&str>> =
                    std::collections::BTreeMap::new();
                for op in &prefixed {
                    let sub = op
                        .strip_prefix(&format!("{}.", dialect))
                        .and_then(|s| s.split('.').next())
                        .unwrap_or("other");
                    groups.entry(sub).or_default().push(op);
                }
                for (sub, ops) in &groups {
                    help = help
                        .plain("\n  ")
                        .styled(
                            format!("{}.{}.*: ", dialect, sub),
                            Style::new().with_dimmed(true),
                        )
                        .styled(
                            humanize_list_truncated(
                                ops.iter().map(|s| format!("`{s}`")),
                                ListKind::Disjunction,
                                6, // max before truncating
                                3, // head count
                                2, // tail count
                            ),
                            Style::new().with_fg(Some(Color::Yellow)),
                        );
                }
            }

            b = b
                .begin_annotation()
                .help(None, help.build())
                .end_annotation();
        }

        b = b.note(
            AnnotatedString::builder()
                .plain("If ")
                .styled(format!("`{}`", name), Style::new().with_italic(true))
                .plain(" is from a custom dialect, declare it with ")
                .styled(
                    format!("dialect @{} {{ ... }}", dialect),
                    Style::new().with_fg(Some(Color::Cyan)).with_bold(true),
                )
                .plain(" at the top of this file.")
                .build(),
        );

        b.emit().ok();
    }

    #[inline]
    pub fn push(&mut self, s: State) {
        self.state_stack.push(s);
    }

    #[inline]
    pub fn push_then(&mut self, sub: State, finish: State) {
        self.state_stack.push(finish);
        self.state_stack.push(sub);
    }

    #[inline]
    pub fn push_seq(&mut self, first: State, second: State, third: State) {
        self.state_stack.push(third);
        self.state_stack.push(second);
        self.state_stack.push(first);
    }

    /// It records a checkpoint at the current child position. All the tokens/nodes recorded after
    /// this belongs to this node.
    pub fn open_node(&mut self, kind: NodeKind) {
        self.checkpoints.push(Checkpoint {
            child_start: self.children.len() as u32,
            kind,
            first_token: self.pos,
            op_name_hint: None,
            op_flags_hint: OpFlags::default(),
        });
    }

    // It pops checkpoint, slice children, and emit CstNode. Also pushes the new node index
    // onto node stack so parent finish states can pop it.
    pub fn close_node(&mut self) -> IrNodeIndex {
        let cp = self
            .checkpoints
            .pop()
            .expect("close node without open node");

        let slice = &self.children[cp.child_start as usize..];
        let child_count = slice.len() as u32;

        let child_start = self.cst.children.len() as u32;
        self.cst.children.extend_from_slice(slice);
        self.children.truncate(cp.child_start as usize);

        let last_token = self.cst.children[child_start as usize..]
            .iter()
            .rev()
            .find_map(|c| match c {
                CstChild::Token(t) => Some(*t),
                CstChild::Node(nid) => Some(self.cst.node(*nid).last_token),
            })
            .unwrap_or(cp.first_token);

        let id = IrNodeIndex::new(self.cst.nodes.len() as i32);

        self.cst.nodes.push(CstNode {
            kind: cp.kind,
            children_span: Span::from_size_u32(child_start, child_count),
            first_token: cp.first_token,
            last_token,
            op_kind: cp.op_name_hint.unwrap_or(OpKind::Unknown),
            op_flags: cp.op_flags_hint,
        });

        self.node_stack.push(id);
        id
    }

    /// Close and immediately add the completed node as a child of the
    /// current open node (the one at the top of checkpoints).
    pub fn close_and_add_child(&mut self) -> IrNodeIndex {
        let id = self.close_node();
        if let Some(_) = self.checkpoints.last() {
            self.children.push(CstChild::Node(id));
        }
        id
    }

    pub fn close_op_body(&mut self) -> IrNodeIndex {
        self.eat_semi();
        self.close_and_add_child()
    }

    /// Mark the current checkpoint's node as an error node.
    pub fn mark_error(&mut self) {
        self.has_error = true;
        self.advance();
        if let Some(cp) = self.checkpoints.last_mut() {
            cp.kind = NodeKind::Error;
        }
    }

    #[inline]
    pub fn peek(&self) -> IrTokenKind {
        self.buf.get_kind(self.pos)
    }
    #[inline]
    pub fn at_eof(&self) -> bool {
        self.peek() == IrTokenKind::FileEnd
    }
    #[inline]
    pub fn pos(&self) -> TokenIndex {
        self.pos
    }

    pub fn peek_text(&self) -> Cow<'_, str> {
        self.buf.get_token_text(self.pos)
    }

    /// Kind of token at current pos + offset.
    pub fn peek_kind_at(&self, offset: u32) -> IrTokenKind {
        self.buf
            .get_kind(TokenIndex::new(self.pos.value() + offset as i32))
    }

    pub fn try_peek_kind_at(&self, offset: u32) -> Option<IrTokenKind> {
        self.buf
            .try_get_kind(TokenIndex::new(self.pos.value() + offset as i32))
    }

    /// Text of token at current pos + offset.
    pub fn peek_text_at(&self, offset: u32) -> Cow<'_, str> {
        self.buf
            .get_token_text(TokenIndex::new(self.pos.value() + offset as i32))
    }

    /// True if current token is Identifier with given text,
    /// next is Dot, and token after that is Identifier with given text.
    /// e.g. at_dotted("struct", "def") matches  struct . def
    pub fn at_dotted(&self, first: &str, second: &str) -> bool {
        self.at_keyword(first)
            && self.peek_kind_at(1) == IrTokenKind::Dot
            && self.peek_kind_at(2) == IrTokenKind::Identifier
            && self.peek_text_at(2) == second
    }

    pub fn at(&self, kind: IrTokenKind) -> bool {
        self.peek() == kind
    }

    pub fn at_keyword(&self, kw: &str) -> bool {
        if (kw == "true" && self.at(IrTokenKind::TrueBoolLiteral))
            || (kw == "false" && self.at(IrTokenKind::FalseBoolLiteral))
        {
            return true;
        }
        self.at(IrTokenKind::Identifier) && self.peek_text() == kw
    }

    pub fn advance(&mut self) -> TokenIndex {
        let idx = self.pos;
        self.children.push(CstChild::Token(idx));
        self.pos = TokenIndex::new(self.pos.value() + 1);
        idx
    }

    pub fn eat(&mut self, kind: IrTokenKind) -> bool {
        if self.at(kind) {
            self.advance();
            true
        } else {
            false
        }
    }

    /// Consume an optional semicolon.
    /// Semicolons are never required — they are purely a style choice.
    /// Never emits an error if absent.
    #[inline]
    pub fn eat_semi(&mut self) {
        self.eat(IrTokenKind::Semi);
    }

    /// Consume `<` ... `>` with balanced nesting.
    ///
    /// Handles nested `<>`, `()`, `[]`, `{}` inside the angle body so that
    /// dialect attr values like `#affine.map<(d0)[s0] -> (d0 * s0)>` are
    /// consumed in one go without mis-closing on an inner `>`.
    ///
    /// Returns `true` if the opening `<` was present, `false` otherwise.
    pub fn eat_balanced_angles(&mut self) -> bool {
        if !self.at(IrTokenKind::LAngle) {
            return false;
        }
        self.advance(); // <
        let mut depth: usize = 1;
        while depth > 0 && !self.at_eof() {
            match self.peek() {
                IrTokenKind::LAngle
                | IrTokenKind::LParen
                | IrTokenKind::LBracket
                | IrTokenKind::LBrace => {
                    depth += 1;
                    self.advance();
                }
                IrTokenKind::RAngle => {
                    depth -= 1;
                    self.advance();
                }
                IrTokenKind::RParen | IrTokenKind::RBracket | IrTokenKind::RBrace => {
                    // Close bracket inside angle body — could be inner `(d0)` etc.
                    // Only decrement if we opened a matching bracket.
                    // Simple heuristic: treat all closes as depth reducers so we
                    // don't loop forever on malformed input.
                    if depth > 1 {
                        depth -= 1;
                    }
                    self.advance();
                }
                _ => {
                    self.advance();
                }
            }
        }
        true
    }

    pub fn eat_keyword(&mut self, kw: &str) -> bool {
        if self.at_keyword(kw) {
            self.advance();
            true
        } else {
            false
        }
    }

    /// Consume a dotted identifier or a string literal op name.
    ///
    /// Dotted form:   ident ( . ( ident | int_literal ) )*
    ///   arith.add             -> 3 components
    ///   own.end.borrow        -> 3 components
    ///   meta.flag.1           -> 3 components
    ///
    /// String form:   string_literal
    ///   "x86_64.avx512.vfmadd213ps"  → 1 token, raw string
    ///
    /// Returns how many tokens were consumed (>= 1).
    /// Returns 0 and emits an error if neither form is present.
    pub fn eat_op_name(&mut self, emitter: &Emitter<'_, TokenIndex>) -> usize {
        // String literal form — entire name in one token
        if self.at(IrTokenKind::StringLiteral) {
            self.advance();
            return 1;
        }

        // Dotted identifier form
        if self.at(IrTokenKind::Identifier) {
            return self.eat_dotted_ident();
        }

        // Neither — emit error
        let got = self.peek_text().to_string();
        emitter
            .error(self.pos, ExpectedToken::message("an op name", &got))
            .code(ExpectedToken::CODE)
            .begin_annotation()
            .help(
                None,
                AnnotatedString::builder()
                    .plain("Op names are a dotted identifier ")
                    .styled("`arith.addi`", diag::EXAMPLE)
                    .plain(" or a quoted string ")
                    .styled("`\"x86_64.avx.fmadd\"`", diag::EXAMPLE)
                    .build(),
            )
            .end_annotation()
            .emit()
            .ok();
        0
    }

    /// Consume a dotted identifier: ident ( . ( ident | int_literal ) )*
    /// e.g.  meta         → ["meta"]
    ///       meta.key     → ["meta", "key"]
    ///       meta.flag.1  → ["meta", "flag", "1"]
    ///       own.end.borrow → ["own", "end", "borrow"]
    ///
    /// Stops at the first token that is not Dot or at a Dot not followed
    /// by Identifier/IntLiteral — so it never over-consumes.
    ///
    /// Returns the number of components consumed (always >= 1 if called
    /// when peek() is Identifier).
    pub fn eat_dotted_ident(&mut self) -> usize {
        if !self.at(IrTokenKind::Identifier) {
            return 0;
        }
        self.advance(); // first component — always an identifier
        let mut count = 1;

        loop {
            // Require a dot
            if !self.at(IrTokenKind::Dot) {
                break;
            }

            // Peek what follows the dot
            let next = self.peek_kind_at(1);
            if !matches!(next, IrTokenKind::Identifier | IrTokenKind::IntLiteral) {
                // Dot is not part of this ident (e.g. varargs `...`)
                break;
            }

            self.advance(); // .
            self.advance(); // ident or int component
            count += 1;
        }

        count
    }

    pub fn eat_dotted_name(&mut self, emitter: &Emitter<'_, TokenIndex>) -> bool {
        self.open_node(NodeKind::Name);
        if !self.at(IrTokenKind::Identifier) {
            let got = self.peek_text().to_string();
            emitter
                .error(self.pos, ExpectedToken::message("a name", &got))
                .code(ExpectedToken::CODE)
                .emit()
                .ok();
            self.mark_error();
            self.close_and_add_child();
            return false;
        }
        self.eat_dotted_ident();
        self.close_and_add_child();
        true
    }

    pub fn expect_int_literal(&mut self, emitter: &Emitter<'_, TokenIndex>) -> bool {
        if self.at(IrTokenKind::IntLiteral) {
            self.advance();
            true
        } else {
            let found = self.peek_text().to_string();
            emitter
                .error(
                    self.pos(),
                    ExpectedToken::message("an integer constant", &found),
                )
                .code(ExpectedToken::CODE)
                .begin_annotation()
                .help(
                    None,
                    "Expected a literal integer value such as `0`, `128`, or `-4`",
                )
                .end_annotation()
                .emit()
                .ok();
            false
        }
    }

    /// A token kind valid as a value-id component (head or dotted suffix).
    ///
    /// Identifiers (`%acc`), numeric literals (`%0`, `%3.0`), and bool keywords
    /// (`%true`, `%false`) all name SSA values. `true`/`false` lex as bool
    /// tokens and numbers as int/float tokens, so each must be accepted here.
    fn is_value_id_component(kind: IrTokenKind) -> bool {
        matches!(
            kind,
            IrTokenKind::Identifier
                | IrTokenKind::IntLiteral
                | IrTokenKind::FloatLiteral
                | IrTokenKind::TrueBoolLiteral
                | IrTokenKind::FalseBoolLiteral
        )
    }

    pub fn eat_value_id(&mut self, emitter: &Emitter<'_, TokenIndex>) -> bool {
        self.open_node(NodeKind::ValueId);
        if !self.expect(IrTokenKind::Percentage, emitter) {
            self.mark_error();
            self.close_and_add_child();
            return false;
        }
        // Value-id head — see `is_value_id_component`.
        if Self::is_value_id_component(self.peek()) {
            self.advance();
        } else if !self.expect(IrTokenKind::Identifier, emitter) {
            self.mark_error();
            self.close_and_add_child();
            return false;
        }

        // Consume optional dotted suffix: %loop.iv  %result.0  %my.var.2
        // Same rules as eat_dotted_ident — dot followed by a component token.
        loop {
            if !self.at(IrTokenKind::Dot) {
                break;
            }
            if !Self::is_value_id_component(self.peek_kind_at(1)) {
                break;
            }
            self.advance(); // .
            self.advance(); // component
        }

        self.close_and_add_child();
        true
    }

    pub fn expect_ssa_value(&mut self, emitter: &Emitter<'_, TokenIndex>) -> bool {
        self.eat_value_id(emitter)
    }

    pub fn expect_value_or_int_const(&mut self, emitter: &Emitter<'_, TokenIndex>) -> bool {
        match self.peek() {
            IrTokenKind::Percentage => self.expect_ssa_value(emitter),
            IrTokenKind::IntLiteral => self.eat_literal(emitter),
            _ => {
                let got = self.peek_text().to_string();
                emitter
                    .error(
                        self.pos,
                        ExpectedToken::message(
                            "an SSA value, floating-point or integer constant",
                            &got,
                        ),
                    )
                    .code(ExpectedToken::CODE)
                    .begin_annotation()
                    .help(
                        None,
                        AnnotatedString::builder()
                            .plain("Valid forms: SSA value ")
                            .styled("`%n`", diag::EXAMPLE)
                            .styled("`1.2`", diag::EXAMPLE)
                            .plain(" or integer constant ")
                            .styled("`128`", diag::EXAMPLE)
                            .build(),
                    )
                    .end_annotation()
                    .emit()
                    .ok();
                false
            }
        }
    }

    pub fn expect_value_or_numerical_const(&mut self, emitter: &Emitter<'_, TokenIndex>) -> bool {
        match self.peek() {
            IrTokenKind::Percentage => self.expect_ssa_value(emitter),
            IrTokenKind::IntLiteral | IrTokenKind::FloatLiteral => self.eat_literal(emitter),
            _ => {
                let got = self.peek_text().to_string();
                emitter
                    .error(
                        self.pos,
                        ExpectedToken::message("an SSA value or integer constant", &got),
                    )
                    .code(ExpectedToken::CODE)
                    .begin_annotation()
                    .help(
                        None,
                        AnnotatedString::builder()
                            .plain("Valid forms: SSA value ")
                            .styled("`%n`", diag::EXAMPLE)
                            .plain(" or integer constant ")
                            .styled("`128`", diag::EXAMPLE)
                            .build(),
                    )
                    .end_annotation()
                    .emit()
                    .ok();
                false
            }
        }
    }

    pub fn eat_literal(&mut self, emitter: &Emitter<'_, TokenIndex>) -> bool {
        // Optional leading minus for negative literals: -42, -3.14
        // Only treat `-` as negation when followed by a numeric literal,
        // not when it's a binary subtraction operator.
        let neg = self.at(IrTokenKind::Minus)
            && matches!(
                self.peek_kind_at(1),
                IrTokenKind::IntLiteral | IrTokenKind::FloatLiteral
            );

        match self.peek() {
            IrTokenKind::Minus if neg => {
                self.open_node(NodeKind::Literal);
                self.advance(); // -
                self.advance(); // number
                if self.at(IrTokenKind::Bang) {
                    self.parse_native(State::Type, emitter);
                }
                self.close_and_add_child();
                true
            }
            IrTokenKind::IntLiteral
            | IrTokenKind::FloatLiteral
            | IrTokenKind::TrueBoolLiteral
            | IrTokenKind::FalseBoolLiteral
            | IrTokenKind::StringLiteral => {
                self.open_node(NodeKind::Literal);
                self.advance();
                if self.at(IrTokenKind::Bang) {
                    self.parse_native(State::Type, emitter);
                }
                self.close_and_add_child();
                true
            }
            _ => false,
        }
    }

    pub fn expect_scalar_value(&mut self, emitter: &Emitter<'_, TokenIndex>) -> bool {
        match self.peek() {
            IrTokenKind::Percentage => self.expect_ssa_value(emitter),
            _ if self.eat_literal(emitter) => true,
            _ => {
                let got = self.peek_text().to_string();
                emitter
                    .error(self.pos, ExpectedToken::message("a scalar value", &got))
                    .code(ExpectedToken::CODE)
                    .begin_annotation()
                    .help(
                        None,
                        AnnotatedString::builder()
                            .plain("Valid forms: ")
                            .styled("`%ssa`", diag::EXAMPLE)
                            .plain(", ")
                            .styled("`42`", diag::EXAMPLE)
                            .plain(", ")
                            .styled("`3.14`", diag::EXAMPLE)
                            .plain(", ")
                            .styled("`true`", diag::EXAMPLE)
                            .plain(", ")
                            .styled("`false`", diag::EXAMPLE)
                            .build(),
                    )
                    .end_annotation()
                    .emit()
                    .ok();
                false
            }
        }
    }

    pub fn eat_global_ref(&mut self, emitter: &Emitter<'_, TokenIndex>) -> bool {
        self.open_node(NodeKind::GlobalRef);
        if !self.expect(IrTokenKind::At, emitter) {
            self.mark_error();
            self.close_and_add_child();
            return false;
        }

        match self.peek() {
            IrTokenKind::Identifier => {
                self.eat_dotted_ident();
                while self.at(IrTokenKind::ColonColon)
                    && self.peek_kind_at(1) == IrTokenKind::Identifier
                {
                    self.advance(); // ::
                    self.eat_dotted_ident();
                }
            }
            IrTokenKind::StringLiteral => {
                self.advance();
            }
            _ => {
                let got = self.peek_text().to_string();
                emitter
                    .error(
                        self.pos,
                        ExpectedToken::message("a global name after `@`", &got),
                    )
                    .code(ExpectedToken::CODE)
                    .begin_annotation()
                    .help(
                        None,
                        AnnotatedString::builder()
                            .plain("Valid forms: ")
                            .styled("`@main`", diag::EXAMPLE)
                            .plain(", ")
                            .styled("`@std::sort`", diag::EXAMPLE)
                            .plain(", or ")
                            .styled("`@\"my.external.fn\"`", diag::EXAMPLE)
                            .build(),
                    )
                    .end_annotation()
                    .emit()
                    .ok();
                self.mark_error();
                self.close_and_add_child();
                return false;
            }
        }
        self.close_and_add_child();
        true
    }

    /// Consume a function or global name: @ident  or  @"string literal"
    /// Covers:  @main  @std::Vec  @"my.external.fn"
    /// The @ is consumed first, then either form.
    pub fn eat_func_name(&mut self, emitter: &Emitter<'_, TokenIndex>) -> bool {
        self.eat_global_ref(emitter)
    }

    pub fn eat_name(&mut self, emitter: &Emitter<'_, TokenIndex>) -> bool {
        self.open_node(NodeKind::Name);
        if !self.at(IrTokenKind::Identifier) {
            let got = self.peek_text().to_string();
            emitter
                .error(self.pos, ExpectedToken::message("a name", &got))
                .code(ExpectedToken::CODE)
                .emit()
                .ok();
            self.mark_error();
            self.close_and_add_child();
            return false;
        }
        self.advance();
        self.close_and_add_child();
        true
    }

    pub fn eat_reg_name(&mut self, emitter: &Emitter<'_, TokenIndex>) -> bool {
        self.open_node(NodeKind::RegName);
        if !self.at(IrTokenKind::Identifier) {
            let got = self.peek_text().to_string();
            emitter
                .error(self.pos, ExpectedToken::message("a register name", &got))
                .code(ExpectedToken::CODE)
                .emit()
                .ok();
            self.mark_error();
            self.close_and_add_child();
            return false;
        }
        self.advance(); // base name: x0, v0, w1, …

        // Consume optional dotted arrangement suffix: v0.2d  v0.4s  v0.8b
        // Dot followed by an integer, an identifier, or both (e.g. `.2d` = `.` `2` `d`).
        loop {
            if !self.at(IrTokenKind::Dot) {
                break;
            }
            let next = self.peek_kind_at(1);
            if !matches!(next, IrTokenKind::Identifier | IrTokenKind::IntLiteral) {
                break;
            }
            self.advance(); // .
            self.advance(); // first component (int or ident)
            // A second component right after (no dot): e.g. `2` then `d` in `.2d`
            if self.at(IrTokenKind::Identifier) {
                self.advance();
            }
        }

        self.close_and_add_child();
        true
    }

    pub fn eat_value_operand_list(&mut self, emitter: &Emitter<'_, TokenIndex>) -> bool {
        self.eat(IrTokenKind::LParen);

        loop {
            if !self.eat_value_id(emitter) {
                break;
            }

            if !self.eat(IrTokenKind::Comma) {
                break;
            }

            if self.at(IrTokenKind::RParen) {
                break;
            }
        }

        self.eat(IrTokenKind::RParen);
        true
    }

    pub fn expect(&mut self, kind: IrTokenKind, emitter: &Emitter<'_, TokenIndex>) -> bool {
        if self.at(kind) {
            self.advance();
            return true;
        }

        self.mark_error();

        let exp = if kind.fixed_spelling().is_empty() {
            format!("{:?}", kind)
        } else {
            kind.fixed_spelling().to_string()
        };
        let got = self.peek_text().to_string();

        let msg = AnnotatedString::builder()
            .plain("expected ")
            .styled(format!("`{exp}`"), diag::GOOD)
            .plain(" but found ")
            .styled(format!("`{got}`"), diag::OP)
            .build();

        let mut b = emitter.error(self.pos, msg).code(ExpectedToken::CODE);
        if let Some(fix) = token_fixit(kind) {
            b = b.fixit(fix);
        }
        b.emit().ok();
        false
    }

    pub fn expect_keyword(&mut self, kw: &'static str, emitter: &Emitter<'_, TokenIndex>) -> bool {
        if self.at_keyword(kw) {
            self.advance();
            return true;
        }

        self.mark_error();

        let got = self.peek_text().to_string();
        let msg = AnnotatedString::builder()
            .plain("expected keyword ")
            .styled(format!("`{kw}`"), diag::KW)
            .plain(" but found ")
            .styled(format!("`{got}`"), diag::OP)
            .build();

        emitter
            .error(self.pos, msg)
            .code(ExpectedToken::CODE)
            .fixit(Fix::rel_insert(0, kw, Some(format!("Insert `{kw}`"))))
            .emit()
            .ok();
        false
    }

    pub fn save_token(&mut self, t: TokenIndex) {
        self.token_stack.push(SavedToken(t));
    }

    pub fn restore_token(&mut self) -> TokenIndex {
        self.token_stack
            .pop()
            .map(|s| s.0)
            .unwrap_or(TokenIndex::new(0))
    }

    pub fn save_position(&mut self) {
        self.save_token(self.pos);
    }

    pub fn restore_position(&mut self) {
        self.pos = self.restore_token();
    }

    pub fn set_kind(&mut self, kind: NodeKind) {
        if let Some(cp) = self.checkpoints.last_mut() {
            cp.kind = kind;
        }
    }

    pub fn error_and_recover(&mut self, recovery: State) {
        self.mark_error();
        self.push(recovery);
    }

    pub fn skip_until(&mut self, stop: &[IrTokenKind]) {
        while !self.at_eof() && !stop.contains(&self.peek()) {
            self.advance();
        }
    }

    pub fn recover_to_block_boundary(&mut self) {
        if self.at(IrTokenKind::FileEnd) {
            return;
        }
        // Skip the offending token then scan forward
        self.advance();

        // Stop at the nearest ; first — least destructive
        // If no ; before the block boundary, stop at ^ or }
        self.skip_until(&[
            IrTokenKind::Semi,
            IrTokenKind::Caret,
            IrTokenKind::RBrace,
            IrTokenKind::FileEnd,
        ]);

        // Consume the ; if that is what we stopped at — leaves ^ } for the caller
        self.eat(IrTokenKind::Semi);
    }

    pub fn recover_to_module_boundary(&mut self) {
        if self.at(IrTokenKind::FileEnd) {
            return;
        }
        // Skip the offending token then scan forward
        self.advance();

        // Stop at ; first — least destructive
        // If no ; before the next module item, stop at the item boundary
        self.skip_until(&[
            IrTokenKind::Semi,
            IrTokenKind::Hash,
            IrTokenKind::Bang,
            IrTokenKind::Identifier,
            IrTokenKind::Dot,
            IrTokenKind::FileEnd,
        ]);

        // Consume ; if that is what we stopped at — leaves the next item untouched
        self.eat(IrTokenKind::Semi);
    }

    pub fn alloc_str(&self, s: &str) -> &'buf str {
        // SAFETY: the bump allocator lives as long as Parser ('buf).
        // The returned reference is valid for the parser's lifetime.
        unsafe {
            let allocated = self.arena.alloc_str(s);
            std::mem::transmute::<&str, &'buf str>(allocated)
        }
    }

    pub fn alloc_context_str(&self, s: &str) -> &'buf str {
        // SAFETY: the bump allocator lives as long as Parser ('buf).
        // The returned reference is valid for the parser's lifetime.
        unsafe {
            let allocated = self.ctx.arena.alloc_str(s);
            std::mem::transmute::<&str, &'buf str>(allocated)
        }
    }

    pub fn concat_str(&self, a: &str, b: &str) -> &'buf str {
        let mut s = bumpalo::collections::String::new_in(&self.arena);
        s.push_str(a);
        s.push_str(b);
        self.alloc_str(s.as_str())
    }

    pub fn assemble_op_name(&self, start: TokenIndex, end: TokenIndex) -> (&'buf str, Span) {
        let mut s = bumpalo::collections::String::new_in(&self.arena);
        let span_offset_start = self.buf.get_token_info(start).offset();
        let span_offset_end = self.buf.get_token_info(end).offset().saturating_sub(1);
        for i in start.value()..end.value() {
            let id = TokenIndex::new(i);
            s.push_str(self.buf.get_token_text(id).borrow());
        }

        let mut start_offset = 0usize;
        while s[start_offset..].starts_with('"') {
            start_offset += 1;
        }

        (
            self.alloc_str(&s[start_offset..(s.len() - start_offset)]),
            Span::new_u32(span_offset_start, span_offset_end),
        )
    }
}

// MARK: Registry helpers
impl<'buf> Parser<'buf> {
    /// Two-level op lookup — local shadows global.
    ///
    ///   1. local_registry  — per-file/scope extensions, dialect declarations
    ///   2. global_registry — built-in dialects, registered at program start
    ///   3. None            — parse_generic_op handles the fallback
    fn lookup_op(&self, op_name: &str, ctx: ParseContext) -> Option<ArcDialect> {
        // Dialect scope (e.g. inside an `asm.block` body): consult the scoped
        // arch dialect DIRECTLY by name, bypassing the prefix-based registry
        // pre-filter — bare mnemonics (`adds`) don't carry the `arm64.` prefix
        // the registry filters on, but the dialect's `matches` accepts them in
        // `AsmBody` context.
        if let ParseContext::AsmBody(arch) = ctx {
            let dname = asm_arch_dialect(arch);
            if let Some(d) = self
                .local_registry
                .find_dialect(dname)
                .or_else(|| self.ctx.dialects.read().find_dialect(dname))
            {
                if d.matches(op_name, ctx) {
                    return Some(d);
                }
            }
        }
        self.local_registry
            .lookup(op_name, ctx)
            .or_else(|| self.ctx.dialects.read().lookup(op_name, ctx))
    }

    /// Scan all dialects for one that can handle the current parser position
    /// in the given context.  Uses current token text as the name hint.
    fn scan_for_handler(&self, name: &str, ctx: ParseContext) -> Option<ArcDialect> {
        self.local_registry
            .scan_for_handler(&name, ctx)
            .or_else(|| self.ctx.dialects.read().scan_for_handler(&name, ctx))
    }

    /// If the current position is a nominal-aggregate type def `<dialect>.def`
    /// (e.g. `struct.def`, `union.def`), return the owning dialect — else `None`.
    /// Asks the dialect via `aggregate_kind` (no hardcoded keyword list). Used
    /// for the type-alias RHS: `!Name(...) = <dialect>.def { ... }`.
    fn aggregate_def_dialect(&self) -> Option<ArcDialect> {
        if !(self.at(IrTokenKind::Identifier)
            && self.peek_kind_at(1) == IrTokenKind::Dot
            && self.peek_kind_at(2) == IrTokenKind::Identifier)
        {
            return None;
        }
        let dialect = self.peek_text_at(0).to_string();
        let op = format!("{}.{}", dialect, self.peek_text_at(2));
        let d = self
            .local_registry
            .find_dialect(&dialect)
            .or_else(|| self.ctx.dialects.read().find_dialect(&dialect))?;
        d.aggregate_kind(&op).map(|_| d)
    }

    /// Register a local op handler — shadows global for this parse session.
    pub fn add_local_op(&mut self, handler: Arc<dyn IrDialect>) {
        self.local_registry.register(handler);
    }

    /// Clear local registry — call when leaving a dialect scope.
    pub fn clear_local_ops(&mut self) {
        self.local_registry = DialectRegistry::new();
    }
}

// MARK: Helper
impl<'buf> Parser<'buf> {
    fn emit_unknown_module_item(&mut self, emitter: &Emitter<'_, TokenIndex>, prefix: &str) {
        self.mark_error();
        emitter
            .error(self.pos, UnexpectedModuleItem::message(prefix))
            .code(UnexpectedModuleItem::CODE)
            .begin_annotation()
            .help(
                None,
                AnnotatedString::builder()
                    .plain("Valid module-level items: ")
                    .styled("`func.def`", diag::EXAMPLE)
                    .plain(", ")
                    .styled("`struct.def`", diag::EXAMPLE)
                    .plain(", ")
                    .styled("`!type_alias = !type`", diag::EXAMPLE)
                    .plain(", ")
                    .styled("`#attr_alias = value`", diag::EXAMPLE)
                    .build(),
            )
            .end_annotation()
            .emit()
            .ok();
    }

    /// Mark the current open node as belonging to `dialect`.
    ///
    /// Dialects call this immediately after `open_node(...)` inside their
    /// `IrCstParser::parse` implementation so the node knows its origin.
    ///
    /// `name`    — op/item name as it appears in source (e.g. "func.def")
    /// `dialect` — static dialect name (e.g. "func")
    /// `flags`   — `OpFlags` bitmask from `IrDialect::flags(name)`
    pub fn set_node_dialect(&mut self, name: &str, dialect: &'static str, flags: OpFlags) {
        self.set_op_plugin_hint(Some(name), dialect, flags);
    }

    fn set_op_plugin_hint(&mut self, name: Option<&str>, dialect: &'static str, flag: OpFlags) {
        if let Some(cp) = self.checkpoints.last_mut() {
            if let Some(name) = name {
                let id = self
                    .buf
                    .value_store
                    .write()
                    .expect("write lock")
                    .string_literals()
                    .intern(name);
                cp.op_name_hint = Some(OpKind::Plugin { op: id, dialect });
            } else {
                cp.op_name_hint = None;
                cp.op_flags_hint = flag;
            }
        }
    }

    fn set_op_resolved_hint(&mut self, name: Option<&str>, flag: OpFlags) {
        if let Some(cp) = self.checkpoints.last_mut() {
            if let Some(name) = name {
                let id = self
                    .buf
                    .value_store
                    .write()
                    .expect("write lock")
                    .string_literals()
                    .intern(name);
                cp.op_name_hint = Some(OpKind::Resolved(id));
            } else {
                cp.op_name_hint = None;
                cp.op_flags_hint = flag;
            }
        }
    }
}

// MARK: Handlers
impl<'buf> Parser<'buf> {
    /// Heuristic: is the `{` at the current position an attr dict or a region?
    ///
    /// Attr dict:  { key = val, ... }
    ///   key is: Identifier  |  StringLiteral  |  At Identifier
    ///   followed by  =  (not =>)
    ///
    /// Region:     { ^label: ... }
    ///   first non-trivial token is  ^
    ///
    /// We peek ahead without consuming. A region always starts with ^ so
    /// if we see anything else that looks like a key=value pair it's attrs.
    ///
    pub fn looks_like_attr_dict(&self) -> bool {
        debug_assert!(self.at(IrTokenKind::LBrace));

        let Some(t1) = self.try_peek_kind_at(1) else {
            return false;
        };
        let t2 = self.try_peek_kind_at(2);
        let t3 = self.try_peek_kind_at(3);

        match t1 {
            // Empty braces {} — ambiguous, treat as attr dict (empty attrs)
            IrTokenKind::RBrace => true,

            // ^label — definitely a region
            IrTokenKind::Caret => false,

            // Identifier = ...  e.g.  { cc = "sysv_amd64" }
            // But NOT  =>  (fat arrow used in target dispatch)
            IrTokenKind::Identifier
                if t2 == Some(IrTokenKind::Eq) && t3 != Some(IrTokenKind::RAngle) =>
            {
                true
            }

            // Identifier . key = ...  e.g.  { own.mut = true }
            IrTokenKind::Identifier
                if t2 == Some(IrTokenKind::Dot)
                    && t3 == Some(IrTokenKind::Identifier)
                    && self.try_peek_kind_at(4) == Some(IrTokenKind::Eq) =>
            {
                true
            }

            // "string key" = ...  e.g.  { "min_opt_level" = 2 }
            IrTokenKind::StringLiteral if t2 == Some(IrTokenKind::Eq) => true,

            // @name = ...  e.g.  { @handler = @MyFn }
            IrTokenKind::At
                if t2 == Some(IrTokenKind::Identifier) && t3 == Some(IrTokenKind::Eq) =>
            {
                true
            }

            _ => false,
        }
    }

    /// True if the current position starts an attr dict in either form:
    ///   - Explicit: `#{` — unambiguous, no heuristic needed
    ///   - Implicit: `{`  — heuristic `looks_like_attr_dict()` applied
    pub fn at_attr_dict(&self) -> bool {
        if self.at(IrTokenKind::Hash) && self.try_peek_kind_at(1) == Some(IrTokenKind::LBrace) {
            return true;
        }
        self.at(IrTokenKind::LBrace) && self.looks_like_attr_dict()
    }

    /// True if the current position starts a region `{` that is NOT an attr dict.
    pub fn at_region(&self) -> bool {
        self.at(IrTokenKind::LBrace) && !self.looks_like_attr_dict()
    }

    fn handle_module(&mut self, emitter: &Emitter<'_, TokenIndex>) {
        if self.at_eof() {
            self.children.push(CstChild::Token(self.pos));
            self.close_node(); // close Module checkpoint opened in parse()
            return;
        }

        self.push(State::Module);
        self.handle_module_item(emitter);
    }

    /// Dispatch one module-level item.
    ///
    /// Called from both `handle_module` (top-level loop) and
    /// `handle_nested_module_items` (nested `module { }` loop).
    fn handle_module_item(&mut self, emitter: &Emitter<'_, TokenIndex>) {
        match self.peek() {
            // !name = !type
            IrTokenKind::Bang => {
                self.push(State::TypeAlias);
            }

            // #attr = ..., #file = loc(...)
            IrTokenKind::Hash
                if self.peek_kind_at(1) == IrTokenKind::Identifier
                    && !matches!(self.peek_text_at(1).borrow(), "const")
                    && self.try_peek_kind_at(2) == Some(IrTokenKind::Eq) =>
            {
                if self.peek_text_at(3) == "loc" {
                    self.push(State::FileDecl);
                } else {
                    self.push(State::AttrAlias);
                }
            }

            IrTokenKind::Hash
                if self.peek_kind_at(1) == IrTokenKind::Identifier
                    && self.peek_text_at(1) == "const"
                    && (self.peek_kind_at(2) == IrTokenKind::Identifier) =>
            {
                self.open_node(NodeKind::ConstAnnot);
                self.advance(); // #
                self.advance(); // const
                self.close_and_add_child();
            }

            // Module-level op with result binding: `%c0 = arith.constant 0 : i32`
            IrTokenKind::Percentage => {
                self.push(State::ModuleOp);
            }

            IrTokenKind::Identifier if self.peek_text() == "import" => {
                self.push(State::ImportDecl);
            }

            // `module @optName { attr_dict } { body }`  — nested module block
            // The attr dict is optional; functions inside inherit its entries.
            IrTokenKind::Identifier if self.peek_text() == "module" => {
                self.open_node(NodeKind::Module);
                self.advance(); // module
                if self.at(IrTokenKind::At) {
                    self.eat_global_ref(emitter); // optional @name
                }
                // Optional attr dict: `{ linkage = "..." }` or `#{ ... }` before the body
                if self.at_attr_dict() {
                    self.parse_native(State::AttrDict, emitter);
                }
                if !self.expect(IrTokenKind::LBrace, emitter) {
                    self.error_and_recover(State::RecoverToModule);
                    return;
                }
                self.push(State::NestedModuleItems);
            }

            IrTokenKind::Identifier => {
                // SAFETY: we know token buffer is immutable and updating self does not reflect on
                // token buffer.
                let prefix: Cow<'static, str> = unsafe { std::mem::transmute(self.peek_text()) };

                let start_token = self.pos();
                if self.eat_op_name(emitter) == 0 {
                    self.push(State::RecoverToModule);
                    return;
                }
                let end_token = self.pos();

                let (item_name, span) = self.assemble_op_name(start_token, end_token);

                // Try ModuleItem first (func.def, memref.global, etc.), then
                // fall through to a generic op (`Op`) for executable ops without
                // a result bind (e.g. `arith.store %val, %ref : i32`).
                let (handler, ctx) =
                    if let Some(h) = self.lookup_op(&item_name, ParseContext::ModuleItem) {
                        (Some(h), ParseContext::ModuleItem)
                    } else if let Some(h) = self.lookup_op(&item_name, ParseContext::Op) {
                        (Some(h), ParseContext::Op)
                    } else {
                        (None, ParseContext::ModuleItem)
                    };

                if let Some(parser) = handler.as_ref().and_then(|h| h.get_cst_parser()) {
                    let item = self.alloc_str(&item_name);
                    self.current_op_name =
                        Some(unsafe { std::mem::transmute::<&str, &'buf str>(item) });
                    self.current_op_span = span;
                    // Dialect stamps hint on its own node via set_node_dialect()
                    parser.parse(self, ctx, emitter);
                    self.current_op_name = None;
                    self.current_op_span = Span::new(0, 0);
                    return;
                }

                self.emit_unknown_module_item(emitter, prefix.borrow());
                self.error_and_recover(State::RecoverToModule);
            }
            _ => {
                emitter
                    .error(self.pos, UnexpectedToken::message(&self.peek_text()))
                    .code(UnexpectedToken::CODE)
                    .emit()
                    .ok();
                self.error_and_recover(State::RecoverToModule);
            }
        }
    }

    /// Loop body for nested `module { ... }`: dispatch items until `}` or EOF.
    fn handle_nested_module_items(&mut self, emitter: &Emitter<'_, TokenIndex>) {
        if self.at_eof() || self.at(IrTokenKind::RBrace) {
            self.push(State::NestedModuleClose);
            return; // NestedModuleClose will consume }
        }
        self.push(State::NestedModuleItems); // re-push loop
        self.handle_module_item(emitter);
    }

    /// Close a nested `module { ... }` block: consume `}`, optional `;`,
    /// then commit the `NodeKind::Module` checkpoint as a child.
    fn handle_nested_module_close(&mut self, emitter: &Emitter<'_, TokenIndex>) {
        self.expect(IrTokenKind::RBrace, emitter);
        self.eat_semi();
        self.close_and_add_child(); // NodeKind::Module
    }

    /// Parse `extend(#base) { key = val, ... }`.
    ///
    /// Called after `=` in an attr alias; `AliasFinish` follows on the stack.
    /// Produces a `NodeKind::ExtendAttr` child with:
    ///   - a `Name` child for the base attr (`#base`)
    ///   - an `AttrDict` child for the extra entries
    fn handle_extend_attr(&mut self, emitter: &Emitter<'_, TokenIndex>) {
        self.open_node(NodeKind::ExtendAttr);
        self.advance(); // extend

        self.expect(IrTokenKind::LParen, emitter); // (

        // Base attr reference: #name
        if self.at(IrTokenKind::Hash) {
            self.advance(); // #
            if !self.eat_dotted_name(emitter) {
                let found = self.peek_text().to_string();
                emitter
                    .error(
                        self.pos,
                        ExpectedToken::message("an attribute name after `#` in `extend`", &found),
                    )
                    .code(ExpectedToken::CODE)
                    .emit()
                    .ok();
                self.has_error = true;
            }
        } else {
            let found = self.peek_text().to_string();
            emitter
                .error(
                    self.pos,
                    ExpectedToken::message("`#attr` as base in `extend(...)`", &found),
                )
                .code(ExpectedToken::CODE)
                .emit()
                .ok();
            self.has_error = true;
        }

        self.expect(IrTokenKind::RParen, emitter); // )

        // Extra entries: { key = val, ... }
        if self.at(IrTokenKind::LBrace) {
            self.parse_native(State::AttrDict, emitter);
        } else {
            let found = self.peek_text().to_string();
            emitter
                .error(
                    self.pos,
                    ExpectedToken::message("`{ ... }` after `extend(#base)`", &found),
                )
                .code(ExpectedToken::CODE)
                .emit()
                .ok();
            self.has_error = true;
        }

        self.close_and_add_child(); // ExtendAttr
    }

    // `!name = !type`
    fn handle_type_alias(&mut self, emitter: &Emitter<'_, TokenIndex>) {
        self.open_node(NodeKind::TypeAlias);
        self.advance(); // !
        self.expect(IrTokenKind::Identifier, emitter); // name

        // Optional parameters: `!Pair(%T: !type, %U: !type) = ...`. A
        // parameterized alias is a transparent type-level function — the body
        // references these params and is substituted+inlined at resolve time.
        if self.at(IrTokenKind::LParen) {
            self.open_node(NodeKind::AliasParams);
            self.advance(); // (
            while !self.at(IrTokenKind::RParen) && !self.at_eof() {
                self.parse_type_param_decl(emitter);
                if !self.eat(IrTokenKind::Comma) {
                    break;
                }
            }
            self.expect(IrTokenKind::RParen, emitter);
            self.close_and_add_child(); // AliasParams
        }

        self.expect(IrTokenKind::Eq, emitter); // =

        // RHS may be a nominal aggregate def (`struct.def {...}`, `union.def
        // {...}`, …) or a plain type. An aggregate is dialect-owned: dispatch to
        // the dialect's `cst_parser` (TypeAlias context), which drives the
        // body-parse (reusing a shared state fn). `AliasFinish` closes the
        // alias after the body completes.
        if let Some(dialect) = self.aggregate_def_dialect() {
            self.push(State::AliasFinish);
            if let Some(cp) = dialect.get_cst_parser() {
                cp.parse(self, ParseContext::TypeAlias, emitter);
            }
        } else {
            self.push_then(State::Type, State::AliasFinish);
        }
    }

    /// `(struct|union).def { field: !ty, ... }` — the RHS of `!Name(params) = ...`.
    /// The name AND generic params live on the alias LHS (`!Node(%T: !type) =
    /// struct.def {...}`); this parses fields only.
    fn handle_aggregate_def_body(&mut self, emitter: &Emitter<'_, TokenIndex>) {
        self.open_node(NodeKind::AggregateDef);
        self.advance(); // struct | union
        self.advance(); // .
        self.advance(); // def

        // Optional attribute dict on the def header, before the body braces:
        // `union.def #{ repr = "C" } { ... }`. Carries layout/repr/`#sum`-style
        // metadata for later passes.
        if self.at_attr_dict() {
            self.push_then(State::AttrDict, State::AggregateDefAfterAttrs);
            return;
        }

        if !self.expect(IrTokenKind::LBrace, emitter) {
            self.error_and_recover(State::RecoverToModule);
            return;
        }
        self.push(State::AggregateFields);
    }

    /// Continuation after an optional def-header attr dict: expect the `{` body.
    fn handle_aggregate_def_after_attrs(&mut self, emitter: &Emitter<'_, TokenIndex>) {
        if !self.expect(IrTokenKind::LBrace, emitter) {
            self.error_and_recover(State::RecoverToModule);
            return;
        }
        self.push(State::AggregateFields);
    }

    /// Parse one type-param declaration `%T : !type` into a `Param` node.
    /// Shared by struct-def params and parameterized type aliases. A type param
    /// is just a value whose type is `!type`.
    fn parse_type_param_decl(&mut self, emitter: &Emitter<'_, TokenIndex>) {
        self.open_node(NodeKind::Param);
        self.eat_value_id(emitter); // %T
        self.expect(IrTokenKind::Colon, emitter); // :
        self.open_node(NodeKind::TypeVal); // !type
        self.expect(IrTokenKind::Bang, emitter);
        self.expect_keyword("type", emitter);
        self.close_and_add_child(); // TypeVal
        self.close_and_add_child(); // Param
    }

    fn handle_type(&mut self, emitter: &Emitter<'_, TokenIndex>) {
        // A type can be a value of type `!type` used in type position
        // (dependent types): `%T` references such a value. `!T` is a concrete
        // type/alias.
        if self.at(IrTokenKind::Percentage) {
            self.open_node(NodeKind::TypeParam);
            self.advance(); // %
            self.expect(IrTokenKind::Identifier, emitter); // T
            self.close_and_add_child();
            return;
        }

        self.open_node(NodeKind::Type);
        if !self.expect(IrTokenKind::Bang, emitter) {
            self.error_and_recover(State::RecoverToBlock);
            return;
        }
        self.push(State::TypeInner);
    }

    fn handle_type_inner(&mut self, emitter: &Emitter<'_, TokenIndex>) {
        // `!()` — the unit type. The lexer splits `(` `)` into separate tokens, so
        // match the pair here (the `"()"` string arm below can never fire).
        if self.at(IrTokenKind::LParen) && self.peek_kind_at(1) == IrTokenKind::RParen {
            self.set_kind(NodeKind::UnitType);
            self.advance(); // (
            self.advance(); // )
            self.close_and_add_child();
            return;
        }

        if !self.at(IrTokenKind::Identifier) {
            self.close_and_add_child();
            return;
        }

        match self.peek_text().borrow() {
            "ptr" => {
                self.set_kind(NodeKind::PtrType);
                self.advance();
                self.expect(IrTokenKind::LParen, emitter);
                self.push_then(State::Type, State::PtrTypeClose);
            }
            "array" => {
                self.set_kind(NodeKind::ArrayType);
                self.advance();
                self.expect(IrTokenKind::LParen, emitter);
                self.push_then(State::Type, State::ArrayTypeDim);
            }
            "tensor" => {
                self.set_kind(NodeKind::TensorType);
                self.advance();
                self.expect(IrTokenKind::LParen, emitter);
                self.push_then(State::Type, State::TensorTypeDims);
            }
            "vec" => {
                self.set_kind(NodeKind::VecType);
                self.advance();
                self.expect(IrTokenKind::LParen, emitter);
                self.push_then(State::Type, State::VecTypeClose);
            }
            "reg" => {
                self.set_kind(NodeKind::RegType);
                self.advance();
                self.expect(IrTokenKind::LParen, emitter);
                self.push(State::RegTypeClose);
            }
            "fn" => {
                self.set_kind(NodeKind::FuncType);
                self.advance();
                self.expect(IrTokenKind::LParen, emitter);
                self.push(State::FuncTypeClose);
            }

            "index" => {
                self.set_kind(NodeKind::IndexType);
                self.advance();
                self.close_and_add_child();
            }
            "none" => {
                self.set_kind(NodeKind::NoneType);
                self.advance();
                self.close_and_add_child();
            }
            "complex" => {
                self.set_kind(NodeKind::ComplexType);
                self.advance();
                self.expect(IrTokenKind::LParen, emitter);
                self.push_then(State::Type, State::ComplexTypeClose);
            }
            "tuple" => {
                self.set_kind(NodeKind::TupleType);
                self.advance();
                if self.at(IrTokenKind::LParen) {
                    self.advance(); // <
                    if self.eat(IrTokenKind::RParen) {
                        // !tuple() — empty tuple, valid
                        self.close_and_add_child();
                    } else {
                        self.push_then(State::Type, State::TupleTypeNext);
                    }
                } else {
                    // bare !tuple with no args — valid (empty tuple)
                    self.close_and_add_child();
                }
            }
            // opaque<"Namespace", "Data">
            "opaque" => {
                self.set_kind(NodeKind::OpaqueType);
                self.advance();
                self.expect(IrTokenKind::LParen, emitter);
                // namespace string
                if !self.at(IrTokenKind::StringLiteral) {
                    let found = self.peek_text().to_string();
                    emitter
                        .error(
                            self.pos,
                            ExpectedToken::message(
                                "a dialect namespace string in `!opaque(\"ns\", \"data\")`",
                                &found,
                            ),
                        )
                        .code(ExpectedToken::CODE)
                        .emit()
                        .ok();
                    self.mark_error();
                    self.close_and_add_child();
                } else {
                    self.advance(); // "namespace"
                    self.push(State::OpaqueTypeComma);
                }
            }
            "type" => {
                self.set_kind(NodeKind::TypeVal);
                self.advance();
                self.close_and_add_child();
            }
            "any" => {
                self.set_kind(NodeKind::AnyType);
                self.advance();
                self.close_and_add_child();
            }

            "unit" | "()" => {
                self.set_kind(NodeKind::UnitType);
                self.advance();
                self.close_and_add_child();
            }
            "bool" => {
                self.set_kind(NodeKind::BoolType);
                self.advance();
                self.close_and_add_child();
            }
            "never" => {
                self.set_kind(NodeKind::NeverType);
                self.advance();
                self.close_and_add_child();
            }
            // Signless integers: i8, i16, i32, i64, i128, i1, ...
            t if t.starts_with('i')
                && t.len() > 1
                && t[1..].chars().all(|c| c.is_ascii_digit()) =>
            {
                self.set_kind(NodeKind::IntegerType);
                self.advance();
                self.close_and_add_child();
            }
            "f16" | "bf16" | "f32" | "f64" | "f80" | "f128" | "ppc_f128" => {
                self.set_kind(NodeKind::FloatType);
                self.advance();
                self.close_and_add_child();
            }
            // Type transformer call: !@Func(%T, %U)
            _ if self.at(IrTokenKind::At) => {
                self.set_kind(NodeKind::TypeCall);
                self.eat_global_ref(emitter); // @FuncName
                // Optional CT arg list: (%T, %val, ...)
                if self.at(IrTokenKind::LParen) {
                    self.advance(); // (
                    while !self.at(IrTokenKind::RParen) && !self.at_eof() {
                        // Each arg is an SSA value or type
                        match self.peek() {
                            IrTokenKind::Percentage => {
                                self.eat_value_id(emitter);
                            }
                            IrTokenKind::Bang => {
                                self.parse_native(State::Type, emitter);
                            }
                            _ => {
                                self.advance();
                            }
                        }
                        if !self.eat(IrTokenKind::Comma) {
                            break;
                        }
                    }
                    self.expect(IrTokenKind::RParen, emitter);
                }
                self.close_and_add_child();
            }

            _ => {
                // Try dialect dispatch on the FIRST identifier (stem) BEFORE
                // eating anything.  Dialects own their token consumption and
                // start at the first token (e.g. MemDialect starts at "mem"
                // and eats "mem", ".", "ref", "<" itself).
                let first = self.peek_text().to_string();
                let start_token = self.pos();
                if let Some(handler) = self.scan_for_handler(&first, ParseContext::TypeInner) {
                    if let Some(parser) = handler.get_cst_parser() {
                        let item = self.alloc_str(&first);
                        self.current_op_name =
                            Some(unsafe { std::mem::transmute::<&str, &'buf str>(item) });
                        self.current_op_span = Span::new(start_token.value() as usize, first.len());
                        self.set_op_plugin_hint(Some(item), parser.name(), parser.flags(item));
                        parser.parse(self, ParseContext::TypeInner, emitter);
                        self.current_op_name = None;
                        self.current_op_span = Span::new(0, 0);
                        return;
                    }
                }

                // No dialect handler — eat the full dotted ident as a
                // NamedType or GenericType.
                if self.eat_dotted_ident() == 0 {
                    self.push(State::RecoverToModule);
                    return;
                }
                self.set_kind(NodeKind::NamedType);
                if self.eat(IrTokenKind::LParen) {
                    self.set_kind(NodeKind::GenericType);
                    // GenericArgs / GenericArgsNext already consume `>` and close
                    // the node — GenericTypeClose would be a redundant double-close.
                    self.push(State::GenericArgs);
                } else {
                    self.close_and_add_child();
                }
            }
        }
    }

    // #attr = <attr>  |  #attr = extend(#base) { extra }
    fn handle_attr_alias(&mut self, emitter: &Emitter<'_, TokenIndex>) {
        self.open_node(NodeKind::AttrAlias);
        self.advance(); // #
        if self.eat_dotted_ident() == 0 {
            let found = self.peek_text().to_string();
            emitter
                .error(
                    self.pos,
                    ExpectedToken::message("an attribute alias name after `#`", &found),
                )
                .code(ExpectedToken::CODE)
                .emit()
                .ok();
            self.has_error = true;
            self.push(State::RecoverToModule);
            return;
        }
        self.expect(IrTokenKind::Eq, emitter); // =

        // `extend(#base) { extra }` form
        if self.peek_text() == "extend" {
            self.push_then(State::ExtendAttr, State::AliasFinish);
            return;
        }

        // Hash is optional since we're inside the attribute alias context.
        self.eat(IrTokenKind::Hash);

        // RHS doesn't start with an identifier — could be `{ }`, `[...]`, literal, etc.
        // Delegate entirely to AttrValue.
        let start_token = self.pos();
        if self.eat_dotted_ident() == 0 {
            self.push_then(State::AttrValue, State::AliasFinish);
            return;
        }
        let end_token = self.pos();

        let (item_name, span) = self.assemble_op_name(start_token, end_token);

        if let Some(handler) = self.scan_for_handler(item_name, ParseContext::AttrAlias) {
            if let Some(parser) = handler.get_cst_parser() {
                let item = self.alloc_str(&item_name);
                self.current_op_name =
                    Some(unsafe { std::mem::transmute::<&str, &'buf str>(item) });
                self.current_op_span = span;
                // AttrAlias node is open — stamp dialect on it
                self.set_op_plugin_hint(Some(item), parser.name(), parser.flags(item));
                parser.parse(self, ParseContext::AttrAlias, emitter);
                self.current_op_name = None;
                self.current_op_span = Span::new(0, 0);
                return;
            }
        }

        self.push_then(State::AttrValue, State::AliasFinish);
    }

    fn handle_alias_finish(&mut self, _emitter: &Emitter<'_, TokenIndex>) {
        self.eat_semi();
        self.close_and_add_child();
    }

    fn handle_attr_value(&mut self, emitter: &Emitter<'_, TokenIndex>) {
        // All sync paths close AttrEntry before returning.
        // Async paths push AttrValueClose which closes it.
        self.open_node(NodeKind::AttrEntry);

        match self.peek() {
            // Literals (including -42, -3.14 via eat_literal's minus handling)
            _ if self.eat_literal(emitter) => {
                self.close_and_add_child(); // close AttrEntry
            }

            IrTokenKind::Percentage => {
                self.eat_value_id(emitter);
                self.close_and_add_child();
            }

            // Keyword constants
            IrTokenKind::Identifier
                if matches!(
                    self.peek_text().borrow(),
                    "true" | "false" | "null" | "undef" | "zeroinit" | "none"
                ) =>
            {
                self.advance();
                self.close_and_add_child();
            }

            // Type value: !i64  !ptr(!u8)  etc.
            IrTokenKind::Bang => {
                self.push_then(State::Type, State::AttrValueClose);
            }

            // Global reference: @name
            IrTokenKind::At => {
                self.eat_global_ref(emitter);
                self.close_and_add_child();
            }

            // Nested attr dict: { key = val, ... }
            IrTokenKind::LBrace => {
                self.advance(); // {
                self.push_then(State::AttrDictNested, State::AttrValueClose);
            }

            // Array / list: [ val, val, ... ]
            IrTokenKind::LBracket => {
                self.advance(); // [
                self.push_then(State::AttrArrayItems, State::AttrValueClose);
            }

            // Tuple / paren group: ( val, val )
            IrTokenKind::LParen => {
                self.advance(); // (
                self.push_then(State::AttrArrayItems, State::AttrValueClose);
            }

            // Dialect attribute value: `#dialect.name<...>` or `#dialect.name`
            //
            // Excluded sigils that mean something else at this position:
            //   #loc(...)  → handled upstream (LocAnnot)
            //   #const     → compile-time annotation, not a value
            //   #{         → explicit attr dict (at_attr_dict handled above)
            IrTokenKind::Hash
                if self.peek_kind_at(1) == IrTokenKind::Identifier
                    && !matches!(self.peek_text_at(1).borrow(), "loc" | "const") =>
            {
                // Repurpose the open AttrEntry checkpoint as DialectAttr so all
                // consumed tokens (#, name, <...>) land inside the correct node.
                self.set_kind(NodeKind::DialectAttr);

                let name_start = self.pos();
                self.advance(); // #
                self.eat_dotted_ident(); // dialect.name (e.g. "llvm.tbaa")
                let name_end = self.pos();
                let (item_name, span) = self.assemble_op_name(name_start, name_end);

                // Try dialect CST handler for ParseContext::AttrValue.
                if let Some(handler) = self.scan_for_handler(&item_name, ParseContext::AttrValue) {
                    if let Some(parser) = handler.get_cst_parser() {
                        let item = self.alloc_str(&item_name);
                        self.current_op_name =
                            Some(unsafe { std::mem::transmute::<&str, &'buf str>(item) });
                        self.current_op_span = span;
                        self.set_op_plugin_hint(Some(item), parser.name(), parser.flags(item));
                        parser.parse(self, ParseContext::AttrValue, emitter);
                        self.current_op_name = None;
                        self.current_op_span = Span::new(0, 0);
                        // dialect closes DialectAttr (was AttrEntry) via AttrValueClose
                        return;
                    }
                }

                // Generic fallback: consume optional `{ key = val, ... }` body.
                // Dialects can parse anything they want above; unrecognised attrs
                // fall back to a structured attr-dict body for lossless round-trip.
                if self.at(IrTokenKind::LBrace) {
                    // Push AttrValueClose FIRST (runs last) so it closes DialectAttr.
                    self.push(State::AttrValueClose);
                    self.parse_native(State::AttrDict, emitter);
                } else {
                    self.close_and_add_child(); // DialectAttr — no body
                }
            }

            // Plain identifier — op name, enum variant, or named constant
            IrTokenKind::Identifier => {
                let name_start = self.pos();
                self.eat_dotted_ident();
                let name_end = self.pos();
                let (item_name, span) = self.assemble_op_name(name_start, name_end);
                if let Some(handler) = self.scan_for_handler(&item_name, ParseContext::AttrValue) {
                    if let Some(parser) = handler.get_cst_parser() {
                        let item = self.alloc_str(&item_name);
                        self.current_op_name =
                            Some(unsafe { std::mem::transmute::<&str, &'buf str>(item) });
                        self.current_op_span = span;
                        // AttrEntry is open — stamp dialect on it
                        self.set_op_plugin_hint(Some(item), parser.name(), parser.flags(item));
                        parser.parse(self, ParseContext::AttrValue, emitter);
                        self.current_op_name = None;
                        self.current_op_span = Span::new(0, 0);
                        // dialect is responsible for closing AttrEntry via AttrValueClose
                        return;
                    }
                }
                // A bare identifier with no dialect handler is an identifier
                // attribute value (e.g. a register name `x0` in `in = [x0, x1]`).
                // Repurpose the AttrEntry as a Name node → `IrAttrValue::Id`.
                self.set_kind(NodeKind::Name);
                self.close_and_add_child();
            }

            _ => {
                let found = self.peek_text().to_string();
                self.mark_error();
                emitter
                    .error(
                        self.pos,
                        ExpectedToken::message("an attribute value", &found),
                    )
                    .code(ExpectedToken::CODE)
                    .begin_annotation()
                    .help(
                        None,
                        AnnotatedString::builder()
                            .plain("Attribute values can be: literals ")
                            .styled("`42`", diag::EXAMPLE)
                            .plain(", types ")
                            .styled("`!i64`", diag::TYPE)
                            .plain(", globals ")
                            .styled("`@name`", diag::EXAMPLE)
                            .plain(", SSA values ")
                            .styled("`%name`", diag::EXAMPLE)
                            .plain(", dicts ")
                            .styled("`{ k = v }`", diag::EXAMPLE)
                            .plain(", or arrays ")
                            .styled("`[ v, v ]`", diag::EXAMPLE)
                            .build(),
                    )
                    .end_annotation()
                    .emit()
                    .ok();
                self.advance(); // skip bad token to avoid infinite loop
                self.close_and_add_child();
            }
        }
    }

    fn handle_attr_dict_nested(&mut self, emitter: &Emitter<'_, TokenIndex>) {
        // parent close handles node
        if self.eat(IrTokenKind::RBrace) {
            return;
        }

        if self.at_eof() {
            return;
        }

        // key = value
        match self.peek() {
            IrTokenKind::StringLiteral => {
                self.open_node(NodeKind::Literal);
                self.advance();
                self.close_and_add_child();
            }
            IrTokenKind::At => {
                self.eat_global_ref(emitter);
            }
            _ => {
                self.eat_dotted_name(emitter);
            }
        }
        self.expect(IrTokenKind::Eq, emitter);
        self.push_then(State::AttrValue, State::AttrDictNestedNext);
    }

    fn handle_attr_entry_finish(&mut self, _emitter: &Emitter<'_, TokenIndex>) {
        // AttrEntry was already closed by handle_attr_value (sync) or AttrValueClose (async).
        // Just eat optional comma and loop back.
        self.eat(IrTokenKind::Comma);
        self.push(State::AttrDictEntries);
    }
}

// MARK: Attr dict / array / meta / loc / fastmath
impl<'buf> Parser<'buf> {
    fn handle_attr_value_close(&mut self, _emitter: &Emitter<'_, TokenIndex>) {
        self.close_and_add_child(); // closes AttrEntry opened by handle_attr_value
    }

    fn handle_attr_dict(&mut self, emitter: &Emitter<'_, TokenIndex>) {
        self.open_node(NodeKind::AttrDict);
        if self.at(IrTokenKind::Hash) {
            self.advance(); // consume optional `#` sigil in `#{ key = val }`
        }
        self.expect(IrTokenKind::LBrace, emitter);
        self.push(State::AttrDictEntries);
    }

    fn handle_attr_dict_entries(&mut self, emitter: &Emitter<'_, TokenIndex>) {
        if self.eat(IrTokenKind::RBrace) {
            self.close_and_add_child(); // close AttrDict
            return;
        }
        if self.at_eof() {
            emitter
                .error(self.pos, Unterminated::message("attribute dict", "`}`"))
                .code(Unterminated::CODE)
                .emit()
                .ok();
            self.close_and_add_child();
            return;
        }
        // key = value
        let key_ok = match self.peek() {
            IrTokenKind::StringLiteral => {
                self.open_node(NodeKind::Literal);
                self.advance();
                self.close_and_add_child();
                true
            }
            IrTokenKind::At => self.eat_global_ref(emitter),
            _ => self.eat_dotted_name(emitter),
        };
        if !key_ok {
            // Key parse failed; mark_error was already set by the helper.
            // Re-push ourselves so the loop continues; stuck_guard will
            // advance past the bad token before we run again.
            self.push(State::AttrDictEntries);
            return;
        }
        // `key = value` — or a bare marker `key` (no `=`), which the converter
        // records with a `Unit` value (e.g. `#{ show_vm_bytecode }`).
        if self.eat(IrTokenKind::Eq) {
            self.push_then(State::AttrValue, State::AttrEntryFinish);
        } else {
            self.push(State::AttrEntryFinish);
        }
    }

    fn handle_attr_dict_nested_next(&mut self, _emitter: &Emitter<'_, TokenIndex>) {
        self.eat(IrTokenKind::Comma);
        self.push(State::AttrDictNested);
    }

    fn handle_attr_array_items(&mut self, emitter: &Emitter<'_, TokenIndex>) {
        if self.eat(IrTokenKind::RBracket)
            || self.eat(IrTokenKind::RParen)
            || self.eat(IrTokenKind::RBrace)
        {
            return; // closer consumed; AttrValueClose closes parent AttrEntry
        }
        if self.at_eof() {
            emitter
                .error(self.pos, Unterminated::message("array literal", "`]`"))
                .code(Unterminated::CODE)
                .emit()
                .ok();
            return;
        }
        self.push_then(State::AttrValue, State::AttrArrayItemNext);
    }

    fn handle_attr_array_item_next(&mut self, _emitter: &Emitter<'_, TokenIndex>) {
        self.eat(IrTokenKind::Comma); // optional trailing comma
        self.push(State::AttrArrayItems);
    }

    fn handle_loc_annot(&mut self, emitter: &Emitter<'_, TokenIndex>) {
        self.open_node(NodeKind::LocAnnot);
        self.advance(); // #
        self.expect_keyword("loc", emitter);
        self.expect(IrTokenKind::LParen, emitter);
        // file reference: $alias or "string"
        match self.peek() {
            IrTokenKind::Dollar => {
                self.advance(); // $
                self.eat_dotted_ident(); // alias name
            }
            IrTokenKind::StringLiteral => {
                self.advance();
            }
            _ => {
                let found = self.peek_text().to_string();
                emitter
                    .error(
                        self.pos,
                        ExpectedToken::message(
                            "a file reference `$alias` or `\"path\"` in `#loc(...)`",
                            &found,
                        ),
                    )
                    .code(ExpectedToken::CODE)
                    .emit()
                    .ok();
                self.mark_error();
            }
        }
        if self.eat(IrTokenKind::Comma) {
            // line
            self.eat(IrTokenKind::IntLiteral);
            if self.eat(IrTokenKind::Comma) {
                // col
                self.eat(IrTokenKind::IntLiteral);
            }
        }
        self.expect(IrTokenKind::RParen, emitter);
        self.close_and_add_child();
    }
}

// MARK: Type handlers
impl<'buf> Parser<'buf> {
    fn handle_ptr_type_close(&mut self, emitter: &Emitter<'_, TokenIndex>) {
        self.expect(IrTokenKind::RParen, emitter);
        self.close_and_add_child();
    }

    fn handle_angle_close(&mut self, emitter: &Emitter<'_, TokenIndex>) {
        self.expect(IrTokenKind::RParen, emitter);
        self.close_and_add_child();
    }

    fn handle_complex_type_close(&mut self, emitter: &Emitter<'_, TokenIndex>) {
        self.expect(IrTokenKind::RParen, emitter);
        self.close_and_add_child();
    }

    fn handle_reg_type_close(&mut self, emitter: &Emitter<'_, TokenIndex>) {
        // !reg<class_name>  where class_name is an identifier
        if self.at(IrTokenKind::Identifier) {
            self.advance(); // register class name
        }
        self.expect(IrTokenKind::RParen, emitter);
        self.close_and_add_child();
    }

    fn handle_vec_type_close(&mut self, emitter: &Emitter<'_, TokenIndex>) {
        // After element type: expect `, N >` where N is an int, `[N]`, or a
        // `%name` const-generic dim.
        if self.expect(IrTokenKind::Comma, emitter) {
            match self.peek() {
                IrTokenKind::IntLiteral | IrTokenKind::Question => {
                    self.advance();
                }
                IrTokenKind::Percentage => {
                    self.advance(); // %
                    self.advance(); // name
                }
                _ => {
                    let found = self.peek_text().to_string();
                    emitter
                        .error(
                            self.pos,
                            ExpectedToken::message("an integer dimension in `!vec(T, N)`", &found),
                        )
                        .code(ExpectedToken::CODE)
                        .emit()
                        .ok();
                    self.mark_error();
                }
            }
        }
        self.expect(IrTokenKind::RParen, emitter);
        self.close_and_add_child();
    }

    fn handle_array_type_dim(&mut self, emitter: &Emitter<'_, TokenIndex>) {
        // After element type: expect `, N >`  where N is int, `?`, or `%name`.
        if self.expect(IrTokenKind::Comma, emitter) {
            match self.peek() {
                IrTokenKind::IntLiteral | IrTokenKind::Question => {
                    self.advance();
                }
                IrTokenKind::Percentage => {
                    self.advance(); // %
                    self.advance(); // name
                }
                _ => {
                    let found = self.peek_text().to_string();
                    emitter
                        .error(
                            self.pos,
                            ExpectedToken::message(
                                "an integer or `?` dimension in `!array(T, N)`",
                                &found,
                            ),
                        )
                        .code(ExpectedToken::CODE)
                        .emit()
                        .ok();
                    self.mark_error();
                }
            }
        }
        self.expect(IrTokenKind::RParen, emitter);
        self.close_and_add_child();
    }

    fn handle_memref_type_dims(&mut self, _emitter: &Emitter<'_, TokenIndex>) {
        // After element type: comma then dim or named attr, or close.
        if self.eat(IrTokenKind::Comma) && !self.at(IrTokenKind::RParen) {
            if self.at(IrTokenKind::Identifier) {
                self.push(State::MemrefTypeAttrList);
            } else {
                self.push(State::MemrefTypeNextDim);
            }
        } else {
            self.push(State::AngleClose);
        }
    }

    fn handle_memref_type_next_dim(&mut self, _emitter: &Emitter<'_, TokenIndex>) {
        match self.peek() {
            IrTokenKind::IntLiteral | IrTokenKind::Question => {
                self.advance();
            }
            IrTokenKind::Percentage => {
                // %ssa dim
                self.advance(); // %
                self.advance(); // name
            }
            _ => {}
        }
        if self.eat(IrTokenKind::Comma) && !self.at(IrTokenKind::RParen) {
            if self.at(IrTokenKind::Identifier) {
                // Named attr — switch to attr list mode
                self.push(State::MemrefTypeAttrList);
            } else {
                self.push(State::MemrefTypeNextDim);
            }
        } else {
            self.push(State::AngleClose);
        }
    }

    // == Named attrs after dims: `layout = #map, space = 1`
    fn handle_memref_type_attr_list(&mut self, emitter: &Emitter<'_, TokenIndex>) {
        self.open_node(NodeKind::AttrDict);
        loop {
            if !self.at(IrTokenKind::Identifier) {
                break;
            }
            // Key as Name node
            self.open_node(NodeKind::Name);
            self.advance();
            self.close_and_add_child();
            if !self.expect(IrTokenKind::Eq, emitter) {
                break;
            }
            // Value as AttrEntry node wrapping a typed child
            self.open_node(NodeKind::AttrEntry);
            if self.at(IrTokenKind::Hash) {
                // `#alias` or `#dialect.name(...)` → DialectAttr child
                self.open_node(NodeKind::DialectAttr);
                self.advance(); // #
                self.eat_generic_attr_value_tokens(); // name + optional body
                self.close_and_add_child();
            } else if !self.eat_literal(emitter) {
                // fallback: eat raw tokens (no structured node)
                self.eat_generic_attr_value_tokens();
            }
            self.close_and_add_child(); // AttrEntry

            if !self.eat(IrTokenKind::Comma) {
                break;
            }
            if self.at(IrTokenKind::RParen) {
                break;
            }
        }
        self.close_and_add_child(); // AttrDict
        self.push(State::AngleClose);
    }

    /// Eat an attr value as balanced tokens — stops at unmatched `,` or `>`.
    /// Handles: `#alias`, `#affine.map(...) -> expr`, integers, strings, etc.
    fn eat_generic_attr_value_tokens(&mut self) {
        let mut depth: usize = 0;
        loop {
            match self.peek() {
                IrTokenKind::FileStart => break,
                IrTokenKind::LParen
                | IrTokenKind::LBracket
                | IrTokenKind::LBrace
                | IrTokenKind::LParen => {
                    depth += 1;
                    self.advance();
                }
                IrTokenKind::RParen | IrTokenKind::RBracket | IrTokenKind::RBrace => {
                    if depth == 0 {
                        break;
                    }
                    depth -= 1;
                    self.advance();
                }
                IrTokenKind::RParen => {
                    if depth == 0 {
                        break;
                    }
                    depth -= 1;
                    self.advance();
                }
                IrTokenKind::Comma => {
                    if depth == 0 {
                        break;
                    }
                    self.advance();
                }
                _ => {
                    self.advance();
                }
            }
        }
    }

    fn handle_tensor_type_dims(&mut self, _emitter: &Emitter<'_, TokenIndex>) {
        if self.eat(IrTokenKind::Comma) {
            self.push(State::TensorTypeNextDim);
        } else {
            self.push(State::AngleClose);
        }
    }

    fn handle_tensor_type_next_dim(&mut self, _emitter: &Emitter<'_, TokenIndex>) {
        match self.peek() {
            IrTokenKind::IntLiteral | IrTokenKind::Question => {
                self.advance();
            }
            IrTokenKind::Percentage => {
                self.advance(); // %
                self.advance(); // name
            }
            _ => {}
        }
        if self.eat(IrTokenKind::Comma) && !self.at(IrTokenKind::RParen) {
            self.push(State::TensorTypeNextDim);
        } else {
            self.push(State::AngleClose);
        }
    }

    fn handle_tuple_type_next(&mut self, emitter: &Emitter<'_, TokenIndex>) {
        if self.eat(IrTokenKind::Comma) && !self.at(IrTokenKind::RParen) {
            self.push_then(State::Type, State::TupleTypeNext);
        } else {
            self.expect(IrTokenKind::RParen, emitter);
            self.close_and_add_child();
        }
    }

    fn handle_opaque_type_comma(&mut self, emitter: &Emitter<'_, TokenIndex>) {
        self.expect(IrTokenKind::Comma, emitter);
        if self.at(IrTokenKind::StringLiteral) {
            self.advance(); // "data"
        } else {
            let found = self.peek_text().to_string();
            emitter
                .error(
                    self.pos,
                    ExpectedToken::message("a string literal for opaque type data", &found),
                )
                .code(ExpectedToken::CODE)
                .emit()
                .ok();
            self.mark_error();
        }
        self.push(State::OpaqueTypeClose);
    }

    fn handle_opaque_type_close(&mut self, emitter: &Emitter<'_, TokenIndex>) {
        self.expect(IrTokenKind::RParen, emitter);
        self.close_and_add_child();
    }

    // !fn<T1, T2, ..., TN>  — all types listed, no arrow syntax required
    fn handle_func_type_close(&mut self, _emitter: &Emitter<'_, TokenIndex>) {
        if self.eat(IrTokenKind::RParen) {
            // !fn<> — zero-arg void fn
            self.close_and_add_child();
            return;
        }
        self.push_then(State::Type, State::FuncTypeNext);
    }

    fn handle_generic_type_close(&mut self, emitter: &Emitter<'_, TokenIndex>) {
        self.expect(IrTokenKind::RParen, emitter);
        self.close_and_add_child();
    }

    fn handle_generic_args(&mut self, _emitter: &Emitter<'_, TokenIndex>) {
        if self.eat(IrTokenKind::RParen) {
            self.close_and_add_child();
            return;
        }
        self.push_then(State::GenericArg, State::GenericArgsNext);
    }

    fn handle_generic_arg(&mut self, emitter: &Emitter<'_, TokenIndex>) {
        // A generic arg can be a type, a literal constant, or an attribute value.
        match self.peek() {
            IrTokenKind::Bang => {
                self.parse_native(State::Type, emitter);
            }
            // Attribute arg: `#dialect.name { ... }` or `#alias`
            IrTokenKind::Hash => {
                self.parse_native(State::AttrValue, emitter);
            }
            _ if self.eat_literal(emitter) => {}
            IrTokenKind::Identifier => {
                self.eat_dotted_ident();
            }
            _ => {
                self.parse_native(State::Type, emitter);
            }
        }
    }

    fn handle_generic_args_next(&mut self, emitter: &Emitter<'_, TokenIndex>) {
        if self.eat(IrTokenKind::Comma) && !self.at(IrTokenKind::RParen) {
            self.push_then(State::GenericArg, State::GenericArgsNext);
        } else {
            self.expect(IrTokenKind::RParen, emitter);
            self.close_and_add_child();
        }
    }
}

// MARK: FuncTypeNext (helper state for !fn<...>)
impl<'buf> Parser<'buf> {
    fn handle_func_type_next(&mut self, emitter: &Emitter<'_, TokenIndex>) {
        if self.eat(IrTokenKind::Comma) && !self.at(IrTokenKind::RParen) {
            self.push_then(State::Type, State::FuncTypeNext);
        } else {
            self.expect(IrTokenKind::RParen, emitter);
            self.close_and_add_child();
        }
    }
}

// MARK: File / Import / Struct / Func decls
impl<'buf> Parser<'buf> {
    // #name = loc("filepath")
    fn handle_file_decl(&mut self, emitter: &Emitter<'_, TokenIndex>) {
        self.open_node(NodeKind::FileDecl);
        self.advance(); // #
        self.eat_dotted_ident(); // alias name
        self.expect(IrTokenKind::Eq, emitter);
        self.expect_keyword("loc", emitter);
        self.expect(IrTokenKind::LParen, emitter);
        match self.peek() {
            IrTokenKind::StringLiteral => {
                self.advance();
            }
            IrTokenKind::Dollar => {
                self.advance();
                self.eat_dotted_ident();
            }
            _ => {
                let found = self.peek_text().to_string();
                emitter
                    .error(
                        self.pos,
                        ExpectedToken::message("a file path string in `loc(...)`", &found),
                    )
                    .code(ExpectedToken::CODE)
                    .emit()
                    .ok();
                self.mark_error();
            }
        }
        self.expect(IrTokenKind::RParen, emitter);
        self.eat_semi();
        self.close_and_add_child();
    }

    fn handle_import_decl(&mut self, emitter: &Emitter<'_, TokenIndex>) {
        self.open_node(NodeKind::ImportDecl);
        self.advance(); // import
        // module path: "path/to/module"  or  @name
        match self.peek() {
            IrTokenKind::StringLiteral => {
                self.advance();
            }
            IrTokenKind::At => {
                self.eat_global_ref(emitter);
            }
            _ => {
                let found = self.peek_text().to_string();
                emitter
                    .error(
                        self.pos,
                        ExpectedToken::message("a module path after `import`", &found),
                    )
                    .code(ExpectedToken::CODE)
                    .emit()
                    .ok();
                self.mark_error();
            }
        }
        self.eat_semi();
        self.close_and_add_child();
    }

    fn handle_aggregate_fields(&mut self, emitter: &Emitter<'_, TokenIndex>) {
        if self.eat(IrTokenKind::RBrace) {
            self.eat_semi();
            self.close_and_add_child();
            return;
        }
        if self.at_eof() {
            emitter
                .error(self.pos, Unterminated::message("aggregate body", "`}`"))
                .code(Unterminated::CODE)
                .emit()
                .ok();
            self.error_and_recover(State::RecoverToModule);
            return;
        }
        // field_name : !type [optional meta/loc] ,
        self.open_node(NodeKind::AggregateField);
        if !self.eat_name(emitter) {
            self.mark_error();
            self.close_and_add_child();
            self.error_and_recover(State::RecoverToModule);
            return;
        }
        if !self.expect(IrTokenKind::Colon, emitter) {
            self.close_and_add_child();
            self.push(State::AggregateFields);
            return;
        }
        self.push_then(State::Type, State::StructFieldAnnot);
    }

    fn handle_struct_field_annot(&mut self, emitter: &Emitter<'_, TokenIndex>) {
        // Optional attr dict: `#{ align = 8 }` or `{ align = 8 }`
        if self.at_attr_dict() {
            self.parse_native(State::AttrDict, emitter);
        }
        // Optional #loc(...)
        if self.at(IrTokenKind::Hash) && self.peek_text_at(1) == "loc" {
            self.push_then(State::LocAnnot, State::StructFieldFinish);
            return;
        }
        self.push(State::StructFieldFinish);
    }

    fn handle_struct_field_finish(&mut self, _emitter: &Emitter<'_, TokenIndex>) {
        self.eat(IrTokenKind::Comma);
        self.close_and_add_child(); // StructField
        self.push(State::AggregateFields);
    }

    // Called after ParamList pops
    fn handle_func_def_after_params(&mut self, _emitter: &Emitter<'_, TokenIndex>) {
        if self.eat(IrTokenKind::Arrow) {
            self.push_then(State::Type, State::FuncDefFinish);
        } else {
            self.push(State::FuncDefFinish);
        }
    }

    fn handle_func_def_finish(&mut self, _emitter: &Emitter<'_, TokenIndex>) {
        // Optional attr dict: `{ cc = "..." }` or `#{ cc = "..." }`
        if self.at_attr_dict() {
            self.push_then(State::AttrDict, State::FuncDefFinish);
            return;
        }
        // Optional #loc(...)
        if self.at(IrTokenKind::Hash) && self.peek_text_at(1) == "loc" {
            self.push_then(State::LocAnnot, State::FuncDefFinish);
            return;
        }
        // Body region
        if self.at(IrTokenKind::LBrace) {
            self.push_then(State::Region, State::FuncDefClose);
            return;
        }
        // Forward declaration (no body)
        self.eat_semi();
        self.close_and_add_child();
    }

    fn handle_func_def_close(&mut self, _emitter: &Emitter<'_, TokenIndex>) {
        self.eat_semi();
        self.close_and_add_child(); // FuncDef
    }

    fn handle_param_list(&mut self, emitter: &Emitter<'_, TokenIndex>) {
        self.open_node(NodeKind::ParamList);
        if !self.expect(IrTokenKind::LParen, emitter) {
            self.close_and_add_child();
            self.push(State::FuncDefAfterParams);
            return;
        }
        self.push(State::ParamListNext);
    }

    fn handle_param_list_next(&mut self, emitter: &Emitter<'_, TokenIndex>) {
        if self.eat(IrTokenKind::RParen) {
            self.close_and_add_child(); // ParamList
            self.push(State::FuncDefAfterParams);
            return;
        }
        if self.at_eof() {
            emitter
                .error(self.pos, Unterminated::message("parameter list", "`)`"))
                .code(Unterminated::CODE)
                .emit()
                .ok();
            self.close_and_add_child();
            self.push(State::FuncDefAfterParams);
            return;
        }
        self.push_then(State::Param, State::ParamFinish);
    }

    fn handle_param(&mut self, emitter: &Emitter<'_, TokenIndex>) {
        self.open_node(NodeKind::Param);
        // Optional `#const` prefix: a consteval param (must resolve at compile
        // time). On a `!type` param this marks a consteval type param, e.g.
        // `#const %T: !type`. Bare `%T: !type` is a constexpr type value.
        if self.at(IrTokenKind::Hash) && self.peek_text_at(1) == "const" {
            self.open_node(NodeKind::ConstAnnot);
            self.advance(); // #
            self.advance(); // const
            self.close_and_add_child();
        }
        // varargs: ...  (single DotDotDot token from lexer). Retag the node so
        // the converter can flip `FuncFlags::VARIADIC`.
        if self.at(IrTokenKind::DotDotDot) {
            self.set_kind(NodeKind::VariadicMarker);
            self.advance();
            self.close_and_add_child();
            return;
        }
        // %name : !type
        if !self.eat_value_id(emitter) {
            self.mark_error();
            self.close_and_add_child();
            return; // stuck_guard in dispatch loop advances past bad token
        }
        if self.eat(IrTokenKind::Colon) {
            self.push_then(State::Type, State::ParamTypeAnnot);
        } else {
            // Missing `:` — mark error; stuck_guard will advance if pos is unchanged
            self.mark_error();
            self.close_and_add_child();
        }
    }

    fn handle_param_type_annot(&mut self, emitter: &Emitter<'_, TokenIndex>) {
        // Optional attr dict: `#{ range = [0, 100] }` or `{ range = [0, 100] }`
        if self.at_attr_dict() {
            self.parse_native(State::AttrDict, emitter);
        }
        // Optional #loc after the param type
        if self.at(IrTokenKind::Hash) && self.peek_text_at(1) == "loc" {
            self.push_then(State::LocAnnot, State::ParamTypeAnnot);
            return;
        }
        self.close_and_add_child(); // Param
    }

    fn handle_param_finish(&mut self, _emitter: &Emitter<'_, TokenIndex>) {
        self.eat(IrTokenKind::Comma);
        self.push(State::ParamListNext);
    }

    fn handle_closure_param_list(&mut self, emitter: &Emitter<'_, TokenIndex>) {
        self.open_node(NodeKind::ParamList);
        if !self.expect(IrTokenKind::LParen, emitter) {
            self.close_and_add_child();
            self.push(State::ClosureAfterParams);
            return;
        }
        self.push(State::ClosureParamListNext);
    }

    fn handle_closure_param_list_next(&mut self, emitter: &Emitter<'_, TokenIndex>) {
        if self.eat(IrTokenKind::RParen) {
            self.close_and_add_child(); // ParamList
            self.push(State::ClosureAfterParams);
            return;
        }
        if self.at_eof() {
            emitter
                .error(
                    self.pos,
                    Unterminated::message("closure parameter list", "`)`"),
                )
                .code(Unterminated::CODE)
                .emit()
                .ok();
            self.close_and_add_child();
            self.push(State::ClosureAfterParams);
            return;
        }
        self.push_then(State::Param, State::ClosureParamFinish);
    }

    fn handle_closure_param_finish(&mut self, _emitter: &Emitter<'_, TokenIndex>) {
        self.eat(IrTokenKind::Comma);
        self.push(State::ClosureParamListNext);
    }

    fn handle_closure_after_params(&mut self, _emitter: &Emitter<'_, TokenIndex>) {
        if self.eat(IrTokenKind::Arrow) {
            self.push_then(State::Type, State::GenericOpTail);
        } else {
            self.push(State::GenericOpTail);
        }
    }
}

// MARK: Block / Region
impl<'buf> Parser<'buf> {
    pub fn eat_block_label(&mut self, emitter: &Emitter<'_, TokenIndex>) -> bool {
        self.open_node(NodeKind::BlockLabel);
        if !self.expect(IrTokenKind::Caret, emitter) {
            self.mark_error();
            self.close_and_add_child();
            return false;
        }
        if !self.expect(IrTokenKind::Identifier, emitter) {
            self.mark_error();
            self.close_and_add_child();
            return false;
        }
        self.close_and_add_child();
        true
    }

    fn handle_region(&mut self, emitter: &Emitter<'_, TokenIndex>) {
        // Check the *owning op's* checkpoint BEFORE `open_node` pushes the
        // Region's own (hint-less) checkpoint. An `asm.block`'s body is
        // bare-mnemonic machine code → switch body-op dispatch to the arch's
        // `AsmBody` context for this region.
        if matches!(
            self.checkpoints.last().and_then(|c| c.op_name_hint),
            Some(OpKind::Plugin { dialect, .. }) if dialect == "asm"
        ) {
            self.asm_arch = Some(dark_lang_features::cpu::CpuArch::AArch64);
        }
        self.open_node(NodeKind::Region);
        if !self.expect(IrTokenKind::LBrace, emitter) {
            self.mark_error();
            self.close_and_add_child();
            return;
        }
        self.push(State::RegionBody);
    }

    fn handle_region_body(&mut self, _emitter: &Emitter<'_, TokenIndex>) {
        if self.eat(IrTokenKind::RBrace) || self.at_eof() {
            self.asm_arch = None; // leave any asm.block body context
            self.close_and_add_child(); // Region
            return;
        }
        self.push_then(State::Block, State::RegionBody);
    }

    fn handle_block(&mut self, emitter: &Emitter<'_, TokenIndex>) {
        self.open_node(NodeKind::Block);
        if !self.eat_block_label(emitter) {
            self.error_and_recover(State::RecoverToBlock);
            return;
        }
        if self.at(IrTokenKind::LParen) {
            self.advance(); // (
            self.open_node(NodeKind::BlockArgs); // wrap all BlockArg nodes
            self.push(State::BlockArg);
        } else {
            self.push(State::BlockArgFinish);
        }
    }

    fn handle_block_arg(&mut self, emitter: &Emitter<'_, TokenIndex>) {
        if self.at(IrTokenKind::RParen) {
            // close BlockArgs container, then finish
            self.close_and_add_child(); // BlockArgs
            self.push(State::BlockArgFinish);
            return;
        }
        self.open_node(NodeKind::BlockArg);
        if !self.eat_value_id(emitter) {
            self.mark_error();
            self.close_and_add_child(); // BlockArg (error)
            self.close_and_add_child(); // BlockArgs
            self.push(State::BlockArgFinish);
            return;
        }
        if self.expect(IrTokenKind::Colon, emitter) {
            self.push_then(State::Type, State::BlockArgNext);
        } else {
            self.close_and_add_child(); // BlockArg
            self.close_and_add_child(); // BlockArgs
            self.push(State::BlockArgFinish);
        }
    }

    fn handle_block_arg_next(&mut self, emitter: &Emitter<'_, TokenIndex>) {
        // Optional attr dict after block arg type: `%i: !i64 #{ range = [0, n] }`
        if self.at_attr_dict() {
            self.parse_native(State::AttrDict, emitter);
        }
        self.close_and_add_child(); // BlockArg
        if self.eat(IrTokenKind::Comma) && !self.at(IrTokenKind::RParen) {
            self.push(State::BlockArg); // still inside BlockArgs container
        } else {
            // close BlockArgs and go to finish
            self.close_and_add_child(); // BlockArgs
            self.push(State::BlockArgFinish);
        }
    }

    fn handle_block_arg_finish(&mut self, emitter: &Emitter<'_, TokenIndex>) {
        self.eat(IrTokenKind::RParen); // ) — may be absent if no args
        self.expect(IrTokenKind::Colon, emitter); // : ending the block header
        // Optional #loc on the block itself
        if self.at(IrTokenKind::Hash) && self.peek_text_at(1) == "loc" {
            self.push_then(State::LocAnnot, State::BlockOps);
            return;
        }
        self.push(State::BlockOps);
    }

    fn handle_block_ops(&mut self, _emitter: &Emitter<'_, TokenIndex>) {
        // Stop at next block label or end of region
        if self.at(IrTokenKind::Caret) || self.at(IrTokenKind::RBrace) || self.at_eof() {
            self.close_and_add_child(); // Block
            return;
        }
        self.push_then(State::Op, State::BlockOps);
    }
}

// MARK: Op dispatch
impl<'buf> Parser<'buf> {
    fn handle_op(&mut self, _emitter: &Emitter<'_, TokenIndex>) {
        self.open_node(NodeKind::Op);
        if self.at(IrTokenKind::Percentage) {
            // %result [, %result2] = op.name ...
            self.push_seq(State::OpResultBind, State::OpBody, State::OpFinish);
        } else {
            self.push_then(State::OpBody, State::OpFinish);
        }
    }

    fn handle_op_result_bind(&mut self, emitter: &Emitter<'_, TokenIndex>) {
        self.open_node(NodeKind::ResultBind);
        if !self.eat_value_id(emitter) {
            self.mark_error();
            self.close_and_add_child();
            self.error_and_recover(State::RecoverToBlock);
            return;
        }
        // Multi-result: , %b, %c (only if followed by another %)
        while self.at(IrTokenKind::Comma) && self.peek_kind_at(1) == IrTokenKind::Percentage {
            self.advance(); // ,
            self.eat_value_id(emitter);
        }
        if !self.expect(IrTokenKind::Eq, emitter) {
            self.close_and_add_child();
            self.error_and_recover(State::RecoverToBlock);
            return;
        }
        self.close_and_add_child(); // ResultBind
    }

    fn handle_op_body(&mut self, emitter: &Emitter<'_, TokenIndex>) {
        self.open_node(NodeKind::OpBody);
        let start_token = self.pos();
        if self.eat_op_name(emitter) == 0 {
            self.mark_error();
            self.close_and_add_child();
            self.error_and_recover(State::RecoverToBlock);
            return;
        }
        let end_token = self.pos();
        let (op_name, span) = self.assemble_op_name(start_token, end_token);
        self.current_op_token = start_token;

        // Inside an `asm.block` body, bare mnemonics (`adds`) dispatch with the
        // `AsmBody` context. The name is kept bare (no canonicalization).
        let op_ctx = match self.asm_arch {
            Some(arch) => ParseContext::AsmBody(arch),
            None => ParseContext::Op,
        };

        let handler = self.lookup_op(&op_name, op_ctx);
        if let Some(parser) = handler.as_ref().and_then(|h| h.get_cst_parser()) {
            let item = self.alloc_str(&op_name);
            self.current_op_name = Some(unsafe { std::mem::transmute::<&str, &'buf str>(item) });
            self.current_op_span = span;
            self.set_op_plugin_hint(Some(item), parser.name(), parser.flags(item));
            parser.parse(self, op_ctx, emitter);
            self.current_op_name = None;
            self.current_op_span = Span::new(0, 0);
        } else {
            self.parse_generic_op(&op_name, emitter);
        }
        // Dialect or GenericOpTail closes OpBody via close_and_add_child / close_op_body
    }

    fn handle_op_finish(&mut self, _emitter: &Emitter<'_, TokenIndex>) {
        self.eat_semi();
        self.close_and_add_child(); // Op
    }

    // == Module-level op handlers

    /// Entry for a module-level op.  Mirrors `handle_op` but uses module-level
    /// recovery and `ModuleOpBody` (which dispatches with `ParseContext::Op`).
    fn handle_module_op(&mut self, _emitter: &Emitter<'_, TokenIndex>) {
        self.open_node(NodeKind::Op);
        if self.at(IrTokenKind::Percentage) {
            self.push_seq(
                State::ModuleOpResultBind,
                State::ModuleOpBody,
                State::OpFinish,
            );
        } else {
            self.push_then(State::ModuleOpBody, State::OpFinish);
        }
    }

    /// Result bind for module-level ops: `%name [, %name2] =`.
    /// Identical logic to `handle_op_result_bind` but recovers to `RecoverToModule`.
    fn handle_module_op_result_bind(&mut self, emitter: &Emitter<'_, TokenIndex>) {
        self.open_node(NodeKind::ResultBind);
        if !self.eat_value_id(emitter) {
            self.mark_error();
            self.close_and_add_child();
            self.error_and_recover(State::RecoverToModule);
            return;
        }
        while self.at(IrTokenKind::Comma) && self.peek_kind_at(1) == IrTokenKind::Percentage {
            self.advance(); // ,
            self.eat_value_id(emitter);
        }
        if !self.expect(IrTokenKind::Eq, emitter) {
            self.close_and_add_child();
            self.error_and_recover(State::RecoverToModule);
            return;
        }
        self.close_and_add_child(); // ResultBind
    }

    /// Op body dispatch for module-level ops — uses `ParseContext::Op`.
    /// Falls back to generic op parsing if no dialect handler is found.
    fn handle_module_op_body(&mut self, emitter: &Emitter<'_, TokenIndex>) {
        self.open_node(NodeKind::OpBody);
        let start_token = self.pos();
        if self.eat_op_name(emitter) == 0 {
            self.mark_error();
            self.close_and_add_child();
            self.error_and_recover(State::RecoverToModule);
            return;
        }
        let end_token = self.pos();
        let (op_name, span) = self.assemble_op_name(start_token, end_token);

        let handler = self.lookup_op(&op_name, ParseContext::Op);

        if let Some(parser) = handler.as_ref().and_then(|h| h.get_cst_parser()) {
            let item = self.alloc_str(&op_name);
            self.current_op_name = Some(unsafe { std::mem::transmute::<&str, &'buf str>(item) });
            self.current_op_span = span;
            self.set_op_plugin_hint(Some(item), parser.name(), parser.flags(item));
            parser.parse(self, ParseContext::Op, emitter);
            self.current_op_name = None;
            self.current_op_span = Span::new(0, 0);
        } else {
            self.parse_generic_op(&op_name, emitter);
        }
    }

    /// Register the op name hint and push GenericOpOperands.
    pub fn parse_generic_op(&mut self, op_name: &str, _emitter: &Emitter<'_, TokenIndex>) {
        if let Some(cp) = self.checkpoints.last_mut() {
            if cp.op_name_hint.is_none() {
                let id = self
                    .buf
                    .value_store
                    .write()
                    .expect("write lock")
                    .string_literals()
                    .intern(op_name);
                cp.op_name_hint = Some(OpKind::Resolved(id));
            }
        }
        self.push(State::GenericOpOperands);
    }

    /// Drive the shared nominal-aggregate body parse (`<kw>.def { fields }`).
    /// Called by a dialect's `cst_parser` for `ParseContext::TypeAlias`, so the
    /// dialect owns the dispatch while the parse logic stays here (shared by
    /// `struct.def`, `union.def`, …).
    pub fn parse_aggregate_def(&mut self) {
        self.push(State::AggregateDefBody);
    }
}

// MARK: Generic op operands / tail / type sig
impl<'buf> Parser<'buf> {
    fn handle_generic_op_operands(&mut self, emitter: &Emitter<'_, TokenIndex>) {
        // Operands: %ssa_value | @global | literal (including -N)
        // Stop at anything else — it belongs to the tail.
        match self.peek() {
            IrTokenKind::Percentage => {
                if !self.eat_value_id(emitter) {
                    self.error_and_recover(State::RecoverToBlock);
                    return;
                }
            }
            IrTokenKind::At => {
                if !self.eat_global_ref(emitter) {
                    self.error_and_recover(State::RecoverToBlock);
                    return;
                }
            }
            IrTokenKind::Minus
                if matches!(
                    self.peek_kind_at(1),
                    IrTokenKind::IntLiteral | IrTokenKind::FloatLiteral
                ) =>
            {
                self.eat_literal(emitter);
            }
            IrTokenKind::IntLiteral
            | IrTokenKind::FloatLiteral
            | IrTokenKind::TrueBoolLiteral
            | IrTokenKind::FalseBoolLiteral
            | IrTokenKind::StringLiteral => {
                self.eat_literal(emitter);
            }
            _ => {
                self.push(State::GenericOpTail);
                return;
            }
        }

        if self.eat(IrTokenKind::Comma) {
            // Peek — continue if another operand follows
            if matches!(
                self.peek(),
                IrTokenKind::Percentage
                    | IrTokenKind::At
                    | IrTokenKind::Minus
                    | IrTokenKind::IntLiteral
                    | IrTokenKind::FloatLiteral
                    | IrTokenKind::TrueBoolLiteral
                    | IrTokenKind::FalseBoolLiteral
                    | IrTokenKind::StringLiteral
            ) {
                self.push(State::GenericOpOperands);
                return;
            }
        }
        self.push(State::GenericOpTail);
    }

    fn handle_generic_op_tail(&mut self, _emitter: &Emitter<'_, TokenIndex>) {
        // 0. Attr dict `{ key = val }` or `#{ key = val }`
        if self.at_attr_dict() {
            self.push_then(State::AttrDict, State::GenericOpTail);
            return;
        }
        // 2. Type sig : T  or  : (T, T) -> T
        if self.at(IrTokenKind::Colon) {
            self.push_then(State::GenericOpTypeSig, State::GenericOpTail);
            return;
        }
        // 3. #loc(...)
        if self.at(IrTokenKind::Hash) && self.peek_text_at(1) == "loc" {
            self.push_then(State::LocAnnot, State::GenericOpTail);
            return;
        }
        // 5. Plain region: { ^label: ... }  (not an attr dict)
        if self.at(IrTokenKind::LBrace) && !self.at_attr_dict() {
            self.push_then(State::GenericOpRegions, State::GenericOpTail);
            return;
        }
        // Done — close OpBody
        self.eat_semi();
        self.close_and_add_child(); // OpBody
    }

    fn handle_generic_op_type_sig(&mut self, _emitter: &Emitter<'_, TokenIndex>) {
        self.open_node(NodeKind::TypeSig);
        self.advance(); // :
        if self.eat(IrTokenKind::LParen) {
            if self.eat(IrTokenKind::RParen) {
                // () — empty input list, check for ->
                self.push(State::GenericOpTypeSigOutput);
            } else {
                self.push_then(State::Type, State::GenericOpTypeSigNext);
            }
        } else {
            // Single type — may optionally be followed by `-> !RetTy`
            // e.g.  : !i8 -> !ptr(!i8)   or just   : !i64
            self.push_then(State::Type, State::GenericOpTypeSigOutput);
        }
    }

    fn handle_generic_op_type_sig_next(&mut self, _emitter: &Emitter<'_, TokenIndex>) {
        if self.eat(IrTokenKind::Comma) && !self.at(IrTokenKind::RParen) {
            self.push_then(State::Type, State::GenericOpTypeSigNext);
        } else {
            self.push(State::GenericOpTypeSigClose);
        }
    }

    fn handle_generic_op_type_sig_close(&mut self, emitter: &Emitter<'_, TokenIndex>) {
        self.eat(IrTokenKind::Comma); // trailing comma
        self.expect(IrTokenKind::RParen, emitter);
        self.push(State::GenericOpTypeSigOutput);
    }

    fn handle_generic_op_type_sig_output(&mut self, _emitter: &Emitter<'_, TokenIndex>) {
        if !self.eat(IrTokenKind::Arrow) {
            // No return type
            self.close_and_add_child(); // TypeSig
            return;
        }
        // Return type: T  or  (T1, T2, ...)
        if self.eat(IrTokenKind::LParen) {
            if self.eat(IrTokenKind::RParen) {
                self.push(State::GenericOpTypeSigDone);
            } else {
                self.push_then(State::Type, State::GenericOpTypeSigOutputNext);
            }
        } else {
            self.push_then(State::Type, State::GenericOpTypeSigDone);
        }
    }

    fn handle_generic_op_type_sig_output_next(&mut self, emitter: &Emitter<'_, TokenIndex>) {
        if self.eat(IrTokenKind::Comma) && !self.at(IrTokenKind::RParen) {
            self.push_then(State::Type, State::GenericOpTypeSigOutputNext);
        } else {
            self.eat(IrTokenKind::Comma); // trailing
            self.expect(IrTokenKind::RParen, emitter);
            self.push(State::GenericOpTypeSigDone);
        }
    }

    fn handle_generic_op_type_sig_done(&mut self, _emitter: &Emitter<'_, TokenIndex>) {
        self.close_and_add_child(); // TypeSig
    }

    fn handle_generic_op_regions(&mut self, emitter: &Emitter<'_, TokenIndex>) {
        self.parse_native(State::Region, emitter);
    }
}

// MARK: Recovery
impl<'buf> Parser<'buf> {
    fn handle_recover_to_module(&mut self, _emitter: &Emitter<'_, TokenIndex>) {
        self.recover_to_module_boundary();
    }

    fn handle_recover_to_block(&mut self, _emitter: &Emitter<'_, TokenIndex>) {
        self.recover_to_block_boundary();
    }
}

fn token_fixit(kind: IrTokenKind) -> Option<Fix> {
    Some(match kind {
        IrTokenKind::Colon => Fix::rel_insert(0, ":", Some("Insert `:`")),
        IrTokenKind::ColonColon => Fix::rel_insert(0, "::", Some("Insert `::`")),
        IrTokenKind::Eq => Fix::rel_insert(0, " =", Some("Insert `=`")),
        IrTokenKind::Arrow => Fix::rel_insert(0, " ->", Some("Insert `->`")),
        IrTokenKind::LBrace => Fix::rel_insert(0, "{", Some("Insert `{`")),
        IrTokenKind::RBrace => Fix::rel_insert(0, "}", Some("Insert closing `}`")),
        IrTokenKind::LParen => Fix::rel_insert(0, "(", Some("Insert `(`")),
        IrTokenKind::RParen => Fix::rel_insert(0, ")", Some("Insert `)`")),
        IrTokenKind::LAngle => Fix::rel_insert(0, "<", Some("Insert `<`")),
        IrTokenKind::RAngle => Fix::rel_insert(0, ">", Some("Insert `>`")),
        IrTokenKind::Comma => Fix::rel_insert(0, ",", Some("Insert `,`")),
        _ => {
            let spelling = kind.fixed_spelling();
            if !spelling.is_empty() {
                Fix::rel_insert(0, spelling, Some(format!("Insert `{spelling}`")))
            } else {
                return None;
            }
        }
    })
}

pub(crate) mod diag {
    use dark_lang_diagnostics::{Color, Style};

    pub const KW: Style = Style::new().with_fg(Some(Color::Cyan)).with_bold(true);
    pub const OP: Style = Style::new().with_fg(Some(Color::Red)).with_bold(true);
    pub const IDENT: Style = Style::new().with_fg(Some(Color::Yellow)).with_bold(true);
    pub const GOOD: Style = Style::new().with_fg(Some(Color::Green)).with_bold(true);
    pub const DIM: Style = Style::new().with_dimmed(true);
    pub const TYPE: Style = Style::new().with_fg(Some(Color::Magenta));
    pub const EXAMPLE: Style = Style::new().with_fg(Some(Color::Cyan)).with_italic(true);
}
