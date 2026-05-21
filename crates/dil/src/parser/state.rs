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
    errors::diganostic_error::{ExpectedToken, UnexpectedToken},
    span::Span,
};

use crate::{
    lexer::{lex::TokenizedBuffer, tokens::IrTokenKind},
    parser::utils::{ListKind, closest_match},
};

use super::{
    cst::{Cst, CstChild, CstNode, IrNodeIndex, NodeKind, OpKind},
    ir::context::Context,
    op::{ArcDialect, DialectRegistry, IrDialect, OpFlags},
    utils::humanize_list_truncated,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum State {
    Module,

    // == Decls
    FileDecl,
    AliasDecl,
    AliasDeclRhs,
    AliasDeclFinish,
    ImportDecl,
    SuppressDecl,
    NamedMetadata,
    StructDef,
    StructFields,
    StructFieldAnnot,
    StructFieldFinish,

    // == Functions
    FuncDef,
    FuncDefAfterParams, // runs after param list pops
    FuncDefFinish,      // runs after optional return type pops
    FuncDefClose,

    FuncExtern,
    FuncExternFinish,

    FuncGeneric,
    FuncConstraint,

    ParamList,
    ParamListNext,
    Param,
    ParamTypeAnnot,
    ParamFinish,

    // == Misc decls
    GlobalVar,
    GlobalExtern,
    GlobalVarFinish,
    GlobalVarInitializer,
    GlobalVarAggregateItems,
    GlobalVarArrayItems,
    DialectDecl,
    DataSection,
    DataItems,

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
    OpResultBind,         // %name = ...
    OpBody,               // dispatch by dialect prefix
    OpTail,               // optional attrs / !meta / #loc after body
    OpFinish,             // fold body + tail into Op node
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
    ArrayTypeClose,
    MemrefTypeDims,
    MemrefTypeNextDim,
    VecTypeClose,
    RegTypeClose,
    FuncTypeClose,
    AngleClose, // shared > consumer for simple types
    GenericParams,
    GenericParamsNext,
    GenericParam,
    GenericArgs,
    GenericArg,
    GenericArgsNext,
    GenericArgClose,
    GenericTypeClose,
    GenericParamDefault,
    TypeParam,
    TypeParamDefault,
    TypeParamFinish,
    TypeParamClose,
    ConstAnnot,
    StructTypeParams,
    StructTypeParamsNext,
    StructTypeParam,
    StructBody,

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
    MetaAnnot,
    MetaEntries,
    MetaEntryFinish,
    LocAnnot,

    // == Error Recovery
    RecoverToModule,
    RecoverToBlock,
}

#[derive(Clone, Copy, Debug)]
pub struct SavedToken(pub TokenIndex);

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
        }
    }

    fn dispatch(&mut self, state: State, emitter: &Emitter<'_, TokenIndex>) {
        // dbg!(&self.state_stack, state);
        // let mut tmp = String::new();
        // let _ = std::io::stdin().read_line(&mut tmp);
        // dbg!(self.peek_text_at(0), self.peek_text_at(1));

        match state {
            State::Module => self.handle_module(emitter),
            State::FileDecl => self.handle_file_decl(emitter),
            State::AliasDecl => self.handle_alias_decl(emitter),
            State::AliasDeclRhs => self.handle_alias_decl_rhs(emitter),
            State::AliasDeclFinish => self.handle_alias_decl_finish(emitter),
            State::ImportDecl => self.handle_import_decl(emitter),
            // State::SuppressDecl => self.handle_suppress_decl(emitter),
            State::NamedMetadata => self.handle_named_metadata(emitter),
            State::StructDef => self.handle_struct_def(emitter),
            State::StructFields => self.handle_struct_fields(emitter),
            State::StructFieldAnnot => self.handle_struct_field_annot(emitter),
            State::StructFieldFinish => self.handle_struct_field_finish(emitter),
            State::StructTypeParams => self.handle_struct_type_params(emitter),
            State::StructTypeParamsNext => self.handle_struct_type_params_next(emitter),
            State::StructTypeParam => self.handle_struct_type_param(emitter),
            State::StructBody => self.handle_struct_body(emitter),
            State::FuncDef => self.handle_func_def(emitter),
            State::FuncDefAfterParams => self.handle_func_def_after_params(emitter),
            State::FuncDefFinish => self.handle_func_def_finish(emitter),
            State::FuncDefClose => self.handle_func_def_close(emitter),
            State::FuncExtern => self.handle_func_extern(emitter),
            State::FuncExternFinish => self.handle_func_extern_finish(emitter),
            State::FuncGeneric => self.handle_func_generic(emitter),
            State::FuncConstraint => self.handle_func_constraint(emitter),
            State::ParamList => self.handle_param_list(emitter),
            State::ParamListNext => self.handle_param_list_next(emitter),
            State::Param => self.handle_param(emitter),
            State::ParamTypeAnnot => self.handle_param_type_annot(emitter),
            State::ParamFinish => self.handle_param_finish(emitter),
            State::GlobalVar => self.handle_global_var(emitter),
            State::GlobalExtern => self.handle_global_extern(emitter),
            State::GlobalVarFinish => self.handle_global_var_finish(emitter),
            State::GlobalVarInitializer => self.handle_global_var_initializer(emitter),
            State::GlobalVarAggregateItems => self.handle_global_var_aggregate_items(emitter),
            State::GlobalVarArrayItems => self.handle_global_var_array_items(emitter),
            // State::DialectDecl => self.handle_dialect_decl(emitter),
            State::DataSection => self.handle_data_section(emitter),
            State::DataItems => self.handle_data_items(emitter),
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
            State::OpTail => self.handle_op_tail(emitter),
            State::OpFinish => self.handle_op_finish(emitter),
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
            State::ArrayTypeClose => self.handle_array_type_close(emitter),
            State::MemrefTypeDims => self.handle_memref_type_dims(emitter),
            State::MemrefTypeNextDim => self.handle_memref_type_next_dim(emitter),
            State::VecTypeClose => self.handle_vec_type_close(emitter),
            State::RegTypeClose => self.handle_reg_type_close(emitter),
            State::FuncTypeClose => self.handle_func_type_close(emitter),
            State::AngleClose => self.handle_angle_close(emitter),
            State::TypeParam => self.handle_type_param(emitter),
            State::TypeParamDefault => self.handle_type_param_default(emitter),
            State::TypeParamFinish => self.handle_type_param_finish(emitter),
            State::TypeParamClose => self.handle_type_param_close(emitter),
            State::ConstAnnot => self.handle_const_annot(emitter),
            State::GenericParams => self.handle_generic_params(emitter),
            State::GenericParamsNext => self.handle_generic_params_next(emitter),
            State::GenericParam => self.handle_generic_param(emitter),
            State::GenericParamDefault => self.handle_generic_param_default(emitter),
            State::GenericArgs => self.handle_generic_args(emitter),
            State::GenericArgsNext => self.handle_generic_args_next(emitter),
            State::GenericArgClose => self.handle_generic_arg_close(emitter),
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
            State::MetaAnnot => self.handle_meta_annot(emitter),
            State::MetaEntries => self.handle_meta_entries(emitter),
            State::MetaEntryFinish => self.handle_meta_entry_finish(emitter),
            State::LocAnnot => self.handle_loc_annot(emitter),
            // State::PassAnnot => self.handle_pass_annot(emitter),
            State::RecoverToModule => self.recover_to_module_boundary(),
            State::RecoverToBlock => self.recover_to_block_boundary(),
            _ => {}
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

        let mut b = emitter.error(pos, message);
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
        self.close_and_add_child()
    }

    /// Mark the current checkpoint's node as an error node.
    pub fn mark_error(&mut self) {
        self.has_error = true;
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
    ///   arith.add.i64         → 3 components
    ///   own.end.borrow        → 3 components
    ///   meta.flag.1           → 3 components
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
            .error(
                self.pos,
                AnnotatedString::builder()
                    .plain("expected an op name but found ")
                    .styled(format!("`{got}`"), diag::OP)
                    .build(),
            )
            .begin_annotation()
            .help(
                None,
                AnnotatedString::builder()
                    .plain("Op names are a dotted identifier ")
                    .styled("`arith.add.i64`", diag::EXAMPLE)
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

    /// Consume a function or global name: @ident  or  @"string literal"
    /// Covers:  @main  @std::Vec  @"my.external.fn"
    /// The @ is consumed first, then either form.
    pub fn eat_func_name(&mut self, emitter: &Emitter<'_, TokenIndex>) -> bool {
        self.eat_global_ref(emitter)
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

// MARK: Helpers

impl<'buf> Parser<'buf> {
    pub fn expect_int_literal(&mut self, emitter: &Emitter<'_, TokenIndex>) -> bool {
        if self.at(IrTokenKind::IntLiteral) {
            self.advance();
            true
        } else {
            emitter
                .error(
                    self.pos(),
                    format!("expected an integer constant, found `{}`", self.peek_text()),
                )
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
                        AnnotatedString::builder()
                            .plain("expected an SSA value, floating-point or integer constant but found ")
                            .styled(format!("`{got}`"), diag::OP)
                            .build(),
                    )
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
                        AnnotatedString::builder()
                            .plain("expected an SSA value or integer constant but found ")
                            .styled(format!("`{got}`"), diag::OP)
                            .build(),
                    )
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

    pub fn expect_scalar_value(&mut self, emitter: &Emitter<'_, TokenIndex>) -> bool {
        match self.peek() {
            IrTokenKind::Percentage => self.expect_ssa_value(emitter),
            _ if self.eat_literal(emitter) => true,
            _ => {
                let got = self.peek_text().to_string();
                emitter
                    .error(
                        self.pos,
                        AnnotatedString::builder()
                            .plain("expected a scalar value but found ")
                            .styled(format!("`{got}`"), diag::OP)
                            .build(),
                    )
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

    pub fn eat_value_id(&mut self, emitter: &Emitter<'_, TokenIndex>) -> bool {
        self.open_node(NodeKind::ValueId);
        if !self.expect(IrTokenKind::Percentage, emitter) {
            self.mark_error();
            self.close_and_add_child();
            return false;
        }
        if !self.expect(IrTokenKind::Identifier, emitter) {
            self.mark_error();
            self.close_and_add_child();
            return false;
        }

        // Consume optional dotted suffix: %loop.iv  %result.0  %my.var.2
        // Same rules as eat_dotted_ident — dot followed by ident or int
        loop {
            if !self.at(IrTokenKind::Dot) {
                break;
            }
            let next = self.peek_kind_at(1);
            if !matches!(next, IrTokenKind::Identifier | IrTokenKind::IntLiteral) {
                break;
            }
            self.advance(); // .
            self.advance(); // component
        }

        self.close_and_add_child();
        true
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
                        AnnotatedString::builder()
                            .plain("expected a name after ")
                            .styled("`@`", diag::KW)
                            .plain(" but found ")
                            .styled(format!("`{got}`"), diag::OP)
                            .build(),
                    )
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

    pub fn eat_literal(&mut self, emitter: &Emitter<'_, TokenIndex>) -> bool {
        match self.peek() {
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

    pub fn eat_name(&mut self, emitter: &Emitter<'_, TokenIndex>) -> bool {
        self.open_node(NodeKind::Name);
        if !self.at(IrTokenKind::Identifier) {
            let got = self.peek_text().to_string();
            emitter
                .error(
                    self.pos,
                    AnnotatedString::builder()
                        .plain("expected a name but found ")
                        .styled(format!("`{got}`"), diag::OP)
                        .build(),
                )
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

    pub fn eat_dotted_name(&mut self, emitter: &Emitter<'_, TokenIndex>) -> bool {
        self.open_node(NodeKind::Name);
        if !self.at(IrTokenKind::Identifier) {
            let got = self.peek_text().to_string();
            emitter
                .error(
                    self.pos,
                    AnnotatedString::builder()
                        .plain("expected a name but found ")
                        .styled(format!("`{got}`"), diag::OP)
                        .build(),
                )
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
}

// MARK: Handlers
impl<'buf> Parser<'buf> {
    const DOTTED: &'static [(&'static str, &'static str, State)] = &[
        ("struct", "def", State::StructDef),
        ("func", "def", State::FuncDef),
        ("func", "extern", State::FuncExtern),
        ("fn", "generic", State::FuncGeneric),
        ("fn", "constraint", State::FuncConstraint),
        ("global", "extern", State::GlobalExtern),
    ];

    const SIMPLE: &'static [(&'static str, State)] = &[
        ("alias", State::AliasDecl),
        ("import", State::ImportDecl),
        ("global", State::GlobalVar),
    ];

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

    fn handle_module(&mut self, emitter: &Emitter<'_, TokenIndex>) {
        if self.at_eof() {
            self.children.push(CstChild::Token(self.pos));
            self.close_and_add_child();
            return;
        }

        self.push(State::Module);

        match self.peek() {
            // !name = !{ ... }
            IrTokenKind::Bang => {
                self.push(State::NamedMetadata);
            }

            // #file $alias = "path"
            IrTokenKind::Hash
                if self.peek_kind_at(1) == IrTokenKind::Identifier
                    && self.peek_text_at(1) == "file" =>
            {
                self.push(State::FileDecl);
            }

            // #const func.def / #const fn.generic — forced compile-time function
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

            // .rodata / .data / .bss
            IrTokenKind::Dot
                if matches!(self.peek_text_at(1).borrow(), "rodata" | "data" | "bss") =>
            {
                self.push(State::DataSection);
            }

            IrTokenKind::Identifier => {
                // SAFETY: we know token buffer is immutable and updating self does not reflect on
                // token buffer.
                let prefix: Cow<'static, str> = unsafe { std::mem::transmute(self.peek_text()) };

                // Exact dotted match
                if let Some(&(_, _, state)) =
                    Self::DOTTED.iter().find(|(p, s, _)| self.at_dotted(p, s))
                {
                    self.push(state);
                    return;
                }

                // Exact simple match
                if let Some(&(_, state)) =
                    Self::SIMPLE.iter().find(|(kw, _)| *kw == self.peek_text())
                {
                    self.push(state);
                    return;
                }

                // Check dialect-registerd module items
                let suffix_text = if self.peek_kind_at(1) == IrTokenKind::Dot
                    && self.peek_kind_at(2) == IrTokenKind::Identifier
                {
                    self.peek_text_at(2).to_string()
                } else {
                    String::new()
                };

                let handler = { self.lookup_module_item(&prefix, &suffix_text) };

                if let Some(dialect) = handler.as_ref().map(|h| h.get_cst_parser()).flatten() {
                    self.advance(); // prefix
                    if !suffix_text.is_empty() {
                        self.advance(); // '.'
                        self.advance(); // suffix
                    }

                    let item_name = if suffix_text.is_empty() {
                        prefix.to_string()
                    } else {
                        format!("{}.{}", prefix, suffix_text)
                    };

                    let item = self.alloc_str(&item_name);
                    dialect.parse_module_item(self, item, emitter);
                    return;
                }

                // No exact match - contextual error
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

    /// Emit a contextual error for an unknown module-level identifier.
    /// Narrows candidates to the matched prefix's suffixes when possible.
    fn emit_unknown_module_item(&self, emitter: &Emitter<'_, TokenIndex>, prefix: &str) {
        let prefix_suffixes: Vec<&str> = Self::DOTTED
            .iter()
            .filter(|(p, _, _)| *p == prefix)
            .map(|(_, s, _)| *s)
            .collect();

        if !prefix_suffixes.is_empty() {
            // Known prefix — unknown or misspelled suffix
            let suffix = if self.peek_kind_at(1) == IrTokenKind::Dot
                && self.peek_kind_at(2) == IrTokenKind::Identifier
            {
                self.peek_text_at(2)
            } else {
                Cow::Borrowed("")
            };

            let msg = AnnotatedString::builder()
                .plain("unknown module item ")
                .styled(format!("`{}.{}`", prefix, suffix), diag::OP)
                .build();

            let mut b = emitter.error(self.pos, msg);

            if let Some((suggested, dist)) = closest_match(&suffix, &prefix_suffixes, 3) {
                let confidence = match dist {
                    1 => AnnotatedString::builder()
                        .styled("1 character off", diag::DIM)
                        .build(),
                    2 => AnnotatedString::builder()
                        .styled("2 characters off", diag::DIM)
                        .build(),
                    _ => AnnotatedString::builder()
                        .styled("similar name", diag::DIM)
                        .build(),
                };
                b = b
                    .begin_annotation()
                    .help_rel_span(
                        Span::new(0, suffix.len()),
                        AnnotatedString::builder()
                            .plain("Did you mean ")
                            .styled(format!("`{prefix}.{suggested}`"), diag::GOOD)
                            .plain("? (")
                            .extend(confidence)
                            .plain(")")
                            .build(),
                    )
                    .end_annotation();
            } else {
                b = b
                    .begin_annotation()
                    .help_rel_span(
                        Span::new(0, prefix.len()),
                        AnnotatedString::builder()
                            .plain("Valid forms for ")
                            .styled(format!("`{prefix}`"), diag::KW)
                            .plain(": ")
                            .styled(
                                humanize_list_truncated(
                                    prefix_suffixes.iter().map(|s| format!("`{prefix}.{s}`")),
                                    ListKind::Disjunction,
                                    6,
                                    3,
                                    2,
                                ),
                                diag::GOOD,
                            )
                            .build(),
                    )
                    .end_annotation();
            }

            b.emit().ok();
        } else {
            // Completely unknown prefix
            let dotted_full: Vec<String> = Self::DOTTED
                .iter()
                .map(|(p, s, _)| format!("{p}.{s}"))
                .collect();
            let simple_full: Vec<String> =
                Self::SIMPLE.iter().map(|(kw, _)| kw.to_string()).collect();

            let typed = if self.peek_kind_at(1) == IrTokenKind::Dot
                && self.peek_kind_at(2) == IrTokenKind::Identifier
            {
                format!("{}.{}", prefix, self.peek_text_at(2))
            } else {
                prefix.to_string()
            };

            let msg = AnnotatedString::builder()
                .plain("unexpected module-level item ")
                .styled(format!("`{typed}`"), diag::OP)
                .build();

            let mut b = emitter.error(self.pos, msg).code(UnexpectedToken::CODE);

            let all_cands: Vec<&str> = dotted_full
                .iter()
                .chain(simple_full.iter())
                .map(|s| s.as_str())
                .collect();

            if let Some((suggested, dist)) = closest_match(&typed, &all_cands, 4) {
                let confidence = match dist {
                    1 => AnnotatedString::builder()
                        .styled("1 character off", diag::DIM)
                        .build(),
                    2 => AnnotatedString::builder()
                        .styled("2 characters off", diag::DIM)
                        .build(),
                    _ => AnnotatedString::builder()
                        .styled("similar name", diag::DIM)
                        .build(),
                };
                b = b
                    .begin_annotation()
                    .help_rel_span(
                        Span::new(0, typed.len()),
                        AnnotatedString::builder()
                            .plain("Did you mean ")
                            .styled(format!("`{suggested}`"), diag::GOOD)
                            .plain("? (")
                            .extend(confidence)
                            .plain(")")
                            .build(),
                    )
                    .end_annotation();
            } else {
                // No close match — show all valid module items truncated
                let all_items: Vec<String> = dotted_full
                    .iter()
                    .chain(simple_full.iter())
                    .map(|s| format!("`{s}`"))
                    .collect();

                b = b
                    .begin_annotation()
                    .help_rel_span(
                        Span::new(0, typed.len()),
                        AnnotatedString::builder()
                            .plain("Expected a module-level item: ")
                            .styled(
                                humanize_list_truncated(
                                    all_items.iter().map(|s| s.as_str()),
                                    ListKind::Disjunction,
                                    8,
                                    4,
                                    2,
                                ),
                                diag::GOOD,
                            )
                            .build(),
                    )
                    .end_annotation();
            }

            b.emit().ok();
        }
    }

    fn handle_file_decl(&mut self, emitter: &Emitter<'_, TokenIndex>) {
        self.open_node(NodeKind::FileDecl);

        self.advance(); // #
        self.advance(); // file

        // #file = "./main.rs"
        self.expect(IrTokenKind::Dollar, emitter);
        self.expect(IrTokenKind::Identifier, emitter);
        self.expect(IrTokenKind::Eq, emitter);
        self.expect(IrTokenKind::StringLiteral, emitter);
        self.eat_semi();
        self.close_and_add_child();
    }

    fn handle_alias_decl(&mut self, emitter: &Emitter<'_, TokenIndex>) {
        self.open_node(NodeKind::AliasDecl);

        self.advance(); // alias
        self.expect(IrTokenKind::Identifier, emitter);

        if self.eat(IrTokenKind::LAngle) {
            self.push_then(State::GenericParams, State::AliasDeclRhs);
        } else {
            self.push(State::AliasDeclRhs);
        }
    }

    fn handle_alias_decl_rhs(&mut self, emitter: &Emitter<'_, TokenIndex>) {
        self.expect(IrTokenKind::Eq, emitter);

        // check if a dialect claims this alias otherwise fallback to types for now.

        let handler = self.lookup_alias_handler();

        if let Some(handler) = handler.as_ref().map(|h| h.get_cst_parser()).flatten() {
            handler.parse_alias_rhs(self, emitter);
            self.push(State::AliasDeclFinish);
        } else {
            self.push_then(State::Type, State::AliasDeclFinish);
        }
    }

    fn handle_alias_decl_finish(&mut self, _emitter: &Emitter<'_, TokenIndex>) {
        self.eat_semi();
        self.close_and_add_child();
    }

    fn handle_import_decl(&mut self, _emitter: &Emitter<'_, TokenIndex>) {
        self.open_node(NodeKind::ImportDecl);

        self.advance(); // import
        // @Name [ as @Alias ] | @Name::*
        while self.at(IrTokenKind::At)
            || self.at(IrTokenKind::Identifier)
            || self.at(IrTokenKind::ColonColon)
        {
            self.advance();
        }

        // optional { from = "..." }
        if self.at(IrTokenKind::LBrace) {
            self.advance();
            let mut d = 1usize;
            while d > 0 && !self.at_eof() {
                if self.at(IrTokenKind::LBrace) {
                    d += 1;
                }
                if self.at(IrTokenKind::RBrace) {
                    d -= 1;
                }
                self.advance();
            }
        }

        self.eat_semi();
        self.close_and_add_child();
    }

    fn handle_named_metadata(&mut self, emitter: &Emitter<'_, TokenIndex>) {
        self.open_node(NodeKind::NamedMetadata);

        self.advance(); // !
        self.eat_dotted_ident();
        self.expect(IrTokenKind::Eq, emitter);
        self.expect(IrTokenKind::Bang, emitter);
        self.expect(IrTokenKind::LBrace, emitter);
        let mut d = 1usize;
        while d > 0 && !self.at_eof() {
            if self.at(IrTokenKind::LBrace) {
                d += 1;
            }
            if self.at(IrTokenKind::RBrace) {
                d -= 1;
            }
            self.advance();
        }
        self.eat_semi();
        self.close_and_add_child();
    }

    fn handle_struct_def(&mut self, emitter: &Emitter<'_, TokenIndex>) {
        self.open_node(NodeKind::StructDef);
        self.advance(); // struct
        self.advance(); // .
        self.advance(); // def

        // @Name
        if !self.eat_global_ref(emitter) {
            self.error_and_recover(State::RecoverToModule);
            return;
        }

        if self.at(IrTokenKind::LParen) {
            self.push_then(State::StructTypeParams, State::StructBody);
            return;
        }

        if !self.expect(IrTokenKind::LBrace, emitter) {
            self.error_and_recover(State::RecoverToModule);
            return;
        }
        self.push(State::StructFields);
    }

    fn handle_struct_fields(&mut self, emitter: &Emitter<'_, TokenIndex>) {
        if self.eat(IrTokenKind::RBrace) {
            self.close_and_add_child();
            return;
        }

        if self.at_eof() {
            emitter
                .error(self.pos, "unterminated struct body; expected `}`")
                .emit()
                .ok();
            self.error_and_recover(State::RecoverToModule);
            return;
        }

        // field: name : !type [ !meta { ... } ] [ #loc(...) ]
        self.open_node(NodeKind::StructField);

        if !self.at(IrTokenKind::Identifier) {
            emitter
                .error(
                    self.pos,
                    AnnotatedString::builder()
                        .plain("expected a field name but found ")
                        .styled(format!("`{}`", self.peek_text()), diag::OP)
                        .build(),
                )
                .begin_annotation()
                .help(
                    None,
                    AnnotatedString::builder()
                        .plain("Struct fields start with an identifier: ")
                        .styled("`my_field : !i32`", diag::EXAMPLE)
                        .build(),
                )
                .end_annotation()
                .emit()
                .ok();
            self.error_and_recover(State::RecoverToModule);
            return;
        }

        if !self.eat_dotted_name(emitter) {
            self.error_and_recover(State::RecoverToModule);
            return;
        }

        if !self.expect(IrTokenKind::Colon, emitter) {
            self.error_and_recover(State::RecoverToModule);
            return;
        }

        self.push_then(State::Type, State::StructFieldAnnot);
    }

    fn handle_struct_field_annot(&mut self, _emitter: &Emitter<'_, TokenIndex>) {
        // Optional !meta { ... }
        if self.at(IrTokenKind::Bang) {
            self.push_then(State::MetaAnnot, State::StructFieldAnnot);
            return;
        }

        // Optional #loc(...)
        if self.at(IrTokenKind::Hash) && self.peek_text_at(1) == "loc" {
            self.push_then(State::LocAnnot, State::StructFieldAnnot);
            return;
        }

        self.push(State::StructFieldFinish);
    }

    fn handle_struct_field_finish(&mut self, emitter: &Emitter<'_, TokenIndex>) {
        let had_comma = self.eat(IrTokenKind::Comma);
        self.close_and_add_child(); // Struct field

        if self.eat(IrTokenKind::RBrace) {
            self.close_and_add_child(); // StructDef node
            return;
        }

        if self.at_eof() {
            emitter
                .error(self.pos, "unterminated struct body; expected `}`")
                .fixit(Fix::rel_insert(0, "}", Some("Insert closing `}`")))
                .emit()
                .ok();
            self.error_and_recover(State::RecoverToModule);
            return;
        }

        if !had_comma && self.at(IrTokenKind::Identifier) {
            emitter
                .error(self.pos, "missing `,` between struct fields")
                .fixit(Fix::rel_insert(0, ",", Some("Insert `,`")))
                .emit()
                .ok();
            // Don't push RecoverToModule — continue parsing fields
        }

        self.push(State::StructFields);
    }

    fn handle_struct_type_params(&mut self, emitter: &Emitter<'_, TokenIndex>) {
        self.open_node(NodeKind::TypeParamList);

        if !self.expect(IrTokenKind::LParen, emitter) {
            self.error_and_recover(State::RecoverToModule);
            return;
        }

        if self.eat(IrTokenKind::RParen) {
            // Empty () — error, struct needs at least one type param if parens present
            emitter
                .error(
                    self.pos,
                    AnnotatedString::builder()
                        .plain("empty type parameter list — remove ")
                        .styled("`()`", diag::KW)
                        .plain(" if the struct has no type parameters")
                        .build(),
                )
                .emit()
                .ok();
            self.close_and_add_child();
            return;
        }

        self.push_then(State::StructTypeParam, State::StructTypeParamsNext);
    }

    fn handle_struct_type_param(&mut self, emitter: &Emitter<'_, TokenIndex>) {
        self.handle_type_param(emitter);
    }

    fn handle_struct_type_params_next(&mut self, emitter: &Emitter<'_, TokenIndex>) {
        if self.eat(IrTokenKind::RParen) {
            self.close_and_add_child(); // TypeParamList
            return;
        }

        if self.at_eof() {
            emitter
                .error(
                    self.pos,
                    AnnotatedString::builder()
                        .plain("unterminated type parameter list; expected ")
                        .styled("`)`", diag::KW)
                        .build(),
                )
                .fixit(Fix::rel_insert(0, ")", Some("Insert closing `)`")))
                .emit()
                .ok();
            self.error_and_recover(State::RecoverToModule);
            return;
        }

        if !self.at(IrTokenKind::Comma) {
            if self.at(IrTokenKind::Dollar) {
                emitter
                    .error(self.pos, "missing `,` between type parameters")
                    .fixit(Fix::rel_insert(0, ", ", Some("Insert `,`")))
                    .emit()
                    .ok();
                self.push_then(State::StructTypeParam, State::StructTypeParamsNext);
                return;
            }
            emitter
                .error(
                    self.pos,
                    AnnotatedString::builder()
                        .plain("expected ")
                        .styled("`,`", diag::KW)
                        .plain(" or ")
                        .styled("`)`", diag::KW)
                        .plain(" in type parameter list but found ")
                        .styled(format!("`{}`", self.peek_text()), diag::OP)
                        .build(),
                )
                .emit()
                .ok();
            self.error_and_recover(State::RecoverToModule);
            return;
        }

        self.advance(); // ,

        if self.eat(IrTokenKind::RParen) {
            self.close_and_add_child(); // trailing comma
            return;
        }

        self.push_then(State::StructTypeParam, State::StructTypeParamsNext);
    }

    fn handle_struct_body(&mut self, emitter: &Emitter<'_, TokenIndex>) {
        if !self.expect(IrTokenKind::LBrace, emitter) {
            self.error_and_recover(State::RecoverToModule);
            return;
        }
        self.push(State::StructFields);
    }

    fn handle_func_def(&mut self, emitter: &Emitter<'_, TokenIndex>) {
        self.open_node(NodeKind::FuncDef);
        self.advance(); // func
        self.advance(); // .
        self.advance(); // def

        if !self.eat_func_name(emitter) {
            self.error_and_recover(State::RecoverToModule);
            return;
        }

        self.push_then(State::ParamList, State::FuncDefAfterParams);
    }

    fn handle_func_extern(&mut self, emitter: &Emitter<'_, TokenIndex>) {
        self.open_node(NodeKind::FuncExtern);
        self.advance(); // func
        self.advance(); // .
        self.advance(); // extern

        if !self.eat_func_name(emitter) {
            self.error_and_recover(State::RecoverToModule);
            return;
        }

        self.push_then(State::ParamList, State::FuncExternFinish);
    }

    fn handle_func_extern_finish(&mut self, _emitter: &Emitter<'_, TokenIndex>) {
        if self.at(IrTokenKind::Arrow) {
            self.advance();
            self.push_then(State::Type, State::FuncExternFinish);
            return;
        }

        if self.at(IrTokenKind::LBrace) && self.looks_like_attr_dict() {
            self.push_then(State::AttrDict, State::FuncExternFinish);
            return;
        }
        if self.at(IrTokenKind::Bang) {
            self.push_then(State::MetaAnnot, State::FuncExternFinish);
            return;
        }
        self.eat_semi();
        self.close_and_add_child();
    }

    fn handle_func_generic(&mut self, emitter: &Emitter<'_, TokenIndex>) {
        self.open_node(NodeKind::FuncGeneric);
        self.advance(); // func
        self.advance(); // .
        self.advance(); // generic

        if !self.eat_func_name(emitter) {
            self.error_and_recover(State::RecoverToModule);
            return;
        }
        self.push_then(State::ParamList, State::FuncDefAfterParams);
    }

    fn handle_func_constraint(&mut self, emitter: &Emitter<'_, TokenIndex>) {
        self.open_node(NodeKind::FuncConstraint);
        self.advance(); // func
        self.advance(); // .
        self.advance(); // constraint

        if !self.eat_func_name(emitter) {
            self.error_and_recover(State::RecoverToModule);
            return;
        }
        self.push_then(State::ParamList, State::FuncDefAfterParams);
    }

    fn handle_func_def_after_params(&mut self, _emitter: &Emitter<'_, TokenIndex>) {
        // Optional return type: -> !type
        if self.eat(IrTokenKind::Arrow) {
            self.push_then(State::Type, State::FuncDefFinish);
            return;
        }

        self.push(State::FuncDefFinish);
    }

    fn handle_func_def_finish(&mut self, emitter: &Emitter<'_, TokenIndex>) {
        // Optional attr dict: { cc = "sysv_amd64", linkage = "external" }
        if self.at(IrTokenKind::LBrace) && self.looks_like_attr_dict() {
            self.push_then(State::AttrDict, State::FuncDefFinish);
            return;
        }

        // Optional !meta { ... }
        if self.at(IrTokenKind::Bang) {
            self.push_then(State::MetaAnnot, State::FuncDefFinish);
            return;
        }

        // Optional #loc(...)
        if self.at(IrTokenKind::Hash) && self.peek_text_at(1) == "loc" {
            self.push_then(State::LocAnnot, State::FuncDefFinish);
            return;
        }

        // Body region: { ^entry: ... }
        if self.at(IrTokenKind::LBrace) {
            self.push_then(State::Region, State::FuncDefClose);
            return;
        }

        // No body — forward declaration ends here
        if self.at(IrTokenKind::Semi)
            || self.at(IrTokenKind::FileEnd)
            || self.at(IrTokenKind::Identifier)
            || self.at(IrTokenKind::Hash)
            || self.at(IrTokenKind::Bang)
        {
            self.eat_semi();
            self.close_and_add_child();
            return;
        }

        // Unexpected token — emit contextual error
        emitter
            .error(
                self.pos,
                AnnotatedString::builder()
                    .plain("expected function body ")
                    .styled("`{`", diag::KW)
                    .plain(", attribute dict, ")
                    .styled("`!meta`", diag::KW)
                    .plain(", or ")
                    .styled("`#loc`", diag::KW)
                    .plain(" but found ")
                    .styled(format!("`{}`", self.peek_text()), diag::OP)
                    .build(),
            )
            .begin_annotation()
            .help(
                None,
                AnnotatedString::builder()
                    .plain("A function ends with a body ")
                    .styled("`{ ^entry: ... }`", diag::EXAMPLE)
                    .plain(" or ")
                    .styled("`;`", diag::KW)
                    .plain(" for a forward declaration")
                    .build(),
            )
            .end_annotation()
            .emit()
            .ok();
        self.error_and_recover(State::RecoverToModule);
    }

    fn handle_param_list(&mut self, emitter: &Emitter<'_, TokenIndex>) {
        self.open_node(NodeKind::ParamList);

        if !self.expect(IrTokenKind::LParen, emitter) {
            self.error_and_recover(State::RecoverToModule);
            return;
        }

        // Empty: ()
        if self.eat(IrTokenKind::RParen) {
            self.close_and_add_child();
            return;
        }

        // Varargs only: (...)
        if self.at(IrTokenKind::DotDotDot) {
            self.advance();
            self.expect(IrTokenKind::RParen, emitter);
            self.close_and_add_child();
            return;
        }

        let first_state = if self.at(IrTokenKind::Dollar) {
            State::TypeParam
        } else {
            State::Param
        };
        self.push_then(first_state, State::ParamListNext);
    }

    fn handle_param_list_next(&mut self, emitter: &Emitter<'_, TokenIndex>) {
        if self.eat(IrTokenKind::RParen) {
            self.close_and_add_child();
            return;
        }

        if self.at_eof() {
            emitter
                .error(self.pos, "unterminated parameter list; expected `)`")
                .fixit(Fix::rel_insert(0, ")", Some("Insert closing `)`")))
                .emit()
                .ok();
            self.error_and_recover(State::RecoverToModule);
            return;
        }

        // Missing separator — recover and continue if next looks like a param
        if !self.at(IrTokenKind::Comma) {
            if self.at(IrTokenKind::Percentage) || self.at(IrTokenKind::Dollar) {
                // Looks like next param — emit missing comma error but keep going
                emitter
                    .error(self.pos, "missing `,` between parameters")
                    .fixit(Fix::rel_insert(0, ", ", Some("Insert `,`")))
                    .emit()
                    .ok();
                self.push_then(State::Param, State::ParamListNext);
                return;
            }

            emitter
                .error(
                    self.pos,
                    format!(
                        "expected `,` or `)` in parameter list, found `{}`",
                        self.peek_text()
                    ),
                )
                .begin_annotation()
                .help(
                    None,
                    "Parameters are separated by commas: `(%a: !i64, %b: !i32)`",
                )
                .end_annotation()
                .emit()
                .ok();
            self.error_and_recover(State::RecoverToModule);
            return;
        }

        self.advance(); // consume ,

        // Trailing comma before ) is allowed
        if self.eat(IrTokenKind::RParen) {
            self.close_and_add_child();
            return;
        }

        // C-style varargs at end: (%fmt: !ptr<!u8>, ...)
        if self.at(IrTokenKind::DotDotDot) {
            self.advance();
            self.expect(IrTokenKind::RParen, emitter);
            self.close_and_add_child();
            return;
        }

        let next = if self.at(IrTokenKind::Dollar) {
            State::TypeParam
        } else {
            State::Param
        };
        self.push_then(next, State::ParamListNext);
    }

    fn handle_param(&mut self, emitter: &Emitter<'_, TokenIndex>) {
        self.open_node(NodeKind::Param);

        // Optional #const prefix: #const %name : !type
        if self.at(IrTokenKind::Hash) && self.peek_text_at(1) == "const" {
            self.open_node(NodeKind::ConstAnnot);
            self.advance(); // #
            self.advance(); // const
            self.close_and_add_child();
        }

        // %name
        if !self.eat_value_id(emitter) {
            self.error_and_recover(State::RecoverToModule);
            return;
        }

        // Optional register hint before type colon: %name:rcx : !type
        // Disambiguate: :rcx (hint) vs : !type (type annotation)
        // Hint = Colon + Identifier (no Bang after)
        // Type = Colon + Bang
        if self.at(IrTokenKind::Colon)
            && self.try_peek_kind_at(1) == Some(IrTokenKind::Identifier)
            && self.try_peek_kind_at(2) == Some(IrTokenKind::Colon)
        {
            self.advance(); // :
            self.open_node(NodeKind::RegHint);
            self.advance(); // reg name
            self.close_and_add_child();
        }

        // Type annotation: : !type
        if !self.expect(IrTokenKind::Colon, emitter) {
            self.error_and_recover(State::RecoverToModule);
            return;
        }

        self.push_then(State::Type, State::ParamTypeAnnot);
    }

    fn handle_param_type_annot(&mut self, emitter: &Emitter<'_, TokenIndex>) {
        // #type — shorthand for !type #const (compile-time type value)
        if self.at(IrTokenKind::Hash) && self.peek_text_at(1) == "type" {
            // The type was already parsed — replace it with a #type constraint node
            // #type means: the value IS a type and must be compile-time
            self.open_node(NodeKind::TypeConstraint);
            self.advance(); // #
            self.advance(); // type
            self.close_and_add_child();
            self.push(State::ParamFinish);
            return;
        }

        // #const suffix — forces compile-time value
        if self.at(IrTokenKind::Hash) && self.peek_text_at(1) == "const" {
            self.open_node(NodeKind::ConstAnnot);
            self.advance(); // #
            self.advance(); // const
            self.close_and_add_child();
        }

        // Optional default value: = literal | %name | @global
        if self.eat(IrTokenKind::Eq) {
            match self.peek() {
                IrTokenKind::IntLiteral
                | IrTokenKind::FloatLiteral
                | IrTokenKind::TrueBoolLiteral
                | IrTokenKind::FalseBoolLiteral
                | IrTokenKind::StringLiteral => {
                    self.advance();
                }
                IrTokenKind::Percentage => {
                    self.advance(); // %
                    self.advance(); // name
                }
                IrTokenKind::At => {
                    self.eat_func_name(emitter);
                }
                IrTokenKind::Identifier
                    if matches!(self.peek_text().borrow(), "zeroinit" | "undef" | "null") =>
                {
                    self.advance();
                }
                _ => {
                    emitter
                        .error(
                            self.pos,
                            format!("expected default value, found `{}`", self.peek_text()),
                        )
                        .begin_annotation()
                        .help(
                            None,
                            "Default values can be literals (`42`, `3.14`, `true`), \
                         SSA values (`%x`), globals (`@CONST`), \
                         or `zeroinit` / `undef` / `null`",
                        )
                        .end_annotation()
                        .emit()
                        .ok();
                }
            }
        }

        if self.at(IrTokenKind::Bang) && self.peek_text_at(1) == "meta" {
            self.push_then(State::MetaAnnot, State::ParamFinish);
            return;
        }

        self.push(State::ParamFinish);
    }

    fn handle_param_finish(&mut self, _emitter: &Emitter<'_, TokenIndex>) {
        self.close_and_add_child();
    }

    fn handle_func_def_close(&mut self, _emitter: &Emitter<'_, TokenIndex>) {
        self.eat_semi();
        self.close_and_add_child(); // FuncDef node
    }

    fn handle_global_var(&mut self, emitter: &Emitter<'_, TokenIndex>) {
        self.open_node(NodeKind::GlobalVar);
        self.advance(); // global
        if !self.eat_func_name(emitter) {
            self.error_and_recover(State::RecoverToModule);
            return;
        }
        self.expect(IrTokenKind::Colon, emitter);
        self.push_then(State::Type, State::GlobalVarFinish);
    }

    fn handle_global_extern(&mut self, emitter: &Emitter<'_, TokenIndex>) {
        self.open_node(NodeKind::GlobalExtern);
        self.advance(); // global
        self.advance(); // .
        self.advance(); // extern
        if !self.eat_func_name(emitter) {
            self.error_and_recover(State::RecoverToModule);
            return;
        }
        self.expect(IrTokenKind::Colon, emitter);
        self.push_then(State::Type, State::FuncExternFinish);
    }

    fn handle_global_var_finish(&mut self, _emitter: &Emitter<'_, TokenIndex>) {
        // Optional attr dict { linkage = "external", ... }
        if self.at(IrTokenKind::LBrace) && self.looks_like_attr_dict() {
            self.push_then(State::AttrDict, State::GlobalVarFinish);
            return;
        }

        // Optional initializer: = value
        if self.eat(IrTokenKind::Eq) {
            self.push(State::GlobalVarInitializer);
            return;
        }

        // Optional !meta
        if self.at(IrTokenKind::Bang) {
            self.push_then(State::MetaAnnot, State::GlobalVarFinish);
            return;
        }

        // Optional #loc(...)
        if self.at(IrTokenKind::Hash) && self.peek_text_at(1) == "loc" {
            self.push_then(State::LocAnnot, State::StructFieldAnnot);
            return;
        }

        self.eat_semi();
        self.close_and_add_child();
    }

    fn handle_global_var_initializer(&mut self, emitter: &Emitter<'_, TokenIndex>) {
        // Initializer is one of:
        //   literal:        42  3.14  true  "hello"
        //   zeroinit:       zeroinit
        //   undef:          undef
        //   null:           null
        //   aggregate:      { val, val, ... }  or  [ val, val, ... ]
        //   global ref:     @other_global
        //   nested region:  { ^entry: ... }  — for func-like globals (rare)

        match self.peek() {
            IrTokenKind::IntLiteral
            | IrTokenKind::FloatLiteral
            | IrTokenKind::TrueBoolLiteral
            | IrTokenKind::FalseBoolLiteral
            | IrTokenKind::StringLiteral => {
                self.advance();
                self.push(State::GlobalVarFinish);
            }

            // Keyword constants: zeroinit  undef  null
            IrTokenKind::Identifier
                if matches!(self.peek_text().borrow(), "zeroinit" | "undef" | "null") =>
            {
                self.advance();
                self.push(State::GlobalVarFinish);
            }

            // Global reference: @other_global
            IrTokenKind::At => {
                self.eat_func_name(emitter);
                self.push(State::GlobalVarFinish);
            }

            // Struct / array aggregate initializer: { val, val, ... }
            IrTokenKind::LBrace => {
                self.advance(); // {
                self.push_then(State::GlobalVarAggregateItems, State::GlobalVarFinish);
            }

            // Array initializer: [ val, val, ... ]
            IrTokenKind::LBracket => {
                self.advance(); // [
                self.push_then(State::GlobalVarArrayItems, State::GlobalVarFinish);
            }

            _ => {
                emitter
                    .error(
                        self.pos,
                        format!("expected initializer value, found `{}`", self.peek_text()),
                    )
                    .begin_annotation()
                    .help(
                        None,
                        "Valid initializers: literals (`42`, `3.14`, `true`, `\"str\"`), \
                     `zeroinit`, `undef`, `null`, struct `{ v, v }`, \
                     array `[ v, v ]`, or `@global`",
                    )
                    .end_annotation()
                    .emit()
                    .ok();
                self.error_and_recover(State::RecoverToModule);
            }
        }
    }

    fn handle_global_var_aggregate_items(&mut self, emitter: &Emitter<'_, TokenIndex>) {
        if self.eat(IrTokenKind::RBrace) {
            // parent will handle the close
            return;
        }

        if self.at_eof() {
            emitter
                .error(self.pos, "unterminated aggregate initializer; expected `}`")
                .fixit(Fix::rel_insert(0, "}", Some("Insert closing `}`")))
                .emit()
                .ok();
            self.error_and_recover(State::RecoverToModule);
            return;
        }

        self.consume_initializer_value(emitter);
        self.eat(IrTokenKind::Comma);
        self.push(State::GlobalVarAggregateItems);
    }

    fn handle_global_var_array_items(&mut self, emitter: &Emitter<'_, TokenIndex>) {
        if self.eat(IrTokenKind::RBracket) {
            return;
        }
        if self.at_eof() {
            emitter
                .error(self.pos, "unterminated array initializer; expected `]`")
                .fixit(Fix::rel_insert(0, "]", Some("Insert closing `]`")))
                .emit()
                .ok();
            self.error_and_recover(State::RecoverToModule);
            return;
        }

        self.consume_initializer_value(emitter);
        self.eat(IrTokenKind::Comma);
        self.push(State::GlobalVarArrayItems);
    }

    fn consume_initializer_value(&mut self, emitter: &Emitter<'_, TokenIndex>) {
        match self.peek() {
            IrTokenKind::IntLiteral
            | IrTokenKind::FloatLiteral
            | IrTokenKind::TrueBoolLiteral
            | IrTokenKind::FalseBoolLiteral
            | IrTokenKind::StringLiteral => {
                self.advance();
            }

            IrTokenKind::Identifier
                if matches!(self.peek_text().borrow(), "zeroinit" | "undef" | "null") =>
            {
                self.advance();
            }

            IrTokenKind::At => {
                self.eat_func_name(emitter);
            }

            IrTokenKind::LBrace => {
                self.advance();
                let mut depth = 1usize;
                while depth > 0 && !self.at_eof() {
                    if self.at(IrTokenKind::LBrace) {
                        depth += 1;
                    }
                    if self.at(IrTokenKind::RBrace) {
                        depth -= 1;
                    }
                    self.advance();
                }
            }

            IrTokenKind::LBracket => {
                self.advance();
                let mut depth = 1usize;
                while depth > 0 && !self.at_eof() {
                    if self.at(IrTokenKind::LBracket) {
                        depth += 1;
                    }
                    if self.at(IrTokenKind::RBracket) {
                        depth -= 1;
                    }
                    self.advance();
                }
            }

            _ => {
                emitter
                    .error(
                        self.pos,
                        format!("expected aggregate element, found `{}`", self.peek_text()),
                    )
                    .emit()
                    .ok();
                // Advance one token to avoid infinite loop
                self.advance();
            }
        }
    }

    fn handle_data_section(&mut self, emitter: &Emitter<'_, TokenIndex>) {
        self.open_node(NodeKind::DataSection);
        self.advance(); // '.'
        self.advance(); // rodata, data, or bss
        self.expect(IrTokenKind::LBrace, emitter);
        self.push(State::DataItems);
    }

    fn handle_data_items(&mut self, emitter: &Emitter<'_, TokenIndex>) {
        if self.eat(IrTokenKind::RBrace) {
            self.eat_semi();
            self.close_and_add_child();
            return;
        }

        if self.at_eof() {
            self.close_and_add_child();
            return;
        }

        if !self.expect(IrTokenKind::At, emitter) {
            self.recover_to_module_boundary();
            return;
        }

        self.expect(IrTokenKind::Identifier, emitter);
        self.expect(IrTokenKind::Colon, emitter);
        self.skip_until(&[IrTokenKind::At, IrTokenKind::RBrace, IrTokenKind::FileEnd]);
        self.push(State::DataItems);
    }

    fn handle_region(&mut self, emitter: &Emitter<'_, TokenIndex>) {
        self.open_node(NodeKind::Region);

        if !self.expect(IrTokenKind::LBrace, emitter) {
            self.error_and_recover(State::RecoverToBlock);
            return;
        }

        self.push(State::RegionBody);
    }

    fn handle_region_body(&mut self, emitter: &Emitter<'_, TokenIndex>) {
        if self.eat(IrTokenKind::RBrace) {
            self.close_and_add_child();
            return;
        }

        if self.at_eof() {
            emitter
                .error(self.pos, "unterminated region; expected `}`")
                .fixit(Fix::rel_insert(0, "}", Some("Insert closing `}`")))
                .emit()
                .ok();
            self.error_and_recover(State::RecoverToBlock);
            return;
        }

        if self.at(IrTokenKind::Caret) {
            self.push_then(State::Block, State::RegionBody);
            return;
        }

        emitter
            .error(
                self.pos,
                AnnotatedString::builder()
                    .plain("unexpected ")
                    .styled(format!("`{}`", self.peek_text()), diag::OP)
                    .plain(" inside a region")
                    .build(),
            )
            .begin_annotation()
            .help(
                None,
                AnnotatedString::builder()
                    .plain("Regions contain blocks. Each block starts with ")
                    .styled("`^label:`", diag::EXAMPLE)
                    .build(),
            )
            .end_annotation()
            .emit()
            .ok();
        self.error_and_recover(State::RecoverToBlock);
    }

    fn handle_block(&mut self, emitter: &Emitter<'_, TokenIndex>) {
        self.open_node(NodeKind::Block);

        // ^label
        if !self.eat_block_label(emitter) {
            self.error_and_recover(State::RecoverToBlock);
            return;
        }

        // Optional block argument list: (%a: !T, %b: !U)
        if self.eat(IrTokenKind::LParen) {
            self.open_node(NodeKind::BlockArgs);
            if self.eat(IrTokenKind::RParen) {
                // Empty: ()
                self.close_and_add_child(); // BlockArgs
            } else {
                self.push_then(State::BlockArg, State::BlockArgNext);
                return;
            }
        }

        // : [ !meta { ... } ] ops...
        self.expect(IrTokenKind::Colon, emitter);
        if self.at(IrTokenKind::Bang) && self.peek_text_at(1) == "meta" {
            self.push_then(State::MetaAnnot, State::BlockOps);
            return;
        }
        self.push(State::BlockOps);
    }

    fn handle_block_arg(&mut self, emitter: &Emitter<'_, TokenIndex>) {
        self.open_node(NodeKind::BlockArg);

        // %name — ValueId node
        if !self.eat_value_id(emitter) {
            self.error_and_recover(State::RecoverToBlock);
            return;
        }

        // Optional register hint: %name:rcx : !type
        // Hint = Colon + Identifier NOT followed by another Colon
        // Type = Colon + Bang
        if self.at(IrTokenKind::Colon)
            && self.try_peek_kind_at(1) == Some(IrTokenKind::Identifier)
            && self.try_peek_kind_at(2) == Some(IrTokenKind::Colon)
        {
            self.advance(); // :
            self.open_node(NodeKind::RegHint);
            self.advance(); // register name e.g. rcx, xmm0
            self.close_and_add_child(); // RegHint
        }

        // : !type  — mandatory type annotation
        if !self.expect(IrTokenKind::Colon, emitter) {
            self.error_and_recover(State::RecoverToBlock);
            return;
        }

        self.push_then(State::Type, State::BlockArgFinish);
    }

    fn handle_block_arg_finish(&mut self, _emitter: &Emitter<'_, TokenIndex>) {
        // Type node was just parsed — it is already a child via close_and_add_child
        self.close_and_add_child(); // BlockArg — adopts %name [RegHint] Type
    }

    fn handle_block_arg_next(&mut self, emitter: &Emitter<'_, TokenIndex>) {
        if self.eat(IrTokenKind::RParen) {
            // Arg list done — close BlockArgs, then parse block body
            self.close_and_add_child(); // BlockArgs
            if !self.expect(IrTokenKind::Colon, emitter) {
                self.error_and_recover(State::RecoverToBlock);
                return;
            }
            if self.at(IrTokenKind::Bang) && self.peek_text_at(1) == "meta" {
                self.push_then(State::MetaAnnot, State::BlockOps);
                return;
            }
            self.push(State::BlockOps);
            return;
        }

        if self.at_eof() {
            self.mark_error();
            emitter
                .error(
                    self.pos,
                    AnnotatedString::builder()
                        .plain("unterminated block argument list; expected ")
                        .styled("`)`", diag::KW)
                        .build(),
                )
                .fixit(Fix::rel_insert(0, ")", Some("Insert closing `)`")))
                .emit()
                .ok();
            self.error_and_recover(State::RecoverToBlock);
            return;
        }

        if !self.at(IrTokenKind::Comma) {
            self.mark_error();
            if self.at(IrTokenKind::Percentage) {
                // Looks like another arg — emit missing comma and recover
                emitter
                    .error(
                        self.pos,
                        AnnotatedString::builder()
                            .plain("missing ")
                            .styled("`,`", diag::KW)
                            .plain(" between block arguments")
                            .build(),
                    )
                    .fixit(Fix::rel_insert(0, ", ", Some("Insert `,`")))
                    .emit()
                    .ok();
                self.push_then(State::BlockArg, State::BlockArgNext); // ← include continuation
                return;
            }
            emitter
                .error(
                    self.pos,
                    AnnotatedString::builder()
                        .plain("expected ")
                        .styled("`,`", diag::KW)
                        .plain(" or ")
                        .styled("`)`", diag::KW)
                        .plain(" in block argument list but found ")
                        .styled(format!("`{}`", self.peek_text()), diag::OP)
                        .build(),
                )
                .emit()
                .ok();
            self.error_and_recover(State::RecoverToBlock);
            return;
        }

        self.advance(); // ,

        // Trailing comma before ) is allowed
        if self.eat(IrTokenKind::RParen) {
            self.close_and_add_child(); // BlockArgs
            if !self.expect(IrTokenKind::Colon, emitter) {
                self.error_and_recover(State::RecoverToBlock);
                return;
            }
            if self.at(IrTokenKind::Bang) && self.peek_text_at(1) == "meta" {
                self.push_then(State::MetaAnnot, State::BlockOps);
                return;
            }
            self.push(State::BlockOps);
            return;
        }

        self.push_then(State::BlockArg, State::BlockArgNext); // ← was missing continuation
    }

    fn handle_block_ops(&mut self, _emitter: &Emitter<'_, TokenIndex>) {
        if self.at(IrTokenKind::Caret) || self.at(IrTokenKind::RBrace) || self.at_eof() {
            self.close_and_add_child();
            return;
        }
        self.push_then(State::Op, State::BlockOps);
    }

    fn handle_op(&mut self, _emitter: &Emitter<'_, TokenIndex>) {
        self.open_node(NodeKind::Op);

        // Optional #const prefix — forced compile-time evaluation
        if self.at(IrTokenKind::Hash) && self.peek_text_at(1) == "const" {
            self.open_node(NodeKind::ConstAnnot);
            self.advance(); // #
            self.advance(); // const
            self.close_and_add_child();
        }

        if self.at(IrTokenKind::Percentage) && self.is_result_bind() {
            self.push_seq(State::OpResultBind, State::OpBody, State::OpFinish);
            return;
        }

        self.push_then(State::OpBody, State::OpFinish);
    }

    fn is_result_bind(&self) -> bool {
        let mut offset = 0u32;
        loop {
            // Expect %
            if self.peek_kind_at(offset) != IrTokenKind::Percentage {
                return false;
            }
            offset += 1;

            // Expect identifier (first component of possibly dotted name)
            if self.peek_kind_at(offset) != IrTokenKind::Identifier {
                return false;
            }
            offset += 1;

            // Consume optional dotted suffix: .component (.component)*
            // e.g. %result.0  %loop.iv  %my.var.2
            loop {
                if self.peek_kind_at(offset) != IrTokenKind::Dot {
                    break;
                }
                let next = self.peek_kind_at(offset + 1);
                if !matches!(next, IrTokenKind::Identifier | IrTokenKind::IntLiteral) {
                    break;
                }
                offset += 2; // consume . and component
            }

            // = confirms it is a result bind
            if self.peek_kind_at(offset) == IrTokenKind::Eq {
                return true;
            }

            // , continues the result list: %a, %b, %c.0 =
            if self.peek_kind_at(offset) == IrTokenKind::Comma {
                offset += 1;
                continue;
            }

            // Anything else — not a result bind
            return false;
        }
    }

    /// %a, %b, ... =
    fn handle_op_result_bind(&mut self, emitter: &Emitter<'_, TokenIndex>) {
        self.open_node(NodeKind::ResultBind);
        loop {
            if !self.eat_value_id(emitter) {
                self.error_and_recover(State::RecoverToBlock);
                return;
            }
            if !self.eat(IrTokenKind::Comma) {
                break;
            }
            if !self.at(IrTokenKind::Percentage) {
                break;
            }
        }
        if !self.expect(IrTokenKind::Eq, emitter) {
            self.error_and_recover(State::RecoverToBlock);
            return;
        }
        self.close_and_add_child();
    }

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

    fn handle_generic_op_operands(&mut self, emitter: &Emitter<'_, TokenIndex>) {
        // Operands: %ssa_value  or  @global_ref
        // Stops at anything else — next token belongs to tail
        match self.peek() {
            IrTokenKind::Percentage => {
                if !self.eat_value_id(emitter) {
                    self.error_and_recover(State::RecoverToBlock);
                    return;
                }
            }
            IrTokenKind::At => {
                // @global  @"external.name"  @ns::func
                if !self.eat_global_ref(emitter) {
                    self.error_and_recover(State::RecoverToBlock);
                    return;
                }
            }
            // Literals are also valid operands in some ops
            IrTokenKind::IntLiteral
            | IrTokenKind::FloatLiteral
            | IrTokenKind::TrueBoolLiteral
            | IrTokenKind::FalseBoolLiteral
            | IrTokenKind::StringLiteral => {
                self.eat_literal(emitter);
            }
            // Nothing recognisable — operand list is done
            _ => {
                self.push(State::GenericOpTail);
                return;
            }
        }

        if self.eat(IrTokenKind::Comma) {
            // Peek to decide whether another operand follows
            // or the comma was a separator before { : ! #
            if matches!(
                self.peek(),
                IrTokenKind::Percentage
                    | IrTokenKind::At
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
        // 1. Attr dict
        if self.at(IrTokenKind::LBrace) && self.looks_like_attr_dict() {
            self.push_then(State::AttrDict, State::GenericOpTail);
            return;
        }

        // 2. Type sig
        if self.at(IrTokenKind::Colon) {
            self.push_then(State::GenericOpTypeSig, State::GenericOpTail);
            return;
        }

        // 3. !meta
        if self.at(IrTokenKind::Bang) && self.peek_text_at(1) == "meta" {
            self.push_then(State::MetaAnnot, State::GenericOpTail);
            return;
        }

        // 4. #loc
        if self.at(IrTokenKind::Hash) && self.peek_text_at(1) == "loc" {
            self.push_then(State::LocAnnot, State::GenericOpTail);
            return;
        }

        // 5. Regions
        if self.at(IrTokenKind::LBrace) && !self.looks_like_attr_dict() {
            self.push_then(State::GenericOpRegions, State::GenericOpTail);
            return;
        }

        self.eat_semi();
        self.close_and_add_child();
    }

    fn handle_generic_op_type_sig(&mut self, _emitter: &Emitter<'_, TokenIndex>) {
        self.eat(IrTokenKind::Colon); // :
        self.open_node(NodeKind::TypeSig);

        if self.at(IrTokenKind::LParen) {
            self.advance(); // (
            if self.eat(IrTokenKind::RParen) {
                if self.eat(IrTokenKind::Arrow) {
                    self.push(State::GenericOpTypeSigOutput);
                } else {
                    self.close_and_add_child();
                }
                return;
            }
            self.push_then(State::Type, State::GenericOpTypeSigNext);
            return;
        }

        self.push_then(State::Type, State::GenericOpTypeSigClose);
    }

    // Reached after a single : !T — checks for optional ->
    fn handle_generic_op_type_sig_close(&mut self, _emitter: &Emitter<'_, TokenIndex>) {
        if self.eat(IrTokenKind::Arrow) {
            // Has output — dispatch on ( vs !
            if self.at(IrTokenKind::LParen) {
                self.advance(); // (
                if self.eat(IrTokenKind::RParen) {
                    self.close_and_add_child(); // -> () empty output
                    return;
                }
                self.push_then(State::Type, State::GenericOpTypeSigOutputNext);
                return;
            }
            // Single output type
            self.push_then(State::Type, State::GenericOpTypeSigDone);
            return;
        }
        // No arrow — the single type is the only annotation
        self.close_and_add_child(); // TypeSig
    }

    // Reached after -> was already consumed — parse output type(s)
    fn handle_generic_op_type_sig_output(&mut self, _emitter: &Emitter<'_, TokenIndex>) {
        if self.at(IrTokenKind::LParen) {
            self.advance(); // (
            if self.eat(IrTokenKind::RParen) {
                self.close_and_add_child(); // -> () empty output
                return;
            }
            self.push_then(State::Type, State::GenericOpTypeSigOutputNext);
            return;
        }
        // Single output: -> !T
        self.push_then(State::Type, State::GenericOpTypeSigDone);
    }

    fn handle_generic_op_type_sig_next(&mut self, emitter: &Emitter<'_, TokenIndex>) {
        if self.eat(IrTokenKind::Comma) {
            if self.at(IrTokenKind::RParen) {
                self.advance(); // trailing comma
                if self.eat(IrTokenKind::Arrow) {
                    self.push(State::GenericOpTypeSigOutput);
                    return;
                }
                self.close_and_add_child();
                return;
            }
            self.push_then(State::Type, State::GenericOpTypeSigNext);
            return;
        }
        if self.eat(IrTokenKind::RParen) {
            if self.eat(IrTokenKind::Arrow) {
                self.push(State::GenericOpTypeSigOutput);
                return;
            }
            self.close_and_add_child();
            return;
        }
        self.mark_error();
        emitter
            .error(
                self.pos,
                AnnotatedString::builder()
                    .plain("expected ")
                    .styled("`,`", diag::KW)
                    .plain(" or ")
                    .styled("`)`", diag::KW)
                    .plain(" in type signature but found ")
                    .styled(format!("`{}`", self.peek_text()), diag::OP)
                    .build(),
            )
            .emit()
            .ok();
        self.skip_until(&[
            IrTokenKind::Bang,
            IrTokenKind::Hash,
            IrTokenKind::LBrace,
            IrTokenKind::Caret,
            IrTokenKind::RBrace,
            IrTokenKind::Semi,
            IrTokenKind::FileEnd,
        ]);
        self.close_and_add_child();
    }

    fn handle_generic_op_type_sig_output_next(&mut self, emitter: &Emitter<'_, TokenIndex>) {
        if self.eat(IrTokenKind::Comma) {
            if self.at(IrTokenKind::RParen) {
                self.advance(); // trailing comma
                self.close_and_add_child(); // TypeSig
                return;
            }
            self.push_then(State::Type, State::GenericOpTypeSigOutputNext);
            return;
        }
        if self.eat(IrTokenKind::RParen) {
            self.close_and_add_child(); // TypeSig
            return;
        }
        self.mark_error();
        emitter
            .error(
                self.pos,
                AnnotatedString::builder()
                    .plain("expected ")
                    .styled("`,`", diag::KW)
                    .plain(" or ")
                    .styled("`)`", diag::KW)
                    .plain(" in output type list but found ")
                    .styled(format!("`{}`", self.peek_text()), diag::OP)
                    .build(),
            )
            .emit()
            .ok();
        self.close_and_add_child();
    }

    fn handle_generic_op_type_sig_done(&mut self, _emitter: &Emitter<'_, TokenIndex>) {
        self.close_and_add_child(); // TypeSig
    }

    fn handle_generic_op_regions(&mut self, _emitter: &Emitter<'_, TokenIndex>) {
        if self.at(IrTokenKind::LBrace) && !self.looks_like_attr_dict() {
            self.push(State::Region);
        }
    }

    fn handle_op_body(&mut self, emitter: &Emitter<'_, TokenIndex>) {
        self.open_node(NodeKind::OpBody);

        let old_pos = self.pos;

        if self.eat_op_name(emitter) == 0 {
            self.error_and_recover(State::RecoverToBlock);
            return;
        }

        let (op_name, op_span) = self.assemble_op_name(old_pos, self.pos());
        if let Some(p) = self
            .lookup_op(op_name)
            .as_ref()
            .map(|h| h.get_cst_parser())
            .flatten()
        {
            if let Some(cp) = self.checkpoints.last_mut() {
                let id = self
                    .buf
                    .value_store
                    .write()
                    .expect("write lock")
                    .string_literals()
                    .intern(op_name);

                cp.op_name_hint = Some(OpKind::Plugin {
                    op: id,
                    dialect: p.name(),
                });
                cp.op_flags_hint = p.flags(op_name);
                // op_flag = cp.op_flags_hint;
            }

            self.save_token(old_pos);
            if !p.parse_op(self, op_name, op_span, emitter) {
                self.error_and_recover(State::RecoverToBlock);
            }
            self.restore_token();
        } else {
            self.parse_generic_op(op_name, emitter);
            return;
        };
    }

    fn handle_op_tail(&mut self, _emitter: &Emitter<'_, TokenIndex>) {
        if self.at(IrTokenKind::Bang) {
            self.push_then(State::MetaAnnot, State::OpTail);
            return;
        }
        if self.at(IrTokenKind::Hash) && self.peek_text_at(1) == "loc" {
            self.push_then(State::LocAnnot, State::OpTail);
            return;
        }
    }

    fn handle_op_finish(&mut self, _emitter: &Emitter<'_, TokenIndex>) {
        self.eat_semi();
        self.close_and_add_child();
    }

    fn handle_type(&mut self, emitter: &Emitter<'_, TokenIndex>) {
        self.open_node(NodeKind::Type);
        if !self.expect(IrTokenKind::Bang, emitter) {
            self.error_and_recover(State::RecoverToBlock);
            return;
        }
        self.push(State::TypeInner);
    }

    fn handle_type_inner(&mut self, emitter: &Emitter<'_, TokenIndex>) {
        if !self.at(IrTokenKind::Identifier) {
            self.close_and_add_child();
            return;
        }

        match self.peek_text().borrow() {
            "ptr" => {
                self.set_kind(NodeKind::PtrType);
                self.advance();
                self.expect(IrTokenKind::LAngle, emitter);
                self.push_then(State::Type, State::PtrTypeClose);
            }
            "array" => {
                self.set_kind(NodeKind::ArrayType);
                self.advance();
                self.expect(IrTokenKind::LAngle, emitter);
                self.push_then(State::Type, State::ArrayTypeDim);
            }
            "memref" => {
                self.set_kind(NodeKind::MemrefType);
                self.advance();
                self.expect(IrTokenKind::LAngle, emitter);
                self.push_then(State::Type, State::MemrefTypeDims);
            }
            "vec" => {
                self.set_kind(NodeKind::VecType);
                self.advance();
                self.expect(IrTokenKind::LAngle, emitter);
                self.push_then(State::Type, State::VecTypeClose);
            }
            "reg" => {
                self.set_kind(NodeKind::RegType);
                self.advance();
                self.expect(IrTokenKind::LAngle, emitter);
                self.push(State::RegTypeClose);
            }
            "fn" => {
                self.set_kind(NodeKind::FuncType);
                self.advance();
                self.expect(IrTokenKind::LAngle, emitter);
                self.push(State::FuncTypeClose);
            }

            "type" => {
                self.set_kind(NodeKind::TypeVal);
                self.advance();
                self.close_and_add_child();
            }
            "any" => {
                self.set_kind(NodeKind::NamedType);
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
            t if t.starts_with('i')
                && t.len() > 1
                && t[1..].chars().all(|c| c.is_ascii_digit()) =>
            {
                self.set_kind(NodeKind::SignedIntegerType);
                self.advance();
                self.close_and_add_child();
            }
            t if t.starts_with('u')
                && t.len() > 1
                && t[1..].chars().all(|c| c.is_ascii_digit()) =>
            {
                self.set_kind(NodeKind::UnsignedIntegerType);
                self.advance();
                self.close_and_add_child();
            }
            "f16" | "bf16" | "f32" | "f64" | "f80" | "f128" | "ppc_f128" => {
                self.set_kind(NodeKind::FloatType);
                self.advance();
                self.close_and_add_child();
            }

            _ => {
                let type_handler = self.lookup_type_handler();
                if let Some(h) = type_handler.as_ref().map(|h| h.get_cst_parser()).flatten() {
                    h.parse_type(self, emitter);
                    return;
                }

                self.set_kind(NodeKind::NamedType);
                self.advance(); // name (may start with @)
                if self.eat(IrTokenKind::LAngle) {
                    self.set_kind(NodeKind::GenericType);
                    self.push_then(State::GenericArgs, State::GenericTypeClose);
                } else {
                    self.close_and_add_child();
                }
            }
        }
    }

    fn handle_ptr_type_close(&mut self, emitter: &Emitter<'_, TokenIndex>) {
        self.expect(IrTokenKind::RAngle, emitter);
        self.close_and_add_child();
    }

    fn handle_array_type_dim(&mut self, emitter: &Emitter<'_, TokenIndex>) {
        self.expect(IrTokenKind::Comma, emitter);

        match self.peek() {
            IrTokenKind::IntLiteral | IrTokenKind::Question => {
                self.advance();
            }
            IrTokenKind::Percentage => {
                self.advance();
                self.advance();
            }
            _ => {
                self.mark_error();
                emitter
                    .error(
                        self.pos,
                        "expected array dimension: integer, `?`, or `%name`",
                    )
                    .emit()
                    .ok();
            }
        }
        self.push(State::AngleClose);
    }

    fn handle_array_type_close(&mut self, emitter: &Emitter<'_, TokenIndex>) {
        self.expect(IrTokenKind::RAngle, emitter);
        self.close_and_add_child();
    }

    fn handle_memref_type_dims(&mut self, _emitter: &Emitter<'_, TokenIndex>) {
        if self.eat(IrTokenKind::Comma) {
            self.push(State::MemrefTypeNextDim);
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
                self.advance();
                self.advance();
            }
            _ => {}
        }
        if self.eat(IrTokenKind::Comma) && !self.at(IrTokenKind::RAngle) {
            self.push(State::MemrefTypeNextDim);
        } else {
            self.push(State::AngleClose);
        }
    }

    fn handle_vec_type_close(&mut self, emitter: &Emitter<'_, TokenIndex>) {
        self.expect(IrTokenKind::Comma, emitter);
        self.advance(); // dimension
        self.expect(IrTokenKind::RAngle, emitter);
        self.close_and_add_child();
    }

    fn handle_reg_type_close(&mut self, emitter: &Emitter<'_, TokenIndex>) {
        self.advance(); // reg class name
        self.expect(IrTokenKind::RAngle, emitter);
        self.close_and_add_child();
    }

    fn handle_func_type_close(&mut self, _emitter: &Emitter<'_, TokenIndex>) {
        self.skip_until(&[IrTokenKind::RAngle, IrTokenKind::FileEnd]);
        self.eat(IrTokenKind::RAngle);
        self.close_and_add_child();
    }

    fn handle_angle_close(&mut self, emitter: &Emitter<'_, TokenIndex>) {
        self.expect(IrTokenKind::RAngle, emitter);
        self.close_and_add_child();
    }

    fn handle_const_annot(&mut self, emitter: &Emitter<'_, TokenIndex>) {
        self.open_node(NodeKind::ConstAnnot);
        if !self.expect(IrTokenKind::Hash, emitter) {
            self.mark_error();
            self.close_and_add_child();
            return;
        }
        if !self.expect_keyword("const", emitter) {
            self.mark_error();
            self.close_and_add_child();
            return;
        }
        self.close_and_add_child();
    }

    // $T [ : Constraint ] [ = !default_type ]
    fn handle_type_param(&mut self, emitter: &Emitter<'_, TokenIndex>) {
        self.open_node(NodeKind::TypeParam);

        // Optional #const prefix — makes this a const value param: #const $N : !i64
        let is_const = self.at(IrTokenKind::Hash) && self.peek_text_at(1) == "const";
        if is_const {
            self.open_node(NodeKind::ConstAnnot);
            self.advance(); // #
            self.advance(); // const
            self.close_and_add_child();
        }

        if !self.expect(IrTokenKind::Dollar, emitter) {
            self.error_and_recover(State::RecoverToModule);
            return;
        }

        if !self.expect(IrTokenKind::Identifier, emitter) {
            self.error_and_recover(State::RecoverToModule);
            return;
        }

        if is_const {
            // #const $N : !type - type is mandatory
            if !self.expect(IrTokenKind::Colon, emitter) {
                self.error_and_recover(State::RecoverToModule);
                return;
            }
            self.push_then(State::Type, State::TypeParamFinish);
            return;
        }

        // Optional constraint: $T: Copyable
        if self.eat(IrTokenKind::Colon) {
            if !self.eat_name(emitter) {
                self.error_and_recover(State::RecoverToModule);
                return;
            }
        }

        // Optional default: $T = !i32
        if self.eat(IrTokenKind::Eq) {
            self.push_then(State::TypeParamDefault, State::TypeParamFinish);
            return;
        }

        self.close_and_add_child();
    }

    fn handle_type_param_default(&mut self, emitter: &Emitter<'_, TokenIndex>) {
        match self.peek() {
            // Type default: $T = !i32
            IrTokenKind::Bang => {
                self.push(State::Type);
            }
            IrTokenKind::IntLiteral
            | IrTokenKind::FloatLiteral
            | IrTokenKind::TrueBoolLiteral
            | IrTokenKind::FalseBoolLiteral => {
                self.eat_literal(emitter);
            }
            // Global constant reference: $N = @MAX_SIZE
            IrTokenKind::At => {
                self.eat_global_ref(emitter);
            }
            _ => {
                let got = self.peek_text().to_string();
                emitter
                    .error(
                        self.pos,
                        AnnotatedString::builder()
                            .plain("expected a default value for type parameter but found ")
                            .styled(format!("`{got}`"), diag::OP)
                            .build(),
                    )
                    .begin_annotation()
                    .help(
                        None,
                        AnnotatedString::builder()
                            .plain("Default values can be a type ")
                            .styled("`!i32`", diag::TYPE)
                            .plain(", integer ")
                            .styled("`64`", diag::EXAMPLE)
                            .plain(", float ")
                            .styled("`3.14`", diag::EXAMPLE)
                            .plain(", bool ")
                            .styled("`true`", diag::EXAMPLE)
                            .plain(", or global constant ")
                            .styled("`@MAX`", diag::EXAMPLE)
                            .build(),
                    )
                    .end_annotation()
                    .emit()
                    .ok();
                self.mark_error();
            }
        }
    }

    fn handle_type_param_finish(&mut self, _emitter: &Emitter<'_, TokenIndex>) {
        if self.eat(IrTokenKind::Eq) {
            self.push_then(State::TypeParamDefault, State::TypeParamClose);
            return;
        }
        self.close_and_add_child(); // TypeParam
    }

    fn handle_type_param_close(&mut self, _emitter: &Emitter<'_, TokenIndex>) {
        self.close_and_add_child(); // TypeParam
    }

    fn handle_generic_type_close(&mut self, _emitter: &Emitter<'_, TokenIndex>) {
        self.close_and_add_child(); // GenericType
    }

    fn handle_generic_params(&mut self, emitter: &Emitter<'_, TokenIndex>) {
        self.open_node(NodeKind::GenericParams);

        if self.eat(IrTokenKind::RAngle) {
            self.mark_error();
            emitter
                .error(self.pos, "empty generic parameter list")
                .begin_annotation()
                .help(None, "Remove `<>` if no generic parameters are needed")
                .end_annotation()
                .emit()
                .ok();
            self.close_and_add_child();
            return;
        }
        self.push_then(State::GenericParam, State::GenericParamsNext);
    }

    fn handle_generic_params_next(&mut self, emitter: &Emitter<'_, TokenIndex>) {
        if self.eat(IrTokenKind::RAngle) {
            self.close_and_add_child();
            return;
        }
        if self.at_eof() {
            self.mark_error();
            emitter
                .error(
                    self.pos,
                    "unterminated generic parameter list; expected `>`",
                )
                .fixit(Fix::rel_insert(0, ">", Some("Insert closing `>`")))
                .emit()
                .ok();
            self.error_and_recover(State::RecoverToModule);
            return;
        }
        if !self.expect(IrTokenKind::Comma, emitter) {
            self.error_and_recover(State::RecoverToModule);
            return;
        }
        if self.eat(IrTokenKind::RAngle) {
            self.close_and_add_child();
            return;
        }
        self.push_then(State::GenericParam, State::GenericParamsNext);
    }

    fn handle_generic_param(&mut self, emitter: &Emitter<'_, TokenIndex>) {
        self.open_node(NodeKind::GenericParam);
        if !self.expect(IrTokenKind::Percentage, emitter) {
            self.error_and_recover(State::RecoverToModule);
            return;
        }
        if !self.expect(IrTokenKind::Identifier, emitter) {
            self.error_and_recover(State::RecoverToModule);
            return;
        }
        if !self.expect(IrTokenKind::Colon, emitter) {
            self.error_and_recover(State::RecoverToModule);
            return;
        }
        // Kind is a type: !const.type  !const.i64  !type  etc.
        self.push_then(State::Type, State::GenericParamDefault);
    }

    fn handle_generic_param_default(&mut self, _emitter: &Emitter<'_, TokenIndex>) {
        // Optional variadic: ...
        if self.at(IrTokenKind::DotDotDot) {
            self.advance();
        }
        self.close_and_add_child(); // GenericParam
    }

    fn handle_generic_args(&mut self, emitter: &Emitter<'_, TokenIndex>) {
        self.open_node(NodeKind::GenericParams); // reuse

        if self.eat(IrTokenKind::RAngle) {
            self.mark_error();
            emitter
                .error(self.pos, "empty generic argument list")
                .begin_annotation()
                .help(None, "Remove `<>` or provide type arguments")
                .end_annotation()
                .emit()
                .ok();
            self.close_and_add_child();
            return;
        }
        self.push_then(State::GenericArg, State::GenericArgsNext);
    }

    fn handle_generic_args_next(&mut self, emitter: &Emitter<'_, TokenIndex>) {
        if self.eat(IrTokenKind::RAngle) {
            self.close_and_add_child();
            return;
        }
        if self.at_eof() {
            self.mark_error();
            emitter
                .error(self.pos, "unterminated generic argument list; expected `>`")
                .fixit(Fix::rel_insert(0, ">", Some("Insert closing `>`")))
                .emit()
                .ok();
            self.error_and_recover(State::RecoverToBlock);
            return;
        }
        if !self.expect(IrTokenKind::Comma, emitter) {
            self.error_and_recover(State::RecoverToBlock);
            return;
        }
        if self.eat(IrTokenKind::RAngle) {
            self.close_and_add_child();
            return;
        }
        self.push_then(State::GenericArg, State::GenericArgsNext);
    }

    fn handle_generic_arg_close(&mut self, _emitter: &Emitter<'_, TokenIndex>) {
        self.close_and_add_child();
    }

    fn handle_attr_dict(&mut self, emitter: &Emitter<'_, TokenIndex>) {
        self.open_node(NodeKind::AttrDict);
        self.expect(IrTokenKind::LBrace, emitter);
        self.push(State::AttrDictEntries);
    }

    fn handle_attr_dict_entries(&mut self, emitter: &Emitter<'_, TokenIndex>) {
        if self.eat(IrTokenKind::RBrace) {
            self.close_and_add_child();
            return;
        }
        if self.at_eof() {
            self.close_and_add_child();
            return;
        }
        self.open_node(NodeKind::AttrEntry);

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

        self.push_then(State::AttrValue, State::AttrEntryFinish);
    }

    fn handle_attr_entry_finish(&mut self, _emitter: &Emitter<'_, TokenIndex>) {
        self.eat(IrTokenKind::Comma);
        self.close_and_add_child(); // AttrEntry
        self.push(State::AttrDictEntries); // loop
    }

    fn handle_attr_value(&mut self, emitter: &Emitter<'_, TokenIndex>) {
        self.open_node(NodeKind::AttrEntry);

        match self.peek() {
            // Literals
            _ if self.eat_literal(emitter) => {
                // Literal node already closed and added
            }

            IrTokenKind::Percentage => {
                self.eat_value_id(emitter);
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

            // Type value: !i64  !ptr<!u8>  etc.
            IrTokenKind::Bang => {
                self.push_then(State::Type, State::AttrValueClose);
            }

            // Global reference: @name
            IrTokenKind::At => {
                self.eat_global_ref(emitter);
            }

            // Negative number: -42  -3.14
            IrTokenKind::Identifier
                if self.peek_text() == "-"
                    || matches!(
                        self.peek_kind_at(0),
                        IrTokenKind::IntLiteral | IrTokenKind::FloatLiteral
                    ) =>
            {
                self.advance();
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

            // Plain identifier — op name, enum variant, or named constant
            IrTokenKind::Identifier => {
                self.eat_dotted_ident();
                self.close_and_add_child();
            }

            _ => {
                let attr_handler = self.lookup_attr_handler();
                if let Some(h) = attr_handler.as_ref().map(|h| h.get_cst_parser()).flatten() {
                    h.parse_attr_value(self, emitter);
                    return;
                }

                self.mark_error();
                emitter
                    .error(
                        self.pos,
                        AnnotatedString::builder()
                            .plain("expected an attribute value but found ")
                            .styled(format!("`{}`", self.peek_text()), diag::OP)
                            .build(),
                    )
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
                // Advance one token to avoid infinite loop
                self.advance();
                self.close_and_add_child();
            }
        }
    }

    fn handle_attr_dict_nested(&mut self, emitter: &Emitter<'_, TokenIndex>) {
        if self.eat(IrTokenKind::RBrace) {
            return;
        } // parent close handles node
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

    fn handle_attr_dict_nested_next(&mut self, _emitter: &Emitter<'_, TokenIndex>) {
        self.eat(IrTokenKind::Comma);
        self.push(State::AttrDictNested); // loop
    }

    fn handle_attr_array_items(&mut self, _emitter: &Emitter<'_, TokenIndex>) {
        // Check all three possible closers
        if self.eat(IrTokenKind::RBracket)
            || self.eat(IrTokenKind::RParen)
            || self.eat(IrTokenKind::RBrace)
        {
            return; // parent close handles node
        }
        if self.at_eof() {
            return;
        }
        self.push_then(State::AttrValue, State::AttrArrayItemNext);
    }

    fn handle_attr_array_item_next(&mut self, _emitter: &Emitter<'_, TokenIndex>) {
        self.eat(IrTokenKind::Comma);
        self.push(State::AttrArrayItems); // loop
    }

    fn handle_attr_value_close(&mut self, _emitter: &Emitter<'_, TokenIndex>) {
        self.close_and_add_child();
    }

    fn handle_meta_annot(&mut self, emitter: &Emitter<'_, TokenIndex>) {
        self.open_node(NodeKind::MetaAnnot);
        self.advance(); // !
        self.expect_keyword("meta", emitter);
        self.expect(IrTokenKind::LBrace, emitter);
        self.push(State::MetaEntries);
    }

    fn handle_meta_entries(&mut self, emitter: &Emitter<'_, TokenIndex>) {
        if self.eat(IrTokenKind::RBrace) {
            self.close_and_add_child();
            return;
        }
        if self.at_eof() {
            self.close_and_add_child();
            return;
        }

        self.open_node(NodeKind::MetaEntry);

        match self.peek() {
            IrTokenKind::StringLiteral => {
                self.open_node(NodeKind::Literal);
                self.advance();
                self.close_and_add_child();
            }
            IrTokenKind::At => {
                self.eat_global_ref(emitter);
            }
            IrTokenKind::Identifier => {
                self.eat_dotted_name(emitter);
            }
            _ => {
                self.mark_error();
                emitter
                    .error(
                        self.pos,
                        AnnotatedString::builder()
                            .plain("expected a meta key but found ")
                            .styled(format!("`{}`", self.peek_text()), diag::OP)
                            .build(),
                    )
                    .begin_annotation()
                    .help(
                        None,
                        AnnotatedString::builder()
                            .plain("Meta keys can be a dotted identifier ")
                            .styled("`own.mut`", diag::EXAMPLE)
                            .plain(", a string ")
                            .styled("`\"my-key\"`", diag::EXAMPLE)
                            .plain(", or a global ref ")
                            .styled("`@name`", diag::EXAMPLE)
                            .build(),
                    )
                    .end_annotation()
                    .emit()
                    .ok();
                self.error_and_recover(State::RecoverToBlock);
                return;
            }
        }

        self.expect(IrTokenKind::Eq, emitter);
        self.push_then(State::AttrValue, State::MetaEntryFinish);
    }

    fn handle_meta_entry_finish(&mut self, _emitter: &Emitter<'_, TokenIndex>) {
        self.eat(IrTokenKind::Comma);
        self.close_and_add_child(); // MetaEntry
        self.push(State::MetaEntries);
    }

    fn handle_loc_annot(&mut self, emitter: &Emitter<'_, TokenIndex>) {
        self.open_node(NodeKind::LocAnnot);
        self.advance(); // #
        self.advance(); // loc
        self.expect(IrTokenKind::LParen, emitter);
        self.eat(IrTokenKind::Dollar);
        self.advance(); // file alias or string literal
        self.expect(IrTokenKind::Comma, emitter);
        self.advance(); // offset
        if self.eat(IrTokenKind::Comma) {
            self.advance();
        } // length
        self.expect(IrTokenKind::RParen, emitter);
        self.close_and_add_child();
    }
}

impl<'buf> Parser<'buf> {
    /// Two-level op lookup — local shadows global.
    ///
    ///   1. local_registry  — per-file/scope extensions, dialect declarations
    ///   2. global_registry — built-in dialects, registered at program start
    ///   3. None            — parse_generic_op handles the fallback
    fn lookup_op(&self, op_name: &str) -> Option<ArcDialect> {
        self.local_registry
            .lookup(op_name)
            .or_else(|| self.ctx.dialects.read().lookup(op_name))
    }

    fn lookup_alias_handler(&self) -> Option<ArcDialect> {
        self.local_registry
            .find_alias_handler(self)
            .or_else(|| self.ctx.dialects.read().find_alias_handler(self))
    }

    fn lookup_type_handler(&self) -> Option<ArcDialect> {
        self.local_registry
            .find_type_handler(self)
            .or_else(|| self.ctx.dialects.read().find_type_handler(self))
    }

    fn lookup_attr_handler(&self) -> Option<ArcDialect> {
        self.local_registry
            .find_attr_handler(self)
            .or_else(|| self.ctx.dialects.read().find_attr_handler(self))
    }

    fn lookup_module_item(&self, prefix: &str, suffix: &str) -> Option<ArcDialect> {
        self.local_registry
            .find_module_item(prefix, suffix)
            .or_else(|| self.ctx.dialects.read().find_module_item(prefix, suffix))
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
