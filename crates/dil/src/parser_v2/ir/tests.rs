use std::sync::Arc;

use dark_lang_common::{
    lexer::{source_manager::SourceManager, token_buffer::TokenIndex},
    value_store::{IdentifierId, SharedValueStores, StringLiteralId},
};

use crate::{
    lexer::lex::TokenizedBuffer,
    parser::{
        dialect::{DialectPayload, IrDialect, MatchRule, ParseContext},
        dialect_reg::{DialectId, DialectRegistry},
        op_flags::OpFlags,
    },
};

use super::{
    alias::AliasValue,
    attr::{AttrKey, AttrValue},
    context::Context,
    dialect::DialectDecl,
    dumper::{DumpItem, DumpOptions, Writer},
    func::{FuncFlags, FuncInfo, Visibility},
    ids::{AttrId, BlockId, OpId, RegionId, TypeId, ValueId},
    loc::{Loc, TokenSpan, TokenSpanIndex},
    module::Module,
    op::{Block, Op, OpDetail, Param, Region, RegionKind},
    operand::Operand,
    types::{Dim, Type, TypeSig},
    value::{Value, ValueDef},
};

fn module() -> Module {
    module_with_registry(DialectRegistry::new())
}

fn module_with_registry(registry: DialectRegistry) -> Module {
    let stores = Arc::new(SharedValueStores::new());
    let source = Arc::new(SourceManager::from_string("<ir-test>", String::new()));
    let buffer = TokenizedBuffer::new(stores, source);
    Module::new(buffer, registry)
}

fn empty_block(parent: RegionId) -> Block {
    Block {
        label: IdentifierId::INVALID,
        label_token: TokenSpanIndex::INVALID,
        args: Vec::new(),
        first: OpId::INVALID,
        last: OpId::INVALID,
        preds: Vec::new(),
        attrs: AttrId::INVALID,
        parent,
    }
}

#[test]
fn token_spans_report_their_bounds_and_validity() {
    let span = TokenSpan::new(TokenIndex::new(7), 3);
    assert_eq!(span.start_index(), TokenIndex::new(7));
    assert_eq!(span.end_index(), TokenIndex::new(10));
    assert_eq!(span.len(), 3);
    assert!(span.is_valid());
    assert!(!span.is_empty());

    assert_eq!(TokenSpan::default(), TokenSpan::INVALID);
    assert!(TokenSpan::INVALID.is_empty());
}

#[test]
fn attribute_defaults_and_context_interning_work() {
    assert_eq!(
        AttrValue::default(),
        AttrValue::Unit(TokenSpanIndex::INVALID)
    );

    let context = Context::new();
    let pending = context.intern_type(Type::Pending);
    let poison = context.intern_type(Type::Poison);
    assert!(context.is_pending(pending));
    assert!(context.is_poison(poison));
    assert_eq!(context.get_type(pending), Some(&Type::Pending));
    assert_eq!(context.intern_attr(Box::new([])), AttrId::INVALID);

    let key = AttrKey::Ident(IdentifierId::INVALID, TokenSpanIndex::INVALID);
    let attrs = context.intern_attr(
        vec![(key.clone(), AttrValue::Bool(true, TokenSpanIndex::INVALID))].into_boxed_slice(),
    );
    assert_eq!(
        context.get_attr_key(attrs, &key),
        Some(&AttrValue::Bool(true, TokenSpanIndex::INVALID))
    );

    let first = context.extension::<Vec<u8>>();
    let second = context.extension::<Vec<u8>>();
    assert!(Arc::ptr_eq(&first, &second));
}

#[test]
fn type_indirection_matches_runtime_representation() {
    let ty = TypeId::new(1);
    assert!(Type::Ptr(ty).is_indirection());
    assert!(
        Type::FuncType(TypeSig {
            inputs: vec![ty],
            outputs: vec![]
        })
        .is_indirection()
    );
    assert!(Type::Array(ty, Dim::Dynamic).is_indirection());
    assert!(Type::Tensor(ty, vec![Dim::Dynamic]).is_indirection());

    assert!(!Type::Array(ty, Dim::Fixed(4)).is_indirection());
    assert!(!Type::Tuple(vec![ty]).is_indirection());
    assert!(!Type::Tensor(ty, vec![Dim::Fixed(4)]).is_indirection());
}

#[test]
fn dialect_payloads_resolve_in_aliases_operands_and_declarations() {
    let mut alias = AliasValue::Dialect {
        kind: StringLiteralId::INVALID,
        dialect: DialectId::INVALID,
        token: TokenSpanIndex::INVALID,
        payload: DialectPayload::INVALID,
        resolved: false,
    };
    alias.resolve_dialect(41);
    assert!(matches!(
        alias,
        AliasValue::Dialect { payload, resolved: true, .. } if payload.bits() == 41
    ));

    let mut operand = Operand::Dialect {
        kind: StringLiteralId::INVALID,
        dialect: DialectId::INVALID,
        token: TokenSpanIndex::INVALID,
        payload: DialectPayload::INVALID,
        resolved: false,
    };
    operand.resolve_dialect(42);
    assert!(matches!(
        operand,
        Operand::Dialect { payload, resolved: true, .. } if payload.bits() == 42
    ));

    let mut declaration = DialectDecl::unresolved(
        StringLiteralId::INVALID,
        DialectId::INVALID,
        IdentifierId::INVALID,
        2,
        5,
    );
    assert!(!declaration.resolved);
    declaration.resolve(DialectPayload::from_bits(43));
    assert!(declaration.resolved);
    assert_eq!(declaration.payload.bits(), 43);
}

#[test]
fn operation_and_function_constructors_use_safe_defaults() {
    let op = Op::new(StringLiteralId::INVALID);
    assert_eq!(op.dialect, DialectId::INVALID);
    assert_eq!(op.parent, BlockId::INVALID);
    assert_eq!(op.detail, OpDetail::None);
    assert!(op.flags.is_empty());
    assert!(op.has_side_effects());

    let mut pure_op = Op::new(StringLiteralId::INVALID);
    pure_op.flags = OpFlags::PURE | OpFlags::COMMUTATIVE;
    assert!(!pure_op.has_side_effects());
    assert_eq!(pure_op.flags.to_string(), "pure | commutative");

    let function = FuncInfo::new_empty(IdentifierId::INVALID, AttrId::INVALID);
    assert_eq!(function.visibility, Visibility::Public);
    assert_eq!(function.flags, FuncFlags::empty());
    assert_eq!(function.body, RegionId::INVALID);
    assert_eq!(function.op, OpId::INVALID);
}

#[test]
fn region_and_value_variants_hold_their_structural_data() {
    assert_eq!(RegionKind::default(), RegionKind::SsaCfg);

    let param = Param {
        value: ValueId::INVALID,
        ty: TypeId::INVALID,
        name: IdentifierId::INVALID,
        attrs: AttrId::INVALID,
        name_token: TokenSpanIndex::INVALID,
        ty_token: TokenSpanIndex::INVALID,
    };
    assert_eq!(param.value, ValueId::INVALID);

    let value = Value {
        ty: TypeId::INVALID,
        def: ValueDef::BlockArg {
            block: BlockId::INVALID,
            index: 3,
        },
        name: IdentifierId::INVALID,
        name_token: TokenSpanIndex::INVALID,
        ty_token: TokenSpanIndex::INVALID,
    };
    assert!(matches!(value.def, ValueDef::BlockArg { index: 3, .. }));

    let loc = Loc::Callsite {
        callee: Box::new(Loc::Unknown),
        caller: Box::new(Loc::Name(StringLiteralId::INVALID)),
    };
    assert!(matches!(loc, Loc::Callsite { .. }));
}

#[test]
fn module_initializes_a_graph_root_and_interns_values() {
    let mut module = module();
    let block = module.module_block();
    let region = module.blocks[block].parent;

    assert_eq!(module.regions[region].kind, RegionKind::Graph);
    assert!(
        module.ops[module.root]
            .flags
            .contains(OpFlags::SYMBOL_TABLE | OpFlags::ISOLATED_FROM_ABOVE)
    );
    assert!(module.block_is_empty(block));
    assert_eq!(module.get_ident(module.intern_ident("name")), "name");
    assert_eq!(module.get_string(module.intern_string("text")), "text");
    assert_eq!(module.get_int(module.intern_int(17)), Some(17));

    let span = TokenSpan::new(TokenIndex::new(1), 2);
    let span_id = module.intern_token_span(span);
    assert_eq!(module.get_token_span(span_id), span);
}

#[test]
fn intrusive_operation_list_supports_every_insertion_position() {
    let mut module = module();
    let block = module.module_block();
    let a = module.add_op(Op::new(module.intern_string("a")));
    let b = module.add_op(Op::new(module.intern_string("b")));
    let c = module.add_op(Op::new(module.intern_string("c")));

    module.append_op(block, a);
    module.insert_op_after(a, c);
    module.insert_op_before(c, b);

    assert_eq!(module.block_ops(block).collect::<Vec<_>>(), vec![a, b, c]);
    assert_eq!(module.block_first(block), a);
    assert_eq!(module.block_last(block), c);
    assert_eq!(module.ops[b].prev, a);
    assert_eq!(module.ops[b].next, c);

    module.unlink_op(b);
    assert_eq!(module.block_ops(block).collect::<Vec<_>>(), vec![a, c]);
    assert_eq!(module.ops[b].parent, BlockId::INVALID);
}

#[test]
fn arena_helpers_and_function_lookup_round_trip_values() {
    let mut module = module();
    let op = module.add_op(Op::new(module.intern_string("func.def")));
    let func = module.add_func(FuncInfo::new_empty(IdentifierId::INVALID, AttrId::INVALID));
    module.op_mut(op).detail = OpDetail::Func(func);

    assert!(std::ptr::eq(module.op(op), &module.ops[op]));
    assert_eq!(
        module.op_func(op).map(|info| info.name),
        Some(IdentifierId::INVALID)
    );
    module.func_mut(func).visibility = Visibility::Private;
    assert_eq!(module.func(func).visibility, Visibility::Private);

    let value = module.add_value(Value {
        ty: TypeId::INVALID,
        def: ValueDef::Undefined,
        name: IdentifierId::INVALID,
        name_token: TokenSpanIndex::INVALID,
        ty_token: TokenSpanIndex::INVALID,
    });
    let renamed = module.intern_ident("renamed");
    module.value_mut(value).name = renamed;
    assert_eq!(module.value(value).name, renamed);
}

#[test]
fn recursive_removal_detaches_and_invalidates_the_whole_subtree() {
    let mut module = module();
    let module_block = module.module_block();
    let parent = module.add_op(Op::new(module.intern_string("parent")));
    module.append_op(module_block, parent);

    let child_region = module.add_region(Region {
        blocks: Vec::new(),
        kind: RegionKind::SsaCfg,
        parent,
        params: Vec::new(),
        ret: Vec::new(),
    });
    module.ops[parent].regions.push(child_region);
    let child_block = module.add_block(empty_block(child_region));
    module.regions[child_region].blocks.push(child_block);
    let child = module.add_op(Op::new(module.intern_string("child")));
    module.append_op(child_block, child);

    assert_eq!(module.body_ops(parent).collect::<Vec<_>>(), vec![child]);
    assert!(module.remove_op(parent).is_some());
    assert!(!module.ops.contains(parent));
    assert!(!module.ops.contains(child));
    assert!(!module.regions.contains(child_region));
    assert!(!module.blocks.contains(child_block));
    assert!(module.block_is_empty(module_block));
    assert!(module.remove_op(parent).is_none());
}

#[test]
fn blocks_and_regions_can_be_removed_directly() {
    let mut module = module();
    let parent = module.root;

    let region = module.add_region(Region {
        blocks: Vec::new(),
        kind: RegionKind::Graph,
        parent,
        params: Vec::new(),
        ret: Vec::new(),
    });
    module.ops[parent].regions.push(region);

    let first_block = module.add_block(empty_block(region));
    let second_block = module.add_block(empty_block(region));
    module.regions[region]
        .blocks
        .extend([first_block, second_block]);
    let op = module.add_op(Op::new(module.intern_string("inside")));
    module.append_op(first_block, op);

    assert!(module.remove_block(first_block).is_some());
    assert!(!module.blocks.contains(first_block));
    assert!(!module.ops.contains(op));
    assert_eq!(module.region(region).blocks, vec![second_block]);

    module.block_mut(second_block).attrs = AttrId::INVALID;
    assert_eq!(module.block(second_block).parent, region);
    module.region_mut(region).kind = RegionKind::Callable;
    assert_eq!(module.region(region).kind, RegionKind::Callable);

    assert!(module.remove_region(region).is_some());
    assert!(!module.regions.contains(region));
    assert!(!module.blocks.contains(second_block));
    assert!(!module.ops[parent].regions.contains(&region));
    assert!(module.remove_region(region).is_none());
}

#[test]
fn generic_dumper_writes_results_operands_attributes_and_types() {
    let context = Context::new();
    let mut module = module();
    let i32_type = context.intern_type(Type::Integer(32));
    let result_name = module.intern_ident("sum");
    let result = module.add_value(Value {
        ty: i32_type,
        def: ValueDef::Undefined,
        name: result_name,
        name_token: TokenSpanIndex::INVALID,
        ty_token: TokenSpanIndex::INVALID,
    });
    let attr_name = module.intern_ident("fast");
    let attrs = context.intern_attr(
        vec![(
            AttrKey::Ident(attr_name, TokenSpanIndex::INVALID),
            AttrValue::Unit(TokenSpanIndex::INVALID),
        )]
        .into_boxed_slice(),
    );
    let mut op = Op::new(module.intern_string("arith.add"));
    op.results.push(result);
    op.operands
        .extend([Operand::BoolLit(true), Operand::BoolLit(false)]);
    op.attrs = attrs;
    op.type_sig = Some(TypeSig {
        inputs: vec![i32_type, i32_type],
        outputs: vec![i32_type],
    });
    let op = module.add_op(op);
    module.append_op(module.module_block(), op);

    let text = module
        .display_with(
            &context,
            DumpOptions {
                show_result_types: true,
            },
        )
        .to_string();
    assert_eq!(
        text,
        "%sum : !i32 = arith.add true, false #{fast} : (!i32, !i32) -> (!i32)\n"
    );
}

#[derive(Debug)]
struct TestDumpDialect;

impl IrDialect for TestDumpDialect {
    fn name(&self) -> &'static str {
        "test"
    }

    fn match_rules(&self) -> &'static [MatchRule] {
        const RULES: &[MatchRule] = &[MatchRule::Prefix("test.")];
        RULES
    }

    fn dump(
        &self,
        writer: &mut Writer<'_>,
        _ctx: &Context,
        module: &Module,
        item: DumpItem<'_>,
    ) -> Option<std::fmt::Result> {
        match item {
            DumpItem::Operation(op) if module.get_string(op.op_name) == "test.custom" => {
                Some(writer.write_str("custom.syntax"))
            }
            _ => None,
        }
    }
}

#[test]
fn dialect_dumper_can_handle_an_item_or_use_the_generic_fallback() {
    let mut registry = DialectRegistry::new();
    registry.register(Arc::new(TestDumpDialect));
    let dialect = registry.lookup("test.custom", ParseContext::Op);
    let context = Context::new();
    let mut module = module_with_registry(registry);

    let mut custom = Op::new(module.intern_string("test.custom"));
    custom.dialect = dialect;
    let custom = module.add_op(custom);
    module.append_op(module.module_block(), custom);

    let mut fallback = Op::new(module.intern_string("test.generic"));
    fallback.dialect = dialect;
    fallback.operands.push(Operand::BoolLit(true));
    let fallback = module.add_op(fallback);
    module.append_op(module.module_block(), fallback);

    assert_eq!(module.dump(&context), "custom.syntax\ntest.generic true\n");
}
