//! The IR data structures built by hand (there is no converter yet), checked through the dumper.

use std::sync::Arc;

use smallvec::smallvec;

use super::*;
use crate::parser::ir::{
    attr::AttrValue,
    dialect::reg::DialectRegistry,
    dumper::Writer,
    flags::OpFlags,
    ids::{AttrId, BlockId, OpId, ValueId},
    loc::TokenSpanIndex,
    module::Module,
    op::{Block, Op, Region, RegionKind, Successor, Use},
    types::Type,
    value::{Value, ValueDef},
};
use dark_lang_features::triple::TargetTriple;

struct Fixture {
    ctx: Context,
    module: Module,
}

impl Fixture {
    fn new() -> Self {
        let p = parse("");
        Self {
            ctx: Context::new(),
            module: Module::new(
                Arc::new(p.buf),
                Arc::new(DialectRegistry::new()),
                TargetTriple::default(),
            ),
        }
    }

    fn ty(&self, t: Type) -> crate::parser::ir::ids::TypeId {
        self.ctx.intern_type(t)
    }

    fn value(&mut self, name: &str, ty: crate::parser::ir::ids::TypeId, def: ValueDef) -> ValueId {
        let name = self.module.intern_ident(name);
        self.module.add_value(Value {
            ty,
            ty_span: TokenSpanIndex::INVALID,
            def,
            name,
            name_span: TokenSpanIndex::INVALID,
            loc: crate::parser::ir::loc::LocId::INVALID,
        })
    }

    fn block(&mut self, label: &str, region: crate::parser::ir::ids::RegionId) -> BlockId {
        let label = self.module.intern_ident(label);
        let id = self.module.add_block(Block {
            label,
            label_span: TokenSpanIndex::INVALID,
            args: smallvec![],
            head: OpId::INVALID,
            tail: OpId::INVALID,
            preds: vec![],
            attrs: AttrId::INVALID,
            parent: region,
        });
        self.module.region_mut(region).blocks.push(id);
        id
    }

    fn op(&mut self, name: &str, operands: &[ValueId], results: &[ValueId]) -> Op {
        let mut op = Op::new(self.module.intern_string(name));
        op.operands = operands
            .iter()
            .map(|&value| Use {
                value,
                span: TokenSpanIndex::INVALID,
            })
            .collect();
        op.results = results
            .iter()
            .map(|&v| (v, TokenSpanIndex::INVALID))
            .collect();
        op
    }

    fn dump(&self) -> String {
        let mut out = String::new();
        Writer::new(&mut out)
            .write_module(&self.ctx, &self.module)
            .unwrap();
        out
    }
}

#[test]
fn generic_form_takes_types_from_values() {
    let mut f = Fixture::new();
    let i32_ = f.ty(Type::Integer(32));
    let a = f.value("a", i32_, ValueDef::Undefined);
    let r = f.value("r", i32_, ValueDef::Undefined);

    let block = f.module.module_block();
    let op = f.op("arith.addi", &[a, a], &[r]);
    let id = f.module.add_op(op);
    f.module.append_op(block, id);

    let text = f.dump();
    assert!(
        text.contains("%r = \"arith.addi\"(%a, %a) : (i32, i32) -> (i32)"),
        "{text}"
    );
}

#[test]
fn no_operands_no_results() {
    let mut f = Fixture::new();
    let block = f.module.module_block();
    let op = f.op("test.noop", &[], &[]);
    let id = f.module.add_op(op);
    f.module.append_op(block, id);
    assert!(
        f.dump().contains("\"test.noop\"() : () -> ()"),
        "{}",
        f.dump()
    );
}

#[test]
fn successors_regions_and_attrs() {
    let mut f = Fixture::new();
    let i64_ = f.ty(Type::Integer(64));
    let x = f.value("x", i64_, ValueDef::Undefined);

    // an op with one region holding two blocks, the first branching to the second
    let region = f.module.add_region(Region {
        blocks: smallvec![],
        kind: RegionKind::SsaCfg,
        parent: OpId::INVALID,
        params: vec![],
        ret_span: crate::parser::ir::loc::TokenSpanIndex::INVALID,
    });
    let entry = f.block("bb0", region);
    let next = f.block("bb1", region);

    let mut br = f.op("test.br", &[], &[]);
    br.successors.push(Successor {
        block: next,
        args: vec![Use {
            value: x,
            span: TokenSpanIndex::INVALID,
        }],
        span: TokenSpanIndex::INVALID,
    });
    br.flags |= OpFlags::TERMINATOR | OpFlags::BRANCH;
    let br = f.module.add_op(br);
    f.module.append_op(entry, br);

    let key = f.module.intern_string("note");
    let one = f.module.intern_int(1.into());
    let value = f
        .ctx
        .intern_attr(AttrValue::Int(one, TokenSpanIndex::INVALID));
    let attrs = f
        .ctx
        .intern_attr(AttrValue::Dict(vec![(key, value)], TokenSpanIndex::INVALID));

    let mut holder = f.op("test.holder", &[x], &[]);
    holder.regions.push(region);
    holder.attrs = attrs;
    let holder = f.module.add_op(holder);
    f.module.append_op(f.module.module_block(), holder);

    let text = f.dump();
    assert!(text.contains("\"test.holder\"(%x) ({"), "{text}");
    assert!(text.contains("\"test.br\"()[^bb1(%x)]"), "{text}");
    assert!(text.contains("^bb1:"), "{text}");
    assert!(text.contains("{note = 1}"), "{text}");
    assert!(text.contains(": (i64) -> ()"), "{text}");
}

#[test]
fn symbol_and_payload_defaults() {
    let f = Fixture::new();
    let op = Op::new(f.module.intern_string("x.y"));
    assert!(!op.defines_symbol());
    assert!(!op.payload.is_valid());
    assert!(op.successors.is_empty());
}

#[test]
fn function_link_round_trips_through_the_payload() {
    use crate::parser::ir::{flags::OpFlags, func::FuncInfo};
    let mut f = Fixture::new();
    let name = f.module.intern_ident("f");
    let func = f
        .module
        .add_func(FuncInfo::new_empty(name, AttrId::INVALID));
    let mut op = f.op("func.func", &[], &[]);
    op.flags |= OpFlags::SYMBOL;
    let op = f.module.add_op(op);
    assert!(f.module.op_func(op).is_none());
    f.module.set_op_func(op, func);
    assert_eq!(f.module.op_func(op).map(|i| i.name), Some(name));
}

#[test]
fn asm_operand_lists_live_beside_the_ops() {
    use crate::parser::ir::operands::AsmOperand;
    let mut f = Fixture::new();
    let reg = f.module.intern_ident("x0");
    let id = f
        .module
        .add_asm_operands(vec![AsmOperand::Reg(reg, TokenSpanIndex::INVALID)]);
    assert_eq!(f.module.asm_operands(id).len(), 1);
    let _ = Arc::new(0);
}

#[test]
fn names_are_bare_only_when_the_parser_reads_them_bare() {
    use crate::parser::ir::dumper::is_bare_name;
    for ok in ["a", "bb0", "a.b.c", "x.1", "42", "_t"] {
        assert!(is_bare_name(ok), "{ok}");
    }
    for bad in ["", "a b", "1a", "a-b", "a.", ".a", "a..b", "x\"y"] {
        assert!(!is_bare_name(bad), "{bad}");
    }
}
