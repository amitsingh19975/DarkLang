//! The `dbg` dialect: ops that tell the debugging runtime what a program does, and nothing else. They change no value of the program.
//!
//! ```text
//! dbg.mem.track %p, %n : index       a block of %n bytes now lives at %p
//! %q = dbg.mem.untrack %p            the block at %p is about to be freed; %q is %p, or null when that makes no sense
//! ```
//!
//! The allocator does not keep account of its blocks: the program says so, with these ops, next to its allocations and frees (the
//! `track-allocations` pass puts them next to the calls of `malloc`, `calloc`, `aligned_alloc`, `realloc` and `free`). What is made of them is the
//! runtime's: the VM keeps a [`Tracker`](crate::vm::track::Tracker) (the report of what was never freed, of frees that make no sense, and the checks of
//! accesses), native code calls the same tracker. Anyone who wants the report for their own allocations emits the two ops, or runs the pass; a program
//! without them costs nothing, and a program whose ownership was verified needs none.
//!
//! The ops stand where they were written: the stack trace of a leak points at the allocation, as the op is made at the call it follows.

use crate::parser::{
    convert::dialect::{ConvertResult, IrConverter, OpConv},
    cst::{
        dialect::{CstParserResult, IrCstParser},
        parser::Parser,
    },
    declarative::{Arity, Constraint, Declarative, OpSpec, OperandSpec, ResultSpec, TypeRule},
    ir::{
        dialect::{dialect::IrDialect, match_rule::MatchRule},
        flags::OpFlags,
    },
};

pub const TRACK: &str = "dbg.mem.track";
pub const UNTRACK: &str = "dbg.mem.untrack";

const PTR: OperandSpec = OperandSpec { name: "ptr", arity: Arity::One, constraint: Constraint::Ptr, ty: TypeRule::Ptr };

/// `dbg.mem.track %p, %n : index`
static TRACK_SPEC: OpSpec = OpSpec {
    name: TRACK,
    operands: &[PTR, OperandSpec { name: "size", arity: Arity::One, constraint: Constraint::IntLike, ty: TypeRule::Free }],
    results: &[],
    format: "$ptr, $size attr-dict : type($size)",
    // it reads and writes the runtime's records: nothing moves across it, nothing deletes it
    flags: OpFlags::MAY_LOAD.union(OpFlags::MAY_STORE),
    hidden: &[],
    type_attrs: &[],
};

/// `%q = dbg.mem.untrack %p`: `%p` when the runtime knows the block, null when freeing it would make no sense (it was freed already, or is nobody's):
/// the free is then done on `%q`, and frees nothing.
static UNTRACK_SPEC: OpSpec = OpSpec {
    name: UNTRACK,
    operands: &[PTR],
    results: &[ResultSpec { name: "out", ty: TypeRule::Ptr, constraint: Constraint::Any }],
    format: "$ptr attr-dict",
    flags: OpFlags::MAY_LOAD.union(OpFlags::MAY_STORE),
    hidden: &[],
    type_attrs: &[],
};

fn find(name: &str) -> Option<&'static OpSpec> {
    match name {
        TRACK => Some(&TRACK_SPEC),
        UNTRACK => Some(&UNTRACK_SPEC),
        _ => None,
    }
}

#[derive(Debug, Default)]
pub struct DbgDialect;

impl Declarative for DbgDialect {
    fn spec(&self, name: &str) -> Option<&'static OpSpec> {
        find(name)
    }
}

impl IrCstParser for DbgDialect {
    fn parse_op(&self, p: &mut Parser, name: &str) -> CstParserResult {
        match find(name) {
            Some(spec) => crate::parser::declarative::parse(p, spec),
            None => CstParserResult::Skip,
        }
    }
}

impl IrConverter for DbgDialect {
    fn convert_op(&self, cx: &mut OpConv<'_, '_>, name: &str) -> ConvertResult {
        match find(name) {
            Some(spec) => {
                crate::parser::declarative::convert(cx, spec);
                ConvertResult::Success
            }
            None => ConvertResult::Skip,
        }
    }
}

impl IrDialect for DbgDialect {
    /// The VM does not do these itself (it needs its call stack for the site): see `vm::Flow::Debug`.
    fn vm_exec(&self, frame: &mut crate::vm::VmFrame<'_>, op: crate::parser::ir::ids::OpId) -> Result<Option<crate::vm::Flow>, String> {
        use crate::vm::{DebugOp, Flow};
        let address = |frame: &crate::vm::VmFrame<'_>, i: usize| -> Result<usize, String> { Ok(frame.operand(op, i)?.int()? as u64 as usize) };
        Ok(Some(Flow::Debug(match frame.op_name() {
            TRACK => DebugOp::Track { address: address(frame, 0)?, size: address(frame, 1)? },
            UNTRACK => {
                // the answer is given now; the record is made by the interpreter, which has the stack of the site
                let at = address(frame, 0)?;
                frame.set(op, 0, crate::vm::Value::Int(frame.vm.heap().would_untrack(at) as i64))?;
                DebugOp::Untrack { address: at, dst: usize::MAX }
            }
            _ => return Ok(None),
        })))
    }

    /// For the JIT: a call of the runtime function the tracker is reached by (`__dbg_mem_track(ptr, i64)`, `__dbg_mem_untrack(ptr)`).
    fn mlir_convert(
        &self,
        ctx: &crate::parser::ir::context::Context,
        module: &crate::parser::ir::module::Module,
        op: crate::parser::ir::ids::OpId,
        emit: &mut crate::parser::ir::mlir::MlirEmit,
    ) -> Result<bool, String> {
        use crate::parser::ir::{
            mlir::{MlirAttr, operands_of},
            types::Type,
        };
        let operands = operands_of(module, op);
        let name = match module.get_string(module.op(op).name) {
            TRACK => {
                let wide = ctx.intern_type(Type::Integer(64));
                // the size is an `index` or an integer of some width; the runtime takes an `i64`
                let size_ty = module.value(module.op(op).operands[1].value).ty;
                let size = match ctx.get_type(size_ty.base()) {
                    Some(Type::Index) => emit.op("arith.index_cast", &operands[1..2], &[wide], vec![])[0],
                    Some(Type::Integer(64)) => operands[1],
                    Some(Type::Integer(bits)) if *bits < 64 => emit.op("arith.extui", &operands[1..2], &[wide], vec![])[0],
                    _ => return Err("dbg.mem.track: the size is an index or an integer of at most 64 bits".into()),
                };
                emit.helpers.push("__dbg_mem_track".to_owned());
                emit.op("func.call", &[operands[0], size], &[], vec![("callee", MlirAttr::Symbol("__dbg_mem_track".to_owned()))]);
                return Ok(true);
            }
            UNTRACK => "__dbg_mem_untrack",
            _ => return Ok(false),
        };
        emit.helpers.push(name.to_owned());
        let ptr = crate::parser::ir::mlir::result_type(module, op, 0).ok_or("dbg.mem.untrack has no result")?;
        let made = emit.op("func.call", &operands[..1], &[ptr], vec![("callee", MlirAttr::Symbol(name.to_owned()))]);
        emit.replace_with(&made);
        Ok(true)
    }

    fn name(&self) -> &'static str {
        "dbg"
    }

    fn match_rules(&self) -> &'static [MatchRule] {
        &[MatchRule::Prefix("dbg.")]
    }

    fn valid_ops(&self) -> &'static [&'static str] {
        &[TRACK, UNTRACK]
    }

    /// There is nothing to lower them to: the VM and the JIT take them as they are.
    fn backend_ops(&self) -> &'static [&'static str] {
        &[TRACK, UNTRACK]
    }

    fn op_flags(&self, name: &str) -> OpFlags {
        find(name).map_or(OpFlags::empty(), |spec| spec.flags)
    }

    fn op_spec(&self, name: &str) -> Option<&'static OpSpec> {
        find(name)
    }

    fn as_cst_parser(&self) -> Option<&dyn IrCstParser> {
        Some(self)
    }

    fn as_converter(&self) -> Option<&dyn IrConverter> {
        Some(self)
    }

    fn dump(
        &self,
        writer: &mut crate::parser::ir::dumper::Writer<'_>,
        ctx: &crate::parser::ir::context::Context,
        module: &crate::parser::ir::module::Module,
        item: crate::parser::ir::dumper::DumpItem<'_>,
    ) -> Option<std::fmt::Result> {
        crate::parser::declarative::dump_item(writer, ctx, module, item, find)
    }
}
