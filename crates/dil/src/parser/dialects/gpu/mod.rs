//! The `gpu` dialect: a grid of blocks of threads, the model of a GPU kernel.
//!
//! ```text
//! gpu.launch blocks(%gx, %gy, %gz) threads(%bx, %by, %bz) buffers(%a[%bytes_a], %b[%bytes_b]) {      the body runs once for each thread of each block
//!   %t = gpu.thread_id {dim = "x"}                               a thread's place in its block:  x, y or z
//!   %b = gpu.block_id {dim = "y"}                                a block's place in the grid
//!   %n = gpu.block_dim {dim = "x"}                               the sizes of a block and of the grid
//!   %g = gpu.grid_dim {dim = "z"}
//!   %i = gpu.global_id {dim = "x"}                               block_id * block_dim + thread_id
//!   %s = gpu.shared %bytes                                       room the threads of the block share (a `ptr`, zeroed)
//!   %s = gpu.all_reduce %v {op = "add"} : f32                   the combination of the %v of every thread of the block
//!   %o = gpu.shuffle %v, %offset, %width {mode = "xor"} : f32   the %v of another thread (idx, up, down, xor)
//!   %p = gpu.alloc %bytes   gpu.dealloc %p   gpu.memcpy %dst, %src, %bytes   gpu.wait     (outside a launch: memory for `buffers`, and the end of the launches)
//!   gpu.barrier                                                  every thread of the block reaches it before any goes on
//! }
//! ```
//!
//! `buffers` is optional: the `ptr`s the kernel reads and writes with their sizes in bytes, which a device with memory of its own copies to
//! itself and back (the CPU uses them as they are). Sizes and ids are `index`. Blocks run in no particular order and share nothing but memory; the threads of
//! a block run together, so a barrier can wait for all of them. The body ends in `gpu.terminator`
//! (conversion adds it).
//!
//! Where it runs: on a GPU when the VM has a device that can run the kernel, on the CPU otherwise (`vm::gpu`).

use crate::parser::{
    convert::dialect::{ConvertResult, IrConverter, OpConv},
    cst::dialect::{CstParserResult, IrCstParser},
    cst::parser::Parser,
    declarative::{Arity, Constraint, Declarative, OpSpec, OperandSpec, ResultSpec, TypeRule},
    ir::{
        dialect::{dialect::IrDialect, match_rule::MatchRule},
        flags::OpFlags,
    },
};

mod launch;
mod verify;
mod vm;

macro_rules! id_op {
    ($($ident:ident, $name:literal;)*) => {$(
        static $ident: OpSpec = OpSpec {
            name: $name,
            operands: &[],
            results: &[ResultSpec { name: "out", ty: TypeRule::Index, constraint: Constraint::Any }],
            format: "attr-dict",
            flags: OpFlags::PURE,
            hidden: &[],
            type_attrs: &[],
        };
    )*};
}

id_op! {
    THREAD_ID, "gpu.thread_id";
    BLOCK_ID, "gpu.block_id";
    BLOCK_DIM, "gpu.block_dim";
    GRID_DIM, "gpu.grid_dim";
    GLOBAL_ID, "gpu.global_id";
}

/// `%p = gpu.shared %bytes`: room shared by the threads of a block (zeroed, the same address for each of them), gone when the block ends.
static SHARED: OpSpec = OpSpec {
    name: "gpu.shared",
    operands: &[OperandSpec { name: "bytes", arity: Arity::One, constraint: Constraint::Index, ty: TypeRule::Index }],
    results: &[ResultSpec { name: "out", ty: TypeRule::Ptr, constraint: Constraint::Any }],
    format: "$bytes attr-dict",
    flags: OpFlags::empty(),
    hidden: &[],
    type_attrs: &[],
};

/// `%r = gpu.all_reduce %v {op = "add"} : f32`: every thread of the block gets the combination of the `%v` of all of them (`add`, `mul`, `min`, `max`,
/// `and`, `or`, `xor`), combined in the order of the threads. Every thread must reach it, as a barrier.
static ALL_REDUCE: OpSpec = OpSpec {
    name: "gpu.all_reduce",
    operands: &[OperandSpec { name: "value", arity: Arity::One, constraint: Constraint::Sized, ty: TypeRule::Free }],
    results: &[ResultSpec { name: "out", ty: TypeRule::Same("value"), constraint: Constraint::Any }],
    format: "$value attr-dict : type($value)",
    flags: OpFlags::empty(),
    hidden: &[],
    type_attrs: &[],
};

/// `%r = gpu.shuffle %v, %offset, %width {mode = "xor"} : f32`: the `%v` of another thread of the block, the threads taken in groups of `%width` by their
/// number (`idx`: the thread `offset` in the group, `up`/`down`: that far below/above, `xor`: the thread whose number differs by `offset`'s bits). A
/// thread whose source is outside its group gets its own value. Every thread must reach it, as a barrier. (The CPU runs it; no GPU form yet.)
static SHUFFLE: OpSpec = OpSpec {
    name: "gpu.shuffle",
    operands: &[
        OperandSpec { name: "value", arity: Arity::One, constraint: Constraint::Sized, ty: TypeRule::Free },
        OperandSpec { name: "offset", arity: Arity::One, constraint: Constraint::Index, ty: TypeRule::Index },
        OperandSpec { name: "width", arity: Arity::One, constraint: Constraint::Index, ty: TypeRule::Index },
    ],
    results: &[ResultSpec { name: "out", ty: TypeRule::Same("value"), constraint: Constraint::Any }],
    format: "$value, $offset, $width attr-dict : type($value)",
    flags: OpFlags::empty(),
    hidden: &[],
    type_attrs: &[],
};

/// `%p = gpu.alloc %bytes`: `%bytes` of zeroed memory a kernel can use (list it in `buffers`). The program frees it with `gpu.dealloc`. (Memory is the
/// host's: a device gets a copy of what a launch lists, so what a kernel left is there after the launch.)
static ALLOC: OpSpec = OpSpec {
    name: "gpu.alloc",
    operands: &[OperandSpec { name: "bytes", arity: Arity::One, constraint: Constraint::Index, ty: TypeRule::Index }],
    results: &[ResultSpec { name: "out", ty: TypeRule::Ptr, constraint: Constraint::Any }],
    format: "$bytes attr-dict",
    flags: OpFlags::empty(),
    hidden: &[],
    type_attrs: &[],
};

/// `gpu.dealloc %p`
static DEALLOC: OpSpec = OpSpec {
    name: "gpu.dealloc",
    operands: &[OperandSpec { name: "ptr", arity: Arity::One, constraint: Constraint::Ptr, ty: TypeRule::Ptr }],
    results: &[],
    format: "$ptr attr-dict",
    flags: OpFlags::empty(),
    hidden: &[],
    type_attrs: &[],
};

/// `gpu.memcpy %dst, %src, %bytes`: copies `%bytes` bytes; the ranges must not overlap.
static MEMCPY: OpSpec = OpSpec {
    name: "gpu.memcpy",
    operands: &[
        OperandSpec { name: "dst", arity: Arity::One, constraint: Constraint::Ptr, ty: TypeRule::Ptr },
        OperandSpec { name: "src", arity: Arity::One, constraint: Constraint::Ptr, ty: TypeRule::Ptr },
        OperandSpec { name: "bytes", arity: Arity::One, constraint: Constraint::Index, ty: TypeRule::Index },
    ],
    results: &[],
    format: "$dst, $src, $bytes attr-dict",
    flags: OpFlags::MAY_LOAD.union(OpFlags::MAY_STORE),
    hidden: &[],
    type_attrs: &[],
};

/// `gpu.wait`: returns when every launch before it has finished. A launch is synchronous, so it has nothing to wait for: it is where a program says so.
static WAIT: OpSpec = OpSpec {
    name: "gpu.wait",
    operands: &[],
    results: &[],
    format: "attr-dict",
    flags: OpFlags::empty(),
    hidden: &[],
    type_attrs: &[],
};

static BARRIER: OpSpec = OpSpec {
    name: "gpu.barrier",
    operands: &[],
    results: &[],
    format: "attr-dict",
    flags: OpFlags::empty(),
    hidden: &[],
    type_attrs: &[],
};

static TERMINATOR: OpSpec = OpSpec {
    name: "gpu.terminator",
    operands: &[],
    results: &[],
    format: "attr-dict",
    flags: OpFlags::TERMINATOR,
    hidden: &[],
    type_attrs: &[],
};

fn find(name: &str) -> Option<&'static OpSpec> {
    [&THREAD_ID, &BLOCK_ID, &BLOCK_DIM, &GRID_DIM, &GLOBAL_ID, &SHARED, &ALL_REDUCE, &SHUFFLE, &ALLOC, &DEALLOC, &MEMCPY, &WAIT, &BARRIER, &TERMINATOR]
        .into_iter()
        .find(|s| s.name == name)
}

#[derive(Debug, Default)]
pub struct GpuDialect;

impl Declarative for GpuDialect {
    fn spec(&self, name: &str) -> Option<&'static OpSpec> {
        find(name)
    }
}

impl IrCstParser for GpuDialect {
    fn parse_op(&self, p: &mut Parser, name: &str) -> CstParserResult {
        if name == "gpu.launch" {
            launch::parse(p);
            return CstParserResult::Success;
        }
        match find(name) {
            Some(spec) => crate::parser::declarative::parse(p, spec),
            None => CstParserResult::Skip,
        }
    }
}

impl IrConverter for GpuDialect {
    fn convert_op(&self, cx: &mut OpConv<'_, '_>, name: &str) -> ConvertResult {
        if name == "gpu.launch" {
            launch::convert(cx);
            return ConvertResult::Success;
        }
        match find(name) {
            Some(spec) => {
                crate::parser::declarative::convert(cx, spec);
                ConvertResult::Success
            }
            None => ConvertResult::Skip,
        }
    }
}

impl IrDialect for GpuDialect {
    fn vm_exec(
        &self,
        frame: &mut crate::vm::VmFrame<'_>,
        op: crate::parser::ir::ids::OpId,
    ) -> Result<Option<crate::vm::Flow>, String> {
        vm::exec(frame, op)
    }

    fn as_verifier(&self) -> Option<&dyn crate::parser::verify::DialectVerify> {
        Some(self)
    }

    fn name(&self) -> &'static str {
        "gpu"
    }

    fn match_rules(&self) -> &'static [MatchRule] {
        &[MatchRule::Prefix("gpu.")]
    }

    fn valid_ops(&self) -> &'static [&'static str] {
        &[
            "gpu.launch",
            "gpu.thread_id",
            "gpu.block_id",
            "gpu.block_dim",
            "gpu.grid_dim",
            "gpu.global_id",
            "gpu.shared",
            "gpu.all_reduce",
            "gpu.shuffle",
            "gpu.alloc",
            "gpu.dealloc",
            "gpu.memcpy",
            "gpu.wait",
            "gpu.barrier",
            "gpu.terminator",
        ]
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
        if let Some(done) = launch::dump(writer, ctx, module, &item) {
            return Some(done);
        }
        crate::parser::declarative::dump_item(writer, ctx, module, item, find)
    }
}
