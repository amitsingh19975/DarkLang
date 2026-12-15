//! The `gpu` dialect: a grid of blocks of threads, the model of a GPU kernel.
//!
//! ```text
//! gpu.launch blocks(%gx, %gy, %gz) threads(%bx, %by, %bz) buffers(%a[%bytes_a], %b[%bytes_b]) stream(%s) {      the body runs once for each thread of each block
//!   %t = gpu.thread_id {dim = "x"}                               a thread's place in its block:  x, y or z
//!   %b = gpu.block_id {dim = "y"}                                a block's place in the grid
//!   %n = gpu.block_dim {dim = "x"}                               the sizes of a block and of the grid
//!   %g = gpu.grid_dim {dim = "z"}
//!   %i = gpu.global_id {dim = "x"}                               block_id * block_dim + thread_id
//!   %s = gpu.shared %bytes                                       room the threads of the block share (a `ptr`, zeroed)
//!   %s = gpu.all_reduce %v {op = "add"} : f32                   the combination of the %v of every thread of the block
//!   %g = gpu.subgroup_reduce %v, %width {op = "add"} : f32     the same over the threads of a group of %width
//!   gpu.mma %a, %b, %c {m = 16, n = 16, k = 16}                  C += A·B on f32 tiles in memory, done by the threads of the block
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

/// `%r = gpu.subgroup_reduce %v, %width {op = "add"} : f32`: like `all_reduce` over the threads of a group of `%width` (a constant power of two): the
/// threads taken in groups by their number, each thread getting the combination of its group's values. The values are combined as a tree of pairs (the
/// thread `i` with `i xor 1`, then with `i xor 2`, …), so a float sum is the same on every thread and on every device that does it this way. Every thread
/// must reach it, as a barrier.
static SUBGROUP_REDUCE: OpSpec = OpSpec {
    name: "gpu.subgroup_reduce",
    operands: &[
        OperandSpec { name: "value", arity: Arity::One, constraint: Constraint::Sized, ty: TypeRule::Free },
        OperandSpec { name: "width", arity: Arity::One, constraint: Constraint::Index, ty: TypeRule::Index },
    ],
    results: &[ResultSpec { name: "out", ty: TypeRule::Same("value"), constraint: Constraint::Any }],
    format: "$value, $width attr-dict : type($value)",
    flags: OpFlags::empty(),
    hidden: &[],
    type_attrs: &[],
};

/// `gpu.mma %a, %b, %c {m = 16, n = 16, k = 16}`: the threads of the block together do `C += A·B` on row-major `f32` tiles in memory (`%a` is `m×k`, `%b` `k×n`,
/// `%c` `m×n`; a `ptr` to global or shared memory), each term fused (`fma`) in order of `k`, so the result is the same on every device. A barrier before
/// (the tiles are what the threads wrote) and after (the product is there for all): every thread must reach it. Today it is the threads' own loops, not the
/// matrix units of a chip.
static MMA: OpSpec = OpSpec {
    name: "gpu.mma",
    operands: &[
        OperandSpec { name: "a", arity: Arity::One, constraint: Constraint::Ptr, ty: TypeRule::Ptr },
        OperandSpec { name: "b", arity: Arity::One, constraint: Constraint::Ptr, ty: TypeRule::Ptr },
        OperandSpec { name: "c", arity: Arity::One, constraint: Constraint::Ptr, ty: TypeRule::Ptr },
        OperandSpec { name: "dims", arity: Arity::Variadic, constraint: Constraint::Index, ty: TypeRule::Index },
    ],
    results: &[],
    format: "$a, $b, $c attr-dict",
    flags: OpFlags::MAY_LOAD.union(OpFlags::MAY_STORE),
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

/// `%s = gpu.create_stream : i64`: a stream to put launches on (`gpu.launch … stream(%s)`). A launch finishes before it returns, so streams only name an order that is
/// already kept; a front end that wants overlap writes them, and a device that gives it will use them.
static CREATE_STREAM: OpSpec = OpSpec {
    name: "gpu.create_stream",
    operands: &[],
    results: &[ResultSpec { name: "out", ty: TypeRule::Free, constraint: Constraint::Any }],
    format: "attr-dict : type($out)",
    flags: OpFlags::empty(),
    hidden: &[],
    type_attrs: &[],
};

/// `gpu.destroy_stream %s : i64`
static DESTROY_STREAM: OpSpec = OpSpec {
    name: "gpu.destroy_stream",
    operands: &[OperandSpec { name: "stream", arity: Arity::One, constraint: Constraint::Any, ty: TypeRule::Free }],
    results: &[],
    format: "$stream attr-dict : type($stream)",
    flags: OpFlags::empty(),
    hidden: &[],
    type_attrs: &[],
};

/// `gpu.wait`: returns when every launch before it has finished. A launch finishes before it returns (an asynchronous one, `%t = gpu.launch … -> i64 { … }`,
/// is allowed to and does), so there is nothing to wait for: it is where a program says so, and what a front end that wants the overlap writes.
static WAIT: OpSpec = OpSpec {
    name: "gpu.wait",
    operands: &[],
    results: &[],
    format: "attr-dict",
    flags: OpFlags::empty(),
    hidden: &[],
    type_attrs: &[],
};

/// `gpu.wait_on %t, %u`: the same for the launches whose tokens are named.
static WAIT_ON: OpSpec = OpSpec {
    name: "gpu.wait_on",
    operands: &[OperandSpec { name: "tokens", arity: Arity::Variadic, constraint: Constraint::Any, ty: TypeRule::Free }],
    results: &[],
    format: "$tokens attr-dict",
    flags: OpFlags::empty(),
    hidden: &[],
    type_attrs: &[],
};

/// `%ready = gpu.is_ready %t`: non-blocking completion poll for an async launch token (`i1`).
static IS_READY: OpSpec = OpSpec {
    name: "gpu.is_ready",
    operands: &[OperandSpec { name: "token", arity: Arity::One, constraint: Constraint::Any, ty: TypeRule::Free }],
    results: &[ResultSpec { name: "out", ty: TypeRule::I1, constraint: Constraint::Any }],
    format: "$token attr-dict : type($token)",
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

/// `%n = gpu.device_count`: number of available GPU devices registered with the runtime.
static DEVICE_COUNT: OpSpec = OpSpec {
    name: "gpu.device_count",
    operands: &[],
    results: &[ResultSpec { name: "out", ty: TypeRule::Index, constraint: Constraint::Any }],
    format: "attr-dict",
    flags: OpFlags::PURE,
    hidden: &[],
    type_attrs: &[],
};

/// `%v = gpu.device_prop %idx {prop = "max_threads_per_block"} : i64`: query a numeric/boolean property of GPU device `%idx`.
static DEVICE_PROP: OpSpec = OpSpec {
    name: "gpu.device_prop",
    operands: &[OperandSpec { name: "device", arity: Arity::One, constraint: Constraint::Index, ty: TypeRule::Index }],
    results: &[ResultSpec { name: "out", ty: TypeRule::Free, constraint: Constraint::Any }],
    format: "$device attr-dict : type($out)",
    flags: OpFlags::PURE,
    hidden: &[],
    type_attrs: &[],
};

/// `%len = gpu.device_name %idx, %buf, %cap`: writes up to `%cap` UTF-8 bytes of device `%idx`'s name into `%buf` and returns the full byte length.
static DEVICE_NAME: OpSpec = OpSpec {
    name: "gpu.device_name",
    operands: &[
        OperandSpec { name: "device", arity: Arity::One, constraint: Constraint::Index, ty: TypeRule::Index },
        OperandSpec { name: "buf", arity: Arity::One, constraint: Constraint::Ptr, ty: TypeRule::Ptr },
        OperandSpec { name: "cap", arity: Arity::One, constraint: Constraint::Index, ty: TypeRule::Index },
    ],
    results: &[ResultSpec { name: "out", ty: TypeRule::Index, constraint: Constraint::Any }],
    format: "$device, $buf, $cap attr-dict",
    flags: OpFlags::MAY_STORE,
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
    [
        &THREAD_ID, &BLOCK_ID, &BLOCK_DIM, &GRID_DIM, &GLOBAL_ID, &SHARED, &ALL_REDUCE, &SUBGROUP_REDUCE, &MMA, &SHUFFLE,
        &ALLOC, &DEALLOC, &MEMCPY, &CREATE_STREAM, &DESTROY_STREAM, &WAIT, &WAIT_ON, &IS_READY, &BARRIER,
        &DEVICE_COUNT, &DEVICE_PROP, &DEVICE_NAME, &TERMINATOR,
    ]
        .into_iter()
        .find(|s| s.name == name)
}

crate::define_dialect_ops!(
    GpuOp,
    crate::parser::ir::dialect::op_id::DialectKind::Gpu,
    "gpu",
    {
        LAUNCH => "launch",
        THREAD_ID => "thread_id",
        BLOCK_ID => "block_id",
        BLOCK_DIM => "block_dim",
        GRID_DIM => "grid_dim",
        GLOBAL_ID => "global_id",
        SHARED => "shared",
        ALL_REDUCE => "all_reduce",
        SUBGROUP_REDUCE => "subgroup_reduce",
        MMA => "mma",
        SHUFFLE => "shuffle",
        ALLOC => "alloc",
        DEALLOC => "dealloc",
        MEMCPY => "memcpy",
        CREATE_STREAM => "create_stream",
        DESTROY_STREAM => "destroy_stream",
        WAIT => "wait",
        WAIT_ON => "wait_on",
        IS_READY => "is_ready",
        BARRIER => "barrier",
        DEVICE_COUNT => "device_count",
        DEVICE_PROP => "device_prop",
        DEVICE_NAME => "device_name",
        TERMINATOR => "terminator",
    }
);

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
    fn op_dialect_id(&self) -> u16 {
        GpuOp::DIALECT
    }

    fn op_names(&self) -> &'static [&'static str] {
        GpuOp::NAMES
    }

    fn lookup_op(&self, name: &str) -> crate::parser::ir::dialect::op_id::DialectOpId {
        GpuOp::from_name(name).unwrap_or(crate::parser::ir::dialect::op_id::DialectOpId::CUSTOM)
    }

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
            "gpu.subgroup_reduce",
            "gpu.mma",
            "gpu.shuffle",
            "gpu.alloc",
            "gpu.dealloc",
            "gpu.memcpy",
            "gpu.create_stream",
            "gpu.destroy_stream",
            "gpu.wait",
            "gpu.wait_on",
            "gpu.is_ready",
            "gpu.barrier",
            "gpu.device_count",
            "gpu.device_prop",
            "gpu.device_name",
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

    fn as_lsp(&self) -> Option<&dyn crate::parser::ir::dialect::lsp::DialectLsp> {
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

impl crate::parser::ir::dialect::lsp::DialectLsp for GpuDialect {
    fn hover_op(
        &self,
        lsp: &crate::parser::ir::dialect::lsp::LspContext<'_>,
        op: crate::parser::ir::ids::OpId,
        op_name: &str,
    ) -> Option<String> {
        let base = match op_name {
            "gpu.launch" => "Launches a GPU kernel grid of `blocks(gx, gy, gz)` × `threads(bx, by, bz)`.",
            "gpu.thread_id" => "Thread index within its block along `dim` (`x`, `y`, or `z`).",
            "gpu.block_id" => "Block index within the grid along `dim` (`x`, `y`, or `z`).",
            "gpu.block_dim" => "Number of threads per block along `dim` (`x`, `y`, or `z`).",
            "gpu.grid_dim" => "Number of blocks in the grid along `dim` (`x`, `y`, or `z`).",
            "gpu.global_id" => "Global thread coordinate `block_id * block_dim + thread_id` along `dim`.",
            "gpu.shared" => "Allocates zeroed block-shared memory (`ptr`) visible to all threads in the block.",
            "gpu.all_reduce" => "Block-wide collective reduction (`add`, `mul`, `min`, `max`, `and`, `or`, `xor`); acts as a barrier.",
            "gpu.subgroup_reduce" => "Subgroup-wide tree reduction over `%width` threads (power of two).",
            "gpu.mma" => "Block-cooperative matrix multiply-accumulate `C += A * B` on `f32` tiles (`m`, `n`, `k`).",
            "gpu.shuffle" => "Exchanges a value with another thread in a subgroup (`idx`, `up`, `down`, `xor`).",
            "gpu.alloc" => "Allocates device memory buffer of `%bytes`.",
            "gpu.dealloc" => "Frees a device memory buffer allocated by `gpu.alloc`.",
            "gpu.memcpy" => "Copies `%bytes` from `%src` to `%dst` (host/device).",
            "gpu.create_stream" => "Creates an asynchronous GPU execution stream.",
            "gpu.destroy_stream" => "Destroys a GPU execution stream.",
            "gpu.wait" => "Synchronizes the host until pending GPU launches complete.",
            "gpu.wait_on" => "Synchronizes on a specific GPU stream.",
            "gpu.barrier" => "Block-level thread synchronization barrier.",
            "gpu.terminator" => "Terminates a `gpu.launch` kernel body.",
            _ => return None,
        };
        let mut out = base.to_owned();
        if let Some(dim) = lsp.op_attr_str(op, "dim") {
            out.push_str(&format!("\n\nDimension: `{dim}`"));
        }
        if let Some(red) = lsp.op_attr_str(op, "op") {
            out.push_str(&format!("\n\nReduction op: `{red}`"));
        }
        if let Some(mode) = lsp.op_attr_str(op, "mode") {
            out.push_str(&format!("\n\nShuffle mode: `{mode}`"));
        }
        Some(out)
    }

    fn completions(
        &self,
        _lsp: &crate::parser::ir::dialect::lsp::LspContext<'_>,
        _offset: usize,
        line_prefix: &str,
        token: &str,
        out: &mut Vec<crate::parser::ir::dialect::lsp::LspCompletionItem>,
    ) {
        use crate::parser::ir::dialect::lsp::{LspCompletionKind, push_matching_snippets};
        if line_prefix.contains("gpu.launch") && !line_prefix.contains('{') {
            push_matching_snippets(
                &[
                    ("blocks", "blocks(%${1:gx}, %${2:gy}, %${3:gz})", "grid dimensions in blocks"),
                    ("threads", "threads(%${1:bx}, %${2:by}, %${3:bz})", "block dimensions in threads"),
                    ("buffers", "buffers(%${1:buf}[%${2:bytes}])", "device buffer bindings"),
                    ("stream", "stream(%${1:s})", "asynchronous execution stream"),
                ],
                LspCompletionKind::Keyword,
                token,
                out,
            );
        } else if let Some(brace) = line_prefix.rfind('{') {
            let before = line_prefix[..line_prefix.len() - token.len()].trim_end();
            if !line_prefix[brace + 1..].contains('}') && !before.ends_with('=') {
                if line_prefix.contains("gpu.thread_id")
                    || line_prefix.contains("gpu.block_id")
                    || line_prefix.contains("gpu.block_dim")
                    || line_prefix.contains("gpu.grid_dim")
                    || line_prefix.contains("gpu.global_id")
                {
                    push_matching_snippets(
                        &[("dim", "dim = \"${1|x,y,z|}\"", "grid/block dimension axis")],
                        LspCompletionKind::Attribute,
                        token,
                        out,
                    );
                } else if line_prefix.contains("gpu.all_reduce")
                    || line_prefix.contains("gpu.subgroup_reduce")
                {
                    push_matching_snippets(
                        &[("op", "op = \"${1|add,mul,min,max,and,or,xor|}\"", "reduction combiner")],
                        LspCompletionKind::Attribute,
                        token,
                        out,
                    );
                } else if line_prefix.contains("gpu.shuffle") {
                    push_matching_snippets(
                        &[("mode", "mode = \"${1|xor,idx,up,down|}\"", "shuffle lane mode")],
                        LspCompletionKind::Attribute,
                        token,
                        out,
                    );
                } else if line_prefix.contains("gpu.mma") {
                    push_matching_snippets(
                        &[
                            ("m", "m = ${1:16}", "tile M dimension"),
                            ("n", "n = ${1:16}", "tile N dimension"),
                            ("k", "k = ${1:16}", "tile K dimension"),
                        ],
                        LspCompletionKind::Attribute,
                        token,
                        out,
                    );
                }
            }
        } else if line_prefix.contains("gpu.all_reduce") || line_prefix.contains("gpu.subgroup_reduce") {
            push_matching_snippets(
                &[
                    ("{op = \"add\"}", "{op = \"${1|add,mul,min,max,and,or,xor|}\"}", "reduction combiner"),
                ],
                LspCompletionKind::Attribute,
                token,
                out,
            );
        } else if line_prefix.contains("gpu.shuffle") {
            push_matching_snippets(
                &[
                    ("{mode = \"xor\"}", "{mode = \"${1|xor,idx,up,down|}\"}", "shuffle lane mode"),
                ],
                LspCompletionKind::Attribute,
                token,
                out,
            );
        }
    }

    fn signature_help(
        &self,
        _lsp: &crate::parser::ir::dialect::lsp::LspContext<'_>,
        _offset: usize,
        line_prefix: &str,
    ) -> Option<crate::parser::ir::dialect::lsp::LspSignature> {
        use crate::parser::ir::dialect::lsp::{LspSignature, line_op_and_rest};
        let (op, rest) = line_op_and_rest(line_prefix)?;
        if rest.is_empty() || op != "gpu.launch" {
            return None;
        }
        Some(LspSignature {
            label: "gpu.launch blocks(%gx, %gy, %gz) threads(%bx, %by, %bz) [buffers(...)] [stream(%s)] { ... }"
                .to_owned(),
            documentation: Some("Launches a GPU kernel body across blocks and threads.".to_owned()),
            parameters: vec![
                "blocks(%gx, %gy, %gz)".to_owned(),
                "threads(%bx, %by, %bz)".to_owned(),
                "buffers(...)".to_owned(),
                "stream(%s)".to_owned(),
            ],
            active_parameter: Some(0),
        })
    }
}
