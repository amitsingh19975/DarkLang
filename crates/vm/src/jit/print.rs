// =============================================================================
// MARK: HirPrinter
// =============================================================================

use std::fmt::{self, Display, Write};

use dark_lang_common::index::Index;

use crate::{
    ids::TypeId,
    jit::hir::{AtomicOp, BinOp, CastOp, CmpOp, FuncAttrs, MemOrder, NodeAux, OverflowOp, UnaryOp},
    ops::{MatAxis, MatOp, MatSign, StreamingFlags},
    types::TypeKind,
};

use super::{
    hir::{BlockId, HirFunc, HirId, HirModule, HirNode, HirOp},
    value::ConstVal,
};

pub struct HirPrinter<'f, 'm> {
    module: &'f HirModule<'m>,
}

impl Display for HirPrinter<'_, '_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.write_to(f)
    }
}

impl<'f, 'm> HirPrinter<'f, 'm> {
    pub fn new(module: &'m HirModule<'m>) -> Self {
        Self { module }
    }

    /// Write the entire function to any `fmt::Write` sink.
    pub fn write_to<W: Write>(&self, w: &mut W) -> fmt::Result {
        for f in self.module.funcs.iter() {
            self.write_func(w, f)?;
            writeln!(w)?;
        }

        Ok(())
    }

    fn write_func<W: Write>(&self, w: &mut W, f: &HirFunc) -> fmt::Result {
        // Function attributes
        if !f.attrs.is_empty() {
            write!(w, "@attr(")?;
            if f.attrs.contains(FuncAttrs::PURE) {
                write!(w, "pure, ")?;
            }
            if f.attrs.contains(FuncAttrs::READONLY) {
                write!(w, "readonly, ")?;
            }
            if f.attrs.contains(FuncAttrs::PURE_ALLOCATOR) {
                write!(w, "pure_allocator, ")?;
            }
            if f.attrs.contains(FuncAttrs::INLINE) {
                write!(w, "inline, ")?;
            }
            if f.attrs.contains(FuncAttrs::NO_INLINE) {
                write!(w, "noinline, ")?;
            }
            if f.attrs.contains(FuncAttrs::STREAMING) {
                write!(w, "streaming, ")?;
            }
            if f.attrs.contains(FuncAttrs::COROUTINE) {
                write!(w, "coroutine, ")?;
            }
            writeln!(w, ")")?;
        }

        // Function signature
        // Params may be empty if the bytecode translator hadn't set them yet.
        if let Some(name) = &f.name {
            write!(w, "define {} @{}(", RetTy(f, self.module), name)?;
        } else {
            debug_assert!(f.func_id.is_valid());
            write!(
                w,
                "define {} @fn{}(",
                RetTy(f, self.module),
                f.func_id.value()
            )?;
        }
        for (i, &p) in f.params.iter().enumerate() {
            if i > 0 {
                write!(w, ", ")?;
            }

            write!(w, "{} {}", Ty(f[p].ty, self.module), Val(p))?;
        }
        writeln!(w, ") {{")?;

        // Blocks in RPO
        for (bid, _) in f.blocks() {
            self.write_block(w, f, bid)?;
        }

        writeln!(w, "}}")
    }

    fn write_block<W: Write>(&self, w: &mut W, f: &HirFunc, bid: BlockId) -> fmt::Result {
        let block = f.block(bid);

        // Label
        match &block.label {
            Some(lbl) => writeln!(w, "\n{}:", lbl)?,
            None => writeln!(w, "\nbb{}:", bid.value())?,
        }

        // Predecessors comment (omit for entry)
        if !block.preds.is_empty() {
            write!(w, "  ; preds:")?;
            for p in &block.preds {
                let lbl = f.block(*p).label.as_deref().unwrap_or("");
                if lbl.is_empty() {
                    write!(w, " bb{}", p.value())?;
                } else {
                    write!(w, " %{lbl}")?;
                }
            }
            writeln!(w)?;
        }

        for &id in &block.insts {
            self.write_inst(w, f, id)?;
        }

        Ok(())
    }

    fn write_inst<W: Write>(&self, w: &mut W, f: &HirFunc, id: HirId) -> fmt::Result {
        let node = f.node(id);
        if matches!(node.op, HirOp::Param(_)) {
            return Ok(());
        }

        write!(w, "  ")?;

        // If the node produces a value, print the assignment LHS.
        if !node.op.is_void() && !node.op.is_terminator() {
            // Overflow / CAS / asm multi-output: print all output ids.
            match &node.aux {
                NodeAux::Pair { secondary } => {
                    write!(w, "{}, {} = ", Val(id), Val(*secondary))?;
                }
                NodeAux::AsmOutputs(ids) => {
                    for (i, &oid) in ids.iter().enumerate() {
                        if i > 0 {
                            write!(w, ", ")?;
                        }
                        write!(w, "{}", Val(oid))?;
                    }
                    write!(w, " = ")?;
                }
                _ => {
                    write!(w, "{} = ", Val(id))?;
                }
            }
        }

        self.write_op(w, f, id, node)?;
        writeln!(w)
    }

    fn write_op<W: Write>(
        &self,
        w: &mut W,
        f: &HirFunc,
        _id: HirId,
        node: &HirNode,
    ) -> fmt::Result {
        let inputs = &node.inputs;

        macro_rules! inp {
            ($i:expr) => {
                Val(inputs[$i])
            };
        }

        match &node.op {
            HirOp::Param(_) => Ok(()),
            // ── Constants ────────────────────────────────────────────────────
            HirOp::Const(v) => {
                write!(w, "{} {}", Ty(node.ty, self.module), ConstDisplay(v))
            }
            HirOp::FuncAddr(fid) => {
                write!(w, "ptr @fn{}", fid.value())
            }
            HirOp::ExternAddr(eid) => {
                write!(w, "ptr @extern({})", eid.value())
            }

            HirOp::StaticAddr(eid) => {
                write!(w, "ptr @static({})", eid.value())
            }

            HirOp::DataAddr(eid) => {
                write!(w, "ptr @data({})", eid.value())
            }

            // ── Phi ──────────────────────────────────────────────────────────
            HirOp::Phi => {
                write!(w, "phi {} ", Ty(node.ty, self.module))?;
                let preds = match &node.aux {
                    NodeAux::PhiPreds(p) => p.as_ref(),
                    _ => &[],
                };
                for (i, (&val, pred)) in inputs.iter().zip(preds.iter()).enumerate() {
                    if i > 0 {
                        write!(w, ", ")?;
                    }
                    let lbl = f.block(*pred).label.as_deref().unwrap_or("");
                    if lbl.is_empty() {
                        write!(w, "[ {}, %bb{} ]", Val(val), pred.value())?;
                    } else {
                        write!(w, "[ {}, %{lbl} ]", Val(val))?;
                    }
                }
                Ok(())
            }

            // ── Binary ───────────────────────────────────────────────────────
            HirOp::BinOp(op) => {
                write!(
                    w,
                    "{} {} {}, {}",
                    BinOpName(op),
                    Ty(node.ty, self.module),
                    inp!(0),
                    inp!(1)
                )
            }

            // ── Unary ────────────────────────────────────────────────────────
            HirOp::UnaryOp(op) => {
                write!(
                    w,
                    "{} {} {}",
                    UnaryOpName(op),
                    Ty(node.ty, self.module),
                    inp!(0)
                )
            }

            // ── Overflow ─────────────────────────────────────────────────────
            HirOp::OverflowOp(op) => {
                write!(
                    w,
                    "{} {} {}, {}",
                    OverflowOpName(op),
                    Ty(node.ty, self.module),
                    inp!(0),
                    inp!(1)
                )
            }
            HirOp::UAddCarry => {
                write!(
                    w,
                    "uadd.carry {} {}, {}, {}",
                    Ty(node.ty, self.module),
                    inp!(0),
                    inp!(1),
                    inp!(2)
                )
            }
            HirOp::USubBorrow => {
                write!(
                    w,
                    "usub.borrow {} {}, {}, {}",
                    Ty(node.ty, self.module),
                    inp!(0),
                    inp!(1),
                    inp!(2)
                )
            }

            // ── FMA ──────────────────────────────────────────────────────────
            HirOp::Fma => {
                write!(
                    w,
                    "fma {} {}, {}, {}",
                    Ty(node.ty, self.module),
                    inp!(0),
                    inp!(1),
                    inp!(2)
                )
            }

            // ── Cmp ──────────────────────────────────────────────────────────
            HirOp::Cmp(cc) => {
                write!(
                    w,
                    "icmp {} {} {}, {}",
                    CmpName(cc),
                    Ty(node.ty, self.module),
                    inp!(0),
                    inp!(1)
                )
            }

            // ── Cast ─────────────────────────────────────────────────────────
            HirOp::Cast(op) => {
                write!(
                    w,
                    "{} {} {} to {}",
                    CastOpName(op),
                    Ty(f[inputs[0]].ty, self.module),
                    inp!(0),
                    Ty(node.ty, self.module)
                )
            }
            HirOp::IsNull => {
                write!(w, "icmp eq ptr {}, null", inp!(0))
            }

            // ── Memory ───────────────────────────────────────────────────────
            HirOp::Alloc { hint } => {
                let kw = match hint {
                    super::hir::AllocHint::Unknown => "alloc",
                    super::hir::AllocHint::Stack => "alloca",
                    super::hir::AllocHint::Heap => "heap_alloc",
                    super::hir::AllocHint::HeapZeroed => "heap_alloc_zero",
                    super::hir::AllocHint::Realloc => "realloc",
                };
                write!(w, "{} size={}, align={}", kw, inp!(0), inp!(1))
            }
            HirOp::AllocStack { size, align } => {
                write!(w, "alloca i8, i64 {size}, align {align}")
            }
            HirOp::Free => {
                write!(w, "free ptr {}", inp!(0))
            }
            HirOp::Load => {
                write!(w, "load {}, ptr {}", Ty(node.ty, self.module), inp!(0))
            }
            HirOp::Store => {
                write!(
                    w,
                    "store {} {}, ptr {}",
                    Ty(f[inputs[1]].ty, self.module),
                    inp!(0),
                    inp!(1),
                )
            }
            HirOp::GetElemPtr => {
                write!(w, "getelementptr i8, ptr {}, i64 {}", inp!(0), inp!(1))
            }
            HirOp::MemCopy => {
                write!(
                    w,
                    "call void @dark.memcpy(ptr {}, ptr {}, i64 {})",
                    inp!(0),
                    inp!(1),
                    inp!(2)
                )
            }
            HirOp::MemMove => {
                write!(
                    w,
                    "call void @dark.memmove(ptr {}, ptr {}, i64 {})",
                    inp!(0),
                    inp!(1),
                    inp!(2)
                )
            }
            HirOp::MemSet => {
                write!(
                    w,
                    "call void @dark.memset(ptr {}, i8 {}, i64 {})",
                    inp!(0),
                    inp!(1),
                    inp!(2)
                )
            }
            HirOp::MemZero => {
                write!(
                    w,
                    "call void @dark.memset(ptr {}, i8 0, i64 {})",
                    inp!(0),
                    inp!(1)
                )
            }
            HirOp::BoundsCheck => {
                write!(
                    w,
                    "bounds_check ptr {}, size {}, off {}, access {}",
                    inp!(0),
                    inp!(1),
                    inp!(2),
                    inp!(3)
                )
            }

            // ── Atomics ──────────────────────────────────────────────────────
            HirOp::Atomic(aop) => write_atomic(self.module, w, aop, node.ty, inputs),
            HirOp::Fence(ord) => {
                write!(w, "fence {}", OrdName(ord))
            }

            // ── Calls ────────────────────────────────────────────────────────
            HirOp::Call { target, tail } => {
                if *tail {
                    write!(w, "tail ")?;
                }
                write!(w, "call {} ", Ty(node.ty, self.module))?;
                match target {
                    super::hir::CallTarget::Direct(fid) => {
                        let f = self.module.func_info(*fid);
                        if let Some(name) = &f.name {
                            write!(w, "@{}", name)?
                        } else {
                            write!(w, "@fn{}", fid.value())?
                        }
                    }
                    super::hir::CallTarget::Indirect(fp) => write!(w, "{}", Val(*fp))?,
                    super::hir::CallTarget::Ffi { sym, cc } => {
                        let id = self.module.module.externs.get(sym).raw;
                        let name = self.module.module.strings.get(&id);
                        write!(w, "@extern \"{}\"  ; cc={:?}", name, cc)?
                    }
                }
                write!(w, "(")?;
                let arg_start = match target {
                    super::hir::CallTarget::Indirect(_) => 1,
                    _ => 0,
                };
                for (i, &a) in inputs[arg_start..].iter().enumerate() {
                    if i > 0 {
                        write!(w, ", ")?;
                    }
                    write!(w, "{} {}", Ty(f[a].ty, self.module), Val(a))?;
                }
                write!(w, ")")
            }

            // ── Vector ───────────────────────────────────────────────────────
            HirOp::ExtractLane => {
                let lane = match node.aux {
                    NodeAux::LaneIndex(l) => l,
                    _ => 0,
                };
                write!(
                    w,
                    "extractelement {} {}, i32 {}",
                    Ty(f[inputs[0]].ty, self.module),
                    inp!(0),
                    lane
                )
            }
            HirOp::InsertLane => {
                let lane = match node.aux {
                    NodeAux::LaneIndex(l) => l,
                    _ => 0,
                };
                write!(
                    w,
                    "insertelement {} {}, {} {}, i32 {}",
                    Ty(node.ty, self.module),
                    inp!(0),
                    Ty(f[inputs[1]].ty, self.module),
                    inp!(1),
                    lane
                )
            }
            HirOp::Splat => {
                write!(
                    w,
                    "shufflevector {} {}, undef, zeroinitializer",
                    Ty(f[inputs[0]].ty, self.module),
                    inp!(0)
                )
            }
            HirOp::Shuffle => {
                write!(
                    w,
                    "shufflevector {} {}, {}",
                    Ty(f[inputs[0]].ty, self.module),
                    inp!(0),
                    inp!(1)
                )
            }
            HirOp::Select => {
                write!(
                    w,
                    "select i1 {}, {} {}, {} {}",
                    inp!(0),
                    Ty(node.ty, self.module),
                    inp!(1),
                    Ty(node.ty, self.module),
                    inp!(2)
                )
            }
            HirOp::ReduceAdd => write!(
                w,
                "call {} @dark.vector.reduce.add({} {})",
                Ty(node.ty, self.module),
                Ty(f[inputs[0]].ty, self.module),
                inp!(0)
            ),
            HirOp::ReduceMul => write!(
                w,
                "call {} @dark.vector.reduce.mul({} {})",
                Ty(node.ty, self.module),
                Ty(f[inputs[0]].ty, self.module),
                inp!(0)
            ),
            HirOp::ReduceAnd => write!(
                w,
                "call {} @dark.vector.reduce.and({} {})",
                Ty(node.ty, self.module),
                Ty(f[inputs[0]].ty, self.module),
                inp!(0)
            ),
            HirOp::ReduceOr => write!(
                w,
                "call {} @dark.vector.reduce.or({} {})",
                Ty(node.ty, self.module),
                Ty(f[inputs[0]].ty, self.module),
                inp!(0)
            ),
            HirOp::ReduceXor => write!(
                w,
                "call {} @dark.vector.reduce.xor({} {})",
                Ty(node.ty, self.module),
                Ty(f[inputs[0]].ty, self.module),
                inp!(0)
            ),
            HirOp::ReduceMin => write!(
                w,
                "call {} @dark.vector.reduce.smin({} {})",
                Ty(node.ty, self.module),
                Ty(f[inputs[0]].ty, self.module),
                inp!(0)
            ),
            HirOp::ReduceMax => write!(
                w,
                "call {} @dark.vector.reduce.smax({} {})",
                Ty(node.ty, self.module),
                Ty(f[inputs[0]].ty, self.module),
                inp!(0)
            ),
            HirOp::AllTrue => write!(
                w,
                "call i1 @dark.vector.reduce.and({} {})",
                Ty(f[inputs[0]].ty, self.module),
                inp!(0)
            ),
            HirOp::AnyTrue => write!(
                w,
                "call i1 @dark.vector.reduce.or({} {})",
                Ty(f[inputs[0]].ty, self.module),
                inp!(0)
            ),

            // ── Guards ───────────────────────────────────────────────────────
            HirOp::Guard { msg } => {
                write!(w, "guard i1 {}, \"{msg}\"", inp!(0))
            }
            HirOp::GuardNonNull => {
                write!(w, "guard_nonnull ptr {}", inp!(0))
            }

            // ── Inline asm ───────────────────────────────────────────────────

            // HirOp::Asm(asm) => {
            // write!(w, "call asm ")?;
            // if asm.flags.volatile    { write!(w, "sideeffect ")?; }
            // if asm.flags.memory      { write!(w, "memory ")?; }
            // if asm.flags.align_stack { write!(w, "alignstack ")?; }
            // write!(w, "\"{}\"", asm.template)?;
            // if !asm.operands.is_empty() {
            //     write!(w, ", (")?;
            //     for (i, op) in asm.operands.iter().enumerate() {
            //         if i > 0 { write!(w, ", ")?; }
            //         let dir = match op.dir {
            //             crate::hir::AsmOperandDir::In    => "in",
            //             crate::hir::AsmOperandDir::Out   => "out",
            //             crate::hir::AsmOperandDir::InOut => "inout",
            //         };
            //         match op.constraint.as_deref() {
            //             Some(c) => write!(w, "{dir} {c}")?,
            //             None    => write!(w, "{dir}")?,
            //         }
            //     }
            //     write!(w, ")")?;
            // }
            // if !asm.clobbers.is_empty() {
            //     write!(w, " clobber(")?;
            //     for (i, c) in asm.clobbers.iter().enumerate() {
            //         if i > 0 { write!(w, ", ")?; }
            //         write!(w, "\"{c}\"")?;
            //     }
            //     write!(w, ")")?;
            // }
            // // print input args
            // if !inputs.is_empty() {
            //     write!(w, " [")?;
            //     for (i, &a) in inputs.iter().enumerate() {
            //         if i > 0 { write!(w, ", ")?; }
            //         write!(w, "{}", Val(a))?;
            //     }
            //     write!(w, "]")?;
            // }
            // Ok(())
            // }

            // ── SME / Matrix ─────────────────────────────────────────────────
            HirOp::MatTileAlloc {
                elem_ty,
                za_resident,
            } => {
                let res = if *za_resident { " za_resident" } else { "" };
                write!(
                    w,
                    "mat_tile_alloc {}{} rows={}, cols={}",
                    Ty(*elem_ty, self.module),
                    res,
                    inp!(0),
                    inp!(1)
                )
            }
            HirOp::MatTileFree => {
                write!(w, "mat_tile_free ptr {}", inp!(0))
            }
            HirOp::MatTileZero => {
                write!(w, "mat_tile_zero ptr {}", inp!(0))
            }
            HirOp::MatTileLoad => {
                write!(
                    w,
                    "mat_tile_load ptr {}, from ptr {}, stride {}",
                    inp!(0),
                    inp!(1),
                    inp!(2)
                )
            }
            HirOp::MatTileStore => {
                write!(
                    w,
                    "mat_tile_store ptr {}, to ptr {}, stride {}",
                    inp!(0),
                    inp!(1),
                    inp!(2)
                )
            }
            HirOp::MatGetSlice => {
                let (axis, ty) = match &node.aux {
                    NodeAux::SliceAccess { axis, ty } => (*axis, ty.clone()),
                    _ => (MatAxis::Row, node.ty.clone()),
                };
                let ax = if matches!(axis, MatAxis::Row) {
                    "row"
                } else {
                    "col"
                };
                write!(
                    w,
                    "mat_get_slice.{ax} {} ptr {}, idx {}",
                    Ty(ty, self.module),
                    inp!(0),
                    inp!(1)
                )
            }
            HirOp::MatSetSlice => {
                let (axis, ty) = match &node.aux {
                    NodeAux::SliceAccess { axis, ty } => (*axis, ty.clone()),
                    _ => (MatAxis::Row, f[inputs[2]].ty.clone()),
                };
                let ax = if matches!(axis, MatAxis::Row) {
                    "row"
                } else {
                    "col"
                };
                write!(
                    w,
                    "mat_set_slice.{ax} {} ptr {}, idx {}, val {}",
                    Ty(ty, self.module),
                    inp!(0),
                    inp!(1),
                    inp!(2)
                )
            }
            HirOp::ZaOuterProduct {
                acc_ty,
                src_ty,
                op,
                signed,
            } => {
                let opname = if matches!(op, MatOp::Accumulate) {
                    "+="
                } else {
                    "-="
                };
                let sign = if matches!(signed, MatSign::Signed) {
                    "signed"
                } else {
                    "unsigned"
                };
                write!(
                    w,
                    "outerproduct {} {} tile {}, col {}, row {}  ; src={} {}",
                    opname,
                    Ty(*acc_ty, self.module),
                    inp!(0),
                    inp!(1),
                    inp!(2),
                    Ty(*src_ty, self.module),
                    sign
                )
            }
            HirOp::StreamingFence { flags, enable } => {
                let action = if *enable { "smstart" } else { "smstop" };
                let qual = match flags {
                    StreamingFlags::StreamingSve => "sm",
                    StreamingFlags::Za => "za",
                    StreamingFlags::Both => "",
                };
                write!(w, "{action} {qual}")
            }

            // ── Control flow (terminators) ────────────────────────────────────
            HirOp::Jump { target } => {
                let lbl = self.block_label(f, *target);
                write!(w, "br label %{lbl}")
            }
            HirOp::Branch { t, f: fblock } => {
                let tl = self.block_label(f, *t);
                let fl = self.block_label(f, *fblock);
                write!(w, "br i1 {}, label %{tl}, label %{fl}", inp!(0))
            }
            HirOp::Switch { default, arms } => {
                let dl = self.block_label(f, *default);
                write!(
                    w,
                    "switch {} {}, label %{dl} [",
                    Ty(f[inputs[0]].ty, self.module),
                    inp!(0)
                )?;
                for (val, bid) in arms.iter() {
                    let lbl = self.block_label(f, *bid);
                    write!(
                        w,
                        " {} {val}, label %{lbl};",
                        Ty(f[inputs[0]].ty, self.module)
                    )?;
                }
                write!(w, " ]")
            }
            HirOp::Ret => {
                if inputs.is_empty() {
                    write!(w, "ret void")
                } else {
                    write!(w, "ret {} {}", Ty(f[inputs[0]].ty, self.module), inp!(0))
                }
            }
            HirOp::Trap { code } => {
                write!(w, "trap ; {code:?}")
            }
        }
    }

    fn block_label(&self, f: &HirFunc, bid: BlockId) -> String {
        match &f.block(bid).label {
            Some(l) => l.to_string(),
            None => format!("bb{}", bid.value()),
        }
    }
}

// =============================================================================
// MARK: Atomic op writer
// =============================================================================

fn write_atomic<'a, W: Write>(
    module: &'a HirModule<'a>,
    w: &mut W,
    aop: &AtomicOp,
    ty: TypeId,
    inputs: &smallvec::SmallVec<[HirId; 4]>,
) -> fmt::Result {
    macro_rules! inp {
        ($i:expr) => {
            Val(inputs[$i])
        };
    }
    match aop {
        AtomicOp::Load { ord } => write!(
            w,
            "load atomic {} ptr {}, {}",
            Ty(ty, module),
            inp!(0),
            OrdName(ord)
        ),
        AtomicOp::Store { ord } => write!(
            w,
            "store atomic {} {}, ptr {}, {}",
            Ty(ty, module),
            inp!(1),
            inp!(0),
            OrdName(ord)
        ),
        AtomicOp::Add { ord } => write!(
            w,
            "atomicrmw add ptr {}, {} {}, {}",
            inp!(0),
            Ty(ty, module),
            inp!(1),
            OrdName(ord)
        ),
        AtomicOp::Sub { ord } => write!(
            w,
            "atomicrmw sub ptr {}, {} {}, {}",
            inp!(0),
            Ty(ty, module),
            inp!(1),
            OrdName(ord)
        ),
        AtomicOp::And { ord } => write!(
            w,
            "atomicrmw and ptr {}, {} {}, {}",
            inp!(0),
            Ty(ty, module),
            inp!(1),
            OrdName(ord)
        ),
        AtomicOp::Or { ord } => write!(
            w,
            "atomicrmw or ptr {}, {} {}, {}",
            inp!(0),
            Ty(ty, module),
            inp!(1),
            OrdName(ord)
        ),
        AtomicOp::Xor { ord } => write!(
            w,
            "atomicrmw xor ptr {}, {} {}, {}",
            inp!(0),
            Ty(ty, module),
            inp!(1),
            OrdName(ord)
        ),
        AtomicOp::Swap { ord } => write!(
            w,
            "atomicrmw xchg ptr {}, {} {}, {}",
            inp!(0),
            Ty(ty, module),
            inp!(1),
            OrdName(ord)
        ),
        AtomicOp::Cas { succ, fail } => write!(
            w,
            "cmpxchg ptr {}, {} {}, {} {}, {} {}",
            inp!(0),
            Ty(ty, module),
            inp!(1),
            Ty(ty, module),
            inp!(2),
            OrdName(succ),
            OrdName(fail)
        ),
    }
}

// =============================================================================
// MARK: Small display wrappers
// =============================================================================

/// Display a `HirId` as `%N`.
struct Val(HirId);
impl fmt::Display for Val {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "%{}", self.0.value())
    }
}

/// Display a `TypeDescriptor` in LLVM-ish notation.
struct Ty<'m>(TypeId, &'m HirModule<'m>);
impl<'m> fmt::Display for Ty<'m> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.0 == TypeId::ZERO_REG {
            return write!(f, "$0");
        }

        if self.0 == TypeId::HOLE {
            return write!(f, "<?>");
        }

        let Some(d) = self.1.module.types.try_get(&self.0) else {
            return Ok(());
        };

        if d.is_void() {
            return write!(f, "void");
        }
        let base = match d.kind {
            TypeKind::Signed => format!("i{}", d.bit_width),
            TypeKind::Unsigned => format!("u{}", d.bit_width),
            TypeKind::Float => format!("f{}", d.bit_width),
            TypeKind::BFloat => format!("bf{}", d.bit_width),
            TypeKind::Char => "char".into(),
            TypeKind::Bool => "bool".into(),
            TypeKind::Pointer(inner) => {
                let tmp = Ty(inner, self.1);
                format!("*{}", tmp)
            }
        };

        if d.lanes == 1 {
            write!(f, "{base}")
        } else {
            write!(f, "{base}x{}", d.lanes)
        }
    }
}

/// The return type of a HirFunc — taken from the first `Ret` node found.
struct RetTy<'f, 'm>(&'f HirFunc, &'m HirModule<'m>);
impl<'f, 'm> fmt::Display for RetTy<'f, 'm> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let func = self.0;
        // Walk all blocks in RPO to find any Ret node and extract its type.
        for bid in func.rpo() {
            for &id in &func.block(bid).insts {
                if let HirOp::Ret = func.node(id).op {
                    let inputs = &func.node(id).inputs;
                    if inputs.is_empty() {
                        return write!(f, "void");
                    } else {
                        return write!(f, "{}", Ty(func.node(inputs[0]).ty, self.1));
                    }
                }
            }
        }
        write!(f, "void")
    }
}

/// Display a `ConstVal`.
struct ConstDisplay<'a>(&'a ConstVal);
impl<'a> fmt::Display for ConstDisplay<'a> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.0 {
            ConstVal::Int(n) => write!(f, "{n}"),
            ConstVal::UInt(n) => write!(f, "{n}"),
            ConstVal::Float(v) => {
                // LLVM uses hex float notation to avoid precision loss.
                write!(f, "0x{:016X}", v.to_bits())
            }
            ConstVal::Bool(b) => write!(f, "{}", if *b { "true" } else { "false" }),
            ConstVal::Char(c) => write!(f, "{}", *c as u32),
            ConstVal::Bytes(bytes) => write!(f, "{:?}", bytes),
            ConstVal::Null => write!(f, "null"),
            ConstVal::Undef => write!(f, "undef"),
        }
    }
}

struct BinOpName<'a>(&'a BinOp);
impl<'a> fmt::Display for BinOpName<'a> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let s = match self.0 {
            BinOp::Add => "add",
            BinOp::Sub => "sub",
            BinOp::Mul => "mul",
            BinOp::SDiv => "sdiv",
            BinOp::UDiv => "udiv",
            BinOp::SRem => "srem",
            BinOp::URem => "urem",
            BinOp::And => "and",
            BinOp::Or => "or",
            BinOp::Xor => "xor",
            BinOp::Shl => "shl",
            BinOp::LShr => "lshr",
            BinOp::AShr => "ashr",
            BinOp::Rol => "rol",
            BinOp::Ror => "ror",
            BinOp::SMin => "smin",
            BinOp::SMax => "smax",
            BinOp::UMin => "umin",
            BinOp::UMax => "umax",
            BinOp::SAddSat => "sadd.sat",
            BinOp::UAddSat => "uadd.sat",
            BinOp::SSubSat => "ssub.sat",
            BinOp::USubSat => "usub.sat",
            BinOp::FAdd => "fadd",
            BinOp::FSub => "fsub",
            BinOp::FMul => "fmul",
            BinOp::FDiv => "fdiv",
            BinOp::FRem => "frem",
            BinOp::FMin => "minnum",
            BinOp::FMax => "maxnum",
            BinOp::FCopySign => "copysign",
        };
        write!(f, "{s}")
    }
}

struct UnaryOpName<'a>(&'a UnaryOp);
impl<'a> fmt::Display for UnaryOpName<'a> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let s = match self.0 {
            UnaryOp::Neg => "neg",
            UnaryOp::Not => "not",
            UnaryOp::Clz => "ctlz",
            UnaryOp::Ctz => "cttz",
            UnaryOp::Popcnt => "ctpop",
            UnaryOp::Bswap => "bswap",
            UnaryOp::Absi => "abs",
            UnaryOp::FNeg => "fneg",
            UnaryOp::FAbs => "fabs",
            UnaryOp::FSqrt => "sqrt",
            UnaryOp::FFloor => "floor",
            UnaryOp::FCeil => "ceil",
            UnaryOp::FTrunc => "trunc",
            UnaryOp::FRound => "round",
            UnaryOp::FIsNan => "isnan",
            UnaryOp::FIsInf => "isinf",
            UnaryOp::FIsFinite => "isfinite",
        };
        write!(f, "{s}")
    }
}

struct OverflowOpName<'a>(&'a OverflowOp);
impl<'a> fmt::Display for OverflowOpName<'a> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let s = match self.0 {
            OverflowOp::SAddOv => "sadd.with.overflow",
            OverflowOp::UAddOv => "uadd.with.overflow",
            OverflowOp::SSubOv => "ssub.with.overflow",
            OverflowOp::USubOv => "usub.with.overflow",
            OverflowOp::SMulOv => "smul.with.overflow",
            OverflowOp::UMulOv => "umul.with.overflow",
        };
        write!(f, "{s}")
    }
}

struct CmpName<'a>(&'a CmpOp);
impl<'a> fmt::Display for CmpName<'a> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let s = match self.0 {
            CmpOp::Eq => "eq",
            CmpOp::Ne => "ne",
            CmpOp::Slt => "slt",
            CmpOp::Sle => "sle",
            CmpOp::Sgt => "sgt",
            CmpOp::Sge => "sge",
            CmpOp::Ult => "ult",
            CmpOp::Ule => "ule",
            CmpOp::Ugt => "ugt",
            CmpOp::Uge => "uge",
            CmpOp::FOeq => "oeq",
            CmpOp::FOne => "one",
            CmpOp::FOlt => "olt",
            CmpOp::FOle => "ole",
            CmpOp::FOgt => "ogt",
            CmpOp::FOge => "oge",
            CmpOp::FUeq => "ueq",
            CmpOp::FUne => "une",
            CmpOp::FUlt => "ult",
            CmpOp::FUle => "ule",
            CmpOp::FUgt => "ugt",
            CmpOp::FUge => "uge",
        };
        write!(f, "{s}")
    }
}

struct CastOpName<'a>(&'a CastOp);
impl<'a> fmt::Display for CastOpName<'a> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let s = match self.0 {
            CastOp::Zext => "zext",
            CastOp::Sext => "sext",
            CastOp::TruncInt => "trunc",
            CastOp::SiToFp => "sitofp",
            CastOp::UiToFp => "uitofp",
            CastOp::FpToSi => "fptosi",
            CastOp::FpToUi => "fptoui",
            CastOp::FpExt => "fpext",
            CastOp::FpTrunc => "fptrunc",
            CastOp::Bitcast => "bitcast",
            CastOp::PtrToInt => "ptrtoint",
            CastOp::IntToPtr => "inttoptr",
        };
        write!(f, "{s}")
    }
}

struct OrdName<'a>(&'a MemOrder);
impl<'a> fmt::Display for OrdName<'a> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let s = match self.0 {
            MemOrder::Relaxed => "monotonic",
            MemOrder::Acquire => "acquire",
            MemOrder::Release => "release",
            MemOrder::AcqRel => "acq_rel",
            MemOrder::SeqCst => "seq_cst",
        };
        write!(f, "{s}")
    }
}
