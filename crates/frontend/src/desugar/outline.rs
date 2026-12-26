//! Automatic frontend `#for` type-keyed outlining.
//!
//! When an unrolled `#for` loop produces multiple structurally identical iterations (for example,
//! 12 `i64` fields and 12 `str` fields in a 48-field struct), each group of matching arms is
//! outlined into a single thin sibling [`ClosureBody`] stamped with `inline_hint = true`
//! (`inlinehint` in DIL/LLVM). This keeps DIL/MLIR compact and fast to compile while letting
//! LLVM decide when to inline the helper during AOT optimization.

use std::sync::Arc;

use dark_lang_adt::map::FastMap;
use dark_lang_common::value_store::IdentifierId;
use smallvec::SmallVec;

use crate::comptime::value::CtValue;
use crate::ids::{FileId, TypeId};
use crate::syntax::NodeId;
use crate::types::header::Mode;

use super::Desugarer;
use super::core::{
    Arg, Body, ClosureBody, CoreId, CoreRange, DropTarget, DynSource, Kind, Local, LocalId, LoopId,
    Node, OutlinedCol, OutlinedLoop, OutlinedReturn, OutlinedRoot, Place, Root,
};

/// Minimum number of matching `#for` iterations required before outlining into a helper.
const MIN_OUTLINE_GROUP: usize = 3;
/// Minimum Core node count per iteration to be worth outlining (avoids outlining trivial 1-op steps).
const MIN_OUTLINE_NODES: usize = 4;

/// A single parameter slot extracted from an unrolled `#for` arm.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum SlotSource {
    /// Outer local variable (passed by `inout` pointer if mutated/by-ref, else by value).
    OuterLocal(LocalId),
    /// Enclosing function parameter (passed by `inout` pointer if mutated/by-ref, else by value).
    OuterParam(u16),
    /// Direct field projection on an outer local/param (`x.f_i`), passed as a value or `inout` place.
    OuterField { root: OuterRoot, field: IdentifierId, by_ref: bool },
    /// Field projection through a dereferenced outer pointer (`place.*.f_i`), passed as a value or `inout` place.
    OuterDerefField { root: OuterRoot, field: IdentifierId, by_ref: bool },
    /// Per-iteration constant/literal value (`m.name`, `m.tag(...)`, etc.) passed as a value argument.
    ValueNode(CoreId),
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
enum ReturnKind {
    None,
    Void,
    Valued(TypeId),
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
enum OuterRoot {
    Local(LocalId),
    Param(u16),
}

/// Canonical structural token sequence used for exact equality + hashing between `#for` arms.
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
enum CanonOp {
    Param(u16, TypeId),
    Local(u32, TypeId),
    Unit,
    Bool(bool),
    Int(i128, TypeId),
    BigInt(NodeId, TypeId),
    Real(NodeId, TypeId),
    Fold(FileId, NodeId, TypeId),
    TraitHolds(FileId, NodeId, TypeId),
    Field(IdentifierId, TypeId),
    Element(u32, TypeId),
    ArrayElem(u64, TypeId),
    ArrayIndex(TypeId),
    SliceFromArray(bool, TypeId, u64, TypeId),
    VariadicSliceConcat(u32, TypeId, TypeId),
    Deref(TypeId),
    AddrOf(TypeId),
    Not(TypeId),
    Compare(u8, TypeId),
    KeyPathOffset(TypeId),
    KeyPathInfo(TypeId),
    KeyPathGet(TypeId),
    KeyPathSet,
    MakeDyn(bool, TypeId, crate::ids::EntityId, bool, TypeId),
    DynField(crate::ids::EntityId, u32, TypeId),
    WitnessVTable(TypeId, TypeId, TypeId),
    WitnessMethod(TypeId, TypeId, IdentifierId, TypeId),
    WitnessFieldOffset(TypeId, TypeId, IdentifierId, TypeId),
    WitnessLayout(TypeId, bool, TypeId),
    VTableMeta(u32, TypeId),
    MemberDropThunk(NodeId, TypeId),
    DropFn(Option<NodeId>, TypeId, TypeId),
    Ir(FileId, NodeId, usize, bool, TypeId),
    Call(crate::ids::EntityId, usize, TypeId),
    DynCall(crate::ids::EntityId, u32, usize, TypeId),
    IndirectCall(usize, TypeId),
    Block(usize, bool, TypeId),
    Scope(u32, TypeId),
    While(u32, bool, bool, TypeId),
    Counted(u32, u32, i128, bool, bool, TypeId),
    Break(u32, bool),
    Continue(u32),
    Let(u32, TypeId),
    Assign,
    PlaceRootParam(u16),
    PlaceRootLocal(u32),
    PlaceRootExpr,
    PlaceField(IdentifierId),
    If(bool, TypeId),
    Struct(usize, TypeId),
    Union(IdentifierId, TypeId),
    Tuple(usize, TypeId),
    Array(usize, TypeId),
    Variant(u32, usize, TypeId),
    Is(u32),
    Payload(u32, u32, TypeId),
    ArgValue,
    ArgPlace,
    ArgType(NodeId),
    ArgKnownType(TypeId),
    ArgConst(FileId, NodeId, TypeId, Option<u32>),
    ArgDefaultConst(u16),
    ArgModeBind(u16, u8),
    ArgModeForward(u16, u16),
    ReturnVoid,
    ReturnVal,
    MarkMoved(u32),
    IfAlive(u32),
    Unreachable,
    IntAssume(TypeId),
    IntBase(TypeId),
    IntHolds(NodeId, TypeId),
    TypeInfoField(NodeId, bool, IdentifierId, TypeId),
    TypeInfo(Option<NodeId>, TypeId, TypeId),
    Assert(bool),
    Panic(bool),
}

struct AnalyzedArm {
    arm_idx: usize,
    root: CoreId,
    /// Canonical structural key + parameter signature (exact match required to share a helper).
    key: ArmKey,
    /// Concrete call-site argument sources matching `key.params`.
    slots: SmallVec<[SlotSource; 6]>,
    /// Inner locals declared inside this arm, mapped to compact `0..inner_locals.len()`.
    inner_locals: SmallVec<[(LocalId, TypeId); 4]>,
    /// Self-contained inner `Scope` loop ids declared inside this arm, mapped to `0..inner_loops.len()`.
    inner_loops: SmallVec<[LoopId; 4]>,
    /// Early-return shape inside this arm.
    ret_kind: ReturnKind,
}

/// Cross-monomorphization deduplication key for concrete outlined `#for` helpers.
#[derive(Clone, PartialEq, Eq, Hash)]
pub(crate) struct OutlineKey {
    file: FileId,
    contextless: bool,
    key: ArmKey,
}

#[derive(Clone, PartialEq, Eq, Hash)]
struct ArmKey {
    /// `(param_ty, is_by_ref)` for each parameter.
    params: SmallVec<[(TypeId, bool); 6]>,
    ret_kind: ReturnKind,
    ops: Vec<CanonOp>,
}

struct PrescanState {
    enclosing_is_void: bool,
    enclosing_valued_ret: Option<TypeId>,
    inner_locals: SmallVec<[(LocalId, TypeId); 4]>,
    inner_map: FastMap<LocalId, u32>,
    inner_loops: SmallVec<[LoopId; 4]>,
    inner_loop_map: FastMap<LoopId, u32>,
    mutated_outer: SmallVec<[OuterRoot; 4]>,
    node_count: usize,
    ret_kind: ReturnKind,
}

impl<'a> Desugarer<'a> {
    fn concrete_ty(&self, ty: TypeId) -> TypeId {
        if !self.s.types.has_param(ty) {
            return ty;
        }
        let Some(of) = self.s.entities.instance_of(self.me) else {
            return ty;
        };
        let mut t = ty;
        if !of.binders.is_empty() {
            let mut args: SmallVec<[CtValue; 4]> = SmallVec::with_capacity(of.binders.len());
            for (i, b) in of.binders.iter().enumerate() {
                args.push(match b {
                    Some(bt) => CtValue::Type(*bt),
                    None => CtValue::Type(self.s.types.intern(crate::types::ty::Type::Param {
                        owner: of.f,
                        index: i as u16,
                    })),
                });
            }
            t = crate::types::subst::subst(self.s, t, of.f, &args);
        }
        if !of.const_binders.is_empty() {
            t = crate::types::subst::subst_const(self.s, t, of.f, &of.const_binders);
        }
        if !of.ext.is_empty()
            && let Some(ext) = self.s.entities.get(of.f).owner
        {
            t = crate::types::subst::subst(self.s, t, ext, &of.ext);
        }
        t
    }

    fn pointee_ty(&self, ptr_ty: TypeId) -> Option<TypeId> {
        let concrete = self.concrete_ty(ptr_ty);
        match self.s.types.get(concrete) {
            crate::types::ty::Type::Ptr { pointee, .. } => Some(*pointee),
            crate::types::ty::Type::Nominal { entity, args }
                if Some(*entity) == self.s.well_known.ptr =>
            {
                match args.first() {
                    Some(CtValue::Type(elem)) => Some(*elem),
                    _ => None,
                }
            }
            _ => None,
        }
    }

    /// Inspects the desugared statements of an `ExpandedCode::Unrolled` `#for` loop and outlines
    /// any group of `>= MIN_OUTLINE_GROUP` structurally identical iterations into a shared thin
    /// [`ClosureBody`] with `inline_hint = true`.
    pub(super) fn try_outline_unrolled(&mut self, n: NodeId, stmts: &mut SmallVec<[CoreId; 8]>) {
        if stmts.len() < MIN_OUTLINE_GROUP {
            return;
        }
        let enclosing_is_void = self.h.result.is_none_or(|r| self.concrete_ty(r) == self.unit());
        let enclosing_valued_ret = if enclosing_is_void {
            None
        } else {
            self.h.result.map(|r| self.concrete_ty(r)).filter(|&r| {
                matches!(crate::types::layout::needs_drop_of_ty(self.s, self.stages, r), Ok(false))
            })
        };
        let mut analyzed: SmallVec<[AnalyzedArm; 8]> = SmallVec::new();
        for (arm_idx, &arm_root) in stmts.iter().enumerate() {
            if let Some(a) =
                self.analyze_unrolled_arm(arm_idx, arm_root, enclosing_is_void, enclosing_valued_ret)
            {
                analyzed.push(a);
            }
        }
        if analyzed.len() < MIN_OUTLINE_GROUP {
            return;
        }

        // Group matching arms by exact `ArmKey`.
        let mut groups: Vec<SmallVec<[usize; 8]>> = Vec::new();
        let mut key_to_group: FastMap<ArmKey, usize> = FastMap::default();
        for (idx, a) in analyzed.iter().enumerate() {
            if let Some(&g) = key_to_group.get(&a.key) {
                groups[g].push(idx);
            } else {
                let g = groups.len();
                key_to_group.insert(a.key.clone(), g);
                let mut members = SmallVec::new();
                members.push(idx);
                groups.push(members);
            }
        }

        // Build one thin `ClosureBody` per qualifying group and map each original `arm_idx` to it.
        let mut arm_outlined: Vec<Option<(usize, u32)>> = vec![None; stmts.len()];
        let mut group_closures: Vec<(SmallVec<[usize; 8]>, u32)> = Vec::new();
        for members in groups {
            if members.len() < MIN_OUTLINE_GROUP {
                continue;
            }
            let template = &analyzed[members[0]];
            let Some(closure_idx) = self.build_outlined_closure(n, template) else {
                continue;
            };
            for &m_idx in &members {
                arm_outlined[analyzed[m_idx].arm_idx] = Some((m_idx, closure_idx));
            }
            group_closures.push((members, closure_idx));
        }
        if group_closures.is_empty() {
            return;
        }

        // Collapse maximal contiguous spans of compatible outlined arms into a single table-driven
        // `Kind::OutlinedLoop` (1 `.rodata` offset+const table + 1 runtime loop in declaration order).
        let mut handled: Vec<bool> = vec![false; stmts.len()];
        let mut removed: Vec<bool> = vec![false; stmts.len()];
        let mut i = 0usize;
        while i < stmts.len() {
            let Some((first_m, _)) = arm_outlined[i] else {
                i += 1;
                continue;
            };
            let first_arm = &analyzed[first_m];
            let num_slots = first_arm.slots.len();
            let ret_kind = first_arm.ret_kind;
            let mut j = i + 1;
            while j < stmts.len() {
                let Some((mj, _)) = arm_outlined[j] else {
                    break;
                };
                let aj = &analyzed[mj];
                if aj.slots.len() != num_slots || aj.ret_kind != ret_kind {
                    break;
                }
                j += 1;
            }
            if j - i >= MIN_OUTLINE_GROUP
                && let Some(loop_node) =
                    self.try_build_outlined_loop(n, &analyzed, &arm_outlined[i..j], ret_kind)
            {
                stmts[i] = loop_node;
                handled[i] = true;
                for k in (i + 1)..j {
                    handled[k] = true;
                    removed[k] = true;
                }
                i = j;
                continue;
            }
            i += 1;
        }

        // Fall back to direct `Kind::CallClosure` calls for any outlined arms not folded into a loop.
        for (members, closure_idx) in group_closures {
            let template = &analyzed[members[0]];
            let ret_kind = template.ret_kind;
            let ret_ty = if ret_kind != ReturnKind::None {
                self.s
                    .well_known
                    .default_bool
                    .and_then(|wk| match self.s.entities.header(wk) {
                        Some(crate::types::header::Header::Constant(CtValue::Type(t))) => Some(*t),
                        _ => None,
                    })
                    .unwrap_or_else(|| self.unit())
            } else {
                self.unit()
            };
            let any_unhandled = members.iter().any(|&m_idx| !handled[analyzed[m_idx].arm_idx]);
            if !any_unhandled {
                continue;
            }
            let ret_tmp = match ret_kind {
                ReturnKind::Valued(rty) => {
                    let lid = LocalId(self.locals.len() as u32);
                    self.locals.push(Local { ty: rty, assigned: true, at: n, name: None });
                    Some((lid, rty))
                }
                ReturnKind::None | ReturnKind::Void => None,
            };
            for &m_idx in &members {
                let arm = &analyzed[m_idx];
                if handled[arm.arm_idx] {
                    continue;
                }
                let extra = usize::from(ret_tmp.is_some());
                let mut call_args: SmallVec<[Arg; 6]> =
                    SmallVec::with_capacity(arm.slots.len() + extra);
                for (si, &src) in arm.slots.iter().enumerate() {
                    let (pty, by_ref) = arm.key.params[si];
                    match src {
                        SlotSource::OuterLocal(l) => {
                            if by_ref {
                                call_args.push(Arg::Place(Place {
                                    root: Root::Local(l),
                                    fields: CoreRange::EMPTY,
                                    ty: self.locals[l.0 as usize].ty,
                                }));
                            } else {
                                let v = self.node(Kind::Local(l), pty, n);
                                call_args.push(Arg::Value(v));
                            }
                        }
                        SlotSource::OuterParam(p) => {
                            if by_ref {
                                let root_ty = self
                                    .h
                                    .params
                                    .get(p as usize)
                                    .map(|hp| hp.ty)
                                    .unwrap_or(pty);
                                call_args.push(Arg::Place(Place {
                                    root: Root::Param(p),
                                    fields: CoreRange::EMPTY,
                                    ty: root_ty,
                                }));
                            } else {
                                let v = self.node(Kind::Param(p), pty, n);
                                call_args.push(Arg::Value(v));
                            }
                        }
                        SlotSource::OuterField { root, field, by_ref: field_by_ref } => {
                            let base_ty = match root {
                                OuterRoot::Local(l) => self.locals[l.0 as usize].ty,
                                OuterRoot::Param(p) => self
                                    .h
                                    .params
                                    .get(p as usize)
                                    .map(|hp| hp.ty)
                                    .unwrap_or_else(|| self.unit()),
                            };
                            if by_ref || field_by_ref {
                                let p_root = match root {
                                    OuterRoot::Local(l) => Root::Local(l),
                                    OuterRoot::Param(p) => Root::Param(p),
                                };
                                let field_range = self.push_fields(&[field]);
                                call_args.push(Arg::Place(Place {
                                    root: p_root,
                                    fields: field_range,
                                    ty: base_ty,
                                }));
                            } else {
                                let base = match root {
                                    OuterRoot::Local(l) => self.node(Kind::Local(l), base_ty, n),
                                    OuterRoot::Param(p) => self.node(Kind::Param(p), base_ty, n),
                                };
                                let fld = self.node(Kind::Field { base, name: field }, pty, n);
                                call_args.push(Arg::Value(fld));
                            }
                        }
                        SlotSource::OuterDerefField { root, field, by_ref: field_by_ref } => {
                            let ptr_ty = match root {
                                OuterRoot::Local(l) => self.locals[l.0 as usize].ty,
                                OuterRoot::Param(p) => self
                                    .h
                                    .params
                                    .get(p as usize)
                                    .map(|hp| hp.ty)
                                    .unwrap_or_else(|| self.unit()),
                            };
                            let pointee = self.pointee_ty(ptr_ty).unwrap_or_else(|| self.unit());
                            let base_ptr = match root {
                                OuterRoot::Local(l) => self.node(Kind::Local(l), ptr_ty, n),
                                OuterRoot::Param(p) => self.node(Kind::Param(p), ptr_ty, n),
                            };
                            let deref = self.node(Kind::Deref(base_ptr), pointee, n);
                            if by_ref || field_by_ref {
                                let field_range = self.push_fields(&[field]);
                                call_args.push(Arg::Place(Place {
                                    root: Root::Expr(deref),
                                    fields: field_range,
                                    ty: pointee,
                                }));
                            } else {
                                let fld = self.node(Kind::Field { base: deref, name: field }, pty, n);
                                call_args.push(Arg::Value(fld));
                            }
                        }
                        SlotSource::ValueNode(cid) => {
                            call_args.push(Arg::Value(cid));
                        }
                    }
                }
                if let Some((lid, rty)) = ret_tmp {
                    call_args.push(Arg::Place(Place {
                        root: Root::Local(lid),
                        fields: CoreRange::EMPTY,
                        ty: rty,
                    }));
                }
                let args_range = self.push_args(&call_args);
                let call = self.node(
                    Kind::CallClosure { closure: closure_idx, args: args_range },
                    ret_ty,
                    n,
                );
                let replacement = match ret_kind {
                    ReturnKind::None => call,
                    ReturnKind::Void => {
                        let ret_node = self.node(Kind::Return(None), self.s.types.never(), n);
                        self.node(
                            Kind::If { cond: call, then: ret_node, otherwise: None },
                            self.unit(),
                            n,
                        )
                    }
                    ReturnKind::Valued(rty) => {
                        let (lid, _) = ret_tmp.expect("ret_tmp allocated for Valued return");
                        let val_node = self.node(Kind::Local(lid), rty, n);
                        let ret_node =
                            self.node(Kind::Return(Some(val_node)), self.s.types.never(), n);
                        self.node(
                            Kind::If { cond: call, then: ret_node, otherwise: None },
                            self.unit(),
                            n,
                        )
                    }
                };
                stmts[arm.arm_idx] = replacement;
            }
        }

        // Compact out statements absorbed into `Kind::OutlinedLoop` spans.
        if removed.iter().any(|&r| r) {
            let mut idx = 0usize;
            stmts.retain(|_| {
                let keep = !removed[idx];
                idx += 1;
                keep
            });
        }
    }

    /// Attempts to collapse a contiguous span of outlined arms into a single table-driven
    /// `Kind::OutlinedLoop` iterating over `.rodata` field byte offsets and constant pointers.
    fn try_build_outlined_loop(
        &mut self,
        n: NodeId,
        analyzed: &[AnalyzedArm],
        span: &[Option<(usize, u32)>],
        ret_kind: ReturnKind,
    ) -> Option<CoreId> {
        let len = span.len();
        if len < MIN_OUTLINE_GROUP {
            return None;
        }
        let first_arm = &analyzed[span[0]?.0];
        let num_slots = first_arm.slots.len();

        // Collect distinct helper closures and per-row group indices.
        let mut closures: SmallVec<[u32; 8]> = SmallVec::new();
        let mut row_groups: Vec<u16> = Vec::with_capacity(len);
        for item in span {
            let (_, cl_idx) = (*item)?;
            let g = if let Some(pos) = closures.iter().position(|&c| c == cl_idx) {
                pos as u16
            } else {
                let pos = closures.len() as u16;
                closures.push(cl_idx);
                pos
            };
            row_groups.push(g);
        }

        // Classify each parameter column across the span.
        let mut cols: Vec<OutlinedCol> = Vec::with_capacity(num_slots);
        for si in 0..num_slots {
            let first_src = first_arm.slots[si];
            let (first_pty, first_by_ref) = first_arm.key.params[si];
            let all_same_inv = span.iter().all(|item| {
                let (m_idx, _) = item.unwrap();
                let arm = &analyzed[m_idx];
                arm.slots[si] == first_src && arm.key.params[si].1 == first_by_ref
            });
            if all_same_inv && matches!(first_src, SlotSource::OuterLocal(_) | SlotSource::OuterParam(_)) {
                let arg = match first_src {
                    SlotSource::OuterLocal(l) => {
                        if first_by_ref {
                            Arg::Place(Place {
                                root: Root::Local(l),
                                fields: CoreRange::EMPTY,
                                ty: self.locals[l.0 as usize].ty,
                            })
                        } else {
                            Arg::Value(self.node(Kind::Local(l), first_pty, n))
                        }
                    }
                    SlotSource::OuterParam(p) => {
                        if first_by_ref {
                            let root_ty = self
                                .h
                                .params
                                .get(p as usize)
                                .map(|hp| hp.ty)
                                .unwrap_or(first_pty);
                            Arg::Place(Place {
                                root: Root::Param(p),
                                fields: CoreRange::EMPTY,
                                ty: root_ty,
                            })
                        } else {
                            Arg::Value(self.node(Kind::Param(p), first_pty, n))
                        }
                    }
                    _ => unreachable!(),
                };
                cols.push(OutlinedCol::Invariant(arg));
                continue;
            }
            match first_src {
                SlotSource::OuterField { root, by_ref: f_ref, .. }
                | SlotSource::OuterDerefField { root, by_ref: f_ref, .. } => {
                    let is_deref = matches!(first_src, SlotSource::OuterDerefField { .. });
                    let col_by_ref = first_by_ref || f_ref;
                    let mut fields: Vec<IdentifierId> = Vec::with_capacity(len);
                    for item in span {
                        let (m_idx, _) = (*item)?;
                        let arm = &analyzed[m_idx];
                        match arm.slots[si] {
                            SlotSource::OuterField { root: r2, field, by_ref: ref2 }
                                if !is_deref && r2 == root && (arm.key.params[si].1 || ref2) == col_by_ref =>
                            {
                                fields.push(field);
                            }
                            SlotSource::OuterDerefField { root: r2, field, by_ref: ref2 }
                                if is_deref && r2 == root && (arm.key.params[si].1 || ref2) == col_by_ref =>
                            {
                                fields.push(field);
                            }
                            _ => return None,
                        }
                    }
                    let raw_root_ty = match root {
                        OuterRoot::Local(l) => self.locals[l.0 as usize].ty,
                        OuterRoot::Param(p) => self.h.params.get(p as usize)?.ty,
                    };
                    let root_ty = if is_deref {
                        self.pointee_ty(raw_root_ty)?
                    } else {
                        self.concrete_ty(raw_root_ty)
                    };
                    let o_root = match root {
                        OuterRoot::Local(l) => OutlinedRoot::Local(l),
                        OuterRoot::Param(p) => OutlinedRoot::Param(p),
                    };
                    cols.push(OutlinedCol::FieldOffset {
                        root: o_root,
                        root_ty,
                        is_deref,
                        by_ref: col_by_ref,
                        fields: fields.into_boxed_slice(),
                    });
                }
                SlotSource::ValueNode(_) => {
                    let mut nodes: Vec<CoreId> = Vec::with_capacity(len);
                    for item in span {
                        let (m_idx, _) = (*item)?;
                        let arm = &analyzed[m_idx];
                        let SlotSource::ValueNode(cid) = arm.slots[si] else {
                            return None;
                        };
                        if !matches!(self.nodes[cid.0 as usize].kind, Kind::Bytes(_) | Kind::Const(_)) {
                            return None;
                        }
                        nodes.push(cid);
                    }
                    cols.push(OutlinedCol::ConstNodes(nodes.into_boxed_slice()));
                }
                _ => return None,
            }
        }

        let ret = match ret_kind {
            ReturnKind::None => OutlinedReturn::None,
            ReturnKind::Void => OutlinedReturn::Void,
            ReturnKind::Valued(rty) => {
                let lid = LocalId(self.locals.len() as u32);
                self.locals.push(Local { ty: rty, assigned: true, at: n, name: None });
                OutlinedReturn::Valued { local: lid, ty: rty }
            }
        };
        let row_groups = if closures.len() == 1 {
            Box::new([])
        } else {
            row_groups.into_boxed_slice()
        };
        let ol = Box::new(OutlinedLoop {
            len: len as u32,
            closures: closures.into_boxed_slice(),
            row_groups,
            cols: cols.into_boxed_slice(),
            ret,
        });
        Some(self.node(Kind::OutlinedLoop(ol), self.unit(), n))
    }

    fn analyze_unrolled_arm(
        &self,
        arm_idx: usize,
        root: CoreId,
        enclosing_is_void: bool,
        enclosing_valued_ret: Option<TypeId>,
    ) -> Option<AnalyzedArm> {
        let mut st = PrescanState {
            enclosing_is_void,
            enclosing_valued_ret,
            inner_locals: SmallVec::new(),
            inner_map: FastMap::default(),
            inner_loops: SmallVec::new(),
            inner_loop_map: FastMap::default(),
            mutated_outer: SmallVec::new(),
            node_count: 0,
            ret_kind: ReturnKind::None,
        };

        if !self.prescan_arm(root, &mut st) {
            return None;
        }
        if st.node_count < MIN_OUTLINE_NODES {
            return None;
        }
        if st.ret_kind != ReturnKind::None && self.s.well_known.default_bool.is_none() {
            return None;
        }

        let mut params: SmallVec<[(TypeId, bool); 6]> = SmallVec::new();
        let mut slots: SmallVec<[SlotSource; 6]> = SmallVec::new();
        let mut ops: Vec<CanonOp> = Vec::with_capacity(st.node_count);

        self.canonicalize_node(
            root,
            &st.inner_map,
            &st.inner_loop_map,
            &st.mutated_outer,
            &mut params,
            &mut slots,
            &mut ops,
        )?;

        Some(AnalyzedArm {
            arm_idx,
            root,
            key: ArmKey { params, ret_kind: st.ret_kind, ops },
            slots,
            inner_locals: st.inner_locals,
            inner_loops: st.inner_loops,
            ret_kind: st.ret_kind,
        })
    }

    fn prescan_arm(&self, id: CoreId, st: &mut PrescanState) -> bool {
        st.node_count += 1;
        let nd = &self.nodes[id.0 as usize];
        match &nd.kind {
            Kind::Unit
            | Kind::Bool(_)
            | Kind::Int(_)
            | Kind::BigInt(_)
            | Kind::Real(_)
            | Kind::Fold { .. }
            | Kind::TraitHolds { .. }
            | Kind::Bytes(_)
            | Kind::Local(_)
            | Kind::Param(_)
            | Kind::KeyPathOffset(_)
            | Kind::KeyPathInfo(_)
            | Kind::WitnessVTable { .. }
            | Kind::WitnessMethod { .. }
            | Kind::WitnessFieldOffset { .. }
            | Kind::WitnessLayout { .. }
            | Kind::MemberDropThunk { .. }
            | Kind::DropFn { .. }
            | Kind::TypeInfo { .. }
            | Kind::Unreachable => true,
            Kind::Const(v) => matches!(
                v,
                CtValue::Bytes(_)
                    | CtValue::Int(_)
                    | CtValue::WideInt(_)
                    | CtValue::Bool(_)
                    | CtValue::Float(_)
                    | CtValue::Float128(_)
                    | CtValue::Variant { .. }
                    | CtValue::VariantOf { .. }
                    | CtValue::Record(_)
                    | CtValue::Tuple(_)
                    | CtValue::SomeFn { .. }
                    | CtValue::Array(_)
                    | CtValue::Vector(_)
                    | CtValue::Ptr(_)
                    | CtValue::Member(_)
                    | CtValue::Loc { .. }
                    | CtValue::Type(_)
            ),
            Kind::Let { local, value } => {
                if !st.inner_map.contains_key(local) {
                    let idx = st.inner_locals.len() as u32;
                    st.inner_map.insert(*local, idx);
                    st.inner_locals.push((*local, self.locals[local.0 as usize].ty));
                }
                self.prescan_arm(*value, st)
            }
            Kind::Assign { place, value } => {
                self.prescan_place(place, st) && self.prescan_arm(*value, st)
            }
            Kind::Block { stmts, value } => {
                for &stmt in &self.items[stmts.as_usize_range()] {
                    if !self.prescan_arm(stmt, st) {
                        return false;
                    }
                }
                value.is_none_or(|v| self.prescan_arm(v, st))
            }
            Kind::Scope { id: loop_id, body } => {
                if !st.inner_loop_map.contains_key(loop_id) {
                    let idx = st.inner_loops.len() as u32;
                    st.inner_loop_map.insert(*loop_id, idx);
                    st.inner_loops.push(*loop_id);
                }
                self.prescan_arm(*body, st)
            }
            Kind::While { id: loop_id, cond, body, .. } => {
                if !st.inner_loop_map.contains_key(loop_id) {
                    let idx = st.inner_loops.len() as u32;
                    st.inner_loop_map.insert(*loop_id, idx);
                    st.inner_loops.push(*loop_id);
                }
                cond.is_none_or(|c| self.prescan_arm(c, st)) && self.prescan_arm(*body, st)
            }
            Kind::Counted { id: loop_id, var, start, end, body, .. } => {
                if !st.inner_loop_map.contains_key(loop_id) {
                    let idx = st.inner_loops.len() as u32;
                    st.inner_loop_map.insert(*loop_id, idx);
                    st.inner_loops.push(*loop_id);
                }
                if !st.inner_map.contains_key(var) {
                    let idx = st.inner_locals.len() as u32;
                    st.inner_map.insert(*var, idx);
                    st.inner_locals.push((*var, self.locals[var.0 as usize].ty));
                }
                self.prescan_arm(*start, st)
                    && self.prescan_arm(*end, st)
                    && self.prescan_arm(*body, st)
            }
            Kind::Ir { values, .. } => {
                for &(_, v) in values.iter() {
                    if !self.prescan_arm(v, st) {
                        return false;
                    }
                }
                true
            }
            Kind::Union { value, .. }
            | Kind::ArrayElem { base: value, .. }
            | Kind::DynField { receiver: value, .. }
            | Kind::VTableMeta { vtable: value, .. }
            | Kind::DynUpcast { source: value, .. }
            | Kind::IntHolds { val: value, .. } => self.prescan_arm(*value, st),
            Kind::SliceFromArray { array, .. } => array.is_none_or(|a| self.prescan_arm(a, st)),
            Kind::VariadicSliceConcat { parts, .. } => {
                let ps: SmallVec<[CoreId; 8]> = self.items[parts.start as usize..(parts.start + parts.len) as usize].iter().copied().collect();
                ps.into_iter().all(|p| self.prescan_arm(p, st))
            }
            Kind::KeyPathGet { base, kp } => self.prescan_arm(*base, st) && self.prescan_arm(*kp, st),
            Kind::KeyPathSet { place, kp, value } => {
                self.prescan_place(place, st)
                    && self.prescan_arm(*kp, st)
                    && self.prescan_arm(*value, st)
            }
            Kind::MakeDyn { source, .. } => match source {
                DynSource::Value(v) => self.prescan_arm(*v, st),
                DynSource::Place(p) => self.prescan_place(p, st),
            },
            Kind::TypeInfoField { ty_expr, .. } => ty_expr.is_none_or(|e| self.prescan_arm(e, st)),
            Kind::IfAlive { target: DropTarget::Local(l), body } => {
                st.inner_map.contains_key(l) && self.prescan_arm(*body, st)
            }
            Kind::Break { to, value } => {
                st.inner_loop_map.contains_key(to)
                    && value.is_none_or(|v| self.prescan_arm(v, st))
            }
            Kind::Continue(to) => st.inner_loop_map.contains_key(to),
            Kind::If { cond, then, otherwise } => {
                self.prescan_arm(*cond, st)
                    && self.prescan_arm(*then, st)
                    && otherwise.is_none_or(|e| self.prescan_arm(e, st))
            }
            Kind::Call { args, .. } => self.prescan_args(*args, st),
            Kind::DynCall { receiver, args, .. } => {
                self.prescan_arm(*receiver, st) && self.prescan_args(*args, st)
            }
            Kind::IndirectCall { callee, args } => {
                self.prescan_arm(*callee, st) && self.prescan_args(*args, st)
            }
            Kind::AddrOf(base) => {
                match self.nodes[base.0 as usize].kind {
                    Kind::Local(l) if !st.inner_map.contains_key(&l) => {
                        let r = OuterRoot::Local(l);
                        if !st.mutated_outer.contains(&r) {
                            st.mutated_outer.push(r);
                        }
                    }
                    Kind::Param(p) => {
                        let r = OuterRoot::Param(p);
                        if !st.mutated_outer.contains(&r) {
                            st.mutated_outer.push(r);
                        }
                    }
                    _ => {}
                }
                self.prescan_arm(*base, st)
            }
            Kind::Field { base, .. }
            | Kind::Element { base, .. }
            | Kind::Deref(base)
            | Kind::Not(base)
            | Kind::Is { value: base, .. }
            | Kind::Payload { value: base, .. }
            | Kind::IntAssume(base)
            | Kind::IntBase(base) => self.prescan_arm(*base, st),
            Kind::ArrayIndex { base, index } => {
                self.prescan_arm(*base, st) && self.prescan_arm(*index, st)
            }
            Kind::Compare { a, b, .. } => {
                self.prescan_arm(*a, st) && self.prescan_arm(*b, st)
            }
            Kind::Struct(items)
            | Kind::Tuple(items)
            | Kind::Array(items)
            | Kind::Variant { payload: items, .. } => {
                for &it in &self.items[items.as_usize_range()] {
                    if !self.prescan_arm(it, st) {
                        return false;
                    }
                }
                true
            }
            Kind::Assert { cond, msg, .. } => {
                self.prescan_arm(*cond, st) && msg.is_none_or(|m| self.prescan_arm(m, st))
            }
            Kind::Panic { msg } => msg.is_none_or(|m| self.prescan_arm(m, st)),
            Kind::MarkMoved(DropTarget::Local(l)) => st.inner_map.contains_key(l),
            Kind::Return(None) if st.enclosing_is_void => {
                st.ret_kind = ReturnKind::Void;
                true
            }
            Kind::Return(Some(v)) => {
                let Some(rty) = st.enclosing_valued_ret else {
                    return false;
                };
                st.ret_kind = ReturnKind::Valued(rty);
                self.prescan_arm(*v, st)
            }
            _ => false,
        }
    }

    fn prescan_args(&self, args: CoreRange, st: &mut PrescanState) -> bool {
        for a in &self.args[args.as_usize_range()] {
            match a {
                Arg::Value(v) => {
                    if !self.prescan_arm(*v, st) {
                        return false;
                    }
                }
                Arg::Place(p) => {
                    if !self.prescan_place(p, st) {
                        return false;
                    }
                }
                Arg::KnownType(_)
                | Arg::Type(_)
                | Arg::Const { .. }
                | Arg::DefaultConst(_)
                | Arg::ModeBind { .. }
                | Arg::ModeForward { .. } => {}
            }
        }
        true
    }

    fn prescan_place(&self, place: &Place, st: &mut PrescanState) -> bool {
        match place.root {
            Root::Local(l) => {
                if !st.inner_map.contains_key(&l) {
                    let r = OuterRoot::Local(l);
                    if !st.mutated_outer.contains(&r) {
                        st.mutated_outer.push(r);
                    }
                }
                true
            }
            Root::Param(p) => {
                let r = OuterRoot::Param(p);
                if !st.mutated_outer.contains(&r) {
                    st.mutated_outer.push(r);
                }
                true
            }
            Root::Global(_) => false,
            Root::Expr(e) => self.prescan_arm(e, st),
        }
    }

    fn alloc_slot(
        src: SlotSource,
        ty: TypeId,
        by_ref: bool,
        params: &mut SmallVec<[(TypeId, bool); 6]>,
        slots: &mut SmallVec<[SlotSource; 6]>,
    ) -> u16 {
        if let Some(pos) = slots.iter().position(|&s| s == src) {
            return pos as u16;
        }
        let idx = slots.len() as u16;
        slots.push(src);
        params.push((ty, by_ref));
        idx
    }

    fn outer_root_by_ref(&self, root: OuterRoot, mutated_outer: &[OuterRoot]) -> bool {
        if mutated_outer.contains(&root) {
            return true;
        }
        match root {
            OuterRoot::Param(p) => self
                .h
                .params
                .get(p as usize)
                .is_some_and(|hp| matches!(hp.mode, Mode::Inout | Mode::Out)),
            OuterRoot::Local(_) => false,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn canonicalize_node(
        &self,
        id: CoreId,
        inner_map: &FastMap<LocalId, u32>,
        inner_loop_map: &FastMap<LoopId, u32>,
        mutated_outer: &[OuterRoot],
        params: &mut SmallVec<[(TypeId, bool); 6]>,
        slots: &mut SmallVec<[SlotSource; 6]>,
        ops: &mut Vec<CanonOp>,
    ) -> Option<()> {
        let nd = &self.nodes[id.0 as usize];
        let ty = nd.ty;
        match &nd.kind {
            Kind::Unit => ops.push(CanonOp::Unit),
            Kind::Bool(b) => ops.push(CanonOp::Bool(*b)),
            Kind::Int(i) => ops.push(CanonOp::Int(*i, ty)),
            Kind::BigInt(nid) => ops.push(CanonOp::BigInt(*nid, ty)),
            Kind::Real(nid) => ops.push(CanonOp::Real(*nid, ty)),
            Kind::Fold { file, node } => ops.push(CanonOp::Fold(*file, *node, ty)),
            Kind::TraitHolds { file, node } => ops.push(CanonOp::TraitHolds(*file, *node, ty)),
            Kind::KeyPathOffset(_) => ops.push(CanonOp::KeyPathOffset(ty)),
            Kind::KeyPathInfo(_) => ops.push(CanonOp::KeyPathInfo(ty)),
            Kind::WitnessVTable { concrete, trait_ty } => {
                ops.push(CanonOp::WitnessVTable(*concrete, *trait_ty, ty));
            }
            Kind::WitnessMethod { concrete, trait_ty, name } => {
                ops.push(CanonOp::WitnessMethod(*concrete, *trait_ty, *name, ty));
            }
            Kind::WitnessFieldOffset { concrete, trait_ty, name } => {
                ops.push(CanonOp::WitnessFieldOffset(*concrete, *trait_ty, *name, ty));
            }
            Kind::WitnessLayout { concrete, align } => {
                ops.push(CanonOp::WitnessLayout(*concrete, *align, ty));
            }
            Kind::MemberDropThunk { drop_node } => ops.push(CanonOp::MemberDropThunk(*drop_node, ty)),
            Kind::DropFn { ty_node, target_ty } => ops.push(CanonOp::DropFn(*ty_node, *target_ty, ty)),
            Kind::TypeInfo { ty_node, target_ty } => {
                ops.push(CanonOp::TypeInfo(*ty_node, *target_ty, ty));
            }
            Kind::Bytes(_)
            | Kind::Const(
                CtValue::Bytes(_)
                | CtValue::WideInt(_)
                | CtValue::Float(_)
                | CtValue::Float128(_)
                | CtValue::Variant { .. }
                | CtValue::VariantOf { .. }
                | CtValue::Record(_)
                | CtValue::Tuple(_)
                | CtValue::SomeFn { .. }
                | CtValue::Array(_)
                | CtValue::Vector(_)
                | CtValue::Ptr(_)
                | CtValue::Member(_)
                | CtValue::Loc { .. }
                | CtValue::Type(_),
            ) => {
                let slot = Self::alloc_slot(SlotSource::ValueNode(id), ty, false, params, slots);
                ops.push(CanonOp::Param(slot, ty));
            }
            Kind::Const(CtValue::Int(i)) => ops.push(CanonOp::Int(*i, ty)),
            Kind::Const(CtValue::Bool(b)) => ops.push(CanonOp::Bool(*b)),
            Kind::Const(_) => return None,
            Kind::Local(l) => {
                if let Some(&idx) = inner_map.get(l) {
                    ops.push(CanonOp::Local(idx, ty));
                } else {
                    let by_ref = self.outer_root_by_ref(OuterRoot::Local(*l), mutated_outer);
                    let slot = Self::alloc_slot(SlotSource::OuterLocal(*l), ty, by_ref, params, slots);
                    ops.push(CanonOp::Param(slot, ty));
                }
            }
            Kind::Param(p) => {
                let by_ref = self.outer_root_by_ref(OuterRoot::Param(*p), mutated_outer);
                let slot = Self::alloc_slot(SlotSource::OuterParam(*p), ty, by_ref, params, slots);
                ops.push(CanonOp::Param(slot, ty));
            }
            // Abstract `outer.field_i` and `outer.*.field_i` directly into a field parameter so
            // fields of the same type share one outlined helper regardless of field name or struct layout!
            Kind::Field { base, name } => {
                let outer_root = match self.nodes[base.0 as usize].kind {
                    Kind::Local(l) if !inner_map.contains_key(&l) && !mutated_outer.contains(&OuterRoot::Local(l)) => {
                        Some((OuterRoot::Local(l), false))
                    }
                    Kind::Param(p) if !mutated_outer.contains(&OuterRoot::Param(p)) => {
                        Some((OuterRoot::Param(p), false))
                    }
                    Kind::Deref(ptr_base) => match self.nodes[ptr_base.0 as usize].kind {
                        Kind::Local(l) if !inner_map.contains_key(&l) => {
                            Some((OuterRoot::Local(l), true))
                        }
                        Kind::Param(p) => Some((OuterRoot::Param(p), true)),
                        _ => None,
                    },
                    _ => None,
                };
                if let Some((root, is_deref)) = outer_root {
                    let src = if is_deref {
                        SlotSource::OuterDerefField { root, field: *name, by_ref: false }
                    } else {
                        SlotSource::OuterField { root, field: *name, by_ref: false }
                    };
                    let slot = Self::alloc_slot(src, ty, false, params, slots);
                    ops.push(CanonOp::Param(slot, ty));
                } else {
                    ops.push(CanonOp::Field(*name, ty));
                    self.canonicalize_node(*base, inner_map, inner_loop_map, mutated_outer, params, slots, ops)?;
                }
            }
            Kind::Element { base, index } => {
                ops.push(CanonOp::Element(*index, ty));
                self.canonicalize_node(*base, inner_map, inner_loop_map, mutated_outer, params, slots, ops)?;
            }
            Kind::ArrayIndex { base, index } => {
                ops.push(CanonOp::ArrayIndex(ty));
                self.canonicalize_node(*base, inner_map, inner_loop_map, mutated_outer, params, slots, ops)?;
                self.canonicalize_node(*index, inner_map, inner_loop_map, mutated_outer, params, slots, ops)?;
            }
            Kind::Deref(base) => {
                ops.push(CanonOp::Deref(ty));
                self.canonicalize_node(*base, inner_map, inner_loop_map, mutated_outer, params, slots, ops)?;
            }
            Kind::AddrOf(base) => {
                ops.push(CanonOp::AddrOf(ty));
                // If taking the address of `outer.field_i` or `outer.*.field_i`, abstract the
                // field as an `inout` (by-ref) parameter so `&param` yields the exact field pointer.
                if let Kind::Field { base: fb, name } = self.nodes[base.0 as usize].kind {
                    let outer_root = match self.nodes[fb.0 as usize].kind {
                        Kind::Local(l) if !inner_map.contains_key(&l) => {
                            Some((OuterRoot::Local(l), false))
                        }
                        Kind::Param(p) => Some((OuterRoot::Param(p), false)),
                        Kind::Deref(ptr_base) => match self.nodes[ptr_base.0 as usize].kind {
                            Kind::Local(l) if !inner_map.contains_key(&l) => {
                                Some((OuterRoot::Local(l), true))
                            }
                            Kind::Param(p) => Some((OuterRoot::Param(p), true)),
                            _ => None,
                        },
                        _ => None,
                    };
                    if let Some((root, is_deref)) = outer_root {
                        let field_ty = self.nodes[base.0 as usize].ty;
                        let src = if is_deref {
                            SlotSource::OuterDerefField { root, field: name, by_ref: true }
                        } else {
                            SlotSource::OuterField { root, field: name, by_ref: true }
                        };
                        let slot = Self::alloc_slot(src, field_ty, true, params, slots);
                        ops.push(CanonOp::Param(slot, field_ty));
                        return Some(());
                    }
                }
                self.canonicalize_node(*base, inner_map, inner_loop_map, mutated_outer, params, slots, ops)?;
            }
            Kind::Not(base) => {
                ops.push(CanonOp::Not(ty));
                self.canonicalize_node(*base, inner_map, inner_loop_map, mutated_outer, params, slots, ops)?;
            }
            Kind::Compare { op, a, b } => {
                ops.push(CanonOp::Compare(*op as u8, ty));
                self.canonicalize_node(*a, inner_map, inner_loop_map, mutated_outer, params, slots, ops)?;
                self.canonicalize_node(*b, inner_map, inner_loop_map, mutated_outer, params, slots, ops)?;
            }
            Kind::Call { f, args } => {
                ops.push(CanonOp::Call(*f, args.len as usize, ty));
                self.canonicalize_args(*args, inner_map, inner_loop_map, mutated_outer, params, slots, ops)?;
            }
            Kind::DynCall { receiver, trait_entity, slot, args, .. } => {
                ops.push(CanonOp::DynCall(*trait_entity, *slot, args.len as usize, ty));
                self.canonicalize_node(*receiver, inner_map, inner_loop_map, mutated_outer, params, slots, ops)?;
                self.canonicalize_args(*args, inner_map, inner_loop_map, mutated_outer, params, slots, ops)?;
            }
            Kind::IndirectCall { callee, args } => {
                ops.push(CanonOp::IndirectCall(args.len as usize, ty));
                self.canonicalize_node(*callee, inner_map, inner_loop_map, mutated_outer, params, slots, ops)?;
                self.canonicalize_args(*args, inner_map, inner_loop_map, mutated_outer, params, slots, ops)?;
            }
            Kind::Block { stmts, value } => {
                ops.push(CanonOp::Block(stmts.len as usize, value.is_some(), ty));
                for &st in &self.items[stmts.as_usize_range()] {
                    self.canonicalize_node(st, inner_map, inner_loop_map, mutated_outer, params, slots, ops)?;
                }
                if let Some(v) = value {
                    self.canonicalize_node(*v, inner_map, inner_loop_map, mutated_outer, params, slots, ops)?;
                }
            }
            Kind::Scope { id: loop_id, body } => {
                let idx = *inner_loop_map.get(loop_id)?;
                ops.push(CanonOp::Scope(idx, ty));
                self.canonicalize_node(*body, inner_map, inner_loop_map, mutated_outer, params, slots, ops)?;
            }
            Kind::While { id: loop_id, cond, body, exits } => {
                let idx = *inner_loop_map.get(loop_id)?;
                ops.push(CanonOp::While(idx, cond.is_some(), *exits, ty));
                if let Some(c) = cond {
                    self.canonicalize_node(*c, inner_map, inner_loop_map, mutated_outer, params, slots, ops)?;
                }
                self.canonicalize_node(*body, inner_map, inner_loop_map, mutated_outer, params, slots, ops)?;
            }
            Kind::Counted { id: loop_id, var, start, end, step, inclusive, body, exits } => {
                let lidx = *inner_loop_map.get(loop_id)?;
                let vidx = *inner_map.get(var)?;
                ops.push(CanonOp::Counted(lidx, vidx, *step, *inclusive, *exits, ty));
                self.canonicalize_node(*start, inner_map, inner_loop_map, mutated_outer, params, slots, ops)?;
                self.canonicalize_node(*end, inner_map, inner_loop_map, mutated_outer, params, slots, ops)?;
                self.canonicalize_node(*body, inner_map, inner_loop_map, mutated_outer, params, slots, ops)?;
            }
            Kind::Ir { file, form, values, strict, .. } => {
                ops.push(CanonOp::Ir(*file, *form, values.len(), *strict, ty));
                for &(_, v) in values.iter() {
                    self.canonicalize_node(v, inner_map, inner_loop_map, mutated_outer, params, slots, ops)?;
                }
            }
            Kind::Union { field, value } => {
                ops.push(CanonOp::Union(*field, ty));
                self.canonicalize_node(*value, inner_map, inner_loop_map, mutated_outer, params, slots, ops)?;
            }
            Kind::ArrayElem { base, index } => {
                ops.push(CanonOp::ArrayElem(*index, ty));
                self.canonicalize_node(*base, inner_map, inner_loop_map, mutated_outer, params, slots, ops)?;
            }
            Kind::SliceFromArray { array, elem_ty, len } => {
                ops.push(CanonOp::SliceFromArray(array.is_some(), *elem_ty, *len, ty));
                if let Some(a) = array {
                    self.canonicalize_node(*a, inner_map, inner_loop_map, mutated_outer, params, slots, ops)?;
                }
            }
            Kind::VariadicSliceConcat { parts, elem_ty } => {
                let ps: SmallVec<[CoreId; 8]> = self.items[parts.start as usize..(parts.start + parts.len) as usize].iter().copied().collect();
                ops.push(CanonOp::VariadicSliceConcat(ps.len() as u32, *elem_ty, ty));
                for p in ps {
                    self.canonicalize_node(p, inner_map, inner_loop_map, mutated_outer, params, slots, ops)?;
                }
            }
            Kind::KeyPathGet { base, kp } => {
                ops.push(CanonOp::KeyPathGet(ty));
                self.canonicalize_node(*base, inner_map, inner_loop_map, mutated_outer, params, slots, ops)?;
                self.canonicalize_node(*kp, inner_map, inner_loop_map, mutated_outer, params, slots, ops)?;
            }
            Kind::KeyPathSet { place, kp, value } => {
                ops.push(CanonOp::KeyPathSet);
                self.canonicalize_place(place, inner_map, inner_loop_map, mutated_outer, params, slots, ops)?;
                self.canonicalize_node(*kp, inner_map, inner_loop_map, mutated_outer, params, slots, ops)?;
                self.canonicalize_node(*value, inner_map, inner_loop_map, mutated_outer, params, slots, ops)?;
            }
            Kind::MakeDyn { source, concrete, trait_entity, owned } => {
                let is_place = matches!(source, DynSource::Place(_));
                ops.push(CanonOp::MakeDyn(is_place, *concrete, *trait_entity, *owned, ty));
                match source {
                    DynSource::Value(v) => {
                        self.canonicalize_node(*v, inner_map, inner_loop_map, mutated_outer, params, slots, ops)?;
                    }
                    DynSource::Place(p) => {
                        self.canonicalize_place(p, inner_map, inner_loop_map, mutated_outer, params, slots, ops)?;
                    }
                }
            }
            Kind::DynField { receiver, trait_entity, slot } => {
                ops.push(CanonOp::DynField(*trait_entity, *slot, ty));
                self.canonicalize_node(*receiver, inner_map, inner_loop_map, mutated_outer, params, slots, ops)?;
            }
            Kind::VTableMeta { vtable, slot } => {
                ops.push(CanonOp::VTableMeta(*slot, ty));
                self.canonicalize_node(*vtable, inner_map, inner_loop_map, mutated_outer, params, slots, ops)?;
            }
            Kind::DynUpcast { .. } => return None,
            Kind::IntHolds { ty_node, val } => {
                ops.push(CanonOp::IntHolds(*ty_node, ty));
                self.canonicalize_node(*val, inner_map, inner_loop_map, mutated_outer, params, slots, ops)?;
            }
            Kind::TypeInfoField { ty_node, ty_expr, field } => {
                ops.push(CanonOp::TypeInfoField(*ty_node, ty_expr.is_some(), *field, ty));
                if let Some(e) = ty_expr {
                    self.canonicalize_node(*e, inner_map, inner_loop_map, mutated_outer, params, slots, ops)?;
                }
            }
            Kind::IfAlive { target: DropTarget::Local(l), body } => {
                let idx = *inner_map.get(l)?;
                ops.push(CanonOp::IfAlive(idx));
                self.canonicalize_node(*body, inner_map, inner_loop_map, mutated_outer, params, slots, ops)?;
            }
            Kind::Break { to, value } => {
                let idx = *inner_loop_map.get(to)?;
                ops.push(CanonOp::Break(idx, value.is_some()));
                if let Some(v) = value {
                    self.canonicalize_node(*v, inner_map, inner_loop_map, mutated_outer, params, slots, ops)?;
                }
            }
            Kind::Continue(to) => {
                let idx = *inner_loop_map.get(to)?;
                ops.push(CanonOp::Continue(idx));
            }
            Kind::Let { local, value } => {
                let idx = *inner_map.get(local)?;
                ops.push(CanonOp::Let(idx, self.locals[local.0 as usize].ty));
                self.canonicalize_node(*value, inner_map, inner_loop_map, mutated_outer, params, slots, ops)?;
            }
            Kind::Assign { place, value } => {
                ops.push(CanonOp::Assign);
                self.canonicalize_place(place, inner_map, inner_loop_map, mutated_outer, params, slots, ops)?;
                self.canonicalize_node(*value, inner_map, inner_loop_map, mutated_outer, params, slots, ops)?;
            }
            Kind::If { cond, then, otherwise } => {
                ops.push(CanonOp::If(otherwise.is_some(), ty));
                self.canonicalize_node(*cond, inner_map, inner_loop_map, mutated_outer, params, slots, ops)?;
                self.canonicalize_node(*then, inner_map, inner_loop_map, mutated_outer, params, slots, ops)?;
                if let Some(e) = otherwise {
                    self.canonicalize_node(*e, inner_map, inner_loop_map, mutated_outer, params, slots, ops)?;
                }
            }
            Kind::Struct(items) => {
                ops.push(CanonOp::Struct(items.len as usize, ty));
                for &it in &self.items[items.as_usize_range()] {
                    self.canonicalize_node(it, inner_map, inner_loop_map, mutated_outer, params, slots, ops)?;
                }
            }
            Kind::Tuple(items) => {
                ops.push(CanonOp::Tuple(items.len as usize, ty));
                for &it in &self.items[items.as_usize_range()] {
                    self.canonicalize_node(it, inner_map, inner_loop_map, mutated_outer, params, slots, ops)?;
                }
            }
            Kind::Array(items) => {
                ops.push(CanonOp::Array(items.len as usize, ty));
                for &it in &self.items[items.as_usize_range()] {
                    self.canonicalize_node(it, inner_map, inner_loop_map, mutated_outer, params, slots, ops)?;
                }
            }
            Kind::Variant { index, payload } => {
                ops.push(CanonOp::Variant(*index, payload.len as usize, ty));
                for &it in &self.items[payload.as_usize_range()] {
                    self.canonicalize_node(it, inner_map, inner_loop_map, mutated_outer, params, slots, ops)?;
                }
            }
            Kind::Is { value, index } => {
                ops.push(CanonOp::Is(*index));
                self.canonicalize_node(*value, inner_map, inner_loop_map, mutated_outer, params, slots, ops)?;
            }
            Kind::Payload { value, index, field } => {
                ops.push(CanonOp::Payload(*index, *field, ty));
                self.canonicalize_node(*value, inner_map, inner_loop_map, mutated_outer, params, slots, ops)?;
            }
            Kind::MarkMoved(DropTarget::Local(l)) => {
                let idx = *inner_map.get(l)?;
                ops.push(CanonOp::MarkMoved(idx));
            }
            Kind::Return(None) => ops.push(CanonOp::ReturnVoid),
            Kind::Return(Some(v)) => {
                ops.push(CanonOp::ReturnVal);
                self.canonicalize_node(*v, inner_map, inner_loop_map, mutated_outer, params, slots, ops)?;
            }
            Kind::Unreachable => ops.push(CanonOp::Unreachable),
            Kind::IntAssume(v) => {
                ops.push(CanonOp::IntAssume(ty));
                self.canonicalize_node(*v, inner_map, inner_loop_map, mutated_outer, params, slots, ops)?;
            }
            Kind::IntBase(v) => {
                ops.push(CanonOp::IntBase(ty));
                self.canonicalize_node(*v, inner_map, inner_loop_map, mutated_outer, params, slots, ops)?;
            }
            Kind::Assert { cond, msg, .. } => {
                ops.push(CanonOp::Assert(msg.is_some()));
                self.canonicalize_node(*cond, inner_map, inner_loop_map, mutated_outer, params, slots, ops)?;
                if let Some(m) = msg {
                    self.canonicalize_node(*m, inner_map, inner_loop_map, mutated_outer, params, slots, ops)?;
                }
            }
            Kind::Panic { msg } => {
                ops.push(CanonOp::Panic(msg.is_some()));
                if let Some(m) = msg {
                    self.canonicalize_node(*m, inner_map, inner_loop_map, mutated_outer, params, slots, ops)?;
                }
            }
            _ => return None,
        }
        Some(())
    }

    #[allow(clippy::too_many_arguments)]
    fn canonicalize_args(
        &self,
        args: CoreRange,
        inner_map: &FastMap<LocalId, u32>,
        inner_loop_map: &FastMap<LoopId, u32>,
        mutated_outer: &[OuterRoot],
        params: &mut SmallVec<[(TypeId, bool); 6]>,
        slots: &mut SmallVec<[SlotSource; 6]>,
        ops: &mut Vec<CanonOp>,
    ) -> Option<()> {
        for a in &self.args[args.as_usize_range()] {
            match a {
                Arg::Value(v) => {
                    ops.push(CanonOp::ArgValue);
                    self.canonicalize_node(*v, inner_map, inner_loop_map, mutated_outer, params, slots, ops)?;
                }
                Arg::Place(p) => {
                    ops.push(CanonOp::ArgPlace);
                    self.canonicalize_place(p, inner_map, inner_loop_map, mutated_outer, params, slots, ops)?;
                }
                Arg::KnownType(t) => ops.push(CanonOp::ArgKnownType(*t)),
                Arg::Type(nid) => ops.push(CanonOp::ArgType(*nid)),
                Arg::Const { file, node, ty, pre } => ops.push(CanonOp::ArgConst(*file, *node, *ty, *pre)),
                Arg::DefaultConst(i) => ops.push(CanonOp::ArgDefaultConst(*i)),
                Arg::ModeBind { binder, access } => {
                    ops.push(CanonOp::ArgModeBind(*binder, *access));
                }
                Arg::ModeForward { binder, caller_binder } => {
                    ops.push(CanonOp::ArgModeForward(*binder, *caller_binder));
                }
            }
        }
        Some(())
    }

    #[allow(clippy::too_many_arguments)]
    fn canonicalize_place(
        &self,
        place: &Place,
        inner_map: &FastMap<LocalId, u32>,
        inner_loop_map: &FastMap<LoopId, u32>,
        mutated_outer: &[OuterRoot],
        params: &mut SmallVec<[(TypeId, bool); 6]>,
        slots: &mut SmallVec<[SlotSource; 6]>,
        ops: &mut Vec<CanonOp>,
    ) -> Option<()> {
        let fields = &self.fields[place.fields.as_usize_range()];
        // Abstract single-field `inout` places (`&target.field_i` and `&place.*.field_i`) into a
        // direct `inout FieldTy` parameter so fields of the same type share one helper.
        if fields.len() == 1 {
            let outer_root = match place.root {
                Root::Local(l) if !inner_map.contains_key(&l) => Some((OuterRoot::Local(l), false)),
                Root::Param(p) => Some((OuterRoot::Param(p), false)),
                Root::Expr(e) => match self.nodes[e.0 as usize].kind {
                    Kind::Deref(ptr_base) => match self.nodes[ptr_base.0 as usize].kind {
                        Kind::Local(l) if !inner_map.contains_key(&l) => {
                            Some((OuterRoot::Local(l), true))
                        }
                        Kind::Param(p) => Some((OuterRoot::Param(p), true)),
                        _ => None,
                    },
                    _ => None,
                },
                _ => None,
            };
            if let Some((root, is_deref)) = outer_root
                && let Some(field_ty) = self.field_type(self.concrete_ty(place.ty), fields[0])
            {
                let src = if is_deref {
                    SlotSource::OuterDerefField { root, field: fields[0], by_ref: true }
                } else {
                    SlotSource::OuterField { root, field: fields[0], by_ref: true }
                };
                let slot = Self::alloc_slot(src, field_ty, true, params, slots);
                ops.push(CanonOp::PlaceRootParam(slot));
                return Some(());
            }
        }
        match place.root {
            Root::Local(l) => {
                if let Some(&idx) = inner_map.get(&l) {
                    ops.push(CanonOp::PlaceRootLocal(idx));
                } else {
                    let ty = self.locals[l.0 as usize].ty;
                    let slot = Self::alloc_slot(SlotSource::OuterLocal(l), ty, true, params, slots);
                    ops.push(CanonOp::PlaceRootParam(slot));
                }
            }
            Root::Param(p) => {
                let ty = self.h.params.get(p as usize)?.ty;
                let slot = Self::alloc_slot(SlotSource::OuterParam(p), ty, true, params, slots);
                ops.push(CanonOp::PlaceRootParam(slot));
            }
            Root::Expr(e) => {
                ops.push(CanonOp::PlaceRootExpr);
                self.canonicalize_node(e, inner_map, inner_loop_map, mutated_outer, params, slots, ops)?;
            }
            Root::Global(_) => return None,
        }
        for &f in fields {
            ops.push(CanonOp::PlaceField(f));
        }
        Some(())
    }

    /// Materializes a thin sibling [`ClosureBody`] (with `inline_hint = true`) for an outlined `#for` group.
    fn build_outlined_closure(&mut self, n: NodeId, tpl: &AnalyzedArm) -> Option<u32> {
        let mut child_locals: Vec<Local> = Vec::with_capacity(tpl.inner_locals.len());
        let mut inner_map: FastMap<LocalId, LocalId> = FastMap::default();
        for &(orig_l, lty) in &tpl.inner_locals {
            let new_l = LocalId(child_locals.len() as u32);
            inner_map.insert(orig_l, new_l);
            child_locals.push(Local {
                ty: lty,
                assigned: self.locals[orig_l.0 as usize].assigned,
                at: self.locals[orig_l.0 as usize].at,
                name: self.locals[orig_l.0 as usize].name,
            });
        }
        let mut loop_map: FastMap<LoopId, LoopId> = FastMap::default();
        for (idx, &orig_loop) in tpl.inner_loops.iter().enumerate() {
            loop_map.insert(orig_loop, LoopId(idx as u32));
        }
        let bool_ty = if tpl.ret_kind != ReturnKind::None {
            self.s
                .well_known
                .default_bool
                .and_then(|wk| match self.s.entities.header(wk) {
                    Some(crate::types::header::Header::Constant(CtValue::Type(t))) => Some(*t),
                    _ => None,
                })?
        } else {
            self.unit()
        };
        let ret_out_param = match tpl.ret_kind {
            ReturnKind::Valued(rty) => Some((1 + tpl.key.params.len() as u16, rty)),
            ReturnKind::None | ReturnKind::Void => None,
        };

        let mut ctx = CloneCtx {
            tpl,
            inner_map,
            loop_map,
            bool_ty,
            ret_out_param,
            nodes: Vec::with_capacity(tpl.key.ops.len() + 4),
            items: Vec::new(),
            args: Vec::new(),
            fields: Vec::new(),
        };

        let body_root = self.clone_arm_into_child(tpl.root, &mut ctx)?;

        let root = if tpl.ret_kind != ReturnKind::None {
            let false_node = ctx.push(Kind::Bool(false), bool_ty, n);
            let ret_false = ctx.push(Kind::Return(Some(false_node)), self.s.types.never(), n);
            let start = ctx.items.len() as u32;
            ctx.items.push(body_root);
            ctx.items.push(ret_false);
            ctx.push(
                Kind::Block { stmts: CoreRange { start, len: 2 }, value: None },
                self.s.types.never(),
                n,
            )
        } else {
            body_root
        };

        let mut child_body = Body {
            posts: Box::default(),
            contract: Box::default(),
            olds: Box::default(),
            measure: None,
            file: self.file,
            locals: child_locals,
            nodes: ctx.nodes,
            items: ctx.items,
            args: ctx.args,
            fields: ctx.fields,
            exp_locs: Vec::new(),
            closures: Vec::new(),
            ct_quotes: Vec::new(),
            ct_token_quotes: Vec::new(),
            ct_interps: Vec::new(),
            const_args: self.const_args.clone(),
            local_consts: Box::new([]),
            loop_hints: Box::new([]),
            call_tailcalls: Box::new([]),
            root,
            owned: Box::default(),
            copies: self.side.copies.as_slice().into(),
        };
        // Run last-use drop insertion on the outlined helper for any owned inner locals.
        let mut child_owned: SmallVec<[(DropTarget, TypeId); 4]> = SmallVec::new();
        for &(orig_l, lty) in &tpl.inner_locals {
            if self.owned_targets.iter().any(|&(t, _)| t == DropTarget::Local(orig_l))
                && let Some(&new_l) = ctx.inner_map.get(&orig_l)
            {
                child_owned.push((DropTarget::Local(new_l), lty));
            }
        }
        if !child_owned.is_empty() {
            let mut child_facts = super::drops::DropFacts::default();
            for &(orig_l, orig_from) in &self.drop_facts.moved {
                if let Some(&new_l) = ctx.inner_map.get(&orig_l) {
                    let mapped_from = match orig_from {
                        DropTarget::Local(fl) => ctx.inner_map.get(&fl).copied().map(DropTarget::Local),
                        DropTarget::Param(_) => None,
                    };
                    if let Some(mf) = mapped_from {
                        child_facts.moved.push((new_l, mf));
                    }
                }
            }
            let (owned, facts) = super::temporaries::own_temporaries(self.s, self.stages, &mut child_body, &child_owned, &child_facts);
            super::drops::insert_last_use_drops(self.s, &mut child_body, &owned, &facts);
        }
        let mut params_vec: Vec<TypeId> = tpl.key.params.iter().map(|&(t, _)| t).collect();
        let mut modes_vec: Vec<Mode> = tpl
            .key
            .params
            .iter()
            .map(|&(_, by_ref)| if by_ref { Mode::Inout } else { Mode::Default })
            .collect();
        if let ReturnKind::Valued(rty) = tpl.ret_kind {
            params_vec.push(rty);
            modes_vec.push(Mode::Out);
        }
        let result_ty = if tpl.ret_kind != ReturnKind::None { bool_ty } else { self.unit() };
        // Compute a cross-monomorphization deduplication key when the helper is completely
        // concrete (independent of the enclosing function's generic binders/modes).
        let can_cross_dedup = !self.s.types.has_param(result_ty)
            && params_vec.iter().all(|&t| !self.s.types.has_param(t))
            && child_body.nodes.iter().all(|nd| {
                !self.s.types.has_param(nd.ty)
                    && !matches!(
                        nd.kind,
                        Kind::Fold { .. }
                            | Kind::TraitHolds { .. }
                            | Kind::Ir { .. }
                            | Kind::KeyPathOffset(_)
            | Kind::KeyPathInfo(_)
                            | Kind::TypeInfoField { .. }
                            | Kind::TypeInfo { .. }
                            | Kind::DropFn { .. }
                            | Kind::MemberDropThunk { .. }
                    )
            })
            && child_body.args.iter().all(|a| {
                !matches!(
                    a,
                    Arg::Type(_)
                        | Arg::Const { .. }
                        | Arg::DefaultConst(_)
                        | Arg::ModeForward { .. }
                )
            });
        let outline_key = can_cross_dedup.then(|| {
            Arc::new(OutlineKey {
                file: self.file,
                contextless: self.h.contextless,
                key: tpl.key.clone(),
            })
        });
        let closure_idx = self.closures.len() as u32;
        self.closures.push(ClosureBody {
            at: n,
            params: params_vec.into_boxed_slice(),
            param_modes: modes_vec.into_boxed_slice(),
            result: result_ty,
            captures: Box::new([]),
            owned: false,
            escapes: false,
            consumes_captures: false,
            called_once: false,
            is_thin: true,
            contextless: self.h.contextless,
            inline_hint: true,
            outline_key,
            body: child_body,
        });
        Some(closure_idx)
    }

    fn clone_arm_into_child(&self, id: CoreId, ctx: &mut CloneCtx<'_>) -> Option<CoreId> {
        let nd = &self.nodes[id.0 as usize];
        let ty = nd.ty;
        let at = nd.at;
        let find_slot = |tpl: &AnalyzedArm, src: SlotSource| -> Option<u16> {
            tpl.slots.iter().position(|&s| s == src).map(|i| 1 + i as u16)
        };
        let kind = match &nd.kind {
            Kind::Unit => Kind::Unit,
            Kind::Bool(b) => Kind::Bool(*b),
            Kind::Int(i) => Kind::Int(*i),
            Kind::BigInt(nid) => Kind::BigInt(*nid),
            Kind::Real(nid) => Kind::Real(*nid),
            Kind::Fold { file, node } => Kind::Fold { file: *file, node: *node },
            Kind::TraitHolds { file, node } => Kind::TraitHolds { file: *file, node: *node },
            Kind::KeyPathOffset(kp) => Kind::KeyPathOffset(kp.clone()),
            Kind::KeyPathInfo(kp) => Kind::KeyPathInfo(kp.clone()),
            Kind::WitnessVTable { concrete, trait_ty } => {
                Kind::WitnessVTable { concrete: *concrete, trait_ty: *trait_ty }
            }
            Kind::WitnessMethod { concrete, trait_ty, name } => {
                Kind::WitnessMethod { concrete: *concrete, trait_ty: *trait_ty, name: *name }
            }
            Kind::WitnessFieldOffset { concrete, trait_ty, name } => {
                Kind::WitnessFieldOffset { concrete: *concrete, trait_ty: *trait_ty, name: *name }
            }
            Kind::WitnessLayout { concrete, align } => {
                Kind::WitnessLayout { concrete: *concrete, align: *align }
            }
            Kind::MemberDropThunk { drop_node } => Kind::MemberDropThunk { drop_node: *drop_node },
            Kind::DropFn { ty_node, target_ty } => {
                Kind::DropFn { ty_node: *ty_node, target_ty: *target_ty }
            }
            Kind::TypeInfo { ty_node, target_ty } => {
                Kind::TypeInfo { ty_node: *ty_node, target_ty: *target_ty }
            }
            Kind::Bytes(_)
            | Kind::Const(
                CtValue::Bytes(_)
                | CtValue::WideInt(_)
                | CtValue::Float(_)
                | CtValue::Float128(_)
                | CtValue::Variant { .. }
                | CtValue::VariantOf { .. }
                | CtValue::Record(_)
                | CtValue::Tuple(_)
                | CtValue::SomeFn { .. }
                | CtValue::Array(_)
                | CtValue::Vector(_)
                | CtValue::Ptr(_)
                | CtValue::Member(_)
                | CtValue::Loc { .. }
                | CtValue::Type(_),
            ) => {
                let p = find_slot(ctx.tpl, SlotSource::ValueNode(id))?;
                Kind::Param(p)
            }
            Kind::Const(v) => Kind::Const(v.clone()),
            Kind::Local(l) => {
                if let Some(&nl) = ctx.inner_map.get(l) {
                    Kind::Local(nl)
                } else {
                    Kind::Param(find_slot(ctx.tpl, SlotSource::OuterLocal(*l))?)
                }
            }
            Kind::Param(p) => Kind::Param(find_slot(ctx.tpl, SlotSource::OuterParam(*p))?),
            Kind::Field { base, name } => {
                let outer_root = match self.nodes[base.0 as usize].kind {
                    Kind::Local(l) if !ctx.inner_map.contains_key(&l) => {
                        Some((OuterRoot::Local(l), false))
                    }
                    Kind::Param(p) => Some((OuterRoot::Param(p), false)),
                    Kind::Deref(ptr_base) => match self.nodes[ptr_base.0 as usize].kind {
                        Kind::Local(l) if !ctx.inner_map.contains_key(&l) => {
                            Some((OuterRoot::Local(l), true))
                        }
                        Kind::Param(p) => Some((OuterRoot::Param(p), true)),
                        _ => None,
                    },
                    _ => None,
                };
                if let Some((root, is_deref)) = outer_root {
                    let src = if is_deref {
                        SlotSource::OuterDerefField { root, field: *name, by_ref: false }
                    } else {
                        SlotSource::OuterField { root, field: *name, by_ref: false }
                    };
                    if let Some(p) = find_slot(ctx.tpl, src) {
                        Kind::Param(p)
                    } else {
                        let b = self.clone_arm_into_child(*base, ctx)?;
                        Kind::Field { base: b, name: *name }
                    }
                } else {
                    let b = self.clone_arm_into_child(*base, ctx)?;
                    Kind::Field { base: b, name: *name }
                }
            }
            Kind::Element { base, index } => {
                let b = self.clone_arm_into_child(*base, ctx)?;
                Kind::Element { base: b, index: *index }
            }
            Kind::ArrayIndex { base, index } => {
                let b = self.clone_arm_into_child(*base, ctx)?;
                let i = self.clone_arm_into_child(*index, ctx)?;
                Kind::ArrayIndex { base: b, index: i }
            }
            Kind::Deref(base) => Kind::Deref(self.clone_arm_into_child(*base, ctx)?),
            Kind::AddrOf(base) => {
                if let Kind::Field { base: fb, name } = self.nodes[base.0 as usize].kind {
                    let outer_root = match self.nodes[fb.0 as usize].kind {
                        Kind::Local(l) if !ctx.inner_map.contains_key(&l) => {
                            Some((OuterRoot::Local(l), false))
                        }
                        Kind::Param(p) => Some((OuterRoot::Param(p), false)),
                        Kind::Deref(ptr_base) => match self.nodes[ptr_base.0 as usize].kind {
                            Kind::Local(l) if !ctx.inner_map.contains_key(&l) => {
                                Some((OuterRoot::Local(l), true))
                            }
                            Kind::Param(p) => Some((OuterRoot::Param(p), true)),
                            _ => None,
                        },
                        _ => None,
                    };
                    if let Some((root, is_deref)) = outer_root {
                        let src = if is_deref {
                            SlotSource::OuterDerefField { root, field: name, by_ref: true }
                        } else {
                            SlotSource::OuterField { root, field: name, by_ref: true }
                        };
                        if let Some(p) = find_slot(ctx.tpl, src) {
                            let field_ty = self.nodes[base.0 as usize].ty;
                            let p_node = ctx.push(Kind::Param(p), field_ty, at);
                            return Some(ctx.push(Kind::AddrOf(p_node), ty, at));
                        }
                    }
                }
                Kind::AddrOf(self.clone_arm_into_child(*base, ctx)?)
            }
            Kind::Not(base) => Kind::Not(self.clone_arm_into_child(*base, ctx)?),
            Kind::Compare { op, a, b } => {
                let ca = self.clone_arm_into_child(*a, ctx)?;
                let cb = self.clone_arm_into_child(*b, ctx)?;
                Kind::Compare { op: *op, a: ca, b: cb }
            }
            Kind::Call { f, args } => {
                let a = self.clone_args_into_child(*args, ctx)?;
                Kind::Call { f: *f, args: a }
            }
            Kind::DynCall { receiver, trait_entity, slot, args, outs } => {
                let r = self.clone_arm_into_child(*receiver, ctx)?;
                let a = self.clone_args_into_child(*args, ctx)?;
                Kind::DynCall { receiver: r, trait_entity: *trait_entity, slot: *slot, args: a, outs: *outs }
            }
            Kind::IndirectCall { callee, args } => {
                let c = self.clone_arm_into_child(*callee, ctx)?;
                let a = self.clone_args_into_child(*args, ctx)?;
                Kind::IndirectCall { callee: c, args: a }
            }
            Kind::Block { stmts, value } => {
                let mut cloned: SmallVec<[CoreId; 8]> = SmallVec::with_capacity(stmts.len as usize);
                for &st in &self.items[stmts.as_usize_range()] {
                    cloned.push(self.clone_arm_into_child(st, ctx)?);
                }
                let val = match value {
                    Some(v) => Some(self.clone_arm_into_child(*v, ctx)?),
                    None => None,
                };
                let start = ctx.items.len() as u32;
                ctx.items.extend_from_slice(&cloned);
                Kind::Block { stmts: CoreRange { start, len: cloned.len() as u32 }, value: val }
            }
            Kind::Scope { id: loop_id, body } => {
                let nloop = *ctx.loop_map.get(loop_id)?;
                let cb = self.clone_arm_into_child(*body, ctx)?;
                Kind::Scope { id: nloop, body: cb }
            }
            Kind::While { id: loop_id, cond, body, exits } => {
                let nloop = *ctx.loop_map.get(loop_id)?;
                let cc = match cond {
                    Some(c) => Some(self.clone_arm_into_child(*c, ctx)?),
                    None => None,
                };
                let cb = self.clone_arm_into_child(*body, ctx)?;
                Kind::While { id: nloop, cond: cc, body: cb, exits: *exits }
            }
            Kind::Counted { id: loop_id, var, start, end, step, inclusive, body, exits } => {
                let nloop = *ctx.loop_map.get(loop_id)?;
                let nvar = *ctx.inner_map.get(var)?;
                let cs = self.clone_arm_into_child(*start, ctx)?;
                let ce = self.clone_arm_into_child(*end, ctx)?;
                let cb = self.clone_arm_into_child(*body, ctx)?;
                Kind::Counted {
                    id: nloop,
                    var: nvar,
                    start: cs,
                    end: ce,
                    step: *step,
                    inclusive: *inclusive,
                    body: cb,
                    exits: *exits,
                }
            }
            Kind::Ir { file, form, values, types, attrs, spreads, strict } => {
                let mut cloned_vals: Vec<(IdentifierId, CoreId)> = Vec::with_capacity(values.len());
                for &(name, v) in values.iter() {
                    cloned_vals.push((name, self.clone_arm_into_child(v, ctx)?));
                }
                Kind::Ir {
                    file: *file,
                    form: *form,
                    values: cloned_vals.into_boxed_slice(),
                    types: types.clone(),
                    attrs: attrs.clone(),
                    spreads: spreads.clone(),
                    strict: *strict,
                }
            }
            Kind::Union { field, value } => {
                Kind::Union { field: *field, value: self.clone_arm_into_child(*value, ctx)? }
            }
            Kind::ArrayElem { base, index } => {
                Kind::ArrayElem { base: self.clone_arm_into_child(*base, ctx)?, index: *index }
            }
            Kind::SliceFromArray { array, elem_ty, len } => {
                let ca = match array {
                    Some(a) => Some(self.clone_arm_into_child(*a, ctx)?),
                    None => None,
                };
                Kind::SliceFromArray { array: ca, elem_ty: *elem_ty, len: *len }
            }
            Kind::VariadicSliceConcat { parts, elem_ty } => {
                let ps: SmallVec<[CoreId; 8]> = self.items[parts.start as usize..(parts.start + parts.len) as usize].iter().copied().collect();
                let mut cloned: SmallVec<[CoreId; 8]> = SmallVec::with_capacity(ps.len());
                for p in ps {
                    cloned.push(self.clone_arm_into_child(p, ctx)?);
                }
                let start = ctx.items.len() as u32;
                ctx.items.extend_from_slice(&cloned);
                let range = CoreRange { start, len: cloned.len() as u32 };
                Kind::VariadicSliceConcat { parts: range, elem_ty: *elem_ty }
            }
            Kind::KeyPathGet { base, kp } => Kind::KeyPathGet {
                base: self.clone_arm_into_child(*base, ctx)?,
                kp: self.clone_arm_into_child(*kp, ctx)?,
            },
            Kind::KeyPathSet { place, kp, value } => Kind::KeyPathSet {
                place: self.clone_place_into_child(place, ctx)?,
                kp: self.clone_arm_into_child(*kp, ctx)?,
                value: self.clone_arm_into_child(*value, ctx)?,
            },
            Kind::MakeDyn { source, concrete, trait_entity, owned } => {
                let cs = match source {
                    DynSource::Value(v) => DynSource::Value(self.clone_arm_into_child(*v, ctx)?),
                    DynSource::Place(p) => DynSource::Place(self.clone_place_into_child(p, ctx)?),
                };
                Kind::MakeDyn {
                    source: cs,
                    concrete: *concrete,
                    trait_entity: *trait_entity,
                    owned: *owned,
                }
            }
            Kind::DynField { receiver, trait_entity, slot } => Kind::DynField {
                receiver: self.clone_arm_into_child(*receiver, ctx)?,
                trait_entity: *trait_entity,
                slot: *slot,
            },
            Kind::VTableMeta { vtable, slot } => {
                Kind::VTableMeta { vtable: self.clone_arm_into_child(*vtable, ctx)?, slot: *slot }
            }
            Kind::DynUpcast { source, sub_trait, super_trait, slot } => Kind::DynUpcast {
                source: self.clone_arm_into_child(*source, ctx)?,
                sub_trait: *sub_trait,
                super_trait: *super_trait,
                slot: *slot,
            },
            Kind::IntHolds { ty_node, val } => {
                Kind::IntHolds { ty_node: *ty_node, val: self.clone_arm_into_child(*val, ctx)? }
            }
            Kind::TypeInfoField { ty_node, ty_expr, field } => {
                let ce = match ty_expr {
                    Some(e) => Some(self.clone_arm_into_child(*e, ctx)?),
                    None => None,
                };
                Kind::TypeInfoField { ty_node: *ty_node, ty_expr: ce, field: *field }
            }
            Kind::IfAlive { target: DropTarget::Local(l), body } => Kind::IfAlive {
                target: DropTarget::Local(*ctx.inner_map.get(l)?),
                body: self.clone_arm_into_child(*body, ctx)?,
            },
            Kind::Break { to, value } => {
                let nloop = *ctx.loop_map.get(to)?;
                let cv = match value {
                    Some(v) => Some(self.clone_arm_into_child(*v, ctx)?),
                    None => None,
                };
                Kind::Break { to: nloop, value: cv }
            }
            Kind::Continue(to) => Kind::Continue(*ctx.loop_map.get(to)?),
            Kind::Let { local, value } => {
                let nl = *ctx.inner_map.get(local)?;
                let v = self.clone_arm_into_child(*value, ctx)?;
                Kind::Let { local: nl, value: v }
            }
            Kind::Assign { place, value } => {
                let p = self.clone_place_into_child(place, ctx)?;
                let v = self.clone_arm_into_child(*value, ctx)?;
                Kind::Assign { place: p, value: v }
            }
            Kind::If { cond, then, otherwise } => {
                let c = self.clone_arm_into_child(*cond, ctx)?;
                let t = self.clone_arm_into_child(*then, ctx)?;
                let e = match otherwise {
                    Some(o) => Some(self.clone_arm_into_child(*o, ctx)?),
                    None => None,
                };
                Kind::If { cond: c, then: t, otherwise: e }
            }
            Kind::Struct(items) | Kind::Tuple(items) | Kind::Array(items) => {
                let mut cloned: SmallVec<[CoreId; 6]> = SmallVec::with_capacity(items.len as usize);
                for &it in &self.items[items.as_usize_range()] {
                    cloned.push(self.clone_arm_into_child(it, ctx)?);
                }
                let start = ctx.items.len() as u32;
                ctx.items.extend_from_slice(&cloned);
                let r = CoreRange { start, len: cloned.len() as u32 };
                match nd.kind {
                    Kind::Struct(_) => Kind::Struct(r),
                    Kind::Tuple(_) => Kind::Tuple(r),
                    _ => Kind::Array(r),
                }
            }
            Kind::Variant { index, payload } => {
                let mut cloned: SmallVec<[CoreId; 4]> =
                    SmallVec::with_capacity(payload.len as usize);
                for &it in &self.items[payload.as_usize_range()] {
                    cloned.push(self.clone_arm_into_child(it, ctx)?);
                }
                let start = ctx.items.len() as u32;
                ctx.items.extend_from_slice(&cloned);
                Kind::Variant {
                    index: *index,
                    payload: CoreRange { start, len: cloned.len() as u32 },
                }
            }
            Kind::Is { value, index } => {
                let v = self.clone_arm_into_child(*value, ctx)?;
                Kind::Is { value: v, index: *index }
            }
            Kind::Payload { value, index, field } => {
                let v = self.clone_arm_into_child(*value, ctx)?;
                Kind::Payload { value: v, index: *index, field: *field }
            }
            Kind::MarkMoved(DropTarget::Local(l)) => {
                Kind::MarkMoved(DropTarget::Local(*ctx.inner_map.get(l)?))
            }
            Kind::Return(None) => {
                let t_val = ctx.push(Kind::Bool(true), ctx.bool_ty, at);
                Kind::Return(Some(t_val))
            }
            Kind::Return(Some(v)) => {
                let (out_param, rty) = ctx.ret_out_param?;
                let cv = self.clone_arm_into_child(*v, ctx)?;
                let assign = ctx.push(
                    Kind::Assign {
                        place: Place {
                            root: Root::Param(out_param),
                            fields: CoreRange::EMPTY,
                            ty: rty,
                        },
                        value: cv,
                    },
                    self.unit(),
                    at,
                );
                let t_val = ctx.push(Kind::Bool(true), ctx.bool_ty, at);
                let ret = ctx.push(Kind::Return(Some(t_val)), self.s.types.never(), at);
                let start = ctx.items.len() as u32;
                ctx.items.push(assign);
                ctx.items.push(ret);
                Kind::Block { stmts: CoreRange { start, len: 2 }, value: None }
            }
            Kind::Unreachable => Kind::Unreachable,
            Kind::IntAssume(v) => Kind::IntAssume(self.clone_arm_into_child(*v, ctx)?),
            Kind::IntBase(v) => Kind::IntBase(self.clone_arm_into_child(*v, ctx)?),
            Kind::Assert { cond, msg, loc, labels, clause, stripped } => {
                let c = self.clone_arm_into_child(*cond, ctx)?;
                let m = match msg {
                    Some(mv) => Some(self.clone_arm_into_child(*mv, ctx)?),
                    None => None,
                };
                Kind::Assert { cond: c, msg: m, loc: *loc, labels: labels.clone(), clause: *clause, stripped: *stripped }
            }
            Kind::Panic { msg } => {
                let m = match msg {
                    Some(mv) => Some(self.clone_arm_into_child(*mv, ctx)?),
                    None => None,
                };
                Kind::Panic { msg: m }
            }
            _ => return None,
        };
        Some(ctx.push(kind, ty, at))
    }

    fn clone_args_into_child(
        &self,
        args: CoreRange,
        ctx: &mut CloneCtx<'_>,
    ) -> Option<CoreRange> {
        let mut cloned: SmallVec<[Arg; 6]> = SmallVec::with_capacity(args.len as usize);
        for a in &self.args[args.as_usize_range()] {
            match a {
                Arg::Value(v) => {
                    let cv = self.clone_arm_into_child(*v, ctx)?;
                    cloned.push(Arg::Value(cv));
                }
                Arg::Place(p) => {
                    let cp = self.clone_place_into_child(p, ctx)?;
                    cloned.push(Arg::Place(cp));
                }
                Arg::KnownType(t) => cloned.push(Arg::KnownType(*t)),
                Arg::Type(nid) => cloned.push(Arg::Type(*nid)),
                Arg::Const { file, node, ty, pre } => cloned.push(Arg::Const { file: *file, node: *node, ty: *ty, pre: *pre }),
                Arg::DefaultConst(i) => cloned.push(Arg::DefaultConst(*i)),
                Arg::ModeBind { binder, access } => {
                    cloned.push(Arg::ModeBind { binder: *binder, access: *access });
                }
                Arg::ModeForward { binder, caller_binder } => {
                    cloned.push(Arg::ModeForward {
                        binder: *binder,
                        caller_binder: *caller_binder,
                    });
                }
            }
        }
        let start = ctx.args.len() as u32;
        ctx.args.extend_from_slice(&cloned);
        Some(CoreRange { start, len: cloned.len() as u32 })
    }

    fn clone_place_into_child(&self, place: &Place, ctx: &mut CloneCtx<'_>) -> Option<Place> {
        let find_slot = |tpl: &AnalyzedArm, src: SlotSource| -> Option<u16> {
            tpl.slots.iter().position(|&s| s == src).map(|i| 1 + i as u16)
        };
        let fields = &self.fields[place.fields.as_usize_range()];
        if fields.len() == 1 {
            let outer_root = match place.root {
                Root::Local(l) if !ctx.inner_map.contains_key(&l) => Some((OuterRoot::Local(l), false)),
                Root::Param(p) => Some((OuterRoot::Param(p), false)),
                Root::Expr(e) => match self.nodes[e.0 as usize].kind {
                    Kind::Deref(ptr_base) => match self.nodes[ptr_base.0 as usize].kind {
                        Kind::Local(l) if !ctx.inner_map.contains_key(&l) => {
                            Some((OuterRoot::Local(l), true))
                        }
                        Kind::Param(p) => Some((OuterRoot::Param(p), true)),
                        _ => None,
                    },
                    _ => None,
                },
                _ => None,
            };
            if let Some((root, is_deref)) = outer_root {
                let src = if is_deref {
                    SlotSource::OuterDerefField { root, field: fields[0], by_ref: true }
                } else {
                    SlotSource::OuterField { root, field: fields[0], by_ref: true }
                };
                if let Some(p) = find_slot(ctx.tpl, src) {
                    let field_ty = self.field_type(self.concrete_ty(place.ty), fields[0])?;
                    return Some(Place {
                        root: Root::Param(p),
                        fields: CoreRange::EMPTY,
                        ty: field_ty,
                    });
                }
            }
        }
        let (root, ty) = match place.root {
            Root::Local(l) => {
                if let Some(&nl) = ctx.inner_map.get(&l) {
                    (Root::Local(nl), place.ty)
                } else {
                    (Root::Param(find_slot(ctx.tpl, SlotSource::OuterLocal(l))?), place.ty)
                }
            }
            Root::Param(p) => {
                (Root::Param(find_slot(ctx.tpl, SlotSource::OuterParam(p))?), place.ty)
            }
            Root::Global(g) => (Root::Global(g), place.ty),
            Root::Expr(e) => {
                let ce = self.clone_arm_into_child(e, ctx)?;
                (Root::Expr(ce), place.ty)
            }
        };
        let start = ctx.fields.len() as u32;
        ctx.fields.extend_from_slice(fields);
        Some(Place { root, fields: CoreRange { start, len: fields.len() as u32 }, ty })
    }
}

struct CloneCtx<'a> {
    tpl: &'a AnalyzedArm,
    inner_map: FastMap<LocalId, LocalId>,
    loop_map: FastMap<LoopId, LoopId>,
    bool_ty: TypeId,
    ret_out_param: Option<(u16, TypeId)>,
    nodes: Vec<Node>,
    items: Vec<CoreId>,
    args: Vec<Arg>,
    fields: Vec<IdentifierId>,
}

impl CloneCtx<'_> {
    #[inline]
    fn push(&mut self, kind: Kind, ty: TypeId, at: NodeId) -> CoreId {
        let cid = CoreId(self.nodes.len() as u32);
        self.nodes.push(Node { kind, ty, at });
        cid
    }
}
