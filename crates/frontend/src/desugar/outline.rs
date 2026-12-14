//! Automatic frontend `#for` type-keyed outlining.
//!
//! When an unrolled `#for` loop produces multiple structurally identical iterations (for example,
//! 12 `i64` fields and 12 `str` fields in a 48-field struct), each group of matching arms is
//! outlined into a single thin sibling [`ClosureBody`] stamped with `inline_hint = true`
//! (`inlinehint` in DIL/LLVM). This keeps DIL/MLIR compact and fast to compile while letting
//! LLVM decide when to inline the helper during AOT optimization.

use dark_lang_adt::map::FastMap;
use dark_lang_common::value_store::IdentifierId;
use smallvec::SmallVec;

use crate::comptime::value::CtValue;
use crate::ids::TypeId;
use crate::syntax::NodeId;
use crate::types::header::Mode;

use super::Desugarer;
use super::core::{
    Arg, Body, ClosureBody, CoreId, CoreRange, DropTarget, Kind, Local, LocalId, LoopId, Node, Place, Root,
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
    Field(IdentifierId, TypeId),
    Element(u32, TypeId),
    ArrayIndex(TypeId),
    Deref(TypeId),
    AddrOf(TypeId),
    Not(TypeId),
    Compare(u8, TypeId),
    Call(crate::ids::EntityId, usize, TypeId),
    DynCall(crate::ids::EntityId, u32, usize, TypeId),
    IndirectCall(usize, TypeId),
    Block(usize, bool, TypeId),
    Scope(u32, TypeId),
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
    Tuple(usize, TypeId),
    Array(usize, TypeId),
    Variant(u32, usize, TypeId),
    Is(u32),
    Payload(u32, u32, TypeId),
    ArgValue,
    ArgPlace,
    ArgType(NodeId),
    ArgKnownType(TypeId),
    ArgConst(NodeId, TypeId),
    ArgDefaultConst(u16),
    ArgModeBind(u16, u8),
    ArgModeForward(u16, u16),
    ReturnVoid,
    ReturnVal,
    MarkMoved(u32),
    Unreachable,
    IntAssume(TypeId),
    IntBase(TypeId),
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

        for members in groups {
            if members.len() < MIN_OUTLINE_GROUP {
                continue;
            }
            let template = &analyzed[members[0]];
            let Some(closure_idx) = self.build_outlined_closure(n, template) else {
                continue;
            };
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
            let ret_tmp = match ret_kind {
                ReturnKind::Valued(rty) => {
                    let lid = LocalId(self.locals.len() as u32);
                    self.locals.push(Local { ty: rty, assigned: true, at: n });
                    Some((lid, rty))
                }
                ReturnKind::None | ReturnKind::Void => None,
            };
            for &m_idx in &members {
                let arm = &analyzed[m_idx];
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
            | Kind::Bytes(_)
            | Kind::Local(_)
            | Kind::Param(_)
            | Kind::Unreachable => true,
            Kind::Const(v) => matches!(
                v,
                CtValue::Bytes(_)
                    | CtValue::Int(_)
                    | CtValue::Bool(_)
                    | CtValue::Variant { .. }
                    | CtValue::VariantOf { .. }
                    | CtValue::Record { .. }
                    | CtValue::Tuple(_)
            ),
            Kind::Let { local, value } => {
                // Do not outline arms with droppable inner locals (the drop pass does not run on outlined closures).
                let lty = self.concrete_ty(self.locals[local.0 as usize].ty);
                if !matches!(
                    crate::types::layout::needs_drop_of_ty(self.s, self.stages, lty),
                    Ok(false)
                ) {
                    return false;
                }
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
            Kind::Field { base, .. }
            | Kind::Element { base, .. }
            | Kind::Deref(base)
            | Kind::AddrOf(base)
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
            Kind::Bytes(_)
            | Kind::Const(
                CtValue::Bytes(_)
                | CtValue::Variant { .. }
                | CtValue::VariantOf { .. }
                | CtValue::Record { .. }
                | CtValue::Tuple(_),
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
            // Abstract `outer.field_i` directly into a field parameter so fields of the same type
            // share one outlined helper regardless of field name or struct layout!
            Kind::Field { base, name } => {
                let outer_root = match self.nodes[base.0 as usize].kind {
                    Kind::Local(l) if !inner_map.contains_key(&l) && !mutated_outer.contains(&OuterRoot::Local(l)) => {
                        Some(OuterRoot::Local(l))
                    }
                    Kind::Param(p) if !mutated_outer.contains(&OuterRoot::Param(p)) => Some(OuterRoot::Param(p)),
                    _ => None,
                };
                if let Some(root) = outer_root {
                    let slot = Self::alloc_slot(
                        SlotSource::OuterField { root, field: *name, by_ref: false },
                        ty,
                        false,
                        params,
                        slots,
                    );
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
            Kind::DynCall { receiver, trait_entity, slot, args } => {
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
                Arg::Const { node, ty } => ops.push(CanonOp::ArgConst(*node, *ty)),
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
        // Abstract single-field `inout` places (`&target.field_i`) into a direct `inout FieldTy`
        // parameter so fields of the same type share one helper regardless of field name.
        if fields.len() == 1 {
            let outer_root = match place.root {
                Root::Local(l) if !inner_map.contains_key(&l) => Some(OuterRoot::Local(l)),
                Root::Param(p) => Some(OuterRoot::Param(p)),
                _ => None,
            };
            if let Some(root) = outer_root
                && let Some(field_ty) = self.field_type(self.concrete_ty(place.ty), fields[0])
            {
                let slot = Self::alloc_slot(
                    SlotSource::OuterField { root, field: fields[0], by_ref: true },
                    field_ty,
                    true,
                    params,
                    slots,
                );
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

        let child_body = Body {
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
            local_consts: Box::new([]),
            loop_hints: Box::new([]),
            root,
        };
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
        let closure_idx = self.closures.len() as u32;
        self.closures.push(ClosureBody {
            at: n,
            params: params_vec.into_boxed_slice(),
            param_modes: modes_vec.into_boxed_slice(),
            result: if tpl.ret_kind != ReturnKind::None { bool_ty } else { self.unit() },
            captures: Box::new([]),
            is_thin: true,
            contextless: self.h.contextless,
            inline_hint: true,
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
            Kind::Bytes(_)
            | Kind::Const(
                CtValue::Bytes(_)
                | CtValue::Variant { .. }
                | CtValue::VariantOf { .. }
                | CtValue::Record { .. }
                | CtValue::Tuple(_),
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
                    Kind::Local(l) if !ctx.inner_map.contains_key(&l) => Some(OuterRoot::Local(l)),
                    Kind::Param(p) => Some(OuterRoot::Param(p)),
                    _ => None,
                };
                if let Some(root) = outer_root
                    && let Some(p) =
                        find_slot(ctx.tpl, SlotSource::OuterField { root, field: *name, by_ref: false })
                {
                    Kind::Param(p)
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
            Kind::AddrOf(base) => Kind::AddrOf(self.clone_arm_into_child(*base, ctx)?),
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
            Kind::DynCall { receiver, trait_entity, slot, args } => {
                let r = self.clone_arm_into_child(*receiver, ctx)?;
                let a = self.clone_args_into_child(*args, ctx)?;
                Kind::DynCall { receiver: r, trait_entity: *trait_entity, slot: *slot, args: a }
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
            Kind::Assert { cond, msg, loc, labels } => {
                let c = self.clone_arm_into_child(*cond, ctx)?;
                let m = match msg {
                    Some(mv) => Some(self.clone_arm_into_child(*mv, ctx)?),
                    None => None,
                };
                Kind::Assert { cond: c, msg: m, loc: *loc, labels: labels.clone() }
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
                Arg::Const { node, ty } => cloned.push(Arg::Const { node: *node, ty: *ty }),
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
                Root::Local(l) if !ctx.inner_map.contains_key(&l) => Some(OuterRoot::Local(l)),
                Root::Param(p) => Some(OuterRoot::Param(p)),
                _ => None,
            };
            if let Some(root) = outer_root
                && let Some(p) = find_slot(
                    ctx.tpl,
                    SlotSource::OuterField { root, field: fields[0], by_ref: true },
                )
            {
                let field_ty = self.field_type(self.concrete_ty(place.ty), fields[0])?;
                return Some(Place {
                    root: Root::Param(p),
                    fields: CoreRange::EMPTY,
                    ty: field_ty,
                });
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
