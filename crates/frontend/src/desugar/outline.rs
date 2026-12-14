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
    Arg, Body, ClosureBody, CoreId, CoreRange, Kind, Local, LocalId, Node, Place, Root,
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
    /// Per-iteration string/bytes literal (`m.name`, etc.) passed as a value argument.
    StringNode(CoreId),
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
    Let(u32, TypeId),
    Assign(usize),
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
    ArgKnownType(TypeId),
    ReturnVoid,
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
    /// Whether the arm contains `Kind::Return(None)` (void early return).
    has_void_return: bool,
}

#[derive(Clone, PartialEq, Eq, Hash)]
struct ArmKey {
    /// `(param_ty, is_by_ref)` for each parameter.
    params: SmallVec<[(TypeId, bool); 6]>,
    has_void_return: bool,
    ops: Vec<CanonOp>,
}

impl<'a> Desugarer<'a> {
    /// Inspects the desugared statements of an `ExpandedCode::Unrolled` `#for` loop and outlines
    /// any group of `>= MIN_OUTLINE_GROUP` structurally identical iterations into a shared thin
    /// [`ClosureBody`] with `inline_hint = true`.
    pub(super) fn try_outline_unrolled(&mut self, n: NodeId, stmts: &mut SmallVec<[CoreId; 8]>) {
        if stmts.len() < MIN_OUTLINE_GROUP {
            return;
        }
        let enclosing_is_void = self.h.result.is_none_or(|r| r == self.unit());
        let mut analyzed: SmallVec<[AnalyzedArm; 8]> = SmallVec::new();
        for (arm_idx, &arm_root) in stmts.iter().enumerate() {
            if let Some(a) = self.analyze_unrolled_arm(arm_idx, arm_root, enclosing_is_void) {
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
            let ret_ty = if template.has_void_return {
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
            let has_void_ret = template.has_void_return;
            for &m_idx in &members {
                let arm = &analyzed[m_idx];
                let mut call_args: SmallVec<[Arg; 6]> = SmallVec::with_capacity(arm.slots.len());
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
                        SlotSource::StringNode(cid) => {
                            call_args.push(Arg::Value(cid));
                        }
                    }
                }
                let args_range = self.push_args(&call_args);
                let call = self.node(
                    Kind::CallClosure { closure: closure_idx, args: args_range },
                    ret_ty,
                    n,
                );
                let replacement = if has_void_ret {
                    let ret_node = self.node(Kind::Return(None), self.s.types.never(), n);
                    self.node(
                        Kind::If { cond: call, then: ret_node, otherwise: None },
                        self.unit(),
                        n,
                    )
                } else {
                    call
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
    ) -> Option<AnalyzedArm> {
        let mut inner_locals: SmallVec<[(LocalId, TypeId); 4]> = SmallVec::new();
        let mut inner_map: FastMap<LocalId, u32> = FastMap::default();
        let mut mutated_outer: SmallVec<[OuterRoot; 4]> = SmallVec::new();
        let mut node_count = 0usize;
        let mut has_void_return = false;

        if !self.prescan_arm(
            root,
            enclosing_is_void,
            &mut inner_locals,
            &mut inner_map,
            &mut mutated_outer,
            &mut node_count,
            &mut has_void_return,
        ) {
            return None;
        }
        if node_count < MIN_OUTLINE_NODES {
            return None;
        }
        if has_void_return && self.s.well_known.default_bool.is_none() {
            return None;
        }

        let mut params: SmallVec<[(TypeId, bool); 6]> = SmallVec::new();
        let mut slots: SmallVec<[SlotSource; 6]> = SmallVec::new();
        let mut ops: Vec<CanonOp> = Vec::with_capacity(node_count);

        self.canonicalize_node(
            root,
            &inner_map,
            &mutated_outer,
            &mut params,
            &mut slots,
            &mut ops,
        )?;

        Some(AnalyzedArm {
            arm_idx,
            root,
            key: ArmKey { params, has_void_return, ops },
            slots,
            inner_locals,
            has_void_return,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn prescan_arm(
        &self,
        id: CoreId,
        enclosing_is_void: bool,
        inner_locals: &mut SmallVec<[(LocalId, TypeId); 4]>,
        inner_map: &mut FastMap<LocalId, u32>,
        mutated_outer: &mut SmallVec<[OuterRoot; 4]>,
        node_count: &mut usize,
        has_void_return: &mut bool,
    ) -> bool {
        *node_count += 1;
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
                CtValue::Bytes(_) | CtValue::Int(_) | CtValue::Bool(_)
            ),
            Kind::Let { local, value } => {
                if !inner_map.contains_key(local) {
                    let idx = inner_locals.len() as u32;
                    inner_map.insert(*local, idx);
                    inner_locals.push((*local, self.locals[local.0 as usize].ty));
                }
                self.prescan_arm(
                    *value,
                    enclosing_is_void,
                    inner_locals,
                    inner_map,
                    mutated_outer,
                    node_count,
                    has_void_return,
                )
            }
            Kind::Assign { place, value } => {
                self.prescan_place(
                    place,
                    enclosing_is_void,
                    inner_locals,
                    inner_map,
                    mutated_outer,
                    node_count,
                    has_void_return,
                ) && self.prescan_arm(
                    *value,
                    enclosing_is_void,
                    inner_locals,
                    inner_map,
                    mutated_outer,
                    node_count,
                    has_void_return,
                )
            }
            Kind::Block { stmts, value } => {
                for &st in &self.items[stmts.as_usize_range()] {
                    if !self.prescan_arm(
                        st,
                        enclosing_is_void,
                        inner_locals,
                        inner_map,
                        mutated_outer,
                        node_count,
                        has_void_return,
                    ) {
                        return false;
                    }
                }
                value.is_none_or(|v| {
                    self.prescan_arm(
                        v,
                        enclosing_is_void,
                        inner_locals,
                        inner_map,
                        mutated_outer,
                        node_count,
                        has_void_return,
                    )
                })
            }
            Kind::If { cond, then, otherwise } => {
                self.prescan_arm(
                    *cond,
                    enclosing_is_void,
                    inner_locals,
                    inner_map,
                    mutated_outer,
                    node_count,
                    has_void_return,
                ) && self.prescan_arm(
                    *then,
                    enclosing_is_void,
                    inner_locals,
                    inner_map,
                    mutated_outer,
                    node_count,
                    has_void_return,
                ) && otherwise.is_none_or(|e| {
                    self.prescan_arm(
                        e,
                        enclosing_is_void,
                        inner_locals,
                        inner_map,
                        mutated_outer,
                        node_count,
                        has_void_return,
                    )
                })
            }
            Kind::Call { args, .. } => self.prescan_args(
                *args,
                enclosing_is_void,
                inner_locals,
                inner_map,
                mutated_outer,
                node_count,
                has_void_return,
            ),
            Kind::DynCall { receiver, args, .. } => {
                self.prescan_arm(
                    *receiver,
                    enclosing_is_void,
                    inner_locals,
                    inner_map,
                    mutated_outer,
                    node_count,
                    has_void_return,
                ) && self.prescan_args(
                    *args,
                    enclosing_is_void,
                    inner_locals,
                    inner_map,
                    mutated_outer,
                    node_count,
                    has_void_return,
                )
            }
            Kind::IndirectCall { callee, args } => {
                self.prescan_arm(
                    *callee,
                    enclosing_is_void,
                    inner_locals,
                    inner_map,
                    mutated_outer,
                    node_count,
                    has_void_return,
                ) && self.prescan_args(
                    *args,
                    enclosing_is_void,
                    inner_locals,
                    inner_map,
                    mutated_outer,
                    node_count,
                    has_void_return,
                )
            }
            Kind::Field { base, .. }
            | Kind::Element { base, .. }
            | Kind::Deref(base)
            | Kind::AddrOf(base)
            | Kind::Not(base)
            | Kind::Is { value: base, .. }
            | Kind::Payload { value: base, .. }
            | Kind::IntAssume(base)
            | Kind::IntBase(base) => self.prescan_arm(
                *base,
                enclosing_is_void,
                inner_locals,
                inner_map,
                mutated_outer,
                node_count,
                has_void_return,
            ),
            Kind::ArrayIndex { base, index } => {
                self.prescan_arm(
                    *base,
                    enclosing_is_void,
                    inner_locals,
                    inner_map,
                    mutated_outer,
                    node_count,
                    has_void_return,
                ) && self.prescan_arm(
                    *index,
                    enclosing_is_void,
                    inner_locals,
                    inner_map,
                    mutated_outer,
                    node_count,
                    has_void_return,
                )
            }
            Kind::Compare { a, b, .. } => {
                self.prescan_arm(
                    *a,
                    enclosing_is_void,
                    inner_locals,
                    inner_map,
                    mutated_outer,
                    node_count,
                    has_void_return,
                ) && self.prescan_arm(
                    *b,
                    enclosing_is_void,
                    inner_locals,
                    inner_map,
                    mutated_outer,
                    node_count,
                    has_void_return,
                )
            }
            Kind::Struct(items)
            | Kind::Tuple(items)
            | Kind::Array(items)
            | Kind::Variant { payload: items, .. } => {
                for &it in &self.items[items.as_usize_range()] {
                    if !self.prescan_arm(
                        it,
                        enclosing_is_void,
                        inner_locals,
                        inner_map,
                        mutated_outer,
                        node_count,
                        has_void_return,
                    ) {
                        return false;
                    }
                }
                true
            }
            Kind::Assert { cond, msg, .. } => {
                self.prescan_arm(
                    *cond,
                    enclosing_is_void,
                    inner_locals,
                    inner_map,
                    mutated_outer,
                    node_count,
                    has_void_return,
                ) && msg.is_none_or(|m| {
                    self.prescan_arm(
                        m,
                        enclosing_is_void,
                        inner_locals,
                        inner_map,
                        mutated_outer,
                        node_count,
                        has_void_return,
                    )
                })
            }
            Kind::Panic { msg } => msg.is_none_or(|m| {
                self.prescan_arm(
                    m,
                    enclosing_is_void,
                    inner_locals,
                    inner_map,
                    mutated_outer,
                    node_count,
                    has_void_return,
                )
            }),
            Kind::Return(None) if enclosing_is_void => {
                *has_void_return = true;
                true
            }
            _ => false,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn prescan_args(
        &self,
        args: CoreRange,
        enclosing_is_void: bool,
        inner_locals: &mut SmallVec<[(LocalId, TypeId); 4]>,
        inner_map: &mut FastMap<LocalId, u32>,
        mutated_outer: &mut SmallVec<[OuterRoot; 4]>,
        node_count: &mut usize,
        has_void_return: &mut bool,
    ) -> bool {
        for a in &self.args[args.as_usize_range()] {
            match a {
                Arg::Value(v) => {
                    if !self.prescan_arm(
                        *v,
                        enclosing_is_void,
                        inner_locals,
                        inner_map,
                        mutated_outer,
                        node_count,
                        has_void_return,
                    ) {
                        return false;
                    }
                }
                Arg::Place(p) => {
                    if !self.prescan_place(
                        p,
                        enclosing_is_void,
                        inner_locals,
                        inner_map,
                        mutated_outer,
                        node_count,
                        has_void_return,
                    ) {
                        return false;
                    }
                }
                Arg::KnownType(_) => {}
                Arg::Type(_)
                | Arg::Const { .. }
                | Arg::DefaultConst(_)
                | Arg::ModeBind { .. }
                | Arg::ModeForward { .. } => return false,
            }
        }
        true
    }

    #[allow(clippy::too_many_arguments)]
    fn prescan_place(
        &self,
        place: &Place,
        enclosing_is_void: bool,
        inner_locals: &mut SmallVec<[(LocalId, TypeId); 4]>,
        inner_map: &mut FastMap<LocalId, u32>,
        mutated_outer: &mut SmallVec<[OuterRoot; 4]>,
        node_count: &mut usize,
        has_void_return: &mut bool,
    ) -> bool {
        match place.root {
            Root::Local(l) => {
                if !inner_map.contains_key(&l) {
                    let r = OuterRoot::Local(l);
                    if !mutated_outer.contains(&r) {
                        mutated_outer.push(r);
                    }
                }
                true
            }
            Root::Param(p) => {
                let r = OuterRoot::Param(p);
                if !mutated_outer.contains(&r) {
                    mutated_outer.push(r);
                }
                true
            }
            Root::Expr(e) => self.prescan_arm(
                e,
                enclosing_is_void,
                inner_locals,
                inner_map,
                mutated_outer,
                node_count,
                has_void_return,
            ),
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

    fn canonicalize_node(
        &self,
        id: CoreId,
        inner_map: &FastMap<LocalId, u32>,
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
            Kind::Bytes(_) | Kind::Const(CtValue::Bytes(_)) => {
                let slot = Self::alloc_slot(SlotSource::StringNode(id), ty, false, params, slots);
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
                    self.canonicalize_node(*base, inner_map, mutated_outer, params, slots, ops)?;
                }
            }
            Kind::Element { base, index } => {
                ops.push(CanonOp::Element(*index, ty));
                self.canonicalize_node(*base, inner_map, mutated_outer, params, slots, ops)?;
            }
            Kind::ArrayIndex { base, index } => {
                ops.push(CanonOp::ArrayIndex(ty));
                self.canonicalize_node(*base, inner_map, mutated_outer, params, slots, ops)?;
                self.canonicalize_node(*index, inner_map, mutated_outer, params, slots, ops)?;
            }
            Kind::Deref(base) => {
                ops.push(CanonOp::Deref(ty));
                self.canonicalize_node(*base, inner_map, mutated_outer, params, slots, ops)?;
            }
            Kind::AddrOf(base) => {
                ops.push(CanonOp::AddrOf(ty));
                self.canonicalize_node(*base, inner_map, mutated_outer, params, slots, ops)?;
            }
            Kind::Not(base) => {
                ops.push(CanonOp::Not(ty));
                self.canonicalize_node(*base, inner_map, mutated_outer, params, slots, ops)?;
            }
            Kind::Compare { op, a, b } => {
                ops.push(CanonOp::Compare(*op as u8, ty));
                self.canonicalize_node(*a, inner_map, mutated_outer, params, slots, ops)?;
                self.canonicalize_node(*b, inner_map, mutated_outer, params, slots, ops)?;
            }
            Kind::Call { f, args } => {
                ops.push(CanonOp::Call(*f, args.len as usize, ty));
                self.canonicalize_args(*args, inner_map, mutated_outer, params, slots, ops)?;
            }
            Kind::DynCall { receiver, trait_entity, slot, args } => {
                ops.push(CanonOp::DynCall(*trait_entity, *slot, args.len as usize, ty));
                self.canonicalize_node(*receiver, inner_map, mutated_outer, params, slots, ops)?;
                self.canonicalize_args(*args, inner_map, mutated_outer, params, slots, ops)?;
            }
            Kind::IndirectCall { callee, args } => {
                ops.push(CanonOp::IndirectCall(args.len as usize, ty));
                self.canonicalize_node(*callee, inner_map, mutated_outer, params, slots, ops)?;
                self.canonicalize_args(*args, inner_map, mutated_outer, params, slots, ops)?;
            }
            Kind::Block { stmts, value } => {
                ops.push(CanonOp::Block(stmts.len as usize, value.is_some(), ty));
                for &st in &self.items[stmts.as_usize_range()] {
                    self.canonicalize_node(st, inner_map, mutated_outer, params, slots, ops)?;
                }
                if let Some(v) = value {
                    self.canonicalize_node(*v, inner_map, mutated_outer, params, slots, ops)?;
                }
            }
            Kind::Let { local, value } => {
                let idx = *inner_map.get(local)?;
                ops.push(CanonOp::Let(idx, self.locals[local.0 as usize].ty));
                self.canonicalize_node(*value, inner_map, mutated_outer, params, slots, ops)?;
            }
            Kind::Assign { place, value } => {
                ops.push(CanonOp::Assign(place.fields.len as usize));
                self.canonicalize_place(place, inner_map, mutated_outer, params, slots, ops)?;
                self.canonicalize_node(*value, inner_map, mutated_outer, params, slots, ops)?;
            }
            Kind::If { cond, then, otherwise } => {
                ops.push(CanonOp::If(otherwise.is_some(), ty));
                self.canonicalize_node(*cond, inner_map, mutated_outer, params, slots, ops)?;
                self.canonicalize_node(*then, inner_map, mutated_outer, params, slots, ops)?;
                if let Some(e) = otherwise {
                    self.canonicalize_node(*e, inner_map, mutated_outer, params, slots, ops)?;
                }
            }
            Kind::Struct(items) => {
                ops.push(CanonOp::Struct(items.len as usize, ty));
                for &it in &self.items[items.as_usize_range()] {
                    self.canonicalize_node(it, inner_map, mutated_outer, params, slots, ops)?;
                }
            }
            Kind::Tuple(items) => {
                ops.push(CanonOp::Tuple(items.len as usize, ty));
                for &it in &self.items[items.as_usize_range()] {
                    self.canonicalize_node(it, inner_map, mutated_outer, params, slots, ops)?;
                }
            }
            Kind::Array(items) => {
                ops.push(CanonOp::Array(items.len as usize, ty));
                for &it in &self.items[items.as_usize_range()] {
                    self.canonicalize_node(it, inner_map, mutated_outer, params, slots, ops)?;
                }
            }
            Kind::Variant { index, payload } => {
                ops.push(CanonOp::Variant(*index, payload.len as usize, ty));
                for &it in &self.items[payload.as_usize_range()] {
                    self.canonicalize_node(it, inner_map, mutated_outer, params, slots, ops)?;
                }
            }
            Kind::Is { value, index } => {
                ops.push(CanonOp::Is(*index));
                self.canonicalize_node(*value, inner_map, mutated_outer, params, slots, ops)?;
            }
            Kind::Payload { value, index, field } => {
                ops.push(CanonOp::Payload(*index, *field, ty));
                self.canonicalize_node(*value, inner_map, mutated_outer, params, slots, ops)?;
            }
            Kind::Return(None) => ops.push(CanonOp::ReturnVoid),
            Kind::Unreachable => ops.push(CanonOp::Unreachable),
            Kind::IntAssume(v) => {
                ops.push(CanonOp::IntAssume(ty));
                self.canonicalize_node(*v, inner_map, mutated_outer, params, slots, ops)?;
            }
            Kind::IntBase(v) => {
                ops.push(CanonOp::IntBase(ty));
                self.canonicalize_node(*v, inner_map, mutated_outer, params, slots, ops)?;
            }
            Kind::Assert { cond, msg, .. } => {
                ops.push(CanonOp::Assert(msg.is_some()));
                self.canonicalize_node(*cond, inner_map, mutated_outer, params, slots, ops)?;
                if let Some(m) = msg {
                    self.canonicalize_node(*m, inner_map, mutated_outer, params, slots, ops)?;
                }
            }
            Kind::Panic { msg } => {
                ops.push(CanonOp::Panic(msg.is_some()));
                if let Some(m) = msg {
                    self.canonicalize_node(*m, inner_map, mutated_outer, params, slots, ops)?;
                }
            }
            _ => return None,
        }
        Some(())
    }

    fn canonicalize_args(
        &self,
        args: CoreRange,
        inner_map: &FastMap<LocalId, u32>,
        mutated_outer: &[OuterRoot],
        params: &mut SmallVec<[(TypeId, bool); 6]>,
        slots: &mut SmallVec<[SlotSource; 6]>,
        ops: &mut Vec<CanonOp>,
    ) -> Option<()> {
        for a in &self.args[args.as_usize_range()] {
            match a {
                Arg::Value(v) => {
                    ops.push(CanonOp::ArgValue);
                    self.canonicalize_node(*v, inner_map, mutated_outer, params, slots, ops)?;
                }
                Arg::Place(p) => {
                    ops.push(CanonOp::ArgPlace);
                    self.canonicalize_place(p, inner_map, mutated_outer, params, slots, ops)?;
                }
                Arg::KnownType(t) => ops.push(CanonOp::ArgKnownType(*t)),
                Arg::Type(_)
                | Arg::Const { .. }
                | Arg::DefaultConst(_)
                | Arg::ModeBind { .. }
                | Arg::ModeForward { .. } => return None,
            }
        }
        Some(())
    }

    fn canonicalize_place(
        &self,
        place: &Place,
        inner_map: &FastMap<LocalId, u32>,
        mutated_outer: &[OuterRoot],
        params: &mut SmallVec<[(TypeId, bool); 6]>,
        slots: &mut SmallVec<[SlotSource; 6]>,
        ops: &mut Vec<CanonOp>,
    ) -> Option<()> {
        let fields = &self.fields[place.fields.as_usize_range()];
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
                self.canonicalize_node(e, inner_map, mutated_outer, params, slots, ops)?;
            }
        }
        for &f in fields {
            ops.push(CanonOp::PlaceField(f));
        }
        Some(())
    }

    /// Materializes a thin sibling [`ClosureBody`] (with `inline_hint = true`) for an outlined `#for` group.
    fn build_outlined_closure(&mut self, n: NodeId, tpl: &AnalyzedArm) -> Option<u32> {
        let mut child_nodes: Vec<Node> = Vec::with_capacity(tpl.key.ops.len() + 2);
        let mut child_items: Vec<CoreId> = Vec::new();
        let mut child_args: Vec<Arg> = Vec::new();
        let mut child_fields: Vec<IdentifierId> = Vec::new();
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
        let bool_ty = if tpl.has_void_return {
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

        let body_root = self.clone_arm_into_child(
            tpl.root,
            tpl,
            &inner_map,
            bool_ty,
            &mut child_nodes,
            &mut child_items,
            &mut child_args,
            &mut child_fields,
        )?;

        let root = if tpl.has_void_return {
            let false_node = CoreId(child_nodes.len() as u32);
            child_nodes.push(Node { kind: Kind::Bool(false), ty: bool_ty, at: n });
            let start = child_items.len() as u32;
            child_items.push(body_root);
            let stmts = CoreRange { start, len: 1 };
            let blk = CoreId(child_nodes.len() as u32);
            child_nodes.push(Node {
                kind: Kind::Block { stmts, value: Some(false_node) },
                ty: bool_ty,
                at: n,
            });
            blk
        } else {
            body_root
        };

        let child_body = Body {
            file: self.file,
            locals: child_locals,
            nodes: child_nodes,
            items: child_items,
            args: child_args,
            fields: child_fields,
            exp_locs: Vec::new(),
            closures: Vec::new(),
            ct_quotes: Vec::new(),
            ct_token_quotes: Vec::new(),
            ct_interps: Vec::new(),
            local_consts: Box::new([]),
            loop_hints: Box::new([]),
            root,
        };
        let params: Box<[TypeId]> = tpl.key.params.iter().map(|&(t, _)| t).collect();
        let param_modes: Box<[Mode]> = tpl
            .key
            .params
            .iter()
            .map(|&(_, by_ref)| if by_ref { Mode::Inout } else { Mode::Default })
            .collect();
        let closure_idx = self.closures.len() as u32;
        self.closures.push(ClosureBody {
            at: n,
            params,
            param_modes,
            result: if tpl.has_void_return { bool_ty } else { self.unit() },
            captures: Box::new([]),
            is_thin: true,
            contextless: self.h.contextless,
            inline_hint: true,
            body: child_body,
        });
        Some(closure_idx)
    }

    #[allow(clippy::too_many_arguments)]
    fn clone_arm_into_child(
        &self,
        id: CoreId,
        tpl: &AnalyzedArm,
        inner_map: &FastMap<LocalId, LocalId>,
        bool_ty: TypeId,
        out_nodes: &mut Vec<Node>,
        out_items: &mut Vec<CoreId>,
        out_args: &mut Vec<Arg>,
        out_fields: &mut Vec<IdentifierId>,
    ) -> Option<CoreId> {
        let nd = &self.nodes[id.0 as usize];
        let ty = nd.ty;
        let at = nd.at;
        let push = |out: &mut Vec<Node>, kind: Kind, ty: TypeId| -> CoreId {
            let cid = CoreId(out.len() as u32);
            out.push(Node { kind, ty, at });
            cid
        };
        let find_slot = |src: SlotSource| -> Option<u16> {
            tpl.slots.iter().position(|&s| s == src).map(|i| 1 + i as u16)
        };
        let kind = match &nd.kind {
            Kind::Unit => Kind::Unit,
            Kind::Bool(b) => Kind::Bool(*b),
            Kind::Int(i) => Kind::Int(*i),
            Kind::Bytes(_) | Kind::Const(CtValue::Bytes(_)) => {
                let p = find_slot(SlotSource::StringNode(id))?;
                Kind::Param(p)
            }
            Kind::Const(v) => Kind::Const(v.clone()),
            Kind::Local(l) => {
                if let Some(&nl) = inner_map.get(l) {
                    Kind::Local(nl)
                } else {
                    Kind::Param(find_slot(SlotSource::OuterLocal(*l))?)
                }
            }
            Kind::Param(p) => Kind::Param(find_slot(SlotSource::OuterParam(*p))?),
            Kind::Field { base, name } => {
                let outer_root = match self.nodes[base.0 as usize].kind {
                    Kind::Local(l) if !inner_map.contains_key(&l) => Some(OuterRoot::Local(l)),
                    Kind::Param(p) => Some(OuterRoot::Param(p)),
                    _ => None,
                };
                if let Some(root) = outer_root
                    && let Some(p) = find_slot(SlotSource::OuterField { root, field: *name, by_ref: false })
                {
                    Kind::Param(p)
                } else {
                    let b = self.clone_arm_into_child(*base, tpl, inner_map, bool_ty, out_nodes, out_items, out_args, out_fields)?;
                    Kind::Field { base: b, name: *name }
                }
            }
            Kind::Element { base, index } => {
                let b = self.clone_arm_into_child(*base, tpl, inner_map, bool_ty, out_nodes, out_items, out_args, out_fields)?;
                Kind::Element { base: b, index: *index }
            }
            Kind::ArrayIndex { base, index } => {
                let b = self.clone_arm_into_child(*base, tpl, inner_map, bool_ty, out_nodes, out_items, out_args, out_fields)?;
                let i = self.clone_arm_into_child(*index, tpl, inner_map, bool_ty, out_nodes, out_items, out_args, out_fields)?;
                Kind::ArrayIndex { base: b, index: i }
            }
            Kind::Deref(base) => {
                let b = self.clone_arm_into_child(*base, tpl, inner_map, bool_ty, out_nodes, out_items, out_args, out_fields)?;
                Kind::Deref(b)
            }
            Kind::AddrOf(base) => {
                let b = self.clone_arm_into_child(*base, tpl, inner_map, bool_ty, out_nodes, out_items, out_args, out_fields)?;
                Kind::AddrOf(b)
            }
            Kind::Not(base) => {
                let b = self.clone_arm_into_child(*base, tpl, inner_map, bool_ty, out_nodes, out_items, out_args, out_fields)?;
                Kind::Not(b)
            }
            Kind::Compare { op, a, b } => {
                let ca = self.clone_arm_into_child(*a, tpl, inner_map, bool_ty, out_nodes, out_items, out_args, out_fields)?;
                let cb = self.clone_arm_into_child(*b, tpl, inner_map, bool_ty, out_nodes, out_items, out_args, out_fields)?;
                Kind::Compare { op: *op, a: ca, b: cb }
            }
            Kind::Call { f, args } => {
                let a = self.clone_args_into_child(*args, tpl, inner_map, bool_ty, out_nodes, out_items, out_args, out_fields)?;
                Kind::Call { f: *f, args: a }
            }
            Kind::DynCall { receiver, trait_entity, slot, args } => {
                let r = self.clone_arm_into_child(*receiver, tpl, inner_map, bool_ty, out_nodes, out_items, out_args, out_fields)?;
                let a = self.clone_args_into_child(*args, tpl, inner_map, bool_ty, out_nodes, out_items, out_args, out_fields)?;
                Kind::DynCall { receiver: r, trait_entity: *trait_entity, slot: *slot, args: a }
            }
            Kind::IndirectCall { callee, args } => {
                let c = self.clone_arm_into_child(*callee, tpl, inner_map, bool_ty, out_nodes, out_items, out_args, out_fields)?;
                let a = self.clone_args_into_child(*args, tpl, inner_map, bool_ty, out_nodes, out_items, out_args, out_fields)?;
                Kind::IndirectCall { callee: c, args: a }
            }
            Kind::Block { stmts, value } => {
                let mut cloned: SmallVec<[CoreId; 8]> = SmallVec::with_capacity(stmts.len as usize);
                for &st in &self.items[stmts.as_usize_range()] {
                    cloned.push(self.clone_arm_into_child(st, tpl, inner_map, bool_ty, out_nodes, out_items, out_args, out_fields)?);
                }
                let val = match value {
                    Some(v) => Some(self.clone_arm_into_child(*v, tpl, inner_map, bool_ty, out_nodes, out_items, out_args, out_fields)?),
                    None => None,
                };
                let start = out_items.len() as u32;
                out_items.extend_from_slice(&cloned);
                Kind::Block { stmts: CoreRange { start, len: cloned.len() as u32 }, value: val }
            }
            Kind::Let { local, value } => {
                let nl = *inner_map.get(local)?;
                let v = self.clone_arm_into_child(*value, tpl, inner_map, bool_ty, out_nodes, out_items, out_args, out_fields)?;
                Kind::Let { local: nl, value: v }
            }
            Kind::Assign { place, value } => {
                let p = self.clone_place_into_child(place, tpl, inner_map, bool_ty, out_nodes, out_items, out_args, out_fields)?;
                let v = self.clone_arm_into_child(*value, tpl, inner_map, bool_ty, out_nodes, out_items, out_args, out_fields)?;
                Kind::Assign { place: p, value: v }
            }
            Kind::If { cond, then, otherwise } => {
                let c = self.clone_arm_into_child(*cond, tpl, inner_map, bool_ty, out_nodes, out_items, out_args, out_fields)?;
                let t = self.clone_arm_into_child(*then, tpl, inner_map, bool_ty, out_nodes, out_items, out_args, out_fields)?;
                let e = match otherwise {
                    Some(o) => Some(self.clone_arm_into_child(*o, tpl, inner_map, bool_ty, out_nodes, out_items, out_args, out_fields)?),
                    None => None,
                };
                Kind::If { cond: c, then: t, otherwise: e }
            }
            Kind::Struct(items) | Kind::Tuple(items) | Kind::Array(items) => {
                let mut cloned: SmallVec<[CoreId; 6]> = SmallVec::with_capacity(items.len as usize);
                for &it in &self.items[items.as_usize_range()] {
                    cloned.push(self.clone_arm_into_child(it, tpl, inner_map, bool_ty, out_nodes, out_items, out_args, out_fields)?);
                }
                let start = out_items.len() as u32;
                out_items.extend_from_slice(&cloned);
                let r = CoreRange { start, len: cloned.len() as u32 };
                match nd.kind {
                    Kind::Struct(_) => Kind::Struct(r),
                    Kind::Tuple(_) => Kind::Tuple(r),
                    _ => Kind::Array(r),
                }
            }
            Kind::Variant { index, payload } => {
                let mut cloned: SmallVec<[CoreId; 4]> = SmallVec::with_capacity(payload.len as usize);
                for &it in &self.items[payload.as_usize_range()] {
                    cloned.push(self.clone_arm_into_child(it, tpl, inner_map, bool_ty, out_nodes, out_items, out_args, out_fields)?);
                }
                let start = out_items.len() as u32;
                out_items.extend_from_slice(&cloned);
                Kind::Variant { index: *index, payload: CoreRange { start, len: cloned.len() as u32 } }
            }
            Kind::Is { value, index } => {
                let v = self.clone_arm_into_child(*value, tpl, inner_map, bool_ty, out_nodes, out_items, out_args, out_fields)?;
                Kind::Is { value: v, index: *index }
            }
            Kind::Payload { value, index, field } => {
                let v = self.clone_arm_into_child(*value, tpl, inner_map, bool_ty, out_nodes, out_items, out_args, out_fields)?;
                Kind::Payload { value: v, index: *index, field: *field }
            }
            Kind::Return(None) => {
                let t_val = push(out_nodes, Kind::Bool(true), bool_ty);
                Kind::Return(Some(t_val))
            }
            Kind::Unreachable => Kind::Unreachable,
            Kind::IntAssume(v) => {
                let cv = self.clone_arm_into_child(*v, tpl, inner_map, bool_ty, out_nodes, out_items, out_args, out_fields)?;
                Kind::IntAssume(cv)
            }
            Kind::IntBase(v) => {
                let cv = self.clone_arm_into_child(*v, tpl, inner_map, bool_ty, out_nodes, out_items, out_args, out_fields)?;
                Kind::IntBase(cv)
            }
            Kind::Assert { cond, msg, loc, labels } => {
                let c = self.clone_arm_into_child(*cond, tpl, inner_map, bool_ty, out_nodes, out_items, out_args, out_fields)?;
                let m = match msg {
                    Some(mv) => Some(self.clone_arm_into_child(*mv, tpl, inner_map, bool_ty, out_nodes, out_items, out_args, out_fields)?),
                    None => None,
                };
                Kind::Assert { cond: c, msg: m, loc: *loc, labels: labels.clone() }
            }
            Kind::Panic { msg } => {
                let m = match msg {
                    Some(mv) => Some(self.clone_arm_into_child(*mv, tpl, inner_map, bool_ty, out_nodes, out_items, out_args, out_fields)?),
                    None => None,
                };
                Kind::Panic { msg: m }
            }
            _ => return None,
        };
        Some(push(out_nodes, kind, ty))
    }

    #[allow(clippy::too_many_arguments)]
    fn clone_args_into_child(
        &self,
        args: CoreRange,
        tpl: &AnalyzedArm,
        inner_map: &FastMap<LocalId, LocalId>,
        bool_ty: TypeId,
        out_nodes: &mut Vec<Node>,
        out_items: &mut Vec<CoreId>,
        out_args: &mut Vec<Arg>,
        out_fields: &mut Vec<IdentifierId>,
    ) -> Option<CoreRange> {
        let mut cloned: SmallVec<[Arg; 6]> = SmallVec::with_capacity(args.len as usize);
        for a in &self.args[args.as_usize_range()] {
            match a {
                Arg::Value(v) => {
                    let cv = self.clone_arm_into_child(*v, tpl, inner_map, bool_ty, out_nodes, out_items, out_args, out_fields)?;
                    cloned.push(Arg::Value(cv));
                }
                Arg::Place(p) => {
                    let cp = self.clone_place_into_child(p, tpl, inner_map, bool_ty, out_nodes, out_items, out_args, out_fields)?;
                    cloned.push(Arg::Place(cp));
                }
                Arg::KnownType(t) => cloned.push(Arg::KnownType(*t)),
                Arg::Type(_)
                | Arg::Const { .. }
                | Arg::DefaultConst(_)
                | Arg::ModeBind { .. }
                | Arg::ModeForward { .. } => return None,
            }
        }
        let start = out_args.len() as u32;
        out_args.extend_from_slice(&cloned);
        Some(CoreRange { start, len: cloned.len() as u32 })
    }

    #[allow(clippy::too_many_arguments)]
    fn clone_place_into_child(
        &self,
        place: &Place,
        tpl: &AnalyzedArm,
        inner_map: &FastMap<LocalId, LocalId>,
        bool_ty: TypeId,
        out_nodes: &mut Vec<Node>,
        out_items: &mut Vec<CoreId>,
        out_args: &mut Vec<Arg>,
        out_fields: &mut Vec<IdentifierId>,
    ) -> Option<Place> {
        let find_slot = |src: SlotSource| -> Option<u16> {
            tpl.slots.iter().position(|&s| s == src).map(|i| 1 + i as u16)
        };
        let fields = &self.fields[place.fields.as_usize_range()];
        let (root, ty) = match place.root {
            Root::Local(l) => {
                if let Some(&nl) = inner_map.get(&l) {
                    (Root::Local(nl), place.ty)
                } else {
                    (Root::Param(find_slot(SlotSource::OuterLocal(l))?), place.ty)
                }
            }
            Root::Param(p) => (Root::Param(find_slot(SlotSource::OuterParam(p))?), place.ty),
            Root::Expr(e) => {
                let ce = self.clone_arm_into_child(e, tpl, inner_map, bool_ty, out_nodes, out_items, out_args, out_fields)?;
                (Root::Expr(ce), place.ty)
            }
        };
        let start = out_fields.len() as u32;
        out_fields.extend_from_slice(fields);
        Some(Place { root, fields: CoreRange { start, len: fields.len() as u32 }, ty })
    }
}
