//! Data: tuples (and `t.0`, `t.x`), fixed arrays and indexing, raw pointers (`p.*`, auto-deref), and interpolated
//! strings (frontend-syntax.md sections 2, 21, 26, 27 and 33).

use dark_lang_common::value_store::IdentifierId;
use dark_lang_diagnostics::diag_msg;
use dark_lang_diagnostics::errors::diganostic_error::ValueTypeMismatch;
use smallvec::SmallVec;

use super::side::NodeState;
use crate::comptime::value::CtValue;
use super::{CalleeDesc, Checker, DefaultType, Problem, Val, Visit};
use crate::ids::TypeId;
use crate::syntax::{NodeId, NodeKind as K, Tok};
use crate::types::header::Header;
use crate::types::ty::Type;

/// How many pointers auto-deref looks through (section 27).
pub(super) const DEREF_STEPS: usize = 8;

impl<'a> Checker<'a> {
    // MARK: Tuples

    /// A tuple's elements: `(name, value node)`, the name set in a named tuple (`(x = 1)`).
    fn tuple_elems(&self, n: NodeId) -> SmallVec<[(Option<IdentifierId>, NodeId); 4]> {
        let t = self.tree;
        t.nodes(n)
            .map(|e| match t.kind(e) {
                K::NamedArg => {
                    let name = t.token(t.child(e, 0)).map(|at| self.tokens.get_identifier(at));
                    (name, t.child(e, 1))
                }
                _ => (None, e),
            })
            .collect()
    }

    /// `(a, b)`, `(x = 1, y = 2)`: a tuple of its elements' types, or soft while one is a literal.
    pub(super) fn tuple(&mut self, n: NodeId) -> Visit {
        let elems = self.tuple_elems(n);
        let mut tys = SmallVec::<[TypeId; 4]>::new();
        for &(_, e) in &elems {
            match self.value(e) {
                Ok(Val::Typed(t)) => {
                    if let Err(v) = self.check_not_pinned_move(e, t) {
                        return v;
                    }
                    tys.push(t);
                }
                Ok(_) => return Visit::Soft,
                Err(v) => return v,
            }
        }
        let names: Box<[IdentifierId]> = elems.iter().filter_map(|(name, _)| *name).collect();
        Visit::Done(self.s.types.intern(Type::Tuple { elems: tys.into_iter().collect(), names }))
    }

    /// Whether a tuple literal has the shape of `ty`: as many elements, with the same names.
    pub(super) fn tuple_shape_fits(&self, n: NodeId, ty: TypeId) -> bool {
        let Type::Tuple { elems, names } = self.s.types.get(ty) else { return false };
        let written = self.tuple_elems(n);
        written.len() == elems.len()
            && (written.iter().all(|(name, _)| name.is_none())
                || written.iter().zip(names.iter()).all(|((name, _), &want)| *name == Some(want)))
    }

    pub(super) fn fit_tuple(&mut self, at: NodeId, n: NodeId, expected: TypeId) -> Result<(), Visit> {
        if !self.tuple_shape_fits(n, expected) {
            let written = self.tuple_elems(n);
            let count = written.len();
            if let Type::Tuple { elems, names } = self.s.types.get(expected).clone() {
                let exp_name = self.ty_name(expected);
                let found_desc = format!("a tuple of {count} element(s)");
                let help = if count != elems.len() {
                    let want = elems.len();
                    if count < want {
                        let diff = want - count;
                        diag_msg!(
                            "add " code(diff.to_string()) " more element(s) to match " expected(&exp_name)
                        )
                    } else {
                        let diff = count - want;
                        diag_msg!(
                            "remove " code(diff.to_string()) " element(s) to match " expected(&exp_name)
                        )
                    }
                } else if !names.is_empty() {
                    let ids = self.s.stores.identifiers();
                    let preview: Vec<String> = names.iter().map(|&id| format!("{} = ...", ids.get(id))).collect();
                    diag_msg!(
                        "use matching tuple field names: " code(format!("({})", preview.join(", ")))
                    )
                } else {
                    diag_msg!("tuple field names do not match " expected(&exp_name))
                };
                return self.emit_mismatch(at, expected, None, Some(found_desc), Some(help));
            }
            let found = format!("a tuple of {count}");
            return self.emit_mismatch(at, expected, None, Some(found), None);
        }
        let Type::Tuple { elems: want, .. } = self.s.types.get(expected) else { return Err(Visit::Error) };
        let want: &'a [TypeId] = want;
        let mut failed = false;
        for (&(_, e), &ty) in self.tuple_elems(n).iter().zip(want) {
            let v = self.value(e)?;
            match self.fit(e, v, ty) {
                Ok(()) => {
                    if let Err(v) = self.check_not_pinned_move(e, ty) {
                        match v {
                            Visit::Wait(_) | Visit::Blocked => return Err(v),
                            _ => failed = true,
                        }
                    }
                }
                // a wait (a header not made yet) or a node not checked yet: resumed, not failed
                Err(v @ (Visit::Wait(_) | Visit::Blocked)) => return Err(v),
                Err(_) => failed = true,
            }
        }
        if failed {
            return Err(Visit::Error);
        }
        self.side.set(n, NodeState::Done, Some(expected));
        Ok(())
    }

    /// A tuple with nothing to say its types: each literal takes its default.
    pub(super) fn settle_tuple(&mut self, n: NodeId) -> Result<TypeId, Visit> {
        let elems = self.tuple_elems(n);
        let mut tys = SmallVec::<[TypeId; 4]>::new();
        for &(_, e) in &elems {
            let v = self.value(e)?;
            let ty = self.settle(e, v)?;
            self.check_not_pinned_move(e, ty)?;
            tys.push(ty);
        }
        let names: Box<[IdentifierId]> = elems.iter().filter_map(|(name, _)| *name).collect();
        let ty = self.s.types.intern(Type::Tuple { elems: tys.into_iter().collect(), names });
        self.side.set(n, NodeState::Done, Some(ty));
        Ok(ty)
    }

    /// `t.0`, `t.x` on a tuple type: the element's type; none when `ty` is no tuple. A missing element is reported.
    pub(super) fn tuple_field(&mut self, ty: TypeId, field: NodeId) -> Option<Result<TypeId, Visit>> {
        let Type::Tuple { elems, names } = self.s.types.get(ty) else { return None };
        let at = self.tree.token(field)?;
        let index = if self.tokens.get_kind(at) == Tok::IntLiteral {
            self.tokens.value_store.get_int(&self.tokens.get_int_literal(at)).to_i128().map(|i| i as usize)
        } else {
            let name = self.tokens.get_identifier(at);
            names.iter().position(|&n| n == name)
        };
        Some(match index.and_then(|i| elems.get(i)) {
            Some(&e) => Ok(e),
            None => {
                let help = if names.is_empty() {
                    format!("its elements are `.0` to `.{}`", elems.len().saturating_sub(1))
                } else {
                    let ids = self.s.stores.identifiers();
                    let names: Vec<String> = names.iter().map(|&n| format!("`.{}`", ids.get(n))).collect();
                    format!("its elements are {}", names.join(", "))
                };
                let p = Problem::NoField { name: self.text(field), ty: self.ty_name(ty), suggestion: None };
                self.problem(field, p.help(help))
            }
        })
    }

    // MARK: Arrays

    /// A slice's element type: the library's `Slice(T)`.
    pub(super) fn slice_elem(&self, ty: TypeId) -> Option<TypeId> {
        match self.s.types.get(ty) {
            Type::Nominal { entity, args } if Some(*entity) == self.s.well_known.slice => match &args[..] {
                [CtValue::Type(elem)] => Some(*elem),
                _ => None,
            },
            _ => None,
        }
    }

    /// A vector's element type: `std.collections.vec.Vec(T)`.
    pub(super) fn vec_elem(&self, ty: TypeId) -> Option<TypeId> {
        let vec_e = self.s.vec_entity()?;
        match self.s.types.get(ty) {
            Type::Nominal { entity, args } if *entity == vec_e => match &args[..] {
                [CtValue::Type(elem)] => Some(*elem),
                _ => None,
            },
            _ => None,
        }
    }

    /// A dictionary's key and value types: `std.collections.dict.Dict(K, V)`.
    pub(super) fn dict_parts(&self, ty: TypeId) -> Option<(TypeId, TypeId)> {
        let dict_e = self.s.dict_entity()?;
        match self.s.types.get(ty) {
            Type::Nominal { entity, args } if *entity == dict_e => match &args[..] {
                [CtValue::Type(k), CtValue::Type(v)] => Some((*k, *v)),
                _ => None,
            },
            _ => None,
        }
    }

    /// A fixed-width SIMD vector's scalar element type and lane count (`f32x4` -> `(f32, 4)`).
    pub(super) fn simd_fixed_parts(&self, ty: TypeId) -> Option<(TypeId, u64)> {
        match *self.s.types.get(ty) {
            Type::Int { bits, lanes, signed, scalable: false } if lanes > 1 => Some((
                self.s.types.intern(Type::Int { bits, lanes: 1, signed, scalable: false }),
                u64::from(lanes),
            )),
            Type::Float { format, lanes, scalable: false } if lanes > 1 => Some((
                self.s.types.intern(Type::Float { format, lanes: 1, scalable: false }),
                u64::from(lanes),
            )),
            Type::Mask { lanes, scalable: false } if lanes > 1 => Some((
                self.s.types.intern(Type::Mask { lanes: 1, scalable: false }),
                u64::from(lanes),
            )),
            _ => None,
        }
    }

    /// A fixed array's element type and length: the library's `FixedArray(T, N)`, or the storage it holds.
    pub(super) fn array_parts(&self, ty: TypeId) -> Option<(TypeId, u64)> {
        match self.s.types.get(ty) {
            Type::Array { elem, len: CtValue::Int(len) } => Some((*elem, u64::try_from(*len).ok()?)),
            Type::Nominal { entity, args } if Some(*entity) == self.s.well_known.fixed_array => match &args[..] {
                [CtValue::Type(elem), CtValue::Int(len)] => Some((*elem, u64::try_from(*len).ok()?)),
                _ => None,
            },
            _ => None,
        }
    }

    /// A fixed array whose length is a generic / non-concrete compile-time value (`FixedArray(T, D)`).
    fn array_parts_generic(&self, ty: TypeId) -> Option<(TypeId, CtValue)> {
        match self.s.types.get(ty) {
            Type::Array { elem, len } if !matches!(len, CtValue::Int(_)) => Some((*elem, len.clone())),
            Type::Nominal { entity, args } if Some(*entity) == self.s.well_known.fixed_array => match &args[..] {
                [CtValue::Type(elem), len] if !matches!(len, CtValue::Int(_)) => Some((*elem, len.clone())),
                _ => None,
            },
            _ => None,
        }
    }

    /// `FixedArray(elem, len)`: the library's type (the bare storage when no library binds it).
    fn array_type(&self, elem: TypeId, len: u64) -> TypeId {
        let types = &self.s.types;
        match self.s.well_known.fixed_array {
            Some(e) => types.intern(Type::Nominal { entity: e, args: Box::new([CtValue::Type(elem), CtValue::Int(i128::from(len))]) }),
            None => types.intern(Type::Array { elem, len: CtValue::Int(i128::from(len)) }),
        }
    }

    /// `[a, b, c]`: a `FixedArray(T, 3)` of one element type, or soft while an element is a literal.
    pub(super) fn array(&mut self, n: NodeId) -> Visit {
        let elems: SmallVec<[NodeId; 8]> = self.tree.nodes(n).collect();
        if elems.is_empty() {
            return Visit::Soft;
        }
        let mut first: Option<TypeId> = None;
        for &e in &elems {
            match self.value(e) {
                Ok(Val::Typed(t)) => {
                    if let Err(v) = self.check_not_pinned_move(e, t) {
                        return v;
                    }
                    match first {
                        None => first = Some(t),
                        Some(f) if f == t || t == self.never() => {}
                        Some(f)
                            if f == self.s.types.deferred()
                                || t == self.s.types.deferred()
                                || matches!(self.s.types.get(f), Type::Dependent { .. })
                                || matches!(self.s.types.get(t), Type::Dependent { .. }) =>
                        {
                            if f == self.s.types.deferred() {
                                first = Some(t);
                            }
                        }
                        Some(f) => {
                            let (expected, found) = (self.ty_name(f), self.ty_name(t));
                            let help = "an array's elements are one type";
                            return self.report(e, Problem::Mismatch { expected, found }.help(help));
                        }
                    }
                }
                Ok(_) => return Visit::Soft,
                Err(v) => return v,
            }
        }
        let elem = first.expect("an element");
        Visit::Done(self.array_type(elem, elems.len() as u64))
    }

    /// Extracts `(elem_ty, dims)` from a `std.tensor.Tensor(T, Dims)` type (`-1` = `?` dynamic dim).
    pub(super) fn tensor_parts(&self, ty: TypeId) -> Option<(TypeId, SmallVec<[i64; 4]>)> {
        let tensor_e = self.s.tensor_entity()?;
        let Type::Nominal { entity, args } = self.s.types.get(ty) else {
            return None;
        };
        if *entity != tensor_e {
            return None;
        }
        let [CtValue::Type(elem), CtValue::Array(dim_vals)] = &args[..] else {
            return None;
        };
        if dim_vals.is_empty() {
            return None;
        }
        let mut dims = SmallVec::<[i64; 4]>::with_capacity(dim_vals.len());
        for d in dim_vals.iter() {
            let CtValue::Int(v) = *d else { return None };
            dims.push(v as i64);
        }
        Some((*elem, dims))
    }

    /// Recursively checks an N-D nested array literal (`[[1, 2], [3, 4]]`) against a `Tensor(elem, dims)` type.
    fn fit_nd_tensor_array(
        &mut self,
        at: NodeId,
        n: NodeId,
        expected: TypeId,
        elem: TypeId,
        dims: &[i64],
    ) -> Result<(), Visit> {
        if let Some(from_slice) = self.s.tensor_from_slice_entity() {
            self.header(from_slice)?;
        }
        let mut inferred: SmallVec<[Option<u64>; 4]> = dims.iter().map(|&d| (d >= 0).then_some(d as u64)).collect();
        let mut failed = false;

        fn walk_axis(
            c: &mut Checker<'_>,
            node: NodeId,
            expected: TypeId,
            elem: TypeId,
            dims: &[i64],
            axis: usize,
            inferred: &mut [Option<u64>],
            failed: &mut bool,
        ) -> Result<(), Visit> {
            if c.tree.kind(node) != K::Array {
                let exp = format!("a nested array for axis {axis} of {}", c.ty_name(expected));
                c.report(node, Problem::Mismatch { expected: exp, found: "a scalar element".into() });
                *failed = true;
                return Ok(());
            }
            let items: SmallVec<[NodeId; 8]> = c.tree.nodes(node).collect();
            let count = items.len() as u64;
            match inferred[axis] {
                Some(want) if count != want => {
                    let exp = if dims[axis] >= 0 {
                        format!("{want} element(s) along axis {axis} of {}", c.ty_name(expected))
                    } else {
                        format!("{want} element(s) along axis {axis} (all rows must have equal length)")
                    };
                    c.report(node, Problem::Mismatch { expected: exp, found: format!("{count} element(s)") });
                    *failed = true;
                    return Ok(());
                }
                None => inferred[axis] = Some(count),
                _ => {}
            }
            if axis + 1 == dims.len() {
                for &e in &items {
                    let v = c.value(e)?;
                    match c.fit(e, v, elem) {
                        Ok(()) => {
                            if let Err(v) = c.check_not_pinned_move(e, elem) {
                                match v {
                                    Visit::Wait(_) | Visit::Blocked => return Err(v),
                                    _ => *failed = true,
                                }
                            }
                        }
                        Err(v @ (Visit::Wait(_) | Visit::Blocked)) => return Err(v),
                        Err(_) => *failed = true,
                    }
                }
            } else {
                for &sub in &items {
                    walk_axis(c, sub, expected, elem, dims, axis + 1, inferred, failed)?;
                }
            }
            c.side.set(node, NodeState::Done, Some(expected));
            Ok(())
        }

        walk_axis(self, n, expected, elem, dims, 0, &mut inferred, &mut failed)?;
        if failed {
            return Err(Visit::Error);
        }
        let _ = at;
        self.side.set(n, NodeState::Done, Some(expected));
        Ok(())
    }

    pub(super) fn fit_array(&mut self, at: NodeId, n: NodeId, expected: TypeId) -> Result<(), Visit> {
        if let Some((elem, dims)) = self.tensor_parts(expected) {
            return self.fit_nd_tensor_array(at, n, expected, elem, &dims);
        }
        let elems: SmallVec<[NodeId; 8]> = self.tree.nodes(n).collect();
        let is_simd = self.simd_fixed_parts(expected).is_some();
        let (elem, expected_len) = match self.array_parts(expected).or_else(|| self.simd_fixed_parts(expected)) {
            Some((elem, len)) => (elem, Some(len)),
            None => match self.vec_elem(expected).or_else(|| self.slice_elem(expected)) {
                Some(elem) => (elem, None),
                None if expected == self.s.types.error() => return Ok(()),
                None if matches!(self.s.types.get(expected), Type::Param { .. }) => {
                    for &e in &elems {
                        self.value(e)?;
                    }
                    return Ok(());
                }
                None => {
                    if let Some((elem_ty, len_val)) = self.array_parts_generic(expected) {
                        let exp_name = self.ty_name(expected);
                        let elem_name = self.ty_name(elem_ty);
                        let len_name = match &len_val {
                            CtValue::Param { owner, index } => crate::types::display::name(
                                self.s,
                                self.s.types.intern(Type::Param { owner: *owner, index: *index }),
                            ),
                            _ => "N".into(),
                        };
                        let found_desc = format!("{} element(s)", elems.len());
                        let expected_origin = self.expected_origin_loc(at, &exp_name);
                        let tok_at = self.tokens_at(at);
                        let primary_label = diag_msg!(
                            "cannot initialize fixed array of generic length " expected(&len_name)
                            " with a " found(format!("{}-element", elems.len())) " array literal"
                        );
                        let help = diag_msg!(
                            "generic-length fixed arrays cannot be initialized with a fixed-count literal; use "
                            code(".{}") " (default-initialized), " code("_")
                            " (uninitialized), or a dynamic slice " code(format!("[..]{elem_name}"))
                        );
                        let fix = if elems.is_empty() {
                            let sp = self.tree.span(n);
                            sp.is_valid().then(|| {
                                crate::report::replace_span(
                                    self.tokens,
                                    sp.start_index(),
                                    sp.end_index(),
                                    ".{}",
                                    "use default initialization for generic-length array".into(),
                                )
                            })
                        } else {
                            None
                        };
                        return self.emit_error(tok_at, |e| {
                            let mut b = e
                                .error(at.into(), ValueTypeMismatch::diag(&exp_name, &found_desc))
                                .found_at_loc(at.into(), primary_label);
                            if let Some((exp_loc, exp_msg)) = expected_origin {
                                b = b.expected_at_loc(exp_loc, exp_msg);
                            }
                            b = b.help(help);
                            if let Some(fx) = fix {
                                b = b.fix(fx);
                            }
                            b.emit()
                        });
                    }
                    return self.emit_mismatch(
                        at,
                        expected,
                        None,
                        Some(format!("an array literal of {} element(s)", elems.len())),
                        None,
                    );
                }
            },
        };
        if let Some(len) = expected_len
            && elems.len() as u64 != len
        {
            let exp_name = self.ty_name(expected);
            let elem_name = self.ty_name(elem);
            let found_count = elems.len();
            let found_desc = format!("{found_count} element(s)");
            let expected_origin = self.expected_origin_loc(at, &exp_name);
            let tok_at = self.tokens_at(at);
            let primary_label = diag_msg!(
                "expected " expected(format!("{len} element(s)")) " for " expected(&exp_name)
                ", found " found(&found_desc)
            );
            let help = if is_simd {
                if (found_count as u64) < len {
                    let diff = len - found_count as u64;
                    diag_msg!(
                        "add " code(diff.to_string()) " more lane value(s) to match " expected(&exp_name)
                        ", or assign a single scalar literal to splat across all lanes"
                    )
                } else {
                    let diff = found_count as u64 - len;
                    diag_msg!(
                        "remove " code(diff.to_string()) " lane value(s) to match " expected(&exp_name)
                    )
                }
            } else if (found_count as u64) < len {
                let diff = len - found_count as u64;
                diag_msg!(
                    "add " code(diff.to_string()) " more element(s), change the type to "
                    code(format!("[{found_count}]{elem_name}")) ", or use "
                    code(format!("[_]{elem_name}")) " to infer the length"
                )
            } else {
                let diff = found_count as u64 - len;
                diag_msg!(
                    "remove " code(diff.to_string()) " element(s), change the type to "
                    code(format!("[{found_count}]{elem_name}")) ", or use "
                    code(format!("[_]{elem_name}")) " to infer the length"
                )
            };
            let fix = self.enclosing_type_annotation(at).and_then(|ty_node| {
                if self.tree.kind(ty_node) == K::ArrayType {
                    let len_node = self.tree.child(ty_node, 0);
                    let sp = self.tree.span(len_node);
                    if sp.is_valid() {
                        return Some(crate::report::replace_span(
                            self.tokens,
                            sp.start_index(),
                            sp.end_index(),
                            &found_count.to_string(),
                            format!("change array length to `{found_count}`"),
                        ));
                    }
                }
                None
            });
            return self.emit_error(tok_at, |e| {
                let mut b = e
                    .error(at.into(), ValueTypeMismatch::diag(&exp_name, &found_desc))
                    .found_at_loc(at.into(), primary_label);
                if let Some((exp_loc, exp_msg)) = expected_origin {
                    b = b.expected_at_loc(exp_loc, exp_msg);
                }
                b = b.help(help);
                if let Some(fx) = fix {
                    b = b.fix(fx);
                }
                b.emit()
            });
        }
        let mut failed = false;
        for &e in &elems {
            let v = self.value(e)?;
            match self.fit(e, v, elem) {
                Ok(()) => {
                    if let Err(v) = self.check_not_pinned_move(e, elem) {
                        match v {
                            Visit::Wait(_) | Visit::Blocked => return Err(v),
                            _ => failed = true,
                        }
                    }
                }
                // a wait (a header not made yet) or a node not checked yet: resumed, not failed
                Err(v @ (Visit::Wait(_) | Visit::Blocked)) => return Err(v),
                Err(_) => failed = true,
            }
        }
        if failed {
            return Err(Visit::Error);
        }
        if self.vec_elem(expected).is_some()
            && let Some(from_slice) = self.s.vec_from_slice_entity()
        {
            self.header(from_slice)?;
        }
        self.side.set(n, NodeState::Done, Some(expected));
        Ok(())
    }

    /// `[K: V]` as a type expression (`Dict(K, V)`), `[:]` as a soft empty dict literal,
    /// or `["a": 1, "b": 2]` as a `Dict(K, V)` literal.
    pub(super) fn dict(&mut self, n: NodeId) -> Visit {
        let entries: SmallVec<[NodeId; 8]> = self.tree.nodes(n).collect();
        if entries.is_empty() {
            return Visit::Soft;
        }
        let type_ty = self.s.types.type_type();
        // `[K: V]` in expression position (e.g. `[str: i64].new()`, `[str: i64] == Dict(str, i64)`).
        if entries.len() == 1 && self.tree.kind(entries[0]) == K::Entry {
            let (k_node, v_node) = self.tree.children2(entries[0]);
            if let (Ok(Val::Typed(kt)), Ok(Val::Typed(vt))) = (self.value(k_node), self.value(v_node))
                && kt == type_ty
                && vt == type_ty
            {
                return match self.fold_type(n) {
                    Ok(_) => Visit::Done(type_ty),
                    Err(v) => v,
                };
            }
        }
        let mut first_k: Option<TypeId> = None;
        let mut first_v: Option<TypeId> = None;
        for &e in &entries {
            if self.tree.kind(e) != K::Entry {
                return Visit::Soft;
            }
            let (k_node, v_node) = self.tree.children2(e);
            match self.value(k_node) {
                Ok(Val::Typed(t)) => match first_k {
                    None => first_k = Some(t),
                    Some(f) if f == t || t == self.never() => {}
                    Some(f) => {
                        let (expected, found) = (self.ty_name(f), self.ty_name(t));
                        return self.report(k_node, Problem::Mismatch { expected, found });
                    }
                },
                Ok(_) => return Visit::Soft,
                Err(v) => return v,
            }
            match self.value(v_node) {
                Ok(Val::Typed(t)) => match first_v {
                    None => first_v = Some(t),
                    Some(f) if f == t || t == self.never() => {}
                    Some(f) => {
                        let (expected, found) = (self.ty_name(f), self.ty_name(t));
                        return self.report(v_node, Problem::Mismatch { expected, found });
                    }
                },
                Ok(_) => return Visit::Soft,
                Err(v) => return v,
            }
        }
        let Some(dict_e) = self.s.dict_entity() else {
            return self.unchecked(n, "a dictionary literal without `std.collections.dict.Dict`");
        };
        if let Some(f) = self.s.dict_new_entity()
            && let Err(v) = self.header(f)
        {
            return v;
        }
        if let Some(f) = self.s.dict_with_capacity_entity()
            && let Err(v) = self.header(f)
        {
            return v;
        }
        if let Some(f) = self.s.dict_insert_entity()
            && let Err(v) = self.header(f)
        {
            return v;
        }
        let ty = self.s.types.intern(Type::Nominal {
            entity: dict_e,
            args: Box::new([
                CtValue::Type(first_k.expect("a key")),
                CtValue::Type(first_v.expect("a value")),
            ]),
        });
        Visit::Done(ty)
    }

    pub(super) fn fit_dict(&mut self, at: NodeId, n: NodeId, expected: TypeId) -> Result<(), Visit> {
        let entries: SmallVec<[NodeId; 8]> = self.tree.nodes(n).collect();
        let (key_ty, val_ty) = match self.dict_parts(expected) {
            Some(parts) => parts,
            None if expected == self.s.types.error() => return Ok(()),
            None => {
                return self.emit_mismatch(at, expected, None, Some("a dictionary literal".into()), None);
            }
        };
        let mut failed = false;
        for &e in &entries {
            if self.tree.kind(e) != K::Entry {
                continue;
            }
            let (k_node, v_node) = self.tree.children2(e);
            let kv = self.value(k_node)?;
            match self.fit(k_node, kv, key_ty) {
                Ok(()) => {}
                Err(v @ (Visit::Wait(_) | Visit::Blocked)) => return Err(v),
                Err(_) => failed = true,
            }
            let vv = self.value(v_node)?;
            match self.fit(v_node, vv, val_ty) {
                Ok(()) => {}
                Err(v @ (Visit::Wait(_) | Visit::Blocked)) => return Err(v),
                Err(_) => failed = true,
            }
        }
        if failed {
            return Err(Visit::Error);
        }
        if let Some(f) = self.s.dict_new_entity() {
            self.header(f)?;
        }
        if !entries.is_empty()
            && let Some(f) = self.s.dict_with_capacity_entity()
        {
            self.header(f)?;
        }
        if !entries.is_empty()
            && let Some(f) = self.s.dict_insert_entity()
        {
            self.header(f)?;
        }
        self.side.set(n, NodeState::Done, Some(expected));
        Ok(())
    }

    pub(super) fn settle_dict(&mut self, at: NodeId, n: NodeId) -> Result<TypeId, Visit> {
        let entries: SmallVec<[NodeId; 8]> = self.tree.nodes(n).collect();
        if entries.is_empty() {
            let help = "write its type: `m: [str: i32] = [:]`";
            return self.problem(at, Problem::NeedsType("[:]".into()).help(help));
        }
        let mut k_ty = None;
        let mut v_ty = None;
        for &e in &entries {
            if self.tree.kind(e) != K::Entry {
                continue;
            }
            let (kn, vn) = self.tree.children2(e);
            if k_ty.is_none()
                && let Val::Typed(t) = self.value(kn)?
            {
                k_ty = Some(t);
            }
            if v_ty.is_none()
                && let Val::Typed(t) = self.value(vn)?
            {
                v_ty = Some(t);
            }
        }
        let (k0, v0) = self.tree.children2(entries[0]);
        let key_ty = match k_ty {
            Some(t) => t,
            None => {
                let kv = self.value(k0)?;
                self.settle(k0, kv)?
            }
        };
        let val_ty = match v_ty {
            Some(t) => t,
            None => {
                let vv = self.value(v0)?;
                self.settle(v0, vv)?
            }
        };
        let Some(dict_e) = self.s.dict_entity() else {
            return Err(self.unchecked(at, "a dictionary literal without `std.collections.dict.Dict`"));
        };
        let ty = self.s.types.intern(Type::Nominal {
            entity: dict_e,
            args: Box::new([CtValue::Type(key_ty), CtValue::Type(val_ty)]),
        });
        self.fit_dict(at, n, ty)?;
        Ok(ty)
    }

    /// An array literal with nothing to say its type: its typed elements' type, else the literals' default.
    pub(super) fn settle_array(&mut self, at: NodeId, n: NodeId) -> Result<TypeId, Visit> {
        let elems: SmallVec<[NodeId; 8]> = self.tree.nodes(n).collect();
        if elems.is_empty() {
            let help = "write its type: `xs: FixedArray(i32, 0) = []`";
            return self.problem(at, Problem::NeedsType("[]".into()).help(help));
        }
        let mut values = SmallVec::<[(NodeId, Option<Val>); 8]>::new();
        for &e in &elems {
            values.push((e, Some(self.value(e)?)));
        }
        let elem = match values.iter().find_map(|(_, v)| match v {
            Some(Val::Typed(t)) => Some(*t),
            _ => None,
        }) {
            Some(t) => t,
            None if values.iter().all(|(_, v)| matches!(v, Some(Val::Int(_) | Val::BigInt(_)))) => {
                let max_bits = values
                    .iter()
                    .filter_map(|(_, v)| v.and_then(|val| self.int_val_bits(val, true)))
                    .max()
                    .unwrap_or(1);
                self.default_int_type(max_bits, true)?
            }
            None => {
                let (e, v) = values[0];
                self.settle(e, v.expect("a value"))?
            }
        };
        let ty = self.array_type(elem, elems.len() as u64);
        self.fit_array(at, n, ty)?;
        Ok(ty)
    }

    /// `a[i, j]`: the storage of a fixed array by an integer, a pointer's pointee (in `unsafe`), or an overload of the
    /// subscript operator `[]` with the receiver first (the library's `FixedArray` has one that indexes its storage).
    pub(super) fn index(&mut self, n: NodeId) -> Visit {
        match self.index_type(n) {
            Ok(t) => Visit::Done(t),
            Err(v) => v,
        }
    }

    fn index_type(&mut self, n: NodeId) -> Result<TypeId, Visit> {
        let t = self.tree;
        let base = t.child(n, 0);
        let indices: SmallVec<[NodeId; 2]> = t.nodes(n).skip(1).collect();
        let ty = match self.value(base)? {
            Val::Typed(ty) => ty,
            v @ Val::DeferredCall(_) => self.settle(base, v)?,
            _ => return self.unchecked_val(n, "indexing a literal"),
        };
        if ty == self.s.types.error() {
            return Err(Visit::Error);
        }
        if ty == self.s.types.deferred() || matches!(self.s.types.get(ty), Type::Param { .. }) {
            return Ok(self.s.types.deferred());
        }
        // Compile-time bounds check for fixed-size arrays (`FixedArray(T, N)` and raw `array(T, N)`)
        // when the index expression is known at compile time (`arr[5]`, `IDX :: 5; arr[IDX]`).
        if indices.len() == 1
            && let Some((_, len)) = self.array_parts(ty)
            && let Some(k) = self.const_int_expr(indices[0])
            && (k < 0 || (k as u128) >= u128::from(len))
        {
            let help = if len == 0 {
                "this fixed array is empty (length 0)".to_owned()
            } else {
                format!("valid indices are 0..{len}")
            };
            return self.problem(indices[0], Problem::IndexOutOfBounds { index: k, len }.help(help));
        }
        let elem = match self.s.types.get(ty) {
            Type::Array { elem, .. } | Type::MemRef { elem, .. } => Some(*elem),
            _ => None,
        };
        if let Some(elem) = elem {
            if indices.len() != 1 {
                let help = "one index: `a[i]`";
                return self.problem(n, Problem::Arguments(format!("1 index, not {}", indices.len())).help(help));
            }
            self.integer_index(indices[0])?;
            return Ok(elem);
        }
        // KeyPath indexing: `p[kp]` or `p[\.y]` (section 47)
        if indices.len() == 1
            && let Some(val_ty) = self.index_keypath(n, ty, indices[0])?
        {
            return Ok(val_ty);
        }
        // `[]`'s overloads: the receiver type's extensions' members, the module's functions, and its type's module's
        let sub = self.s.common.subscript;
        let is_mut_ctx = self.is_mut_index_context(n);
        let mut idx_vals = SmallVec::<[(NodeId, Val); 2]>::new();
        for &i in &indices {
            idx_vals.push((i, self.arg_value(i)?));
        }
        let pick_overloads = |this: &mut Self, ops: &[super::Method]| -> Result<SmallVec<[super::Method; 4]>, Visit> {
            let mut read_ops = SmallVec::<[super::Method; 4]>::new();
            let mut mut_ops = SmallVec::<[super::Method; 4]>::new();
            for m in ops.iter().cloned() {
                let is_mut = matches!(
                    this.header(m.f)?,
                    Header::Function(h)
                        if h.result_mode == crate::types::header::Mode::Inout
                            || h.params.first().is_some_and(|p| p.mode == crate::types::header::Mode::Inout)
                );
                if is_mut {
                    mut_ops.push(m);
                } else {
                    read_ops.push(m);
                }
            }
            if !read_ops.is_empty() && !mut_ops.is_empty() {
                Ok(if is_mut_ctx { mut_ops } else { read_ops })
            } else {
                Ok(ops.iter().cloned().collect())
            }
        };

        let direct_overloads = self.overloads_of(sub, &[ty])?;
        let direct_chosen = pick_overloads(self, &direct_overloads)?;
        let mut vals = SmallVec::<[(NodeId, Val); 4]>::new();
        vals.push((base, Val::Typed(ty)));
        vals.extend(idx_vals.iter().copied());
        let direct_fits = !direct_chosen.is_empty() && self.any_method_fits_vals(n, &direct_chosen, &vals)?;

        if direct_fits {
            return self.resolve_methods(n, CalleeDesc::Op(sub), &direct_chosen, &vals);
        }

        // Auto-deref through `Deref` / `UnsafeDeref` (or `DerefMut` / `UnsafeDerefMut` in mutating index context)
        // so `b[i]` works on smart pointers like `Box(Vec(T))` and `Ptr(FixedArray(T, N))`.
        if self.deref_step(ty)?.is_some() {
            let mut cur = ty;
            let mut deref_steps = SmallVec::<[super::side::DerefAction; 2]>::new();
            for _ in 0..DEREF_STEPS {
                let Some(step) = self.deref_step(cur)? else { break };
                if is_mut_ctx {
                    if !step.can_mut {
                        let name = self.ty_name(cur);
                        let help = format!("`{name}` only supports read-only `Deref`, not `.inout` mutable deref");
                        return self.problem(n, Problem::NotAssignable(self.text(n)).help(help));
                    }
                    if step.is_unsafe && !self.in_unsafe(n) {
                        let help = "mutating through an `@unsafe` `Deref` type requires `unsafe`";
                        return self.needs_unsafe(n, "mutating through an unsafe dereference", help);
                    }
                    deref_steps.push(step.action(super::side::DerefUseMode::Mut));
                } else {
                    if step.is_unsafe && !self.in_unsafe(n) {
                        let help = "indexing through an `@unsafe` `Deref` type requires `unsafe`";
                        return self.needs_unsafe(n, "indexing through an unsafe dereference", help);
                    }
                    deref_steps.push(step.action(super::side::DerefUseMode::Read));
                }
                cur = step.target;
                if matches!(self.s.types.get(cur), Type::Array { .. } | Type::MemRef { .. }) {
                    let elem = match self.s.types.get(cur) {
                        Type::Array { elem, .. } | Type::MemRef { elem, .. } => *elem,
                        _ => unreachable!(),
                    };
                    if indices.len() != 1 {
                        let help = "one index: `a[i]`";
                        return self.problem(n, Problem::Arguments(format!("1 index, not {}", indices.len())).help(help));
                    }
                    self.integer_index(indices[0])?;
                    self.side.set_deref_plan(n, super::side::DerefPlan { steps: deref_steps });
                    return Ok(elem);
                }
                let next_overloads = self.overloads_of(sub, &[cur])?;
                let next_chosen = pick_overloads(self, &next_overloads)?;
                let mut next_vals = SmallVec::<[(NodeId, Val); 4]>::new();
                next_vals.push((base, Val::Typed(cur)));
                next_vals.extend(idx_vals.iter().copied());
                if !next_chosen.is_empty() && self.any_method_fits_vals(n, &next_chosen, &next_vals)? {
                    self.side.set_deref_plan(n, super::side::DerefPlan { steps: deref_steps });
                    return self.resolve_methods(n, CalleeDesc::Op(sub), &next_chosen, &next_vals);
                }
            }
        }

        if direct_chosen.is_empty() {
            let name = self.ty_name(ty);
            let help = "a type is indexed by an overload of `[]`, in its `extend`:\n    [] :: fn.op.subscript(self, i: usize) -> T { ... }";
            return self.problem(base, Problem::NotIndexable(name).help(help));
        }
        self.resolve_methods(n, CalleeDesc::Op(sub), &direct_chosen, &vals)
    }

    /// Picks the `-> inout` overload of `[]` for subscript `n`, which syntax alone showed as a read: the
    /// receiver of an `inout self` method (`v[i].items.push(x)`) is only known to be written once it resolves.
    pub(super) fn take_element_inout(&mut self, n: NodeId) -> Result<(), Visit> {
        let t = self.tree;
        let base = t.child(n, 0);
        // a `[]` written once for every mode (`fn($m self, ...) -> m T`) was taken as `in`: take it as `inout`
        if let super::side::Resolution::Entity(f) = self.side.res(n)
            && let Header::Function(h) = self.header(f)?
            && h.result_mode_binder.is_some()
            && matches!(self.side.call_mode(n), Some((_, super::side::ModeSource::Const(0))))
        {
            let mode = (crate::types::header::MODE_BINDERS, super::side::ModeSource::Const(1));
            self.side.set_call_mode(n, mode);
            return Ok(());
        }
        let Val::Typed(ty) = self.value(base)? else { return Ok(()) };
        let sub = self.s.common.subscript;
        let mut mut_ops = SmallVec::<[super::Method; 4]>::new();
        for m in self.overloads_of(sub, &[ty])? {
            if matches!(self.header(m.f)?, Header::Function(h) if h.result_mode == crate::types::header::Mode::Inout) {
                mut_ops.push(m);
            }
        }
        let mut vals = SmallVec::<[(NodeId, Val); 4]>::new();
        vals.push((base, Val::Typed(ty)));
        for i in t.nodes(n).skip(1) {
            vals.push((i, self.arg_value(i)?));
        }
        if !mut_ops.is_empty() && self.any_method_fits_vals(n, &mut_ops, &vals)? {
            let _ = self.resolve_methods(n, super::CalleeDesc::Op(sub), &mut_ops, &vals)?;
        }
        Ok(())
    }

    /// Whether expression `n` appears in a mutating place or `-> inout` return context
    /// (`a[i] = v`, `a.index(i) = v`, `a[i].x = v`, `a[i] += v`, `&a[i]`, `inout a[i]`, or returning from `-> inout T`).
    pub(super) fn is_mut_place_context(&mut self, mut n: NodeId) -> bool {
        let t = self.tree;
        let c = &self.s.common;
        while let Some(p) = self.parent(n) {
            match t.kind(p) {
                K::Paren | K::Unsafe | K::Scoped => n = p,
                K::Member | K::Index if t.child(p, 0) == n => n = p,
                K::Block if t.nodes(p).last() == Some(n) => n = p,
                K::Assign => return t.child(p, 0) == n,
                K::Binary if t.child(p, 0) == n => {
                    if let Some(at) = t.token(p) {
                        let op_str = self.s.stores.identifiers().get(self.tokens.get_identifier(at));
                        if op_str.ends_with('=')
                            && !matches!(op_str, "==" | "!=" | "<=" | ">=" | ".==" | ".!=" | ".<=" | ".>=" | "..=")
                        {
                            return true;
                        }
                    }
                    return false;
                }
                K::Prefix => {
                    return t.token(p).is_some_and(|at| self.tokens.get_identifier(at) == c.amp);
                }
                K::WithMode => {
                    return t.token(p).is_some_and(|at| {
                        let id = self.tokens.get_identifier(at);
                        id == c.inout || id == c.out
                    });
                }
                K::Return | K::ExprBody => {
                    return self.header.result_mode == crate::types::header::Mode::Inout;
                }
                K::Fn => {
                    return t.child(p, 4) == n
                        && self.header.result_mode == crate::types::header::Mode::Inout;
                }
                _ => return false,
            }
        }
        false
    }

    /// Whether subscript node `n` appears in a mutating place position (`a[i] = v`, `a[i].x = v`, `a[i] += v`, `&a[i]`, `inout a[i]`).
    fn is_mut_index_context(&mut self, n: NodeId) -> bool {
        self.is_mut_place_context(n)
    }

    /// An index into a fixed array or a pointer: an integer (a literal is a `usize`).
    fn integer_index(&mut self, i: NodeId) -> Result<(), Visit> {
        match self.value(i)? {
            Val::Typed(t)
                if matches!(
                    self.s.types.get(t),
                    Type::Int { lanes: 1, scalable: false, .. } | Type::Index { .. } | Type::Within { .. } | Type::Error
                ) =>
            {
                Ok(())
            }
            Val::Typed(t) => {
                let found = self.ty_name(t);
                let help = "an index is an integer; a sub-slice (`a[1..3]`) comes with `Slice(T)`";
                self.problem(i, Problem::Mismatch { expected: "an integer".into(), found }.help(help))
            }
            v => {
                let usize = self.s.types.intern(Type::Index { signed: false });
                self.fit(i, v, usize)
            }
        }
    }

    // MARK: Deref (`core.deref.Deref`)

    /// Resolves single-step place indirection for `ty` via `core.deref.Deref` (or raw `Type::Ptr`, or generic bounds).
    pub(super) fn deref_step(&mut self, ty: TypeId) -> Result<Option<crate::types::traits::DerefStep>, Visit> {
        if let Type::Param { .. } = self.s.types.get(ty) {
            let Some((can_mut, can_move, is_unsafe)) = self.deref_fact(ty)? else {
                return Ok(None);
            };
            return Ok(Some(crate::types::traits::DerefStep {
                target: self.s.types.deferred(),
                deref_method: None,
                mode_binder: None,
                mut_method: None,
                mut_mode_binder: None,
                move_method: None,
                move_mode_binder: None,
                can_mut,
                can_move,
                is_unsafe,
                mut_requires_inout_self: true,
                is_raw_ptr: false,
            }));
        }
        let res = {
            let mut folder = crate::comptime::fold::Folder::with_caches(self.s, self.stages, self.caches);
            crate::types::traits::deref_step_of(&mut folder, self.walk.file, ty)
        };
        match res {
            Ok(Some(step)) => {
                for m in [step.deref_method, step.mut_method, step.move_method].into_iter().flatten() {
                    self.header(m)?;
                }
                Ok(Some(step))
            }
            Ok(None) => Ok(None),
            Err(crate::comptime::fold::Stop::Wait(k)) => Err(Visit::Wait(k)),
            Err(_) => Ok(None),
        }
    }

    /// An operation that needs `unsafe`, with the fix that wraps `n` in a block.
    pub(super) fn needs_unsafe<T>(&mut self, n: NodeId, what: &'static str, help: &str) -> Result<T, Visit> {
        let span = self.tree.span(n);
        let fix = crate::report::wrap(
            self.tokens,
            span.start_index(),
            span.end_index(),
            "unsafe { ",
            " }",
            "wrap it in `unsafe { }`".into(),
        );
        self.problem(n, Problem::NeedsUnsafe(what).help(help).fixed(fix))
    }

    /// True when `p.*` at `n` is in an explicit or implicit owning move-out position (not borrowed or mutated).
    fn is_deref_move_context(&mut self, mut n: NodeId, target_ty: TypeId) -> (bool, bool) {
        let t = self.tree;
        let c = &self.s.common;
        while let Some(p) = self.parent(n) {
            if t.kind(p) == K::Paren {
                n = p;
                continue;
            }
            if t.kind(p) == K::WithMode {
                let is_move = t.token(p).is_some_and(|at| self.tokens.get_identifier(at) == c.move_);
                return (is_move, is_move);
            }
            let non_copy = target_ty != self.s.types.deferred()
                && !crate::types::header::is_copy(self.s, target_ty);
            if !non_copy {
                return (false, false);
            }
            let implicit_move = match t.kind(p) {
                K::Var => t.child(p, 3) == n,
                K::Return | K::ExprBody => {
                    !matches!(self.header.result_mode, crate::types::header::Mode::In | crate::types::header::Mode::Inout)
                }
                K::Assign => t.child(p, 1) == n,
                K::FieldInit => t.child(p, 1) == n,
                K::Tuple | K::Array => true,
                _ => false,
            };
            return (implicit_move, false);
        }
        (false, false)
    }

    /// True when expression `n` is in the returned value position of the current function
    /// (walking through parentheses, `unsafe { ... }`, and trailing block expressions).
    pub(super) fn is_return_context(&mut self, mut n: NodeId) -> bool {
        let t = self.tree;
        while let Some(p) = self.parent(n) {
            match t.kind(p) {
                K::Paren | K::Unsafe | K::Scoped => n = p,
                K::Return | K::ExprBody => return true,
                K::Block => {
                    if t.nodes(p).last() == Some(n) {
                        n = p;
                    } else {
                        return false;
                    }
                }
                K::Fn => return t.child(p, 4) == n,
                _ => return false,
            }
        }
        false
    }

    /// True when expression `n` is in the returned value position of an `-> inout T` function
    /// (e.g. `self.ptr.*`, `item.index(...i)`, or `self.buf.getUnchecked(i)` inside `-> inout T`).
    pub(super) fn is_mut_return_context(&mut self, n: NodeId) -> bool {
        self.header.result_mode == crate::types::header::Mode::Inout && self.is_return_context(n)
    }

    /// `p.*` (dereference via `Deref`), or any postfix `fn.op` operator (such as `e?`).
    pub(super) fn postfix(&mut self, n: NodeId) -> Visit {
        let op = self.tree.token(n).map(|at| self.tokens.get_identifier(at));
        if op != Some(self.s.common.dot_star) {
            return self.operator(n);
        }
        match self.postfix_type(n) {
            Ok(t) => Visit::Done(t),
            Err(v) => v,
        }
    }

    fn postfix_type(&mut self, n: NodeId) -> Result<TypeId, Visit> {
        let t = self.tree;
        let op = t.token(n).map(|at| self.tokens.get_identifier(at));
        if op != Some(self.s.common.dot_star) {
            let what = format!("the postfix `{}`", self.text(n));
            return self.unchecked_val(n, &what);
        }
        let operand = t.nodes(n).next().expect("an operand");
        let ty = match self.value(operand)? {
            Val::Typed(ty) => ty,
            v @ Val::DeferredCall(_) => self.settle(operand, v)?,
            _ => {
                let help = "`.*` dereferences a type implementing `Deref`";
                return self.problem(operand, Problem::NotAPointer("a literal".into()).help(help));
            }
        };
        if ty == self.s.types.error() {
            return Err(Visit::Error);
        }
        if ty == self.s.types.deferred() {
            return Ok(self.s.types.deferred());
        }
        match self.deref_step(ty)? {
            Some(step) => {
                if self.is_mut_return_context(n) {
                    if step.is_unsafe && !self.in_unsafe(n) {
                        let help = "a dereference through an `@unsafe` `Deref` type reads memory the compiler can't check";
                        return self.needs_unsafe(n, "a dereference", help);
                    }
                    if !step.can_mut {
                        let name = self.ty_name(ty);
                        return self.problem(
                            n,
                            Problem::NotAssignable(self.text(n))
                                .help(format!("`{name}` only supports read-only `Deref`, not `.inout` mutable deref")),
                        );
                    }
                    self.side.set_deref_plan(
                        n,
                        super::side::DerefPlan {
                            steps: smallvec::smallvec![step.action(super::side::DerefUseMode::Mut)],
                        },
                    );
                    return Ok(step.target);
                }
                let (want_move, explicit_move) = self.is_deref_move_context(n, step.target);
                if want_move && step.can_move {
                    if step.is_unsafe && !self.in_unsafe(n) {
                        let help = "moving out of an `@unsafe` `Deref` type requires `unsafe`";
                        return self.needs_unsafe(n, "a dereference", help);
                    }
                    self.side.set_deref_plan(
                        n,
                        super::side::DerefPlan {
                            steps: smallvec::smallvec![step.action(super::side::DerefUseMode::Move)],
                        },
                    );
                    return Ok(step.target);
                }
                if explicit_move && !step.can_move {
                    let name = self.ty_name(ty);
                    return self.problem(
                        n,
                        Problem::BadArgMode(format!("cannot move out of `{name}` via `.*`"))
                            .help(format!("allow `.move` in `{name}`'s `Deref.deref` (`fn($m self) -> m T`) to move its owned value out")),
                    );
                }
                if step.is_unsafe && !self.in_unsafe(n) {
                    let help = "a dereference through an `@unsafe` `Deref` type reads memory the compiler can't check";
                    return self.needs_unsafe(n, "a dereference", help);
                }
                self.side.set_deref_plan(
                    n,
                    super::side::DerefPlan {
                        steps: smallvec::smallvec![step.action(super::side::DerefUseMode::Read)],
                    },
                );
                Ok(step.target)
            }
            // a type still to be computed (`builtin.ptr.make(T)` of a generic): each instance checks it
            None if self.s.types.is_open(ty) => Ok(self.s.types.deferred()),
            None => {
                let name = self.ty_name(ty);
                let help = "`.*` requires `Deref`; a plain value is read by its name";
                self.problem(operand, Problem::NotAPointer(name).help(help))
            }
        }
    }

    /// Walks up to `DEREF_STEPS` read-only `Deref` steps, checking `unsafe` as needed.
    pub(super) fn auto_deref_read(
        &mut self,
        n: NodeId,
        mut ty: TypeId,
    ) -> Result<(TypeId, super::side::DerefPlan), Visit> {
        let mut steps = SmallVec::<[super::side::DerefAction; 2]>::new();
        for _ in 0..DEREF_STEPS {
            let Some(step) = self.deref_step(ty)? else { break };
            if step.is_unsafe && !self.in_unsafe(n) {
                let help = "reading through an `@unsafe` `Deref` type accesses memory the compiler can't check";
                return self.needs_unsafe(n, "reading through a pointer", help);
            }
            steps.push(step.action(super::side::DerefUseMode::Read));
            ty = step.target;
        }
        Ok((ty, super::side::DerefPlan { steps }))
    }


    // MARK: Strings

    /// `"abc"`: the default string type, made by its `fromString` hook (section 5), which the literal records for
    /// lowering. A type with no hook is the literal itself (the tests' small libraries).
    pub(super) fn string_literal(&mut self, n: NodeId) -> Visit {
        let ty = match self.default_type(DefaultType::String) {
            Ok(t) => t,
            Err(v) => return v,
        };
        let hooks = match self.methods(ty, self.s.common.from_string) {
            Ok(m) => m,
            Err(v) => return v,
        };
        if let [hook] = hooks.as_slice() {
            if let Err(v) = self.header(hook.f) {
                return v;
            }
            self.side.resolve(n, super::side::Resolution::Entity(hook.f));
        }
        Visit::Done(ty)
    }

    /// `"a {x} b"`: its placeholders are checked; where it goes decides its type (soft until then).
    pub(super) fn interp(&mut self, n: NodeId) -> Visit {
        for p in self.tree.nodes(n).filter(|&p| self.tree.kind(p) == K::Placeholder) {
            match self.side.state(p) {
                NodeState::Deferred | NodeState::Unvisited => return Visit::Blocked,
                NodeState::Poison => return Visit::Error,
                _ => {}
            }
        }
        Visit::Soft
    }

    /// `{x}`, `{x:spec}`, a spec's `{w}` hole: each value settles to its type.
    pub(super) fn placeholder(&mut self, n: NodeId) -> Visit {
        let t = self.tree;
        let is_spec = t.kind(n) == K::FormatSpec;
        let usize_ty = if is_spec { Some(self.s.types.intern(Type::Index { signed: false })) } else { None };
        for e in t.nodes(n) {
            match t.kind(e) {
                K::None | K::SpecText => {}
                K::FormatSpec => match self.side.state(e) {
                    NodeState::Deferred | NodeState::Unvisited => return Visit::Blocked,
                    NodeState::Poison => return Visit::Error,
                    _ => {}
                },
                _ => {
                    if let Some(usz) = usize_ty {
                        if let Err(v) = self.value(e).and_then(|v| self.fit(e, v, usz)) {
                            return v;
                        }
                    } else if let Err(v) = self.value(e).and_then(|v| self.settle(e, v)) {
                        return v;
                    }
                }
            }
        }
        Visit::Done(self.unit())
    }

    /// True when interpolated strings may evaluate directly to a compile-time `str`
    /// (inside `Code` functions and `#run` / computed expressions).
    pub(super) fn is_comptime_interp_ctx(&self) -> bool {
        self.header.is_code_fn()
            || self.s.entities.is_computed(self.me)
            || self.instance.as_ref().is_some_and(|of| of.run.is_some())
    }

    /// The library's `Text` (an interpolated string as it is), or the default `String`: what takes a string with
    /// run-time values without a lookup.
    pub(super) fn interp_target(&self, ty: TypeId) -> bool {
        let wk = &self.s.well_known;
        if let Type::Nominal { entity, .. } = self.s.types.get(ty)
            && Some(*entity) == wk.text
        {
            return true;
        }
        if self.is_comptime_interp_ctx()
            && matches!(
                wk.default_string.and_then(|e| self.s.entities.header(e)),
                Some(Header::Constant(crate::comptime::value::CtValue::Type(t))) if *t == ty
            )
        {
            return true;
        }
        matches!(
            wk.default_interp.and_then(|e| self.s.entities.header(e)),
            Some(Header::Constant(crate::comptime::value::CtValue::Type(t))) if *t == ty
        )
    }

    pub(super) fn fit_interp(&mut self, at: NodeId, n: NodeId, expected: TypeId) -> Result<(), Visit> {
        if expected == self.s.types.error() {
            self.side.set(n, NodeState::Done, Some(expected));
            return Ok(());
        }
        // `str` is a view of bytes that exist: an interpolated string makes new ones at run time,
        // but inside compile-time `Code` functions and `#run` expressions it evaluates to a compile-time `str`.
        if self.s.well_known.default_string.is_some() && self.default_type(DefaultType::String)? == expected {
            if self.is_comptime_interp_ctx() {
                self.side.set(n, NodeState::Done, Some(expected));
                return Ok(());
            }
            let help = "write `String` (it allocates), or pass it where a `Text` goes (`print`, `log`, `panic`)";
            return self.problem(at, Problem::InterpIntoStr.help(help));
        }

        let is_text = matches!(
            self.s.types.get(expected),
            Type::Nominal { entity, .. } if Some(*entity) == self.s.well_known.text
        );
        if !is_text {
            let hooks = self.methods(expected, self.s.common.from_text)?;
            if let Some(hook) = hooks.first() {
                self.header(hook.f)?;
                self.side.resolve(n, super::side::Resolution::Entity(hook.f));
            } else if !self.interp_target(expected) {
                return self.emit_mismatch(at, expected, None, Some("an interpolated string".into()), None);
            }
        }

        // Resolve runtime formatting types and each placeholder's `show` method.
        let wk = &self.s.well_known;
        let fmt_entities = [
            wk.text,
            wk.fmt_writer,
            wk.fmt_format,
            wk.fmt_text_align,
            wk.fmt_sign,
            wk.fmt_style,
            wk.fmt_debug_fields,
            wk.option,
            wk.dyn_ty,
            wk.slice,
        ];
        for ent in fmt_entities.into_iter().flatten() {
            self.header(ent)?;
        }

        if let (Some(_), Some(writer_ent)) = (self.s.well_known.fmt_format, self.s.well_known.fmt_writer) {
            let fmt_file = self.s.entities.get(writer_ent).file;
            let placeholders: SmallVec<[NodeId; 8]> = self
                .tree
                .nodes(n)
                .filter(|&c| self.tree.kind(c) == K::Placeholder)
                .collect();
            for p in placeholders {
                let spec_node = self.tree.child(p, 1);
                let _parsed = match parse_format_spec(self.s, self.tree, self.tokens, p) {
                    Ok(ps) => ps,
                    Err(msg) => {
                        let err_at = if self.tree.kind(spec_node) == K::FormatSpec { spec_node } else { p };
                        return self.problem(err_at, Problem::Arguments(format!("invalid format specifier: {msg}")));
                    }
                };
                let expr_node = self.tree.child(p, 0);
                let expr_ty = match self.side.ty(expr_node) {
                    Some(t) if t != self.s.types.unit() => t,
                    _ => self.value(expr_node).and_then(|v| self.settle(expr_node, v))?,
                };
                if expr_ty == self.s.types.error() {
                    continue;
                }
                // a binder of a generic body (`{self.x}` with `x: T`): each instance picks the formatter of its type
                if matches!(self.s.types.get(expr_ty), Type::Param { .. } | Type::Deferred) {
                    continue;
                }
                // a type prints as its Dark declaration string, formatted via `str.show`;
                // ensure nominal type headers are ready so `type_decl` can render their fields/variants.
                let names_type = expr_ty == self.s.types.type_type();
                if names_type {
                    let env = self.env();
                    let folded = {
                        let mut folder = crate::comptime::fold::Folder::with_caches(self.s, self.stages, self.caches);
                        folder.ty(&env, expr_node)
                    };
                    match folded {
                        Ok(ty_id) => {
                            if let Type::Nominal { entity, .. } = *self.s.types.get(ty_id) {
                                let _ = self.header(entity)?;
                            }
                        }
                        Err(crate::comptime::fold::Stop::Wait(k)) => return Err(Visit::Wait(k)),
                        Err(_) => {}
                    }
                }
                let expr_ty = if names_type { self.default_type(DefaultType::String)? } else { expr_ty };
                let methods = self.methods_with_extra_files(expr_ty, self.s.common.show, &[fmt_file])?;
                if let Some(chosen) = self.pick_fmt_method(&methods)? {
                    self.side.resolve(p, super::side::Resolution::Entity(chosen));
                } else if let Some(df) = self.s.well_known.fmt_debug_fields {
                    self.header(df)?;
                    self.side.resolve(p, super::side::Resolution::Entity(df));
                } else {
                    let found = self.ty_name(expr_ty);
                    return self.problem(
                        expr_node,
                        Problem::Mismatch { expected: "a type implementing `Display`".into(), found },
                    );
                }
            }
        }

        self.side.set(n, NodeState::Done, Some(expected));
        Ok(())
    }

    /// Selects the `(self, w: inout Dyn(Writer), f: Format)` method from `candidates`, resolving its header: one a type
    /// writes before the one a blanket `extend $T` gives every type of its shape (`str`'s own over a struct's).
    fn pick_fmt_method(&mut self, candidates: &[super::Method]) -> Result<Option<crate::ids::EntityId>, Visit> {
        for m in candidates {
            self.header(m.f)?;
        }
        let blanket = |m: &super::Method| {
            self.s.entities.get(m.f).owner.is_some_and(|x| {
                matches!(self.s.entities.header(x), Some(Header::Extension { target, .. }) if matches!(self.s.types.get(*target), Type::Param { .. }))
            })
        };
        let mut candidates: SmallVec<[super::Method; 4]> = candidates.iter().cloned().collect();
        candidates.sort_by_key(|m| blanket(m));
        for m in &candidates {
            self.header(m.f)?;
            if let Some(Header::Function(h)) = self.s.entities.header(m.f) {
                let run_params = h.params.iter().filter(|p| p.kind == crate::types::header::ParamKind::Run).count();
                if run_params == 3 {
                    return Ok(Some(m.f));
                }
            }
        }
        Ok(None)
    }
}

/// A width or precision value inside a format specifier (`{x:8}`, `{x:{w}}`, `{x:.2}`, `{x:.{p}}`).
#[derive(Clone, Copy, Debug, Default)]
pub(crate) enum SpecValue {
    #[default]
    None,
    Const(usize),
    Dynamic(NodeId),
}

/// Parsed `[fill][align][sign][#][0][width][,][.precision][type]` format specifier for a `K::Placeholder`.
#[derive(Clone, Debug)]
pub(crate) struct ParsedFormatSpec {
    /// `0=display, 1=hex, 2=upperHex, 3=binary, 4=octal, 5=exp, 6=upperExp`
    pub style: u8,
    pub pretty: bool,
    pub alternate: bool,
    /// `0=minus, 1=plus, 2=space`
    pub sign: u8,
    pub fill: u8,
    /// `None`, `Some(0=left)`, `Some(1=right)`, `Some(2=center)`
    pub align: Option<u8>,
    pub zero_pad: bool,
    pub thousands: bool,
    pub width: SpecValue,
    pub precision: SpecValue,
    /// True when the placeholder had `{expr=}` echo syntax.
    pub has_eq: bool,
    /// True when strings/chars should be quoted & escaped and whole floats keep `.0` (`{x=}`).
    pub nested: bool,
    /// A word in the `[type]` slot that is no built-in style (`{a:deg}`, `{a:.2rad}`): handed to the type's `show` as
    /// `Format.custom`, for it to read.
    pub custom: Box<[u8]>,
}

impl Default for ParsedFormatSpec {
    fn default() -> Self {
        Self {
            style: 0,
            pretty: false,
            alternate: false,
            sign: 0,
            fill: b' ',
            align: None,
            zero_pad: false,
            thousands: false,
            width: SpecValue::None,
            precision: SpecValue::None,
            has_eq: false,
            nested: false,
            custom: Box::new([]),
        }
    }
}

/// Parses a `K::Placeholder`'s optional `=` echo flag and `K::FormatSpec` (`[fill][align][sign][#][0][width][,][.precision][type]`).
pub(crate) fn parse_format_spec(
    s: &crate::session::Session,
    tree: &crate::syntax::Tree,
    tokens: &dark_lang_common::lexer::token_buffer::TokenizedBuffer<crate::syntax::Tok>,
    placeholder: NodeId,
) -> Result<ParsedFormatSpec, String> {
    let mut out = ParsedFormatSpec::default();
    let has_eq = tree.tokens(placeholder).any(|tok| tokens.get_kind(tok) == crate::syntax::Tok::Eq);
    out.has_eq = has_eq;
    let spec_node = tree.child(placeholder, 1);
    if tree.kind(spec_node) != K::FormatSpec {
        if has_eq {
            out.nested = true;
        }
        return Ok(out);
    }

    enum Piece<'a> {
        Text(&'a [u8]),
        Hole(NodeId),
    }

    let mut pieces: SmallVec<[Piece<'_>; 4]> = SmallVec::new();
    for c in tree.nodes(spec_node) {
        match tree.kind(c) {
            K::SpecText => {
                if let Some(tok) = tree.token(c)
                    && tokens.get_kind(tok) == crate::syntax::Tok::FormatSpec
                {
                    let lit = dark_lang_common::value_store::StringLiteralId::new(tokens.get_token_info(tok).payload);
                    let bytes = s.stores.string_literals().get(lit).as_bytes();
                    if !bytes.is_empty() {
                        pieces.push(Piece::Text(bytes));
                    }
                }
            }
            K::None => {}
            _ => pieces.push(Piece::Hole(c)),
        }
    }

    let mut pi = 0usize;
    let mut bi = 0usize;

    let advance_empty = |pi: &mut usize, bi: &mut usize| {
        while *pi < pieces.len() {
            match pieces[*pi] {
                Piece::Text(b) if *bi >= b.len() => {
                    *pi += 1;
                    *bi = 0;
                }
                _ => break,
            }
        }
    };

    let peek_byte = |pi: usize, bi: usize| -> Option<u8> {
        match pieces.get(pi)? {
            Piece::Text(b) => b.get(bi).copied(),
            Piece::Hole(_) => None,
        }
    };

    let peek_byte_at = |pi: usize, bi: usize, off: usize| -> Option<u8> {
        match pieces.get(pi)? {
            Piece::Text(b) => b.get(bi + off).copied(),
            Piece::Hole(_) => None,
        }
    };

    let parse_align_byte = |b: u8| -> Option<u8> {
        match b {
            b'<' => Some(0),
            b'>' => Some(1),
            b'^' => Some(2),
            _ => None,
        }
    };

    advance_empty(&mut pi, &mut bi);

    // 1. `[fill][align]`
    if let Some(b1) = peek_byte_at(pi, bi, 1)
        && let Some(al) = parse_align_byte(b1)
        && let Some(b0) = peek_byte(pi, bi)
    {
        out.fill = b0;
        out.align = Some(al);
        bi += 2;
        advance_empty(&mut pi, &mut bi);
    } else if let Some(b0) = peek_byte(pi, bi)
        && let Some(al) = parse_align_byte(b0)
    {
        out.align = Some(al);
        bi += 1;
        advance_empty(&mut pi, &mut bi);
    }

    // 2. `[sign]`
    if let Some(b) = peek_byte(pi, bi) {
        match b {
            b'+' => {
                out.sign = 1;
                bi += 1;
                advance_empty(&mut pi, &mut bi);
            }
            b'-' => {
                out.sign = 0;
                bi += 1;
                advance_empty(&mut pi, &mut bi);
            }
            b' ' => {
                out.sign = 2;
                bi += 1;
                advance_empty(&mut pi, &mut bi);
            }
            _ => {}
        }
    }

    // 3. `[#]`
    if peek_byte(pi, bi) == Some(b'#') {
        out.alternate = true;
        bi += 1;
        advance_empty(&mut pi, &mut bi);
    }

    // 4. `[0]`
    if peek_byte(pi, bi) == Some(b'0') {
        out.zero_pad = true;
        bi += 1;
        advance_empty(&mut pi, &mut bi);
    }

    // 5. `[width]` (dynamic `{w}` hole or ASCII digits)
    if let Some(Piece::Hole(hole)) = pieces.get(pi) {
        out.width = SpecValue::Dynamic(*hole);
        pi += 1;
        bi = 0;
        advance_empty(&mut pi, &mut bi);
    } else if peek_byte(pi, bi).is_some_and(|b| b.is_ascii_digit()) {
        let mut val: usize = 0;
        while let Some(b) = peek_byte(pi, bi)
            && b.is_ascii_digit()
        {
            val = val
                .checked_mul(10)
                .and_then(|v| v.checked_add((b - b'0') as usize))
                .ok_or_else(|| "format width overflows usize".to_string())?;
            bi += 1;
            advance_empty(&mut pi, &mut bi);
        }
        out.width = SpecValue::Const(val);
    }

    // 6. `[,]`
    if peek_byte(pi, bi) == Some(b',') {
        out.thousands = true;
        bi += 1;
        advance_empty(&mut pi, &mut bi);
    }

    // 7. `[.precision]`
    if peek_byte(pi, bi) == Some(b'.') {
        bi += 1;
        advance_empty(&mut pi, &mut bi);
        if let Some(Piece::Hole(hole)) = pieces.get(pi) {
            out.precision = SpecValue::Dynamic(*hole);
            pi += 1;
            bi = 0;
            advance_empty(&mut pi, &mut bi);
        } else if peek_byte(pi, bi).is_some_and(|b| b.is_ascii_digit()) {
            let mut val: usize = 0;
            while let Some(b) = peek_byte(pi, bi)
                && b.is_ascii_digit()
            {
                val = val
                    .checked_mul(10)
                    .and_then(|v| v.checked_add((b - b'0') as usize))
                    .ok_or_else(|| "format precision overflows usize".to_string())?;
                bi += 1;
                advance_empty(&mut pi, &mut bi);
            }
            out.precision = SpecValue::Const(val);
        } else {
            return Err("expected precision digits or `{expr}` after `.`".to_string());
        }
    }

    // 8. `[type]`: one built-in style letter, or a word the type reads (`custom`)
    let mut explicit_style = false;
    if let Some(Piece::Text(b)) = pieces.get(pi)
        && pi + 1 == pieces.len()
        && b.len() - bi > 1
        && b[bi].is_ascii_alphabetic()
        && b[bi..].iter().all(|c| c.is_ascii_alphanumeric() || *c == b'_')
    {
        out.custom = b[bi..].into();
        pi += 1;
        bi = 0;
    } else if let Some(b) = peek_byte(pi, bi) {
        let st = match b {
            b'x' => Some(1),
            b'X' => Some(2),
            b'b' => Some(3),
            b'o' => Some(4),
            b'e' => Some(5),
            b'E' => Some(6),
            _ => None,
        };
        if let Some(st) = st {
            out.style = st;
            explicit_style = true;
            bi += 1;
            advance_empty(&mut pi, &mut bi);
        }
    }

    if pi < pieces.len() {
        return match pieces[pi] {
            Piece::Hole(_) => Err("unexpected `{...}` hole in format specifier".to_string()),
            Piece::Text(b) => {
                let rem = std::str::from_utf8(&b[bi..]).unwrap_or("?");
                Err(format!("unexpected trailing characters `{rem}`"))
            }
        };
    }

    if out.alternate && !explicit_style {
        out.pretty = true;
    }
    if has_eq && !explicit_style {
        out.nested = true;
    }

    Ok(out)
}

/// The words of an IR body that state something the optimizer takes on trust, so a false one is undefined behaviour.
const ASSUMING: [&str; 10] =
    ["assume", "assume_alignment", "unreachable", "inbounds", "nsw", "nuw", "nnan", "ninf", "exact", "disjoint"];

/// The first of [`ASSUMING`] written in the IR under `body`, as an op's name (`llvm.intr.assume`), a flag (`inbounds`) or
/// a flag's value (`{overflowFlags = "nuw"}`). Comments are not tokens, and a string with a space in it is a message.
pub(crate) fn assuming_word(tree: &crate::syntax::Tree, tokens: &crate::syntax::Tokens, body: crate::syntax::NodeId) -> Option<&'static str> {
    use dark_lang_common::index::Index as _;
    let span = tree.span(body);
    (span.start_index().index()..span.end_index().index()).find_map(|i| {
        let text = tokens.get_token_text(dark_lang_common::lexer::token_buffer::TokenIndex::new(i as i32));
        if text.contains(' ') {
            return None;
        }
        text.trim_matches('"').split('.').find_map(|part| ASSUMING.into_iter().find(|&word| word == part))
    })
}
