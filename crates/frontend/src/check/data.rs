//! Data: tuples (and `t.0`, `t.x`), fixed arrays and indexing, raw pointers (`p.*`, auto-deref), and interpolated
//! strings (frontend-syntax.md sections 2, 21, 26, 27 and 33).

use dark_lang_common::value_store::IdentifierId;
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
            let found = format!("a tuple of {}", self.tuple_elems(n).len());
            let expected = self.ty_name(expected);
            return self.problem(at, Problem::Mismatch { expected, found });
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

    /// A vector's element type: `std.vec.Vec(T)`.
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

    /// A dictionary's key and value types: `std.dict.Dict(K, V)`.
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

    pub(super) fn fit_array(&mut self, at: NodeId, n: NodeId, expected: TypeId) -> Result<(), Visit> {
        let elems: SmallVec<[NodeId; 8]> = self.tree.nodes(n).collect();
        let (elem, expected_len) = match self.array_parts(expected) {
            Some((elem, len)) => (elem, Some(len)),
            None => match self.vec_elem(expected).or_else(|| self.slice_elem(expected)) {
                Some(elem) => (elem, None),
                None if expected == self.s.types.error() => return Ok(()),
                None => {
                    let expected = self.ty_name(expected);
                    return self.problem(at, Problem::Mismatch { expected, found: "an array literal".into() });
                }
            },
        };
        if let Some(len) = expected_len
            && elems.len() as u64 != len
        {
            let expected = self.ty_name(expected);
            let found = format!("{} element(s)", elems.len());
            return self.problem(at, Problem::Mismatch { expected, found });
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
            return self.unchecked(n, "a dictionary literal without `std.dict.Dict`");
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
                let expected = self.ty_name(expected);
                return self.problem(at, Problem::Mismatch { expected, found: "a dictionary literal".into() });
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
            return Err(self.unchecked(at, "a dictionary literal without `std.dict.Dict`"));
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
            Type::Array { elem, .. } | Type::MemRef { elem } => Some(*elem),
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
                    deref_steps.push(super::side::DerefAction {
                        method: step.deref_method,
                        mode_binder: step.mode_binder,
                        target_ty: step.target,
                        mode: super::side::DerefUseMode::Mut,
                    });
                } else {
                    if step.is_unsafe && !self.in_unsafe(n) {
                        let help = "indexing through an `@unsafe` `Deref` type requires `unsafe`";
                        return self.needs_unsafe(n, "indexing through an unsafe dereference", help);
                    }
                    deref_steps.push(super::side::DerefAction {
                        method: step.deref_method,
                        mode_binder: step.mode_binder,
                        target_ty: step.target,
                        mode: super::side::DerefUseMode::Read,
                    });
                }
                cur = step.target;
                if matches!(self.s.types.get(cur), Type::Array { .. } | Type::MemRef { .. }) {
                    let elem = match self.s.types.get(cur) {
                        Type::Array { elem, .. } | Type::MemRef { elem } => *elem,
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

    /// Whether subscript node `n` appears in a mutating place position (`a[i] = v`, `a[i].x = v`, `a[i] += v`, `&a[i]`, `inout a[i]`).
    fn is_mut_index_context(&mut self, mut n: NodeId) -> bool {
        let t = self.tree;
        let c = &self.s.common;
        while let Some(p) = self.parent(n) {
            match t.kind(p) {
                K::Paren => n = p,
                K::Member | K::Index if t.child(p, 0) == n => n = p,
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
                _ => return false,
            }
        }
        false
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
                if let Some(m) = step.deref_method {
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
                K::Paren | K::Unsafe => n = p,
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

    /// `p.*`: dereferences any type implementing `Deref` (handling `.in`, `.inout`, and `.move`).
    pub(super) fn postfix(&mut self, n: NodeId) -> Visit {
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
                            steps: smallvec::smallvec![super::side::DerefAction {
                                method: step.deref_method,
                                mode_binder: step.mode_binder,
                                target_ty: step.target,
                                mode: super::side::DerefUseMode::Mut,
                            }],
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
                            steps: smallvec::smallvec![super::side::DerefAction {
                                method: step.deref_method,
                                mode_binder: step.mode_binder,
                                target_ty: step.target,
                                mode: super::side::DerefUseMode::Move,
                            }],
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
                        steps: smallvec::smallvec![super::side::DerefAction {
                            method: step.deref_method,
                            mode_binder: step.mode_binder,
                            target_ty: step.target,
                            mode: super::side::DerefUseMode::Read,
                        }],
                    },
                );
                Ok(step.target)
            }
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
            steps.push(super::side::DerefAction {
                method: step.deref_method,
                mode_binder: step.mode_binder,
                target_ty: step.target,
                mode: super::side::DerefUseMode::Read,
            });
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
        for e in t.nodes(n) {
            match t.kind(e) {
                K::None | K::SpecText => {}
                K::FormatSpec => match self.side.state(e) {
                    NodeState::Deferred | NodeState::Unvisited => return Visit::Blocked,
                    NodeState::Poison => return Visit::Error,
                    _ => {}
                },
                _ => {
                    if let Err(v) = self.value(e).and_then(|v| self.settle(e, v)) {
                        return v;
                    }
                }
            }
        }
        Visit::Done(self.unit())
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
        if self.header.is_code_fn()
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
        let done = |c: &mut Self| {
            c.side.set(n, NodeState::Done, Some(expected));
            Ok(())
        };
        if expected == self.s.types.error() || self.interp_target(expected) {
            return done(self);
        }
        // `str` is a view of bytes that exist: an interpolated string makes new ones at run time,
        // but inside compile-time `Code` functions (`assert`, etc.) it evaluates to a compile-time `str`.
        if self.s.well_known.default_string.is_some() && self.default_type(DefaultType::String)? == expected {
            if self.header.is_code_fn() {
                return done(self);
            }
            let help = "write `String` (it allocates), or pass it where a `Text` goes (`print`, `log`, `panic`)";
            return self.problem(at, Problem::InterpIntoStr.help(help));
        }
        // a type with the `FromInterpolation` hook
        if !self.methods(expected, self.s.common.from_text)?.is_empty() {
            return done(self);
        }
        let expected = self.ty_name(expected);
        self.problem(at, Problem::Mismatch { expected, found: "an interpolated string".into() })
    }
}
