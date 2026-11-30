//! Lowering a function's core (`desugar::core`) to DIL for [`FnCx`]: values, calls, structs, `#ir`, and control.
//!
//! Locals assigned after they are declared live in one-element slots (`memref<T>`, made at the function's start), so no
//! loop carries values; DIL's `mem2reg` turns them back into SSA values. Control picks the strongest form it can be:
//! - a `Counted` loop no `break`/`continue`/`return` leaves is `affine.for` when its bounds are affine operands (constants;
//!   at the function's top level any value; inside an affine loop its counters), else `scf.for`;
//! - a `While` no exit leaves is `scf.while`;
//! - a loop something leaves is `cf` blocks (a header, its body, its exit);
//! - an `if` is `cf` branches, inside `scf.execute_region` where the region must stay one block (a structured loop's body).

use dark_lang_common::index::Index;
use dark_lang_common::lexer::token_buffer::TokenIndex;
use dark_lang_dil::builder::prelude::*;
use dark_lang_dil::parser::convert::Section;
use smallvec::SmallVec;

use super::{FnCx, Instance, Lowerer, Slot, place};
use crate::comptime::value::CtValue;
use crate::desugar::core::{Arg, CoreId, Kind, LocalId};
use crate::ids::TypeId;
use crate::syntax::forms::BuiltinForm;
use crate::syntax::{NodeId, NodeKind as K};
use crate::types::header::Header;
use crate::types::ty::Type;

/// Where a loop's `continue` and `break` go, when it is `cf` blocks.
#[derive(Clone, Copy)]
pub(crate) struct Targets {
    pub(super) next: Block,
    pub(super) exit: Block,
}

impl<'a> FnCx<'a> {
    /// Whether a function's body is one `#ir` snippet: `= #ir { … }` or `{ return #ir { … } }`.
    pub(super) fn is_ir_only(&self, body: NodeId) -> bool {
        let t = self.tree;
        let ir = |n: NodeId| t.kind(n) == K::Form && t.builtin_form(n) == Some(BuiltinForm::IrSnippet);
        match t.kind(body) {
            K::ExprBody => ir(t.child(body, 0)),
            K::Block => {
                let stmts: SmallVec<[NodeId; 2]> = t.nodes(body).collect();
                match stmts.as_slice() {
                    [one] if t.kind(*one) == K::Return => ir(t.child(*one, 0)),
                    [one] => ir(*one),
                    _ => false,
                }
            }
            _ => false,
        }
    }

    /// The ops made from here on point at `n` in the source.
    #[inline]
    pub(super) fn locate(&self, b: &mut Builder, source: u32, n: NodeId) {
        let span = self.tree.span(n);
        let loc = b.loc_tokens(source, span.start_index().value() as u32, span.end_index().value() as u32);
        b.set_loc(Some(loc));
    }

    /// The slots of the locals assigned after they are declared (and the counters of loops that are `cf` blocks), made at
    /// the function's start so a loop allocates nothing.
    pub(super) fn slots(&mut self, lw: &mut Lowerer, b: &mut Builder) -> Result<(), String> {
        let core = self.core;
        let mut need: Vec<bool> = core.locals.iter().map(|l| l.assigned).collect();
        for node in &core.nodes {
            if let Kind::Counted { var, exits: true, .. } = node.kind {
                need[var.0 as usize] = true;
            }
        }
        self.slots = Vec::with_capacity(core.locals.len());
        for (i, local) in core.locals.iter().enumerate() {
            let slot = match (need[i], self.ir(lw, local.at, local.ty)?) {
                (true, Some(ty)) => {
                    let m = b.memref::<i64>(&[], ty);
                    Slot::Mem(b.alloca(m, &[]))
                }
                _ => Slot::None,
            };
            self.slots.push(slot);
        }
        Ok(())
    }

    // MARK: Values

    /// The value of core node `id`; none for one of no run-time value (`()`, a branch that left).
    pub(super) fn lower(&mut self, lw: &mut Lowerer, b: &mut Builder, source: u32, id: CoreId) -> Result<Option<Value>, String> {
        let core = self.core;
        let node = core.node(id);
        let (at, ty) = (node.at, node.ty);
        self.locate(b, source, at);
        match &node.kind {
            Kind::Unit => Ok(None),
            Kind::Int(v) => Ok(self.ir(lw, at, ty)?.map(|t| b.const_int(t, *v))),
            Kind::Real(n) => self.real(lw, b, *n, ty),
            Kind::Bool(v) => Ok(Some(b.const_bool(*v))),
            Kind::Const(v) => {
                let ty = self.concrete(ty);
                self.constant(lw, b, at, ty, v)
            }
            Kind::Fold(n) => {
                let ty = self.concrete(ty);
                let v = self.fold_value(*n)?;
                self.constant(lw, b, at, ty, &v)
            }
            Kind::Bytes(bytes) => self.bytes(lw, b, at, bytes).map(Some),
            Kind::Local(l) => Ok(self.read(b, *l)),
            Kind::Param(i) => Ok(self.params.get(*i as usize).copied().flatten()),
            Kind::Call { f, args } => self.call(lw, b, source, id, *f, args),
            Kind::Struct(fields) => {
                let ty = self.concrete(ty);
                let (_, h, _) = self.record(ty).ok_or_else(|| self.not_yet(at, "a value of a type that is no struct"))?;
                let mut values = SmallVec::<[Value; 4]>::new();
                for &f in fields.iter() {
                    values.push(self.field_value(lw, b, source, f)?);
                }
                if self.transparent(h) {
                    return Ok(values.into_iter().next());
                }
                let ir = self.ir(lw, at, ty)?.ok_or_else(|| self.not_yet(at, "a struct of no run-time value"))?;
                self.locate(b, source, at);
                Ok(Some(b.struct_make(ir, &values)))
            }
            Kind::Tuple(elems) => {
                let ir = self.ir(lw, at, ty)?.ok_or_else(|| self.not_yet(at, "a tuple of no run-time value"))?;
                let mut values = SmallVec::<[Value; 4]>::new();
                for &e in elems.iter() {
                    values.push(self.field_value(lw, b, source, e)?);
                }
                self.locate(b, source, at);
                Ok(Some(b.struct_make(ir, &values)))
            }
            Kind::Field { base, name } => {
                let bty = self.concrete(core.node(*base).ty);
                let (_, h, _) = self.record(bty).ok_or_else(|| self.not_yet(at, "a member of a value that is no struct"))?;
                let value = self.lower(lw, b, source, *base)?.ok_or_else(|| self.not_yet(at, "a struct of no run-time value"))?;
                // a `()` field: no run-time value to read
                if self.ir(lw, at, ty)?.is_none() {
                    return Ok(None);
                }
                if self.transparent(h) {
                    return Ok(Some(value));
                }
                self.locate(b, source, at);
                Ok(Some(b.struct_extract(value, self.s.stores.identifiers().get(*name))))
            }
            Kind::Ir { form, values, types } => self.ir_snippet(lw, b, source, *form, values, types, ty),
            Kind::Block { stmts, value } => {
                for &st in stmts.iter() {
                    if b.is_terminated() {
                        return Ok(None);
                    }
                    self.lower(lw, b, source, st)?;
                }
                match value {
                    Some(v) if !b.is_terminated() => self.lower(lw, b, source, *v),
                    _ => Ok(None),
                }
            }
            Kind::Let { local, value } => {
                let v = self.lower(lw, b, source, *value)?;
                match (self.slots[local.0 as usize], v) {
                    (Slot::Mem(m), Some(v)) => b.store(v, m, &[]),
                    (_, Some(v)) => self.slots[local.0 as usize] = Slot::Value(v),
                    _ => {}
                }
                if self.top {
                    self.symbols.insert(*local);
                }
                Ok(None)
            }
            Kind::Assign { local, value } => {
                let v = self.lower(lw, b, source, *value)?;
                match (self.slots[local.0 as usize], v) {
                    (Slot::Mem(m), Some(v)) => b.store(v, m, &[]),
                    (_, None) => {}
                    _ => return Err(self.not_yet(at, "an assignment to a local with no slot")),
                }
                Ok(None)
            }
            Kind::If { cond, then, otherwise } => self.if_(lw, b, source, at, ty, *cond, *then, *otherwise),
            Kind::While { id: loop_id, cond, body, exits } => {
                if *exits {
                    self.cf_loop(lw, b, source, *loop_id, None, *cond, *body)
                } else {
                    self.scf_while(lw, b, source, *cond, *body)
                }
            }
            Kind::Counted { id: loop_id, var, start, end, step, inclusive, body, exits } => {
                let counted = Counted { var: *var, start: *start, end: *end, step: *step, inclusive: *inclusive };
                if *exits {
                    self.cf_loop(lw, b, source, *loop_id, Some(counted), None, *body)
                } else {
                    self.counted(lw, b, source, at, counted, *body)
                }
            }
            Kind::Break(l) | Kind::Continue(l) => {
                let targets = self.loops.get(l).copied().ok_or_else(|| self.not_yet(at, "a jump out of a structured loop"))?;
                let to = if matches!(node.kind, Kind::Break(_)) { targets.exit } else { targets.next };
                b.br(to, &[]);
                Ok(None)
            }
            Kind::Return(v) => {
                let values: SmallVec<[Value; 1]> = match v {
                    Some(v) => self.lower(lw, b, source, *v)?.into_iter().collect(),
                    None => SmallVec::new(),
                };
                if !b.is_terminated() {
                    b.ret(&values);
                }
                Ok(None)
            }
        }
    }

    /// A local's value: its SSA value, or its slot's.
    fn read(&mut self, b: &mut Builder, l: LocalId) -> Option<Value> {
        match self.slots[l.0 as usize] {
            Slot::Mem(m) => Some(b.load(m, &[])),
            Slot::Value(v) => Some(v),
            Slot::None => None,
        }
    }

    /// A field's or an element's value: a `()` one is an empty struct in its aggregate's layout.
    fn field_value(&mut self, lw: &mut Lowerer, b: &mut Builder, source: u32, id: CoreId) -> Result<Value, String> {
        let at = self.core.node(id).at;
        match self.lower(lw, b, source, id)? {
            Some(v) => Ok(v),
            None => Ok(b.struct_make(self.empty(at)?, &[])),
        }
    }

    /// A float literal at its concrete format: rounded once, to nearest.
    fn real(&mut self, lw: &mut Lowerer, b: &mut Builder, n: NodeId, ty: TypeId) -> Result<Option<Value>, String> {
        let at = self.tree.token(n).expect("a literal's token");
        let ty = self.concrete(ty);
        let kind = match self.s.types.get(ty) {
            Type::Float { format, lanes: 1 } => crate::lower::types::float_kind(*format),
            _ => return Err(self.not_yet(n, "a float literal of a type that is no float")),
        };
        let r = self.tokens.value_store.get_real(&self.tokens.get_real_literal(at));
        let value = dark_lang_dil::vm::num::literal(kind, &r.mantissa, &r.exponent, r.is_decimal)
            .and_then(|v| v.float())
            .map_err(|e| self.not_yet(n, &format!("a float literal ({e})")))?;
        let ir = self.ir(lw, n, ty)?.ok_or_else(|| self.not_yet(n, "a float of no type"))?;
        Ok(Some(b.const_float(ir, value)))
    }

    /// A call of `f` with `args` (in the parameters' order): its instance from the arguments' types, then `func.call`.
    fn call(&mut self, lw: &mut Lowerer, b: &mut Builder, source: u32, id: CoreId, f: crate::ids::EntityId, args: &[Arg]) -> Result<Option<Value>, String> {
        let core = self.core;
        let at = core.node(id).at;
        let Some(Header::Function(h)) = self.s.entities.header(f) else {
            return Err(self.not_yet(at, "a call of something that is no function"));
        };
        // the instance: each binder's type from its argument, the extension's from the receiver
        let binders: Box<[Option<TypeId>]> = if h.is_plain {
            Box::new([])
        } else {
            let mut binders: SmallVec<[Option<TypeId>; 4]> = SmallVec::from_elem(None, h.params.len());
            let mut generic = false;
            for (i, (p, a)) in h.params.iter().zip(args).enumerate() {
                match a {
                    Arg::Value(v) => {
                        if let Type::Param { owner, index } = *self.s.types.get(p.ty)
                            && owner == f
                            && (index as usize) < binders.len()
                        {
                            binders[index as usize] = Some(self.concrete(core.node(*v).ty));
                            generic = true;
                        }
                    }
                    // `$U: type`: the type the argument names is the instance's
                    Arg::Type(n) => {
                        binders[i] = Some(self.fold_type(*n)?);
                        generic = true;
                    }
                }
            }
            if generic { binders.into_iter().collect() } else { Box::new([]) }
        };
        let mut ext: Box<[CtValue]> = Box::new([]);
        if let Some(x) = self.s.entities.get(f).owner
            && let Some(Header::Extension { target, binders: eb, .. }) = self.s.entities.header(x)
            && !eb.is_empty()
        {
            let receiver = match args.first() {
                Some(Arg::Value(r)) => Some(self.concrete(core.node(*r).ty)),
                _ => None,
            };
            let mut binds: SmallVec<[Option<CtValue>; 2]> = SmallVec::from_elem(None, eb.len());
            if let Some(r) = receiver {
                crate::types::subst::unify(self.s, *target, r, x, &mut binds);
            }
            match binds.into_iter().collect::<Option<Box<[CtValue]>>>() {
                Some(a) => ext = a,
                None => return Err(self.not_yet(at, "a call of a generic extension's member whose receiver doesn't say its arguments")),
            }
        }
        let name = lw.name(self.s, Instance { f, binders, ext })?;
        let mut values: SmallVec<[Value; 4]> = SmallVec::new();
        for a in args {
            if let Arg::Value(v) = a
                && let Some(v) = self.lower(lw, b, source, *v)?
            {
                values.push(v);
            }
        }
        self.locate(b, source, at);
        let result: SmallVec<[Ty; 1]> = self.ir(lw, at, core.node(id).ty)?.into_iter().collect();
        let out = b.op("func.call").operands(&values).results(&result).attr("callee", Attr::sym(name)).build();
        Ok(out.iter().next().copied())
    }

    /// `bytes` as a `Slice(u8)`: a read-only global of them, its address and its length.
    pub(super) fn bytes(&mut self, lw: &mut Lowerer, b: &mut Builder, n: NodeId, bytes: &[u8]) -> Result<Value, String> {
        let global = match lw.strings.get(bytes) {
            Some(g) => g.clone(),
            None => {
                let g = format!("str${}${}", lw.module, lw.strings.len());
                lw.strings.insert(bytes.to_vec(), g.clone());
                g
            }
        };
        // `Slice(u8)`: its fields by name, `ptr` the global's address and `len` its length
        let slice_entity = self.s.well_known.slice.ok_or_else(|| self.not_yet(n, "a string without the library's `Slice`"))?;
        let u8_ty = self.s.types.intern(Type::Int { bits: 8, lanes: 1, signed: false });
        let slice = self.s.types.intern(Type::Nominal { entity: slice_entity, args: Box::new([CtValue::Type(u8_ty)]) });
        let slice_ir = self.ir(lw, n, slice)?.ok_or_else(|| self.not_yet(n, "a slice of no run-time value"))?;
        let ptr = b.ptr();
        let address = b.op("llvm.mlir.addressof").attr("global_name", Attr::sym(global)).result(ptr).build().iter().next().copied();
        let len = b.const_index(bytes.len() as i64);
        let Some(Header::Record(h)) = self.s.entities.header(slice_entity) else {
            return Err(self.not_yet(n, "a string without the library's `Slice`"));
        };
        let c = &self.s.common;
        let mut fields = SmallVec::<[Value; 2]>::new();
        for f in h.fields.iter().filter(|f| !f.compile_time) {
            if f.name == c.ptr {
                fields.push(address.ok_or_else(|| self.not_yet(n, "a string's address"))?);
            } else if f.name == c.len_field {
                fields.push(len);
            } else {
                let other = self.s.stores.identifiers().get(f.name);
                return Err(self.not_yet(n, &format!("a `Slice` with a field `{other}`")));
            }
        }
        Ok(b.struct_make(slice_ir, &fields))
    }

    /// The IR type of `()` where a layout holds one (a struct's field): an empty struct.
    pub(super) fn empty(&self, n: NodeId) -> Result<Ty, String> {
        crate::types::layout::Sizer::eager(self.s, self.stages)
            .ir(self.s.types.unit())
            .map(Ty::from_ir)
            .map_err(|_| self.not_yet(n, "a `()` field"))
    }

    /// `#ir(%x = v, !T = type) -> R { IR }`: the IR converted where it is, with the parameters, the bindings' values and
    /// the bound types named as it names them.
    #[allow(clippy::too_many_arguments)]
    fn ir_snippet(
        &mut self,
        lw: &mut Lowerer,
        b: &mut Builder,
        source: u32,
        n: NodeId,
        binds: &[(dark_lang_common::value_store::IdentifierId, CoreId)],
        type_binds: &[(dark_lang_common::value_store::IdentifierId, NodeId)],
        ty: TypeId,
    ) -> Result<Option<Value>, String> {
        let t = self.tree;
        let body = t.child(n, 2);
        let ids = self.s.stores.identifiers();
        let mut values: SmallVec<[(dark_lang_common::value_store::IdentifierId, Value); 4]> =
            self.h.params.iter().map(|p| p.name).zip(self.params.iter().copied()).filter_map(|(n, v)| Some((n, v?))).collect();
        for &(name, v) in binds {
            let at = self.core.node(v).at;
            let v = self.lower(lw, b, source, v)?.ok_or_else(|| self.not_yet(at, "a binding of no run-time value"))?;
            values.push((name, v));
        }
        let mut types: SmallVec<[(&str, Ty); 2]> = SmallVec::new();
        for &(name, written) in type_binds {
            let folded = self.fold_type(written)?;
            let ir = self.ir(lw, written, folded)?.ok_or_else(|| self.not_yet(written, "a type of no run-time value"))?;
            types.push((ids.get(name), ir));
        }
        let results: SmallVec<[Ty; 1]> = self.ir(lw, n, ty)?.into_iter().collect();
        let tokens = self.s.sources.lexed_arc(self.file).clone();
        let open = TokenIndex::new(t.span(body).start_index().value() + 1);
        // parsed with the file; one that didn't parse was reported then, and its body never checked
        let cst = t.ir_section(body).ok_or_else(|| format!("the IR at {} didn't parse", place(self.s, self.file, open)))?;
        let consumer = self.s.consumer.clone();
        let section = Section { buf: tokens, cst, source };
        self.locate(b, source, n);
        let out = b
            .ir_section(section, &values, &types, &results, &consumer, self.s.codes.clone())
            .ok_or_else(|| format!("the IR at {} doesn't convert", place(self.s, self.file, open)))?;
        Ok(out.iter().next().copied())
    }

    // MARK: Control

    /// `if`: `cf` branches to a join block that takes the value; inside `scf.execute_region` where the region must stay one
    /// block.
    #[allow(clippy::too_many_arguments)]
    fn if_(
        &mut self,
        lw: &mut Lowerer,
        b: &mut Builder,
        source: u32,
        at: NodeId,
        ty: TypeId,
        cond: CoreId,
        then: CoreId,
        otherwise: Option<CoreId>,
    ) -> Result<Option<Value>, String> {
        // inside an affine loop, an affine condition keeps the body affine
        if self.affine_depth > 0
            && let Some((constraints, swap)) = self.affine_condition(cond)
        {
            let (first, second) = if swap { (otherwise, Some(then)) } else { (Some(then), otherwise) };
            return self.affine_branches(lw, b, source, at, ty, &constraints, first, second);
        }
        if !self.single_block {
            return self.branches(lw, b, source, at, ty, cond, then, otherwise);
        }
        let results: SmallVec<[Ty; 1]> = self.ir(lw, at, ty)?.into_iter().collect();
        let mut failed = None;
        let saved = (self.single_block, self.top);
        (self.single_block, self.top) = (false, false);
        let out = b.execute_region(&results, |b| match self.branches(lw, b, source, at, ty, cond, then, otherwise) {
            Ok(v) => v.into_iter().collect::<Values>(),
            Err(e) => {
                failed = Some(e);
                Values::new()
            }
        });
        (self.single_block, self.top) = saved;
        match failed {
            Some(e) => Err(e),
            None => Ok(out.iter().next().copied()),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn branches(
        &mut self,
        lw: &mut Lowerer,
        b: &mut Builder,
        source: u32,
        at: NodeId,
        ty: TypeId,
        cond: CoreId,
        then: CoreId,
        otherwise: Option<CoreId>,
    ) -> Result<Option<Value>, String> {
        let c = self.lower(lw, b, source, cond)?.ok_or_else(|| self.not_yet(at, "a condition of no value"))?;
        let result = self.ir(lw, at, ty)?;
        let args: SmallVec<[Ty; 1]> = result.into_iter().collect();
        let then_block = b.block(&[]);
        let else_block = otherwise.map(|_| b.block(&[]));
        // the join: made now when the `else` edge goes to it, else when a branch first falls through
        let mut join = if else_block.is_none() { Some(b.block(&args)) } else { None };
        let false_edge = else_block.or(join).expect("an else edge");
        b.cond_br(c, (then_block, &[]), (false_edge, &[]));
        for (block, arm) in std::iter::once((then_block, then)).chain(else_block.zip(otherwise)) {
            b.at(block);
            let v = self.lower(lw, b, source, arm)?;
            if !b.is_terminated() {
                let target = *join.get_or_insert_with(|| b.block(&args));
                let values: SmallVec<[Value; 1]> = if result.is_some() { v.into_iter().collect() } else { SmallVec::new() };
                b.br(target, &values);
            }
        }
        match join {
            Some(j) => {
                b.at(j);
                Ok(result.map(|_| b.block_arg(j, 0)))
            }
            // every branch left: what follows isn't reached
            None => Ok(None),
        }
    }

    /// `affine.if`: `first` where the constraints hold, `second` where they don't; each region stays one block.
    #[allow(clippy::too_many_arguments)]
    fn affine_branches(
        &mut self,
        lw: &mut Lowerer,
        b: &mut Builder,
        source: u32,
        at: NodeId,
        ty: TypeId,
        constraints: &[(Linear, bool)],
        first: Option<CoreId>,
        second: Option<CoreId>,
    ) -> Result<Option<Value>, String> {
        // the dimensions: the counters the constraints name, in order
        let mut dims: SmallVec<[LocalId; 4]> = SmallVec::new();
        for (lin, _) in constraints {
            for &(l, _) in &lin.terms {
                if !dims.contains(&l) {
                    dims.push(l);
                }
            }
        }
        let operands: SmallVec<[Value; 4]> = dims.iter().map(|l| self.ivs[l]).collect();
        let set = b.affine_set(dims.len() as u32, 0, |e| {
            constraints
                .iter()
                .map(|(lin, eq)| {
                    let mut acc = e.c(lin.constant as i64);
                    for &(l, coef) in &lin.terms {
                        let pos = dims.iter().position(|d| *d == l).expect("a dimension") as u32;
                        let mut term = e.d(pos);
                        if coef != 1 {
                            let k = e.c(coef as i64);
                            term = e.mul(term, k);
                        }
                        acc = e.add(acc, term);
                    }
                    (acc, *eq)
                })
                .collect()
        });
        let results: SmallVec<[Ty; 1]> = self.ir(lw, at, ty)?.into_iter().collect();
        let has_value = !results.is_empty();
        let saved = self.top;
        self.top = false;
        // the builder runs the two regions' closures one after the other: they share the lowering through a cell
        let state = std::cell::RefCell::new((&mut *self, &mut *lw, None::<String>));
        let arm = |b: &mut Builder, arm: Option<CoreId>| -> Values {
            let (fx, lw, failed) = &mut *state.borrow_mut();
            let Some(arm) = arm else { return Values::new() };
            match fx.lower(lw, b, source, arm) {
                Ok(Some(v)) if has_value => [v].into_iter().collect(),
                Ok(_) => Values::new(),
                Err(e) => {
                    *failed = Some(e);
                    Values::new()
                }
            }
        };
        let out = b.affine_if(set, &operands, &[], &results, |b| arm(b, first), |b| arm(b, second));
        let failed = state.into_inner().2;
        self.top = saved;
        match failed {
            Some(e) => Err(e),
            None => Ok(out.iter().next().copied()),
        }
    }

    /// `c` as affine constraints over the enclosing affine loops' counters, each `== 0` (true) or `>= 0` (false): a
    /// comparison of integers, or several joined by `&&`. The flag: the constraints hold where `c` is false (`!=`).
    fn affine_condition(&self, c: CoreId) -> Option<(Vec<(Linear, bool)>, bool)> {
        let core = self.core;
        // `a && b` (desugared to `if a { b } else { false }`): both sets of constraints
        if let Kind::If { cond, then, otherwise: Some(o) } = &core.node(c).kind
            && matches!(core.node(*o).kind, Kind::Bool(false))
        {
            let (mut left, false) = self.affine_condition(*cond)? else { return None };
            let (right, false) = self.affine_condition(*then)? else { return None };
            left.extend(right);
            return Some((left, false));
        }
        let Kind::Call { f, args } = &core.node(c).kind else { return None };
        let [Arg::Value(a), Arg::Value(b)] = args.as_ref() else { return None };
        let op = self.op_name(*f)?;
        if !self.is_integer(*a) || !self.is_integer(*b) {
            return None;
        }
        let (x, y) = (self.linear(*a)?, self.linear(*b)?);
        let one = Linear { constant: 1, terms: SmallVec::new() };
        let constraint = match op {
            "<" => (y.sub(&x).sub(&one), false),
            "<=" => (y.sub(&x), false),
            ">" => (x.sub(&y).sub(&one), false),
            ">=" => (x.sub(&y), false),
            "==" | "!=" => (x.sub(&y), true),
            _ => return None,
        };
        Some((vec![constraint], op == "!="))
    }

    /// An integer expression as `constant + Σ coef * counter`: constants, affine loop counters, `+`, `-`, `*` by a
    /// constant. Its value is the exact one (an affine condition doesn't trap where `+` of the type would overflow).
    fn linear(&self, id: CoreId) -> Option<Linear> {
        match &self.core.node(id).kind {
            Kind::Int(v) | Kind::Const(CtValue::Int(v)) => Some(Linear { constant: *v, terms: SmallVec::new() }),
            Kind::Local(l) if self.affine_ivs.contains(l) => Some(Linear { constant: 0, terms: [(*l, 1)].into_iter().collect() }),
            Kind::Call { f, args } => {
                let op = self.op_name(*f)?;
                match (op, args.as_ref()) {
                    ("-", [Arg::Value(a)]) => Some(Linear::default().sub(&self.linear(*a)?)),
                    ("+", [Arg::Value(a), Arg::Value(b)]) => Some(self.linear(*a)?.add(&self.linear(*b)?)),
                    ("-", [Arg::Value(a), Arg::Value(b)]) => Some(self.linear(*a)?.sub(&self.linear(*b)?)),
                    ("*", [Arg::Value(a), Arg::Value(b)]) => {
                        let (x, y) = (self.linear(*a)?, self.linear(*b)?);
                        match (x.terms.is_empty(), y.terms.is_empty()) {
                            (true, _) => Some(y.scale(x.constant)),
                            (_, true) => Some(x.scale(y.constant)),
                            _ => None,
                        }
                    }
                    _ => None,
                }
            }
            _ => None,
        }
    }

    /// The spelling of an operator function (`<`, `+`), when `f` is one.
    fn op_name(&self, f: crate::ids::EntityId) -> Option<&'static str> {
        let name = self.s.entities.get(f).name?;
        let text = self.s.stores.identifiers().get(name);
        ["<", "<=", ">", ">=", "==", "!=", "+", "-", "*"].into_iter().find(|op| *op == text)
    }

    /// Whether core node `id` is a scalar integer.
    fn is_integer(&self, id: CoreId) -> bool {
        matches!(self.s.types.get(self.concrete(self.core.node(id).ty)), Type::Int { lanes: 1, .. } | Type::Index { .. })
    }

    /// `while c { }` that nothing leaves: `scf.while`.
    fn scf_while(&mut self, lw: &mut Lowerer, b: &mut Builder, source: u32, cond: Option<CoreId>, body: CoreId) -> Result<Option<Value>, String> {
        let saved = (self.single_block, self.top);
        (self.single_block, self.top) = (true, false);
        // the builder runs the two regions' closures one after the other: they share the lowering through a cell
        let state = std::cell::RefCell::new((&mut *self, &mut *lw, None::<String>));
        b.while_loop(
            &[],
            &[],
            |b, _| {
                let (fx, lw, failed) = &mut *state.borrow_mut();
                let c = match cond {
                    Some(c) => match fx.lower(lw, b, source, c) {
                        Ok(Some(v)) => v,
                        Ok(None) => b.const_bool(false),
                        Err(e) => {
                            *failed = Some(e);
                            b.const_bool(false)
                        }
                    },
                    None => b.const_bool(true),
                };
                (c, Values::new())
            },
            |b, _| {
                let (fx, lw, failed) = &mut *state.borrow_mut();
                if failed.is_none()
                    && let Err(e) = fx.lower(lw, b, source, body)
                {
                    *failed = Some(e);
                }
                Values::new()
            },
        );
        let failed = state.into_inner().2;
        (self.single_block, self.top) = saved;
        failed.map_or(Ok(None), Err)
    }

    /// A counted loop nothing leaves: `affine.for` when its bounds are affine operands, else `scf.for`.
    fn counted(&mut self, lw: &mut Lowerer, b: &mut Builder, source: u32, at: NodeId, c: Counted, body: CoreId) -> Result<Option<Value>, String> {
        let var_ty = self.concrete(self.core.local(c.var).ty);
        let signed = matches!(self.s.types.get(var_ty), Type::Int { signed: true, .. } | Type::Index { signed: true });
        let var_ir = self.ir(lw, at, var_ty)?.ok_or_else(|| self.not_yet(at, "a counter of no run-time value"))?;
        let index = b.index();
        let step = i64::try_from(c.step).ok().filter(|s| *s > 0).ok_or_else(|| self.not_yet(at, "a loop counting by other than a positive step"))?;
        let affine = (self.top || self.affine_depth > 0) && self.affine_operand(c.start, false) && self.affine_operand(c.end, c.inclusive);
        // the bounds as `index`, read once before the loop
        let start = self.bound(lw, b, source, c.start, signed)?;
        let mut end = self.bound(lw, b, source, c.end, signed)?;
        if c.inclusive {
            end = match end {
                Bound::Const(v) => Bound::Const(v + 1),
                Bound::Value(v) => {
                    let one = b.const_index(1);
                    Bound::Value(b.addi(v, one))
                }
            };
        }
        let mut failed: Option<String> = None;
        let saved = (self.single_block, self.top);
        (self.single_block, self.top) = (true, false);
        let mut run_body = |fx: &mut Self, b: &mut Builder, iv: Value| {
            let v = if var_ir == index { iv } else if signed { b.index_cast(iv, var_ir) } else { b.index_castui(iv, var_ir) };
            fx.slots[c.var.0 as usize] = Slot::Value(v);
            fx.ivs.insert(c.var, iv);
            if affine {
                fx.affine_ivs.insert(c.var);
            }
            if let Err(e) = fx.lower(lw, b, source, body) {
                failed = Some(e);
            }
            fx.ivs.remove(&c.var);
            fx.affine_ivs.remove(&c.var);
        };
        if affine {
            self.affine_depth += 1;
            b.affine_for(start, end, step, |b, iv| run_body(self, b, iv));
            self.affine_depth -= 1;
        } else {
            let (lo, hi) = (self.index_value(b, start), self.index_value(b, end));
            let step = b.const_index(step);
            b.for_loop(lo, hi, step, &[], |b, iv, _| {
                run_body(self, b, iv);
                Values::new()
            });
        }
        (self.single_block, self.top) = saved;
        failed.map_or(Ok(None), Err)
    }

    /// Whether a bound can be an `affine.for` operand: a constant, a value read at the function's top level (a valid
    /// symbol), or an enclosing affine loop's counter (a valid dimension) when it needs no `+ 1`.
    fn affine_operand(&self, id: CoreId, plus_one: bool) -> bool {
        match &self.core.node(id).kind {
            Kind::Int(_) | Kind::Const(CtValue::Int(_)) => true,
            Kind::Param(_) => self.top,
            Kind::Local(l) => (self.top && !self.core.local(*l).assigned && self.symbols.contains(l)) || (!plus_one && self.affine_ivs.contains(l)),
            _ => false,
        }
    }

    /// A loop bound as `index`: a constant as is, an enclosing loop's counter as its `index`, a value cast.
    fn bound(&mut self, lw: &mut Lowerer, b: &mut Builder, source: u32, id: CoreId, signed: bool) -> Result<Bound, String> {
        let node = self.core.node(id);
        match &node.kind {
            Kind::Int(v) | Kind::Const(CtValue::Int(v)) if i64::try_from(*v).is_ok() => return Ok(Bound::Const(*v as i64)),
            Kind::Local(l) if self.ivs.contains_key(l) => return Ok(Bound::Value(self.ivs[l])),
            _ => {}
        }
        let at = node.at;
        let v = self.lower(lw, b, source, id)?.ok_or_else(|| self.not_yet(at, "a bound of no value"))?;
        let index = b.index();
        Ok(Bound::Value(if v.ty() == index { v } else if signed { b.index_cast(v, index) } else { b.index_castui(v, index) }))
    }

    fn index_value(&mut self, b: &mut Builder, bound: Bound) -> Value {
        match bound {
            Bound::Const(v) => b.const_index(v),
            Bound::Value(v) => v,
        }
    }

    /// A loop something leaves (`break`, `continue`, `return`): `cf` blocks. A counted one keeps its counter in a slot and
    /// tests the end before stepping, so `a..=MAX` ends.
    #[allow(clippy::too_many_arguments)]
    fn cf_loop(
        &mut self,
        lw: &mut Lowerer,
        b: &mut Builder,
        source: u32,
        id: crate::desugar::core::LoopId,
        counted: Option<Counted>,
        cond: Option<CoreId>,
        body: CoreId,
    ) -> Result<Option<Value>, String> {
        if self.single_block {
            // its blocks go in a region of their own
            let mut failed = None;
            let saved = (self.single_block, self.top);
            (self.single_block, self.top) = (false, false);
            b.execute_region(&[], |b| {
                if let Err(e) = self.cf_loop(lw, b, source, id, counted, cond, body) {
                    failed = Some(e);
                }
                Values::new()
            });
            (self.single_block, self.top) = saved;
            return failed.map_or(Ok(None), Err);
        }
        let mut counter = None;
        if let Some(c) = counted {
            let at = self.core.node(c.start).at;
            let start = self.lower(lw, b, source, c.start)?.ok_or_else(|| self.not_yet(at, "a bound of no value"))?;
            let end = self.lower(lw, b, source, c.end)?.ok_or_else(|| self.not_yet(at, "a bound of no value"))?;
            let Slot::Mem(m) = self.slots[c.var.0 as usize] else {
                return Err(self.not_yet(at, "a counter with no slot"));
            };
            b.store(start, m, &[]);
            let signed = matches!(self.s.types.get(self.concrete(self.core.local(c.var).ty)), Type::Int { signed: true, .. } | Type::Index { signed: true });
            counter = Some((c, m, end, signed));
        }
        let header = b.block(&[]);
        let body_block = b.block(&[]);
        let exit = b.block(&[]);
        let latch = if counter.is_some() { b.block(&[]) } else { header };
        b.br(header, &[]);
        b.at(header);
        let go = match (counter, cond) {
            (Some((c, m, end, signed)), _) => {
                let cur = b.load(m, &[]);
                let pred = match (c.inclusive, signed) {
                    (false, true) => IntPredicate::Slt,
                    (false, false) => IntPredicate::Ult,
                    (true, true) => IntPredicate::Sle,
                    (true, false) => IntPredicate::Ule,
                };
                b.cmpi(pred, cur, end)
            }
            (None, Some(c)) => {
                let at = self.core.node(c).at;
                self.lower(lw, b, source, c)?.ok_or_else(|| self.not_yet(at, "a condition of no value"))?
            }
            (None, None) => b.const_bool(true),
        };
        b.cond_br(go, (body_block, &[]), (exit, &[]));
        self.loops.insert(id, Targets { next: latch, exit });
        b.at(body_block);
        self.lower(lw, b, source, body)?;
        if !b.is_terminated() {
            b.br(latch, &[]);
        }
        if let Some((c, m, end, _)) = counter {
            // the step: an inclusive loop ends at `end` before stepping past it
            b.at(latch);
            let cur = b.load(m, &[]);
            let step_block = b.block(&[]);
            if c.inclusive {
                let last = b.cmpi(IntPredicate::Eq, cur, end);
                b.cond_br(last, (exit, &[]), (step_block, &[]));
            } else {
                b.br(step_block, &[]);
            }
            b.at(step_block);
            let ty = cur.ty();
            let step = b.const_int(ty, c.step);
            let next = b.addi(cur, step);
            b.store(next, m, &[]);
            b.br(header, &[]);
        }
        b.at(exit);
        Ok(None)
    }
}

/// A counted loop's parts.
#[derive(Clone, Copy)]
pub(super) struct Counted {
    var: LocalId,
    start: CoreId,
    end: CoreId,
    step: i128,
    inclusive: bool,
}

/// An affine expression over loop counters: `constant + Σ coef * counter`.
#[derive(Clone, Default, Debug)]
pub(super) struct Linear {
    constant: i128,
    terms: SmallVec<[(LocalId, i128); 2]>,
}

impl Linear {
    fn add(&self, other: &Linear) -> Linear {
        let mut out = self.clone();
        out.constant += other.constant;
        for &(l, c) in &other.terms {
            match out.terms.iter_mut().find(|(m, _)| *m == l) {
                Some((_, k)) => *k += c,
                None => out.terms.push((l, c)),
            }
        }
        out.terms.retain(|(_, k)| *k != 0);
        out
    }

    fn sub(&self, other: &Linear) -> Linear {
        self.add(&other.scale(-1))
    }

    fn scale(&self, k: i128) -> Linear {
        Linear {
            constant: self.constant * k,
            terms: self.terms.iter().map(|&(l, c)| (l, c * k)).filter(|(_, c)| *c != 0).collect(),
        }
    }
}
