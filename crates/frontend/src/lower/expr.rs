//! Statement, expression, call, string, struct, member, and `#ir` snippet lowering for [`FnCx`].

use dark_lang_common::index::Index;
use dark_lang_common::lexer::token_buffer::TokenIndex;
use dark_lang_dil::builder::prelude::*;
use dark_lang_dil::parser::convert::Section;
use smallvec::SmallVec;

use super::{FnCx, Instance, Lowerer, place};
use crate::check::side::{NodeState, Resolution};
use crate::comptime::value::CtValue;
use crate::ids::TypeId;
use crate::syntax::forms::BuiltinForm;
use crate::syntax::{NodeId, NodeKind as K, Tok};
use crate::types::header::{Header, ParamKind};
use crate::types::ty::Type;
use crate::units::entity::EntityKind;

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

    // MARK: Statements

    pub(super) fn block(&mut self, lw: &mut Lowerer, b: &mut Builder, source: u32, n: NodeId) -> Result<Option<Value>, String> {
        let stmts: SmallVec<[NodeId; 8]> = self.tree.nodes(n).collect();
        let mut last = None;
        for (i, &st) in stmts.iter().enumerate() {
            if self.done {
                break;
            }
            let v = self.stmt(lw, b, source, st)?;
            if i + 1 == stmts.len() {
                last = v;
            }
        }
        Ok(last)
    }

    fn stmt(&mut self, lw: &mut Lowerer, b: &mut Builder, source: u32, n: NodeId) -> Result<Option<Value>, String> {
        let t = self.tree;
        match t.kind(n) {
            K::Var => {
                let value = t.child(n, 3);
                if t.kind(value) == K::None {
                    return Err(self.not_yet(n, "a local with no value"));
                }
                let v = self.expr(lw, b, source, value)?;
                if let Some(v) = v {
                    self.locals.insert(n, v);
                }
                Ok(None)
            }
            K::Discard => {
                self.expr(lw, b, source, t.child(n, 0))?;
                Ok(None)
            }
            K::Return => {
                let value = t.child(n, 0);
                let values: SmallVec<[Value; 1]> = if t.kind(value) == K::None {
                    SmallVec::new()
                } else {
                    self.expr(lw, b, source, value)?.into_iter().collect()
                };
                b.ret(&values);
                self.done = true;
                Ok(None)
            }
            _ => self.expr(lw, b, source, n),
        }
    }

    // MARK: Expressions

    /// A value of `n`; none for one of no run-time value (`()`).
    pub(super) fn expr(&mut self, lw: &mut Lowerer, b: &mut Builder, source: u32, n: NodeId) -> Result<Option<Value>, String> {
        let t = self.tree;
        self.locate(b, source, n);
        match t.kind(n) {
            K::Paren => self.expr(lw, b, source, t.child(n, 0)),
            K::Int => {
                let at = t.token(n).expect("a literal's token");
                let value = self.tokens.value_store.get_int(&self.tokens.get_int_literal(at)).to_i128().unwrap_or(0);
                let ty = self.node_ty(lw, n)?.ok_or_else(|| self.not_yet(n, "an integer of no type"))?;
                Ok(Some(b.const_int(ty, value)))
            }
            K::Prefix => {
                if let Some(value) = self.negative(n) {
                    let ty = self.node_ty(lw, n)?.ok_or_else(|| self.not_yet(n, "an integer of no type"))?;
                    return Ok(Some(b.const_int(ty, value)));
                }
                let operands: SmallVec<[NodeId; 2]> = t.nodes(n).collect();
                self.call_resolved(lw, b, source, n, n, &operands)
            }
            K::Bool => {
                let at = t.token(n).expect("a literal's token");
                Ok(Some(b.const_bool(self.tokens.get_kind(at) == Tok::TrueLiteral)))
            }
            K::Name => self.name(n),
            K::Block => self.block(lw, b, source, n),
            K::Unsafe => self.block(lw, b, source, t.child(n, 0)),
            K::Binary => {
                let operands: SmallVec<[NodeId; 2]> = t.nodes(n).collect();
                self.call_resolved(lw, b, source, n, n, &operands)
            }
            K::Call => self.call(lw, b, source, n),
            K::Str => self.string(lw, b, source, n),
            K::StructLit | K::ImplicitStruct => self.struct_value(lw, b, source, n),
            K::Member => self.member(lw, b, source, n),
            K::Form if t.builtin_form(n) == Some(BuiltinForm::IrSnippet) => self.ir_snippet(lw, b, source, n),
            kind => Err(self.not_yet(n, &format!("`{}`", kind.name()))),
        }
    }

    /// The ops made from here on point at `n` in the source.
    #[inline]
    pub(super) fn locate(&self, b: &mut Builder, source: u32, n: NodeId) {
        let span = self.tree.span(n);
        let loc = b.loc_tokens(source, span.start_index().value() as u32, span.end_index().value() as u32);
        b.set_loc(Some(loc));
    }

    /// `-1`: the literal's value.
    fn negative(&self, n: NodeId) -> Option<i128> {
        let t = self.tree;
        let operand = t.nodes(n).next()?;
        if t.kind(operand) != K::Int || self.tokens.get_identifier(t.token(n)?) != self.s.common.minus {
            return None;
        }
        let at = t.token(operand)?;
        Some(-self.tokens.value_store.get_int(&self.tokens.get_int_literal(at)).to_i128()?)
    }

    /// A name read: a local, a parameter, or a constant.
    fn name(&mut self, n: NodeId) -> Result<Option<Value>, String> {
        match self.side.res(n) {
            Resolution::Local(decl) => match self.locals.get(&decl) {
                Some(&v) => Ok(Some(v)),
                None => Err(self.not_yet(n, "a local of no run-time value, or one a pattern binds")),
            },
            Resolution::Param(i) => Ok(self.params.get(i as usize).copied().flatten()),
            Resolution::Entity(_) => Err(self.not_yet(n, "a global or a constant read as a value")),
            Resolution::None => Err(self.not_yet(n, "a name the checker left unresolved")),
        }
    }

    /// `f(a, b)`, `a.f(b)`: the function the checker chose, with the receiver first for a method.
    fn call(&mut self, lw: &mut Lowerer, b: &mut Builder, source: u32, n: NodeId) -> Result<Option<Value>, String> {
        let t = self.tree;
        let callee = t.child(n, 0);
        let mut args: SmallVec<[NodeId; 4]> = SmallVec::new();
        if t.kind(callee) == K::Member {
            let base = t.child(callee, 0);
            // a method: the receiver first (a static member `T.f()` has none)
            if matches!(self.side.state(base), NodeState::Done) && self.side.ty(base) != Some(self.s.types.type_type()) {
                args.push(base);
            }
        }
        args.extend(t.nodes(n).skip(1));
        let res_at = if matches!(self.side.res(n), Resolution::Entity(_)) { n } else { callee };
        self.call_resolved(lw, b, source, n, res_at, &args)
    }

    /// A call of the function the checker resolved at `res_at`, with `args` (by position, then by name).
    fn call_resolved(
        &mut self,
        lw: &mut Lowerer,
        b: &mut Builder,
        source: u32,
        n: NodeId,
        res_at: NodeId,
        args: &[NodeId],
    ) -> Result<Option<Value>, String> {
        let t = self.tree;
        let Resolution::Entity(f) = self.side.res(res_at) else {
            return Err(self.not_yet(n, "a call the checker deferred to its instance, or of a function value"));
        };
        let Some(Header::Function(h)) = self.s.entities.header(f) else {
            return Err(self.not_yet(n, "a call of something that is no function"));
        };
        if !matches!(self.s.entities.get(f).kind, EntityKind::Function(_)) {
            return Err(self.not_yet(n, "a call of a type"));
        }
        // the arguments in the parameters' order
        let positional: SmallVec<[NodeId; 4]> = args.iter().copied().filter(|&a| t.kind(a) != K::NamedArg).collect();
        let mut ordered: SmallVec<[NodeId; 4]> = SmallVec::with_capacity(h.params.len());
        for (i, p) in h.params.iter().enumerate() {
            if let Some(&a) = positional.get(i) {
                ordered.push(a);
                continue;
            }
            let named = args.iter().copied().find(|&a| {
                t.kind(a) == K::NamedArg
                    && t.token(t.child(a, 0)).is_some_and(|at| self.tokens.get_identifier(at) == p.name)
            });
            match named {
                Some(a) => ordered.push(t.child(a, 1)),
                None => return Err(self.not_yet(n, "a call that leaves a parameter to its default")),
            }
        }
        // the instance: each binder's type from its argument, the extension's from the receiver
        let binders_box: Box<[Option<TypeId>]> = if h.is_plain {
            Box::new([])
        } else {
            let mut binders: SmallVec<[Option<TypeId>; 4]> = SmallVec::from_elem(None, h.params.len());
            let mut generic = false;
            for (i, (p, &a)) in h.params.iter().zip(&ordered).enumerate() {
                if let Type::Param { owner, index } = *self.s.types.get(p.ty)
                    && owner == f
                    && let Some(at) = self.value_ty(a)
                {
                    let slot = index as usize;
                    if slot < binders.len() {
                        binders[slot] = Some(self.concrete(at));
                        generic = true;
                    }
                }
                // `$U: type`: the type the argument names is the instance's
                if p.kind != ParamKind::Run {
                    if p.ty != self.s.types.type_type() {
                        return Err(self.not_yet(a, &format!("a compile-time value argument (parameter {i})")));
                    }
                    binders[i] = Some(self.fold_type(a)?);
                    generic = true;
                }
            }
            if generic { binders.into_iter().collect() } else { Box::new([]) }
        };
        let mut ext_args: Box<[CtValue]> = Box::new([]);
        if let Some(ext) = self.s.entities.get(f).owner
            && let Some(Header::Extension { target, binders: eb, .. }) = self.s.entities.header(ext)
            && !eb.is_empty()
        {
            let receiver = ordered.first().and_then(|&r| self.value_ty(r)).map(|t| self.concrete(t));
            let mut binds: SmallVec<[Option<CtValue>; 2]> = SmallVec::from_elem(None, eb.len());
            if let Some(r) = receiver {
                crate::types::subst::unify(self.s, *target, r, ext, &mut binds);
            }
            match binds.into_iter().collect::<Option<Box<[CtValue]>>>() {
                Some(a) => ext_args = a,
                None => return Err(self.not_yet(n, "a call of a generic extension's member whose receiver doesn't say its arguments")),
            }
        }
        let inst = Instance { f, binders: binders_box, ext: ext_args };
        let name = lw.name(self.s, inst)?;
        let mut values: SmallVec<[Value; 4]> = SmallVec::new();
        for (&a, p) in ordered.iter().zip(&h.params) {
            if p.kind != ParamKind::Run {
                continue;
            }
            match self.expr(lw, b, source, a)? {
                Some(v) => values.push(v),
                None => return Err(self.not_yet(a, "an argument of no run-time value")),
            }
        }
        self.locate(b, source, n);
        let result: SmallVec<[Ty; 1]> = self.node_ty(lw, n)?.into_iter().collect();
        let out = b.op("func.call").operands(&values).results(&result).attr("callee", Attr::sym(name)).build();
        Ok(out.iter().next().copied())
    }

    /// `"abc"`: a `Slice(u8)` over the bytes (a read-only global), given to the type's `fromString` hook, which the checker
    /// found (section 5).
    fn string(&mut self, lw: &mut Lowerer, b: &mut Builder, source: u32, n: NodeId) -> Result<Option<Value>, String> {
        let Resolution::Entity(hook) = self.side.res(n) else {
            return Err(self.not_yet(n, "a string of a type with no `fromString`"));
        };
        let at = self.tree.token(n).expect("a literal's token");
        let text = self.s.stores.string_literals().get(self.tokens.get_string_literal(at));
        let bytes = text.as_bytes();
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
        let slice_value = b.struct_make(slice_ir, &fields);
        let name = lw.name(self.s, Instance { f: hook, binders: Box::new([]), ext: Box::new([]) })?;
        self.locate(b, source, n);
        let result: SmallVec<[Ty; 1]> = self.node_ty(lw, n)?.into_iter().collect();
        let out = b.op("func.call").operands(&[slice_value]).results(&result).attr("callee", Attr::sym(name)).build();
        Ok(out.iter().next().copied())
    }

    /// `T { a = 1, b }`, `.{ a = 1 }`, `T { a = 1, ..base }`: `struct.make` of its fields in declaration order (a
    /// `transparent` struct is its one field's value).
    fn struct_value(&mut self, lw: &mut Lowerer, b: &mut Builder, source: u32, n: NodeId) -> Result<Option<Value>, String> {
        let t = self.tree;
        let ty = self.side.ty(n).map(|t| self.concrete(t)).ok_or_else(|| self.not_yet(n, "a struct of no type"))?;
        let (_, h, _) = self.record(ty).ok_or_else(|| self.not_yet(n, "a value of a type that is no struct"))?;
        let ir = self.ir(lw, n, ty)?;
        let inits: SmallVec<[NodeId; 4]> = t.nodes(n).filter(|&c| matches!(t.kind(c), K::FieldInit | K::StructBase)).collect();
        let mut base = None;
        for &i in &inits {
            if t.kind(i) == K::StructBase {
                base = self.expr(lw, b, source, t.child(i, 0))?;
            }
        }
        let ids = self.s.stores.identifiers();
        let mut values = SmallVec::<[Value; 4]>::new();
        for f in h.fields.iter().filter(|f| !f.compile_time) {
            let init = inits.iter().copied().find(|&i| {
                t.kind(i) == K::FieldInit && t.token(t.child(i, 0)).is_some_and(|at| self.tokens.get_identifier(at) == f.name)
            });
            let v = match init {
                Some(i) => {
                    let value = t.child(i, 1);
                    // `b` alone: the local `b`
                    let value = if t.kind(value) == K::None { t.child(i, 0) } else { value };
                    self.expr(lw, b, source, value)?
                }
                None => match base {
                    Some(bv) if self.transparent(h) => Some(bv),
                    Some(bv) => Some(b.struct_extract(bv, ids.get(f.name))),
                    None => return Err(self.not_yet(n, &format!("a field left to its default (`{}`)", ids.get(f.name)))),
                },
            };
            values.push(v.ok_or_else(|| self.not_yet(n, "a field of no run-time value"))?);
        }
        if self.transparent(h) {
            return Ok(values.into_iter().next());
        }
        let ir = ir.ok_or_else(|| self.not_yet(n, "a struct of no run-time value"))?;
        self.locate(b, source, n);
        Ok(Some(b.struct_make(ir, &values)))
    }

    /// `s.field`: `struct.extract` (a `transparent` struct's one field is the struct's value).
    fn member(&mut self, lw: &mut Lowerer, b: &mut Builder, source: u32, n: NodeId) -> Result<Option<Value>, String> {
        let t = self.tree;
        let (base, field) = (t.child(n, 0), t.child(n, 1));
        let ty = self.value_ty(base).map(|ty| self.concrete(ty)).ok_or_else(|| self.not_yet(n, "a member of a value of no type"))?;
        let Some((_, h, _)) = self.record(ty) else {
            return Err(self.not_yet(n, "a member of a value that is no struct (a tuple, an enum's variant, a pointer's)"));
        };
        let name = t.token(field).map(|at| self.tokens.get_identifier(at));
        if !h.fields.iter().any(|f| Some(f.name) == name && !f.compile_time) {
            return Err(self.not_yet(n, "a member that is no run-time field (a `using` field's, `.Type`)"));
        }
        let value = self.expr(lw, b, source, base)?.ok_or_else(|| self.not_yet(n, "a struct of no run-time value"))?;
        if self.transparent(h) {
            return Ok(Some(value));
        }
        self.locate(b, source, n);
        let name = self.s.stores.identifiers().get(name.expect("a field name"));
        Ok(Some(b.struct_extract(value, name)))
    }

    /// `#ir(%x = v, !T = type) -> R { IR }`: the IR converted where it is, with the parameters, the bindings' values and
    /// the bound types named as it names them.
    fn ir_snippet(&mut self, lw: &mut Lowerer, b: &mut Builder, source: u32, n: NodeId) -> Result<Option<Value>, String> {
        let t = self.tree;
        let captures: SmallVec<[NodeId; 3]> = t.nodes(n).collect();
        let (binds, body) = (captures[0], captures[2]);
        let ids = self.s.stores.identifiers();
        let mut values: SmallVec<[(dark_lang_common::value_store::IdentifierId, Value); 4]> =
            self.h.params.iter().map(|p| p.name).zip(self.params.iter().copied()).filter_map(|(n, v)| Some((n, v?))).collect();
        let mut types: SmallVec<[(&str, Ty); 2]> = SmallVec::new();
        if t.kind(binds) != K::None {
            for bind in t.nodes(binds).collect::<SmallVec<[NodeId; 4]>>() {
                let parts: SmallVec<[NodeId; 2]> = t.nodes(bind).collect();
                match t.builtin_form(bind) {
                    Some(BuiltinForm::IrBind) => {
                        let name = t.tokens(parts[0]).find(|&at| self.tokens.get_kind(at) == Tok::Identifier);
                        let Some(name) = name else { continue };
                        let v = self.expr(lw, b, source, parts[1])?.ok_or_else(|| self.not_yet(parts[1], "a binding of no run-time value"))?;
                        values.push((self.tokens.get_identifier(name), v));
                    }
                    Some(BuiltinForm::IrTypeBind) => {
                        let name = ids.get(self.tokens.get_identifier(t.token(parts[0]).expect("a name")));
                        let ty = self.fold_type(parts[1])?;
                        let ir = self.ir(lw, parts[1], ty)?.ok_or_else(|| self.not_yet(parts[1], "a type of no run-time value"))?;
                        types.push((name, ir));
                    }
                    _ => {}
                }
            }
        }
        let results: SmallVec<[Ty; 1]> = self.node_ty(lw, n)?.into_iter().collect();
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
}
