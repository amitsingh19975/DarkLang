//! Expression, call, binary operator, string, struct, member, and `#ir` snippet desugaring for [`Desugarer`].

use std::sync::Arc;

use dark_lang_common::value_store::IdentifierId;
use smallvec::SmallVec;

use super::core::{Arg, CoreId, CoreRange, Kind};
use super::{Desugarer, strip_ref};
use crate::check::side::{NodeState, Resolution};
use crate::comptime::value::CtValue;
use crate::ids::TypeId;
use crate::syntax::forms::BuiltinForm;
use crate::syntax::{NodeId, NodeKind as K, Tok};
use crate::types::header::{Header, Mode, ParamKind};
use crate::types::ty::Type;
use crate::units::entity::EntityKind;

impl<'a> Desugarer<'a> {
    /// The type of field `name` of the struct type `ty`.
    pub(super) fn field_type(&self, ty: TypeId, name: IdentifierId) -> Option<TypeId> {
        let Type::Nominal { entity, args } = self.s.types.get(ty) else { return None };
        let Some(Header::Record(h)) = self.header(*entity) else { return None };
        let f = h.fields.iter().find(|f| f.name == name)?;
        Some(crate::types::subst::subst(self.s, f.ty, *entity, args))
    }

    /// The place of variant `name` in the enum type `ty`.
    pub(super) fn variant_index(&self, ty: TypeId, name: IdentifierId) -> Option<u32> {
        let Type::Nominal { entity, .. } = self.s.types.get(ty) else { return None };
        let Some(Header::Enum(h)) = self.header(*entity) else { return None };
        h.variants.iter().position(|v| v.name == name).map(|i| i as u32)
    }

    /// The type of payload value `field` of variant `index` of the enum type `ty`.
    pub(super) fn payload_type(&self, ty: TypeId, index: u32, field: u32) -> Option<TypeId> {
        let Type::Nominal { entity, args } = self.s.types.get(ty) else { return None };
        let Some(Header::Enum(h)) = self.header(*entity) else { return None };
        let p = *h.variants.get(index as usize)?.payload.get(field as usize)?;
        Some(crate::types::subst::subst(self.s, p, *entity, args))
    }

    /// `-1`: the literal's value.
    pub(super) fn negative(&self, n: NodeId) -> Option<i128> {
        let t = self.tree;
        let operand = t.nodes(n).next()?;
        if t.kind(operand) != K::Int || self.tokens.get_identifier(t.token(n)?) != self.s.common.minus {
            return None;
        }
        let at = t.token(operand)?;
        Some(-self.tokens.value_store.get_int(&self.tokens.get_int_literal(at)).to_i128()?)
    }

    pub(super) fn expr(&mut self, n: NodeId) -> Result<CoreId, String> {
        let t = self.tree;
        match t.kind(n) {
            K::Paren => self.expr(t.child(n, 0)),
            K::Int => {
                let at = t.token(n).expect("a literal's token");
                let value = self.tokens.value_store.get_int(&self.tokens.get_int_literal(at)).to_i128().unwrap_or(0);
                let ty = self.ty(n)?;
                Ok(self.node(Kind::Int(value), ty, n))
            }
            K::Prefix => {
                if let Some(value) = self.negative(n) {
                    let ty = self.ty(n)?;
                    return Ok(self.node(Kind::Int(value), ty, n));
                }
                let operands: SmallVec<[NodeId; 2]> = t.nodes(n).collect();
                self.call_resolved(n, n, &operands)
            }
            K::Real => {
                let ty = self.ty(n)?;
                Ok(self.node(Kind::Real(n), ty, n))
            }
            // `e.(T)`: `e`, its type said
            K::Ascribe => self.expr(t.child(n, 0)),
            // `Path"/tmp"`: the string, typed; `sql"select 1"`: the prefix function given the string
            K::Prefixed => {
                let text = self.expr(t.child(n, 1))?;
                match self.side.res(n) {
                    Resolution::Entity(f) => {
                        let ty = self.ty(n)?;
                        let args = self.push_args(&[Arg::Value(text)]);
                        Ok(self.node(Kind::Call { f, args }, ty, n))
                    }
                    _ => Ok(text),
                }
            }
            // `5u8`: the literal, typed; `2.5ms`: the suffix function given the literal
            K::Suffixed => {
                let lit = self.expr(t.child(n, 0))?;
                match self.side.res(n) {
                    Resolution::Entity(f) => {
                        let ty = self.ty(n)?;
                        let args = self.push_args(&[Arg::Value(lit)]);
                        Ok(self.node(Kind::Call { f, args }, ty, n))
                    }
                    _ => Ok(lit),
                }
            }
            K::Bool => {
                let at = t.token(n).expect("a literal's token");
                let ty = self.ty(n)?;
                Ok(self.node(Kind::Bool(self.tokens.get_kind(at) == Tok::TrueLiteral), ty, n))
            }
            K::Unit => Ok(self.node(Kind::Unit, self.unit(), n)),
            K::Name => self.name(n),
            K::Run => {
                let inner = t.child(n, 0);
                let e = self.s.entities.computed(self.file, inner).ok_or_else(|| self.not_yet(n, "`#run` in a quote"))?;
                let v = self.s.comptime.get(&e).ok_or_else(|| self.not_yet(n, "a `#run` that didn't run"))?.clone();
                let ty = self.ty(n)?;
                Ok(self.node(Kind::Const(v), ty, n))
            }
            K::Tuple => {
                let mut elems = SmallVec::<[CoreId; 4]>::new();
                for e in t.nodes(n).collect::<SmallVec<[NodeId; 4]>>() {
                    let e = if t.kind(e) == K::NamedArg { t.child(e, 1) } else { e };
                    elems.push(self.expr(e)?);
                }
                let ty = self.ty(n)?;
                let elems = self.push_items(&elems);
                Ok(self.node(Kind::Tuple(elems), ty, n))
            }
            K::Array => {
                let ty = self.ty(n)?;
                let is_fixed = matches!(
                    self.s.types.get(ty),
                    Type::Array { .. }
                ) || matches!(
                    self.s.types.get(ty),
                    Type::Nominal { entity, .. } if Some(*entity) == self.s.well_known.fixed_array
                );
                if !is_fixed {
                    return Err(self.not_yet(n, "`Array`"));
                }
                let mut elems = SmallVec::<[CoreId; 4]>::new();
                for e in t.nodes(n).collect::<SmallVec<[NodeId; 4]>>() {
                    elems.push(self.expr(e)?);
                }
                let elems = self.push_items(&elems);
                Ok(self.node(Kind::Array(elems), ty, n))
            }
            // `.blue`: a variant with no payload, of the enum it was given
            K::ImplicitMember => {
                let ty = self.ty(n)?;
                let name = t.tokens(n).find(|&at| self.tokens.get_kind(at) == Tok::Identifier).map(|at| self.tokens.get_identifier(at));
                let index = name.and_then(|name| self.variant_index(ty, name));
                let index = index.ok_or_else(|| self.not_yet(n, "a `.name` that is no variant"))?;
                Ok(self.node(Kind::Variant { index, payload: CoreRange::EMPTY }, ty, n))
            }
            K::Block => self.block(n),
            K::Unsafe => self.block(t.child(n, 0)),
            K::Binary => self.binary(n),
            K::Call => self.call(n),
            K::Str => self.string(n),
            K::StructLit | K::ImplicitStruct => self.struct_value(n),
            K::Member => self.member(n),
            K::Is | K::NotIs => self.is(n),
            K::Form => match t.builtin_form(n) {
                Some(BuiltinForm::IrSnippet) => self.ir_snippet(n),
                Some(BuiltinForm::If | BuiltinForm::CtIf) => self.if_chain(n),
                Some(BuiltinForm::Match) => self.match_(n),
                Some(BuiltinForm::While) => {
                    let captures: SmallVec<[NodeId; 3]> = t.nodes(n).collect();
                    self.while_loop(n, Some(captures[0]), captures[2])
                }
                Some(BuiltinForm::Loop) => {
                    let body = t.nodes(n).last().expect("a loop's body");
                    self.while_loop(n, None, body)
                }
                Some(BuiltinForm::For) => self.for_loop(n),
                _ => Err(self.not_yet(n, "this form")),
            },
            K::Var | K::Discard | K::Return | K::Break | K::Continue | K::Labeled | K::Assign => self.stmt(n),
            kind => Err(self.not_yet(n, &format!("`{}`", kind.name()))),
        }
    }

    /// A name read: a local, a parameter, or a constant's value.
    fn name(&mut self, n: NodeId) -> Result<CoreId, String> {
        let ty = self.ty(n)?;
        match self.side.res(n) {
            Resolution::Local(decl) => {
                if let Some(l) = self.lookup_local(decl) {
                    Ok(self.node(Kind::Local(l), ty, n))
                } else if let Some(i) = self.param_of(decl) {
                    // the receiver (`self`), declared in the parameters
                    Ok(self.node(Kind::Param(i), ty, n))
                } else if ty == self.unit() {
                    Ok(self.node(Kind::Unit, ty, n))
                } else {
                    Err(self.not_yet(n, "a local declared where this can't see it"))
                }
            }
            Resolution::Param(i) => Ok(self.node(Kind::Param(i), ty, n)),
            Resolution::Entity(e) => match self.header(e) {
                Some(Header::Constant(v)) if !matches!(v, CtValue::Type(_) | CtValue::Function(_) | CtValue::Module(_)) => {
                    Ok(self.node(Kind::Const(v.clone()), ty, n))
                }
                _ => Err(self.not_yet(n, "a global, or a constant that isn't a value, read as a value")),
            },
            Resolution::None => Err(self.not_yet(n, "a name the checker left unresolved")),
        }
    }

    /// `a + b`; `a += b` is `a = a + b`, with `+` the function the checker chose; `a && b` and `a || b` read `b` only when
    /// it decides.
    fn binary(&mut self, n: NodeId) -> Result<CoreId, String> {
        let t = self.tree;
        let operands: SmallVec<[NodeId; 2]> = t.nodes(n).collect();
        let id = self.ident(n);
        let c = &self.s.common;
        if (id == Some(c.and_and) || id == Some(c.or_or)) && operands.len() == 2 {
            let ty = self.ty(n)?;
            let (a, b) = (self.expr(operands[0])?, self.expr(operands[1])?);
            let and = id == Some(c.and_and);
            let fixed = self.node(Kind::Bool(!and), ty, n);
            let (then, otherwise) = if and { (b, fixed) } else { (fixed, b) };
            return Ok(self.node(Kind::If { cond: a, then, otherwise: Some(otherwise) }, ty, n));
        }
        // `T == i32`: types compared, folded per instance
        if (id == Some(c.eq_eq) || id == Some(c.not_eq))
            && operands.iter().all(|&o| self.ty(o).ok() == Some(self.s.types.type_type()))
        {
            let ty = self.ty(n)?;
            return Ok(self.node(Kind::Fold(n), ty, n));
        }
        // Payload-less enum equality (`target().os == .linux`, `a != b`): compared directly by tag.
        if (id == Some(c.eq_eq) || id == Some(c.not_eq))
            && self.side.res(n) == Resolution::None
            && operands.len() == 2
            && let Ok(lhs_ty) = self.ty(operands[0])
            && let Type::Nominal { entity, .. } = *self.s.types.get(lhs_ty)
            && self.s.entities.get(entity).kind == EntityKind::Enum
            && let Some(Header::Enum(h)) = self.header(entity)
            && h.variants.iter().all(|v| v.payload.is_empty())
        {
            let ty = self.ty(n)?;
            let is_eq = id == Some(c.eq_eq);
            if h.variants.len() <= 1 {
                let _ = self.expr(operands[0])?;
                let _ = self.expr(operands[1])?;
                return Ok(self.node(Kind::Bool(is_eq), ty, n));
            }
            let a = self.expr(operands[0])?;
            let b = self.expr(operands[1])?;
            let eq = self.node(Kind::Compare { op: super::core::Cmp::Eq, a, b }, ty, n);
            return Ok(if is_eq { eq } else { self.node(Kind::Not(eq), ty, n) });
        }
        // Zero-alloc compound assignment detection: only check trailing `=` when the resolved function has a different name.
        let compound = match (id, self.side.res(n)) {
            (Some(op_id), Resolution::Entity(f)) if self.s.entities.get(f).name != Some(op_id) => {
                self.s.stores.identifiers().get(op_id).ends_with('=')
            }
            _ => false,
        };
        if !compound {
            return self.call_resolved(n, n, &operands);
        }
        let place = self.place(operands[0])?;
        let read = self.read_place(&place, operands[0]);
        let place_ty = self.ty_of(read);
        let Resolution::Entity(f) = self.side.res(n) else { unreachable!("a compound operator resolves") };
        let rhs = self.expr(operands[1])?;
        let args = self.push_args(&[Arg::Value(read), Arg::Value(rhs)]);
        let value = self.node(Kind::Call { f, args }, place_ty, n);
        Ok(self.node(Kind::Assign { place, value }, self.unit(), n))
    }

    /// `f(a, b)`, `a.f(b)`, `.some(x)`, `Shape.circle(r)`: the function the checker chose, with the receiver first for a
    /// method; a variant with its payload.
    fn call(&mut self, n: NodeId) -> Result<CoreId, String> {
        let t = self.tree;
        let callee = t.child(n, 0);
        // a variant: `.some(x)`, `Shape.circle(r)`
        let variant_name = match t.kind(callee) {
            K::ImplicitMember => t.tokens(callee).find(|&at| self.tokens.get_kind(at) == Tok::Identifier).map(|at| self.tokens.get_identifier(at)),
            K::Member if self.side.ty(t.child(callee, 0)) == Some(self.s.types.type_type()) && !matches!(self.side.res(n), Resolution::Entity(_)) => {
                self.ident(t.child(callee, 1))
            }
            _ => None,
        };
        if let Some(name) = variant_name
            && let Ok(ty) = self.ty(n)
            && let Some(index) = self.variant_index(ty, name)
        {
            let mut payload = SmallVec::<[CoreId; 3]>::new();
            for a in t.nodes(n).skip(1).collect::<SmallVec<[NodeId; 3]>>() {
                let a = if t.kind(a) == K::NamedArg { t.child(a, 1) } else { a };
                payload.push(self.expr(a)?);
            }
            let payload = self.push_items(&payload);
            return Ok(self.node(Kind::Variant { index, payload }, ty, n));
        }
        let mut args: SmallVec<[NodeId; 4]> = SmallVec::new();
        if t.kind(callee) == K::Member {
            let base = t.child(callee, 0);
            // a method: the receiver first (a static member `T.f()` has none, nor a call through a trait `Add.add(a, b)`,
            // whose name the checker leaves unresolved)
            let named_trait = t.kind(base) == K::Name && self.side.res(base) == Resolution::None;
            if matches!(self.side.state(base), NodeState::Done) && self.side.ty(base) != Some(self.s.types.type_type()) && !named_trait {
                args.push(base);
            }
        }
        args.extend(t.nodes(n).skip(1));
        let res_at = if matches!(self.side.res(n), Resolution::Entity(_)) { n } else { callee };
        self.call_resolved(n, res_at, &args)
    }

    /// A call of the function the checker resolved at `res_at`, with `args` (by position, then by name).
    fn call_resolved(&mut self, n: NodeId, res_at: NodeId, args: &[NodeId]) -> Result<CoreId, String> {
        let t = self.tree;
        let Resolution::Entity(f) = self.side.res(res_at) else {
            return Err(self.not_yet(n, "a call the checker deferred to its instance, or of a function value"));
        };
        let Some(Header::Function(h)) = self.header(f) else {
            return Err(self.not_yet(n, "a call of something that is no function"));
        };
        if !matches!(self.s.entities.get(f).kind, EntityKind::Function(_)) {
            return Err(self.not_yet(n, "a call of a type"));
        }
        // a call given a type as a value (`intSpec(a.Type)`): a type has no run-time value, so it is computed at compile
        // time, per instance
        let type_ty = self.s.types.type_type();
        if h.params.iter().any(|p| p.kind == ParamKind::Run && p.ty == type_ty) {
            let ty = self.ty(n)?;
            return Ok(self.node(Kind::Fold(n), ty, n));
        }
        let positional: SmallVec<[NodeId; 4]> = args.iter().copied().filter(|&a| t.kind(a) != K::NamedArg).collect();
        let amp = self.s.common.amp;
        let mut out = SmallVec::<[Arg; 4]>::new();
        for (i, p) in h.params.iter().enumerate() {
            let a = match positional.get(i) {
                Some(&a) => a,
                None => {
                    let named = args
                        .iter()
                        .copied()
                        .find(|&a| t.kind(a) == K::NamedArg && self.ident(t.child(a, 0)) == Some(p.name));
                    match named {
                        Some(a) => t.child(a, 1),
                        None => return Err(self.not_yet(n, "a call that leaves a parameter to its default")),
                    }
                }
            };
            if p.kind != ParamKind::Run {
                if p.ty != type_ty {
                    return Err(self.not_yet(a, &format!("a compile-time value argument (parameter {i})")));
                }
                out.push(Arg::Type(a));
            } else if p.mode == Mode::Inout {
                // the callee reads and writes the caller's place (`&x`, or a receiver)
                let a = strip_ref(t, self.tokens, amp, a);
                out.push(Arg::Place(self.place(a)?));
            } else {
                out.push(Arg::Value(self.expr(a)?));
            }
        }
        let ty = self.ty(n)?;
        let args = self.push_args(&out);
        Ok(self.node(Kind::Call { f, args }, ty, n))
    }

    /// `"abc"`: the type's `fromString` hook (the checker found it) given the bytes as a `Slice(u8)`.
    fn string(&mut self, n: NodeId) -> Result<CoreId, String> {
        let Resolution::Entity(hook) = self.side.res(n) else {
            return Err(self.not_yet(n, "a string of a type with no `fromString`"));
        };
        let at = self.tree.token(n).expect("a literal's token");
        let text = self.s.stores.string_literals().get(self.tokens.get_string_literal(at));
        let slice_ty = match self.slice_u8_ty {
            Some(ty) => ty,
            None => {
                let slice = self.s.well_known.slice.ok_or_else(|| self.not_yet(n, "a string without the library's `Slice`"))?;
                let u8_ty = self.s.types.intern(Type::Int { bits: 8, lanes: 1, signed: false });
                let ty = self.s.types.intern(Type::Nominal { entity: slice, args: Box::new([CtValue::Type(u8_ty)]) });
                self.slice_u8_ty = Some(ty);
                ty
            }
        };
        let bytes = self.node(Kind::Bytes(Arc::from(text.as_bytes())), slice_ty, n);
        let ty = self.ty(n)?;
        let args = self.push_args(&[Arg::Value(bytes)]);
        Ok(self.node(Kind::Call { f: hook, args }, ty, n))
    }

    /// `T { a = 1, b }`, `.{ a = 1 }`, `T { a = 1, ..base }`: its fields in declaration order; the base is read once.
    fn struct_value(&mut self, n: NodeId) -> Result<CoreId, String> {
        let t = self.tree;
        let ty = self.ty(n)?;
        let (entity, args): (_, &'a [CtValue]) = match self.s.types.get(ty) {
            Type::Nominal { entity, args } => (*entity, args),
            _ => return Err(self.not_yet(n, "a value of a type that is no struct")),
        };
        let h = match self.header(entity) {
            Some(Header::Record(h)) if self.s.entities.get(entity).kind == EntityKind::Struct => h,
            _ => return Err(self.not_yet(n, "a value of a type that is no struct")),
        };
        let inits: SmallVec<[NodeId; 4]> = t.nodes(n).filter(|&c| matches!(t.kind(c), K::FieldInit | K::StructBase)).collect();
        let mut stmts = SmallVec::<[CoreId; 2]>::new();
        let mut base = None;
        if let Some(&b) = inits.iter().find(|&&i| t.kind(i) == K::StructBase) {
            let v = self.expr(t.child(b, 0))?;
            let local = self.local(b, ty);
            stmts.push(self.node(Kind::Let { local, value: v }, self.unit(), b));
            base = Some((local, b));
        }
        let mut fields = SmallVec::<[CoreId; 8]>::new();
        for f in h.fields.iter().filter(|f| !f.compile_time) {
            let init = inits.iter().copied().find(|&i| t.kind(i) == K::FieldInit && self.ident(t.child(i, 0)) == Some(f.name));
            let v = match (init, base) {
                (Some(i), _) => {
                    let value = t.child(i, 1);
                    // `b` alone: the local `b`
                    self.expr(if t.kind(value) == K::None { t.child(i, 0) } else { value })?
                }
                (None, Some((local, at))) => {
                    let read = self.node(Kind::Local(local), ty, at);
                    let fty = crate::types::subst::subst(self.s, f.ty, entity, args);
                    self.node(Kind::Field { base: read, name: f.name }, fty, at)
                }
                (None, None) => {
                    let name = self.s.stores.identifiers().get(f.name);
                    return Err(self.not_yet(n, &format!("a field left to its default (`{name}`)")));
                }
            };
            fields.push(v);
        }
        let fields = self.push_items(&fields);
        let value = self.node(Kind::Struct(fields), ty, n);
        if stmts.is_empty() {
            return Ok(value);
        }
        let stmts = self.push_items(&stmts);
        Ok(self.node(Kind::Block { stmts, value: Some(value) }, ty, n))
    }

    /// `s.field`, `t.0`: a run-time field of a struct, an element of a tuple; a member of a compile-time value is folded.
    fn member(&mut self, n: NodeId) -> Result<CoreId, String> {
        let t = self.tree;
        let (base, field) = (t.child(n, 0), t.child(n, 1));
        let bty = self.ty(base)?;
        let ty = self.ty(n)?;
        // a tuple's element, by its place or its name
        if let Type::Tuple { names, .. } = self.s.types.get(bty) {
            let names: &'a [IdentifierId] = names;
            let index = if t.kind(field) == K::Name && self.tokens.get_kind(t.token(field).expect("a name")) == Tok::IntLiteral {
                let at = t.token(field).expect("a literal");
                self.tokens.value_store.get_int(&self.tokens.get_int_literal(at)).to_u32()
            } else {
                let name = self.ident(field);
                names.iter().position(|&m| Some(m) == name).map(|i| i as u32)
            };
            let index = index.ok_or_else(|| self.not_yet(n, "a tuple member that is no element"))?;
            let b = self.expr(base)?;
            return Ok(self.node(Kind::Element { base: b, index }, ty, n));
        }
        let h = match self.s.types.get(bty) {
            Type::Nominal { entity, .. } => match self.header(*entity) {
                Some(Header::Record(h)) if self.s.entities.get(*entity).kind == EntityKind::Struct => Some(h),
                _ => None,
            },
            _ => None,
        };
        // a variant with no payload named through its type (`Shape.dot`)
        if bty == self.s.types.type_type()
            && let Some(name) = self.ident(field)
            && let Some(index) = self.variant_index(ty, name)
        {
            return Ok(self.node(Kind::Variant { index, payload: CoreRange::EMPTY }, ty, n));
        }
        // a member of a compile-time value (`intSpec(a.Type).bits`): folded per instance
        let Some(h) = h else {
            return Ok(self.node(Kind::Fold(n), ty, n));
        };
        let name = self.ident(field).ok_or_else(|| self.not_yet(n, "a member with no name"))?;
        if !h.fields.iter().any(|f| f.name == name && !f.compile_time) {
            return Err(self.not_yet(n, "a member that is no run-time field (a `using` field's, `.Type`)"));
        }
        let b = self.expr(base)?;
        Ok(self.node(Kind::Field { base: b, name }, ty, n))
    }

    /// `#ir(%x = v, !T = type) -> R { IR }`.
    fn ir_snippet(&mut self, n: NodeId) -> Result<CoreId, String> {
        let t = self.tree;
        let binds = t.child(n, 0);
        let mut values = Vec::new();
        let mut types = Vec::new();
        if t.kind(binds) != K::None {
            for bind in t.nodes(binds).collect::<SmallVec<[NodeId; 4]>>() {
                let parts: SmallVec<[NodeId; 2]> = t.nodes(bind).collect();
                match t.builtin_form(bind) {
                    Some(BuiltinForm::IrBind) => {
                        let Some(name) = t.tokens(parts[0]).find(|&at| self.tokens.get_kind(at) == Tok::Identifier) else { continue };
                        let v = self.expr(parts[1])?;
                        values.push((self.tokens.get_identifier(name), v));
                    }
                    Some(BuiltinForm::IrTypeBind) => {
                        let name = self.ident(parts[0]).ok_or_else(|| self.not_yet(bind, "a type binding with no name"))?;
                        types.push((name, parts[1]));
                    }
                    _ => {}
                }
            }
        }
        let ty = self.ty(n)?;
        Ok(self.node(Kind::Ir { form: n, values: values.into(), types: types.into() }, ty, n))
    }
}
