//! Named, parametric types: `type.def`, and applying them.

use std::panic::Location;

use smallvec::SmallVec;

use super::{Attr, Builder, CalleeArg, Dim, GenericParam, Ty, op::OpBuilder};
use crate::parser::ir::{
    ids::OpId,
    traits::TraitTable,
    types::{Binding, Bindings, GenericArg, GenericVar, Type, subst},
};

/// What the builder remembers of a definition, to apply it.
#[derive(Debug, Clone)]
pub(crate) struct TypeDefInfo {
    pub name: String,
    pub params: Vec<(GenericParam, GenericVar)>,
    /// None while the body is being built.
    pub body: Option<Ty>,
    /// The body applies the definition itself: it is not expanded, `@list<i32>` stays as it is.
    pub recursive: bool,
}

/// A `type.def`, to apply. Cheap to copy; valid for the whole build.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TypeDef(pub(crate) OpId);

impl TypeDef {
    /// `@name<args>` as a type. A definition whose body applies itself stays as an application
    /// (a nominal type); any other is replaced by its body with the arguments put in.
    #[track_caller]
    pub fn apply(&self, b: &mut Builder, args: &[CalleeArg]) -> Ty {
        let at = Location::caller();
        b.apply_type_def(*self, args, at)
    }

    /// A definition without parameters, as a type.
    #[track_caller]
    pub fn ty(&self, b: &mut Builder) -> Ty {
        let at = Location::caller();
        b.apply_type_def(*self, &[], at)
    }
}

/// A type definition being made: its name and parameters. Made by [`Builder::type_def`] and
/// ended with [`define`](Self::define).
#[must_use = "a type definition is only complete once `define` has been called"]
pub struct TypeDefBuilder<'b> {
    b: &'b mut Builder,
    op: OpId,
    name: String,
    at: &'static Location<'static>,
    generics: Vec<(GenericParam, GenericVar)>,
}

impl Builder {
    /// Starts `type.def @name`.
    ///
    /// ```
    /// # use dark_lang_dil::builder::prelude::*;
    /// let mut b = Builder::new();
    /// let i32 = b.i32();
    ///
    /// // type.def @pair<T: type> = tuple<T, T>
    /// let mut d = b.type_def("pair");
    /// let t = d.generic("T", "type");
    /// let pair = d.define(|b, _| b.tuple(&[t, t]));
    /// let _ints = pair.apply(&mut b, &[i32.into()]);
    ///
    /// // type.def @list<T: type> = tuple<T, @list<T>>: recursive
    /// let mut d = b.type_def("list");
    /// let t = d.generic("T", "type");
    /// let list = d.define(|b, me| {
    ///     let rest = me.apply(b, &[t.into()]);
    ///     b.tuple(&[t, rest])
    /// });
    /// let _of_ints = list.apply(&mut b, &[i32.into()]);
    /// ```
    #[track_caller]
    pub fn type_def(&mut self, name: &str) -> TypeDefBuilder<'_> {
        let at = Location::caller();
        let op = self.create_op("type.def", at);
        self.define_symbol(op, name);
        TypeDefBuilder {
            b: self,
            op,
            name: name.to_owned(),
            at,
            generics: Vec::new(),
        }
    }

    /// The trait `constraint` of the parameter `var`, if the header it belongs to says: the `type.def` whose body is being built, else the
    /// generic function around the block ops go into.
    fn declared_constraint(&self, var: GenericVar) -> Option<String> {
        let owner = match self.generic_scope.last() {
            Some(&op) => op,
            None => {
                let region = self.module.block(self.block).parent;
                let op = self.module.region(region).parent;
                self.module.enclosing_generic(&self.ctx, op)?
            }
        };
        let key = self.module.keys.generics;
        let crate::parser::ir::attr::AttrValue::Dict(items, _) =
            self.ctx.get_attr(self.module.op(owner).attrs)?
        else {
            return None;
        };
        let (_, list) = items.iter().find(|(k, _)| *k == key)?;
        let crate::parser::ir::attr::AttrValue::List(entries, _) = self.ctx.get_attr(*list)? else {
            return None;
        };
        let crate::parser::ir::attr::AttrValue::Dict(fields, _) =
            entries.get(var.index as usize)?
        else {
            return None;
        };
        let key = self.module.keys.constraint;
        let (_, v) = fields.iter().find(|(k, _)| *k == key)?;
        match self.ctx.get_attr(*v)? {
            crate::parser::ir::attr::AttrValue::Str(s, _) => {
                Some(self.module.get_string(*s).to_owned())
            }
            _ => None,
        }
    }

    fn apply_type_def(
        &mut self,
        def: TypeDef,
        given: &[CalleeArg],
        at: &'static Location<'static>,
    ) -> Ty {
        let Some(info) = self.type_defs.get(&def.0).cloned() else {
            self.fail(None, "this is not a type definition of this builder", at);
            return self.poison_type();
        };
        let display = format!("@{}", info.name);
        if given.len() != info.params.len() {
            self.fail(
                None,
                format!(
                    "{display} has {} parameter(s), {} given",
                    info.params.len(),
                    given.len()
                ),
                at,
            );
            return self.poison_type();
        }
        let table = self.ctx.extension::<TraitTable>();
        let mut args: SmallVec<[GenericArg; 2]> = SmallVec::new();
        let mut bindings = Bindings::new();
        for ((param, var), arg) in info.params.iter().zip(given) {
            match (param, arg) {
                (GenericParam::Type { constraint, name }, CalleeArg::Type(t)) => {
                    if !table.holds(&self.ctx, constraint, t.0, &|v| self.declared_constraint(v)) {
                        let shown = self.type_string(*t);
                        self.fail(None, format!("{shown} does not satisfy `{constraint}`, needed by `{name}` of {display}"), at);
                        return self.poison_type();
                    }
                    args.push(GenericArg::Type(t.0));
                    bindings.insert(*var, Binding::Type(t.0));
                }
                (GenericParam::Const { .. }, CalleeArg::Int(n)) => {
                    let value = self.attr_id(&Attr::int(*n), at);
                    args.push(GenericArg::Const(value));
                    bindings.insert(*var, Binding::Extent(*n));
                }
                (p, _) => {
                    let wanted = if matches!(p, GenericParam::Type { .. }) {
                        "a type"
                    } else {
                        "an integer"
                    };
                    self.fail(
                        None,
                        format!("parameter `{}` of {display} needs {wanted}", p.name()),
                        at,
                    );
                    return self.poison_type();
                }
            }
        }
        match info.body {
            // from inside its own body: the definition applies itself
            None => {
                if let Some(i) = self.type_defs.get_mut(&def.0) {
                    i.recursive = true;
                }
                Ty(self.ctx.intern_type(Type::Apply { def: def.0, args }))
            }
            Some(_) if info.recursive => Ty(self.ctx.intern_type(Type::Apply { def: def.0, args })),
            Some(body) => Ty(subst(&self.ctx, body.0, &bindings)),
        }
    }

    fn poison_type(&self) -> Ty {
        Ty(crate::parser::ir::ids::TypeId::POISON)
    }
}

impl<'b> TypeDefBuilder<'b> {
    /// Adds a type parameter `T` with a trait it must satisfy (`"type"`, `"integer"`, …), and
    /// returns the type that stands for it.
    pub fn generic(&mut self, name: &str, constraint: &str) -> Ty {
        let table = self.b.ctx.extension::<TraitTable>();
        if !table.is_trait(constraint) {
            self.b.fail(
                Some("type.def"),
                format!("`{constraint}` is not a trait"),
                self.at,
            );
        }
        let var = GenericVar { index: self.generics.len() as u32,
        };
        self.generics.push((
            GenericParam::Type {
                name: name.to_owned(),
                constraint: constraint.to_owned(),
            },
            var,
        ));
        Ty(self.b.ctx.intern_type(Type::Generic(var)))
    }

    /// Adds a constant parameter `N` of type `ty` (`index`, say), and returns the dimension that
    /// stands for it.
    pub fn const_generic(&mut self, name: &str, ty: Ty) -> Dim {
        let var = GenericVar { index: self.generics.len() as u32,
        };
        self.generics.push((
            GenericParam::Const {
                name: name.to_owned(),
                ty,
            },
            var,
        ));
        Dim::Param(var)
    }

    /// Defines the type: `body` builds it from the parameters and gets the definition itself,
    /// to apply it from inside (`me.apply(b, &[t.into()])` makes it recursive).
    pub fn define(&mut self, body: impl FnOnce(&mut Builder, TypeDef) -> Ty) -> TypeDef {
        let def = TypeDef(self.op);
        if !self.generics.is_empty() {
            let list = self.b.generics_attr(&self.generics, self.at);
            self.b.set_attr_id(self.op, "generics", list);
        }
        self.b.type_defs.insert(
            self.op,
            TypeDefInfo {
                name: self.name.clone(),
                params: self.generics.clone(),
                body: None,
                recursive: false,
            },
        );
        self.b.generic_scope.push(self.op);
        let ty = body(self.b, def);
        self.b.generic_scope.pop();
        if ty.0 == crate::parser::ir::ids::TypeId::POISON {
            self.b.module.remove_op(self.op);
            return def;
        }
        let attr = self.b.attr_id(&Attr::Type(ty), self.at);
        self.b.set_attr_id(self.op, "type", attr);
        if let Some(i) = self.b.type_defs.get_mut(&self.op) {
            i.body = Some(ty);
        }
        def
    }
}

fn _unused(_: OpBuilder<'_>) {}
