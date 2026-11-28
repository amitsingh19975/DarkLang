//! Generic parameters, written where they are used: `!gen.t<0: number>` is the type parameter at position 0 bounded by `number`, and
//! `#gen.v<1>` the value parameter at position 1 (an `index` unless a type follows: `#gen.v<1: i32>`). A use carries its bound, and every
//! use of a position carries the same one (an alias names it once: `!T = !gen.t<0: number>`). The parameters of a generic symbol are the
//! ones its signature (or a `type.def`'s body) uses, recorded in its `generics` attribute.

use std::collections::{BTreeMap, HashSet};

use dark_lang_diagnostics::errors::diganostic_error::{BadGenericParam, ParamBoundsDiffer, UnknownType};

use super::*;
use crate::parser::{
    dialects::generic::{TYPE_PARAM, VALUE_PARAM},
    ir::{
        attr::AttrValue,
        ids::{AttrId, TypeId},
        loc::TokenSpanIndex,
        types::{Bound, GenericVar, Type, params_of},
    },
};

/// The traits a type parameter can be constrained by.
pub use crate::parser::ir::traits::BUILTIN as TRAITS;

/// `<0:number>` (as written, without spaces): the position and the bound.
fn split(text: &str) -> Option<(u32, Option<&str>)> {
    let inner = text.strip_prefix('<')?.strip_suffix('>')?;
    let (index, bound) = match inner.split_once(':') {
        Some((i, b)) => (i, Some(b)),
        None => (inner, None),
    };
    Some((index.parse().ok()?, bound.filter(|b| !b.is_empty())))
}

impl Converter<'_> {
    /// `!gen.t<…>` whose `<…>` is `text`.
    pub(super) fn type_param_text(&mut self, text: &str, at: Where) -> TypeId {
        let Some((index, bound)) = split(text) else {
            self.error(at, BadGenericParam::diag(&format!("!{TYPE_PARAM}{text}")));
            return TypeId::POISON;
        };
        let bound = bound.unwrap_or("type");
        if !self.ctx.extension::<crate::parser::ir::traits::TraitTable>().is_trait(bound) {
            self.error(at, UnknownType::diag(bound));
            return TypeId::POISON;
        }
        let var = GenericVar::of_trait(self.ctx, index, bound);
        self.intern(Type::Generic(var))
    }

    /// `#gen.v<…>` at the start of `rest` (a dimension run): how long it is, and the parameter.
    pub(super) fn value_param_text(&mut self, rest: &str, at: Where) -> Option<(usize, GenericVar)> {
        let head = format!("#{VALUE_PARAM}");
        let parsed = rest
            .strip_prefix(&head)
            .and_then(|r| r.find('>').map(|close| &r[..=close]))
            .map(|body| (head.len() + body.len(), body));
        let Some((len, body)) = parsed else {
            self.error(at, BadGenericParam::diag(rest));
            return None;
        };
        let var = self.value_param(body, at)?;
        Some((len, var))
    }

    /// `#gen.v<…>` whose `<…>` is `text`: the value parameter, `index` unless its type is written.
    pub(super) fn value_param(&mut self, text: &str, at: Where) -> Option<GenericVar> {
        let Some((index, ty)) = split(text) else {
            self.error(at, BadGenericParam::diag(&format!("#{VALUE_PARAM}{text}")));
            return None;
        };
        let ty = match ty {
            None => Type::Index,
            Some(name) => match super::types::scalar_type(name) {
                Some(t @ (Type::Index | Type::Integer(_))) => t,
                _ => {
                    self.error(at, UnknownType::diag(name));
                    return None;
                }
            },
        };
        let ty = self.intern(ty);
        Some(GenericVar::of_value(index, ty))
    }

    /// The parameters `types` use, by position: what a generic symbol written with them has. A position nothing uses is a type parameter
    /// bounded by `type`; a position used with two bounds is reported at `at` (asked for only then: a location is made for it).
    pub(super) fn params_used(&mut self, types: &[TypeId], at: impl FnOnce(&Self) -> Where) -> Vec<GenericVar> {
        let mut found: BTreeMap<u32, GenericVar> = BTreeMap::new();
        let mut clash = None;
        let mut seen = HashSet::new();
        for &ty in types {
            params_of(self.ctx, ty, &mut seen, &mut |var| match found.get(&var.index) {
                Some(first) if *first != var => {
                    clash.get_or_insert((*first, var));
                }
                Some(_) => {}
                None => {
                    found.insert(var.index, var);
                }
            });
        }
        if let Some((first, second)) = clash {
            let at = at(self);
            let (a, b) = (self.param_str(first), self.param_str(second));
            self.error(at, ParamBoundsDiffer::diag(&first.index.to_string(), &a, &b));
        }
        let Some(&last) = found.keys().next_back() else {
            return Vec::new();
        };
        (0..=last)
            .map(|i| found.get(&i).copied().unwrap_or_else(|| GenericVar::of_trait(self.ctx, i, "type")))
            .collect()
    }

    /// How a parameter is written.
    pub(super) fn param_str(&self, var: GenericVar) -> String {
        match var.bound {
            Bound::Trait(_) => {
                let ty = self.ctx.intern_type(Type::Generic(var));
                self.type_str(ty)
            }
            Bound::Value(ty) => match self.ctx.get_type(ty) {
                Some(Type::Index) => format!("#{VALUE_PARAM}<{}>", var.index),
                _ => format!("#{VALUE_PARAM}<{}: {}>", var.index, self.type_str(ty)),
            },
        }
    }

    /// The `generics` attribute of a symbol whose parameters are `params`: a list of `{constraint}`, the trait of a type parameter or the
    /// type of a value parameter.
    pub(super) fn generics_attr(&mut self, params: &[GenericVar]) -> AttrId {
        let constraint_key = self.module.keys.constraint;
        let entries = params
            .iter()
            .map(|var| {
                let constraint = match var.bound {
                    Bound::Trait(_) => {
                        let name = var.trait_name(self.ctx).unwrap_or("type");
                        let s = self.module.intern_string(name);
                        self.ctx.intern_attr(AttrValue::Str(s, TokenSpanIndex::INVALID))
                    }
                    Bound::Value(ty) => self.ctx.intern_attr(AttrValue::Type(ty, TokenSpanIndex::INVALID)),
                };
                AttrValue::Dict(vec![(constraint_key, constraint)], TokenSpanIndex::INVALID)
            })
            .collect();
        self.ctx.intern_attr(AttrValue::List(entries, TokenSpanIndex::INVALID))
    }

    /// Whether `ty` satisfies the trait `constraint`. A parameter satisfies what its own bound implies.
    pub(super) fn satisfies(&self, constraint: &str, ty: TypeId) -> bool {
        let table = self.ctx.extension::<crate::parser::ir::traits::TraitTable>();
        table.holds(self.ctx, constraint, ty, &|v| v.trait_name(self.ctx).map(str::to_owned))
    }
}
