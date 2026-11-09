//! Constraints on type parameters: `T: integer`, `T: numeric`.
//!
//! A trait is a set of kinds of type. The builtin ones are `type` (any), `integer`, `float` and
//! `number` (integer or float); `type.trait @name = a, b` defines one as the union of others.
//! A type satisfies a trait when its kind is in the set, and a parameter declared with trait `A`
//! may be used where `B` is required when every kind in `A` is in `B`.

use std::{collections::HashMap, sync::RwLock};

use super::{
    context::Context,
    ids::TypeId,
    types::{GenericVar, Type},
};

/// A set of kinds: integer, float, anything else.
pub type Kinds = u8;
pub const INT: Kinds = 1;
pub const FLOAT: Kinds = 2;
pub const OTHER: Kinds = 4;

pub const BUILTIN: &[&str] = &["type", "integer", "float", "number"];

/// The constraint of a parameter written without one (`<T>`): universal, as in a C++ template.
/// Every use of it is accepted where the function is written and checked where it is
/// instantiated with a real type. (`<T: type>` is the opposite: a bound that promises nothing,
/// so no op may use `T` at all.)
pub const UNIVERSAL: &str = "*";

#[derive(Debug, Default)]
pub struct TraitTable {
    defined: RwLock<HashMap<String, Vec<String>>>,
}

impl TraitTable {
    /// Defines `name` as the union of `members`. A repeated name keeps its first definition.
    pub fn define(&self, name: &str, members: Vec<String>) {
        self.defined
            .write()
            .expect("trait table lock")
            .entry(name.to_owned())
            .or_insert(members);
    }

    pub fn is_trait(&self, name: &str) -> bool {
        name == UNIVERSAL
            || BUILTIN.contains(&name)
            || self
                .defined
                .read()
                .expect("trait table lock")
                .contains_key(name)
    }

    /// The kinds a trait covers; `None` for a name that is no trait (or a definition that
    /// reaches one).
    pub fn kinds(&self, name: &str) -> Option<Kinds> {
        self.kinds_at(name, 0)
    }

    fn kinds_at(&self, name: &str, depth: usize) -> Option<Kinds> {
        match name {
            "type" | UNIVERSAL => return Some(INT | FLOAT | OTHER),
            "integer" => return Some(INT),
            "float" => return Some(FLOAT),
            "number" => return Some(INT | FLOAT),
            _ => {}
        }
        // a definition that mentions itself (or too deep a chain) covers nothing
        if depth > 16 {
            return None;
        }
        let members = self
            .defined
            .read()
            .expect("trait table lock")
            .get(name)?
            .clone();
        members
            .iter()
            .try_fold(0, |acc, m| self.kinds_at(m, depth + 1).map(|k| acc | k))
    }

    /// Whether something declared `have` may be used where `need` is required.
    pub fn implies(&self, have: &str, need: &str) -> bool {
        // a universal parameter is checked when it is instantiated
        if have == UNIVERSAL {
            return true;
        }
        match (self.kinds(have), self.kinds(need)) {
            (Some(h), Some(n)) => h & !n == 0,
            _ => have == need,
        }
    }

    /// Whether `ty` satisfies the trait `constraint`. A type parameter satisfies what its own
    /// declared trait (from `declared`) implies.
    pub fn holds(
        &self,
        ctx: &Context,
        constraint: &str,
        ty: TypeId,
        declared: &dyn Fn(GenericVar) -> Option<String>,
    ) -> bool {
        let Some(need) = self.kinds(constraint) else {
            return true; // reported where the trait was named
        };
        let kind = match ctx.get_type(ty.base()) {
            Some(Type::Generic(var)) => {
                return declared(*var).is_some_and(|have| self.implies(&have, constraint));
            }
            Some(Type::Integer(_) | Type::Signed(_) | Type::Unsigned(_) | Type::Index) => INT,
            Some(Type::Float(_)) => FLOAT,
            Some(_) => OTHER,
            None => return true,
        };
        need & kind != 0
    }
}

/// Whether a type has what a trait asks for, as far as is known where the question is asked.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Satisfaction {
    Yes,
    No,
    /// A universal parameter (`<T>`): not known until it is instantiated.
    Deferred,
}

/// The constraint parameter `var` was declared with (`integer`, `*` for none), from the
/// `generics` attribute of its owner.
pub fn declared_constraint(
    module: &super::module::Module,
    ctx: &Context,
    var: GenericVar,
) -> Option<String> {
    use super::attr::AttrValue;
    let owner = module.ops.get(var.owner)?;
    let AttrValue::Dict(items, _) = ctx.get_attr(owner.attrs)? else {
        return None;
    };
    let key = module.keys.generics;
    let (_, list) = items.iter().find(|(k, _)| *k == key)?;
    let AttrValue::List(entries, _) = ctx.get_attr(*list)? else {
        return None;
    };
    let AttrValue::Dict(fields, _) = entries.get(var.index as usize)? else {
        return None;
    };
    let key = module.keys.constraint;
    let (_, value) = fields.iter().find(|(k, _)| *k == key)?;
    match ctx.get_attr(*value)? {
        AttrValue::Str(s, _) => Some(module.get_string(*s).to_owned()),
        _ => None,
    }
}

/// Where parameter `var` was written: the tokens of its name, and of its constraint when it has
/// one (none for `<T>`). None when the IR was not read from text.
pub fn declared_sites(
    module: &super::module::Module,
    ctx: &Context,
    var: GenericVar,
) -> Option<(
    [dark_lang_common::lexer::token_buffer::TokenIndex; 2],
    Option<[dark_lang_common::lexer::token_buffer::TokenIndex; 2]>,
)> {
    use super::attr::AttrValue;
    use dark_lang_common::lexer::token_buffer::TokenIndex;
    let owner = module.ops.get(var.owner)?;
    let AttrValue::Dict(items, _) = ctx.get_attr(owner.attrs)? else {
        return None;
    };
    let key = module.keys.generics;
    let (_, list) = items.iter().find(|(k, _)| *k == key)?;
    let AttrValue::List(entries, _) = ctx.get_attr(*list)? else {
        return None;
    };
    let AttrValue::Dict(fields, _) = entries.get(var.index as usize)? else {
        return None;
    };
    let key = module.intern_string("at");
    let (_, value) = fields.iter().find(|(k, _)| *k == key)?;
    let AttrValue::List(tokens, _) = ctx.get_attr(*value)? else {
        return None;
    };
    let token = |i: usize| match tokens.get(i)? {
        AttrValue::Int(id, _) => module
            .integer(*id)
            .and_then(|n| n.to_i32())
            .filter(|&n| n >= 0)
            .map(TokenIndex::new),
        _ => None,
    };
    let name = [token(0)?, token(1)?];
    let constraint = token(2).zip(token(3)).map(|(a, b)| [a, b]);
    Some((name, constraint))
}

impl TraitTable {
    /// Whether `ty` (a shaped type counts as its element) satisfies the trait `need`. A parameter
    /// satisfies what its declared constraint implies; a universal one defers the question.
    pub fn satisfaction(
        &self,
        ctx: &Context,
        need: &str,
        ty: TypeId,
        declared: &dyn Fn(GenericVar) -> Option<String>,
    ) -> Satisfaction {
        let Some(wanted) = self.kinds(need) else {
            return Satisfaction::Yes;
        };
        let elem = match ctx.get_type(ty.base()) {
            Some(
                Type::Vector { elem, .. } | Type::Tensor { elem, .. } | Type::Memref { elem, .. },
            ) => *elem,
            _ => ty,
        };
        match ctx.get_type(elem.base()) {
            Some(Type::Generic(var)) => match declared(*var) {
                Some(have) if have == UNIVERSAL => Satisfaction::Deferred,
                Some(have) if self.implies(&have, need) => Satisfaction::Yes,
                Some(_) => Satisfaction::No,
                None => Satisfaction::Deferred,
            },
            Some(Type::Integer(_) | Type::Signed(_) | Type::Unsigned(_) | Type::Index)
                if wanted & INT != 0 =>
            {
                Satisfaction::Yes
            }
            Some(Type::Float(_)) if wanted & FLOAT != 0 => Satisfaction::Yes,
            Some(
                Type::Integer(_)
                | Type::Signed(_)
                | Type::Unsigned(_)
                | Type::Index
                | Type::Float(_),
            ) => Satisfaction::No,
            Some(_) if wanted & OTHER != 0 => Satisfaction::Yes,
            Some(_) => Satisfaction::No,
            None => Satisfaction::Yes,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn builtin_traits() {
        let t = TraitTable::default();
        assert!(t.implies("integer", "number"));
        assert!(t.implies("float", "number"));
        assert!(!t.implies("number", "integer"));
        assert!(t.implies("integer", "type"));
        assert!(!t.implies("type", "integer"));
        assert!(t.implies("integer", "integer"));
    }

    #[test]
    fn user_traits_are_unions() {
        let t = TraitTable::default();
        t.define("wide", vec!["integer".into(), "float".into()]);
        t.define("scalar", vec!["wide".into()]);
        assert_eq!(t.kinds("wide"), Some(INT | FLOAT));
        assert!(t.implies("integer", "wide"));
        assert!(t.implies("wide", "number"));
        assert!(t.implies("scalar", "number"));
        assert!(!t.implies("wide", "integer"));
        assert!(t.is_trait("scalar"));
        assert!(!t.is_trait("nope"));
    }

    #[test]
    fn cycles_cover_nothing() {
        let t = TraitTable::default();
        t.define("a", vec!["b".into()]);
        t.define("b", vec!["a".into()]);
        assert_eq!(t.kinds("a"), None);
    }
}
