//! Constraints on type parameters: `T: integer`, `T: numeric`.
//!
//! A trait is a set of kinds of type. The builtin ones are `type` (any), `integer`, `float` and
//! `number` (integer or float); `type.trait @name = a, b` defines one as the union of others.
//! A type satisfies a trait when its kind is in the set, and a parameter declared with trait `A`
//! may be used where `B` is required when every kind in `A` is in `B`.

use dark_lang_adt::map::ConcurrentMap;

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

/// What used to mark a parameter written without a bound (`<T>`, universal). A parameter with no bound is now `type` (`doc/generics.md`);
/// the name stays for `.dilm` files written before, which are read as `type`.
pub const UNIVERSAL: &str = "*";

#[derive(Debug, Default)]
pub struct TraitTable {
    defined: ConcurrentMap<String, Vec<String>>,
}

impl TraitTable {
    /// Defines `name` as the union of `members`. A repeated name keeps its first definition.
    pub fn define(&self, name: &str, members: Vec<String>) {
        self.defined.entry(name.to_owned()).or_insert(members);
    }

    pub fn is_trait(&self, name: &str) -> bool {
        name == UNIVERSAL || BUILTIN.contains(&name) || self.defined.contains_key(name)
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
        let members = self.defined.get(name)?.clone();
        members
            .iter()
            .try_fold(0, |acc, m| self.kinds_at(m, depth + 1).map(|k| acc | k))
    }

    /// Whether something declared `have` may be used where `need` is required.
    pub fn implies(&self, have: &str, need: &str) -> bool {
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
            Some(Type::Integer(_) | Type::Index) => INT,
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
