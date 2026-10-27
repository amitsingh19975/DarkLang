//! Generic parameters: reading a `<T: integer, N: index>` header, keeping the parameters in scope
//! while a symbol is converted, and checking an argument against a constraint.

use ahash::AHashMap as HashMap;

use dark_lang_diagnostics::errors::diganostic_error::UnknownType;

use super::*;
use crate::parser::ir::{
    attr::AttrValue,
    ids::{AttrId, TypeId},
    loc::TokenSpanIndex,
    types::{GenericVar, Type},
};

/// The traits a type parameter can be constrained by.
pub use crate::parser::ir::traits::BUILTIN as TRAITS;

/// What a parameter is declared to be.
#[derive(Debug, Clone)]
pub enum Constraint {
    /// A type parameter: `T: integer`.
    Trait(String),
    /// A constant parameter whose value has this type: `N: index`.
    Type(TypeId),
}

/// One parameter of a header.
#[derive(Debug, Clone)]
pub struct GenericDecl {
    pub name: String,
    pub constraint: Constraint,
}

impl GenericDecl {
    pub fn is_const(&self) -> bool {
        matches!(self.constraint, Constraint::Type(_))
    }
}

/// A parameter in scope.
#[derive(Debug, Clone)]
pub(super) struct GenericInfo {
    pub var: GenericVar,
    pub is_const: bool,
    /// The trait of a type parameter.
    pub constraint: Option<String>,
}

pub(super) type GenericScope = HashMap<String, GenericInfo>;

impl Converter<'_> {
    /// The parameters of a `GenericHeader` node. A constraint that names a trait makes a type
    /// parameter; one that is a type (`index`, `i32`) makes a constant one.
    pub(super) fn read_generic_header(&mut self, header: NodeId) -> Vec<GenericDecl> {
        let mut out = Vec::new();
        for p in self.child_nodes(header) {
            if self.kind(p) != NodeKind::GenericParam {
                continue;
            }
            let Some(name) = self.find(p, NodeKind::Name) else {
                continue;
            };
            let name = self.name_text(name);
            let Some(constraint) = self.child_nodes(p).into_iter().find(|&n| {
                matches!(
                    self.kind(n),
                    NodeKind::BuiltinType
                        | NodeKind::Type
                        | NodeKind::TypeRef
                        | NodeKind::FuncType
                        | NodeKind::SymbolType
                )
            }) else {
                // `<T>`: universal, anything until it is instantiated
                out.push(GenericDecl {
                    name,
                    constraint: Constraint::Trait(crate::parser::ir::traits::UNIVERSAL.to_owned()),
                });
                continue;
            };
            // a lone identifier is a trait unless it names a type
            let word = (self.kind(constraint) == NodeKind::BuiltinType
                && self.find(constraint, NodeKind::TypeParams).is_none())
            .then(|| self.find(constraint, NodeKind::Name))
            .flatten()
            .map(|n| self.name_text(n));
            let table = self.ctx.extension::<crate::parser::ir::traits::TraitTable>();
            let constraint_kind = match word {
                Some(w) if table.is_trait(&w) => Constraint::Trait(w),
                _ => {
                    let ty = self.type_node(constraint);
                    if matches!(
                        self.ctx.get_type(ty.base()),
                        Some(Type::Integer(_)) | Some(Type::Index) | Some(Type::Float(_))
                    ) {
                        Constraint::Type(ty)
                    } else {
                        if ty != TypeId::POISON {
                            let at = self.loc(constraint);
                            let shown = self.type_str(ty);
                            self.error(at, UnknownType::diag(&shown));
                        }
                        continue;
                    }
                }
            };
            out.push(GenericDecl {
                name,
                constraint: constraint_kind,
            });
        }
        out
    }

    /// Puts `decls` in scope, owned by `owner`, until [`Self::pop_generics`].
    pub(super) fn push_generics(&mut self, decls: &[GenericDecl], owner: crate::parser::ir::ids::OpId) -> Vec<GenericVar> {
        let mut scope = GenericScope::new();
        let mut vars = Vec::new();
        for (index, d) in decls.iter().enumerate() {
            let var = GenericVar {
                owner,
                index: index as u32,
            };
            scope.insert(
                d.name.clone(),
                GenericInfo {
                    var,
                    is_const: d.is_const(),
                    constraint: match &d.constraint {
                        Constraint::Trait(t) => Some(t.clone()),
                        Constraint::Type(_) => None,
                    },
                },
            );
            vars.push(var);
        }
        self.generics.push(scope);
        vars
    }

    pub(super) fn pop_generics(&mut self) {
        self.generics.pop();
    }

    /// The trait a type parameter in scope was declared with.
    pub(super) fn var_constraint(&self, var: GenericVar) -> Option<String> {
        self.generics
            .iter()
            .flat_map(|s| s.values())
            .find(|g| g.var == var)
            .and_then(|g| g.constraint.clone())
    }

    /// The `generics` attribute describing `decls`: a list of `{name, constraint}`.
    pub(super) fn generics_attr(&mut self, decls: &[GenericDecl]) -> AttrId {
        let (name_key, constraint_key) = (
            self.module.intern_string("name"),
            self.module.intern_string("constraint"),
        );
        let entries = decls
            .iter()
            .map(|d| {
                let text = self.module.intern_string(&d.name);
                let name = self.ctx.intern_attr(AttrValue::Str(text, TokenSpanIndex::INVALID));
                let constraint = match &d.constraint {
                    Constraint::Trait(t) => {
                        let s = self.module.intern_string(t);
                        self.ctx.intern_attr(AttrValue::Str(s, TokenSpanIndex::INVALID))
                    }
                    Constraint::Type(ty) => {
                        self.ctx.intern_attr(AttrValue::Type(*ty, TokenSpanIndex::INVALID))
                    }
                };
                AttrValue::Dict(
                    vec![(name_key, name), (constraint_key, constraint)],
                    TokenSpanIndex::INVALID,
                )
            })
            .collect();
        self.ctx
            .intern_attr(AttrValue::List(entries, TokenSpanIndex::INVALID))
    }

    /// Whether `ty` satisfies the trait `constraint`. A parameter of an enclosing symbol
    /// satisfies what its own constraint implies.
    pub(super) fn satisfies(&self, constraint: &str, ty: TypeId) -> bool {
        let table = self.ctx.extension::<crate::parser::ir::traits::TraitTable>();
        table.holds(self.ctx, constraint, ty, &|v| self.var_constraint(v))
    }
}
