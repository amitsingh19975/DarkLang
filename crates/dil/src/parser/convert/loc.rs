//! Source locations: `loc("file":1:2)`, `loc("name")`, `loc(unknown)`, `callsite(a at b)`,
//! `fused[a, b]`.

use super::*;
use crate::parser::ir::loc::{Loc, LocId};

impl Converter<'_> {
    /// A `Loc` node (`loc(…)`).
    pub(super) fn location(&mut self, node: NodeId) -> LocId {
        match self.child_nodes(node).first().copied() {
            Some(inner) => self.loc_inner(inner),
            None => self.module.add_location(Loc::Unknown),
        }
    }

    fn loc_inner(&mut self, node: NodeId) -> LocId {
        let _at = self.at(node);
        let loc = match self.kind(node) {
            NodeKind::LocFile => {
                let tokens = self.child_tokens(node);
                let file = tokens
                    .iter()
                    .find(|&&t| self.token_kind(t) == IrTokenKind::StringLiteral)
                    .map(|&t| self.buf.get_string_literal(t));
                let numbers: Vec<u32> = tokens
                    .iter()
                    .filter(|&&t| self.token_kind(t) == IrTokenKind::IntLiteral)
                    .map(|&t| self.number(t))
                    .collect();
                match (file, numbers.as_slice()) {
                    (Some(file), [line, col]) => Loc::File {
                        file,
                        line: *line,
                        col: *col,
                    },
                    // `"f":3:5 to 3:9`
                    (Some(file), [line, col, end_line, end_col]) => Loc::FileRange {
                        file,
                        line: *line,
                        col: *col,
                        end_line: *end_line,
                        end_col: *end_col,
                    },
                    _ => Loc::Unknown,
                }
            }
            NodeKind::LocSource => {
                let numbers: Vec<u32> = self
                    .child_tokens(node)
                    .into_iter()
                    .filter(|&t| self.token_kind(t) == IrTokenKind::IntLiteral)
                    .map(|t| self.number(t))
                    .collect();
                match numbers.as_slice() {
                    [source, first, last] => Loc::Source {
                        source: *source,
                        first: *first,
                        last: *last,
                    },
                    _ => Loc::Unknown,
                }
            }
            NodeKind::LocName => {
                match self
                    .child_tokens(node)
                    .into_iter()
                    .find(|&t| self.token_kind(t) == IrTokenKind::StringLiteral)
                {
                    Some(t) => Loc::Name(self.buf.get_string_literal(t)),
                    None => Loc::Unknown,
                }
            }
            NodeKind::LocCallsite => {
                let parts = self.child_nodes(node);
                match parts.as_slice() {
                    [callee, caller] => {
                        let callee = self.loc_inner(*callee);
                        let caller = self.loc_inner(*caller);
                        Loc::Callsite { callee, caller }
                    }
                    _ => Loc::Unknown,
                }
            }
            NodeKind::LocFused => {
                let locs = self
                    .child_nodes(node)
                    .into_iter()
                    .map(|n| self.loc_inner(n))
                    .collect();
                Loc::Fused {
                    locs,
                    metadata: None,
                }
            }
            // `loc(#alias)`: the location the alias `#alias = loc(…)` stands for
            NodeKind::LocRef => {
                let name = self
                    .descendant(node, NodeKind::Name)
                    .map(|n| self.name_text(n))
                    .unwrap_or_default();
                let target = self
                    .attr_aliases
                    .get(&name)
                    .and_then(|e| self.descendant(e.value, NodeKind::Loc));
                match target {
                    // an alias cannot refer to itself: conversion would not end
                    Some(loc) if self.loc_alias_depth < 16 => {
                        self.loc_alias_depth += 1;
                        let id = self.location(loc);
                        self.loc_alias_depth -= 1;
                        return id;
                    }
                    Some(_) => {
                        let at = self.loc(node);
                        self.error(
                            at,
                            dark_lang_diagnostics::errors::diganostic_error::InfiniteType::diag(
                                &name,
                            ),
                        );
                        Loc::Unknown
                    }
                    None => {
                        let at = self.loc(node);
                        if self.has_attr_alias(&name) {
                            self.error(
                                at,
                                dark_lang_diagnostics::errors::diganostic_error::WrongAliasKind::diag(&name, "location", "attribute"),
                            );
                        } else {
                            self.error(
                                at,
                                dark_lang_diagnostics::errors::diganostic_error::UnknownAlias::diag(
                                    &name, "location",
                                ),
                            );
                        }
                        Loc::Unknown
                    }
                }
            }
            _ => Loc::Unknown,
        };
        self.module.add_location(loc)
    }

    /// The first node of `kind` under `node`, depth first.
    fn descendant(&self, node: NodeId, kind: NodeKind) -> Option<NodeId> {
        for child in self.child_nodes(node) {
            if self.kind(child) == kind {
                return Some(child);
            }
            if let Some(found) = self.descendant(child, kind) {
                return Some(found);
            }
        }
        None
    }

    fn number(&self, t: TokenIndex) -> u32 {
        let id = self.buf.get_int_literal(t);
        self.buf.value_store.get_int(&id).to_u32().unwrap_or(0)
    }
}
