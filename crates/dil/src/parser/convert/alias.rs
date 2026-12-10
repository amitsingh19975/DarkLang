//! Lazy alias expansion. Aliases are collected first (a use may come before its definition),
//! converted on first use and memoized. A cycle is one diagnostic.

use dark_lang_common::lexer::token_buffer::TokenIndex;
use dark_lang_diagnostics::errors::diganostic_error::{InfiniteType, UnknownAlias};

use super::*;

#[derive(Clone)]
pub(super) enum State<T> {
    Pending,
    /// being converted: reaching it again is a cycle
    Active,
    Done(T),
}

#[derive(Clone)]
pub(super) struct Entry<T> {
    pub value: NodeId,
    pub state: State<T>,
    /// Symbols the converted value mentions, replayed at every use.
    pub syms: Vec<(
        smallvec::SmallVec<[dark_lang_common::value_store::IdentifierId; 2]>,
        smallvec::SmallVec<[TokenIndex; 2]>,
    )>,
}

impl Converter<'_> {
    pub(super) fn collect_aliases(&mut self) {
        for item in self.child_nodes(self.cst.root) {
            let kind = self.kind(item);
            if !matches!(kind, NodeKind::AttrAlias | NodeKind::TypeAlias) {
                continue;
            }
            let (Some(name), Some(value)) = (
                self.find(item, NodeKind::Name),
                self.find(item, NodeKind::AliasValue),
            ) else {
                continue;
            };
            let name = self.name_text(name);
            // a repeated name was reported by the parser; the first definition is the one used
            if kind == NodeKind::AttrAlias {
                self.attr_aliases.entry(name).or_insert(Entry {
                    value,
                    state: State::Pending,
                    syms: Vec::new(),
                });
            } else {
                self.type_aliases.entry(name).or_insert(Entry {
                    value,
                    state: State::Pending,
                    syms: Vec::new(),
                });
            }
        }
    }

    /// `#name` stands for `attr`, which the host made: there is no text of it to convert.
    pub(super) fn give_attr_alias(&mut self, name: &str, attr: AttrId) {
        let entry = Entry { value: self.cst.root, state: State::Done(attr), syms: Vec::new() };
        self.attr_aliases.insert(name.to_owned(), entry);
    }

    pub(super) fn has_type_alias(&self, name: &str) -> bool {
        self.type_aliases.contains_key(name)
    }

    pub(super) fn has_attr_alias(&self, name: &str) -> bool {
        self.attr_aliases.contains_key(name)
    }

    /// The type an `!alias` stands for. Unknown aliases are reported and poison.
    pub(super) fn type_alias(&mut self, name: &str, at: Where) -> TypeId {
        let Some(entry) = self.type_aliases.get_mut(name) else {
            self.error(at, UnknownAlias::diag(name, "type"));
            return TypeId::POISON;
        };
        match entry.state {
            State::Done(done) => return done,
            State::Active => {
                self.error(at, InfiniteType::diag(name));
                return TypeId::POISON;
            }
            State::Pending => entry.state = State::Active,
        }
        let value = entry.value;
        let converted = match self.child_nodes(value).first().copied() {
            Some(node) => self.type_node(node),
            None => TypeId::POISON,
        };
        if let Some(entry) = self.type_aliases.get_mut(name) {
            entry.state = State::Done(converted);
        }
        converted
    }

    /// The attribute a `#alias` stands for. Symbols it mentions count as references made here,
    /// at every use.
    pub(super) fn attr_alias(&mut self, name: &str, at: Where) -> AttrId {
        let Some(entry) = self.attr_aliases.get_mut(name) else {
            self.error(at, UnknownAlias::diag(name, "attribute"));
            return self.poison_attr();
        };
        match entry.state {
            State::Done(done) => {
                let syms = entry.syms.clone();
                for (path, ends) in syms {
                    self.record_symbol_use(path, at, ends);
                }
                return done;
            }
            State::Active => {
                self.error(at, InfiniteType::diag(name));
                return self.poison_attr();
            }
            State::Pending => entry.state = State::Active,
        }
        let value = entry.value;
        self.alias_syms.push(Vec::new());
        let converted = match self.child_nodes(value).first().copied() {
            Some(node) => self.attr_node(node),
            None => self.poison_attr(),
        };
        let syms = self.alias_syms.pop().unwrap_or_default();
        if let Some(entry) = self.attr_aliases.get_mut(name) {
            entry.state = State::Done(converted);
            entry.syms = syms.clone();
        }
        for (path, ends) in syms {
            self.record_symbol_use(path, at, ends);
        }
        converted
    }
}
