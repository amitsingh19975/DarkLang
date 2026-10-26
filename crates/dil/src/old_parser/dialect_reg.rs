use std::{cell::RefCell, sync::Arc};

use ahash::AHashMap;
use dark_lang_adt::radix_trie::RadixTrie;
use smallvec::SmallVec;

use super::dialect::{IrDialect, ParseContext};

pub type ArcDialect = Arc<dyn IrDialect + Send + Sync>;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(C)]
pub struct DialectId {
    reg_id: u32,
    id: u32,
}

impl DialectId {
    pub const INVALID: DialectId = DialectId {
        reg_id: u32::MAX,
        id: 0,
    };

    pub fn is_valid(&self) -> bool {
        return self.reg_id != u32::MAX;
    }
}

impl std::fmt::Display for DialectId {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if self.is_valid() {
            write!(f, "DialectId(reg_id: {}, id: {})", self.reg_id, self.id)
        } else {
            write!(f, "DialectId(<INVALID>)")
        }
    }
}

#[derive(Debug)]
pub struct DialectRegistry {
    reg_id: u32,
    /// All registered dialects in insertion order.
    dialects: Vec<ArcDialect>,

    /// RadixTrie for O(prefix-length) cold lookup.
    op_trie: RadixTrie<DialectId>,

    /// Cache: interned op name string -> handler index.
    op_cache: RefCell<AHashMap<String, Option<DialectId>>>,
}

impl DialectRegistry {
    pub fn new() -> Self {
        static mut UID: u32 = 0;
        let reg_id = unsafe { UID };
        unsafe { UID += 1 };

        Self {
            reg_id,
            dialects: Default::default(),
            op_trie: RadixTrie::new(),
            op_cache: Default::default(),
        }
    }

    fn to_dialect_id(&self, id: u32) -> DialectId {
        DialectId {
            reg_id: self.reg_id,
            id,
        }
    }

    pub fn register(&mut self, handler: ArcDialect) {
        let idx = self.to_dialect_id(self.dialects.len() as u32);

        for rule in handler.match_rules() {
            for &key in rule.keys() {
                self.op_trie.insert_str(key, idx);
            }
        }

        self.dialects.push(handler);
        self.op_cache.borrow_mut().clear();
    }

    pub fn register_all(&mut self, handlers: Vec<ArcDialect>) {
        for h in handlers {
            self.register(h);
        }
    }

    pub fn drain(&mut self) -> Vec<ArcDialect> {
        self.op_trie = RadixTrie::new();
        self.op_cache.borrow_mut().clear();
        std::mem::take(&mut self.dialects)
    }

    pub fn lookup(&self, op_name: &str, ctx: ParseContext) -> DialectId {
        let op_name = op_name.trim_start_matches(['#', '!']);

        {
            if let Some(cached_idx) = self.op_cache.borrow().get(op_name).copied() {
                if let Some(i) = cached_idx {
                    let d = &self.dialects[i.id as usize];
                    if d.matches(op_name, ctx) {
                        return i;
                    }
                }
            }
        }

        let mut buf = SmallVec::new();
        for &id in self.op_trie.longest_prefix_str(op_name, &mut buf) {
            let handler = self.dialects[id.id as usize].clone();
            if handler.matches(op_name, ctx) {
                self.op_cache
                    .borrow_mut()
                    .insert(op_name.to_string(), Some(id));
                return id;
            }
        }

        DialectId::INVALID
    }

    pub fn get_dialect(&self, id: DialectId) -> Option<ArcDialect> {
        if id.reg_id != self.reg_id {
            return None;
        }
        return self.dialects.get(id.id as usize).map(Arc::clone);
    }

    pub fn populate_rewrite_patterns(
        &self,
        patterns: &mut crate::parser::rewrite::PatternSet,
        ctx: &crate::parser::ir::context::Context,
    ) {
        for dialect in &self.dialects {
            dialect.populate_rewrite_patterns(patterns, ctx);
        }
    }

    /// "Did you mean?" candidates for an unknown op `name`: the radix trie's keys
    /// sharing the longest common prefix with `name` (already narrowed — the
    /// caller edit-distance-ranks just these). Sigils are trimmed as in `lookup`.
    pub fn suggest(&self, name: &str, max: usize) -> Vec<String> {
        let name = name.trim_start_matches(['#', '!']);
        let dialect_prefix = name.split('.').next().unwrap_or(name);
        let mut suggestions = Vec::new();

        for dialect in &self.dialects {
            for &candidate in dialect.valid_ops() {
                if candidate.split('.').next() == Some(dialect_prefix)
                    && !suggestions.iter().any(|existing| existing == candidate)
                {
                    suggestions.push(candidate.to_owned());
                    if suggestions.len() == max {
                        return suggestions;
                    }
                }
            }
        }

        suggestions
    }

    pub fn len(&self) -> usize {
        self.dialects.len()
    }
    pub fn is_empty(&self) -> bool {
        self.dialects.is_empty()
    }
}

impl Default for DialectRegistry {
    fn default() -> Self {
        Self::new()
    }
}
