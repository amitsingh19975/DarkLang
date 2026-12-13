use std::{cell::RefCell, sync::Arc};

use ahash::AHashMap;
use dark_lang_adt::radix_trie::RadixTrie;
use smallvec::SmallVec;

use super::dialect::{IrDialect, ParseContext};

pub type ArcDialect = Arc<dyn IrDialect>;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(C)]
pub struct DialectId {
    /// Dialect registry uid.
    uid: u32,
    /// Dialect id inside the registry.
    id: u32,
}

impl DialectId {
    pub const INVALID: DialectId = DialectId {
        uid: u32::MAX,
        id: 0,
    };

    pub fn is_valid(&self) -> bool {
        return self.uid != u32::MAX;
    }
}

impl std::fmt::Display for DialectId {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if self.is_valid() {
            write!(f, "DialectId(uid: {}, id: {})", self.uid, self.id)
        } else {
            write!(f, "DialectId(<INVALID>)")
        }
    }
}

#[derive(Debug, Clone)]
pub struct DialectRegistry {
    uid: u32,

    /// All registered dialects in insertion order.
    dialects: Vec<ArcDialect>,

    /// RadixTrie for O(prefix-length) cold lookup (copy-on-write via `Arc` so cloning the builtin
    /// registry for each new `Context` is O(1) and shares the built trie).
    op_trie: Arc<RadixTrie<DialectId>>,
}

thread_local! {
    /// Lookup cache per thread (a registry is shared by reference between threads): op name ->
    /// handler, for one registry in one state (its uid and how many dialects it holds).
    static OP_CACHE: RefCell<AHashMap<(u32, usize), AHashMap<String, Option<DialectId>>>> =
        RefCell::new(AHashMap::new());
}

impl DialectRegistry {
    pub fn new() -> Self {
        static UID: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        let uid = UID.fetch_add(1, std::sync::atomic::Ordering::Relaxed);

        Self {
            uid,
            dialects: Default::default(),
            op_trie: Arc::new(RadixTrie::new()),
        }
    }

    /// A registry that numbers dialects exactly as this one does (same uid, same ids) but holds
    /// `dialects` instead: separate objects, so threads that each use their own copy do not share
    /// the dialects' reference counts. `None` unless `dialects` are the same dialects in the same
    /// order.
    /// Resolves `name` to its packed `DialectOpId` using the registered dialect for `dialect_id`
    /// (falls back to `DialectOpId::from_name` for builtin ops).
    #[inline]
    pub fn lookup_op_id(&self, dialect_id: DialectId, name: &str) -> super::op_id::DialectOpId {
        if let Some(d) = self.get_dialect(dialect_id) {
            let id = d.lookup_op(name);
            if id.is_known() {
                return id;
            }
        }
        super::op_id::DialectOpId::from_name(name)
    }

    /// Looks up the static op name for a `DialectOpId` across all registered dialects (including custom ones).
    #[inline]
    pub fn op_name(&self, id: super::op_id::DialectOpId) -> Option<&'static str> {
        if let Some(s) = id.as_str() {
            return Some(s);
        }
        let d_id = id.dialect();
        let o_idx = id.op() as usize;
        if d_id == 0 || o_idx == 0 {
            return None;
        }
        self.dialects
            .iter()
            .find(|d| d.op_dialect_id() == d_id)
            .and_then(|d| d.op_names().get(o_idx - 1).copied())
    }

    pub fn fork_with(&self, dialects: Vec<ArcDialect>) -> Option<DialectRegistry> {
        let same = dialects.len() == self.dialects.len()
            && dialects
                .iter()
                .zip(&self.dialects)
                .all(|(a, b)| a.name() == b.name());
        if !same {
            return None;
        }
        Some(DialectRegistry {
            uid: self.uid,
            dialects,
            op_trie: Arc::clone(&self.op_trie),
        })
    }

    fn to_dialect_id(&self, id: u32) -> DialectId {
        DialectId { uid: self.uid, id }
    }

    pub fn register(&mut self, handler: ArcDialect) {
        let idx = self.to_dialect_id(self.dialects.len() as u32);
        let trie = Arc::make_mut(&mut self.op_trie);

        for rule in handler.match_rules() {
            for &key in rule.keys() {
                trie.insert_str(key, idx);
            }
        }

        self.dialects.push(handler);
    }

    pub fn register_all(&mut self, handlers: Vec<ArcDialect>) {
        for h in handlers {
            self.register(h);
        }
    }

    pub fn drain(&mut self) -> Vec<ArcDialect> {
        self.op_trie = Arc::new(RadixTrie::new());
        std::mem::take(&mut self.dialects)
    }

    pub fn lookup(&self, op: &str, ctx: ParseContext) -> DialectId {
        let name = op.trim_start_matches(['#', '!']);

        let key = (self.uid, self.dialects.len());
        let cached = OP_CACHE.with(|c| c.borrow().get(&key).and_then(|m| m.get(name).copied()));
        if let Some(Some(i)) = cached {
            let d = &self.dialects[i.id as usize];
            if d.matches(name, ctx) {
                return i;
            }
        }

        let mut buf = SmallVec::new();

        for &id in self.op_trie.longest_prefix_str(name, &mut buf) {
            let handler = self.dialects[id.id as usize].clone();
            if handler.matches(name, ctx) {
                OP_CACHE.with(|c| {
                    c.borrow_mut()
                        .entry(key)
                        .or_default()
                        .insert(name.to_string(), Some(id))
                });
                return id;
            }
        }

        DialectId::INVALID
    }

    /// A registry that numbers the dialects of this one as it does (same uid, same ids, so the ids of the ops made with this one stay valid) and
    /// also holds `extra`, which come after them.
    pub fn extended(&self, extra: Vec<ArcDialect>) -> DialectRegistry {
        let mut registry = self.clone();
        registry.register_all(extra);
        registry
    }

    /// The id of the dialect called `name`.
    pub fn id_of(&self, name: &str) -> Option<DialectId> {
        let at = self.dialects.iter().position(|d| d.name() == name)?;
        Some(self.to_dialect_id(at as u32))
    }

    /// The dialect called `name` (`"scf"`).
    pub fn by_name(&self, name: &str) -> Option<ArcDialect> {
        self.dialects
            .iter()
            .find(|d| d.name() == name)
            .map(Arc::clone)
    }

    pub fn get_dialect(&self, id: DialectId) -> Option<ArcDialect> {
        if id.uid != self.uid {
            return None;
        }
        return self.dialects.get(id.id as usize).map(Arc::clone);
    }

    /// Suggestions for the diagnostics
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

    /// Every registered dialect, in registration order.
    pub fn dialects(&self) -> &[ArcDialect] {
        &self.dialects
    }

    pub fn len(&self) -> usize {
        self.dialects.len()
    }
    pub fn is_empty(&self) -> bool {
        self.dialects.is_empty()
    }

    // TODO: need to add a way to populate rewriter.
}

impl Default for DialectRegistry {
    fn default() -> Self {
        Self::new()
    }
}
