//! Reading a file written by an older version of a dialect.
//!
//! A file records the version of each dialect its items use (`IrDialect::version`). When a dialect changes what an op means or how it is written (a
//! rename, an attribute that moved), its version goes up and an *upgrader* is registered for the version it left: a function that is given each op of
//! that dialect, as the file had it, and changes it into what the next version has. The loader applies them in a chain, one version after the other, until
//! the op is of the dialect the compiler has. A file of a version the compiler has not got yet is refused: only a newer compiler can read it.
//!
//! ```text
//! ctx.extension::<UpgraderRegistry>().register("cf", 1, |op| {
//!     if op.name() == "cf.br" { op.rename_op("cf.branch"); op.rename_attr("dest", "target"); }
//! });
//! ```
//!
//! What an upgrader sees is the op's name, its attributes and its operands (it can drop one, swap two, or move one): its results, successors and regions
//! stay as written. Types and attributes that hold data of a dialect (`!dialect.name`) are not upgraded.

use std::sync::{Arc, Mutex};

use ahash::AHashMap;
use dark_lang_common::value_store::StringLiteralId;

use super::{DilmError, DilmFile};
use crate::parser::ir::{
    attr::AttrValue,
    context::Context,
    dialect::dialect::ParseContext,
    ids::AttrId,
    loc::TokenSpanIndex,
    module::Module,
    op::Use,
};

/// The version of the layout of the ops that this compiler writes for the dialects, which the header of a file spells as an edition.
///
/// An edition fixes the defaults of the dialects as a whole and is chosen for a unit; no edition has been cut since the language started, so there is one.
pub const CURRENT_EDITION: &str = "0";

/// Changes an op of a dialect as it was at one version into what it is at the next.
pub type Upgrader = fn(&mut OpRecord);

/// The upgraders of a context, by dialect and the version each one upgrades *from*.
#[derive(Default)]
pub struct UpgraderRegistry {
    map: Mutex<AHashMap<(String, u32), Upgrader>>,
}

impl UpgraderRegistry {
    /// Registers `upgrader` for the ops of `dialect` in a file of version `from`: it makes them ops of version `from + 1`. A second one for the same
    /// version replaces the first.
    pub fn register(&self, dialect: &str, from: u32, upgrader: Upgrader) {
        self.map.lock().expect("upgraders").insert((dialect.to_owned(), from), upgrader);
    }

    pub fn get(&self, dialect: &str, from: u32) -> Option<Upgrader> {
        self.map.lock().expect("upgraders").get(&(dialect.to_owned(), from)).copied()
    }
}

/// An attribute of a record: one that is in the file, or one the upgrader made.
enum Entry {
    Id(AttrId),
    Value(AttrValue),
}

/// An op as the file has it, for an upgrader to change.
pub struct OpRecord<'a> {
    ctx: &'a Context,
    module: &'a Module,
    name: String,
    attrs: Vec<(String, Entry)>,
    operands: Vec<Use>,
    changed: bool,
}

impl OpRecord<'_> {
    /// The name of the op (`dialect.op`).
    pub fn name(&self) -> &str {
        &self.name
    }

    /// How many operands the op has now.
    pub fn operand_count(&self) -> usize {
        self.operands.len()
    }

    /// Takes operand `at` away; `false` when there is none.
    pub fn drop_operand(&mut self, at: usize) -> bool {
        if at >= self.operands.len() {
            return false;
        }
        self.operands.remove(at);
        self.changed = true;
        true
    }

    /// Exchanges two operands; `false` when one is missing.
    pub fn swap_operands(&mut self, a: usize, b: usize) -> bool {
        if a >= self.operands.len() || b >= self.operands.len() {
            return false;
        }
        self.operands.swap(a, b);
        self.changed |= a != b;
        true
    }

    /// Moves operand `from` to position `to`, the ones between shifting over; `false` when either is out of range.
    pub fn move_operand(&mut self, from: usize, to: usize) -> bool {
        if from >= self.operands.len() || to >= self.operands.len() {
            return false;
        }
        let operand = self.operands.remove(from);
        self.operands.insert(to, operand);
        self.changed |= from != to;
        true
    }

    pub fn rename_op(&mut self, name: &str) {
        self.name = name.to_owned();
        self.changed = true;
    }

    pub fn has_attr(&self, key: &str) -> bool {
        self.attrs.iter().any(|(k, _)| k == key)
    }

    /// The value of an attribute.
    pub fn attr(&self, key: &str) -> Option<AttrValue> {
        match &self.attrs.iter().find(|(k, _)| k == key)?.1 {
            Entry::Id(id) => self.ctx.get_attr(*id).map(|a| (*a).clone()),
            Entry::Value(v) => Some(v.clone()),
        }
    }

    /// Gives an attribute another name; `false` when there is none of that name. An attribute of the new name that was there is replaced.
    pub fn rename_attr(&mut self, from: &str, to: &str) -> bool {
        if !self.has_attr(from) {
            return false;
        }
        if from == to {
            return true;
        }
        self.attrs.retain(|(k, _)| k != to);
        if let Some(entry) = self.attrs.iter_mut().find(|(k, _)| k == from) {
            entry.0 = to.to_owned();
        }
        self.changed = true;
        true
    }

    /// Takes an attribute away; `false` when there is none of that name.
    pub fn drop_attr(&mut self, key: &str) -> bool {
        let before = self.attrs.len();
        self.attrs.retain(|(k, _)| k != key);
        self.changed |= self.attrs.len() != before;
        self.attrs.len() != before
    }

    /// Sets an attribute (replacing the one of that name).
    pub fn set_attr(&mut self, key: &str, value: AttrValue) {
        self.attrs.retain(|(k, _)| k != key);
        self.attrs.push((key.to_owned(), Entry::Value(value)));
        self.changed = true;
    }

    pub fn set_str(&mut self, key: &str, text: &str) {
        let id = self.module.intern_string(text);
        self.set_attr(key, AttrValue::Str(id, TokenSpanIndex::INVALID));
    }

    pub fn set_bool(&mut self, key: &str, value: bool) {
        self.set_attr(key, AttrValue::Bool(value, TokenSpanIndex::INVALID));
    }

    pub fn set_unit(&mut self, key: &str) {
        self.set_attr(key, AttrValue::Unit(TokenSpanIndex::INVALID));
    }

    pub fn set_int(&mut self, key: &str, value: i64) {
        let id = self.module.buf.value_store.intern_int(rug::Integer::from(value));
        self.set_attr(key, AttrValue::Int(id, TokenSpanIndex::INVALID));
    }

    /// The name, and the attributes as the dictionary they came in (`None` when nothing changed).
    fn finish(self) -> (String, Option<AttrId>, Vec<Use>) {
        if !self.changed {
            return (self.name, None, self.operands);
        }
        let items: Vec<(StringLiteralId, AttrId)> = self
            .attrs
            .into_iter()
            .map(|(key, entry)| {
                let id = match entry {
                    Entry::Id(id) => id,
                    Entry::Value(v) => self.ctx.intern_attr(v),
                };
                (self.module.intern_string(&key), id)
            })
            .collect();
        (self.name, Some(self.ctx.intern_attr(AttrValue::Dict(items, TokenSpanIndex::INVALID))), self.operands)
    }
}

/// What a file needs to be upgraded to, worked out once before its items are read.
pub(super) struct Plan {
    /// `(dialect, version in the file, version here)`, for the dialects that differ.
    steps: Vec<(String, u32, u32)>,
    registry: Arc<UpgraderRegistry>,
}

impl Plan {
    /// A plan that upgrades nothing.
    pub(super) fn none(ctx: &Context) -> Plan {
        Plan { steps: Vec::new(), registry: ctx.extension::<UpgraderRegistry>() }
    }

    /// Checks the versions of the dialects of `file` against the ones registered: a newer one is refused, and an older one needs an upgrader for each version
    /// it is behind.
    pub(super) fn new(ctx: &Context, module: &Module, file: &DilmFile) -> Result<Plan, DilmError> {
        let mut plan = Plan::none(ctx);
        for used in &file.dialects {
            let dialect = module.loc_reg.by_name(&used.name).or_else(|| ctx.registry.read().by_name(&used.name)).ok_or_else(|| DilmError::UnknownDialect(used.name.clone()))?;
            let here = dialect.version();
            if used.version > here {
                return Err(DilmError::DialectNewer { dialect: used.name.clone(), file: used.version, compiler: here });
            }
            // the versions from the file's up to the first one this dialect reads as it is have to be upgraded step by step
            let target = dialect.compatible_from().min(here);
            if used.version < target {
                for from in used.version..target {
                    if plan.registry.get(&used.name, from).is_none() {
                        return Err(DilmError::MissingUpgrader { dialect: used.name.clone(), from });
                    }
                }
                plan.steps.push((used.name.clone(), used.version, target));
            }
        }
        Ok(plan)
    }

    pub(super) fn is_empty(&self) -> bool {
        self.steps.is_empty()
    }

    /// The op `name` with `attrs` as the current version of its dialect has it, when it is of a dialect that was upgraded and an upgrader changed it.
    pub(super) fn upgrade(&self, ctx: &Context, module: &Module, name: &str, attrs: AttrId, operands: &mut Vec<Use>) -> Option<(String, AttrId)> {
        if self.steps.is_empty() {
            return None;
        }
        let id = {
            let local = module.loc_reg.lookup(name, ParseContext::OpBody);
            if local.is_valid() { local } else { ctx.registry.read().lookup(name, ParseContext::OpBody) }
        };
        let dialect = module.resolve_dialect(ctx, id)?;
        let (_, from, to) = self.steps.iter().find(|(d, _, _)| d == dialect.name())?;
        let mut entries = Vec::new();
        if let Some(AttrValue::Dict(items, _)) = ctx.get_attr(attrs).as_deref() {
            for (key, id) in items {
                entries.push((module.get_string(*key).to_owned(), Entry::Id(*id)));
            }
        }
        let mut record = OpRecord { ctx, module, name: name.to_owned(), attrs: entries, operands: std::mem::take(operands), changed: false };
        for version in *from..*to {
            let upgrader = self.registry.get(dialect.name(), version).expect("checked when the plan was made");
            upgrader(&mut record);
        }
        let (name, attrs_out, kept) = record.finish();
        *operands = kept;
        Some((name, attrs_out.unwrap_or(attrs)))
    }
}
