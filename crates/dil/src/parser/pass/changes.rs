use bitflags::bitflags;

use dark_lang_common::{index::Index, value_store::IdentifierId};

use super::use_index::{UseIndex, UseSite, UseSlot};

use crate::parser::ir::{
    flags::OpFlags,
    ids::{AttrId, BlockId, OpId, RegionId, ValueId},
    loc::TokenSpanIndex,
    module::Module,
    op::{Block, RegionKind},
    value::ValueDef,
};

bitflags! {
    /// The kinds of fact an analysis can depend on.
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
    pub struct ChangeSet: u8 {
        /// Ops, regions or blocks added, removed or moved.
        const STRUCTURE = 1 << 0;
        /// Terminators or successors changed.
        const CFG       = 1 << 1;
        /// Operands, results or block arguments changed (the use-def graph).
        const SSA       = 1 << 2;
        /// A value or attribute type changed.
        const TYPES     = 1 << 3;
        /// A symbol was defined, renamed, removed or a symbol reference changed.
        const SYMBOLS   = 1 << 4;
        /// An op's effect flags or attributes that decide effects changed.
        const EFFECTS   = 1 << 5;
    }
}

/// One edit: what kind, and the op whose subtree it touched.
#[derive(Debug, Clone, Copy)]
pub struct MutationEvent {
    pub changes: ChangeSet,
    /// op whose subtree changed.
    pub op: OpId,
}

/// Events in emit order.
#[derive(Debug, Default)]
pub struct MutationLog {
    events: Vec<MutationEvent>,
}

impl MutationLog {
    pub fn push(&mut self, event: MutationEvent) {
        self.events.push(event);
    }

    pub fn since(&self, cursor: usize) -> &[MutationEvent] {
        &self.events[cursor..]
    }

    pub fn len(&self) -> usize {
        self.events.len()
    }

    pub fn is_empty(&self) -> bool {
        self.events.is_empty()
    }

    /// Everything changed so far.
    pub fn changes(&self) -> ChangeSet {
        self.events
            .iter()
            .fold(ChangeSet::empty(), |all, e| all | e.changes)
    }
}

/// Where a new op goes.
#[derive(Debug, Clone, Copy)]
pub enum Place {
    /// Just before this op.
    Before(OpId),
    /// At the end of this block (after its last op, so a branch made there ends it).
    End(BlockId),
}

/// The block labels of a region, so that a fresh one does not cost a look at every block.
struct Labels {
    /// Every label a block of the region has had since this was made (an erased block's stays: it is only skipped).
    used: ahash::AHashSet<IdentifierId>,
    /// The number the next `bb<n>` to try has.
    next: usize,
}

/// Wraps module so we can keep track of changes.
pub struct Editor<'m> {
    module: &'m mut Module,
    log: &'m mut MutationLog,
    /// Kept current by every edit below; `uses` is what makes `replace_all_uses` proportional to
    /// the number of uses.
    uses: &'m mut UseIndex,
    /// What making an op of a name needs, found once per name: its interned spelling, its dialect
    /// and the flags the dialect gives it. A pass makes the same few kinds of op over and over.
    /// See [`Self::set_loc`].
    loc: crate::parser::ir::loc::LocId,
    made: ahash::AHashMap<
        String,
        (
            dark_lang_common::value_store::StringLiteralId,
            crate::parser::ir::dialect::reg::DialectId,
            OpFlags,
        ),
    >,
    /// Per region, found when a label is first asked of it. Every block that joins a region after that does so through this editor.
    labels: ahash::AHashMap<RegionId, Labels>,
}

impl<'m> Editor<'m> {
    /// `uses` must describe `module` (`UseIndex::build`) when the editor is made.
    pub(crate) fn new(
        module: &'m mut Module,
        log: &'m mut MutationLog,
        uses: &'m mut UseIndex,
    ) -> Self {
        Editor {
            module,
            log,
            uses,
            made: Default::default(),
            labels: Default::default(),
            loc: crate::parser::ir::loc::LocId::INVALID,
        }
    }

    /// The location given to every op and value made from now on: the rewrite of an op makes ops
    /// that are, to the user, that op, and a message about them points where it did.
    pub fn set_loc(&mut self, loc: crate::parser::ir::loc::LocId) {
        self.loc = loc;
    }

    pub fn uses(&self) -> &UseIndex {
        self.uses
    }

    /// The module, the use index and the log, for an edit that makes ops by hand (a pass that
    /// copies a function). The edit must keep the index current and push the event it caused.
    pub(crate) fn parts(&mut self) -> (&mut Module, &mut UseIndex, &mut MutationLog) {
        (self.module, self.uses, self.log)
    }

    /// Removes attribute `key` of `op`, keeping the others. Logs `EFFECTS`, as [`Self::set_attr`] does.
    pub fn remove_attr(&mut self, ctx: &crate::parser::ir::context::Context, op: OpId, key: &str) {
        use crate::parser::ir::attr::AttrValue;
        let key = self.module.attr_key(key);
        let Some(AttrValue::Dict(items, _)) = ctx.get_attr(self.module.op(op).attrs) else {
            return;
        };
        if !items.iter().any(|(k, _)| *k == key) {
            return;
        }
        let items: Vec<_> = items.iter().filter(|(k, _)| *k != key).cloned().collect();
        self.module.op_mut(op).attrs =
            ctx.intern_attr(AttrValue::Dict(items, TokenSpanIndex::INVALID));
        let scope = self.enclosing_op(op);
        self.log.push(MutationEvent {
            changes: ChangeSet::EFFECTS,
            op: scope,
        });
    }

    pub fn module(&self) -> &Module {
        self.module
    }

    /// Erases `op` and everything nested in it, and logs one event saying what that could have
    /// changed. Its results must have no uses left (checked in debug builds): replace them first.
    /// The op may use its own results, which a `Graph` region allows; a *group* of ops that use
    /// each other (a dead cycle) has to be unlinked from the outside first, since one is always
    /// used by another.
    pub fn erase_op(&mut self, op: OpId) {
        debug_assert!(
            self.module.op(op).results.iter().all(|(r, _)| self
                .uses
                .uses_of(*r)
                .iter()
                .all(|u| u.op == op)),
            "erase_op: a result of the op is still used"
        );
        let (changes, scope) = self.erase_footprint(op);
        self.uses.remove_tree(self.module, op);
        self.module.remove_op(op);
        self.log.push(MutationEvent { changes, op: scope });
    }

    pub fn insert_before(&mut self, anchor: OpId, op: OpId) {
        let (changes, scope) = (ChangeSet::STRUCTURE, self.enclosing_op(anchor));
        self.module.insert_op_before(anchor, op);
        self.uses.add_tree(self.module, op);
        self.log.push(MutationEvent { changes, op: scope });
    }

    /// How many events the log holds: a pass that edits has grown it.
    pub fn log_len(&self) -> usize {
        self.log.len()
    }

    /// Makes a new op before `anchor` and returns it: named `name` (its dialect and flags found
    /// from the name), reading `operands`, with one result of each of `result_types` (named
    /// `r<n>` so the text prints and reads back), and the attributes `attrs`.
    ///
    /// Logs `STRUCTURE | SSA`, plus `EFFECTS` if the op has side effects.
    pub fn create_op_before(
        &mut self,
        ctx: &crate::parser::ir::context::Context,
        anchor: OpId,
        name: &str,
        operands: &[ValueId],
        result_types: &[crate::parser::ir::ids::TypeId],
        attrs: &[(&str, AttrId)],
    ) -> OpId {
        self.create_op_at(
            ctx,
            Place::Before(anchor),
            name,
            operands,
            result_types,
            attrs,
            &[],
        )
    }

    /// [`Self::create_op_before`] at any [`Place`], for an op that ends in branches: `successors`
    /// are the blocks it can go to, each with the values passed as that block's arguments.
    #[allow(clippy::too_many_arguments)]
    pub fn create_op_at(
        &mut self,
        ctx: &crate::parser::ir::context::Context,
        place: Place,
        name: &str,
        operands: &[ValueId],
        result_types: &[crate::parser::ir::ids::TypeId],
        attrs: &[(&str, AttrId)],
        successors: &[(BlockId, &[ValueId])],
    ) -> OpId {
        use crate::parser::ir::{
            attr::AttrValue,
            op::{Op, Successor, Use},
            value::Value,
        };
        let (spelling, dialect_id, flags) = self.op_kind(ctx, name);
        let mut op = Op::new(spelling);
        op.op_id = crate::parser::ir::dialect::op_id::DialectOpId::from_name(name);
        op.loc = self.loc;
        op.dialect = dialect_id;
        op.flags |= flags;
        op.operands = operands
            .iter()
            .map(|&value| Use {
                value,
                span: TokenSpanIndex::INVALID,
            })
            .collect();
        op.successors = successors
            .iter()
            .map(|&(block, args)| Successor {
                block,
                args: args
                    .iter()
                    .map(|&value| Use {
                        value,
                        span: TokenSpanIndex::INVALID,
                    })
                    .collect(),
                span: TokenSpanIndex::INVALID,
            })
            .collect();
        if !attrs.is_empty() {
            let items = attrs
                .iter()
                .map(|&(key, value)| (self.module.attr_key(key), value))
                .collect();
            op.attrs = ctx.intern_attr(AttrValue::Dict(items, TokenSpanIndex::INVALID));
        }
        // an op a pass makes stands where the op it is made next to was written (the call of `malloc` a `memref.alloc` becomes is at the
        // `memref.alloc`): that is the place a debugger or an error report points at
        let near = match place {
            Place::Before(anchor) => Some(anchor),
            Place::End(block) => {
                let tail = self.module.block(block).tail;
                tail.is_valid().then_some(tail)
            }
        };
        if let Some(near) = near {
            op.name_span = self.module.op(near).name_span;
        }
        let effects = op.flags.has_side_effects();
        let id = self.module.add_op(op);
        for &ty in result_types {
            let value = self.module.add_value(Value {
                ty,
                ty_span: TokenSpanIndex::INVALID,
                def: ValueDef::OpResult { op: id },
                name: IdentifierId::INVALID,
                name_span: TokenSpanIndex::INVALID,
                loc: self.loc,
            });
            // `r<n>` without going through `format!`
            let mut digits = [0u8; 12];
            let mut at = digits.len();
            let mut n = dark_lang_adt::arena::ArenaKey::index(value);
            loop {
                at -= 1;
                digits[at] = b'0' + (n % 10) as u8;
                n /= 10;
                if n == 0 {
                    break;
                }
            }
            at -= 1;
            digits[at] = b'r';
            let named = self
                .module
                .intern_ident(std::str::from_utf8(&digits[at..]).unwrap_or("r"));
            self.module.value_mut(value).name = named;
            self.module
                .op_mut(id)
                .results
                .push((value, TokenSpanIndex::INVALID));
        }
        let scope = match place {
            Place::Before(anchor) => {
                let scope = self.enclosing_op(anchor);
                self.module.insert_op_before(anchor, id);
                scope
            }
            Place::End(block) => {
                self.module.append_op(block, id);
                self.block_scope(block)
            }
        };
        self.uses.add_op(self.module, id);
        let mut changes = ChangeSet::STRUCTURE | ChangeSet::SSA;
        if effects {
            changes |= ChangeSet::EFFECTS;
        }
        if flags.intersects(OpFlags::TERMINATOR | OpFlags::BRANCH) {
            changes |= ChangeSet::CFG;
        }
        self.log.push(MutationEvent { changes, op: scope });
        id
    }

    /// What making an op called `name` needs: its interned spelling, its dialect and the flags the
    /// dialect gives it. Found once per name.
    fn op_kind(
        &mut self,
        ctx: &crate::parser::ir::context::Context,
        name: &str,
    ) -> (
        dark_lang_common::value_store::StringLiteralId,
        crate::parser::ir::dialect::reg::DialectId,
        OpFlags,
    ) {
        use crate::parser::ir::dialect::dialect::ParseContext;
        if let Some(&known) = self.made.get(name) {
            return known;
        }
        let spelling = self.module.intern_string(name);
        // the module's own registry, then the context's (a dialect registered after the module was
        // made lives only there)
        let mut dialect_id = self.module.loc_reg.lookup(name, ParseContext::OpBody);
        if !dialect_id.is_valid() {
            dialect_id = ctx.registry.read().lookup(name, ParseContext::OpBody);
        }
        let flags = self
            .module
            .resolve_dialect(ctx, dialect_id)
            .map_or(OpFlags::empty(), |dialect| dialect.op_flags(name));
        self.made
            .insert(name.to_owned(), (spelling, dialect_id, flags));
        (spelling, dialect_id, flags)
    }

    /// Makes `op` an op called `name` (of another dialect, say), keeping its operands, results,
    /// attributes and regions: the caller sets the operands and attributes the new op expects. The
    /// flags are those the new name has. Logs `STRUCTURE | SSA | EFFECTS`.
    pub fn rename_op(&mut self, ctx: &crate::parser::ir::context::Context, op: OpId, name: &str) {
        let (spelling, dialect_id, flags) = self.op_kind(ctx, name);
        let op_id = self.module.loc_reg.lookup_op_id(dialect_id, name);
        let data = self.module.op_mut(op);
        data.name = spelling;
        data.op_id = op_id;
        data.dialect = dialect_id;
        data.flags = flags;
        let scope = self.enclosing_op(op);
        self.log.push(MutationEvent {
            changes: ChangeSet::STRUCTURE | ChangeSet::SSA | ChangeSet::EFFECTS,
            op: scope,
        });
    }

    /// Gives `op` a new region of `kind` with one block that takes an argument of each of `arg_types`; the caller fills
    /// the block and ends it. Logs `STRUCTURE | CFG | SSA`.
    pub fn create_region(
        &mut self,
        op: OpId,
        kind: crate::parser::ir::op::RegionKind,
        arg_types: &[crate::parser::ir::ids::TypeId],
    ) -> (RegionId, BlockId) {
        let region = self.module.add_region(crate::parser::ir::op::Region {
            blocks: Default::default(),
            kind,
            parent: op,
            params: Vec::new(),
            ret_span: TokenSpanIndex::INVALID,
        });
        self.module.op_mut(op).regions.push(region);
        let block = self.create_block(region, None, arg_types);
        (region, block)
    }

    /// Moves region `index` of `from` to `to`, as its last region: the blocks and ops stay as they are, the region has
    /// a new owner. Logs `STRUCTURE`.
    pub fn adopt_region(&mut self, to: OpId, from: OpId, index: usize) -> Option<RegionId> {
        let region = *self.module.op(from).regions.get(index)?;
        self.module.op_mut(from).regions.remove(index);
        self.module.op_mut(to).regions.push(region);
        self.module.region_mut(region).parent = to;
        let scope = self.enclosing_op(to);
        self.log.push(MutationEvent {
            changes: ChangeSet::STRUCTURE,
            op: scope,
        });
        Some(region)
    }

    /// Makes the operands of `op` exactly `values` (their number may change). Logs `SSA`.
    pub fn set_operands(&mut self, op: OpId, values: &[ValueId]) {
        use crate::parser::ir::op::Use;
        self.uses.remove_op(self.module, op);
        // other operands, other places
        self.module.op_mut(op).operand_locs.clear();
        self.module.op_mut(op).operands = values
            .iter()
            .map(|&value| Use {
                value,
                span: TokenSpanIndex::INVALID,
            })
            .collect();
        self.uses.add_op(self.module, op);
        let scope = self.enclosing_op(op);
        self.log.push(MutationEvent {
            changes: ChangeSet::SSA,
            op: scope,
        });
    }

    /// Moves `op` (already in the module) to just before `anchor`: hoisting. Its uses do not
    /// change, so the use index is untouched. Logs `STRUCTURE` (and `CFG` for a terminator).
    pub fn move_before(&mut self, op: OpId, anchor: OpId) {
        let mut changes = ChangeSet::STRUCTURE;
        if self
            .module
            .op(op)
            .flags
            .intersects(OpFlags::TERMINATOR | OpFlags::BRANCH)
        {
            changes |= ChangeSet::CFG;
        }
        let scope = self.enclosing_op(anchor);
        self.module.unlink_op(op);
        self.module.insert_op_before(anchor, op);
        self.log.push(MutationEvent { changes, op: scope });
    }

    /// Gives `op` the location of `from` (the front end's place, and the capture table the op is tagged with).
    pub fn copy_loc(&mut self, op: OpId, from: OpId) {
        let loc = self.module.op(from).loc;
        self.module.op_mut(op).loc = loc;
    }

    /// Makes `op` stand where `from` was written (what a debugger or an error report points at).
    pub fn copy_name_span(&mut self, op: OpId, from: OpId) {
        let span = self.module.op(from).name_span;
        self.module.op_mut(op).name_span = span;
    }

    /// Sets attribute `key` of `op` to `value`, keeping the others. Logs `EFFECTS`: an attribute
    /// can decide what an op does.
    pub fn set_attr(
        &mut self,
        ctx: &crate::parser::ir::context::Context,
        op: OpId,
        key: &str,
        value: AttrId,
    ) {
        use crate::parser::ir::attr::AttrValue;
        let key = self.module.attr_key(key);
        let mut items = match ctx.get_attr(self.module.op(op).attrs) {
            Some(AttrValue::Dict(items, _)) => items.clone(),
            _ => Vec::new(),
        };
        match items.iter_mut().find(|(k, _)| *k == key) {
            Some(entry) => entry.1 = value,
            None => items.push((key, value)),
        }
        self.module.op_mut(op).attrs =
            ctx.intern_attr(AttrValue::Dict(items, TokenSpanIndex::INVALID));
        let scope = self.enclosing_op(op);
        self.log.push(MutationEvent {
            changes: ChangeSet::EFFECTS,
            op: scope,
        });
    }

    /// Gives `to` the name, and the source position, of `from`: a value that stands for another one (a parameter that was
    /// passed on as it was) reads the same in the output.
    pub fn copy_name(&mut self, from: ValueId, to: ValueId) {
        let (name, name_span, loc) = {
            let v = self.module.value(from);
            (v.name, v.name_span, v.loc)
        };
        let target = self.module.value_mut(to);
        target.name = name;
        target.name_span = name_span;
        target.loc = loc;
    }

    /// Replaces the parameters a function's body names (`func.func @f(%a: T, …)`): they are the entry block's arguments, in
    /// order, so a caller that changed those changes this to match. Logs `STRUCTURE`.
    pub fn set_region_params(
        &mut self,
        region: RegionId,
        params: Vec<crate::parser::ir::op::Param>,
    ) {
        self.module.region_mut(region).params = params;
        let owner = self.module.region(region).parent;
        self.log.push(MutationEvent {
            changes: ChangeSet::STRUCTURE,
            op: owner,
        });
    }

    /// Sets the symbol name (`op.sym_name`, the `sym_name` string attribute, and `module.symbols`)
    /// on a symbol-defining op such as `func.func`.
    pub fn set_sym_name(
        &mut self,
        ctx: &crate::parser::ir::context::Context,
        op: OpId,
        name: &str,
    ) -> IdentifierId {
        let old = self.module.op(op).sym_name;
        let table = self.module.enclosing_table(self.module.op(op).parent);
        if old.is_valid() {
            self.module.symbols.forget(op, table, old);
        }
        let ident = self.module.intern_ident(name);
        self.module.op_mut(op).sym_name = ident;
        if let Some(tbl) = table {
            self.module.symbols.define(
                tbl,
                ident,
                op,
                dark_lang_common::lexer::token_buffer::TokenIndex::INVALID,
            );
        }
        let s = self.module.intern_string(name);
        let attr = ctx.intern_attr(crate::parser::ir::attr::AttrValue::Str(
            s,
            TokenSpanIndex::INVALID,
        ));
        self.set_attr(ctx, op, "sym_name", attr);
        let scope = self.enclosing_op(op);
        self.log.push(MutationEvent {
            changes: ChangeSet::SYMBOLS,
            op: scope,
        });
        ident
    }

    /// Gives every value, block argument and function parameter the type `f` makes of its own:
    /// the types of a whole module changed at once (a type conversion). The types in attributes
    /// are the caller's to change (`set_attr`). Logs `TYPES`.
    pub fn retype_values(
        &mut self,
        f: &mut dyn FnMut(crate::parser::ir::ids::TypeId) -> crate::parser::ir::ids::TypeId,
    ) {
        for (_, value) in self.module.values.iter_mut() {
            value.ty = f(value.ty);
        }
        let regions: Vec<RegionId> = self.module.regions.keys().collect();
        for region in regions {
            for param in self.module.region_mut(region).params.iter_mut() {
                param.ty = f(param.ty);
            }
        }
        let root = self.module.root;
        self.log.push(MutationEvent {
            changes: ChangeSet::TYPES,
            op: root,
        });
    }

    pub fn insert_after(&mut self, anchor: OpId, op: OpId) {
        let (changes, scope) = (ChangeSet::STRUCTURE, self.enclosing_op(anchor));
        self.module.insert_op_after(anchor, op);
        self.uses.add_tree(self.module, op);
        self.log.push(MutationEvent { changes, op: scope });
    }

    fn erase_footprint(&self, op: OpId) -> (ChangeSet, OpId) {
        let o = self.module.op(op);
        let mut changes = ChangeSet::STRUCTURE | ChangeSet::SSA;
        if o.flags.intersects(OpFlags::TERMINATOR | OpFlags::BRANCH) {
            changes |= ChangeSet::CFG;
        }
        if o.flags.intersects(OpFlags::SYMBOL | OpFlags::SYMBOL_TABLE) || o.sym_name.is_valid() {
            changes |= ChangeSet::SYMBOLS;
        }
        if o.flags.has_side_effects() {
            changes |= ChangeSet::EFFECTS;
        }
        (changes, self.enclosing_op(op))
    }

    /// The op whose region holds `op`; the module op for a top-level op or a detached one.
    fn enclosing_op(&self, op: OpId) -> OpId {
        let block = self.module.op(op).parent;
        if !block.is_valid() {
            return self.module.root;
        }
        let region = self.module.block(block).parent;
        self.module.region(region).parent
    }

    /// Makes every use of `from` use `to` instead, and returns the ops that changed (each once,
    /// in the order of their first use) so a driver can queue them. Operands and the arguments
    /// passed to successor blocks both count.
    ///
    /// Costs the number of uses of `from`, whatever the size of the region: the index names every
    /// user. Logs one `SSA` event on the op that owns the defining region (nothing if there was
    /// no use).
    ///
    /// The caller guarantees `to` is visible (dominates) at every use and has the same type; the
    /// type is checked in debug builds.
    pub fn replace_all_uses(&mut self, from: ValueId, to: ValueId) -> Vec<OpId> {
        if from == to {
            return vec![];
        }
        debug_assert_eq!(
            self.module.value(from).ty,
            self.module.value(to).ty,
            "replace_all_uses: the replacement has a different type"
        );

        let sites = self.uses.take_uses(from);
        if sites.is_empty() {
            return vec![];
        }
        let mut users: Vec<OpId> = Vec::with_capacity(sites.len());
        for site in &sites {
            let o = self.module.op_mut(site.op);
            let slot = match site.slot {
                UseSlot::Operand(i) => &mut o.operands[i as usize],
                UseSlot::Successor { succ, arg } => {
                    &mut o.successors[succ as usize].args[arg as usize]
                }
            };
            debug_assert_eq!(slot.value, from, "use index out of date");
            slot.value = to;
            if !users.contains(&site.op) {
                users.push(site.op);
            }
        }
        self.uses.extend(to, &sites);

        let scope = self.use_scope(from);
        self.log.push(MutationEvent {
            changes: ChangeSet::SSA,
            op: scope,
        });
        users
    }

    /// The op whose subtree holds every use of `v`: the owner of the region that defines it. A
    /// value with no known region (a function parameter, a placeholder) is scoped to the module.
    fn use_scope(&self, v: ValueId) -> OpId {
        let block = match self.module.value(v).def {
            ValueDef::OpResult { op } => self.module.op(op).parent,
            ValueDef::BlockArg { block, .. } => block,
            ValueDef::FuncParam { .. } | ValueDef::Undefined => return self.module.root,
        };
        if !block.is_valid() {
            return self.module.root;
        }
        self.module.region(self.module.block(block).parent).parent
    }

    pub fn note(&mut self, changes: ChangeSet, op: OpId) {
        self.log.push(MutationEvent { changes, op });
    }

    /// Makes operand `index` of `op` read `value`. `index` counts the ordinary operands only;
    /// the arguments passed to successor blocks are changed by `replace_all_uses`.
    pub fn set_operand(&mut self, op: OpId, index: usize, value: ValueId) {
        let old = self.module.op(op).operands[index].value;
        if old == value {
            return;
        }
        debug_assert_eq!(
            self.module.value(old).ty,
            self.module.value(value).ty,
            "set_operand: the replacement has a different type"
        );
        let scope = self.enclosing_op(op);
        self.module.op_mut(op).operands[index].value = value;
        self.uses.retarget(
            UseSite {
                op,
                slot: UseSlot::Operand(index as u32),
            },
            old,
            value,
        );
        self.log.push(MutationEvent {
            changes: ChangeSet::SSA,
            op: scope,
        });
    }

    /// Replaces successor argument `(succ, arg)` of terminator `op` with `value`, keeping the use index valid.
    pub fn set_successor_arg(&mut self, op: OpId, succ: usize, arg: usize, value: ValueId) {
        let old = self.module.op(op).successors[succ].args[arg].value;
        if old == value {
            return;
        }
        let scope = self.enclosing_op(op);
        self.module.op_mut(op).successors[succ].args[arg].value = value;
        self.uses.retarget(
            UseSite {
                op,
                slot: UseSlot::Successor {
                    succ: succ as u32,
                    arg: arg as u32,
                },
            },
            old,
            value,
        );
        self.log.push(MutationEvent {
            changes: ChangeSet::SSA,
            op: scope,
        });
    }

    /// Removes all block arguments from `block` (caller must have replaced their uses first).
    pub fn clear_block_args(&mut self, block: BlockId) {
        let region = self.module.block(block).parent;
        let scope = self.module.region(region).parent;
        self.module.block_mut(block).args.clear();
        self.log.push(MutationEvent {
            changes: ChangeSet::STRUCTURE | ChangeSet::SSA,
            op: scope,
        });
    }

    /// Moves `block` to index 0 of `region` so it becomes the region's entry block, and ensures
    /// no non-entry block in `region` retains the entry label `bb0`.
    pub fn move_block_to_front(&mut self, region: RegionId, block: BlockId) {
        let scope = self.module.region(region).parent;
        let blocks = &mut self.module.region_mut(region).blocks;
        if let Some(pos) = blocks.iter().position(|&b| b == block) {
            blocks.remove(pos);
            blocks.insert(0, block);
        }
        let non_entry: Vec<BlockId> = self.module.region(region).blocks[1..].to_vec();
        for b in non_entry {
            let lbl = self.module.block(b).label;
            let is_bb0 = !lbl.is_valid() || self.module.get_ident(lbl) == "bb0";
            if is_bb0 {
                let mut n = self.module.region(region).blocks.len();
                let fresh = loop {
                    let candidate = format!("coro_b{n}");
                    let id = self.module.intern_ident(&candidate);
                    let used = self
                        .module
                        .region(region)
                        .blocks
                        .iter()
                        .any(|&other| self.module.block(other).label == id);
                    if !used {
                        break id;
                    }
                    n += 1;
                };
                self.module.block_mut(b).label = fresh;
            }
        }
        self.log.push(MutationEvent {
            changes: ChangeSet::STRUCTURE | ChangeSet::CFG,
            op: scope,
        });
    }

    /// Splits the block holding `at` in two. Only for `SsaCfg` and `Callable` regions: a `Graph`
    /// region has no order to cut and no terminator to end the old block with, and an `Asm` body
    /// is one linear block whose labels are ops (both are rejected in debug builds).
    ///
    /// `at` and every op after it move to a new block, `at` and every op after it move to a new block,
    /// placed right after the old one in its region. Returns the new block.
    ///
    /// The old block is left **without a terminator**: the caller ends it (usually with a branch
    /// to the new block, passing whatever the tail needs as block arguments). The new block has
    /// no arguments. Values defined before the split and used after it need nothing: the old
    /// block dominates the new one once it branches there.
    ///
    /// Costs the number of ops moved (each gets a new parent). Operands do not change, so the use
    /// index stays valid. If predecessor lists are kept, the successors of the moved terminator
    /// now list the new block instead of the old one. Logs one `STRUCTURE | CFG` event.
    pub fn split_block(&mut self, at: OpId) -> BlockId {
        let block = self.module.op(at).parent;
        debug_assert!(block.is_valid(), "split_block: the op is not in a block");
        let region = self.module.block(block).parent;
        debug_assert!(
            matches!(
                self.module.region(region).kind,
                RegionKind::SsaCfg | RegionKind::Callable
            ),
            "split_block: only SSA CFG and callable regions can be split"
        );

        let label = self.fresh_label(region);
        let new = self.module.add_block(Block {
            label,
            label_span: TokenSpanIndex::INVALID,
            args: Default::default(),
            head: OpId::INVALID,
            tail: OpId::INVALID,
            preds: vec![],
            attrs: AttrId::INVALID,
            parent: region,
        });
        let blocks = &mut self.module.region_mut(region).blocks;
        let position = blocks
            .iter()
            .position(|&b| b == block)
            .expect("a block is in its region");
        blocks.insert(position + 1, new);

        // cut the op list before `at`: [head .. prev] stays, [at .. tail] moves
        let (prev, old_tail) = (self.module.op(at).prev, self.module.block(block).tail);
        if prev.is_valid() {
            self.module.op_mut(prev).next = OpId::INVALID;
            self.module.block_mut(block).tail = prev;
        } else {
            let old = self.module.block_mut(block);
            old.head = OpId::INVALID;
            old.tail = OpId::INVALID;
        }
        self.module.op_mut(at).prev = OpId::INVALID;
        let moved = self.module.block_mut(new);
        moved.head = at;
        moved.tail = old_tail;

        let mut cursor = at;
        while cursor.is_valid() {
            self.module.op_mut(cursor).parent = new;
            cursor = self.module.op(cursor).next;
        }

        // the moved terminator's successors are now reached from the new block
        let successors: Vec<BlockId> = self
            .module
            .op(old_tail)
            .successors
            .iter()
            .map(|s| s.block)
            .collect();
        for succ in successors {
            for pred in self
                .module
                .block_mut(succ)
                .preds
                .iter_mut()
                .filter(|p| **p == block)
            {
                *pred = new;
            }
        }

        let scope = self.module.region(region).parent;
        self.log.push(MutationEvent {
            changes: ChangeSet::STRUCTURE | ChangeSet::CFG,
            op: scope,
        });
        new
    }

    /// The op whose region holds `block`.
    fn block_scope(&self, block: BlockId) -> OpId {
        self.module.region(self.module.block(block).parent).parent
    }

    /// A value named `<prefix><index>`, defined as argument `index` of `block`.
    fn new_block_arg(&mut self, block: BlockId, ty: crate::parser::ir::ids::TypeId) -> ValueId {
        use crate::parser::ir::value::Value;
        let index = self.module.block(block).args.len() as u32;
        let value = self.module.add_value(Value {
            ty,
            ty_span: TokenSpanIndex::INVALID,
            def: ValueDef::BlockArg { block, index },
            name: IdentifierId::INVALID,
            name_span: TokenSpanIndex::INVALID,
            loc: self.loc,
        });
        let name = self.module.intern_ident(&format!(
            "a{}",
            dark_lang_adt::arena::ArenaKey::index(value)
        ));
        self.module.value_mut(value).name = name;
        self.module.block_mut(block).args.push(value);
        value
    }

    /// Makes an empty block in `region` with one argument of each of `arg_types`, placed after
    /// `after` (first in the region when `None`). The caller fills it and ends it with a terminator.
    /// Logs `STRUCTURE | CFG | SSA`.
    pub fn create_block(
        &mut self,
        region: RegionId,
        after: Option<BlockId>,
        arg_types: &[crate::parser::ir::ids::TypeId],
    ) -> BlockId {
        let label = self.fresh_label(region);
        let block = self.module.add_block(Block {
            label,
            label_span: TokenSpanIndex::INVALID,
            args: Default::default(),
            head: OpId::INVALID,
            tail: OpId::INVALID,
            preds: vec![],
            attrs: AttrId::INVALID,
            parent: region,
        });
        let blocks = &mut self.module.region_mut(region).blocks;
        let at = after
            .and_then(|a| blocks.iter().position(|&b| b == a))
            .map_or(0, |p| p + 1);
        blocks.insert(at, block);
        for &ty in arg_types {
            self.new_block_arg(block, ty);
        }
        let scope = self.module.region(region).parent;
        self.log.push(MutationEvent {
            changes: ChangeSet::STRUCTURE | ChangeSet::CFG | ChangeSet::SSA,
            op: scope,
        });
        block
    }

    /// Adds an argument of type `ty` to `block` and returns it. Branches to the block must pass a
    /// value for it; the caller adds those.
    pub fn add_block_arg(&mut self, block: BlockId, ty: crate::parser::ir::ids::TypeId) -> ValueId {
        let value = self.new_block_arg(block, ty);
        let scope = self.block_scope(block);
        self.log.push(MutationEvent {
            changes: ChangeSet::SSA,
            op: scope,
        });
        value
    }

    /// Moves every block of `from` into the region that holds `after`, right after it, in order.
    /// `from` stays, empty (erased with the op that owns it). Ops and values do not change, so
    /// the use index stays valid. Returns the first block moved. Logs `STRUCTURE | CFG`.
    pub fn inline_region_after(&mut self, from: RegionId, after: BlockId) -> Option<BlockId> {
        let to = self.module.block(after).parent;
        // (before the blocks move in: theirs are what may clash with these)
        self.labels(to);
        let moved = std::mem::take(&mut self.module.region_mut(from).blocks);
        for &block in &moved {
            self.module.block_mut(block).parent = to;
        }
        let blocks = &mut self.module.region_mut(to).blocks;
        let at = blocks
            .iter()
            .position(|&b| b == after)
            .expect("a block is in its region")
            + 1;
        blocks.insert_many(at, moved.iter().copied());
        // two regions may both have a `bb1`: the text must stay unambiguous
        for &block in &moved {
            let label = self.module.block(block).label;
            if label.is_valid() && !self.labels(to).used.insert(label) {
                let fresh = self.fresh_label(to);
                self.module.block_mut(block).label = fresh;
            }
        }
        let scope = self.module.region(to).parent;
        self.log.push(MutationEvent {
            changes: ChangeSet::STRUCTURE | ChangeSet::CFG,
            op: scope,
        });
        moved.first().copied()
    }

    /// Makes `op` read `value` as one more ordinary operand, after the ones it has. The op must take it: a call whose
    /// callee has gained a parameter. Logs `SSA`.
    pub fn append_operand(&mut self, op: OpId, value: ValueId) {
        use crate::parser::ir::op::Use;
        let index = self.module.op(op).operands.len();
        self.module.op_mut(op).operands.push(Use {
            value,
            span: TokenSpanIndex::INVALID,
        });
        self.uses.extend(
            value,
            &[UseSite {
                op,
                slot: UseSlot::Operand(index as u32),
            }],
        );
        let scope = self.enclosing_op(op);
        self.log.push(MutationEvent {
            changes: ChangeSet::SSA,
            op: scope,
        });
    }

    /// Passes `value` to successor `succ` of the branch `op`, as one more argument: the block must
    /// have taken one more argument (`add_block_arg`) for the branch to stay valid. Logs
    /// `SSA | CFG`.
    pub fn append_successor_arg(&mut self, op: OpId, succ: usize, value: ValueId) {
        use crate::parser::ir::op::Use;
        let arg = self.module.op(op).successors[succ].args.len();
        self.module.op_mut(op).successors[succ].args.push(Use {
            value,
            span: TokenSpanIndex::INVALID,
        });
        self.uses.extend(
            value,
            &[UseSite {
                op,
                slot: UseSlot::Successor {
                    succ: succ as u32,
                    arg: arg as u32,
                },
            }],
        );
        let scope = self.enclosing_op(op);
        self.log.push(MutationEvent {
            changes: ChangeSet::SSA | ChangeSet::CFG,
            op: scope,
        });
    }

    /// Removes argument `index` of `block`, which nothing but `branches` uses (each a branch and
    /// the successor of it that goes to `block`: what it passes for the argument is removed too).
    /// The arguments after it move down one. Logs `SSA | CFG`.
    pub fn remove_block_arg(&mut self, block: BlockId, index: usize, branches: &[(OpId, usize)]) {
        for &(op, succ) in branches {
            self.uses.remove_op(self.module, op);
            self.module.op_mut(op).successors[succ].args.remove(index);
            self.uses.add_op(self.module, op);
        }
        let removed = self.module.block_mut(block).args.remove(index);
        debug_assert!(
            !self.uses.has_uses(removed),
            "remove_block_arg: the argument is still used"
        );
        let later: Vec<ValueId> = self.module.block(block).args[index..].to_vec();
        for (k, value) in later.into_iter().enumerate() {
            self.module.value_mut(value).def = ValueDef::BlockArg {
                block,
                index: (index + k) as u32,
            };
        }
        let scope = self.block_scope(block);
        self.log.push(MutationEvent {
            changes: ChangeSet::SSA | ChangeSet::CFG,
            op: scope,
        });
    }

    /// Makes successor `succ` of the branch `op` go to `block`, passing `args`. Logs `SSA | CFG`.
    pub fn retarget_successor(&mut self, op: OpId, succ: usize, block: BlockId, args: &[ValueId]) {
        use crate::parser::ir::op::Use;
        self.uses.remove_op(self.module, op);
        {
            let s = &mut self.module.op_mut(op).successors[succ];
            s.block = block;
            s.args = args
                .iter()
                .map(|&value| Use {
                    value,
                    span: TokenSpanIndex::INVALID,
                })
                .collect();
        }
        self.uses.add_op(self.module, op);
        let scope = self.enclosing_op(op);
        self.log.push(MutationEvent {
            changes: ChangeSet::SSA | ChangeSet::CFG,
            op: scope,
        });
    }

    /// Erases `blocks`, which hold no op any more and which no branch names, and forgets their arguments (nothing may use them).
    /// Logs `STRUCTURE | CFG | SSA`. All that go are handed in together: a region's list is gone through once for them.
    pub fn erase_blocks(&mut self, blocks: &[BlockId]) {
        for &block in blocks {
            debug_assert!(
                !self.module.block(block).head.is_valid(),
                "erase_blocks: a block still holds ops"
            );
            debug_assert!(
                self.module
                    .block(block)
                    .args
                    .iter()
                    .all(|a| !self.uses.has_uses(*a)),
                "erase_blocks: an argument is still used"
            );
            let scope = self.block_scope(block);
            self.log.push(MutationEvent {
                changes: ChangeSet::STRUCTURE | ChangeSet::CFG | ChangeSet::SSA,
                op: scope,
            });
        }
        self.module.remove_blocks(blocks);
    }

    /// The labels of `region`.
    fn labels(&mut self, region: RegionId) -> &mut Labels {
        let module = &*self.module;
        self.labels.entry(region).or_insert_with(|| {
            let blocks = &module.region(region).blocks;
            Labels {
                used: blocks.iter().map(|&b| module.block(b).label).collect(),
                next: blocks.len(),
            }
        })
    }

    /// A block label not used in `region` (`bb<n>`), taken for the block that is to have it.
    fn fresh_label(&mut self, region: RegionId) -> IdentifierId {
        self.labels(region);
        let labels = self.labels.get_mut(&region).expect("just made");
        loop {
            let label = self.module.intern_ident(&format!("bb{}", labels.next));
            labels.next += 1;
            if labels.used.insert(label) {
                return label;
            }
        }
    }

    /// Erases `region` with every block and op in it, and logs one event on the op that owned it.
    ///
    /// What the event says is the union of what erasing each op inside would have said (a
    /// terminator inside adds `CFG`, a symbol adds `SYMBOLS`, and so on), plus `STRUCTURE | SSA`.
    /// Values defined inside can only be used inside, so the index just forgets every op's uses;
    /// the caller must not leave a use of them outside (checked in debug builds).
    pub fn erase_region(&mut self, region: RegionId) {
        let scope = self.module.region(region).parent;
        let mut changes = ChangeSet::STRUCTURE | ChangeSet::SSA;
        let mut inside: Vec<OpId> = Vec::new();
        let mut pending = vec![region];
        while let Some(r) = pending.pop() {
            for &block in &self.module.region(r).blocks {
                for op in self.module.block_ops(block) {
                    changes |= self.erase_footprint(op).0;
                    inside.push(op);
                    pending.extend_from_slice(&self.module.op(op).regions);
                }
            }
        }
        for &op in &inside {
            debug_assert!(
                self.module
                    .op(op)
                    .results
                    .iter()
                    .all(|(r, _)| { self.uses.uses_of(*r).iter().all(|u| inside.contains(&u.op)) }),
                "erase_region: a value defined inside is used outside"
            );
            self.uses.remove_op(self.module, op);
        }
        self.module.remove_region(region);
        self.log.push(MutationEvent { changes, op: scope });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::builder::prelude::*;

    /// Each editor call that puts a block into a region gives it a label no other block there has, whether the label is one it made or
    /// one that came with a block moved in.
    #[test]
    fn a_region_never_has_a_block_label_twice() {
        let mut b = Builder::new();
        b.func("f").define(|b, _| b.ret(&[]));
        b.func("g").define(|b, _| b.ret(&[]));
        let mut built = b.finish().expect("builds");
        let bodies: Vec<RegionId> = built
            .module
            .block_ops(built.module.module_block())
            .map(|f| built.module.op(f).regions[0])
            .collect();
        let (f, g) = (bodies[0], bodies[1]);
        let mut log = MutationLog::default();
        let mut uses = UseIndex::build(&built.module, built.module.root);
        let mut ed = Editor::new(&mut built.module, &mut log, &mut uses);
        // `g` ends up with higher numbers than `f` has come to
        for _ in 0..5 {
            ed.create_block(g, None, &[]);
        }
        let entry = ed.module().region(f).blocks[0];
        ed.create_block(f, Some(entry), &[]);
        ed.inline_region_after(g, entry);
        for _ in 0..8 {
            ed.create_block(f, Some(entry), &[]);
        }
        let labels: Vec<IdentifierId> = ed
            .module()
            .region(f)
            .blocks
            .iter()
            .map(|&b| ed.module().block(b).label)
            .filter(|l| l.is_valid())
            .collect();
        let different: ahash::AHashSet<IdentifierId> = labels.iter().copied().collect();
        assert_eq!(labels.len(), different.len(), "{labels:?}");
        assert!(labels.len() >= 14, "{labels:?}");
    }

    #[test]
    fn replace_all_uses_rewrites_operands_and_branch_arguments() {
        let mut b = Builder::new();
        let i32 = b.i32();
        let (mut old, mut new) = (None, None);
        b.func("f")
            .arg("x", i32)
            .arg("y", i32)
            .returns(&[i32])
            .define(|b, a| {
                let sum = b.addi(a[0], a[0]);
                let join = b.block(&[i32]);
                b.br(join, &[a[0]]);
                b.at(join);
                let r = b.block_arg(join, 0);
                let out = b.addi(r, a[0]);
                b.ret(&[out]);
                (old, new) = (Some(a[0]), Some(a[1]));
                let _ = sum;
            });
        let mut built = b.finish().expect("builds");
        let (old, new) = (old.unwrap(), new.unwrap());

        let mut log = MutationLog::default();
        let mut uses = UseIndex::build(&built.module, built.module.root);
        let users =
            Editor::new(&mut built.module, &mut log, &mut uses).replace_all_uses(old.id, new.id);
        // the first addi (twice, one op), the branch argument, the second addi
        assert_eq!(users.len(), 3);
        assert_eq!(log.len(), 1);
        assert_eq!(log.changes(), ChangeSet::SSA);
        let text = built.text();
        assert!(!text.contains("addi %x"), "{text}");
        assert!(text.contains("arith.addi %y, %y"), "{text}");
        assert!(text.contains("cf.br ^bb1(%y : i32)"), "{text}");

        // nothing left to replace: no users, no event
        let users =
            Editor::new(&mut built.module, &mut log, &mut uses).replace_all_uses(old.id, new.id);
        assert!(users.is_empty());
        assert_eq!(log.len(), 1);
    }

    #[test]
    fn replace_all_uses_reaches_nested_regions() {
        let mut b = Builder::new();
        let (i32, index) = (b.i32(), b.index());
        let mut ids = None;
        b.func("f").arg("x", i32).arg("y", i32).define(|b, a| {
            let (zero, ten, one) = (b.const_index(0), b.const_index(10), b.const_index(1));
            b.for_loop(zero, ten, one, &[], |b, _, _| {
                b.addi(a[0], a[0]); // inside the loop body
            });
            ids = Some((a[0], a[1]));
            let _ = index;
        });
        let mut built = b.finish().expect("builds");
        let (old, new) = ids.unwrap();
        let mut log = MutationLog::default();
        let mut uses = UseIndex::build(&built.module, built.module.root);
        let users =
            Editor::new(&mut built.module, &mut log, &mut uses).replace_all_uses(old.id, new.id);
        assert_eq!(users.len(), 1);
        assert!(
            built.text().contains("arith.addi %y, %y"),
            "{}",
            built.text()
        );
    }

    #[test]
    fn set_operand_changes_one_operand_and_logs_once() {
        let mut b = Builder::new();
        let i32 = b.i32();
        let mut target = None;
        b.func("f").arg("x", i32).arg("y", i32).define(|b, a| {
            let sum = b.addi(a[0], a[0]);
            target = Some((a[1], sum));
        });
        let mut built = b.finish().expect("builds");
        let (y, sum) = target.unwrap();
        let op = match built.module.value(sum.id).def {
            crate::parser::ir::value::ValueDef::OpResult { op } => op,
            _ => unreachable!(),
        };
        let mut log = MutationLog::default();
        let mut uses = UseIndex::build(&built.module, built.module.root);
        let mut editor = Editor::new(&mut built.module, &mut log, &mut uses);
        editor.set_operand(op, 1, y.id);
        editor.set_operand(op, 1, y.id); // unchanged: no second event
        assert_eq!(log.len(), 1);
        assert!(
            built.text().contains("arith.addi %x, %y"),
            "{}",
            built.text()
        );
    }

    #[test]
    fn the_index_follows_every_edit() {
        let mut b = Builder::new();
        let i32 = b.i32();
        let mut ids = None;
        b.func("f").arg("x", i32).arg("y", i32).define(|b, a| {
            let first = b.addi(a[0], a[0]);
            let second = b.addi(first, a[0]);
            ids = Some((a[0], a[1], first, second));
        });
        let mut built = b.finish().expect("builds");
        let (x, y, first, second) = ids.unwrap();
        let mut log = MutationLog::default();
        let mut uses = UseIndex::build(&built.module, built.module.root);

        // x: twice in `first`, once in `second`; first: once in `second`
        assert_eq!(uses.use_count(x.id), 3);
        assert_eq!(uses.use_count(first.id), 1);
        assert_eq!(uses.use_count(y.id), 0);

        let second_op = match built.module.value(second.id).def {
            crate::parser::ir::value::ValueDef::OpResult { op } => op,
            _ => unreachable!(),
        };
        let mut ed = Editor::new(&mut built.module, &mut log, &mut uses);
        ed.set_operand(second_op, 1, y.id);
        assert_eq!(ed.uses().use_count(x.id), 2);
        assert_eq!(ed.uses().use_count(y.id), 1);

        // all uses of `first` go to y, then the op that made it has no users and can be erased
        let users = ed.replace_all_uses(first.id, y.id);
        assert_eq!(users, vec![second_op]);
        assert_eq!(ed.uses().use_count(first.id), 0);
        assert_eq!(ed.uses().use_count(y.id), 2);
        let first_op = match ed.module().value(first.id).def {
            crate::parser::ir::value::ValueDef::OpResult { op } => op,
            _ => unreachable!(),
        };
        ed.erase_op(first_op);
        // the erased op's operands are no longer uses
        assert_eq!(ed.uses().use_count(x.id), 0);
        assert_eq!(log.len(), 3); // set_operand, replace_all_uses, erase_op
        assert_eq!(
            UseIndexSnapshot::of(&built.module),
            UseIndexSnapshot::of_index(&uses, &built.module)
        );
    }

    #[test]
    #[cfg_attr(not(debug_assertions), ignore = "a debug assertion")]
    #[should_panic(expected = "still used")]
    fn erasing_an_op_whose_result_is_used_is_caught() {
        let mut b = Builder::new();
        let i32 = b.i32();
        let mut first = None;
        b.func("f").arg("x", i32).define(|b, a| {
            let f = b.addi(a[0], a[0]);
            b.addi(f, a[0]);
            first = Some(f);
        });
        let mut built = b.finish().expect("builds");
        let op = match built.module.value(first.unwrap().id).def {
            crate::parser::ir::value::ValueDef::OpResult { op } => op,
            _ => unreachable!(),
        };
        let mut log = MutationLog::default();
        let mut uses = UseIndex::build(&built.module, built.module.root);
        Editor::new(&mut built.module, &mut log, &mut uses).erase_op(op);
    }

    /// The use counts of every value, from a fresh walk versus from the maintained index.
    #[derive(Debug, PartialEq)]
    struct UseIndexSnapshot(Vec<(u32, usize)>);

    impl UseIndexSnapshot {
        fn of(module: &Module) -> Self {
            let fresh = UseIndex::build(module, module.root);
            Self::of_index(&fresh, module)
        }

        fn of_index(index: &UseIndex, module: &Module) -> Self {
            use dark_lang_adt::arena::ArenaKey;
            let mut out: Vec<(u32, usize)> = module
                .values
                .iter()
                .map(|(v, _)| (ArenaKey::index(v), index.use_count(v)))
                .collect();
            out.sort_unstable();
            Self(out)
        }
    }

    #[test]
    fn split_block_moves_the_tail_and_logs_once() {
        let mut b = Builder::new();
        let i32 = b.i32();
        let mut third = None;
        b.func("f").arg("x", i32).define(|b, a| {
            b.addi(a[0], a[0]);
            let second = b.addi(a[0], a[0]);
            third = Some(second);
        });
        let mut built = b.finish().expect("builds");
        let at = match built.module.value(third.unwrap().id).def {
            crate::parser::ir::value::ValueDef::OpResult { op } => op,
            _ => unreachable!(),
        };
        let old = built.module.op(at).parent;
        let mut log = MutationLog::default();
        let mut uses = UseIndex::build(&built.module, built.module.root);
        let new = Editor::new(&mut built.module, &mut log, &mut uses).split_block(at);

        // [addi] stays; [addi, func.return] moves
        assert_eq!(built.module.block_ops(old).count(), 1);
        assert_eq!(built.module.block_ops(new).count(), 2);
        assert!(
            built
                .module
                .block_ops(new)
                .all(|op| built.module.op(op).parent == new)
        );
        let region = built.module.block(old).parent;
        assert_eq!(built.module.region(region).blocks.as_slice(), &[old, new]);
        assert_ne!(built.module.block(old).label, built.module.block(new).label);
        assert_eq!(log.len(), 1);
        assert_eq!(log.changes(), ChangeSet::STRUCTURE | ChangeSet::CFG);
        // operands did not change, so the index is still right
        assert_eq!(
            UseIndexSnapshot::of(&built.module),
            UseIndexSnapshot::of_index(&uses, &built.module)
        );
    }

    #[test]
    fn split_block_at_the_first_op_leaves_the_old_block_empty() {
        let mut b = Builder::new();
        let i32 = b.i32();
        b.func("f").arg("x", i32).define(|b, a| {
            b.addi(a[0], a[0]);
        });
        let mut built = b.finish().expect("builds");
        let func = built.module.body_ops(built.module.root).next().unwrap();
        let entry = built.module.region(built.module.op(func).regions[0]).blocks[0];
        let first = built.module.block_head(entry);
        let mut log = MutationLog::default();
        let mut uses = UseIndex::build(&built.module, built.module.root);
        let new = Editor::new(&mut built.module, &mut log, &mut uses).split_block(first);
        assert!(built.module.block_is_empty(entry));
        assert_eq!(built.module.block_ops(new).count(), 2);
    }

    #[test]
    fn erase_region_forgets_its_uses() {
        let mut b = Builder::new();
        let i32 = b.i32();
        let mut x = None;
        b.func("f").arg("x", i32).define(|b, a| {
            let (zero, ten, one) = (b.const_index(0), b.const_index(10), b.const_index(1));
            b.for_loop(zero, ten, one, &[], |b, _, _| {
                b.addi(a[0], a[0]);
            });
            x = Some(a[0]);
        });
        let mut built = b.finish().expect("builds");
        let x = x.unwrap();
        let mut log = MutationLog::default();
        let mut uses = UseIndex::build(&built.module, built.module.root);
        assert_eq!(uses.use_count(x.id), 2);
        let for_op = built
            .module
            .ops
            .iter()
            .find(|(_, o)| built.module.get_string(o.name) == "scf.for")
            .map(|(id, _)| id)
            .unwrap();
        let region = built.module.op(for_op).regions[0];
        Editor::new(&mut built.module, &mut log, &mut uses).erase_region(region);
        assert_eq!(uses.use_count(x.id), 0);
        assert!(built.module.op(for_op).regions.is_empty());
        assert_eq!(log.len(), 1);
        assert!(
            log.changes()
                .contains(ChangeSet::STRUCTURE | ChangeSet::SSA)
        );
    }

    #[test]
    fn an_op_may_use_its_own_result_in_a_graph_region() {
        let mut b = Builder::new();
        let i32 = b.i32();
        let mut made = None;
        b.op("test.graph")
            .region(crate::builder::Kind::Graph, &[], |b, _| {
                let x = b.op("test.make").result(i32).build().one();
                let y = b.op("test.use").operand(x).result(i32).build().one();
                made = Some((x, y));
            })
            .build();
        let mut built = b.finish_lenient().0;
        let (x, y) = made.unwrap();
        let op_of = |m: &Module, v: Value| match m.value(v.id).def {
            crate::parser::ir::value::ValueDef::OpResult { op } => op,
            _ => unreachable!(),
        };
        let user = op_of(&built.module, y);
        let mut log = MutationLog::default();
        let mut uses = UseIndex::build(&built.module, built.module.root);
        let mut ed = Editor::new(&mut built.module, &mut log, &mut uses);
        // make the user read its own result: a cycle, legal here
        ed.set_operand(user, 0, y.id);
        assert_eq!(ed.uses().use_count(x.id), 0);
        ed.erase_op(user);
        assert_eq!(ed.uses().use_count(y.id), 0);
    }

    #[test]
    #[cfg_attr(not(debug_assertions), ignore = "a debug assertion")]
    #[should_panic(expected = "only SSA CFG and callable")]
    fn graph_regions_cannot_be_split() {
        let mut b = Builder::new();
        let i32 = b.i32();
        b.op("test.graph")
            .region(crate::builder::Kind::Graph, &[], |b, _| {
                b.op("test.make").result(i32).build();
            })
            .build();
        let mut built = b.finish_lenient().0;
        let at = built
            .module
            .ops
            .iter()
            .find(|(_, o)| built.module.get_string(o.name) == "test.make")
            .map(|(id, _)| id)
            .unwrap();
        let mut log = MutationLog::default();
        let mut uses = UseIndex::build(&built.module, built.module.root);
        Editor::new(&mut built.module, &mut log, &mut uses).split_block(at);
    }
}
