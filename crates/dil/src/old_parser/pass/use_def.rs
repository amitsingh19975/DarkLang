//! Use-def analysis — for each SSA value, which ops reference it.
//!
//! Granularity is **op-level**: the map is `ValueId -> {OpId}`, deduped. Nested
//! operands (`BlockRef` branch/phi args, `MemAddr` offsets) are flattened to the
//! owning op, so a value used twice by one op (`add %x, %x`) yields one entry.
//! That's exactly what the greedy rewrite driver wants for "re-enqueue the
//! users of a changed value", and `replace_all_uses` re-scans the listed op's
//! operand tree rather than needing a precise operand index.
//!
//! The def side is already on the value itself (`IrValue::def` =
//! `ValueDef::OpResult`/`BlockArg`/…), so this analysis only builds the use side.
//!
//! Cached by the `AnalysisManager`. The rewriter keeps it live and patches it in
//! place (`add_use`/`remove_use`/`merge_uses`) as it mutates, marking it
//! preserved on exit; passes that restructure the CFG without maintaining it
//! drop it via `preserved_analyses`.

use ahash::AHashMap;
use smallvec::SmallVec;

use crate::old_parser::ir::{
    block::Op,
    ids::{OpId, ValueId},
    module::IrModule,
    operand::IrOperand,
};

use super::{
    analysis::{Analysis, AnalysisManager},
    context::PassContext,
    op_ref::OpRef,
};

/// Visit every SSA value referenced anywhere in an operand subtree. Shared with
/// the rewriter (operand use bookkeeping on erase / replace).
///
/// MUST stay in lockstep with [`for_each_ssa_use_mut`]: the use-map counts a use
/// here, and RAUW rewrites it there — if one learns a new operand shape (e.g. a
/// dialect operand that carries a `ValueId`), the other must too, or the map and
/// the IR drift apart. `IrOperand::Dialect.payload` is intentionally skipped: it
/// is opaque to the native IR (holds dialect-internal ids, not SSA values); a
/// dialect that ever embeds an SSA ref there needs a dialect hook on both sides.
pub(crate) fn for_each_ssa_use(operand: &IrOperand, f: &mut impl FnMut(ValueId)) {
    match operand {
        IrOperand::Ssa(v) => f(*v),
        IrOperand::MemAddr {
            ssa_offset: Some(v),
            ..
        } => f(*v),
        IrOperand::BlockRef { args, .. } => {
            for a in args {
                for_each_ssa_use(a, f);
            }
        }
        _ => {}
    }
}

/// Mutable twin of [`for_each_ssa_use`] — hands `&mut ValueId` for each SSA slot
/// so the rewriter can rename it (replace-all-uses). Keep its operand coverage
/// identical to [`for_each_ssa_use`].
pub(crate) fn for_each_ssa_use_mut(operand: &mut IrOperand, f: &mut impl FnMut(&mut ValueId)) {
    match operand {
        IrOperand::Ssa(v) => f(v),
        IrOperand::MemAddr {
            ssa_offset: Some(v),
            ..
        } => f(v),
        IrOperand::BlockRef { args, .. } => {
            for a in args {
                for_each_ssa_use_mut(a, f);
            }
        }
        _ => {}
    }
}

/// Value → ops that reference it. See module docs.
pub struct UseDefInfo {
    users: AHashMap<ValueId, SmallVec<[OpId; 4]>>,
}

impl UseDefInfo {
    /// Ops referencing `v` (empty slice if unused).
    pub fn users(&self, v: ValueId) -> &[OpId] {
        self.users.get(&v).map_or(&[], |s| s.as_slice())
    }

    /// Does any op reference `v`?
    pub fn is_used(&self, v: ValueId) -> bool {
        self.users.get(&v).is_some_and(|s| !s.is_empty())
    }

    /// Number of distinct ops referencing `v`.
    pub fn use_count(&self, v: ValueId) -> usize {
        self.users.get(&v).map_or(0, |s| s.len())
    }

    /// Record that `op` references `v` (idempotent at op granularity).
    pub fn add_use(&mut self, v: ValueId, op: OpId) {
        let slot = self.users.entry(v).or_default();
        if !slot.contains(&op) {
            slot.push(op);
        }
    }

    /// Drop `op` from `v`'s user set (no-op if absent).
    pub fn remove_use(&mut self, v: ValueId, op: OpId) {
        if let Some(slot) = self.users.get_mut(&v) {
            if let Some(i) = slot.iter().position(|&o| o == op) {
                slot.swap_remove(i);
            }
        }
    }

    /// Move every user of `old` onto `new` — the bookkeeping half of a
    /// replace-all-uses (the caller rewrites the operands themselves).
    pub fn merge_uses(&mut self, old: ValueId, new: ValueId) {
        if let Some(moved) = self.users.remove(&old) {
            let slot = self.users.entry(new).or_default();
            for op in moved {
                if !slot.contains(&op) {
                    slot.push(op);
                }
            }
        }
    }

    /// DCE predicate: `op` is safe to erase — it is a value-producing leaf
    /// (has results, no nested regions), has no side effect
    /// ([`OpFlags::SIDE_EFFECTING`]), and none of its results are referenced.
    ///
    /// Result-less ops (terminators, symbols like `func.def`, void calls) are
    /// never "trivially dead" here — emptiness would make `all(unused)` vacuously
    /// true. Region-carrying ops are excluded too: erasing one would orphan the
    /// ops inside its regions, which this leaf predicate does not handle.
    pub fn is_trivially_dead(&self, module: &IrModule, op: OpId) -> bool {
        let o = module.op(op);
        !o.results.is_empty()
            && o.regions.is_empty()
            && !o.has_side_effects()
            && o.results.iter().all(|&r| !self.is_used(r))
    }

    /// Build the use map by scanning every op in the module. The rewrite driver
    /// can call this directly; the `Analysis` impl just delegates here.
    pub fn build(module: &IrModule) -> Self {
        let mut info = UseDefInfo {
            users: AHashMap::new(),
        };
        for (oid, op) in module.ops.iter() {
            info.index_op(oid, op);
        }
        info
    }

    /// Index one op's operand uses into the map.
    fn index_op(&mut self, op_id: OpId, op: &Op) {
        for operand in &op.operands {
            for_each_ssa_use(operand, &mut |v| {
                let slot = self.users.entry(v).or_default();
                if !slot.contains(&op_id) {
                    slot.push(op_id);
                }
            });
        }
    }
}

impl Analysis for UseDefInfo {
    fn name() -> &'static str {
        "use-def-info"
    }

    fn compute(op: OpRef<'_>, _am: &AnalysisManager, _ctx: &PassContext) -> Self {
        Self::build(op.module())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::compile;

    /// Find the `ValueId` of an SSA value by its source name (`%name`).
    fn val(module: &IrModule, name: &str) -> ValueId {
        module
            .values
            .iter()
            .find(|(_, v)| module.get_ident(v.name) == name)
            .map(|(id, _)| id)
            .unwrap_or_else(|| panic!("no value named %{name}"))
    }

    /// Find the single op with the given op-name (`arith.addi`, …).
    fn op_named(module: &IrModule, name: &str) -> OpId {
        module
            .ops
            .iter()
            .find(|(_, o)| module.get_string(o.op_name) == name)
            .map(|(id, _)| id)
            .unwrap_or_else(|| panic!("no op named {name}"))
    }

    #[test]
    fn counts_direct_uses() {
        let r = compile(
            r#"
            func.def @add(%a : !i32, %b : !i32) -> !i32 {
                ^entry:
                    %r = arith.addi %a, %b : !i32;
                    ctrl.ret %r : !i32;
            }
            "#,
        )
        .expect("parse ok");
        let m = &r.module;
        let ud = UseDefInfo::build(m);

        let addi = op_named(m, "arith.addi");
        let ret = op_named(m, "ctrl.ret");

        // %a and %b feed the addi.
        assert_eq!(ud.users(val(m, "a")), &[addi]);
        assert_eq!(ud.users(val(m, "b")), &[addi]);
        // %r feeds the ret.
        assert_eq!(ud.users(val(m, "r")), &[ret]);
        assert_eq!(ud.use_count(val(m, "a")), 1);
    }

    #[test]
    fn repeated_operand_dedups_to_one_op() {
        // `addi %x, %x` — %x used twice by one op, but op-level granularity
        // records the op once.
        let r = compile(
            r#"
            func.def @dbl(%x : !i32) -> !i32 {
                ^entry:
                    %r = arith.addi %x, %x : !i32;
                    ctrl.ret %r : !i32;
            }
            "#,
        )
        .expect("parse ok");
        let m = &r.module;
        let ud = UseDefInfo::build(m);
        assert_eq!(ud.use_count(val(m, "x")), 1, "deduped at op granularity");
    }

    #[test]
    fn trivially_dead_pure_unused() {
        let r = compile(
            r#"
            func.def @f() -> !i32 {
                ^entry:
                    %dead = arith.const 0 : !i32;
                    %used = arith.const 1 : !i32;
                    %r = arith.addi %used, %used : !i32;
                    ctrl.ret %r : !i32;
            }
            "#,
        )
        .expect("parse ok");
        let m = &r.module;
        let ud = UseDefInfo::build(m);

        // The const feeding nothing is dead; the one feeding addi is not.
        let dead_op = m.value(val(m, "dead"));
        if let crate::old_parser::ir::value::ValueDef::OpResult { op, .. } = dead_op.def {
            assert!(ud.is_trivially_dead(m, op), "unused pure const is dead");
        } else {
            panic!("%dead should be an op result");
        }
        assert!(!ud.is_used(val(m, "dead")));
        assert!(ud.is_used(val(m, "used")));

        // The ret is side-effecting (IS_RETURN) — never dead even with no results.
        let ret = op_named(m, "ctrl.ret");
        assert!(!ud.is_trivially_dead(m, ret), "ret has side effects");
    }

    #[test]
    fn nested_branch_args_are_indexed() {
        // %x is used only inside a `^label(%x)` branch-arg list — exercises the
        // recursive `for_each_ssa_use` into `BlockRef::args`.
        let r = compile(
            r#"
            func.def @g(%c : !bool, %x : !i32) -> !i32 {
                ^entry:
                    ctrl.cond_br %c, ^then(%x), ^else(%x);
                ^then(%p : !i32):
                    ctrl.ret %p : !i32;
                ^else(%q : !i32):
                    ctrl.ret %q : !i32;
            }
            "#,
        )
        .expect("parse ok");
        let m = &r.module;
        let ud = UseDefInfo::build(m);

        let cbr = op_named(m, "ctrl.cond_br");
        // %x is nested in both branch-arg lists but flattens to the one cond_br op.
        assert_eq!(ud.users(val(m, "x")), &[cbr]);
        // %c is the direct condition operand of the same op.
        assert_eq!(ud.users(val(m, "c")), &[cbr]);
    }
}
