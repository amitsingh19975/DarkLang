//! `check-accesses`: for the code the JIT builds when memory checking is on (the interpreter has its own check, `vm::heap::check_access`), the calls that
//! ask the runtime about memory before the code touches it, and **no call where the code is provably right**. A refusal ends the program on the spot, with
//! the report and the machine stack of the access: the checks are calls that do not return when they fail, so the code needs no way to go on after a wrong
//! access, and asking twice is asking once.
//!
//! ```text
//! %v = ptr.load %p : i64            func.call @__internal_dark_check(%p, 8, 0)        looks; does not come back if the access is refused
//!                              =>   %v = ptr.load %p : i64
//!
//! %v = memref.load %m[%i, %j]       %ok = arith.cmpi ult, %i, %rows                   a comparison, that LLVM folds when it can show it true
//!                              =>   cf.cond_br %ok, ^go, ^bad                          ^bad: func.call @__internal_dark_index(%i, %rows, 0)
//!                                                                                              llvm.unreachable
//!                                   (the same for %j)
//!                                   func.call @__internal_dark_check(%a, bytes, 0)    the block is live, the bytes are written
//!                                   %v = memref.load %m[%i, %j]
//!
//! func.call @strdup(%p)             func.call @__internal_dark_escape(%p)             a C function may write the block: its bytes count as written
//! ```
//!
//! The program must declare what the calls call (the JIT's front end adds the declarations). An access that **cannot be wrong needs no call**, as with the
//! bounds checks the JVM drops: a load or store at a constant offset (or one that a loop counts up to a constant bound) from a block of constant size, that
//! the function allocated and has not freed (or given to a call) on any path to the access, and, for a `memref`, an index that the shape contains. What is
//! proven is only what the function itself shows: anything that depends on a size, a pointer or an index that is an argument keeps its test.
//!
//! What is known of an index comes from constants and sums, loops that count up to a constant, the width of the integer it was made from (an `i8` is
//! below 256), the remainder or mask by a constant, and `{range = [lo, hi]}` on the op that made it. A block of a size the function knows and still has, at an
//! offset not known to be inside, is tested with a comparison in the code (and the call, which says by how much, only on the path that fails). A question asked
//! twice for the same address with no call between is asked once. These are checks for native code only: the interpreter's are in the VM.

use ahash::AHashSet;
use dark_lang_common::index::Index;
use smallvec::smallvec;

use crate::parser::{
    ir::{
        attr::AttrValue,
        ids::{BlockId, OpId, ValueId},
        loc::TokenSpanIndex,
        types::{Dim, Type},
        value::ValueDef,
    },
    rewrite::{GreedyConfig, OpSpec, PatternPass, PatternSet, Rewriter},
};

/// The names are the runtime's own, long enough not to meet a program's: the program never writes them, the pass does.
///
/// The function a `ptr` access is asked of (it does not return when the access is refused): `(address, bytes, write) -> address to use`.
pub const CHECK: &str = "__internal_dark_check";
/// The function that ends the program for an index of a `memref` found out of bounds by the comparison in the code: `(index, size, dimension)`.
pub const INDEX: &str = "__internal_dark_index";
/// The function that tells a block is given to code the VM cannot see into: `(address)`.
pub const ESCAPE: &str = "__internal_dark_escape";
/// The function that ends the program for an access the code has shown to be outside the block it was made from: `(block, address, bytes, write)`.
pub const BOUNDS: &str = "__internal_dark_bounds";

/// What the front end declares for the calls (after the last line of the program).
pub fn declarations() -> String {
    // (a name that starts with `__` is written in quotes)
    format!(
        "func.func private @\"{CHECK}\"(ptr, i64, i64, i64)\nfunc.func private @\"{INDEX}\"(index, index, index, i64)\nfunc.func private @\"{ESCAPE}\"(ptr)\nfunc.func private @\"{BOUNDS}\"(ptr, ptr, i64, i64, i64)\n"
    )
}

/// The attribute that says an op has been through the pass.
const DONE: &str = "checked";

type Rw<'a, 'b> = Rewriter<'a, 'b>;

// MARK: Facts about values

/// The value of an `arith.constant`.
fn constant(rw: &Rw<'_, '_>, v: ValueId) -> Option<i128> {
    let ValueDef::OpResult { op } = rw.module().value(v).def else { return None };
    if rw.m().name(op) != "arith.constant" {
        return None;
    }
    fn int(rw: &Rw<'_, '_>, a: &AttrValue) -> Option<i128> {
        match a {
            AttrValue::Int(id, _) => rw.module().get_int(*id),
            AttrValue::Typed { value, .. } => rw.ctx().get_attr(*value).and_then(|v| int(rw, v)),
            _ => None,
        }
    }
    int(rw, rw.m().attr(op, "value")?)
}

fn def_op(rw: &Rw<'_, '_>, v: ValueId) -> Option<OpId> {
    match rw.module().value(v).def {
        ValueDef::OpResult { op } => Some(op),
        _ => None,
    }
}

/// The predicate of an `arith.cmpi`.
fn predicate(rw: &Rw<'_, '_>, op: OpId) -> Option<&'static str> {
    const NAMES: [&str; 10] = ["eq", "ne", "slt", "sle", "sgt", "sge", "ult", "ule", "ugt", "uge"];
    match rw.m().attr(op, "predicate")? {
        AttrValue::Id(id, _) => NAMES.iter().copied().find(|n| *n == rw.module().get_ident(*id)),
        AttrValue::Str(id, _) => NAMES.iter().copied().find(|n| *n == rw.module().get_string(*id)),
        AttrValue::Int(id, _) => NAMES.get(usize::try_from(rw.module().get_int(*id)?).ok()?).copied(),
        _ => None,
    }
}

/// The blocks that branch to `block`, with the values each passes.
fn incoming(rw: &Rw<'_, '_>, block: BlockId) -> Vec<(BlockId, OpId, usize, Vec<ValueId>)> {
    let region = rw.module().block(block).parent;
    let mut out = Vec::new();
    for b in rw.blocks_of(region) {
        let Some(term) = rw.terminator(b) else { continue };
        for (i, s) in rw.module().op(term).successors.iter().enumerate() {
            if s.block == block {
                out.push((b, term, i, s.args.iter().map(|u| u.value).collect()));
            }
        }
    }
    out
}

/// An interval of integers; a missing end is unknown.
#[derive(Clone, Copy, Default)]
struct Interval {
    lo: Option<i128>,
    hi: Option<i128>,
}

impl Interval {
    fn exact(n: i128) -> Interval {
        Interval { lo: Some(n), hi: Some(n) }
    }
    fn within(self, lo: i128, hi: i128) -> bool {
        matches!((self.lo, self.hi), (Some(a), Some(b)) if a >= lo && b <= hi)
    }
}

/// The upper bound the branches that lead to `at` give `value`: the entry of the block is the true side of `value < bound` (or `<=`), with a constant bound.
/// Walks up through blocks that have one way in, following the value through the block arguments the branches pass.
fn guard_upper(rw: &Rw<'_, '_>, value: ValueId, at: BlockId) -> Option<i128> {
    let (mut value, mut block) = (value, at);
    for _ in 0..8 {
        let ways = incoming(rw, block);
        let [(pred, term, which, args)] = &ways[..] else { return None };
        // the value, as the predecessor knew it
        if let ValueDef::BlockArg { block: owner, index } = rw.module().value(value).def {
            if owner == block {
                value = *args.get(index as usize)?;
            }
        }
        if rw.m().name(*term) == "cf.cond_br" {
            let cond = rw.module().op(*term).operands.first()?.value;
            if let Some(cmp) = def_op(rw, cond).filter(|&c| rw.m().name(c) == "arith.cmpi") {
                let (l, r) = (rw.module().op(cmp).operands.first()?.value, rw.module().op(cmp).operands.get(1)?.value);
                let p = predicate(rw, cmp)?;
                // `value < bound` on the true side, `value >= bound` on the false side, and the mirrored forms
                let upper = match (p, *which, l == value, r == value) {
                    ("slt" | "ult", 0, true, _) => constant(rw, r).map(|b| b - 1),
                    ("sle" | "ule", 0, true, _) => constant(rw, r),
                    ("sgt" | "ugt", 0, _, true) => constant(rw, l).map(|b| b - 1),
                    ("sge" | "uge", 0, _, true) => constant(rw, l),
                    ("sge" | "uge", 1, true, _) => constant(rw, r).map(|b| b - 1),
                    ("sle" | "ule", 1, _, true) => constant(rw, l).map(|b| b - 1),
                    _ => None,
                };
                if upper.is_some() {
                    return upper;
                }
            }
        }
        block = *pred;
    }
    None
}

/// What is known of `value` where it is used in `at`: constants and their sums, and the counter of a loop that counts up from constants.
fn interval(rw: &Rw<'_, '_>, value: ValueId, at: BlockId, depth: usize) -> Interval {
    if depth > 8 {
        return Interval::default();
    }
    if let Some(n) = constant(rw, value) {
        return Interval::exact(n);
    }
    let mut known = Interval::default();
    match rw.module().value(value).def {
        ValueDef::OpResult { op } => {
            let operands: Vec<ValueId> = rw.module().op(op).operands.iter().map(|u| u.value).collect();
            match rw.m().name(op) {
                "arith.index_cast" | "arith.extui" | "arith.extsi" | "arith.index_castui" => {
                    if let Some(&inner) = operands.first() {
                        known = interval(rw, inner, at, depth + 1);
                        // an integer of `w` bits is within its width, whatever the value
                        if let Some(Type::Integer(w)) = rw.ctx().get_type(rw.module().value(inner).ty.base()).cloned() {
                            let signed = rw.m().name(op) == "arith.extsi" || rw.m().name(op) == "arith.index_cast";
                            if w >= 1 && w <= 64 {
                                let (lo, hi) = if signed { (-(1i128 << (w - 1)), (1i128 << (w - 1)) - 1) } else { (0, (1i128 << w) - 1) };
                                known = Interval { lo: Some(known.lo.map_or(lo, |l| l.max(lo))), hi: Some(known.hi.map_or(hi, |h| h.min(hi))) };
                            }
                        }
                    }
                }
                // the remainder by a constant, and a mask with one, are below it
                "arith.remui" => {
                    if let Some(c) = operands.get(1).and_then(|&d| constant(rw, d)).filter(|c| *c > 0) {
                        known = Interval { lo: Some(0), hi: Some(c - 1) };
                    }
                }
                "arith.andi" => {
                    let mask = operands.iter().find_map(|&m| constant(rw, m)).filter(|c| *c >= 0);
                    if let Some(c) = mask {
                        known = Interval { lo: Some(0), hi: Some(c) };
                    }
                }
                "arith.addi" => {
                    let (a, b) = (interval(rw, operands[0], at, depth + 1), interval(rw, operands[1], at, depth + 1));
                    known = Interval { lo: a.lo.zip(b.lo).map(|(x, y)| x + y), hi: a.hi.zip(b.hi).map(|(x, y)| x + y) };
                }
                "arith.muli" => {
                    let (a, b) = (interval(rw, operands[0], at, depth + 1), interval(rw, operands[1], at, depth + 1));
                    if let (Some(a0), Some(a1), Some(b0), Some(b1)) = (a.lo, a.hi, b.lo, b.hi) {
                        let products = [a0 * b0, a0 * b1, a1 * b0, a1 * b1];
                        known = Interval { lo: products.iter().copied().min(), hi: products.iter().copied().max() };
                    }
                }
                _ => {}
            }
        }
        ValueDef::BlockArg { block, index } => {
            let ways = incoming(rw, block);
            if ways.len() == 1 {
                // one way in: what comes in
                if let Some(&v) = ways[0].3.get(index as usize) {
                    known = interval(rw, v, ways[0].0, depth + 1);
                }
            } else if ways.len() > 1 {
                // a loop's counter: it comes in as constants and steps up by constants, so it never goes below the smallest start
                let mut lo: Option<i128> = None;
                let mut ok = true;
                for (from, _, _, args) in &ways {
                    let Some(&v) = args.get(index as usize) else {
                        ok = false;
                        break;
                    };
                    let stepped = def_op(rw, v).filter(|&o| rw.m().name(o) == "arith.addi").and_then(|o| {
                        let (a, b) = (rw.module().op(o).operands[0].value, rw.module().op(o).operands[1].value);
                        let step = if a == value { constant(rw, b) } else if b == value { constant(rw, a) } else { None };
                        step.filter(|s| *s >= 0)
                    });
                    if stepped.is_some() {
                        continue;
                    }
                    match interval(rw, v, *from, depth + 1).lo {
                        Some(start) => lo = Some(lo.map_or(start, |l| l.min(start))),
                        None => {
                            ok = false;
                            break;
                        }
                    }
                }
                if ok {
                    known.lo = lo;
                }
            }
        }
        _ => {}
    }
    // what the program says about it: `{range = [lo, hi]}` on the op that made it
    if let Some(op) = def_op(rw, value) {
        if let Some(AttrValue::List(bounds, _)) = rw.m().attr(op, "range") {
            let num = |a: &AttrValue| match a {
                AttrValue::Int(id, _) => rw.module().get_int(*id),
                AttrValue::Typed { value, .. } => match rw.ctx().get_attr(*value) {
                    Some(AttrValue::Int(id, _)) => rw.module().get_int(*id),
                    _ => None,
                },
                _ => None,
            };
            if let [lo, hi] = &bounds[..] {
                if let (Some(lo), Some(hi)) = (num(lo), num(hi)) {
                    known = Interval { lo: Some(known.lo.map_or(lo, |l| l.max(lo))), hi: Some(known.hi.map_or(hi, |h| h.min(hi))) };
                }
            }
        }
    }
    // the branches that lead here may bound it from above
    if known.hi.is_none() || known.hi.is_some_and(|h| guard_upper(rw, value, at).is_some_and(|g| g < h)) {
        if let Some(g) = guard_upper(rw, value, at) {
            known.hi = Some(known.hi.map_or(g, |h| h.min(g)));
        }
    }
    known
}

// MARK: Blocks that are the function's own

/// A block the function made and has not given away: where it came from, how big it is, and what can end it.
struct Owned {
    size: i128,
    /// The ops after which the block may be gone: a `free` of it, a call it is given to, a `memref.dealloc`.
    kills: Vec<OpId>,
}

/// Whether `later` can run after `earlier` has: after it in the same block, or in a block reachable from where `earlier` is.
fn runs_after(rw: &Rw<'_, '_>, earlier: OpId, later: OpId) -> bool {
    let (b0, b1) = (rw.module().op(earlier).parent, rw.module().op(later).parent);
    if b0 == b1 {
        let mut at = rw.module().op(earlier).next;
        while at.is_valid() {
            if at == later {
                return true;
            }
            at = rw.module().op(at).next;
        }
    }
    // through the branches
    let mut seen: AHashSet<BlockId> = AHashSet::new();
    let mut work = vec![b0];
    while let Some(b) = work.pop() {
        let Some(term) = rw.terminator(b) else { continue };
        for s in &rw.module().op(term).successors {
            if s.block == b1 {
                return true;
            }
            if seen.insert(s.block) {
                work.push(s.block);
            }
        }
    }
    false
}

/// The block `address` is in and the offsets in bytes into it that the access can have, when the function made the block with a constant size.
fn root_of(rw: &Rw<'_, '_>, address: ValueId, at: BlockId) -> Option<(ValueId, Interval)> {
    let mut offset = Interval::exact(0);
    let mut cur = address;
    for _ in 0..8 {
        let op = def_op(rw, cur)?;
        match rw.m().name(op) {
            "ptr.offset" => {
                let AttrValue::Type(elem, _) = rw.m().attr(op, "elem")? else { return None };
                let size = crate::vm::memory::size_of(rw.module(), rw.ctx(), *elem).ok()? as i128;
                let (base, index) = (rw.module().op(op).operands[0].value, rw.module().op(op).operands[1].value);
                let i = interval(rw, index, at, 0);
                offset = Interval { lo: offset.lo.zip(i.lo).map(|(o, i)| o + i * size), hi: offset.hi.zip(i.hi).map(|(o, i)| o + i * size) };
                cur = base;
            }
            _ => return Some((cur, offset)),
        }
    }
    None
}

/// The block that `root` is, if it is one the function made with a constant size and keeps to itself.
fn own_block(rw: &Rw<'_, '_>, root: ValueId) -> Option<Owned> {
    let op = def_op(rw, root)?;
    let size = match rw.m().name(op) {
        "ptr.alloca" => constant(rw, rw.module().op(op).operands.first()?.value)?,
        "func.call" => {
            let AttrValue::SymbolRef(path, _) = rw.m().attr(op, "callee")? else { return None };
            if rw.module().get_ident(*path.last()?) != "malloc" {
                return None;
            }
            constant(rw, rw.module().op(op).operands.first()?.value)?
        }
        _ => return None,
    };
    let is_stack = rw.m().name(op) == "ptr.alloca";
    // every use of the block, and of the addresses made from it, must be an access, an offset, or a call that may free it
    let mut kills = Vec::new();
    let mut work = vec![root];
    let mut seen: AHashSet<ValueId> = AHashSet::new();
    while let Some(v) = work.pop() {
        if !seen.insert(v) {
            continue;
        }
        for user in rw.user_ops(v) {
            let operands: Vec<ValueId> = rw.module().op(user).operands.iter().map(|u| u.value).collect();
            match rw.m().name(user) {
                "ptr.offset" if operands.first() == Some(&v) => work.push(rw.results(user)[0]),
                "ptr.load" => {}
                "ptr.store" if operands.get(1) == Some(&v) && operands.first() != Some(&v) => {}
                // the checks themselves: they only look
                "func.call" if is_check_call(rw, user) => {}
                "func.call" if !is_stack => kills.push(user),
                // a call that is handed the frame's memory cannot free it, but it can keep it: the block does not outlive the function, and the call may use it
                // only while it runs
                "func.call" => {}
                _ => return None,
            }
        }
    }
    Some(Owned { size, kills })
}

/// Tells the runtime, right after the call that made the block `root`, that its bytes are not followed (as for a block given to C): the accesses that need no
/// question do not say which bytes they wrote.
fn forget_writes(rw: &mut Rw<'_, '_>, root: ValueId) {
    let Some(made) = def_op(rw, root).filter(|&o| rw.m().name(o) == "func.call") else { return };
    let already = rw.user_ops(root).into_iter().any(|u| {
        matches!(rw.m().attr(u, "callee"), Some(AttrValue::SymbolRef(path, _)) if path.last().is_some_and(|id| rw.module().get_ident(*id) == ESCAPE))
    });
    if already || !rw.module().op(made).next.is_valid() {
        return;
    }
    let sym = symbol(rw, ESCAPE);
    let call = rw.create_after(made, OpSpec::new("func.call").operand(root).attr("callee", sym));
    rw.editor.copy_name_span(call, made);
}

/// Whether `call` is one of the pass's own (`__internal_dark_check`, `__internal_dark_index`, `__internal_dark_escape`): they look at a block, they do not free it.
fn is_check_call(rw: &Rw<'_, '_>, call: OpId) -> bool {
    let Some(AttrValue::SymbolRef(path, _)) = rw.m().attr(call, "callee") else { return false };
    path.last().is_some_and(|id| [CHECK, INDEX, ESCAPE, BOUNDS].contains(&rw.module().get_ident(*id)))
}

/// Whether the access at `op` through `address` (of `bytes`) is inside a block the function made and still has.
fn proven(rw: &Rw<'_, '_>, op: OpId, address: ValueId, bytes: i128) -> bool {
    let at = rw.module().op(op).parent;
    let Some((root, offset)) = root_of(rw, address, at) else { return false };
    let Some(block) = own_block(rw, root) else { return false };
    if !offset.within(0, block.size - bytes) {
        return false;
    }
    // the block is still there: nothing that may end it can have run before the access
    !block.kills.iter().any(|&k| k == op || runs_after(rw, k, op))
}

// MARK: The pass

fn symbol(rw: &mut Rw<'_, '_>, name: &str) -> crate::parser::ir::ids::AttrId {
    let callee = rw.module().intern_ident(name);
    rw.ctx().intern_attr(AttrValue::SymbolRef(smallvec![callee], TokenSpanIndex::INVALID))
}

/// The number the runtime knows the place of `op` by (the function it is in, and where its name is written in the IR text), as the last operand of a check:
/// when the check refuses, the runtime says where.
fn site_before(rw: &mut Rw<'_, '_>, op: OpId) -> ValueId {
    let (function, line, col) = {
        let module = rw.module();
        let mut func = OpId::INVALID;
        let mut at = module.op(op).parent;
        while at.is_valid() {
            let region = module.block(at).parent;
            let owner = module.region(region).parent;
            if !owner.is_valid() {
                break;
            }
            if module.get_string(module.op(owner).name) == "func.func" {
                func = owner;
                break;
            }
            at = module.op(owner).parent;
        }
        let function = if func.is_valid() { module.get_ident(module.op(func).sym_name).to_owned() } else { String::new() };
        let span = module.op(op).name_span;
        let position = span.is_valid().then(|| module.get_token_span(span)).filter(|s| s.is_valid()).and_then(|s| {
            let first = s.start_index();
            let line = usize::try_from(module.buf.get_line_number_from_token_index(first)).ok()?;
            let col = usize::try_from(module.buf.get_column_number(first)).ok()?.saturating_sub(1);
            Some((line, col))
        });
        let (line, col) = position.unwrap_or((usize::MAX, 0));
        (function, line, col)
    };
    let id = crate::vm::heap::register_site(&function, line, col);
    let i64t = rw.ctx().intern_type(Type::Integer(64));
    constant_before(rw, op, id as i128, i64t)
}

fn constant_before(rw: &mut Rw<'_, '_>, anchor: OpId, n: i128, ty: crate::parser::ir::ids::TypeId) -> ValueId {
    let id = rw.module().intern_int(n);
    let inner = rw.ctx().intern_attr(AttrValue::Int(id, TokenSpanIndex::INVALID));
    let attr = rw.ctx().intern_attr(AttrValue::Typed { value: inner, ty, span: TokenSpanIndex::INVALID });
    rw.constant(anchor, attr, ty)
}

/// Whether the same question was asked earlier in the same block, with no call between (a call may free the block): the check depends on the address and the
/// state of the block, and nothing has changed, so asking again says the same.
fn already_asked(rw: &Rw<'_, '_>, op: OpId, callee: &str, first_arg: ValueId, covers: impl Fn(&Rw<'_, '_>, OpId) -> bool) -> bool {
    let mut at = rw.module().op(op).prev;
    for _ in 0..48 {
        if !at.is_valid() {
            return false;
        }
        if rw.m().name(at) == "func.call" {
            let Some(AttrValue::SymbolRef(path, _)) = rw.m().attr(at, "callee") else { return false };
            let Some(id) = path.last() else { return false };
            let name = rw.module().get_ident(*id);
            if name == callee {
                if rw.module().op(at).operands.first().map(|u| u.value) == Some(first_arg) && covers(rw, at) {
                    return true;
                }
            } else if !is_check_name(name) {
                return false;
            }
        }
        at = rw.module().op(at).prev;
    }
    false
}

/// The same, looking forward: questions already asked later in the run of code (the pass reaches the accesses in no order of its own) that this one makes
/// needless are taken out.
fn drop_later(rw: &mut Rw<'_, '_>, op: OpId, callee: &str, first_arg: ValueId, covers: impl Fn(&Rw<'_, '_>, OpId) -> bool) {
    let mut at = rw.module().op(op).next;
    let mut found = Vec::new();
    for _ in 0..48 {
        if !at.is_valid() {
            break;
        }
        if rw.m().name(at) == "func.call" {
            let Some(AttrValue::SymbolRef(path, _)) = rw.m().attr(at, "callee") else { break };
            let name = rw.module().get_ident(*path.last().expect("a name"));
            if name == callee {
                if rw.module().op(at).operands.first().map(|u| u.value) == Some(first_arg) && covers(rw, at) {
                    found.push(at);
                }
            } else if !is_check_name(name) {
                break;
            }
        }
        at = rw.module().op(at).next;
    }
    for later in found {
        rw.erase(later);
    }
}

fn is_check_name(name: &str) -> bool {
    [CHECK, INDEX, ESCAPE, BOUNDS].contains(&name)
}

fn mark(rw: &mut Rw<'_, '_>, op: OpId) {
    let unit = rw.ctx().intern_attr(AttrValue::Unit(TokenSpanIndex::INVALID));
    rw.modify(op, |m| m.set_attr(DONE, unit));
}

/// What the access at `op` through `address` is, to the question of whether it needs one.
enum Place {
    /// Inside a block the function made and still has: no question.
    Proven,
    /// In a block the function made and still has, of a size it knows, but at an offset that is not known to be inside: a comparison with the size, that LLVM
    /// can fold, and the question only when it fails. `offset` is the bytes from the start (the pieces to add), `limit` the first offset that is too far.
    Sized { root: ValueId, terms: Vec<(ValueId, i128)>, limit: i128 },
    /// Anything else: the question.
    Unknown,
}

fn place(rw: &Rw<'_, '_>, op: OpId, address: ValueId, bytes: i128) -> Place {
    let at = rw.module().op(op).parent;
    // the chain of offsets from the root
    let mut terms: Vec<(ValueId, i128)> = Vec::new();
    let mut cur = address;
    for _ in 0..8 {
        let Some(def) = def_op(rw, cur) else { return Place::Unknown };
        if rw.m().name(def) != "ptr.offset" {
            break;
        }
        let Some(AttrValue::Type(elem, _)) = rw.m().attr(def, "elem") else { return Place::Unknown };
        let Ok(size) = crate::vm::memory::size_of(rw.module(), rw.ctx(), *elem) else { return Place::Unknown };
        terms.push((rw.module().op(def).operands[1].value, size as i128));
        cur = rw.module().op(def).operands[0].value;
    }
    let Some(block) = own_block(rw, cur) else { return Place::Unknown };
    // the block must still be there
    if block.kills.iter().any(|&k| k == op || runs_after(rw, k, op)) {
        return Place::Unknown;
    }
    let mut offset = Interval::exact(0);
    for (index, size) in &terms {
        let i = interval(rw, *index, at, 0);
        offset = Interval { lo: offset.lo.zip(i.lo).map(|(o, i)| o + i * size), hi: offset.hi.zip(i.hi).map(|(o, i)| o + i * size) };
    }
    if offset.within(0, block.size - bytes) {
        return Place::Proven;
    }
    if block.size - bytes >= 0 && !terms.is_empty() {
        return Place::Sized { root: cur, terms, limit: block.size - bytes + 1 };
    }
    Place::Unknown
}

/// Cuts the block at `op` so that the code goes on when `ok`, and ends (in `trap`, which makes the call that does not return) when not:
///
/// ```text
/// entry:  …  cf.cond_br %ok, ^go, ^bad
/// bad:    func.call @…(…)            llvm.unreachable
/// go:     op …
/// ```
///
/// `ok` is a plain comparison, so LLVM folds it away (and the block that cannot be reached with it) when it can show it is true.
fn trap_unless(rw: &mut Rw<'_, '_>, op: OpId, ok: ValueId, trap: impl FnOnce(&mut Rw<'_, '_>, crate::parser::ir::ids::BlockId)) {
    let entry = rw.module().op(op).parent;
    let region = rw.module().block(entry).parent;
    let go = rw.split_block(op);
    let bad = rw.create_block(region, Some(entry), &[]);
    trap(rw, bad);
    let end = rw.create_at_end(bad, OpSpec::new("llvm.unreachable"));
    rw.editor.copy_name_span(end, op);
    let branch = rw.create_at_end(entry, OpSpec::new("cf.cond_br").operand(ok).successor(go, &[]).successor(bad, &[]));
    rw.editor.copy_name_span(branch, op);
}

fn compare(rw: &mut Rw<'_, '_>, before: OpId, predicate: &str, a: ValueId, b: ValueId) -> ValueId {
    let i1 = rw.ctx().intern_type(Type::Integer(1));
    let id = rw.module().intern_string(predicate);
    let attr = rw.ctx().intern_attr(AttrValue::Str(id, TokenSpanIndex::INVALID));
    let made = rw.create_before(before, OpSpec::new("arith.cmpi").operands(&[a, b]).result(i1).attr("predicate", attr));
    rw.editor.copy_name_span(made, before);
    rw.results(made)[0]
}

/// `ptr.load` and `ptr.store`: the address goes through `__internal_dark_check`, unless the access is proven.
fn check_pointer(rw: &mut Rw<'_, '_>, op: OpId, write: bool) -> Option<()> {
    if rw.m().attr(op, DONE).is_some() {
        return None;
    }
    let operands: Vec<ValueId> = rw.module().op(op).operands.iter().map(|o| o.value).collect();
    let (slot, value_ty) = if write {
        (1, rw.module().value(*operands.first()?).ty)
    } else {
        (0, rw.module().value(*rw.results(op).first()?).ty)
    };
    let address = *operands.get(slot)?;
    let bytes = crate::vm::memory::size_of(rw.module(), rw.ctx(), value_ty).ok()? as i128;
    if proven(rw, op, address, bytes) {
        // an access that is not asked about does not mark its bytes as written, so the block is not asked about unwritten bytes either
        if let Some((root, _)) = root_of(rw, address, rw.module().op(op).parent) {
            forget_writes(rw, root);
        }
        mark(rw, op);
        return Some(());
    }
    // a block of a known size, still there: the size is compared in the code, and the question is asked only when the offset is too far
    if let Place::Sized { root, terms, limit } = place(rw, op, address, bytes) {
        forget_writes(rw, root);
        let index_ty = rw.ctx().intern_type(Type::Index);
        let mut offset: Option<ValueId> = None;
        for (index, size) in &terms {
            let scale = constant_before(rw, op, *size, index_ty);
            let scaled = rw.create_before(op, OpSpec::new("arith.muli").operands(&[*index, scale]).result(index_ty));
            rw.editor.copy_name_span(scaled, op);
            let piece = rw.results(scaled)[0];
            offset = Some(match offset {
                None => piece,
                Some(sum) => {
                    let added = rw.create_before(op, OpSpec::new("arith.addi").operands(&[sum, piece]).result(index_ty));
                    rw.editor.copy_name_span(added, op);
                    rw.results(added)[0]
                }
            });
        }
        let bound = constant_before(rw, op, limit, index_ty);
        // (unsigned: a negative offset is a huge one)
        let ok = compare(rw, op, "ult", offset.expect("a sized place has a term"), bound);
        let i64t = rw.ctx().intern_type(Type::Integer(64));
        let (len, flag) = (constant_before(rw, op, bytes, i64t), constant_before(rw, op, i128::from(write), i64t));
        // the comparison is false: the access is outside the block, and the runtime says by how much, and ends the program
        let sym = symbol(rw, BOUNDS);
        let site = site_before(rw, op);
        trap_unless(rw, op, ok, |rw, bad| {
            let call = rw.create_at_end(bad, OpSpec::new("func.call").operands(&[root, address, len, flag, site]).attr("callee", sym));
            rw.editor.copy_name_span(call, op);
        });
        mark(rw, op);
        return Some(());
    }
    // asked already, at least as much: nothing to add
    if already_asked(rw, op, CHECK, address, |rw, earlier| {
        let given: Vec<ValueId> = rw.module().op(earlier).operands.iter().map(|u| u.value).collect();
        let (len, flag) = (given.get(1).and_then(|&v| constant(rw, v)), given.get(2).and_then(|&v| constant(rw, v)));
        matches!((len, flag), (Some(l), Some(f)) if l >= bytes && (f == 1 || !write))
    }) {
        mark(rw, op);
        return Some(());
    }
    let i64t = rw.ctx().intern_type(Type::Integer(64));
    let len = constant_before(rw, op, bytes, i64t);
    let flag = constant_before(rw, op, i128::from(write), i64t);
    let sym = symbol(rw, CHECK);
    let site = site_before(rw, op);
    let call = rw.create_before(op, OpSpec::new("func.call").operands(&[address, len, flag, site]).attr("callee", sym));
    // it stands where the access was written, so a report points at it
    rw.editor.copy_name_span(call, op);
    // questions asked later for the same address, that this one covers
    drop_later(rw, call, CHECK, address, |rw, later| {
        let given: Vec<ValueId> = rw.module().op(later).operands.iter().map(|u| u.value).collect();
        let (l, f) = (given.get(1).and_then(|&v| constant(rw, v)), given.get(2).and_then(|&v| constant(rw, v)));
        matches!((l, f), (Some(l), Some(f)) if l <= bytes && (write || f == 0))
    });
    mark(rw, op);
    Some(())
}

/// `memref.load` and `memref.store`: each index through `__internal_dark_index` (unless the shape contains it), and the address of the element through `__internal_dark_check`
/// (for a buffer laid out plainly), so that a block that was freed is found and the bytes written count as written.
fn check_buffer(rw: &mut Rw<'_, '_>, op: OpId, write: bool, indices_only: bool) -> Option<()> {
    if rw.m().attr(op, DONE).is_some() {
        return None;
    }
    let operands: Vec<ValueId> = rw.module().op(op).operands.iter().map(|o| o.value).collect();
    let (buffer_at, first_index) = if write { (1, 2) } else { (0, 1) };
    let buffer = *operands.get(buffer_at)?;
    let ty = rw.module().value(buffer).ty;
    let Some(Type::Memref { elem, dims, attrs }) = rw.ctx().get_type(ty.base()).cloned() else { return None };
    let indices: Vec<ValueId> = operands.get(first_index..)?.to_vec();
    if indices.len() != dims.len() {
        return None;
    }
    let at = rw.module().op(op).parent;
    let index_ty = rw.ctx().intern_type(Type::Index);
    let plain = match rw.ctx().get_attr(attrs) {
        None => true,
        Some(AttrValue::Dict(items, _)) => items.is_empty(),
        Some(_) => false,
    };
    // the sizes of the dimensions: constants, or read from the buffer
    let mut sizes: Vec<ValueId> = Vec::new();
    let sym = symbol(rw, INDEX);
    for (k, (&index, dim)) in indices.iter().zip(&dims).enumerate() {
        let size = match dim {
            Dim::Fixed(n) => constant_before(rw, op, *n as i128, index_ty),
            Dim::Dynamic => {
                let at_k = constant_before(rw, op, k as i128, index_ty);
                let made = rw.create_before(op, OpSpec::new("memref.dim").operands(&[buffer, at_k]).result(index_ty));
                rw.editor.copy_name_span(made, op);
                rw.results(made)[0]
            }
            Dim::Param(_) => return None,
        };
        sizes.push(size);
        // an index the shape contains needs no test
        let known = interval(rw, index, at, 0);
        if matches!(dim, Dim::Fixed(n) if known.within(0, *n as i128 - 1)) {
            continue;
        }
        // a comparison with the size, that LLVM folds when it can show it true; the call, which ends the program, only when it is false
        let which = constant_before(rw, op, k as i128, index_ty);
        let site = site_before(rw, op);
        let ok = compare(rw, op, "ult", index, size);
        trap_unless(rw, op, ok, |rw, bad| {
            let call = rw.create_at_end(bad, OpSpec::new("func.call").operands(&[index, size, which, site]).attr("callee", sym));
            rw.editor.copy_name_span(call, op);
        });
    }
    // (the lowering that follows turns the access into a `ptr` one, which `check-accesses` asks about when the code is built)
    if indices_only {
        mark(rw, op);
        return Some(());
    }
    // the element, as an address
    if plain {
        if let Ok(bytes) = crate::vm::memory::size_of(rw.module(), rw.ctx(), elem) {
            let ptr = rw.ctx().intern_type(Type::Ptr);
            let i64t = rw.ctx().intern_type(Type::Integer(64));
            // row-major: ((i0 * s1 + i1) * s2 + i2) …
            let mut linear: Option<ValueId> = None;
            for (k, &i) in indices.iter().enumerate() {
                linear = Some(match linear {
                    None => i,
                    Some(acc) => {
                        let scaled = rw.create_before(op, OpSpec::new("arith.muli").operands(&[acc, sizes[k]]).result(index_ty));
                        let sum = rw.create_before(op, OpSpec::new("arith.addi").operands(&[rw.results(scaled)[0], i]).result(index_ty));
                        rw.results(sum)[0]
                    }
                });
            }
            let base = rw.create_before(op, OpSpec::new("ptr.from_memref").operand(buffer).result(ptr));
            let base = rw.results(base)[0];
            let address = match linear {
                Some(n) => {
                    let elem_attr = rw.ctx().intern_attr(AttrValue::Type(elem, TokenSpanIndex::INVALID));
                    let made = rw.create_before(op, OpSpec::new("ptr.offset").operands(&[base, n]).result(ptr).attr("elem", elem_attr));
                    rw.results(made)[0]
                }
                None => base,
            };
            let len = constant_before(rw, op, bytes as i128, i64t);
            let flag = constant_before(rw, op, i128::from(write), i64t);
            let check = symbol(rw, CHECK);
            let site = site_before(rw, op);
            let call = rw.create_before(op, OpSpec::new("func.call").operands(&[address, len, flag, site]).attr("callee", check));
            rw.editor.copy_name_span(call, op);
        }
    }
    mark(rw, op);
    Some(())
}

/// A call of a function with no body in the program (a C function, the host's): the blocks it is given may be written there, so before it they are
/// told to the runtime as given away.
fn escape_blocks(rw: &mut Rw<'_, '_>, op: OpId) -> Option<()> {
    if rw.m().attr(op, DONE).is_some() {
        return None;
    }
    let AttrValue::SymbolRef(path, _) = rw.m().attr(op, "callee")? else { return None };
    let name = rw.module().get_ident(*path.last()?).to_owned();
    if [CHECK, INDEX, ESCAPE, BOUNDS].contains(&name.as_str()) || crate::vm::heap::is_heap_function(&name) || name == "memcpy" {
        return None;
    }
    // declared with no body: C wrote there; a function of the program: the blocks this function owns, whose accesses here need no question, may have been
    // written without being told
    let module = rw.module();
    let function = module
        .block_ops(module.module_block())
        .find(|&f| module.get_string(module.op(f).name) == "func.func" && module.op(f).sym_name.is_valid() && module.get_ident(module.op(f).sym_name) == name);
    let bodyless = function.is_none_or(|f| module.op(f).regions.iter().all(|&r| module.region(r).blocks.is_empty()));
    let at = module.op(op).parent;
    let pointers: Vec<ValueId> = module
        .op(op)
        .operands
        .iter()
        .map(|o| o.value)
        .filter(|&v| matches!(rw.ctx().get_type(rw.module().value(v).ty.base()), Some(Type::Ptr)))
        .filter(|&v| bodyless || root_of(rw, v, at).is_some_and(|(root, _)| own_block(rw, root).is_some()))
        .collect();
    if pointers.is_empty() {
        return None;
    }
    let sym = symbol(rw, ESCAPE);
    for p in pointers {
        let call = rw.create_before(op, OpSpec::new("func.call").operand(p).attr("callee", sym));
        rw.editor.copy_name_span(call, op);
    }
    mark(rw, op);
    Some(())
}

pub fn check_accesses() -> PatternPass {
    let mut set = PatternSet::new();
    set.on("ptr.load").named("check-load").run(|rw, op| check_pointer(rw, op, false));
    set.on("ptr.store").named("check-store").run(|rw, op| check_pointer(rw, op, true));
    set.on("memref.load").named("check-buffer-load").run(|rw, op| check_buffer(rw, op, false, false));
    set.on("memref.store").named("check-buffer-store").run(|rw, op| check_buffer(rw, op, true, false));
    set.on("func.call").named("check-escape").run(escape_blocks);
    PatternPass::new("check-accesses", set).with_config(GreedyConfig { reseed: false, erase_trivially_dead: false, ..GreedyConfig::default() })
}

/// `check-indices`: only the test of each `memref` index against the shape (what `check-accesses` does first for a `memref` access), for a module that is
/// about to be lowered for the VM: the lowering turns the access into a `ptr` one, where the index and the shape are no longer known, so the test is put in
/// first and goes through the lowering as code. The module must declare `__internal_dark_index` (`vm::heap::RUNTIME_DECLARATIONS` has it); without it nothing is
/// done.
pub fn check_indices() -> PatternPass {
    let mut set = PatternSet::new();
    set.on("memref.load").named("check-index-load").run(|rw, op| declared(rw, INDEX).then(|| check_buffer(rw, op, false, true)).flatten());
    set.on("memref.store").named("check-index-store").run(|rw, op| declared(rw, INDEX).then(|| check_buffer(rw, op, true, true)).flatten());
    PatternPass::new("check-indices", set).with_config(GreedyConfig { reseed: false, erase_trivially_dead: false, ..GreedyConfig::default() })
}

/// Whether the module declares (or defines) a function called `name`.
fn declared(rw: &Rw<'_, '_>, name: &str) -> bool {
    let module = rw.module();
    module.block_ops(module.module_block()).any(|o| module.op(o).sym_name.is_valid() && module.get_ident(module.op(o).sym_name) == name)
}
