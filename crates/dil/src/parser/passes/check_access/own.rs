//! Blocks that are the function's own: a `malloc`, `alloca` or `memref.alloc` of this function that nothing but accesses, offsets and calls that may free
//! it touch. What the function proves about them (an access inside the block, the block still there) decides whether an access needs a question.

use super::*;

/// A block the function made and has not given away: where it came from, how big it is, and what can end it.
pub(super) struct Owned {
    /// The size in bytes when it is a constant (0 when it is not: see `dynamic`).
    pub(super) size: i128,
    /// The value the size is, when the function made the block with a size it computes (the same on every use: it is the operand of the call that made it).
    pub(super) dynamic: Option<ValueId>,
    /// The ops after which the block may be gone: a `free` of it, a call it is given to, a `memref.dealloc`.
    pub(super) kills: Vec<OpId>,
}

/// The block `address` is in and the offsets in bytes into it that the access can have, when the function made the block with a constant size.
pub(super) fn root_of(
    rw: &Rw<'_, '_>,
    address: ValueId,
    at: BlockId,
) -> Option<(ValueId, Interval)> {
    let mut offset = Interval::exact(0);
    let mut cur = address;
    for _ in 0..8 {
        let op = def_op(rw, cur)?;
        match rw.m().name(op) {
            "llvm.getelementptr" => {
                // (a part of an aggregate is not an offset this follows)
                if rw.module().op(op).operands.len() != 2 {
                    return Some((cur, offset));
                }
                let AttrValue::Type(elem, _) = rw.m().attr(op, "elem_type")? else {
                    return None;
                };
                let size = crate::vm::memory::size_of(rw.module(), rw.ctx(), *elem).ok()? as i128;
                let (base, index) = (
                    rw.module().op(op).operands[0].value,
                    rw.module().op(op).operands[1].value,
                );
                let i = interval(rw, index, at, 0);
                offset = Interval {
                    lo: offset.lo.zip(i.lo).map(|(o, i)| o + i * size),
                    hi: offset.hi.zip(i.hi).map(|(o, i)| o + i * size),
                };
                cur = base;
            }
            _ => return Some((cur, offset)),
        }
    }
    None
}

/// The block that `root` is, if it is one the function made with a constant size and keeps to itself.
pub(super) fn own_block(rw: &Rw<'_, '_>, root: ValueId) -> Option<Owned> {
    let op = def_op(rw, root)?;
    let sized = match rw.m().name(op) {
        "llvm.alloca" => rw.module().op(op).operands.first()?.value,
        "func.call" => {
            let AttrValue::SymbolRef(path, _) = rw.m().attr(op, "callee")? else {
                return None;
            };
            if rw.module().get_ident(*path.last()?) != "malloc" {
                return None;
            }
            rw.module().op(op).operands.first()?.value
        }
        _ => return None,
    };
    let (size, dynamic) = match constant(rw, sized) {
        Some(n) => (n, None),
        // (an index: the size of a block is one)
        None if matches!(
            rw.ctx().get_type(rw.module().value(sized).ty.base()),
            Some(Type::Index)
        ) =>
        {
            (0, Some(sized))
        }
        None => return None,
    };
    let is_stack = rw.m().name(op) == "llvm.alloca";
    // every use of the block, and of the addresses made from it, must be an access, an offset, or a call that may free it
    let mut kills = Vec::new();
    let mut work = vec![root];
    let mut seen: AHashSet<ValueId> = AHashSet::new();
    while let Some(v) = work.pop() {
        if !seen.insert(v) {
            continue;
        }
        for user in rw.user_ops(v) {
            let operands: Vec<ValueId> = rw
                .module()
                .op(user)
                .operands
                .iter()
                .map(|u| u.value)
                .collect();
            match rw.m().name(user) {
                "llvm.getelementptr" if operands.first() == Some(&v) => work.push(rw.results(user)[0]),
                "llvm.load" => {}
                "llvm.store" if operands.get(1) == Some(&v) && operands.first() != Some(&v) => {}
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
    Some(Owned {
        size,
        dynamic,
        kills,
    })
}

/// Whether `buffer` is a `memref.alloc` of this function that nothing but loads, stores and `memref.dealloc` touch, and that no dealloc can have ended before
/// `op`; the runtime is told, once, right after the alloc, that the bytes of the block are not followed (the accesses that need no question do not say which
/// bytes they wrote).
pub(super) fn own_memref(rw: &mut Rw<'_, '_>, buffer: ValueId, op: OpId) -> bool {
    let Some(alloc) = def_op(rw, buffer).filter(|&a| rw.m().name(a) == "memref.alloc") else {
        return false;
    };
    let mut kills = Vec::new();
    for user in rw.user_ops(buffer) {
        let operands: Vec<ValueId> = rw
            .module()
            .op(user)
            .operands
            .iter()
            .map(|u| u.value)
            .collect();
        match rw.m().name(user) {
            name @ ("memref.load" | "memref.store") => {
                let (at, first) = if name == "memref.load" {
                    (0, 1)
                } else {
                    (1, 2)
                };
                if operands.get(at) != Some(&buffer)
                    || (name == "memref.store" && operands.first() == Some(&buffer))
                {
                    return false;
                }
                // every access of the buffer must be one the shape contains: a buffer with an access that is still asked about keeps the questions for all (they
                // are what tell it which bytes were written)
                let Some(Type::Memref { dims, .. }) = rw
                    .ctx()
                    .get_type(rw.module().value(buffer).ty.base())
                    .cloned()
                else {
                    return false;
                };
                let block = rw.module().op(user).parent;
                for (index, dim) in operands[first..].iter().zip(&dims) {
                    if !matches!(dim, Dim::Fixed(n) if interval(rw, *index, block, 0).within(0, *n as i128 - 1))
                    {
                        return false;
                    }
                }
            }
            "memref.dealloc" => kills.push(user),
            "memref.extract_aligned_pointer_as_index" => {
                // the pass's own: the address handed to its questions
                if !is_buffer_address(rw, user) {
                    return false;
                }
            }
            _ => return false,
        }
    }
    if kills.iter().any(|&k| k == op || runs_after(rw, k, op)) {
        return false;
    }
    let told = rw.user_ops(buffer).into_iter().any(|u| {
        rw.m().name(u) == "memref.extract_aligned_pointer_as_index"
            && rw.results(u).iter().any(|&r| {
                rw.user_ops(r).into_iter().any(|cast| {
                    rw.results(cast).iter().any(|&a| {
                        rw.user_ops(a).into_iter().any(|c| matches!(rw.m().attr(c, "callee"), Some(AttrValue::SymbolRef(path, _)) if path.last().is_some_and(|id| rw.module().get_ident(*id) == ESCAPE)))
                    })
                })
            })
    });
    if !told && rw.module().op(alloc).next.is_valid() {
        let ptr = rw.ctx().intern_type(Type::Ptr);
        let next = rw.module().op(alloc).next;
        let Some(address_value) = crate::parser::dialects::memref::address_of(rw, next, buffer, ptr) else {
            return false;
        };
        let sym = symbol(rw, ESCAPE);
        let call = rw.create_before(
            next,
            OpSpec::new("func.call")
                .operand(address_value)
                .attr("callee", sym),
        );
        rw.editor.copy_name_span(call, alloc);
    }
    true
}

/// Tells the runtime, right after the call that made the block `root`, that its bytes are not followed (as for a block given to C): the accesses that need no
/// question do not say which bytes they wrote.
pub(super) fn forget_writes(rw: &mut Rw<'_, '_>, root: ValueId) {
    let Some(made) = def_op(rw, root).filter(|&o| rw.m().name(o) == "func.call") else {
        return;
    };
    let already = rw.user_ops(root).into_iter().any(|u| {
        matches!(rw.m().attr(u, "callee"), Some(AttrValue::SymbolRef(path, _)) if path.last().is_some_and(|id| rw.module().get_ident(*id) == ESCAPE))
    });
    if already || !rw.module().op(made).next.is_valid() {
        return;
    }
    let sym = symbol(rw, ESCAPE);
    let call = rw.create_after(
        made,
        OpSpec::new("func.call").operand(root).attr("callee", sym),
    );
    rw.editor.copy_name_span(call, made);
}

/// Whether the access at `op` through `address` (of `bytes`) is inside a block the function made and still has.
pub(super) fn proven(rw: &Rw<'_, '_>, op: OpId, address: ValueId, bytes: i128) -> bool {
    let at = rw.module().op(op).parent;
    let Some((root, offset)) = root_of(rw, address, at) else {
        return false;
    };
    let Some(block) = own_block(rw, root) else {
        return false;
    };
    if block.dynamic.is_some() || !offset.within(0, block.size - bytes) {
        return false;
    }
    // the block is still there: nothing that may end it can have run before the access
    !block
        .kills
        .iter()
        .any(|&k| k == op || runs_after(rw, k, op))
}

/// Whether the same question was asked earlier in the same block, with no call between (a call may free the block): the check depends on the address and the
/// state of the block, and nothing has changed, so asking again says the same.
pub(super) fn already_asked(
    rw: &Rw<'_, '_>,
    op: OpId,
    callee: &str,
    first_arg: ValueId,
    covers: impl Fn(&Rw<'_, '_>, OpId) -> bool,
) -> bool {
    let mut at = rw.module().op(op).prev;
    let mut block = rw.module().op(op).parent;
    for _ in 0..48 {
        if !at.is_valid() {
            // the start of the block: on into the block that alone leads to it (an index test cuts a block in two, and nothing runs between)
            let preds = incoming(rw, block);
            let [(before, terminator, _, _)] = preds.as_slice() else {
                return false;
            };
            if *before == block || rw.m().name(*terminator) != "cf.cond_br" {
                return false;
            }
            block = *before;
            at = rw.module().op(*terminator).prev;
            continue;
        }
        if rw.m().name(at) == "func.call" {
            let Some(AttrValue::SymbolRef(path, _)) = rw.m().attr(at, "callee") else {
                return false;
            };
            let Some(id) = path.last() else { return false };
            let name = rw.module().get_ident(*id);
            if name == callee {
                if rw
                    .module()
                    .op(at)
                    .operands
                    .first()
                    .is_some_and(|u| same_value(rw, u.value, first_arg, 6))
                    && covers(rw, at)
                {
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
pub(super) fn drop_later(
    rw: &mut Rw<'_, '_>,
    op: OpId,
    callee: &str,
    first_arg: ValueId,
    covers: impl Fn(&Rw<'_, '_>, OpId) -> bool,
) {
    let mut at = rw.module().op(op).next;
    let mut found = Vec::new();
    for _ in 0..48 {
        if !at.is_valid() {
            break;
        }
        if rw.m().name(at) == "func.call" {
            let Some(AttrValue::SymbolRef(path, _)) = rw.m().attr(at, "callee") else {
                break;
            };
            let name = rw.module().get_ident(*path.last().expect("a name"));
            if name == callee {
                if rw.module().op(at).operands.first().map(|u| u.value) == Some(first_arg)
                    && covers(rw, at)
                {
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

/// What the access at `op` through `address` is, to the question of whether it needs one.
pub(super) enum Place {
    /// Inside a block the function made and still has: no question.
    Proven,
    /// In a block the function made and still has, of a size it knows, but at an offset that is not known to be inside: a comparison with the size, that LLVM
    /// can fold, and the question only when it fails. `offset` is the bytes from the start (the pieces to add), `limit` the first offset that is too far.
    Sized {
        root: ValueId,
        terms: Vec<(ValueId, i128)>,
        limit: i128,
    },
    /// In a block the function made and still has, of a size it computes (a value, the same at every use): two comparisons with it, and the question only when
    /// one fails. `terms` are the pieces of the offset in bytes (none: the start of the block).
    Dynamic {
        root: ValueId,
        terms: Vec<(ValueId, i128)>,
        size: ValueId,
    },
    /// Anything else: the question.
    Unknown,
}

pub(super) fn place(rw: &Rw<'_, '_>, op: OpId, address: ValueId, bytes: i128) -> Place {
    let at = rw.module().op(op).parent;
    // the chain of offsets from the root
    let mut terms: Vec<(ValueId, i128)> = Vec::new();
    let mut cur = address;
    for _ in 0..8 {
        let Some(def) = def_op(rw, cur) else {
            return Place::Unknown;
        };
        if rw.m().name(def) != "llvm.getelementptr" {
            break;
        }
        if rw.module().op(def).operands.len() != 2 {
            return Place::Unknown;
        }
        let Some(AttrValue::Type(elem, _)) = rw.m().attr(def, "elem_type") else {
            return Place::Unknown;
        };
        let Ok(size) = crate::vm::memory::size_of(rw.module(), rw.ctx(), *elem) else {
            return Place::Unknown;
        };
        terms.push((rw.module().op(def).operands[1].value, size as i128));
        cur = rw.module().op(def).operands[0].value;
    }
    let Some(block) = own_block(rw, cur) else {
        return Place::Unknown;
    };
    // the block must still be there
    if block
        .kills
        .iter()
        .any(|&k| k == op || runs_after(rw, k, op))
    {
        return Place::Unknown;
    }
    if let Some(size) = block.dynamic {
        return Place::Dynamic {
            root: cur,
            terms,
            size,
        };
    }
    let mut offset = Interval::exact(0);
    for (index, size) in &terms {
        let i = interval(rw, *index, at, 0);
        offset = Interval {
            lo: offset.lo.zip(i.lo).map(|(o, i)| o + i * size),
            hi: offset.hi.zip(i.hi).map(|(o, i)| o + i * size),
        };
    }
    if offset.within(0, block.size - bytes) {
        return Place::Proven;
    }
    if block.size - bytes >= 0 && !terms.is_empty() {
        return Place::Sized {
            root: cur,
            terms,
            limit: block.size - bytes + 1,
        };
    }
    Place::Unknown
}

/// The pass's own address of a buffer: the aligned pointer made an address, which only its questions and offsets use.
fn is_buffer_address(rw: &Rw<'_, '_>, aligned: OpId) -> bool {
    rw.results(aligned).iter().all(|&r| {
        rw.user_ops(r).into_iter().all(|cast| {
            rw.m().name(cast) == "llvm.inttoptr"
                && rw.results(cast).iter().all(|&a| {
                    rw.user_ops(a)
                        .into_iter()
                        .all(|u| is_check_call(rw, u) || rw.m().name(u) == "llvm.getelementptr")
                })
        })
    })
}
