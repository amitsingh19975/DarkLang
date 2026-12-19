//! Thread boundaries: a function that says `@semantics(spawns_thread)` hands its caller's context to another thread, so the allocator in
//! that context (and its temp allocator, which the thread keeps) must be `Send` and `Sync` (`regions.md`, section 7.1).
//!
//! The requirement is carried up the call graph to where the allocator's type is known. Each function has a summary ([`Needs`]): whether
//! the allocator of the context it is called with must be shareable, and which of its parameters must be (a `Dyn` it puts in the context).
//! A call that meets a need checks it: against the vtable of the handle that was assigned, or, when the handle is a parameter or the
//! context is the caller's own, by passing the need on. What is never known (an indirect call, a handle out of a data structure) is left to
//! the run-time check.
//!
//! The context is a pointer kept in a slot, and every assignment to it makes a copy, so "the allocator at this call" is found by following
//! the stores that dominate it: the slot's last one gives the context object, and that object's last one gives the handle or the context it
//! was copied from. The handle's vtable is a constant global whose fourth word holds the `Send` / `Sync` bits.

use super::*;
use crate::parser::{
    analysis::DominanceInfo, dialects::llvm::memory::global_data, ir::value::ValueDef, passes::devirt::gep_const_byte_offset,
};
use dark_lang_common::value_store::IdentifierId;

/// The vtable header word with the thread-safety bits, and the bits (the front end's `VTABLE_SLOT_FLAGS`, `VTABLE_FLAG_SEND | _SYNC`).
const FLAGS_WORD: usize = 3;
const SEND_AND_SYNC: u8 = 0b11;

/// The allocators a thread is handed with the context: each one's name in `Context` and its byte offset there (`allocator` is first, and a
/// `Dyn` is two pointers).
const HANDLES: [(&str, usize); 2] = [("allocator", 0), ("tempAllocator", 16)];

/// What a function asks of its caller for the threads it starts, itself or through what it calls.
#[derive(Clone, Default, PartialEq, Eq)]
pub(super) struct Needs {
    /// The allocators of the context it is called with that must be shareable (one for each of [`HANDLES`]).
    context: [bool; 2],
    /// The parameters (handles it assigns to the context) that must be.
    params: Vec<usize>,
}

/// Where a handle, or the allocator of a context, comes from.
enum Source {
    /// A vtable that is known, assigned by this store (when it is the context's).
    Vtable(IdentifierId, Option<OpId>),
    /// The function's parameter.
    Param(usize),
    /// The context the function was called with.
    Incoming,
    Unknown,
}

/// A context object: one of the function's own stack slots, or the one it was passed.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Object {
    Local(ValueId),
    Incoming,
}

struct Boundary<'c, 'a> {
    c: &'c Checks<'a>,
    ops: Vec<OpId>,
    params: Vec<ValueId>,
    /// The position of the context among the parameters, when it takes one.
    context_param: Option<usize>,
    dom: DominanceInfo,
}

impl<'c, 'a> Boundary<'c, 'a> {
    fn new(c: &'c Checks<'a>, f: OpId) -> Option<Self> {
        let module = c.module;
        let entry = *module.region(*module.op(f).regions.first()?).blocks.first()?;
        let params = module.block(entry).args.to_vec();
        let context_param = Matchers::new(module, c.ctx).attr(f, "context_param").and_then(|_| params.len().checked_sub(1));
        Some(Self { c, ops: ops_under(module, f), params, context_param, dom: DominanceInfo::default() })
    }

    fn name(&self, op: OpId) -> &str {
        self.c.module.get_string(self.c.module.op(op).name)
    }

    fn def_op(&self, v: ValueId) -> Option<OpId> {
        match self.c.module.value(v).def {
            ValueDef::OpResult { op } => Some(op),
            _ => None,
        }
    }

    /// The last store into the memory `is_into` accepts that dominates `user`.
    fn last_store(&self, user: OpId, is_into: impl Fn(ValueId) -> bool) -> Option<(OpId, ValueId)> {
        let module = self.c.module;
        self.ops.iter().rev().find_map(|&op| {
            if self.name(op) != "llvm.store" {
                return None;
            }
            let d = module.op(op);
            let (value, into) = (d.operands.first()?.value, d.operands.get(1)?.value);
            (self.dom.properly_dominates(module, op, user) && is_into(into)).then_some((op, value))
        })
    }

    /// The context object the pointer `v` is.
    fn context_object(&self, v: ValueId, depth: u32) -> Option<Object> {
        if depth > 16 {
            return None;
        }
        let Some(op) = self.def_op(v) else {
            let at = self.params.iter().position(|&p| p == v)?;
            return (Some(at) == self.context_param).then_some(Object::Incoming);
        };
        match self.name(op) {
            "llvm.alloca" => Some(Object::Local(v)),
            "llvm.load" => {
                let slot = self.c.module.op(op).operands.first()?.value;
                let (_, stored) = self.last_store(op, |into| into == slot)?;
                self.context_object(stored, depth + 1)
            }
            // `currentContext(p)`: hands back its argument
            "func.call" => {
                let callee = self.c.callee_op(op)?;
                let at = self.c.returns_param(callee)?;
                let arg = self.c.module.op(op).operands.get(at)?.value;
                self.context_object(arg, depth + 1)
            }
            _ => None,
        }
    }

    /// The handle the value `h` is: a vtable it was made with, or a parameter.
    fn handle(&self, h: ValueId, depth: u32) -> Source {
        if let Some(at) = self.params.iter().position(|&p| p == h) {
            return Source::Param(at);
        }
        if let Some(op) = self.def_op(h)
            && self.name(op) == "llvm.load"
            && depth < 8
        {
            let Some(slot) = self.c.module.op(op).operands.first().map(|u| u.value) else { return Source::Unknown };
            return match self.last_store(op, |into| into == slot) {
                Some((_, stored)) => self.handle(stored, depth + 1),
                None => Source::Unknown,
            };
        }
        self.vtable_of(h, 0).map_or(Source::Unknown, |vt| Source::Vtable(vt, None))
    }

    /// Where the pointer `p` points in a context object: the object, and the offset of the field.
    fn place(&self, p: ValueId) -> Option<(Object, usize)> {
        if let Some(op) = self.def_op(p)
            && self.name(op) == "llvm.getelementptr"
        {
            let base = self.c.module.op(op).operands.first()?.value;
            let offset = usize::try_from(gep_const_byte_offset(self.c.module, self.c.ctx, op)?).ok()?;
            return Some((self.context_object(base, 0)?, offset));
        }
        Some((self.context_object(p, 0)?, 0))
    }

    /// The handle in the field at `offset` of the context object `object`, as it is at `user`.
    fn allocator(&self, object: Object, offset: usize, user: OpId, depth: u32) -> Source {
        let Object::Local(slot) = object else { return Source::Incoming };
        if depth > 16 {
            return Source::Unknown;
        }
        let module = self.c.module;
        // the last thing stored there: a handle in the field, or a whole context over the object
        let into_field = |into| {
            self.place(into).is_some_and(|(o, at)| {
                o == Object::Local(slot)
                    && (at == offset || (at == 0 && !self.c.is_dyn_handle(self.stored_ty(into))))
            })
        };
        let Some((store, value)) = self.last_store(user, into_field) else { return Source::Unknown };
        if self.c.is_dyn_handle(module.value(value).ty) {
            return match self.handle(value, 0) {
                Source::Vtable(vt, _) => Source::Vtable(vt, Some(store)),
                other => other,
            };
        }
        // a copy of another context (`fork(current, ..)`, `context = other`): its allocator, as it was then
        let Some(made) = self.def_op(value) else { return Source::Unknown };
        let from = match self.name(made) {
            "func.call" | "llvm.load" => module.op(made).operands.first().and_then(|u| self.context_object(u.value, 0)),
            _ => None,
        };
        match from {
            Some(from) => self.allocator(from, offset, made, depth + 1),
            None => Source::Unknown,
        }
    }

    /// The type of what a store through `into` writes (the handle or the context it was given).
    fn stored_ty(&self, into: ValueId) -> TypeId {
        let module = self.c.module;
        self.ops
            .iter()
            .find_map(|&op| {
                let d = module.op(op);
                (self.name(op) == "llvm.store" && d.operands.get(1).is_some_and(|u| u.value == into))
                    .then(|| module.value(d.operands[0].value).ty)
            })
            .unwrap_or(module.value(into).ty)
    }

    /// The vtable global the handle `h` was made with: a `struct.make` of an `addressof`, or a constructor that returns one.
    fn vtable_of(&self, h: ValueId, depth: u32) -> Option<IdentifierId> {
        let module = self.c.module;
        let op = self.def_op(h)?;
        match self.name(op) {
            "struct.make" => {
                let vtable = module.op(op).operands.get(1)?.value;
                let address = self.def_op(vtable)?;
                if self.name(address) != "llvm.mlir.addressof" {
                    return None;
                }
                match Matchers::new(module, self.c.ctx).attr(address, "global_name")? {
                    AttrValue::SymbolRef(path, _) => path.last().copied(),
                    _ => None,
                }
            }
            "func.call" if depth < 4 => {
                let callee = self.c.callee_op(op)?;
                let mut found = None;
                for ret in ops_under(module, callee) {
                    if self.name(ret) != "func.return" {
                        continue;
                    }
                    let one = self.vtable_of(module.op(ret).operands.first()?.value, depth + 1)?;
                    if found.is_some_and(|f| f != one) {
                        return None;
                    }
                    found = Some(one);
                }
                found
            }
            _ => None,
        }
    }

    /// Whether the type behind the vtable `sym` is `Send` and `Sync`; `None` when the word cannot be read as flags.
    fn shareable(&self, sym: IdentifierId) -> Option<bool> {
        let module = self.c.module;
        let global = module.block_ops(module.module_block()).into_iter().find(|&op| {
            self.name(op) == "llvm.mlir.global" && module.op(op).sym_name == sym
        })?;
        Matchers::new(module, self.c.ctx).attr(global, "vtable_trait")?;
        let data = global_data(self.c.ctx, module, global).ok()?;
        // every header word is pointer sized: size, align, type info, flags
        let word = std::mem::size_of::<u64>();
        let at = FLAGS_WORD * word;
        // (a vtable whose words were renumbered has an address here)
        if data.relocs.iter().any(|(offset, _, _)| *offset == at) {
            return None;
        }
        data.bytes.get(at).map(|b| b & SEND_AND_SYNC == SEND_AND_SYNC)
    }
}

impl Checks<'_> {
    /// Whether `f` says it starts a thread with its caller's context.
    fn is_boundary(&self, f: OpId) -> bool {
        match Matchers::new(self.module, self.ctx).attr(f, "semantics") {
            Some(AttrValue::Str(s, _)) => self.module.get_string(*s).split(',').any(|w| w == "spawns_thread"),
            _ => false,
        }
    }

    /// What `f` needs of its caller, and what is wrong inside it: each with the call that needs it and, where the context was given the
    /// allocator, the store that gave it and which field of the context it is.
    fn boundary(&self, f: OpId) -> (Needs, Vec<(OpId, Option<OpId>, Option<usize>)>) {
        let mut needs = Needs::default();
        let mut wrong = Vec::new();
        if self.is_boundary(f) {
            needs.context = [true; 2];
            return (needs, wrong);
        }
        let module = self.module;
        let calls: Vec<(OpId, Needs)> = ops_under(module, f)
            .into_iter()
            .filter(|&op| module.get_string(module.op(op).name) == "func.call")
            .filter_map(|op| {
                let asked = self.needs(self.callee_op(op)?);
                (asked != Needs::default()).then_some((op, asked))
            })
            .collect();
        if calls.is_empty() {
            return (needs, wrong);
        }
        let Some(b) = Boundary::new(self, f) else { return (needs, wrong) };
        for (call, asked) in calls {
            // `field`: which of the context's handles this is, none for a handle passed as an argument
            let mut meet = |source: Source, field: Option<usize>| match source {
                Source::Vtable(vt, store) if b.shareable(vt) == Some(false) => wrong.push((call, store, field)),
                Source::Param(at) if Some(at) != b.context_param && !needs.params.contains(&at) => needs.params.push(at),
                Source::Incoming => needs.context[field.unwrap_or(0)] = true,
                _ => {}
            };
            if asked.context != [false; 2]
                && let Some(context) = self.context_operand(call).and_then(|i| module.op(call).operands.get(i))
                && let Some(object) = b.context_object(context.value, 0)
            {
                for (field, &(_, offset)) in HANDLES.iter().enumerate() {
                    if asked.context[field] {
                        meet(b.allocator(object, offset, call, 0), Some(field));
                    }
                }
            }
            for &param in &asked.params {
                if let Some(arg) = module.op(call).operands.get(param) {
                    meet(b.handle(arg.value, 0), None);
                }
            }
        }
        (needs, wrong)
    }

    /// The summary of `f`, computed once. A function that is being computed (recursion) asks nothing yet.
    fn needs(&self, f: OpId) -> Needs {
        if let Some(found) = self.needs.borrow().get(&f) {
            return found.clone();
        }
        self.needs.borrow_mut().insert(f, Needs::default());
        let found = self.boundary(f).0;
        self.needs.borrow_mut().insert(f, found.clone());
        found
    }

    pub(super) fn check_thread_boundary(&self, f: OpId, out: &mut Vec<rep::Report>) {
        for (call, given, field) in self.boundary(f).1 {
            let name = field.map_or("allocator", |i| HANDLES[i].0);
            let mut r = report(rep::Kind::ContextNotThreadSafe { field: name }, PassLoc::Op(call));
            if let Some(given) = given {
                r.labels.push((rep::Role::ContextSet, PassLoc::Op(given)));
            }
            out.push(r);
        }
    }
}
