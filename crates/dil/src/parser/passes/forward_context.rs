//! `forward-context`: a handle read back from a context object is the handle that was stored there, whatever was called in between.
//!
//! `context.allocator = a.asDyn(Allocator)` stores the handle into the block's own context, a stack slot whose address every call is
//! passed. Nothing general can forward the store to a later load across those calls, so `devirt` never sees which allocator it is. The
//! language says more: an assignment to `context` makes a copy of its own, so **a call never changes the context it is passed**.
//!
//! A search of the chain of user data (`context.user.find`) whose link was made in the same function reads the value from that link.
//!
//! A load is forwarded only when every use of the context object is one that cannot write it (a load, a copy from it, being passed as
//! the context) and every write to the field comes before the load on every path.

use ahash::{AHashMap, AHashSet};
use dark_lang_common::value_store::IdentifierId;

use crate::parser::{
    analysis::DominanceInfo,
    ir::{
        attr::AttrValue,
        context::Context,
        ids::{OpId, ValueId},
        module::Module,
        value::ValueDef,
        walk::ops_under,
    },
    pass::{Effect, Pass, PassCx, PassResult},
    passes::threads::Threads,
};

/// One function, as far as its context objects go.
pub(crate) struct Objects<'t, 'a> {
    threads: &'t Threads<'a>,
    module: &'a Module,
    pub(crate) ops: Vec<OpId>,
    pub(crate) dom: DominanceInfo,
    /// The context parameter of the function, when it takes one: the object its caller owns.
    pub(crate) incoming: Option<ValueId>,
    /// Every pointer into a context object: which object (its `alloca`), and at what offset.
    pub(crate) places: AHashMap<ValueId, (ValueId, usize)>,
    /// The objects something might write behind our back: nothing is forwarded from them.
    pub(crate) escaped: AHashSet<ValueId>,
}

impl<'a> Objects<'_, 'a> {
    fn name(&self, op: OpId) -> &'a str {
        self.module.get_string(self.module.op(op).name)
    }

    fn def_op(&self, v: ValueId) -> Option<OpId> {
        match self.module.value(v).def {
            ValueDef::OpResult { op } => Some(op),
            _ => None,
        }
    }

    /// The value of the last `llvm.store` into the slot `slot` that dominates `user`.
    fn stored_in(&self, slot: ValueId, user: OpId) -> Option<ValueId> {
        self.ops.iter().rev().find_map(|&op| {
            if self.name(op) != "llvm.store" {
                return None;
            }
            let d = self.module.op(op);
            (d.operands.get(1)?.value == slot && self.dom.properly_dominates(self.module, op, user))
                .then_some(d.operands.first()?.value)
        })
    }

    /// Where `p` points, when it is into a context object of this function.
    fn resolve(&self, p: ValueId, depth: u32) -> Option<(ValueId, usize)> {
        if depth > 16 {
            return None;
        }
        if self.incoming == Some(p) {
            return Some((p, 0));
        }
        // a block argument that one branch alone passes in (the inliner leaves a call's result like this)
        if let ValueDef::BlockArg { block, index } = self.module.value(p).def {
            let mut passed = self.ops.iter().flat_map(|&op| &self.module.op(op).successors).filter(|s| s.block == block);
            let (Some(one), None) = (passed.next(), passed.next()) else { return None };
            return self.resolve(one.args.get(index as usize)?.value, depth + 1);
        }
        let op = self.def_op(p)?;
        match self.name(op) {
            "llvm.alloca" => self.threads.is_context_alloca(op).then_some((p, 0)),
            "llvm.getelementptr" => {
                let (base, offset) = self.threads.field(p);
                if base == p {
                    return None;
                }
                let (object, at) = self.resolve(base, depth + 1)?;
                Some((object, at + offset))
            }
            "llvm.load" => {
                let slot = self.module.op(op).operands.first()?.value;
                self.resolve(self.stored_in(slot, op)?, depth + 1)
            }
            // `currentContext(p)`: hands back the pointer it was given
            "func.call" => {
                let arg = self.threads.returned_argument(op)?;
                self.resolve(arg, depth + 1)
            }
            _ => None,
        }
    }

    /// Whether operand `at` of the call `op` is where the callee writes its result (`rls`): a write like any other.
    pub(crate) fn is_result_slot(&self, op: OpId, at: usize) -> bool {
        let Some(callee) = self.threads.named(op, "callee") else { return false };
        at + self.threads.result_slots(callee) >= self.module.op(op).operands.len()
    }

    /// Whether some path runs `write` and later `user`. A write after it in its block, or on another branch, cannot be seen.
    pub(crate) fn may_come_before(&self, write: OpId, user: OpId) -> bool {
        if self.dom.properly_dominates(self.module, write, user) {
            return true;
        }
        let (from, to) = (self.module.op(write).parent, self.module.op(user).parent);
        let region = self.module.block(from).parent;
        // only the blocks of the function body say where control goes; a nested region may run again
        if region != self.module.block(to).parent || self.name(self.module.region(region).parent) != "func.func" {
            return true;
        }
        let mut seen = AHashSet::new();
        let mut todo = vec![from];
        while let Some(block) = todo.pop() {
            let Some(end) = self.module.block_ops(block).last() else { continue };
            for next in &self.module.op(end).successors {
                if next.block == to {
                    return true;
                }
                if seen.insert(next.block) {
                    todo.push(next.block);
                }
            }
        }
        false
    }

    /// Marks the objects used in a way that could write them.
    fn find_escapes(&mut self) {
        let mut escaped = AHashSet::new();
        for &op in &self.ops {
            let d = self.module.op(op);
            let name = self.name(op);
            let context = self.threads.context_argument(op);
            for (i, u) in d.operands.iter().enumerate() {
                let Some(&(object, _)) = self.places.get(&u.value) else { continue };
                let harmless = match name {
                    "llvm.load" | "llvm.getelementptr" => i == 0,
                    // a write we see (into it), or the pointer kept in a slot, which `resolve` follows
                    "llvm.store" => true,
                    "llvm.intr.memcpy" | "llvm.intr.memmove" => i < 2,
                    // passed as the context, which a callee never changes (not as a result slot, which it writes)
                    "dyn.call" | "func.call_indirect" => context == Some(u.value),
                    "func.call" => {
                        context == Some(u.value)
                            || self.threads.returned_argument(op) == Some(u.value)
                            || self.threads.reads_only(op, i)
                            || self.is_result_slot(op, i)
                    }
                    _ => false,
                };
                if !harmless {
                    escaped.insert(object);
                }
            }
        }
        self.escaped = escaped;
    }

    /// The handle at `offset` of the context object `object`, as a load at `user` would read it.
    pub(crate) fn handle(&self, object: ValueId, offset: usize, user: OpId, depth: u32) -> Option<ValueId> {
        if depth > 16 || self.escaped.contains(&object) {
            return None;
        }
        let mut last: Option<OpId> = None;
        for op in self.writes(object, offset) {
            if self.dom.properly_dominates(self.module, op, user) {
                if last.is_none_or(|l| self.dom.properly_dominates(self.module, l, op)) {
                    last = Some(op);
                }
            } else if self.may_come_before(op, user) {
                // a write that only some paths to the load make could be seen by it
                return None;
            }
        }
        let write = last?;
        let operands = &self.module.op(write).operands;
        match self.name(write) {
            "llvm.store" => {
                let value = operands[0].value;
                // a store to the field itself, or a handle at the start
                let field = self.places.get(&operands[1].value).is_some_and(|p| p.1 != 0);
                if field || self.threads.is_handle_ty(self.module.value(value).ty) {
                    return Some(value);
                }
                // a whole context stored over the object: a copy of another one
                let made = self.def_op(value)?;
                let source = match self.name(made) {
                    "llvm.load" | "func.call" => self.module.op(made).operands.first()?.value,
                    _ => return None,
                };
                let &(from, at) = self.places.get(&source)?;
                (at == 0).then(|| self.handle(from, offset, made, depth + 1))?
            }
            "llvm.intr.memcpy" => {
                let &(from, at) = self.places.get(&operands.get(1)?.value)?;
                (at == 0).then(|| self.handle(from, offset, write, depth + 1))?
            }
            _ => None,
        }
    }
}

/// The byte offset of the chain of user data in a context: after the two handles.
const USER: usize = 32;

/// The searches of `f` whose answer is a link made in `f`: each call, the view that link holds, and the function that reads a
/// view as the type searched for.
fn found_searches<'a>(threads: &Threads<'a>, module: &'a Module, f: OpId) -> Vec<(OpId, ValueId, &'a AttrValue)> {
    let calls: Vec<(OpId, IdentifierId, &'a AttrValue)> = ops_under(module, f)
        .into_iter()
        .filter(|&op| threads.name(op) == "func.call")
        .filter_map(|op| {
            let (ty, getter) = finder(threads, module, threads.named(op, "callee")?)?;
            Some((op, ty, getter))
        })
        .collect();
    if calls.is_empty() {
        return Vec::new();
    }
    let objects = Objects::of(threads, module, f);
    calls
        .into_iter()
        .filter_map(|(call, ty, getter)| {
            let link = module.op(call).operands.first()?.value;
            Some((call, objects.view_of(link, ty, call, 0)?, getter))
        })
        .collect()
}

/// For an instance of a search of the user data chain, the symbol of the type it looks for and the callee that reads a view as it.
fn finder<'a>(threads: &Threads<'a>, module: &'a Module, search: OpId) -> Option<(IdentifierId, &'a AttrValue)> {
    let (mut ty, mut getter) = (None, None);
    for op in ops_under(module, search) {
        if threads.name(op) != "func.call" {
            continue;
        }
        let Some(callee) = threads.named(op, "callee") else { continue };
        if threads.says(callee, "user_search") {
            ty = module.op(op).operands.first().and_then(|u| global_of(threads, module, u.value));
        } else if threads.says(callee, "view_get") {
            getter = threads.attr(op, "callee");
        }
    }
    Some((ty?, getter?))
}

/// The global `v` is the address of.
fn global_of(threads: &Threads<'_>, module: &Module, v: ValueId) -> Option<IdentifierId> {
    let ValueDef::OpResult { op } = module.value(v).def else { return None };
    if threads.name(op) != "llvm.mlir.addressof" {
        return None;
    }
    match threads.attr(op, "global_name")? {
        AttrValue::SymbolRef(path, _) => path.last().copied(),
        _ => None,
    }
}

impl Objects<'_, '_> {
    /// Whether the call `op` puts a link in front of a chain.
    fn links(&self, op: OpId) -> bool {
        self.threads.named(op, "callee").is_some_and(|c| self.threads.says(c, "user_with"))
    }

    /// The view the newest link of type `ty` holds, in the chain `link` points at as read at `user`.
    fn view_of(&self, link: ValueId, ty: IdentifierId, user: OpId, depth: u32) -> Option<ValueId> {
        if depth > 16 {
            return None;
        }
        let chain = match self.places.get(&link) {
            Some(&(object, USER)) => Ok(self.handle(object, USER, user, 0)?),
            // a local slot holding a chain: written once (by a store, or as the result of a link), and otherwise only read
            _ => {
                let mut writers = Vec::new();
                for &op in &self.ops {
                    for (i, u) in self.module.op(op).operands.iter().enumerate() {
                        if u.value != link {
                            continue;
                        }
                        match (self.name(op), i) {
                            ("llvm.load", 0) => {}
                            ("llvm.store", 1) => writers.push(op),
                            ("func.call", _) if self.is_result_slot(op, i) => writers.push(op),
                            ("func.call", 0) if self.links(op) => {}
                            ("func.call", _) if self.threads.reads_only(op, i) => {}
                            _ => return None,
                        }
                    }
                }
                let &[writer] = writers.as_slice() else { return None };
                if !self.dom.properly_dominates(self.module, writer, user) {
                    return None;
                }
                match self.name(writer) {
                    "llvm.store" => Ok(self.module.op(writer).operands.first()?.value),
                    _ => Err(writer),
                }
            }
        };
        let made = match chain {
            Ok(value) => self.def_op(value)?,
            Err(call) => call,
        };
        match self.name(made) {
            "llvm.load" => self.view_of(self.module.op(made).operands.first()?.value, ty, made, depth + 1),
            "func.call" if self.links(made) => {
                let operands = &self.module.op(made).operands;
                let (before, view) = (operands.first()?.value, operands.get(1)?.value);
                let pair = self.def_op(view).filter(|&d| self.name(d) == "struct.make")?;
                let held = global_of(self.threads, self.module, self.module.op(pair).operands.get(1)?.value)?;
                if held == ty { Some(view) } else { self.view_of(before, ty, made, depth + 1) }
            }
            _ => None,
        }
    }
}

/// `forward-context` (see the module documentation).
#[derive(Default, Clone, Copy)]
pub struct ForwardContextPass;

impl<'t, 'a> Objects<'t, 'a> {
    /// The context objects of `f`, with every pointer into one resolved and the ones that may be written unseen marked.
    pub(crate) fn of(threads: &'t Threads<'a>, module: &'a Module, f: OpId) -> Self {
        let incoming = module
            .op(f)
            .regions
            .first()
            .and_then(|&r| module.region(r).blocks.first().copied())
            .zip(threads.context_position(f))
            .and_then(|(b, at)| module.block(b).args.get(at).copied());
        let mut objects = Objects {
            threads,
            module,
            ops: ops_under(module, f),
            dom: DominanceInfo::default(),
            incoming,
            places: AHashMap::new(),
            escaped: AHashSet::new(),
        };
        let mut pointers: Vec<ValueId> = objects
            .ops
            .iter()
            .flat_map(|&op| module.op(op).results.iter().map(|&(r, _)| r))
            .filter(|&r| threads.is_pointer(r))
            .collect();
        pointers.extend(incoming);
        for p in pointers {
            if let Some(place) = objects.resolve(p, 0) {
                objects.places.insert(p, place);
            }
        }
        objects.find_escapes();
        objects
    }

    /// The writes into the context object `object` that may cover the field at `offset`.
    pub(crate) fn writes(&self, object: ValueId, offset: usize) -> impl Iterator<Item = OpId> + '_ {
        self.ops.iter().copied().filter(move |&op| {
            let name = self.name(op);
            if name == "func.call" {
                return self.module.op(op).operands.iter().enumerate().any(|(i, u)| {
                    self.is_result_slot(op, i) && self.places.get(&u.value).is_some_and(|&(o, at)| o == object && at <= offset)
                });
            }
            let into = match name {
                "llvm.store" => 1,
                "llvm.intr.memcpy" | "llvm.intr.memmove" | "llvm.intr.memset" => 0,
                _ => return false,
            };
            let Some(target) = self.module.op(op).operands.get(into) else { return false };
            let Some(&(o, at)) = self.places.get(&target.value) else { return false };
            if o != object {
                return false;
            }
            // a store of a handle writes its field only; anything else that starts at or before the field may cover it
            match name {
                "llvm.store" => {
                    let value = self.module.op(op).operands[0].value;
                    let is_handle = self.threads.is_handle_ty(self.module.value(value).ty);
                    at == offset || (at == 0 && !is_handle)
                }
                _ => at <= offset,
            }
        })
    }
}

/// The loads of `f` that read a handle that is known, with what each reads.
fn forwards<'a>(threads: &Threads<'a>, module: &'a Module, f: OpId) -> Vec<(OpId, ValueId)> {
    if !ops_under(module, f).iter().any(|&op| module.get_string(module.op(op).name) == "llvm.alloca" && threads.is_context_alloca(op)) {
        return Vec::new();
    }
    let objects = Objects::of(threads, module, f);
    objects
        .ops
        .iter()
        .copied()
        .filter(|&op| module.get_string(module.op(op).name) == "llvm.load")
        .filter_map(|op| {
            let d = module.op(op);
            let (&(result, _), pointer) = (d.results.first()?, d.operands.first()?.value);
            if !threads.is_handle_ty(module.value(result).ty) {
                return None;
            }
            let &(object, offset) = objects.places.get(&pointer)?;
            Some((op, objects.handle(object, offset, op, 0)?))
        })
        .collect()
}

impl Pass for ForwardContextPass {
    fn name(&self) -> &'static str {
        "forward-context"
    }

    fn effect(&self) -> Effect {
        Effect::Mutates
    }

    fn run(&mut self, cx: &mut PassCx<'_>, target: OpId) -> PassResult {
        let ctx: &Context = cx.ctx_shared();
        if target != cx.module().root {
            return Ok(());
        }
        let (found, searches) = {
            let module = cx.module();
            let threads = Threads::new(module, ctx);
            let found: Vec<(OpId, ValueId)> = threads.functions().flat_map(|f| forwards(&threads, module, f)).collect();
            let searches: Vec<(OpId, ValueId, AttrValue)> = threads
                .functions()
                .flat_map(|f| found_searches(&threads, module, f))
                .map(|(call, view, getter)| (call, view, getter.clone()))
                .collect();
            (found, searches)
        };
        cx.stat("forwarded", found.len() as u64);
        cx.stat("searches-answered", searches.len() as u64);
        if found.is_empty() && searches.is_empty() {
            return Ok(());
        }
        let mut ed = cx.edit()?;
        // the value is read straight out of the link that has it: no walk along the chain
        for (call, view, getter) in searches {
            let mut operands: Vec<ValueId> = ed.module().op(call).operands.iter().map(|u| u.value).collect();
            let Some(first) = operands.first_mut() else { continue };
            *first = view;
            let callee = ctx.intern_attr(getter);
            ed.set_attr(ctx, call, "callee", callee);
            ed.set_operands(call, &operands);
        }
        // a forwarded value may itself have been a load that is forwarded: follow it to the end
        let mut replaced: AHashMap<ValueId, ValueId> = AHashMap::new();
        for (load, mut value) in found {
            while let Some(&next) = replaced.get(&value) {
                value = next;
            }
            let result = ed.module().op(load).results[0].0;
            ed.replace_all_uses(result, value);
            ed.erase_op(load);
            replaced.insert(result, value);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use dark_lang_diagnostics::consumer::{Consumer, StringConsumer};

    use crate::{
        parser::{
            pass::{PassManager, PassRegistry, Pipeline},
            passes::register_standard,
        },
        testing::convert::run,
    };

    fn after(src: &str) -> String {
        let mut c = run(src);
        assert!(!c.has_error, "the source itself converts: {}", c.diagnostics);
        let capture = StringConsumer::new();
        let consumer: Arc<dyn Consumer> = capture.clone();
        let codes = dark_lang_diagnostics::code_registry();
        let mut registry = PassRegistry::new();
        register_standard(&mut registry);
        let pipeline = Pipeline::parse("forward-context, verify-structure, verify-types", &registry).expect("a known pipeline");
        let mut manager = PassManager::new();
        manager.set_pipeline(pipeline).keep_going(true);
        let ok = manager.run(&c.ctx, &mut c.module, &consumer, &codes).is_ok();
        let mut text = String::new();
        crate::parser::ir::dumper::Writer::new(&mut text).write_module(&c.ctx, &c.module).expect("prints");
        assert!(ok, "{}\n{text}", capture.take());
        text
    }

    const HANDLE: &str = "struct<data: !llvm.ptr, vtable: !llvm.ptr>";

    /// `@f` makes a context of its own, stores a handle in its first field, does `body`, and loads the field again.
    fn program(params: &str, body: &str) -> String {
        let ctx = format!("struct<allocator: {HANDLE}, tempAllocator: {HANDLE}, n: i64>");
        format!(
            "func.func private @takes(!llvm.ptr) attributes {{context_param}}
func.func private @writes(!llvm.ptr, !llvm.ptr) attributes {{context_param}}
func.func @f(%h: {HANDLE}, %c: !llvm.ptr{params}) -> {HANDLE} attributes {{context_param}} {{
  %one = arith.constant 1 : i64
  %own = llvm.alloca %one x {ctx} : (i64) -> !llvm.ptr
  llvm.store %h, %own : {HANDLE}, !llvm.ptr
{body}
  %got = llvm.load %own : !llvm.ptr -> {HANDLE}
  func.return %got : {HANDLE}
}}"
        )
    }

    fn loads(text: &str) -> usize {
        text.matches("llvm.load").count()
    }

    #[test]
    fn a_call_given_the_context_does_not_change_it() {
        let text = after(&program("", "  func.call @takes(%own) : (!llvm.ptr) -> ()"));
        assert_eq!(loads(&text), 0, "{text}");
        assert!(text.contains("func.return %h"), "{text}");
    }

    #[test]
    fn a_context_that_something_else_is_given_is_not_forwarded_from() {
        // passed as an ordinary argument: the callee may write through it
        let text = after(&program("", "  func.call @writes(%own, %c) : (!llvm.ptr, !llvm.ptr) -> ()"));
        assert_eq!(loads(&text), 1, "{text}");
    }

    #[test]
    fn a_write_that_is_not_on_every_path_stops_it() {
        let body = format!(
            "  cf.cond_br %go, ^write, ^join\n^write:\n  llvm.store %other, %own : {HANDLE}, !llvm.ptr\n  cf.br ^join\n^join:"
        );
        let text = after(&program(&format!(", %go: i1, %other: {HANDLE}"), &body));
        assert_eq!(loads(&text), 1, "{text}");
    }
}
