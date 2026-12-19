//! `forward-context`: a handle read back from a context object is the handle that was stored there, whatever was called in between.
//!
//! `context.allocator = a.asDyn(Allocator)` stores the handle into the block's own context, a stack slot whose address every call is
//! passed. Nothing general can forward the store to a later load across those calls, so `devirt` never sees which allocator it is. The
//! language says more: an assignment to `context` makes a copy of its own, so **a call never changes the context it is passed**.
//!
//! A load is forwarded only when every use of the context object is one that cannot write it (a load, a copy from it, being passed as
//! the context) and every write to the field comes before the load on every path.

use ahash::{AHashMap, AHashSet};

use crate::parser::{
    analysis::DominanceInfo,
    ir::{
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
                        context == Some(u.value) || self.threads.returned_argument(op) == Some(u.value) || self.threads.reads_only(op, i)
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
    fn handle(&self, object: ValueId, offset: usize, user: OpId, depth: u32) -> Option<ValueId> {
        if depth > 16 || self.escaped.contains(&object) {
            return None;
        }
        let mut last = None;
        for op in self.writes(object, offset) {
            // a write that does not come before the load on every path could be seen by it on some path
            if !self.dom.properly_dominates(self.module, op, user) {
                return None;
            }
            last = Some(op);
        }
        let write = last?;
        let operands = &self.module.op(write).operands;
        match self.name(write) {
            "llvm.store" => {
                let value = operands[0].value;
                if self.threads.is_handle_ty(self.module.value(value).ty) {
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
        let found: Vec<(OpId, ValueId)> = {
            let module = cx.module();
            let threads = Threads::new(module, ctx);
            threads.functions().flat_map(|f| forwards(&threads, module, f)).collect()
        };
        cx.stat("forwarded", found.len() as u64);
        if found.is_empty() {
            return Ok(());
        }
        let mut ed = cx.edit()?;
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
