//! `explain-places`: what each function does to the regions of its parameters, worked out from the bodies (`doc/place-tree.md`,
//! section 4), and printed. It changes nothing and refuses nothing: it is how the inferred summary is compared with the marks
//! (`invalidates_views`, `stores_arguments`, `opens_region`) before anything is built on it.
//!
//! It starts from the fewest leaves, each said on a declaration: `takes_from_self` takes from the first argument (the allocator's
//! `alloc` and `resize` say it, and their implementations and `Dyn` calls inherit it), a `@loans(end)` call ends it,
//! `opens_region` divides it. Everything else is inferred.

use ahash::AHashMap;

use crate::parser::{
    ir::{
        context::Context,
        ids::{OpId, TypeId, ValueId},
        module::Module,
        types::Type,
        value::ValueDef,
        walk::ops_under,
    },
    pass::{Effect, Pass, PassCx, PassResult},
    passes::{forward_context::Objects, region_tree::Targets, threads::Threads},
};

/// The word a declaration says it takes memory from `self` with.
const TAKES: &str = "takes_from_self";

const TAKE: u8 = 1;
const END: u8 = 2;
const DIVIDE: u8 = 4;

/// Bit `i`: parameter `i`; the two above them are the allocators of the context the function is handed.
type Params = u64;

/// The places of the context, by the offset of the handle in it, and the bit each has.
const CONTEXT: [(&str, usize, usize); 2] = [("context.allocator", 0, 62), ("context.tempAllocator", 16, 63)];

/// Where an effect of a call lands: an operand, or an allocator of the context it is passed.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum Landing {
    Operand(usize),
    Context(usize),
}

struct Function<'t, 'a> {
    objects: Objects<'t, 'a>,
    op: OpId,
    params: Vec<ValueId>,
    ops: Vec<OpId>,
    /// Which parameters each value is, or was taken out of: what ending or dividing it ends or divides.
    direct: From,
    /// Those, and what calls hand back of them. A value may hold an allocator without being it (an arena made on the heap):
    /// what is taken from it may be taken from that, but resetting it resets only itself.
    held: From,
}

type From = AHashMap<ValueId, Params>;

/// What each function hands back comes from: its parameters and the allocators of its context.
type Returns = AHashMap<OpId, Params>;

/// The values of `f` that are its parameters or were taken out of them: fields, what a handle or a closure's environment holds,
/// what a local slot was given, and what calls hand back of them. Says whether anything was added.
/// With `returns` it follows what calls hand back.
fn derive(module: &Module, ctx: &Context, threads: &Threads<'_>, returns: Option<&Returns>, f: &Function<'_, '_>, from: &mut From) -> bool {
    // only what can point somewhere can be, or lead to, an allocator: a size or an index never does
    let points = |v: ValueId| can_point(ctx, module.value(v).ty, 0);
    // (the context is not a parameter: its allocators are places of their own)
    let incoming = f.objects.incoming;
    for (i, &p) in f.params.iter().enumerate().take(CONTEXT[0].2).filter(|(_, p)| points(**p) && incoming != Some(**p)) {
        *from.entry(p).or_default() |= 1 << i;
    }
    let mut added = false;
    let name = |op: OpId| module.get_string(module.op(op).name);
    loop {
        let mut changed = false;
        for &op in &f.ops {
            let d = module.op(op);
            let of = |v: ValueId| from.get(&v).copied().unwrap_or(0);
            // read from a handle of a context, or its address
            let in_context = match name(op) {
                "llvm.load" => d.operands.first().and_then(|u| f.objects.places.get(&u.value)),
                "llvm.getelementptr" => d.results.first().and_then(|r| f.objects.places.get(&r.0)),
                _ => None,
            };
            let (into, bits): (Vec<ValueId>, Params) = match name(op) {
                _ if in_context.is_some_and(|&(_, at)| at < 32) => {
                    let Some(&(object, at)) = in_context else { continue };
                    let into = d.results.iter().map(|r| r.0).filter(|&v| points(v)).collect::<Vec<_>>();
                    (into, context_bits(f, from, Some(object), op, at / 16))
                }
                "llvm.load" | "llvm.getelementptr" | "struct.extract" | "llvm.extractvalue" => {
                    (d.results.iter().map(|r| r.0).collect(), d.operands.first().map_or(0, |u| of(u.value)))
                }
                "struct.make" => (d.results.iter().map(|r| r.0).collect(), d.operands.iter().fold(0, |b, u| b | of(u.value))),
                // a local slot holds what it was given: what is read back from it is that. (What is written into an argument's memory
                // does not make the argument it)
                "llvm.store" => match d.operands.as_slice() {
                    [value, slot] if is_local(module, slot.value) => (vec![slot.value], of(value.value)),
                    _ => continue,
                },
                // the data or the vtable of a handle: a call given one value (and the context) that hands back a pointer to it
                // the data or the vtable of a handle: a call given one value (and the context) that hands back a pointer to it
                "func.call" if returns.is_none() => {
                    if d.operands.len() > 2 || threads.named(op, "callee").is_some_and(|c| threads.says(c, "opens_region")) {
                        continue;
                    }
                    (d.results.iter().map(|r| r.0).collect(), d.operands.first().map_or(0, |u| of(u.value)))
                }
                // (a region that was opened is a place of its own, not its parent; a block handed out is not the allocator)
                "func.call" => {
                    let own = |c: OpId| threads.says(c, "opens_region") || threads.says(c, TAKES);
                    let Some(callee) = threads.named(op, "callee").filter(|&c| !own(c)) else { continue };
                    let back = returns.and_then(|r| r.get(&callee)).copied().unwrap_or(0);
                    let mut bits = 0;
                    for i in (0..CONTEXT[0].2).filter(|i| back & (1 << i) != 0) {
                        bits |= d.operands.get(i).map_or(0, |u| of(u.value));
                    }
                    for (which, _) in CONTEXT.iter().enumerate().filter(|(_, c)| back & (1 << c.2) != 0) {
                        bits |= passed_context_bits(threads, f, from, op, which);
                    }
                    let slots = d.operands.iter().enumerate().filter(|(i, _)| f.objects.is_result_slot(op, *i)).map(|(_, u)| u.value);
                    (d.results.iter().map(|r| r.0).chain(slots).collect(), bits)
                }
                _ => continue,
            };
            if bits == 0 {
                continue;
            }
            for v in into.into_iter().filter(|&v| points(v)) {
                let have = from.entry(v).or_default();
                changed |= *have | bits != *have;
                *have |= bits;
            }
        }
        added |= changed;
        if !changed {
            return added;
        }
    }
}

/// What `f` hands back comes from: what it returns, and what it writes where its caller wants the result.
fn returned(module: &Module, threads: &Threads<'_>, f: &Function<'_, '_>) -> Params {
    let slots = &f.params[f.params.len().saturating_sub(threads.result_slots(f.op))..];
    let of = |v: ValueId| f.held.get(&v).copied().unwrap_or(0);
    let mut bits = 0;
    for &op in &f.ops {
        let d = module.op(op);
        match (module.get_string(d.name), d.operands.as_slice()) {
            // (a return nested in the body is the body's own)
            ("func.return", values) => bits |= values.iter().fold(0, |b, u| b | of(u.value)),
            ("llvm.store", [value, slot]) if slots.contains(&slot.value) => bits |= of(value.value),
            _ => {}
        }
    }
    bits
}

/// The allocator `which` of the context the call `op` of `f` passes.
fn passed_context_bits(threads: &Threads<'_>, f: &Function<'_, '_>, from: &From, op: OpId, which: usize) -> Params {
    let passed = threads.context_argument(op).and_then(|c| f.objects.places.get(&c));
    context_bits(f, from, passed.filter(|p| p.1 == 0).map(|p| p.0), op, which)
}

/// What the handle `which` of the context object `object` is at `user`: what was last put there, or else the one the
/// function's own context was handed with.
fn context_bits(f: &Function<'_, '_>, from: &From, object: Option<ValueId>, user: OpId, which: usize) -> Params {
    let (_, offset, bit) = CONTEXT[which];
    match object.and_then(|o| f.objects.handle(o, offset, user, 0)) {
        Some(v) => from.get(&v).copied().unwrap_or(0),
        None => 1 << bit,
    }
}

/// Whether `v` is the address of a local slot, or of something in one.
fn is_local(module: &Module, mut v: ValueId) -> bool {
    for _ in 0..8 {
        let ValueDef::OpResult { op } = module.value(v).def else { return false };
        match module.get_string(module.op(op).name) {
            "llvm.alloca" => return true,
            "llvm.getelementptr" => match module.op(op).operands.first() {
                Some(u) => v = u.value,
                None => return false,
            },
            _ => return false,
        }
    }
    false
}

pub(crate) fn can_point(ctx: &Context, ty: TypeId, depth: u32) -> bool {
    match ctx.get_type(ty.base()) {
        Some(Type::Ptr | Type::Memref { .. } | Type::Unranked { .. }) => true,
        Some(Type::Struct { fields, .. }) => depth > 8 || fields.iter().any(|f| can_point(ctx, f.ty, depth + 1)),
        Some(Type::Array { elem, .. }) => depth > 8 || can_point(ctx, *elem, depth + 1),
        _ => false,
    }
}

/// What was worked out of a module.
#[derive(Default)]
pub(crate) struct Inferred {
    /// Each function's effects on its parameters, by `(function, parameter)`.
    pub functions: AHashMap<OpId, AHashMap<usize, u8>>,
    /// For each call, the operands it takes from, ends or divides.
    pub calls: AHashMap<OpId, Vec<usize>>,
}

/// Where the call `op` has effects, and which.
fn at_call(
    module: &Module,
    threads: &Threads<'_>,
    targets: &Targets<'_, '_>,
    found: &AHashMap<OpId, AHashMap<usize, u8>>,
    op: OpId,
) -> Vec<(Landing, u8)> {
    let name = module.get_string(module.op(op).name);
    if !matches!(name, "func.call" | "func.call_indirect" | "dyn.call") {
        return Vec::new();
    }
    let (called, skip) = targets.of(op);
    let mut effects: AHashMap<usize, u8> = AHashMap::new();
    let mut of_context = [0u8; 2];
    if name == "dyn.call" && threads.attr(op, "loans").is_some_and(|a| targets.is_text(a, "end")) {
        *effects.entry(0).or_default() |= END;
    }
    // through a `Dyn` the trait's word is on the call, and operand 0 is the allocator
    if name == "dyn.call" && threads.attr(op, "semantics").is_some_and(|a| targets.has_word(a, TAKES)) {
        *effects.entry(0).or_default() |= TAKE;
    }
    for &t in &called {
        // (an allocator of no size has no `self` among its parameters: what stands first there is not an allocator)
        if threads.says(t, TAKES) && targets.first_is_pointer(t) {
            *effects.entry(0).or_default() |= TAKE;
        }
        if threads.says(t, "opens_region") {
            *effects.entry(0).or_default() |= DIVIDE;
        }
        if threads.attr(t, "loans").is_some_and(|a| targets.is_text(a, "end")) {
            *effects.entry(0).or_default() |= END;
        }
        for (&i, &e) in found.get(&t).into_iter().flatten() {
            match CONTEXT.iter().position(|c| c.2 == i) {
                Some(which) => of_context[which] |= e,
                None => *effects.entry(i).or_default() |= e,
            }
        }
    }
    // (the context a call is passed is not one of its arguments: what is allocated through it is the caller's too)
    let context = threads.context_argument(op);
    let operands = effects
        .into_iter()
        // (a `dyn.call`'s vtable and an indirect call's callee stand before the parameters)
        .map(|(i, e)| (if name == "dyn.call" && i == 0 { 0 } else { i + skip }, e))
        .filter(|&(i, _)| module.op(op).operands.get(i).is_some_and(|u| context != Some(u.value)))
        .map(|(i, e)| (Landing::Operand(i), e));
    operands.chain(of_context.into_iter().enumerate().filter(|x| x.1 != 0).map(|(w, e)| (Landing::Context(w), e))).collect()
}

pub(crate) fn infer(module: &Module, ctx: &Context) -> Inferred {
    let threads = Threads::new(module, ctx);
    let targets = Targets::new(module, ctx, &threads);
    let mut functions: Vec<Function> = threads
        .functions()
        .filter_map(|op| {
            let entry = module.op(op).regions.first().and_then(|&r| module.region(r).blocks.first().copied())?;
            let params = module.block(entry).args.to_vec();
            let objects = Objects::of(&threads, module, op);
            let mut f = Function { objects, op, params, ops: ops_under(module, op), direct: From::new(), held: From::new() };
            let mut direct = From::new();
            derive(module, ctx, &threads, None, &f, &mut direct);
            f.held = direct.clone();
            f.direct = direct;
            Some(f)
        })
        .collect();
    let mut found: AHashMap<OpId, AHashMap<usize, u8>> = AHashMap::new();
    let mut returns = Returns::new();
    // round and round until nothing is added: an effect is only ever added, so it ends
    loop {
        let mut changed = false;
        for f in &mut functions {
            let mut held = std::mem::take(&mut f.held);
            changed |= derive(module, ctx, &threads, Some(&returns), f, &mut held);
            f.held = held;
            let back = returned(module, &threads, f);
            if back != 0 {
                changed |= returns.insert(f.op, back) != Some(back);
            }
            for &op in &f.ops {
                for (landing, e) in at_call(module, &threads, &targets, &found, op) {
                    let bits = |from: &From| match landing {
                        Landing::Operand(i) => from.get(&module.op(op).operands[i].value).copied().unwrap_or(0),
                        Landing::Context(which) => passed_context_bits(&threads, f, from, op, which),
                    };
                    let (taken, ended) = (if e & TAKE != 0 { bits(&f.held) } else { 0 }, if e & !TAKE != 0 { bits(&f.direct) } else { 0 });
                    for p in (0..64).filter(|p| (taken | ended) & (1 << p) != 0) {
                        let e = if taken & (1 << p) != 0 { e & TAKE } else { 0 } | if ended & (1 << p) != 0 { e & !TAKE } else { 0 };
                        let have = found.entry(f.op).or_default().entry(p).or_default();
                        changed |= *have | e != *have;
                        *have |= e;
                    }
                }
            }
        }
        if !changed {
            let calls = functions
                .iter()
                .flat_map(|f| &f.ops)
                .map(|&op| {
                    let operands = at_call(module, &threads, &targets, &found, op).into_iter().filter_map(|x| match x.0 {
                        Landing::Operand(i) => Some(i),
                        Landing::Context(_) => None,
                    });
                    (op, operands.collect::<Vec<_>>())
                })
                .filter(|(_, operands)| !operands.is_empty())
                .collect();
            return Inferred { functions: found, calls };
        }
    }
}

/// `explain-places` (see the module documentation).
#[derive(Default, Clone, Copy)]
pub struct ExplainPlacesPass;

impl Pass for ExplainPlacesPass {
    fn name(&self) -> &'static str {
        "explain-places"
    }

    fn effect(&self) -> Effect {
        Effect::ReadOnly
    }

    fn run(&mut self, cx: &mut PassCx<'_>, target: OpId) -> PassResult {
        let module = cx.module();
        if target != module.root {
            return Ok(());
        }
        let ctx = cx.ctx();
        let found = infer(module, ctx).functions;
        let named = super::place_names::infer(module, ctx);
        let threads = Threads::new(module, ctx);
        for f in threads.functions() {
            if let Some(effects) = named.get(&f) {
                println!("names {} [{}]", module.get_ident(module.op(f).sym_name), super::place_names::show(effects));
            }
            let mut parts: Vec<(usize, u8)> = found.get(&f).into_iter().flatten().map(|(&p, &e)| (p, e)).collect();
            parts.sort_unstable();
            let inferred: Vec<String> = parts
                .iter()
                .map(|&(p, e)| {
                    let what: Vec<&str> =
                        [(TAKE, "take"), (END, "end"), (DIVIDE, "divide")].iter().filter(|x| e & x.0 != 0).map(|x| x.1).collect();
                    let param = CONTEXT.iter().find(|c| c.2 == p).map_or_else(|| p.to_string(), |c| c.0.to_owned());
                    format!("{}({param})", what.join("+"))
                })
                .collect();
            let marked: Vec<&str> =
                ["invalidates_views", "stores_arguments", "opens_region"].into_iter().filter(|w| threads.says(f, w)).collect();
            if !inferred.is_empty() || !marked.is_empty() {
                println!("places {} inferred=[{}] marked=[{}]", module.get_ident(module.op(f).sym_name), inferred.join(" "), marked.join(" "));
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use crate::testing::convert::run;

    /// `@grab` says it takes from `self`; `@push` reaches it through a field of what it is given, and `@twice` through `@push`.
    #[test]
    fn what_takes_from_a_parameter_is_inferred_through_calls() {
        let c = run(
            "func.func private @grab(%self: !llvm.ptr) attributes {semantics = \"takes_from_self\"} {
  func.return
}
func.func private @push(%vec: !llvm.ptr, %x: i64) {
  %field = llvm.getelementptr %vec[8] : (!llvm.ptr) -> !llvm.ptr, i8
  %a = llvm.load %field : !llvm.ptr -> !llvm.ptr
  func.call @grab(%a) : (!llvm.ptr) -> ()
  func.return
}
func.func private @twice(%x: i64, %vec: !llvm.ptr) {
  func.call @push(%vec, %x) : (!llvm.ptr, i64) -> ()
  func.return
}
func.func private @reads(%vec: !llvm.ptr) {
  %a = llvm.load %vec : !llvm.ptr -> i64
  func.return
}",
        );
        assert!(!c.has_error, "{}", c.diagnostics);
        let found = super::infer(&c.module, &c.ctx).functions;
        let mut takes: Vec<(String, usize)> = found
            .iter()
            .flat_map(|(&f, params)| {
                let name = c.module.get_ident(c.module.op(f).sym_name).to_owned();
                params.iter().filter(|(_, e)| **e & super::TAKE != 0).map(move |(&p, _)| (name.clone(), p))
            })
            .collect();
        takes.sort();
        assert_eq!(takes, [("push".to_owned(), 0), ("twice".to_owned(), 1)]);
    }

    /// `@uses` takes from the temporary allocator of its context, so `@calls` does too; `@local` puts an allocator of its own
    /// there first, so what `@uses` takes under it is that one's.
    #[test]
    fn the_allocators_of_the_context_are_places_of_their_own() {
        let context = "struct<allocator: struct<data: !llvm.ptr, vtable: !llvm.ptr>, tempAllocator: struct<data: !llvm.ptr, vtable: !llvm.ptr>, n: i64>";
        let text = "func.func private @grab(%self: !llvm.ptr) attributes {semantics = \"takes_from_self\"} {
  func.return
}
func.func private @uses(%ctx: !llvm.ptr) attributes {context_param} {
  %field = llvm.getelementptr %ctx[16] : (!llvm.ptr) -> !llvm.ptr, i8
  %handle = llvm.load %field : !llvm.ptr -> CTX_HANDLE
  %data = struct.extract %handle, data : CTX_HANDLE
  func.call @grab(%data) : (!llvm.ptr) -> ()
  func.return
}
func.func private @calls(%ctx: !llvm.ptr) attributes {context_param} {
  func.call @uses(%ctx) : (!llvm.ptr) -> ()
  func.return
}
func.func private @local(%mine: CTX_HANDLE, %ctx: !llvm.ptr) attributes {context_param} {
  %one = arith.constant 1 : i64
  %new = llvm.alloca %one x CTX : (i64) -> !llvm.ptr
  %old = llvm.load %ctx : !llvm.ptr -> CTX
  llvm.store %old, %new : CTX, !llvm.ptr
  %field = llvm.getelementptr %new[16] : (!llvm.ptr) -> !llvm.ptr, i8
  llvm.store %mine, %field : CTX_HANDLE, !llvm.ptr
  func.call @uses(%new) : (!llvm.ptr) -> ()
  func.return
}"
        .replace("CTX_HANDLE", "struct<data: !llvm.ptr, vtable: !llvm.ptr>")
        .replace("CTX", context);
        let c = run(&text);
        assert!(!c.has_error, "{}", c.diagnostics);
        let found = super::infer(&c.module, &c.ctx).functions;
        let mut takes: Vec<(String, usize)> = found
            .iter()
            .flat_map(|(&f, params)| {
                let name = c.module.get_ident(c.module.op(f).sym_name).to_owned();
                params.iter().filter(|(_, e)| **e & super::TAKE != 0).map(move |(&p, _)| (name.clone(), p))
            })
            .collect();
        takes.sort();
        let temp = super::CONTEXT[1].2;
        assert_eq!(takes, [("calls".to_owned(), temp), ("local".to_owned(), 0), ("uses".to_owned(), temp)]);
    }

    /// What `@make` hands back holds its parameter: taking from it may take from that, resetting it resets only itself.
    #[test]
    fn what_holds_an_allocator_is_not_it() {
        let c = run(
            "func.func private @grab(%self: !llvm.ptr) attributes {semantics = \"takes_from_self\"} {
  func.return
}
func.func private @make(%a: !llvm.ptr, %x: i64, %y: i64) -> !llvm.ptr {
  func.return %a : !llvm.ptr
}
func.func private @grows(%heap: !llvm.ptr, %x: i64) {
  %mine = func.call @make(%heap, %x, %x) : (!llvm.ptr, i64, i64) -> !llvm.ptr
  func.call @grab(%mine) : (!llvm.ptr) -> ()
  func.return
}
func.func private @resets(%heap: !llvm.ptr, %x: i64) {
  %mine = func.call @make(%heap, %x, %x) : (!llvm.ptr, i64, i64) -> !llvm.ptr
  dyn.call %mine, %heap, \"Allocator\"[3]() {recv = \"mut\", loans = \"end\"} : () -> ()
  func.return
}",
        );
        assert!(!c.has_error, "{}", c.diagnostics);
        let found = super::infer(&c.module, &c.ctx).functions;
        let of = |name: &str| {
            found.iter().find(|(f, _)| c.module.get_ident(c.module.op(**f).sym_name) == name).map(|(_, params)| params.clone())
        };
        assert_eq!(of("grows").and_then(|p| p.get(&0).copied()), Some(super::TAKE));
        assert_eq!(of("resets"), None);
    }
}
