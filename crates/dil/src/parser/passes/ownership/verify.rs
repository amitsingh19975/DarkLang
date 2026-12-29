use super::*;
use rayon::prelude::*;

/// What the check of every function reads: known of the whole module, and the same for each worker.
struct Shared<'a> {
    module: &'a Module,
    ctx: &'a Context,
    sigs: AHashMap<OpId, Sig>,
    symbols: std::sync::Arc<SymbolTableInfo>,
    leaks: bool,
    explain: bool,
    scratch: crate::parser::passes::place_tree::Scratch,
    in_scratch: std::sync::OnceLock<AHashSet<OpId>>,
    inferred: std::sync::OnceLock<crate::parser::passes::place_infer::Inferred>,
    threads: std::sync::OnceLock<Vec<crate::parser::passes::region_tree::Finding>>,
}

impl Shared<'_> {
    /// A checker with caches of its own.
    fn checks(&self) -> Checks<'_> {
        Checks {
            module: self.module,
            ctx: self.ctx,
            sigs: &self.sigs,
            symbols: &self.symbols,
            leaks: self.leaks,
            explain: self.explain.then(std::cell::RefCell::default),
            no_resize_blocks: Default::default(),
            pointees: Default::default(),
            pointees_done: Default::default(),
            returns: Default::default(),
            threads: &self.threads,
            scratch: &self.scratch,
            in_scratch: &self.in_scratch,
            inferred: &self.inferred,
            fn_ops: Default::default(),
            callee_cache: Default::default(),
        }
    }
}

/// What one checker does: it works for one thread, and what it shares with the others is in [`Shared`].
pub(in crate::parser::passes) struct Checks<'a> {
    pub(in crate::parser::passes) module: &'a Module,
    pub(in crate::parser::passes) ctx: &'a Context,
    /// The modes of the functions that name any, by function.
    pub(super) sigs: &'a AHashMap<OpId, Sig>,
    /// What a call's callee path names, from where the call is made.
    pub(super) symbols: &'a SymbolTableInfo,
    pub(super) leaks: bool,
    /// What the check made of each value, as text, when it is asked to say.
    pub(super) explain: Option<std::cell::RefCell<String>>,
    /// The blocks of each function that promise not to resize a local (`no_resize_in`), as it is asked for.
    pub(super) no_resize_blocks: std::cell::RefCell<AHashMap<OpId, std::rc::Rc<Vec<NoResizeBlock>>>>,
    /// The memory the pointers of the functions seen may point at (`pointers.rs`), the functions it was worked out for, and the parameter each function hands back.
    pub(super) pointees: std::cell::RefCell<AHashMap<ValueId, Vec<ValueId>>>,
    pub(super) pointees_done: std::cell::RefCell<AHashSet<OpId>>,
    pub(super) returns: std::cell::RefCell<AHashMap<OpId, Option<usize>>>,
    /// What the context tree and place tree find across the module, built once.
    pub(super) threads: &'a std::sync::OnceLock<Vec<crate::parser::passes::region_tree::Finding>>,
    /// Where scratch memory can come out of a function, and which functions it does come out of.
    pub(super) scratch: &'a crate::parser::passes::place_tree::Scratch,
    pub(super) in_scratch: &'a std::sync::OnceLock<AHashSet<OpId>>,
    /// What functions and calls do to the regions of their arguments (`Checks::inferred`).
    pub(super) inferred: &'a std::sync::OnceLock<crate::parser::passes::place_infer::Inferred>,
    /// For each function: the position of each op, and the stores of a `Dyn` handle through a pointer, in order (`pointers.rs`).
    pub(super) fn_ops: std::cell::RefCell<AHashMap<OpId, std::rc::Rc<FnOps>>>,
    /// Cached `callee_op` resolution per `func.call` op (avoids repeated `SymbolTableInfo::resolve_from`).
    pub(super) callee_cache: std::cell::RefCell<AHashMap<OpId, Option<OpId>>>,
}

pub(super) struct FnOps {
    pub(super) index: AHashMap<OpId, usize>,
    /// The ops, by that position.
    pub(super) ops: Vec<OpId>,
    /// `(position, handle stored, pointer stored through)`
    pub(super) handle_stores: Vec<(usize, ValueId, ValueId)>,
}

/// `@contract(no_resize(a)) unsafe { }` in a function: the local `name`, and the tokens `first..=last` of buffer `source` the block covers.
pub(super) struct NoResizeBlock {
    pub(super) name: String,
    pub(super) source: u32,
    pub(super) first: u32,
    pub(super) last: u32,
}

impl Pass for OwnershipVerifyPass {
    fn name(&self) -> &'static str {
        if self.explain {
            "explain-ownership"
        } else if self.instances {
            "verify-ownership-instances"
        } else {
            "verify-ownership"
        }
    }

    fn effect(&self) -> Effect {
        Effect::ReadOnly
    }

    fn fork(&self) -> Option<Box<dyn Pass>> {
        Some(Box::new(*self))
    }

    fn run(&mut self, cx: &mut PassCx<'_>, target: OpId) -> PassResult {
        if !self.instances && !self.explain && cx.module().ownership_checked {
            return Ok(());
        }
        if self.instances && cx.module().instances.is_empty() {
            return Ok(());
        }
        let (module, ctx) = (cx.module(), cx.ctx());
        // most programs name no mode: look in the arena before walking the tree
        let (func, alloc, alloca, global) = (
            module.intern_string("func.func"),
            module.intern_string("memref.alloc"),
            module.intern_string("memref.alloca"),
            module.intern_string("memref.get_global"),
        );
        let m = Matchers::new(module, ctx);
        let used = module.ops.iter().any(|(id, op)| {
            op.name == alloc
                || op.name == alloca
                || op.name == global
                || (op.name == func
                    // (`semantics` and `context_needs`: a function the thread check is about)
                    && ["arg_attrs", "res_attrs", "semantics", "context_needs"].iter().any(|k| m.attr(id, k).is_some()))
        });
        if !used {
            return Ok(());
        }
        // a call names its function by a path from where it is made: nested modules have names of their own
        let symbols = cx.analysis::<SymbolTableInfo>(target)?;
        let (module, ctx) = (cx.module(), cx.ctx());
        let m = Matchers::new(module, ctx);
        let ops = ops_under(module, target);
        let functions: Vec<OpId> = ops
            .iter()
            .copied()
            .filter(|&o| module.op(o).name == func)
            .collect();

        let mut found: Vec<rep::Report> = Vec::new();
        let mut sigs = AHashMap::new();
        for &f in &functions {
            let Some(AttrValue::Type(ty, _)) = m.attr(f, "function_type") else {
                continue;
            };
            let Some(Type::Func(sig)) = ctx.get_type(ty.base()) else {
                continue;
            };
            let mut bad = Vec::new();
            let params = declared(
                module,
                ctx,
                m.attr(f, "arg_attrs"),
                sig.inputs.len(),
                &mut bad,
            );
            let results = declared(
                module,
                ctx,
                m.attr(f, "res_attrs"),
                sig.outputs.len(),
                &mut bad,
            );
            for (d, ty) in params
                .iter()
                .zip(&sig.inputs)
                .chain(results.iter().zip(&sig.outputs))
            {
                // a type parameter may be a buffer: that is known when there is an instance
                let open = mentions_generic(ctx, *ty, 0);
                let fits = match d.whole {
                    Some(Mode::Out) => ownable(module, ctx, ty.base()) || open,
                    Some(_) => {
                        ownable(module, ctx, ty.base()) || holds(module, ctx, ty.base()) || open
                    }
                    None => true,
                };
                if !fits {
                    bad.push(rep::BadMode::NotOwnable);
                }
                // a field has to be one the struct has, and hold a buffer
                if !d.paths.is_empty() {
                    let mut leaves = Vec::new();
                    leaf_paths(module, ctx, *ty, "", &mut leaves, 0);
                    for (path, _) in &d.paths {
                        if !leaves.iter().any(|l| is_under(l, path)) {
                            bad.push(rep::BadMode::NoSuchField(path.clone()));
                        }
                    }
                }
            }
            // the regions of the function: named once, and held only if they are named
            let mut regions: Vec<&str> = Vec::new();
            for d in &params {
                if let Some(r) = &d.region {
                    if regions.contains(&r.as_str()) {
                        bad.push(rep::BadMode::DuplicateRegion(r.clone()));
                    }
                    regions.push(r);
                }
            }
            for d in params.iter().chain(&results) {
                let named = d
                    .holds
                    .iter()
                    .chain(d.holds_paths.iter().flat_map(|(_, n)| n.iter()));
                for h in named.filter(|h| !regions.contains(&h.as_str())) {
                    bad.push(rep::BadMode::UnknownRegion(h.clone()));
                }
            }
            // a field that holds regions is a field of the struct
            for (d, ty) in params
                .iter()
                .zip(&sig.inputs)
                .chain(results.iter().zip(&sig.outputs))
            {
                if d.holds_paths.is_empty() {
                    continue;
                }
                let mut leaves = Vec::new();
                leaf_paths(module, ctx, *ty, "", &mut leaves, 0);
                for (field, _) in &d.holds_paths {
                    if !leaves.iter().any(|l| is_under(l, field)) {
                        bad.push(rep::BadMode::NoSuchField(field.clone()));
                    }
                }
            }
            for why in bad {
                found.push(rep::Report {
                    kind: rep::Kind::BadMode(why),
                    primary: PassLoc::Op(f),
                    labels: Vec::new(),
                });
            }
            let regional = params
                .iter()
                .chain(&results)
                .any(|d| d.region.is_some() || !d.holds.is_empty() || !d.holds_paths.is_empty());
            // `@loans(keep)`: a claim written by the callee's author that its mutation never moves or frees what a loan points at
            let text = |key: &str| match m.attr(f, key) {
                Some(AttrValue::Str(s, _)) => Some(module.get_string(*s).to_owned()),
                _ => None,
            };
            let keeps_loans = text("loans").as_deref() == Some("keep") || text("semantics").is_some_and(|s| s.split(',').any(|w| w == "writes_elements"));
            let ends_loans = text("loans").as_deref() == Some("end");
            let may_overlap: Vec<(usize, usize)> = text("may_overlap")
                .iter()
                .flat_map(|t| t.split(';'))
                .filter_map(|p| p.split_once(','))
                .filter_map(|(a, b)| Some((a.parse().ok()?, b.parse().ok()?)))
                .collect();
            let no_resize: Vec<usize> = text("no_resize").iter().flat_map(|t| t.split(',')).filter_map(|n| n.parse().ok()).collect();
            if regional
                || keeps_loans
                || ends_loans
                || params.iter().any(|d| d.result_slot)
                || !may_overlap.is_empty()
                || !no_resize.is_empty()
                || params
                    .iter()
                    .chain(&results)
                    .any(|d| d.whole.is_some() || !d.paths.is_empty())
            {
                let mut result_from = froms(module, ctx, m.attr(f, "res_attrs"), sig.outputs.len());
                // a result that holds regions is a view of the arguments that are those regions
                for (i, d) in results.iter().enumerate() {
                    let named: Vec<String> = d
                        .holds
                        .iter()
                        .cloned()
                        .chain(d.holds_paths.iter().flat_map(|(_, n)| n.iter().cloned()))
                        .collect();
                    if named.is_empty() {
                        continue;
                    }
                    let mut at: Vec<usize> = params
                        .iter()
                        .enumerate()
                        .filter(|(_, p)| p.region.as_ref().is_some_and(|r| named.contains(r)))
                        .map(|(j, _)| j)
                        .collect();
                    if let Some(Some(explicit)) = result_from.get(i) {
                        at.extend(explicit.iter().copied());
                    }
                    at.sort_unstable();
                    at.dedup();
                    if let Some(slot) = result_from.get_mut(i) {
                        *slot = Some(at);
                    }
                }
                sigs.insert(
                    f,
                    Sig {
                        params: params.iter().map(|d| d.whole).collect(),
                        results: results.iter().map(|d| d.whole).collect(),
                        result_from,
                        param_region: params.iter().map(|d| d.region.clone()).collect(),
                        param_holds: params.iter().map(|d| d.holds.clone()).collect(),
                        param_holds_paths: params.iter().map(|d| d.holds_paths.clone()).collect(),
                        result_holds: results.iter().map(|d| d.holds.clone()).collect(),
                        result_holds_paths: results.iter().map(|d| d.holds_paths.clone()).collect(),
                        keeps_loans,
                        ends_loans,
                        may_overlap,
                        no_resize,
                        result_slot: params.iter().map(|d| d.result_slot).collect(),
                        copied: params.iter().map(|d| d.copied).collect(),
                        param_paths: params.into_iter().map(|d| d.paths).collect(),
                        result_paths: results.into_iter().map(|d| d.paths).collect(),
                    },
                );
            }
        }

        let shared = Shared {
            module,
            ctx,
            sigs,
            symbols,
            leaks: self.leaks,
            explain: self.explain,
            scratch: crate::parser::passes::place_tree::scratch(module, ctx),
            in_scratch: Default::default(),
            inferred: Default::default(),
            threads: Default::default(),
        };
        // every function's modes are known to a call; the bodies checked are all of them, or the instances
        let wanted: AHashSet<OpId> = if self.instances {
            module.instances.iter().copied().collect()
        } else {
            AHashSet::new()
        };
        let bodies: Vec<OpId> = functions
            .iter()
            .copied()
            .filter(|&f| (!self.instances || wanted.contains(&f)) && m.attr(f, "coro.resume").is_none())
            .collect();
        // What is worked out once for the module is worked out here, before the functions are checked side by side: a
        // worker that waited for another to work it out would hold up the pool that other is using
        if !bodies.is_empty() {
            shared.checks().module_findings();
        }
        let checked_bodies: Vec<(Vec<rep::Report>, String)> = bodies
            .par_iter()
            .map_init(|| shared.checks(), |checks, &f| {
                let mut out = Vec::new();
                checks.function(f, &mut out);
                (out, checks.explain.as_ref().map(|text| text.take()).unwrap_or_default())
            })
            .collect();
        // in the order of the functions, whatever order they were checked in
        let mut explained = self.explain.then(String::new);
        for (reports, text) in checked_bodies {
            found.extend(reports);
            if let Some(all) = &mut explained {
                all.push_str(&text);
            }
        }
        let checked: Vec<OpId> = functions.iter().copied().filter(|f| !self.instances || wanted.contains(f)).collect();
        super::globals::check(module, ctx, &shared.symbols, &shared.sigs, target, &checked, &mut found);
        let failed = !found.is_empty();
        for report in &found {
            cx.diagnostics().report(report);
        }
        if let Some(text) = explained {
            // a test collects it; otherwise it is the output
            EXPLAINED.with(|c| match c.borrow_mut().as_mut() {
                Some(buffer) => buffer.push_str(&text),
                None => print!("{text}"),
            });
        }
        if failed { Err(PassFailure) } else { Ok(()) }
    }
}
