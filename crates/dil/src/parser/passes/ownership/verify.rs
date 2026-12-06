use super::*;

pub(super) struct Checks<'a> {
    pub(super) module: &'a Module,
    pub(super) ctx: &'a Context,
    /// The modes of the functions that name any, by function.
    pub(super) sigs: AHashMap<OpId, Sig>,
    /// What a call's callee path names, from where the call is made.
    pub(super) symbols: std::sync::Arc<SymbolTableInfo>,
    pub(super) leaks: bool,
    /// What the check made of each value, as text, when it is asked to say.
    pub(super) explain: Option<std::cell::RefCell<String>>,
    /// When the pass is `insert-drops`: what it plans, and what it asks the dataflow.
    pub(super) drops: Option<DropPlan>,
}

impl Pass for OwnershipVerifyPass {
    fn name(&self) -> &'static str {
        if self.drops {
            match (self.fused, self.instances) {
                (true, true) => "ownership-instances",
                (true, false) => "ownership",
                (false, true) => "insert-drops-instances",
                (false, false) => "insert-drops",
            }
        } else if self.explain {
            "explain-ownership"
        } else if self.instances {
            "verify-ownership-instances"
        } else {
            "verify-ownership"
        }
    }

    fn effect(&self) -> Effect {
        if self.drops {
            Effect::Mutates
        } else {
            Effect::ReadOnly
        }
    }

    fn fork(&self) -> Option<Box<dyn Pass>> {
        (!self.drops).then(|| Box::new(*self) as Box<dyn Pass>)
    }

    fn run(&mut self, cx: &mut PassCx<'_>, target: OpId) -> PassResult {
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
                    && (m.attr(id, "arg_attrs").is_some() || m.attr(id, "res_attrs").is_some()))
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
            if regional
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
                        param_paths: params.into_iter().map(|d| d.paths).collect(),
                        result_paths: results.into_iter().map(|d| d.paths).collect(),
                    },
                );
            }
        }

        // the function that drops a type: it takes one owned value and returns nothing
        let mut drop_fns: AHashMap<TypeId, OpId> = AHashMap::new();
        let mut manual: AHashSet<TypeId> = AHashSet::new();
        for &f in functions.iter().filter(|f| m.attr(**f, "drop").is_some()) {
            // `{drop}`: dropped for the front end by this function; `{drop = "manual"}`: the front end drops it
            let is_manual = match m.attr(f, "drop") {
                Some(AttrValue::Unit(_)) => Some(false),
                Some(AttrValue::Str(s, _)) if module.get_string(*s) == "manual" => Some(true),
                _ => None,
            };
            let Some(AttrValue::Type(ty, _)) = m.attr(f, "function_type") else {
                continue;
            };
            let Some(Type::Func(sig)) = ctx.get_type(ty.base()) else {
                continue;
            };
            let mut ignored = Vec::new();
            let params = declared(
                module,
                ctx,
                m.attr(f, "arg_attrs"),
                sig.inputs.len(),
                &mut ignored,
            );
            if is_manual.is_none()
                || sig.inputs.len() != 1
                || !sig.outputs.is_empty()
                || params.first().and_then(|d| d.whole) != Some(Mode::Own)
            {
                found.push(rep::Report {
                    kind: rep::Kind::BadMode(rep::BadMode::BadDrop),
                    primary: PassLoc::Op(f),
                    labels: Vec::new(),
                });
            } else if is_manual == Some(true) {
                manual.insert(sig.inputs[0].base());
            } else if drop_fns.insert(sig.inputs[0].base(), f).is_some() {
                found.push(rep::Report {
                    kind: rep::Kind::BadMode(rep::BadMode::DuplicateDrop),
                    primary: PassLoc::Op(f),
                    labels: Vec::new(),
                });
            }
        }
        let drops = self
            .drops
            .then(|| DropPlan::new(drop_fns.clone(), manual.clone()));
        let checks = Checks {
            module,
            ctx,
            sigs,
            symbols,
            leaks: self.leaks,
            explain: self.explain.then(std::cell::RefCell::default),
            drops,
        };
        // every function's modes are known to a call; the bodies checked are all of them, or the instances
        let wanted: AHashSet<OpId> = if self.instances {
            module.instances.iter().copied().collect()
        } else {
            AHashSet::new()
        };
        for &f in functions
            .iter()
            .filter(|f| !self.instances || wanted.contains(f))
        {
            checks.function(f, &mut found);
        }
        let sites = if self.drops {
            checks
                .drops
                .as_ref()
                .map(|p| p.sites.take())
                .unwrap_or_default()
        } else {
            Vec::new()
        };
        if !sites.is_empty() {
            drop(checks);
            let ctx = cx.ctx_shared();
            let mut ed = cx.edit()?;
            let count = insert(&mut ed, ctx, sites);
            drop(ed);
            cx.stat("dropped", count as u64);
            // what was found before the drops went in is stale: look again
            if self.fused {
                return OwnershipVerifyPass {
                    drops: false,
                    fused: false,
                    ..*self
                }
                .run(cx, target);
            }
            return Ok(());
        }
        // the drops were all written: the dataflow that looked for more is the check
        if self.drops && !self.fused {
            return Ok(());
        }
        let explained = checks.explain.map(|t| t.into_inner());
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
