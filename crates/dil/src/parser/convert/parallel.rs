//! Converting top-level items on several threads.
//!
//! Functions are isolated from above: an item's body reads nothing from another item. What items
//! share is declared up front (aliases, `type.def`s, the ids of ops that own generic parameters),
//! so after one pass for that, each group of items converts into its own copy of the module
//! ([`Module::fork`]), and the copies are joined in item order ([`crate::parser::ir::merge`]).
//! The joined module is the one a single thread builds, id for id.
//!
//! Like the parallel parse (`cst::parallel`), this is a fast path that checks itself: it reports
//! to a consumer that discards, and gives up (`None`, so the caller converts sequentially and
//! reports in source order) when
//! - anything is reported, in the shared pass, in any group, or when symbols and calls are
//!   checked at the end;
//! - two groups define the same top-level SSA name, or a top-level name is used across groups
//!   (it would be unresolved in the group that uses it, which is an error);
//! - a group holds what cannot be moved (locations, `FuncInfo`s), or a `type.def` sits inside a
//!   `module`, where completing it ahead of use could resolve names differently.

use std::{collections::HashSet, sync::Arc};

use dark_lang_common::{lexer::token_buffer::TokenDiagnosticConverter, value_store::IdentifierId};
use dark_lang_diagnostics::{
    code_registry::DiagnosticCodeRegistry, consumer::Consumer, emitter::Emitter,
};
use dark_lang_features::triple::TargetTriple;
use rayon::prelude::*;

use super::*;
use crate::parser::ir::ids::OpId;
use crate::parser::{
    cst::parallel::{Discard, ParallelConfig},
    ir::{
        dialect::{builtins, reg::DialectId},
        merge::{Fragment, Marks, Remap},
        symbols::{SymbolDef, SymbolUse},
    },
};

/// What converting one group of items produced.
struct Group {
    fragment: Fragment,
    defs: Vec<SymbolDef>,
    uses: Vec<SymbolUse>,
    dialects: Vec<DialectId>,
    /// The SSA names the group defined at the top of each container.
    names: Vec<(Container, Vec<IdentifierId>)>,
}

/// Where an item is written: the module's own block, or a block of a region whose ops were left
/// for this path (index into `Converter::deferred`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum Container {
    Top,
    Deferred(usize, BlockId),
}

/// One step of the work, in source order.
#[derive(Clone, Copy)]
enum Entry {
    /// Convert this op into the container.
    Convert(Container, NodeId),
    /// An op converted ahead of time (a module whose body is converted by the entries after it),
    /// which takes its place in the module block here.
    Shell(OpId),
}

/// Most groups a file is cut into.
const MAX_GROUPS: usize = 64;

/// Contiguous runs of entries of about equal size (in tokens).
fn groups(cst: &Cst, cfg: &ParallelConfig, threads: usize, entries: Vec<Entry>) -> Vec<Vec<Entry>> {
    let weight = |e: &Entry| match e {
        Entry::Convert(_, n) => cst.node(*n).token.len().max(1),
        Entry::Shell(_) => 1,
    };
    let total: usize = entries.iter().map(weight).sum();
    // a size that depends on the input alone, not on how many threads there are: where a group
    // starts is where the ids restart on a segment boundary, and the module must come out the
    // same whatever the number of threads
    let _ = threads;
    let target = (total / MAX_GROUPS).max(cfg.min_chunk_tokens).max(1);

    let mut out: Vec<Vec<Entry>> = Vec::new();
    let mut size = 0;
    for e in entries {
        if size == 0 || size >= target {
            out.push(Vec::new());
            size = 0;
        }
        size += weight(&e);
        out.last_mut().expect("a group was just pushed").push(e);
    }
    out
}

/// The top-level `module` ops big enough for their bodies to be worth converting in pieces, each
/// with its region.
fn big_modules(
    cst: &Cst,
    buf: &TokenizedBuffer,
    cfg: &ParallelConfig,
    items: &[NodeId],
) -> Vec<(NodeId, NodeId)> {
    let is_module = |item: NodeId| {
        let Some(name) = cst.children_of(item).iter().find_map(|c| match c {
            CstChild::Node(n) if cst.node(n).kind == NodeKind::Name => Some(n),
            _ => None,
        }) else {
            return false;
        };
        let text: String = cst
            .children_of(name)
            .iter()
            .filter_map(|c| match c {
                CstChild::Token(t) => Some(buf.get_token_text(t).into_owned()),
                CstChild::Node(_) => None,
            })
            .collect();
        text == "module"
    };
    items
        .iter()
        .copied()
        .filter(|&item| {
            cst.node(item).token.len() >= cfg.min_chunk_tokens.saturating_mul(4) && is_module(item)
        })
        .filter_map(|item| {
            let region = cst.children_of(item).iter().find_map(|c| match c {
                CstChild::Node(n) if cst.node(n).kind == NodeKind::Region => Some(n),
                _ => None,
            })?;
            Some((item, region))
        })
        .collect()
}

pub(crate) fn convert_parallel(
    ctx: &Context,
    buf: &Arc<TokenizedBuffer>,
    cst: &Cst,
    registry: &Arc<DialectRegistry>,
    codes: &Arc<DiagnosticCodeRegistry>,
    cfg: &ParallelConfig,
) -> Option<ConvertOutput> {
    if buf.size() < cfg.min_tokens {
        return None;
    }
    let threads = cfg.thread_count();
    if threads < 2 {
        return None;
    }
    let items: Vec<NodeId> = cst
        .children_of(cst.root)
        .iter()
        .filter_map(|c| match c {
            CstChild::Node(n) if cst.node(n).kind == NodeKind::Op => Some(n),
            _ => None,
        })
        .collect();
    let shells = big_modules(cst, buf, cfg, &items);
    if items.len() < 2 && shells.is_empty() {
        return None;
    }

    // the pass over everything that items share
    let consumer: Arc<dyn Consumer> = Arc::new(Discard);
    let diag_buf = buf.clone();
    let conv = TokenDiagnosticConverter::new(&diag_buf);
    let emitter = Emitter::with_registry(&consumer, &conv, codes.clone());
    let module = Module::new(buf.clone(), registry.clone(), TargetTriple::default());
    let mut master = Converter::new(ctx, buf.clone(), cst, &emitter, module);
    master.par = true;
    // the aliases as the file defines them, found once: each group starts from a copy instead of
    // walking every item of the file again
    master.collect_aliases();
    master.collect_capture_tables();
    let pristine = (master.type_aliases.clone(), master.attr_aliases.clone());
    let master_tables = master.capture_tables.clone();
    let mut table = Vec::new();
    master.collect_type_defs(cst.root, &mut table);
    if master.type_defs.keys().any(|key| key.len() != 1) {
        return None;
    }
    let keys: Vec<Vec<String>> = master.type_defs.keys().cloned().collect();
    for key in &keys {
        master.complete_type_def(key);
    }
    if master.has_error {
        return None;
    }

    // big modules are converted as far as their op (name, attributes, empty body); their ops
    // are what the entries after them convert. The module ops leave the module block here and
    // take their place again in the entry order.
    master
        .shell_regions
        .extend(shells.iter().map(|&(_, region)| region));
    let shell_items: Vec<NodeId> = shells.iter().map(|&(item, _)| item).collect();
    master.convert_items(&shell_items);
    if master.has_error {
        return None;
    }
    let top = master.module.module_block();
    let shell_ops: Vec<OpId> = master.module.block_ops(top).collect();
    master.module.block_mut(top).head = OpId::INVALID;
    master.module.block_mut(top).tail = OpId::INVALID;
    for &op in &shell_ops {
        master.module.op_mut(op).prev = OpId::INVALID;
        master.module.op_mut(op).next = OpId::INVALID;
    }
    if master.deferred.len() != shells.len() {
        return None;
    }

    let mut entries = Vec::new();
    for &item in &items {
        match shells.iter().position(|&(i, _)| i == item) {
            Some(k) => {
                let d = &master.deferred[k];
                entries.push(Entry::Shell(d.op));
                for (block, nodes) in &d.blocks {
                    entries.extend(
                        nodes
                            .iter()
                            .map(|&n| Entry::Convert(Container::Deferred(k, *block), n)),
                    );
                }
            }
            None => entries.push(Entry::Convert(Container::Top, item)),
        }
    }
    let groups = groups(cst, cfg, threads, entries);
    if groups.len() < 2 {
        return None;
    }
    let containers: Vec<BlockId> = std::iter::once(top)
        .chain(
            master
                .deferred
                .iter()
                .flat_map(|d| d.blocks.iter().map(|(b, _)| *b)),
        )
        .collect();

    // the first slot of every group is on a segment boundary, so are the ids a group lands at
    let mark = master.module.marks().aligned();
    let skeleton = &master.module;
    let type_defs = &master.type_defs;
    let type_def_keys = &master.type_def_keys;
    let predeclared = &master.predeclared;
    let pristine = &pristine;
    let deferred = &master.deferred;
    let containers = &containers;

    let done: Option<Vec<Group>> = crate::parser::par::install(cfg.threads, || {
        groups
            .par_iter()
            .map_init(
                // a copy of the dialects per worker: same ids, no reference counts to share
                || registry.fork_with(builtins()).map(Arc::new),
                |own, entries| {
                    let consumer: Arc<dyn Consumer> = Arc::new(Discard);
                    let diag_buf = buf.clone();
                    let conv = TokenDiagnosticConverter::new(&diag_buf);
                    let emitter = Emitter::with_registry(&consumer, &conv, codes.clone());
                    let mut module = skeleton.fork();
                    module.align_segments();
                    module.loc_reg = own.clone()?;
                    let mut c = Converter::new(ctx, buf.clone(), cst, &emitter, module);
                    c.type_aliases = pristine.0.clone();
                    c.attr_aliases = pristine.1.clone();
                    c.capture_tables = master_tables.clone();
                    c.type_defs = type_defs.clone();
                    c.type_def_keys = type_def_keys.clone();
                    c.predeclared = predeclared.clone();

                    let mut names = Vec::new();
                    // consecutive items of one container convert together, in one scope
                    let mut run: Vec<NodeId> = Vec::new();
                    let mut run_in: Option<Container> = None;
                    let mut flush =
                        |c: &mut Converter,
                         run: &mut Vec<NodeId>,
                         run_in: &mut Option<Container>| {
                            if let Some(container) = run_in.take() {
                                let defined = match container {
                                    Container::Top => c.convert_items(run),
                                    Container::Deferred(k, block) => {
                                        c.convert_deferred(&deferred[k], block, run)
                                    }
                                };
                                names.push((container, defined));
                            }
                            run.clear();
                        };
                    for e in entries {
                        match *e {
                            Entry::Shell(op) => {
                                flush(&mut c, &mut run, &mut run_in);
                                let top = c.module.module_block();
                                c.module.append_op(top, op);
                            }
                            Entry::Convert(container, node) => {
                                if run_in != Some(container) {
                                    flush(&mut c, &mut run, &mut run_in);
                                    run_in = Some(container);
                                }
                                run.push(node);
                            }
                        }
                    }
                    flush(&mut c, &mut run, &mut run_in);
                    if c.has_error {
                        return None;
                    }
                    let fragment = c.module.into_fragment(mark, &c.adopted, containers)?;
                    Some(Group {
                        fragment,
                        defs: c.symbol_defs,
                        uses: c.symbol_uses,
                        dialects: c.used_dialects,
                        names,
                    })
                },
            )
            .collect()
    });
    let mut done = done?;

    // names live in one scope per container, so groups must not both define one
    let mut seen = HashSet::new();
    if !done.iter().all(|g| {
        g.names
            .iter()
            .all(|(c, ns)| ns.iter().all(|n| seen.insert((*c, *n))))
    }) {
        return None;
    }

    // where each group's ids land: after everything before it
    let mut at = mark;
    let mut remaps = Vec::with_capacity(done.len());
    for g in &done {
        at = at.aligned();
        remaps.push(Remap::new(g.fragment.mark(), at));
        let n = g.fragment.counts();
        at = Marks {
            ops: at.ops + n.ops,
            regions: at.regions + n.regions,
            blocks: at.blocks + n.blocks,
            values: at.values + n.values,
            asm: at.asm + n.asm,
            spans: at.spans + n.spans,
        };
    }
    crate::parser::par::install(cfg.threads, || {
        done.par_iter_mut()
            .zip(remaps.par_iter())
            .for_each(|(g, r)| {
                g.fragment.remap(r);
                g.defs.iter_mut().for_each(|d| r.symbol_def(d));
                g.uses.iter_mut().for_each(|u| r.symbol_use(u));
            });
    });

    let mut fragments = Vec::with_capacity(done.len());
    // each group is a run of segments of its own, which is what a shard is made of
    let mut units = Vec::with_capacity(done.len());
    let mut expected = mark.ops;
    for g in done {
        // the ids the groups were moved to are where they land
        expected = Marks {
            ops: expected,
            ..mark
        }
        .aligned()
        .ops;
        assert_eq!(expected, g.fragment.expected_base().ops);
        expected += g.fragment.counts().ops;
        {
            let (base, n) = (g.fragment.expected_base(), g.fragment.counts());
            let slots = dark_lang_adt::arena::Arena::<u8>::SEGMENT_SLOTS as u32;
            let run = |base: u32, n: u32| -> Vec<u32> {
                (base / slots..(base + n).div_ceil(slots)).collect()
            };
            units.push(crate::parser::ir::shard::Unit {
                funcs: g.fragment.ops_in(top),
                segs: [
                    run(base.ops, n.ops),
                    run(base.regions, n.regions),
                    run(base.blocks, n.blocks),
                    run(base.values, n.values),
                ],
                weight: n.ops as usize,
            });
        }
        fragments.push(g.fragment);
        master.symbol_defs.extend(g.defs);
        master.symbol_uses.extend(g.uses);
        for d in g.dialects {
            master.note_dialect_used(d);
        }
    }
    master.module.absorb_all(fragments);
    let hints = crate::parser::ir::shard::ShardHints {
        versions: master.module.arena_versions(),
        units,
    };
    master.resolve_symbols();
    master.finish_dialects();
    // good if resolving and finishing made no slot
    if master.module.arena_versions() == hints.versions {
        master.module.shard_hints = Some(hints);
    }
    if master.has_error {
        return None;
    }
    Some(ConvertOutput {
        has_error: false,
        module: master.module,
    })
}
