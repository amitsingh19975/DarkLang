//! Shards: a module split so that its functions can be edited on several threads.
//!
//! A function is isolated from above, so what it holds (its ops, regions, blocks and values) is
//! only reached from inside it. The arenas are stored in segments (`Arena`), so a group of
//! functions that fill whole segments between them can be handed to a module of its own: the
//! segments move (nothing is copied or renumbered, an id means the same slot), the shard edits them
//! with all the usual machinery (`Editor`, patterns, the pass manager), and they move back. New
//! slots a shard makes go in segment numbers reserved for it, so ids are the same whichever thread
//! ran first.
//!
//! Functions that share a segment cannot be split apart, so the shards are made of *groups*:
//! functions joined by a shared segment in any of the four arenas. Fragments that are aligned to
//! segment boundaries when they are joined (see `Module::align_segments`) are such groups; a module
//! in which every segment holds a piece of two neighbours is one group and cannot be split.
//!
//! A shard is a `Module` with a root and a module block of its own holding its functions. It shares
//! the spans and locations of the module, which it can read but not extend (a span or a location
//! made in a shard is `INVALID`), and it knows no symbols: it is for passes that look at one
//! function at a time.

use ahash::AHashMap;
use dark_lang_adt::arena::{Arena, ArenaKey};
use dark_lang_common::{index::Index, value_store::IdentifierId};
use rayon::prelude::*;

use super::{
    flags::OpFlags,
    ids::{BlockId, OpId, RegionId, ValueId},
    module::Module,
    op::{Block, Op, Region},
    value::Value,
};

/// A function touches a segment or two of an arena: they stay in the struct.
type Segs = smallvec::SmallVec<[u32; 4]>;

/// Notes a segment unless it is the one noted last (a function's parts are made one after another,
/// so most notes repeat).
#[inline]
fn note(list: &mut Segs, segment: u32) {
    if list.last() != Some(&segment) {
        list.push(segment);
    }
}

/// Segments one function's parts are in, per arena, sorted.
struct Footprint {
    ops: Segs,
    regions: Segs,
    blocks: Segs,
    values: Segs,
    /// Ops, to balance shards by.
    weight: usize,
}

fn footprint(m: &Module, root: OpId) -> Footprint {
    let mut f = Footprint {
        ops: Segs::new(),
        regions: Segs::new(),
        blocks: Segs::new(),
        values: Segs::new(),
        weight: 0,
    };
    let mut stack = vec![root];
    while let Some(op) = stack.pop() {
        f.weight += 1;
        note(&mut f.ops, Arena::<Op, OpId>::segment_of(op));
        let data = m.op(op);
        for &(v, _) in &data.results {
            note(&mut f.values, Arena::<Value, ValueId>::segment_of(v));
        }
        for &r in &data.regions {
            note(&mut f.regions, Arena::<Region, RegionId>::segment_of(r));
            let region = m.region(r);
            for p in &region.params {
                note(&mut f.values, Arena::<Value, ValueId>::segment_of(p.value));
            }
            for &b in &region.blocks {
                note(&mut f.blocks, Arena::<Block, BlockId>::segment_of(b));
                for &arg in &m.block(b).args {
                    note(&mut f.values, Arena::<Value, ValueId>::segment_of(arg));
                }
                stack.extend(m.block_ops(b));
            }
        }
    }
    for list in [&mut f.ops, &mut f.regions, &mut f.blocks, &mut f.values] {
        list.sort_unstable();
        list.dedup();
    }
    f
}

/// Groups of functions that cannot be told apart by their segments, in order.
fn groups(footprints: &[Footprint], segments: [u32; 4]) -> Vec<Vec<usize>> {
    let mut parent: Vec<usize> = (0..footprints.len()).collect();
    fn find(parent: &mut [usize], mut x: usize) -> usize {
        while parent[x] != x {
            parent[x] = parent[parent[x]];
            x = parent[x];
        }
        x
    }
    // the first function met in each segment of each arena
    let mut first: [Vec<usize>; 4] = segments.map(|n| vec![usize::MAX; n as usize]);
    for (i, f) in footprints.iter().enumerate() {
        for (kind, list) in [&f.ops, &f.regions, &f.blocks, &f.values]
            .into_iter()
            .enumerate()
        {
            for &seg in list {
                let slot = &mut first[kind][seg as usize];
                if *slot == usize::MAX {
                    *slot = i;
                } else {
                    let (a, b) = (find(&mut parent, i), find(&mut parent, *slot));
                    if a != b {
                        parent[a.max(b)] = a.min(b);
                    }
                }
            }
        }
    }
    let mut by_root: AHashMap<usize, Vec<usize>> = AHashMap::new();
    let mut order: Vec<usize> = Vec::new();
    for i in 0..footprints.len() {
        let root = find(&mut parent, i);
        by_root
            .entry(root)
            .or_insert_with(|| {
                order.push(root);
                Vec::new()
            })
            .push(i);
    }
    order
        .into_iter()
        .map(|r| by_root.remove(&r).expect("every root has members"))
        .collect()
}

/// Functions that cannot be told apart by their segments, with the segments they hold in the
/// four arenas: the least a shard can be made of.
#[derive(Debug, Clone)]
pub struct Unit {
    pub(crate) funcs: Vec<OpId>,
    pub(crate) segs: [Vec<u32>; 4],
    /// Ops, to balance shards by.
    pub(crate) weight: usize,
}

/// The units of a module worked out ahead (when it was converted, when its shards were joined),
/// good for as long as no slot has been made or freed since: `versions` are those of the four
/// arenas at that moment.
#[derive(Debug, Clone)]
pub struct ShardHints {
    pub(crate) versions: [u64; 4],
    pub(crate) units: Vec<Unit>,
}

/// A module split into shards. The module is borrowed until [`ShardSet::join`], so nothing can
/// look at it (its functions are not there) in the meantime.
pub struct ShardSet<'m> {
    main: &'m mut Module,
    pub shards: Vec<Module>,
    /// The ops of the module block before the split, in order.
    order: Vec<OpId>,
    /// The shard each op that was moved went to.
    /// By op index; `NOT_MOVED` for an op that stayed.
    owner: Vec<u16>,
    /// The symbol name of each op of `order`, for the symbol table afterwards.
    names: Vec<IdentifierId>,
}

impl Module {
    /// Starts every run of ops made from now on in a segment of its own: whatever follows can be
    /// lent to a shard whole. Called between top-level items (by the converter, every so many).
    pub fn align_segments(&mut self) {
        self.ops.align();
        self.regions.align();
        self.blocks.align();
        self.values.align();
    }

    /// The versions of the four arenas: what [`ShardHints`] are good against.
    pub fn arena_versions(&self) -> [u64; 4] {
        [
            self.ops.version(),
            self.regions.version(),
            self.blocks.version(),
            self.values.version(),
        ]
    }

    /// Whether `op` is a function a shard can hold.
    fn is_shardable(&self, op: OpId) -> bool {
        let flags = self.op(op).flags;
        flags.contains(OpFlags::ISOLATED_FROM_ABOVE) && !flags.contains(OpFlags::SYMBOL_TABLE)
    }

    /// The units recorded earlier, if nothing has made or freed a slot since. The hints are used
    /// up either way: a split changes the arenas.
    fn take_valid_hints(&mut self) -> Option<Vec<Unit>> {
        let hints = self.shard_hints.take()?;
        (hints.versions == self.arena_versions()).then_some(hints.units)
    }

    /// The units found by looking at every function: its segments in the four arenas, and the
    /// functions that share one joined.
    fn computed_units(&self, order: &[OpId]) -> Vec<Unit> {
        let candidates: Vec<OpId> = order
            .iter()
            .copied()
            .filter(|&op| self.is_shardable(op))
            .collect();
        let me: &Module = self;
        let footprints: Vec<Footprint> = candidates.par_iter().map(|&f| footprint(me, f)).collect();
        let groups = groups(
            &footprints,
            [
                self.ops.segment_count(),
                self.regions.segment_count(),
                self.blocks.segment_count(),
                self.values.segment_count(),
            ],
        );
        groups
            .into_iter()
            .map(|group| {
                let mut segs: [Vec<u32>; 4] = Default::default();
                let mut weight = 0;
                for &i in &group {
                    let f = &footprints[i];
                    segs[0].extend_from_slice(&f.ops);
                    segs[1].extend_from_slice(&f.regions);
                    segs[2].extend_from_slice(&f.blocks);
                    segs[3].extend_from_slice(&f.values);
                    weight += f.weight;
                }
                for list in &mut segs {
                    list.sort_unstable();
                    list.dedup();
                }
                Unit {
                    funcs: group.iter().map(|&i| candidates[i]).collect(),
                    segs,
                    weight,
                }
            })
            .collect()
    }

    /// Splits the functions of the module into at most `wanted` shards, balanced by size. `None`
    /// when it cannot be: fewer than two groups of functions, or ops that carry data a shard does
    /// not have (asm operands).
    pub fn split_shards(&mut self, wanted: usize) -> Option<ShardSet<'_>> {
        if wanted < 2 || !self.asm_operands.is_empty() {
            return None;
        }
        let block = self.module_block();
        let order: Vec<OpId> = self.block_ops(block).collect();
        let units = match self.take_valid_hints() {
            Some(units) => units,
            None => self.computed_units(&order),
        };
        if units.len() < 2 {
            return None;
        }

        // consecutive units into shards of about the same number of ops
        let total: usize = units.iter().map(|u| u.weight).sum();
        let goal = total.div_ceil(wanted.min(units.len()));
        let mut packs: Vec<Vec<usize>> = vec![Vec::new()];
        let mut weight = 0;
        for (i, unit) in units.iter().enumerate() {
            if weight >= goal && packs.len() < wanted {
                packs.push(Vec::new());
                weight = 0;
            }
            weight += unit.weight;
            packs.last_mut().expect("there is a pack").push(i);
        }

        let mut cursors = [
            self.ops.segment_count(),
            self.regions.segment_count(),
            self.blocks.segment_count(),
            self.values.segment_count(),
        ];
        let mut shards = Vec::with_capacity(packs.len());
        let mut owner = vec![NOT_MOVED; self.ops.slots()];
        let names: Vec<IdentifierId> = order.iter().map(|&op| self.op(op).sym_name).collect();
        let mut moved: Vec<Vec<OpId>> = Vec::with_capacity(packs.len());
        let mut lents = Vec::with_capacity(packs.len());
        for (k, pack) in packs.iter().enumerate() {
            let mut segs: [Vec<u32>; 4] = Default::default();
            let mut funcs = Vec::with_capacity(pack.len());
            for &i in pack {
                let unit = &units[i];
                for (mine, theirs) in segs.iter_mut().zip(&unit.segs) {
                    mine.extend_from_slice(theirs);
                }
                funcs.extend(unit.funcs.iter().copied().filter(|&f| self.is_shardable(f)));
            }
            for s in &mut segs {
                s.sort_unstable();
                s.dedup();
            }
            // room for what the shard makes: as many segments again as it holds, and a few
            let bases = [0, 1, 2, 3].map(|a| {
                let base = cursors[a];
                cursors[a] += 2 + segs[a].len() as u32;
                base
            });
            for &f in &funcs {
                owner[ArenaKey::index(f) as usize] = k as u16;
            }
            lents.push((
                (
                    self.ops.lend(&segs[0]),
                    self.regions.lend(&segs[1]),
                    self.blocks.lend(&segs[2]),
                    self.values.lend(&segs[3]),
                ),
                bases,
            ));
            moved.push(funcs);
        }
        // the module block no longer lists what is gone; `join` writes the list again
        {
            let b = self.block_mut(block);
            b.head = OpId::INVALID;
            b.tail = OpId::INVALID;
        }
        for (((ops, regions, blocks, values), bases), funcs) in lents.into_iter().zip(moved) {
            let mut shard = Module {
                buf: self.buf.clone(),
                loc_reg: self.loc_reg.clone(),
                ops: Arena::from_lent(ops, bases[0]),
                regions: Arena::from_lent(regions, bases[1]),
                blocks: Arena::from_lent(blocks, bases[2]),
                values: Arena::from_lent(values, bases[3]),
                funcs: Arena::new(),
                asm_operands: Vec::new(),
                locations: self.locations.clone(),
                capture_tables: self.capture_tables.clone(),
                spans: self.spans.clone(),
                root: OpId::INVALID,
                target: self.target.clone(),
                symbols: Default::default(),
                externs: self.externs.clone(),
                instances: Vec::new(),
                keys: self.keys,
                shard_hints: None,
            };
            shard.init_root();
            let shard_block = shard.module_block();
            for f in funcs {
                shard.append_op(shard_block, f);
            }
            shards.push(shard);
        }
        Some(ShardSet {
            main: self,
            shards,
            order,
            owner,
            names,
        })
    }
}

/// `owner` for an op that stayed where it was.
const NOT_MOVED: u16 = u16::MAX;

/// The shard `op` was moved to, if it was.
fn is_moved(owner: &[u16], op: OpId) -> Option<u16> {
    owner
        .get(ArenaKey::index(op) as usize)
        .copied()
        .filter(|&k| k != NOT_MOVED)
}

impl ShardSet<'_> {
    /// Puts everything back: what each shard holds, and what it made, returns to the module, the
    /// functions in the order they had (a function a shard erased is gone, one it made goes last).
    pub fn join(self) {
        let ShardSet {
            main,
            mut shards,
            order,
            owner,
            names,
        } = self;
        let block = main.module_block();
        let mut kept: Vec<OpId> = Vec::new();
        let mut added: Vec<OpId> = Vec::new();
        // what each shard holds when it is done is what the next split can start from
        let mut units: Vec<Unit> = Vec::with_capacity(shards.len());
        for shard in shards.iter_mut() {
            let shard_block = shard.module_block();
            let children: Vec<OpId> = shard.block_ops(shard_block).collect();
            // take the functions out of the shell, then drop the shell
            for &op in &children {
                shard.unlink_op(op);
            }
            let root = shard.root;
            shard.remove_op(root);
            added.extend(
                children
                    .iter()
                    .copied()
                    .filter(|&op| is_moved(&owner, op).is_none()),
            );
            units.push(Unit {
                funcs: children.clone(),
                segs: [
                    shard.ops.held_segments(),
                    shard.regions.held_segments(),
                    shard.blocks.held_segments(),
                    shard.values.held_segments(),
                ],
                weight: shard.ops.len(),
            });
            kept.extend(children);
            main.ops.reclaim(std::mem::take(&mut shard.ops));
            main.regions.reclaim(std::mem::take(&mut shard.regions));
            main.blocks.reclaim(std::mem::take(&mut shard.blocks));
            main.values.reclaim(std::mem::take(&mut shard.values));
        }
        // which of the functions that were moved a shard still has
        let mut alive = vec![false; main.ops.slots()];
        for &op in &kept {
            alive[ArenaKey::index(op) as usize] = true;
        }

        let mut list: Vec<OpId> = Vec::with_capacity(order.len() + added.len());
        for (position, &op) in order.iter().enumerate() {
            if is_moved(&owner, op).is_some() {
                if alive[ArenaKey::index(op) as usize] {
                    list.push(op);
                } else if names[position].is_valid() {
                    main.symbols.forget(op, Some(main.root), names[position]);
                }
            } else if main.ops.contains(op) {
                list.push(op);
            }
        }
        for &op in &added {
            let name = main.op(op).sym_name;
            if name.is_valid() {
                main.symbols.define(
                    main.root,
                    name,
                    op,
                    dark_lang_common::lexer::token_buffer::TokenIndex::INVALID,
                );
            }
        }
        list.extend(added);
        {
            let b = main.block_mut(block);
            b.head = OpId::INVALID;
            b.tail = OpId::INVALID;
        }
        for op in list {
            main.append_op(block, op);
        }
        main.shard_hints = Some(ShardHints {
            versions: main.arena_versions(),
            units,
        });
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use dark_lang_diagnostics::consumer::{Consumer, StringConsumer};
    use rayon::prelude::*;

    use crate::{
        parser::{
            ir::{context::Context, module::Module},
            pass::PassManager,
            passes::simplify,
            verify::StructuralVerifyPass,
        },
        testing::convert::run,
    };

    fn source(n: usize) -> String {
        (0..n)
            .map(|k| {
                format!(
                    "func.func @f{k}(%a: i32) -> i32 {{\n %c1 = arith.constant {k} : i32\n %c2 = arith.constant 2 : i32\n \
                     %s = arith.addi %c1, %c2 : i32\n %t = arith.addi %a, %s : i32\n func.return %t : i32\n}}\n"
                )
            })
            .collect()
    }

    /// The functions of `src` in a module where each starts in segments of its own.
    fn aligned(src: &str) -> (Arc<Context>, Module) {
        let c = run(src);
        assert!(!c.has_error, "{}", c.diagnostics);
        let mut m = Module::new(
            c.module.buf.clone(),
            c.module.loc_reg.clone(),
            c.module.target.triple.clone(),
        );
        m.target = c.module.target.clone();
        let block = m.module_block();
        for f in c
            .module
            .block_ops(c.module.module_block())
            .collect::<Vec<_>>()
        {
            m.align_segments();
            let copy = c.module.copy_subtree_to(&mut m, f);
            m.append_op(block, copy);
        }
        (c.ctx, m)
    }

    fn text(ctx: &Context, m: &Module) -> String {
        let mut out = String::new();
        crate::parser::ir::dumper::Writer::new(&mut out)
            .write_module(ctx, m)
            .unwrap();
        out
    }

    /// Names a pass made (`%r12`, `%a40`) come from ids, which differ between a shard and the
    /// whole; the rest of the text must not.
    fn without_made_names(text: &str) -> String {
        let mut out = String::new();
        let mut chars = text.chars().peekable();
        while let Some(c) = chars.next() {
            out.push(c);
            if c == '%' && matches!(chars.peek(), Some('r' | 'a')) {
                let letter = chars.next().unwrap();
                out.push(letter);
                if chars.peek().is_some_and(char::is_ascii_digit) {
                    out.push('N');
                    while chars.peek().is_some_and(char::is_ascii_digit) {
                        chars.next();
                    }
                }
            }
        }
        out
    }

    fn simplified(ctx: &Arc<Context>, m: &mut Module) {
        let consumer: Arc<dyn Consumer> = StringConsumer::new();
        let codes = dark_lang_diagnostics::code_registry();
        PassManager::new()
            .add(simplify())
            .run(ctx, m, &consumer, &codes)
            .expect("simplify runs");
    }

    #[test]
    fn a_pass_on_the_shards_does_what_it_does_on_the_whole() {
        let src = source(9);
        let (ctx, mut whole) = aligned(&src);
        simplified(&ctx, &mut whole);

        let (ctx2, mut split) = aligned(&src);
        let before = text(&ctx2, &split);
        {
            let mut set = split.split_shards(3).expect("nine aligned functions split");
            assert_eq!(set.shards.len(), 3);
            set.shards
                .par_iter_mut()
                .for_each(|shard| simplified(&ctx2, shard));
            set.join();
        }
        let after = text(&ctx2, &split);
        assert_ne!(before, after, "the pass did something");
        assert_eq!(
            without_made_names(&after),
            without_made_names(&text(&ctx, &whole))
        );
        assert!(
            after.find("@f0").unwrap() < after.find("@f8").unwrap(),
            "the functions keep their order"
        );

        // what came back is a sound module
        let consumer: Arc<dyn Consumer> = StringConsumer::new();
        let codes = dark_lang_diagnostics::code_registry();
        PassManager::new()
            .add(StructuralVerifyPass)
            .run(&ctx2, &mut split, &consumer, &codes)
            .expect("the joined module verifies");
    }

    #[test]
    fn a_module_whose_functions_share_segments_is_not_split() {
        let mut c = run(&source(9));
        assert!(
            c.module.split_shards(3).is_none(),
            "one group: every segment holds pieces of neighbours"
        );
    }

    #[test]
    fn the_shards_have_their_own_ids_for_what_they_make_and_the_whole_gets_them_back() {
        let (ctx, mut m) = aligned(&source(6));
        let ops_before = m.ops.len();
        let mut set = m.split_shards(2).expect("splits");
        set.shards
            .par_iter_mut()
            .for_each(|shard| simplified(&ctx, shard));
        // what the shards hold, less the root op each made for itself, plus the module's own
        let made: usize = set.shards.iter().map(|s| s.ops.len() - 1).sum::<usize>() + 1;
        set.join();
        assert_eq!(
            m.ops.len(),
            made,
            "everything the shards hold is back and nothing else"
        );
        assert!(
            m.ops.len() < ops_before + 6,
            "{} {}",
            m.ops.len(),
            ops_before
        );
    }

    #[test]
    fn the_pass_manager_runs_function_passes_on_shards() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        use crate::instrument::{Instrumentation, PassEvent};
        use crate::parser::passes::{LowerPass, Mem2RegPass};

        struct Count(Arc<AtomicUsize>);
        impl Instrumentation for Count {
            fn before_pass(&self, event: &PassEvent<'_>) {
                if event.pass == "simplify" {
                    self.0.fetch_add(1, Ordering::Relaxed);
                }
            }
        }

        let src = source(12);
        let consumer: Arc<dyn Consumer> = StringConsumer::new();
        let codes = dark_lang_diagnostics::code_registry();
        let run = |sharded: bool| {
            let (ctx, mut m) = aligned(&src);
            let runs = Arc::new(AtomicUsize::new(0));
            let mut manager = PassManager::new();
            manager
                .add(LowerPass::default())
                .add(Mem2RegPass)
                .add(simplify())
                .instrument(Count(runs.clone()));
            manager
                .threads(4)
                .shard_min_ops(if sharded { 0 } else { usize::MAX });
            manager
                .run(&ctx, &mut m, &consumer, &codes)
                .expect("the pipeline runs");
            (text(&ctx, &m), runs.load(Ordering::Relaxed))
        };
        let (whole, whole_runs) = run(false);
        let (split, split_runs) = run(true);
        assert_eq!(whole_runs, 1, "one run over the whole module");
        assert!(split_runs > 1, "one run per shard, got {split_runs}");
        assert_eq!(without_made_names(&split), without_made_names(&whole));
    }

    /// `DIL_BIG=file cargo test --release -p dark-lang-dil shard::tests::cost -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn cost() {
        use std::time::Instant;
        let src =
            std::fs::read_to_string(std::env::var("DIL_BIG").expect("DIL_BIG names a .dil file"))
                .unwrap();
        let consumer: Arc<dyn Consumer> = StringConsumer::new();
        let codes = dark_lang_diagnostics::code_registry();

        let mut whole = run(&src);
        let t = Instant::now();
        PassManager::new()
            .add(simplify())
            .run(&whole.ctx, &mut whole.module, &consumer, &codes)
            .unwrap();
        let sequential = t.elapsed();
        let expected = whole.module.ops.len();
        drop(whole);

        let mut c = run(&src);
        let t = Instant::now();
        let mut set = c
            .module
            .split_shards(rayon::current_num_threads())
            .expect("the converted module splits");
        let split = t.elapsed();
        let shards = set.shards.len();

        let t = Instant::now();
        set.shards.par_iter_mut().for_each(|shard| {
            PassManager::new()
                .add(simplify())
                .run(&c.ctx, shard, &consumer, &codes)
                .unwrap();
        });
        let parallel = t.elapsed();

        let t = Instant::now();
        set.join();
        let join = t.elapsed();
        eprintln!(
            "{shards} shards\n sequential simplify   {sequential:?}\n split (zero copy)     {split:?}\n simplify in parallel  {parallel:?}\n join                  {join:?}\n split+parallel+join   {:?}",
            split + parallel + join
        );
        assert_eq!(
            c.module.ops.len(),
            expected,
            "the same ops are left as when run whole"
        );
    }
}
