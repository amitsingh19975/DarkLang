//! Tiering: which functions leave the VM for native code, and when.
//!
//! The VM runs everything first. It reports each call ([`Tiering::called`]); a function whose count reaches the policy's threshold is
//! handed to a background thread, which builds the MLIR module for the program once (the IR it compiles from is its own, so the VM's
//! IR is never shared), adds it to the ORC JIT, looks the function up (compiling it) and **patches its entry cell** in the shared
//! [`Runtime`]. Nobody waits: calls already running finish on the old entry, the next call takes the new one. A function marked
//! `force-jit` is requested at start, with no counting.
//!
//! A function that fails to build or compile stays in the VM for good (its failure is kept, see [`Tiering::outcome`]); it is not retried.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::mpsc::{Receiver, Sender, channel};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use dark_lang_adt::{
    atomic_bitset::AtomicBitSet,
    dom_tree::KeyedDomTree,
    map::{ConcurrentMap, FastMap, FastSet},
};
use dark_lang_common::{
    index::Index as _,
    runtime::{FuncId, Runtime, Tier},
};
use dark_lang_dil::parser::ir::mlir::{MlirAttr, ir_attr};

use dark_lang_dil::vm::{
    ffi::Signature,
    osr::{OsrEntry, OsrHook, OsrSite, OsrUnit},
};

use crate::{build, frontend, jit, orc::OrcJit};

/// The requests the JIT thread has not started, hottest first: the most calls (counted *now*, a function that kept running while it waited has
/// moved up), or the most trips round a loop; the older of equals. What is compiled first is what pays most, and a burst of requests (a program
/// that starts hot everywhere) is not served in the order it was asked.
#[derive(Default)]
struct Queue {
    items: Vec<(u64, u64, Request)>,
    next: u64,
}

impl Queue {
    fn push(&mut self, priority: u64, request: Request) {
        self.next += 1;
        self.items.push((self.next, priority, request));
    }

    fn is_empty(&self) -> bool {
        self.items.is_empty()
    }

    /// The hottest request now.
    fn pop(&mut self, runtime: &Runtime) -> Option<Request> {
        let heat = |request: &Request, asked: u64| match request {
            Request::Func(id) => u64::from(runtime.calls(*id)).max(asked),
            Request::Osr(_) | Request::Deopt(_) => asked,
        };
        let best = (0..self.items.len()).max_by(|&a, &b| {
            let (x, y) = (&self.items[a], &self.items[b]);
            // older (smaller sequence number) first among equals
            heat(&x.2, x.1).cmp(&heat(&y.2, y.1)).then(y.0.cmp(&x.0))
        })?;
        Some(self.items.remove(best).2)
    }
}

/// A request, with how hot what it asks for is.
struct Asked {
    priority: u64,
    request: Request,
}

/// What the worker is asked to do.
enum Request {
    /// Compile a function (it becomes the entry of its cell).
    Func(FuncId),
    /// Compile native code that continues a function from a loop header (see [`dark_lang_dil::vm::osr`]).
    Osr(OsrJob),
    /// Compile a function without the blocks that never ran, which give the call back to the interpreter (see [`dark_lang_dil::vm::deopt`]).
    Deopt(DeoptJob),
}

struct DeoptJob {
    unit: OsrUnit,
    function: String,
    func: dark_lang_dil::parser::ir::ids::OpId,
    /// The blocks left to the interpreter: the position in the function, and the entry of the VM that runs it on from there.
    rare: Vec<(usize, dark_lang_dil::vm::deopt::Resume)>,
}

#[derive(Clone)]
struct OsrJob {
    unit: OsrUnit,
    function: String,
    func: dark_lang_dil::parser::ir::ids::OpId,
    header: usize,
}

/// What became of a request to continue a loop in native code.
#[derive(Clone)]
enum OsrState {
    Pending,
    /// The address, the signature, and (for code made from an instrumented copy) the values to pass, which are not always the ones the VM's own plan names.
    Ready(
        usize,
        Signature,
        Option<Vec<dark_lang_dil::parser::ir::ids::ValueId>>,
    ),
    Failed(String),
}

/// How many entries of a loop header before it is worth asking for native code (what `dark-dbg` and the examples use).
pub const OSR_THRESHOLD: u32 = 2000;

/// The level functions are first made at (the quickest to make); they are made again at the policy's level when the JIT is idle.
const QUICK_LEVEL: u8 = 0;

/// When a function is worth compiling.
#[derive(Clone, Copy, Debug)]
pub struct Policy {
    /// Calls before a function is handed to the JIT.
    pub threshold: u32,
    /// The optimization level (0 to 3) of the native code.
    pub level: u8,
    /// Check the loads and stores of the native code against the heap's blocks (the `check-accesses` pass puts the questions in; the VM defines what they call). A refused access ends
    /// the process with the report and the native stack. Loops stay in the interpreter meanwhile.
    pub check: bool,
}

impl Default for Policy {
    fn default() -> Self {
        Policy {
            threshold: 1000,
            level: 2,
            check: false,
        }
    }
}

/// What became of a function that was handed to the JIT.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Outcome {
    /// Its entry cell points at native code.
    Native,
    /// It stays in the VM, and why.
    Failed(String),
}

/// What the arguments of a function were in the calls the VM interpreted: the same integer every time, or not.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Seen {
    Nothing,
    Always(i64),
    /// A float that was the same bit for bit every time (its `f64` bits).
    Float(u64),
    /// A memref: the sizes of its dimensions were these every time (a descriptor's words, as the VM passes one).
    Sizes(SizesOf),
    Varied,
}

/// Up to this many dimensions are looked at.
const MAX_RANK: usize = 4;
type SizesOf = ([i64; MAX_RANK], u8);

/// Extracted descriptor metadata from a VM memref value: `(aligned_ptr, sizes, strides, rank)`.
struct MemrefMeta {
    base_ptr: u64,
    sizes: [i64; MAX_RANK],
    strides: [i64; MAX_RANK],
    rank: u8,
}

fn memref_meta(arg: &dark_lang_dil::vm::Value) -> Option<MemrefMeta> {
    let dark_lang_dil::vm::Value::Struct(fields) = arg else {
        return None;
    };
    let words = dark_lang_dil::vm::boxed::descriptor_words(fields).ok()?;
    if words.len() < 5 || words.len() % 2 == 0 {
        return None;
    }
    let rank = (words.len() - 3) / 2;
    if rank > MAX_RANK {
        return None;
    }
    let mut sizes = [0; MAX_RANK];
    let mut strides = [0; MAX_RANK];
    sizes[..rank].copy_from_slice(&words[3..3 + rank]);
    strides[..rank].copy_from_slice(&words[3 + rank..3 + 2 * rank]);
    Some(MemrefMeta {
        base_ptr: words[1] as u64,
        sizes,
        strides,
        rank: rank as u8,
    })
}

/// The sizes in a memref descriptor value, when it is one.
fn sizes_of(arg: &dark_lang_dil::vm::Value) -> Option<SizesOf> {
    let m = memref_meta(arg)?;
    Some((m.sizes, m.rank))
}

/// The field-0 integer tag of a non-memref struct/enum value, when present.
fn tag_of(arg: &dark_lang_dil::vm::Value) -> Option<i64> {
    if memref_meta(arg).is_some() {
        return None;
    }
    let dark_lang_dil::vm::Value::Struct(fields) = arg else {
        return None;
    };
    match fields.first() {
        Some(dark_lang_dil::vm::Value::Int(tag)) => Some(*tag),
        _ => None,
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum SeenStrides {
    Nothing,
    Always(SizesOf),
    Varied,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum SeenTag {
    Nothing,
    Always(i64),
    Varied,
}

/// How many calls of a function are looked at: the first ones say what the arguments usually are.
const SAMPLES: u32 = 256;
/// How many calls must have been looked at before a function is speculated about.
const MIN_SAMPLES: u32 = 8;

#[derive(Default)]
struct Profile {
    calls: u32,
    args: Vec<Seen>,
    strides: Vec<SeenStrides>,
    tags: Vec<SeenTag>,
    /// Pairs of 1D memref arg indices `(i, j)` (`i < j`) and whether they have remained disjoint.
    disjoint: Vec<(usize, usize, bool)>,
}

/// The argument profiles, one slot per function.
struct Profiles {
    slots: Vec<(std::sync::atomic::AtomicBool, Mutex<Profile>)>,
}

impl Profiles {
    fn new(functions: usize) -> Profiles {
        Profiles {
            slots: (0..functions)
                .map(|_| (std::sync::atomic::AtomicBool::new(false), Mutex::default()))
                .collect(),
        }
    }

    fn note(&self, id: FuncId, args: &[dark_lang_dil::vm::Value]) {
        let Some((full, slot)) = self.slots.get(id.0 as usize) else {
            return;
        };
        if full.load(std::sync::atomic::Ordering::Relaxed) {
            return;
        }
        let mut profile = slot.lock().expect("not poisoned");
        if profile.args.len() < args.len() {
            profile.args.resize(args.len(), Seen::Nothing);
            profile.strides.resize(args.len(), SeenStrides::Nothing);
            profile.tags.resize(args.len(), SeenTag::Nothing);
        }
        let mut mems: Vec<(usize, MemrefMeta)> = Vec::new();
        for (idx, arg) in args.iter().enumerate() {
            let meta = memref_meta(arg);
            profile.args[idx] = match (profile.args[idx], arg) {
                (Seen::Nothing, dark_lang_dil::vm::Value::Int(n)) => Seen::Always(*n),
                (Seen::Always(before), dark_lang_dil::vm::Value::Int(n)) if before == *n => {
                    Seen::Always(before)
                }
                (Seen::Nothing, dark_lang_dil::vm::Value::Float(x)) => Seen::Float(x.to_bits()),
                (Seen::Float(before), dark_lang_dil::vm::Value::Float(x)) if before == x.to_bits() => {
                    Seen::Float(before)
                }
                (Seen::Nothing, other) => sizes_of(other).map_or(Seen::Varied, Seen::Sizes),
                (Seen::Sizes(before), other) if sizes_of(other) == Some(before) => {
                    Seen::Sizes(before)
                }
                _ => Seen::Varied,
            };
            profile.strides[idx] = match (profile.strides[idx], &meta) {
                (SeenStrides::Nothing, Some(m)) => SeenStrides::Always((m.strides, m.rank)),
                (SeenStrides::Always(before), Some(m)) if before == (m.strides, m.rank) => {
                    SeenStrides::Always(before)
                }
                _ => SeenStrides::Varied,
            };
            profile.tags[idx] = match (profile.tags[idx], tag_of(arg)) {
                (SeenTag::Nothing, Some(t)) => SeenTag::Always(t),
                (SeenTag::Always(before), Some(t)) if before == t => SeenTag::Always(before),
                _ => SeenTag::Varied,
            };
            if let Some(m) = meta
                && m.rank == 1
                && m.base_ptr != 0
            {
                mems.push((idx, m));
            }
        }
        if mems.len() >= 2 {
            for a in 0..mems.len() {
                for b in (a + 1)..mems.len() {
                    let (ia, ma) = (&mems[a].0, &mems[a].1);
                    let (ib, mb) = (&mems[b].0, &mems[b].1);
                    // Conservative 8-byte upper bound per element for VM disjointness sampling.
                    let span_a = (ma.sizes[0].max(0) as u64).saturating_mul(8);
                    let span_b = (mb.sizes[0].max(0) as u64).saturating_mul(8);
                    let end_a = ma.base_ptr.saturating_add(span_a);
                    let end_b = mb.base_ptr.saturating_add(span_b);
                    let disjoint_now = end_a <= mb.base_ptr || end_b <= ma.base_ptr;
                    if let Some(entry) = profile
                        .disjoint
                        .iter_mut()
                        .find(|(x, y, _)| *x == *ia && *y == *ib)
                    {
                        entry.2 &= disjoint_now;
                    } else if profile.calls == 0 {
                        profile.disjoint.push((*ia, *ib, disjoint_now));
                    }
                }
            }
        }
        profile.calls += 1;
        if profile.calls >= SAMPLES {
            full.store(true, std::sync::atomic::Ordering::Relaxed);
        }
    }

    /// The parameters (position and value) that were the same in every call looked at, when enough were.
    #[allow(clippy::type_complexity)]
    fn constants(
        &self,
        id: FuncId,
    ) -> (
        Vec<(usize, i64)>,
        Vec<(usize, usize, i64)>,
        Vec<(usize, u64)>,
        Vec<(usize, usize, i64)>,
        Vec<(usize, usize)>,
        Vec<(usize, i64)>,
    ) {
        let Some((_, slot)) = self.slots.get(id.0 as usize) else {
            return Default::default();
        };
        let profile = slot.lock().expect("not poisoned");
        if profile.calls < MIN_SAMPLES {
            return Default::default();
        }
        let (mut values, mut dims, mut floats, mut strides, mut tags) =
            (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
        for (i, s) in profile.args.iter().enumerate() {
            match s {
                Seen::Always(n) => values.push((i, *n)),
                Seen::Float(bits) => floats.push((i, *bits)),
                Seen::Sizes((sizes, rank)) => {
                    dims.extend((0..*rank as usize).map(|k| (i, k, sizes[k])));
                }
                _ => {}
            }
        }
        for (i, st) in profile.strides.iter().enumerate() {
            if let SeenStrides::Always((st_arr, rank)) = st {
                strides.extend((0..*rank as usize).map(|k| (i, k, st_arr[k])));
            }
        }
        let noalias: Vec<(usize, usize)> = profile
            .disjoint
            .iter()
            .filter_map(|&(a, b, ok)| ok.then_some((a, b)))
            .collect();
        for (i, tg) in profile.tags.iter().enumerate() {
            if let SeenTag::Always(t) = tg {
                tags.push((i, *t));
            }
        }
        (values, dims, floats, strides, noalias, tags)
    }
}

#[derive(Default)]
struct Shared {
    /// Set to make the JIT build every function as written (for comparing, see [`Tiering::disable_speculation`]).
    no_speculation: AtomicBool,
    /// Set to stop the JIT from making private copies of functions to inline (see [`Tiering::disable_inlining`]).
    no_inlining: AtomicBool,
    /// What the JIT bet on for a function, when it did (see [`build::Speculation`]).
    speculations: ConcurrentMap<FuncId, build::Speculation>,
    /// The bets given up because the calls did not fit them.
    withdrawn: AtomicBitSet,
    /// The functions built without their rare blocks, and which blocks (positions).
    deopted: ConcurrentMap<FuncId, Vec<usize>>,
    /// The functions built without their rare blocks that gave the calls back too often, and went back to the interpreter.
    deopt_failed: AtomicBitSet,
    /// Set to build every function with all its blocks (see [`Tiering::disable_deopt`]).
    no_deopt: AtomicBool,
    outcomes: ConcurrentMap<FuncId, Outcome>,
    /// The loops that were asked for: `(function, header block)` and how it went.
    osr: ConcurrentMap<(String, usize), OsrState>,
    /// Requests sent and not finished.
    pending: Mutex<usize>,
    idle: Condvar,
}

pub struct Tiering {
    runtime: Arc<Runtime>,
    policy: Policy,
    shared: Arc<Shared>,
    requested: AtomicBitSet,
    sender: Mutex<Option<Sender<Asked>>>,
    osr_threshold: AtomicU32,
    worker: Mutex<Option<JoinHandle<()>>>,
    functions: Vec<(String, FuncId)>,
    profiles: Arc<Profiles>,
}

/// Prepared copy of a VM module for OSR compilation, shared between quick and full tiers so both
/// build from identical IR and live-in signatures without repeating the optimization passes.
struct OsrPrepared {
    copy: dark_lang_dil::parser::ir::module::Module,
    at: usize,
    header_block: dark_lang_dil::parser::ir::ids::BlockId,
    inputs: Vec<dark_lang_dil::parser::ir::ids::ValueId>,
    /// Secondary outermost loop headers reachable from `at`, `(block_pos, block_id, live_inputs)`,
    /// so quick-tier OSR code can upgrade to full-tier even if the first loop finishes early.
    extra_headers: Vec<(
        usize,
        dark_lang_dil::parser::ir::ids::BlockId,
        Vec<dark_lang_dil::parser::ir::ids::ValueId>,
    )>,
}

/// The native side, made when the first request arrives: the program compiled once for MLIR (the IR is read, never changed), the MLIR
/// context, the JIT, and which functions are compiled already. Each request adds a module with the function and the functions it calls that
/// are not compiled yet, not the whole program.
struct Native {
    orc: Arc<OrcJit>,
    compiled: crate::frontend::Compiled,
    context: melior::Context,
    done: FastSet<String>,
    /// Whether the program's static data is still to be put in the runtime (the first module does it).
    first: bool,
    level: u8,
    /// Whether the code asks the runtime about its accesses (`Policy::check`).
    check: bool,
    /// The addresses of the functions registered by name for stack traces: forgotten when this JIT goes away (its memory is reused).
    registered: Vec<usize>,
    /// The bets in force: the function, and the counters of how its calls fit (see [`build::Speculation::counters`]).
    bets: Vec<Bet>,
    /// The bet on each function that has one (the private copies of it made for inlining carry it too).
    speculated: FastMap<String, build::Speculation>,
    /// The functions made at the quick level that are to be made again at `level` when the JIT has nothing else to do.
    upgrades: VecDeque<Vec<String>>,
    /// Speculated functions made at the quick level to be upgraded to `level` in the background.
    spec_upgrades: VecDeque<(String, FuncId, build::Speculation)>,
    /// How many groups have ever been put in `upgrades` (the worker counts them as work to wait for).
    upgrades_queued: usize,
    /// Loops made quickly to be upgraded at `level`: `(job, prepared, cells)` where `cells[0]` is
    /// the primary header and `cells[1..]` correspond to `prepared.extra_headers`.
    osr_upgrades: VecDeque<(OsrJob, OsrPrepared, Vec<Arc<AtomicU64>>)>,
    /// Keeps OSR upgrade cells alive at stable heap addresses for the lifetime of this JIT.
    osr_cells: Vec<Arc<AtomicU64>>,
    /// How many modules have private copies of other functions (`f$inl`, `f$inl1`, …): the JIT has one namespace, so each module names its copies apart.
    copies: u32,
    /// The functions that have been made again (`f$full` exists).
    full: FastSet<String>,
    /// The group whose code is being generated (the looking up of its functions, which makes LLVM generate them, is on another thread) while the next group is built
    /// and optimized here: its entries are patched when this is done.
    finalizing: Option<Finalizing>,
}

struct Finalizing {
    ready: Vec<(String, FuncId)>,
    lookups: std::thread::JoinHandle<Result<Vec<usize>, String>>,
}

struct Bet {
    id: FuncId,
    name: String,
    speculation: build::Speculation,
    /// How many times the bet was made again after it did not hold.
    rebets: u32,
}

impl Bet {
    /// How many calls fit the bet and how many did not.
    fn counts(&self) -> (u64, u64) {
        // SAFETY: the counters are memory the runtime owns for as long as it lives; a torn read only makes a count a little off
        unsafe {
            let p = self.speculation.counters as *const u64;
            (p.read_volatile(), p.add(1).read_volatile())
        }
    }

    /// The values of the last call that did not fit, in the order of the checks (the parameters, then the sizes, floats, strides, noalias, hot tags).
    fn missed(&self) -> Vec<i64> {
        let s = &self.speculation;
        let n = s.args.len()
            + s.dims.len()
            + s.floats.len()
            + s.strides.len()
            + s.noalias_pairs.len()
            + s.hot_tags.len();
        (0..n)
            .map(|i| {
                // SAFETY: as above
                unsafe {
                    ((self.speculation.counters + crate::speculate::RECORDS) as *const i64)
                        .add(i)
                        .read_volatile()
                }
            })
            .collect()
    }
}

/// A function built without its rare blocks goes back to the interpreter after it gave this many calls back.
const RESUME_LIMIT: u32 = 32;

/// The most times a bet is made again.
const MAX_REBETS: u32 = 2;

/// A bet is given up when it is wrong for this share of the calls (a fifth), and at least this many calls were wrong.
const MISS_LIMIT: u64 = 256;

impl Drop for Native {
    fn drop(&mut self) {
        dark_lang_dil::vm::heap::unregister_native(&self.registered);
    }
}

/// The symbols the ops under `root` call, or take the address of.
fn references(
    ctx: &dark_lang_dil::parser::ir::context::Context,
    module: &dark_lang_dil::parser::ir::module::Module,
    root: dark_lang_dil::parser::ir::ids::OpId,
) -> Vec<String> {
    use dark_lang_dil::parser::{ir::attr::AttrValue, passes::to_mlir::visit};
    let mut found = Vec::new();
    visit(module, root, &mut |op| {
        // a call, or a function used as a value (its address goes to `pthread_create`, say): both need the callee compiled. The calls of the
        // dialects that are lowered to `func.call` (`spirv.FunctionCall`, `wasmssa.call`) name the callee in the same `callee` attribute.
        let key = match module.get_string(module.op(op).name) {
            "func.constant" => "value",
            "llvm.mlir.addressof" => "global_name",
            _ => "callee",
        };
        match ir_attr(ctx, module, op, key) {
            Some(MlirAttr::Ir(AttrValue::SymbolRef(path, _))) => {
                if let Some(callee) = path.last() {
                    found.push(module.get_ident(*callee).to_owned());
                }
            }
            Some(MlirAttr::Ir(AttrValue::Id(id, _))) => found.push(module.get_ident(id).to_owned()),
            _ => {}
        }
        true
    });
    found
}

/// The names of the functions `name` calls, directly or not, that are defined in the program and not in `done`; `name` too.
fn reachable(
    compiled: &crate::frontend::Compiled,
    name: &str,
    done: &FastSet<String>,
) -> FastSet<String> {
    let module = &compiled.module;
    let functions: FastMap<&str, dark_lang_dil::parser::ir::ids::OpId> = module
        .block_ops(module.module_block())
        .filter(|&op| {
            module.op(op).sym_name.is_valid()
                && module
                    .op(op)
                    .regions
                    .iter()
                    .any(|&r| !module.region(r).blocks.is_empty())
        })
        .map(|op| (module.get_ident(module.op(op).sym_name), op))
        .collect();
    let mut seen = FastSet::default();
    let mut pending = vec![name.to_owned()];
    while let Some(next) = pending.pop() {
        if done.contains(&next) || !seen.insert(next.clone()) {
            continue;
        }
        if let Some(&root) = functions.get(next.as_str()) {
            pending.extend(references(&compiled.ctx, module, root));
        }
    }
    seen.retain(|n| functions.contains_key(n.as_str()));
    seen
}

/// Discovers up to 4 outermost secondary loop headers reachable from `plan.header` inside
/// `plan.blocks`, so quick-tier OSR code can transition to full-tier on subsequent loops too.
fn secondary_loop_headers(
    module: &dark_lang_dil::parser::ir::module::Module,
    func: dark_lang_dil::parser::ir::ids::OpId,
    blocks: &[dark_lang_dil::parser::ir::ids::BlockId],
    plan: &dark_lang_dil::vm::osr::Plan,
) -> Vec<(
    usize,
    dark_lang_dil::parser::ir::ids::BlockId,
    Vec<dark_lang_dil::parser::ir::ids::ValueId>,
)> {
    use dark_lang_dil::parser::ir::ids::{BlockId, ValueId};

    let Some(&entry) = blocks.first() else {
        return Vec::new();
    };
    let dom = KeyedDomTree::build(entry, |b: BlockId, out: &mut Vec<BlockId>| {
        let tail = module.block(b).tail;
        if tail.is_valid() {
            out.extend(module.op(tail).successors.iter().map(|s| s.block));
        }
    });
    let in_plan: FastSet<BlockId> = plan.blocks.iter().copied().collect();

    // Candidate secondary loop headers: blocks in `plan.blocks` (other than `plan.header`)
    // that dominate at least one predecessor inside `plan.blocks`.
    let mut candidates: Vec<BlockId> = Vec::new();
    for &b in &plan.blocks {
        if b == plan.header {
            continue;
        }
        let is_header = plan.blocks.iter().any(|&p| {
            let tail = module.block(p).tail;
            tail.is_valid()
                && module.op(tail).successors.iter().any(|s| s.block == b)
                && dom.dominates(b, p)
        });
        if is_header {
            candidates.push(b);
        }
    }
    if candidates.is_empty() {
        return Vec::new();
    }

    // Check reachability within `plan.blocks` so inner headers nested inside another secondary
    // loop header are skipped (only outermost secondary loops need their own full-tier entry).
    let reaches = |from: BlockId, target: BlockId| -> bool {
        let mut seen = FastSet::default();
        let mut stack = vec![from];
        while let Some(cur) = stack.pop() {
            let tail = module.block(cur).tail;
            if !tail.is_valid() {
                continue;
            }
            for s in &module.op(tail).successors {
                if s.block == target {
                    return true;
                }
                if in_plan.contains(&s.block) && seen.insert(s.block) {
                    stack.push(s.block);
                }
            }
        }
        false
    };

    let mut available: FastSet<ValueId> = plan.inputs.iter().copied().collect();
    for &b in &plan.blocks {
        available.extend(module.block(b).args.iter().copied());
        for op in module.block_ops(b) {
            available.extend(module.op(op).results.iter().map(|&(r, _)| r));
        }
    }

    let mut out = Vec::new();
    for &h in &candidates {
        let nested = candidates
            .iter()
            .any(|&other| other != h && dom.dominates(other, h) && reaches(h, other));
        if nested {
            continue;
        }
        let Some(pos) = blocks.iter().position(|&b| b == h) else {
            continue;
        };
        let Some(sub) = dark_lang_dil::vm::osr::native_plan(module, func, pos) else {
            continue;
        };
        if sub.inputs.iter().all(|v| available.contains(v)) {
            out.push((pos, h, sub.inputs));
            if out.len() >= 4 {
                break;
            }
        }
    }
    out
}

impl Native {
    /// Prepares a copy of the VM's module for OSR compilation once so both quick and full tiers
    /// build from the exact same optimized IR and live-in value list.
    fn prepare_osr(&self, job: &OsrJob) -> Result<OsrPrepared, String> {
        let original = job.unit.module();
        let region = *original
            .op(job.func)
            .regions
            .first()
            .ok_or("a function with no body")?;
        let header = *original
            .region(region)
            .blocks
            .get(job.header)
            .ok_or("no such block")?;
        let mut copy = original.clone();
        if self.check {
            frontend::instrument(job.unit.ctx(), &mut copy)?;
        } else {
            frontend::lower_asserts(job.unit.ctx(), &mut copy)?;
        }
        frontend::optimize(job.unit.ctx(), &mut copy)?;
        let region = *copy
            .op(job.func)
            .regions
            .first()
            .ok_or("a function with no body")?;
        let blocks = copy.region(region).blocks.to_vec();
        let at = blocks
            .iter()
            .position(|b| *b == header)
            .ok_or("the loop header is gone from the optimized copy")?;
        let plan = dark_lang_dil::vm::osr::native_plan(&copy, job.func, at)
            .ok_or("this loop cannot be continued in native code")?;
        let extra_headers = if self.level > QUICK_LEVEL {
            secondary_loop_headers(&copy, job.func, &blocks, &plan)
        } else {
            Vec::new()
        };
        Ok(OsrPrepared {
            copy,
            at,
            header_block: plan.header,
            inputs: plan.inputs,
            extra_headers,
        })
    }

    /// Compiles the continuation of a loop (see [`build::build_osr`]) from a prepared copy and returns
    /// the address of its boxed entry, its signature, and the live-in values it takes.
    fn compile_osr(
        &mut self,
        runtime: &Runtime,
        job: &OsrJob,
        prepared: &OsrPrepared,
        level: u8,
        tag: &str,
        upgrade_cells: &[Arc<AtomicU64>],
    ) -> Result<
        (
            usize,
            Signature,
            Option<Vec<dark_lang_dil::parser::ir::ids::ValueId>>,
        ),
        String,
    > {
        self.make_referenced(runtime, job.unit.ctx(), &prepared.copy, job.func)?;
        let name = format!("{}$osr{}{tag}", job.function, job.header);
        // the functions made earlier that are worth inlining into the loop get a private copy in its module (a call of one through its entry cell is not inlined)
        let own: FastSet<String> = std::iter::once(job.function.clone()).collect();
        let mut inlines = self.choose_inlines(runtime, &own);
        let generation = self.next_copies();
        for i in &mut inlines {
            i.generation = generation;
        }
        let mut polls = Vec::new();
        if let Some(primary) = upgrade_cells.first() {
            polls.push(build::OsrPoll {
                block: prepared.header_block,
                cell: Arc::as_ptr(primary) as u64,
                inputs: prepared.inputs.clone(),
            });
            for ((_, blk, inputs), cell) in
                prepared.extra_headers.iter().zip(upgrade_cells.iter().skip(1))
            {
                polls.push(build::OsrPoll {
                    block: *blk,
                    cell: Arc::as_ptr(cell) as u64,
                    inputs: inputs.clone(),
                });
            }
        }
        let extra_entries: Vec<(usize, String)> = if upgrade_cells.is_empty() && !tag.is_empty() {
            prepared
                .extra_headers
                .iter()
                .map(|&(pos, _, _)| (pos, format!("{}$osr{pos}{tag}", job.function)))
                .collect()
        } else {
            Vec::new()
        };
        let (mut module, sig) = build::build_osr_inlining(
            &self.context,
            job.unit.ctx(),
            &prepared.copy,
            job.func,
            prepared.at,
            &name,
            &inlines,
            &polls,
            &extra_entries,
        )?;
        jit::lower_with(&self.context, &mut module, level > QUICK_LEVEL)?;
        self.orc.publish(runtime)?;
        self.orc.add_module(&module, level)?;
        Ok((
            self.orc.lookup(&format!("{name}$boxed"))?,
            sig,
            Some(prepared.inputs.clone()),
        ))
    }

    /// Builds a function from the VM's own code (blocks and branches) without the blocks that never ran: they call the VM's entry that runs the function on
    /// from there. The cell of the function is patched to it.
    fn compile_deopt(
        &mut self,
        runtime: &Runtime,
        job: &DeoptJob,
    ) -> Result<(FuncId, Vec<usize>), String> {
        let Some(dark_lang_common::runtime::Symbol::Func(id)) = runtime.lookup(&job.function) else {
            return Err("not a function of the program".into());
        };
        let module = job.unit.module();
        let region = *module
            .op(job.func)
            .regions
            .first()
            .ok_or("a function with no body")?;
        let blocks = module.region(region).blocks.to_vec();
        let mut stubs = FastMap::default();
        for (position, resume) in &job.rare {
            let Some(&block) = blocks.get(*position) else { continue };
            let symbol = format!("{}$resume{position}", job.function);
            runtime.export(&symbol, resume.address);
            stubs.insert(
                block,
                build::DeoptStub {
                    symbol,
                    inputs: resume.inputs.clone(),
                    header_args: resume.header_args,
                    params: resume.sig.params.clone(),
                    ret: resume.sig.ret,
                },
            );
        }
        self.make_referenced(runtime, job.unit.ctx(), module, job.func)?;
        let name = format!("{}$d", job.function);
        let (mut built, _) = build::build_deopt(
            &self.context,
            job.unit.ctx(),
            module,
            job.func,
            &name,
            &stubs,
        )?;
        jit::lower(&self.context, &mut built)?;
        self.orc.publish(runtime)?;
        self.orc.add_module(&built, self.level)?;
        let address = self.orc.lookup(&format!("{name}$boxed"))?;
        let seen = runtime.entry(id);
        if !runtime.patch_entry(id, seen, address) {
            return Err("the entry changed while compiling".into());
        }
        Ok((id, job.rare.iter().map(|(p, _)| *p).collect()))
    }

    /// Compiles the next queued quick-tier function group or OSR loop at the full optimization level
    /// and patches its entry; calls already running finish on the quick code. Returns `false` when
    /// nothing remains to upgrade or finalize.
    fn upgrade(&mut self, runtime: &Runtime, shared: &Shared) -> bool {
        // the loops first: they are what a program that is running a long loop waits on
        if let Some((job, prepared, cells)) = self.osr_upgrades.pop_front() {
            let made = self.compile_osr(runtime, &job, &prepared, self.level, "$full", &[]);
            let key = (job.function.clone(), job.header);
            if let Ok((address, sig, inputs)) = made {
                if let Some(mut entry) = shared.osr.get_mut(&key) {
                    if matches!(*entry, OsrState::Ready(..)) {
                        *entry = OsrState::Ready(address, sig, inputs);
                    }
                }
                // publish the full-tier entry addresses into each poll cell (primary + secondary loops)
                if let Some(primary) = cells.first() {
                    if let Ok(function) =
                        self.orc.lookup(&format!("{}$osr{}$full", job.function, job.header))
                    {
                        primary.store(function as u64, Ordering::Release);
                    }
                }
                for (&(pos, _, _), cell) in
                    prepared.extra_headers.iter().zip(cells.iter().skip(1))
                {
                    if let Ok(function) =
                        self.orc.lookup(&format!("{}$osr{pos}$full", job.function))
                    {
                        cell.store(function as u64, Ordering::Release);
                    }
                }
            }
            dec_pending(shared);
            return true;
        }
        if let Some((name, id, spec)) = self.spec_upgrades.pop_front() {
            if runtime.tier(id) == Tier::Native && !shared.withdrawn.contains(id.0 as usize) {
                let (generic, specialized, guard) = (
                    format!("{name}$gen"),
                    format!("{name}$spec$full"),
                    format!("{name}$g$full"),
                );
                let _ = (|| -> Result<(), String> {
                    let mut module = build::build_rebet(
                        &self.context,
                        &self.compiled,
                        &spec,
                        &generic,
                        &specialized,
                        &guard,
                    )?;
                    jit::lower(&self.context, &mut module)?;
                    self.orc.publish(runtime)?;
                    self.orc.add_module(&module, self.level)?;
                    let address = self.orc.lookup(&format!("{guard}$boxed"))?;
                    let seen = runtime.entry(id);
                    runtime.patch_entry(id, seen, address);
                    Ok(())
                })();
            }
            dec_pending(shared);
            return true;
        }
        let Some(group) = self.upgrades.pop_front() else {
            return self.finish_group(runtime, shared);
        };
        // (done with, one way or another, once this returns, unless its code is still being generated)
        struct Done<'a>(&'a Shared, bool);
        impl Drop for Done<'_> {
            fn drop(&mut self) {
                if !self.1 {
                    dec_pending(self.0);
                }
            }
        }
        let mut _done = Done(shared, false);
        // a function with a bet or without its rare blocks is made another way, and one the interpreter has taken back is not native now
        let ready: Vec<(String, FuncId)> = group
            .into_iter()
            .filter_map(|name| match runtime.lookup(&name) {
                Some(dark_lang_common::runtime::Symbol::Func(id))
                    if !self.speculated.contains_key(&name)
                        && !shared.deopted.contains_key(&id)
                        && runtime.tier(id) == Tier::Native =>
                {
                    Some((name, id))
                }
                _ => None,
            })
            .collect();
        if ready.is_empty() {
            return true;
        }
        let defining: FastSet<String> = ready.iter().map(|(n, _)| n.clone()).collect();
        // (what the quick module inlined is inlined again: the functions made earlier that are small and hot)
        let mut inlines = self.choose_inlines(runtime, &defining);
        inlines.retain(|i| !defining.contains(&i.name));
        // (the quick module already holds a private copy of each under its name: this one's names are its own)
        let generation = self.next_copies();
        for i in &mut inlines {
            i.generation = generation;
        }
        if inlines.iter().any(|i| self.has_asm(&i.name)) {
            return true;
        }
        inlines.extend(ready.iter().map(|(name, _)| build::Inline { name: name.clone(), speculation: None, public: true, generation: 0, external: false }));
        // (what the group calls that was made again before goes to the new code, not the quick one)
        let empty = FastSet::default();
        let mut called = FastSet::default();
        for name in &defining {
            called.extend(reachable(&self.compiled, name, &empty));
        }
        for name in called {
            if !defining.contains(&name) && self.full.contains(&name) && !inlines.iter().any(|i| i.name == name) {
                inlines.push(build::Inline { name, speculation: None, public: false, generation: 0, external: true });
            }
        }
        let made = (|| {
            let mut module = build::build_with_inlines(
                &self.context,
                &self.compiled,
                Some(runtime),
                &empty,
                false,
                None,
                &inlines,
            )?;
            jit::lower(&self.context, &mut module)?;
            self.orc.publish(runtime)?;
            self.orc.add_module(&module, self.level)?;
            Ok::<(), String>(())
        })();
        // the group before this one has been generating its code meanwhile: its entries go to it now
        self.finish_group(runtime, shared);
        // (copies that cannot be made leave the quick code where it is)
        if made.is_ok() {
            self.full.extend(ready.iter().map(|(n, _)| n.clone()));
            // the code of this group is generated by looking its functions up, on another thread, while the next group is built here
            let orc = self.orc.clone();
            let names: Vec<String> = ready.iter().map(|(n, _)| format!("{n}$full$boxed")).collect();
            let lookups = std::thread::spawn(move || names.iter().map(|n| orc.lookup(n)).collect::<Result<Vec<usize>, String>>());
            self.finalizing = Some(Finalizing { ready, lookups });
            _done.1 = true;
        }
        true
    }

    /// Waits for the code of the group being generated and patches the entries of its functions. `false`: there was none (nothing more to do).
    fn finish_group(&mut self, runtime: &Runtime, shared: &Shared) -> bool {
        let Some(group) = self.finalizing.take() else {
            return false;
        };
        if let Ok(Ok(addresses)) = group.lookups.join() {
            for ((_, id), address) in group.ready.iter().zip(addresses) {
                let seen = runtime.entry(*id);
                runtime.patch_entry(*id, seen, address);
            }
        }
        dec_pending(shared);
        true
    }

    /// Reviews active speculation bets and deoptimized functions. A bet that misses too often is
    /// rebuilt on the last missed call (up to [`MAX_REBETS`] times), or withdrawn back to the generic code.
    fn review(&mut self, runtime: &Runtime, shared: &Shared) {
        // a function built without its rare blocks that gave a call back too often: they were not rare. It goes back to the interpreter, and is built whole
        // when it is hot again.
        let given_back: Vec<FuncId> = shared
            .deopted
            .iter()
            .map(|entry| *entry.key())
            .filter(|id| runtime.resumes(*id) >= RESUME_LIMIT)
            .collect();
        for id in given_back {
            if runtime.revert(id) {
                shared.deopted.remove(&id);
                shared.deopt_failed.insert(id.0 as usize);
            }
        }
        let mut kept = Vec::new();
        for bet in std::mem::take(&mut self.bets) {
            let (hits, misses) = bet.counts();
            if !(misses >= MISS_LIMIT && misses * 5 > hits + misses) {
                kept.push(bet);
                continue;
            }
            if bet.rebets < MAX_REBETS {
                if let Some(again) = self.rebet(runtime, shared, &bet) {
                    kept.push(again);
                    continue;
                }
            }
            if let Ok(address) = self.orc.lookup(&format!("{}$gen$boxed", bet.name)) {
                let seen = runtime.entry(bet.id);
                if runtime.patch_entry(bet.id, seen, address) {
                    shared.withdrawn.insert(bet.id.0 as usize);
                    continue;
                }
            }
            kept.push(bet);
        }
        self.bets = kept;
    }

    /// The bet made again on what the last call that missed had; `None` when that is what the bet was on (nothing new to bet) or it cannot be built.
    fn rebet(&mut self, runtime: &Runtime, shared: &Shared, bet: &Bet) -> Option<Bet> {
        let missed = bet.missed();
        let old = &bet.speculation;
        let (scalars, rest) = missed.split_at(old.args.len());
        let (sizes, rest) = rest.split_at(old.dims.len());
        let (float_bits, rest) = rest.split_at(old.floats.len());
        let (stride_vals, rest) = rest.split_at(old.strides.len());
        let (na_flags, tag_vals) = rest.split_at(old.noalias_pairs.len());
        let args: Vec<(usize, i64)> = old.args.iter().zip(scalars).map(|(&(at, _), &v)| (at, v)).collect();
        let dims: Vec<(usize, usize, i64)> = old
            .dims
            .iter()
            .zip(sizes)
            .map(|(&(at, k, _), &v)| (at, k, v))
            .collect();
        // (a float was recorded as the bits of the `f64` it widens to)
        let floats: Vec<(usize, u64)> = old
            .floats
            .iter()
            .zip(float_bits)
            .map(|(&(at, _), &bits)| (at, bits as u64))
            .collect();
        let strides: Vec<(usize, usize, i64)> = old
            .strides
            .iter()
            .zip(stride_vals)
            .map(|(&(at, k, _), &v)| (at, k, v))
            .collect();
        // Keep only noalias pairs that still held on the missed call.
        let noalias_pairs: Vec<(usize, usize)> = old
            .noalias_pairs
            .iter()
            .zip(na_flags)
            .filter_map(|(&pair, &ok)| (ok != 0).then_some(pair))
            .collect();
        let hot_tags: Vec<(usize, i64)> = old
            .hot_tags
            .iter()
            .zip(tag_vals)
            .map(|(&(at, _), &v)| (at, v))
            .collect();
        if args == old.args
            && dims == old.dims
            && floats == old.floats
            && strides == old.strides
            && noalias_pairs == old.noalias_pairs
            && hot_tags == old.hot_tags
        {
            return None;
        }
        let total_checks = args.len()
            + dims.len()
            + floats.len()
            + strides.len()
            + noalias_pairs.len()
            + hot_tags.len();
        if total_checks == 0 {
            return None;
        }
        let n = bet.rebets + 1;
        let data = runtime
            .add_zeroed(
                &format!("{}$bets{n}", bet.name),
                crate::speculate::RECORDS + 8 * total_checks,
                8,
            )
            .ok()?;
        let new = build::Speculation {
            function: bet.name.clone(),
            args,
            dims,
            floats,
            strides,
            noalias_pairs,
            hot_tags,
            counters: runtime.data_address(data)?,
        };
        let (generic, specialized, guard) = (
            format!("{}$gen", bet.name),
            format!("{}$spec{n}", bet.name),
            format!("{}$g{n}", bet.name),
        );
        let mut module =
            build::build_rebet(&self.context, &self.compiled, &new, &generic, &specialized, &guard).ok()?;
        jit::lower(&self.context, &mut module).ok()?;
        self.orc.publish(runtime).ok()?;
        self.orc.add_module(&module, self.level).ok()?;
        let address = self.orc.lookup(&format!("{guard}$boxed")).ok()?;
        let seen = runtime.entry(bet.id);
        if !runtime.patch_entry(bet.id, seen, address) {
            return None;
        }
        shared.speculations.insert(bet.id, new.clone());
        self.speculated.insert(bet.name.clone(), new.clone());
        Some(Bet {
            id: bet.id,
            name: bet.name.clone(),
            speculation: new,
            rebets: n,
        })
    }

    /// [`Self::compile`], with a bet on the arguments the VM saw when they were always the same (see [`build::Speculation`]).
    fn compile_for(
        &mut self,
        runtime: &Runtime,
        name: &str,
        id: FuncId,
        profiles: &Profiles,
        shared: &Shared,
    ) -> Result<usize, String> {
        let speculation = if self.done.contains(name)
            || shared
                .no_speculation
                .load(std::sync::atomic::Ordering::Relaxed)
        {
            None
        } else {
            let (values, dims, floats, strides, noalias, tags) = profiles.constants(id);
            self.speculation(name, &values, &dims, &floats, &strides, &noalias, &tags)
        };
        let speculation = speculation.map(|mut s| {
            // (the counters are the runtime's memory: they stay valid as long as the native code does)
            let checks = s.args.len()
                + s.dims.len()
                + s.floats.len()
                + s.strides.len()
                + s.noalias_pairs.len()
                + s.hot_tags.len();
            let size = crate::speculate::RECORDS + 8 * checks;
            if let Ok(data) = runtime.add_zeroed(&format!("{name}$bets"), size, 8) {
                s.counters = runtime.data_address(data).unwrap_or(0);
            }
            s
        });
        if let Some(s) = &speculation {
            if s.counters != 0 {
                self.bets.push(Bet {
                    id,
                    name: name.to_owned(),
                    speculation: s.clone(),
                    rebets: 0,
                });
            }
            self.speculated.insert(name.to_owned(), s.clone());
            shared.speculations.insert(id, s.clone());
        }
        let inlining = !shared
            .no_inlining
            .load(std::sync::atomic::Ordering::Relaxed);
        self.compile_with(runtime, name, speculation.as_ref(), inlining)
    }

    /// The bet to make about `name`: constant scalars/floats, memref dims/strides, disjoint
    /// `noalias` buffer pairs, and constant hot enum/struct tags observed by Tier-0 profiling.
    #[allow(clippy::too_many_arguments)]
    fn speculation(
        &self,
        name: &str,
        constants: &[(usize, i64)],
        sizes: &[(usize, usize, i64)],
        floats: &[(usize, u64)],
        raw_strides: &[(usize, usize, i64)],
        raw_noalias: &[(usize, usize)],
        raw_tags: &[(usize, i64)],
    ) -> Option<build::Speculation> {
        use dark_lang_dil::parser::ir::{attr::AttrValue, types::Type};
        if (constants.is_empty()
            && sizes.is_empty()
            && floats.is_empty()
            && raw_strides.is_empty()
            && raw_noalias.is_empty()
            && raw_tags.is_empty())
            || self.check
        {
            return None;
        }
        let module = &self.compiled.module;
        let ctx = &self.compiled.ctx;
        let func = module.block_ops(module.module_block()).find(|&op| {
            module.op(op).sym_name.is_valid() && module.get_ident(module.op(op).sym_name) == name
        })?;
        let Some(MlirAttr::Ir(AttrValue::Type(ft, _))) = ir_attr(ctx, module, func, "function_type")
        else {
            return None;
        };
        let Some(Type::Func(sig)) = ctx.get_type(ft.base()).cloned() else {
            return None;
        };
        let args: Vec<(usize, i64)> = constants
            .iter()
            .copied()
            .filter(|&(i, value)| match sig.inputs.get(i).and_then(|t| ctx.get_type(t.base())) {
                // (the value must fit the type: the VM keeps an integer as an i64)
                Some(Type::Index) => true,
                Some(Type::Integer(bits)) => {
                    *bits == 1
                        || *bits >= 64
                        || (*bits < 64
                            && value >= -(1i64 << (bits - 1))
                            && value < (1i64 << (bits - 1)))
                }
                _ => false,
            })
            .collect();
        // (only the parameters that are memrefs, and the sizes that are `?`: a size in the type is known already)
        let dims: Vec<(usize, usize, i64)> = sizes
            .iter()
            .copied()
            .filter(|&(i, k, _)| match sig.inputs.get(i).and_then(|t| ctx.get_type(t.base())) {
                Some(Type::Memref { dims, .. }) => {
                    dims.get(k).is_some_and(|d| matches!(d, dark_lang_dil::parser::ir::types::Dim::Dynamic))
                }
                _ => false,
            })
            .collect();
        // (only f32 and f64 parameters)
        let floats: Vec<(usize, u64)> = floats
            .iter()
            .copied()
            .filter(|&(i, _)| {
                matches!(
                    sig.inputs.get(i).and_then(|t| ctx.get_type(t.base())),
                    Some(Type::Float(
                        dark_lang_dil::parser::ir::types::FloatKind::F32
                            | dark_lang_dil::parser::ir::types::FloatKind::F64
                    ))
                )
            })
            .collect();

        // Only speculate strides when the function reads strides via `extract_strided_metadata`
        // or the module has `rewrite.rule`s that can consume a `Contiguous` fact.
        let func_ops = dark_lang_dil::parser::ir::walk::ops_under(module, func);
        let has_rewrite = module
            .block_ops(module.module_block())
            .any(|o| module.get_string(module.op(o).name) == "rewrite.rule");
        let reads_strides = func_ops
            .iter()
            .any(|&o| module.get_string(module.op(o).name) == "memref.extract_strided_metadata");
        let strides: Vec<(usize, usize, i64)> = if reads_strides || has_rewrite {
            raw_strides
                .iter()
                .copied()
                .filter(|&(i, k, _)| match sig.inputs.get(i).and_then(|t| ctx.get_type(t.base())) {
                    Some(Type::Memref { dims, .. }) => k < dims.len(),
                    _ => false,
                })
                .collect()
        } else {
            Vec::new()
        };

        // Speculate `noalias_pairs` only on 1D memrefs that are not already statically `{noalias}`
        // when the function writes to memory or the module has `rewrite.rule`s.
        let writes_mem = func_ops.iter().any(|&o| {
            matches!(
                module.get_string(module.op(o).name),
                "memref.store" | "affine.store" | "vector.store" | "vector.transfer_write"
            )
        });
        let noalias_pairs: Vec<(usize, usize)> = if writes_mem || has_rewrite {
            raw_noalias
                .iter()
                .copied()
                .filter(|&(a, b)| {
                    matches!(
                        sig.inputs.get(a).and_then(|t| ctx.get_type(t.base())),
                        Some(Type::Memref { dims, .. }) if dims.len() == 1
                    ) && matches!(
                        sig.inputs.get(b).and_then(|t| ctx.get_type(t.base())),
                        Some(Type::Memref { dims, .. }) if dims.len() == 1
                    )
                })
                .collect()
        } else {
            Vec::new()
        };

        // Speculate `hot_tags` only on struct params whose field 0 is an integer.
        let hot_tags: Vec<(usize, i64)> = raw_tags
            .iter()
            .copied()
            .filter(|&(i, _)| {
                matches!(
                    sig.inputs.get(i).and_then(|t| ctx.get_type(t.base())),
                    Some(Type::Struct { fields, .. })
                        if fields.first().and_then(|f| ctx.get_type(f.ty.base())).is_some_and(|t| matches!(t, Type::Integer(_)))
                )
            })
            .collect();

        (!(args.is_empty()
            && dims.is_empty()
            && floats.is_empty()
            && strides.is_empty()
            && noalias_pairs.is_empty()
            && hot_tags.is_empty()))
        .then(|| build::Speculation {
            function: name.to_owned(),
            args,
            dims,
            floats,
            strides,
            noalias_pairs,
            hot_tags,
            counters: 0,
        })
    }

    /// The number that distinguishes private copies of one module from those of another.
    fn next_copies(&mut self) -> u32 {
        let n = self.copies;
        self.copies += 1;
        n
    }

    /// Whether the function `name` holds an assembly block.
    fn has_asm(&self, name: &str) -> bool {
        let module = &self.compiled.module;
        module.block_ops(module.module_block()).any(|op| {
            module.op(op).sym_name.is_valid()
                && module.get_ident(module.op(op).sym_name) == name
                && dark_lang_dil::parser::ir::walk::ops_under(module, op)
                    .iter()
                    .any(|&o| module.get_string(module.op(o).name).starts_with("asm."))
        })
    }

    /// The functions compiled earlier that are worth inlining into `defining`: each gets a private
    /// copy in the module being made (carrying any speculation bet without counters).
    fn choose_inlines(&self, runtime: &Runtime, defining: &FastSet<String>) -> Vec<build::Inline> {
        // (what the VM counted, and what native code did through a guard)
        let bets = &self.bets;
        crate::inline::choose(&self.compiled, defining, &self.done, &|name| {
            let native = bets.iter().find(|b| b.name == name).map_or(0, |b| {
                let (hits, misses) = b.counts();
                u32::try_from(hits + misses).unwrap_or(u32::MAX)
            });
            let vm = match runtime.lookup(name) {
                Some(dark_lang_common::runtime::Symbol::Func(id)) => runtime.calls(id),
                _ => 0,
            };
            vm.saturating_add(native)
        })
        .into_iter()
        .map(|name| {
            let speculation = self.speculated.get(&name).cloned().map(|mut s| {
                s.counters = 0;
                s
            });
            build::Inline { name, speculation, public: false, generation: 0, external: false }
        })
        .collect()
    }

    fn compile_with(
        &mut self,
        runtime: &Runtime,
        name: &str,
        speculation: Option<&build::Speculation>,
        inlining: bool,
    ) -> Result<usize, String> {
        self.make(runtime, name, speculation, inlining)?;
        // (asked of the JIT, a symbol that was never made is an error LLVM prints)
        if !build::has_entry(&self.compiled, name) {
            return Err(format!("`{name}` passes a struct by value: it stays in the VM"));
        }
        self.orc.lookup(&format!("{name}$boxed"))
    }

    /// Makes what a module that only declares the program's functions (a loop continued, a function without its rare blocks) refers to and cannot
    /// reach otherwise: a function with no entry of the VM's (it passes a struct by value) is nowhere else until compiled, and the module would not link.
    fn make_referenced(
        &mut self,
        runtime: &Runtime,
        ctx: &dark_lang_dil::parser::ir::context::Context,
        module: &dark_lang_dil::parser::ir::module::Module,
        func: dark_lang_dil::parser::ir::ids::OpId,
    ) -> Result<(), String> {
        for callee in references(ctx, module, func) {
            // (one with an entry is called through the VM until it is hot, and is compiled then, with what the VM saw of its arguments)
            if !build::has_entry(&self.compiled, &callee) {
                self.make(runtime, &callee, None, true)?;
            }
        }
        Ok(())
    }

    /// Compiles `name` and what it refers to that is not compiled yet, if there is anything.
    fn make(
        &mut self,
        runtime: &Runtime,
        name: &str,
        speculation: Option<&build::Speculation>,
        inlining: bool,
    ) -> Result<(), String> {
        if !self.done.contains(name) {
            let closure = reachable(&self.compiled, name, &self.done);
            if closure.is_empty() {
                return Ok(());
            }
            // for a debugger: the locations carry the file it will look for, and each function gets its line table
            let debug = self.orc.debug_file();
            if let Some(file) = &debug {
                build::set_source_name(file);
            }
            // the functions compiled earlier that are worth inlining here get a private copy in this module
            let mut inlines: Vec<build::Inline> = if inlining { self.choose_inlines(runtime, &closure) } else { Vec::new() };
            if !inlines.is_empty() {
                // (another function compiled by itself at the same time has private copies of the same functions: the names must differ)
                let generation = self.next_copies();
                for i in &mut inlines {
                    i.generation = generation;
                }
            }
            let mut module = build::build_with_inlines(
                &self.context,
                &self.compiled,
                Some(runtime),
                &closure,
                self.first,
                speculation,
                &inlines,
            )?;
            self.first = false;
            let compile_level = self.level.min(QUICK_LEVEL);
            jit::lower_with(&self.context, &mut module, compile_level > QUICK_LEVEL)?;
            if debug.is_some() {
                jit::add_debug_info(&self.context, &mut module)?;
            }
            self.orc.publish(runtime)?;
            self.orc.add_module(&module, compile_level)?;
            // the heap report names native frames: where each function of the module starts
            for function in &closure {
                if let Ok(address) = self.orc.lookup(function) {
                    dark_lang_dil::vm::heap::register_native(function, address);
                    self.registered.push(address);
                }
                // (the boxed entry is code of its own, after the function: its frames are not the function's)
                if build::has_entry(&self.compiled, function)
                    && let Ok(address) = self.orc.lookup(&format!("{function}$boxed"))
                {
                    dark_lang_dil::vm::heap::register_native(&format!("{function}$boxed"), address);
                    self.registered.push(address);
                }
            }
            // Patch any runtime global relocations pointing at newly JIT-compiled functions
            // (replacing VM-only `ir_fn_tags` placeholders for struct-returning functions with
            // real native code addresses so JIT `call_indirect` calls native code directly).
            if let Ok(statics) = build::static_data(&self.context, &self.compiled) {
                for d in &statics {
                    if d.relocs.is_empty() {
                        continue;
                    }
                    if let Some(dark_lang_common::runtime::Symbol::Data(id)) = runtime.lookup(&d.name)
                        && let Some(base) = runtime.template_address(id)
                    {
                        for (off, sym, addend) in &d.relocs {
                            if closure.iter().any(|f| f == sym)
                                && let Ok(native_addr) = self.orc.lookup(sym)
                            {
                                let val = (native_addr as i64).wrapping_add(*addend) as u64;
                                unsafe {
                                    std::ptr::copy_nonoverlapping(
                                        val.to_ne_bytes().as_ptr(),
                                        (base + *off) as *mut u8,
                                        std::mem::size_of::<usize>(),
                                    );
                                }
                            }
                        }
                    }
                }
            }
            if self.level > QUICK_LEVEL {
                if let Some(spec) = speculation {
                    if let Some(dark_lang_common::runtime::Symbol::Func(id)) = runtime.lookup(name) {
                        self.upgrades_queued += 1;
                        self.spec_upgrades.push_back((name.to_owned(), id, spec.clone()));
                    }
                } else {
                    // (a function with an assembly block is made once: its blocks are compiled to functions of their own that a copy would repeat)
                    let plain: Vec<String> = closure.iter().filter(|f| !self.has_asm(f)).cloned().collect();
                    // (a module's functions are made again together, as they were made: the calls between them stay inside the module, where LLVM sees through them)
                    if !plain.is_empty() {
                        self.upgrades_queued += 1;
                        self.upgrades.push_back(plain);
                    }
                }
            }
            self.done.extend(closure);
        }
        Ok(())
    }
}

impl Tiering {
    /// Starts tiering for the program `source`: every function it defines is declared in `runtime` (so the VM can give it an entry),
    /// and the ones marked `force-jit` are handed to the JIT now.
    pub fn start(
        runtime: Arc<Runtime>,
        program: impl Into<crate::frontend::Program>,
        policy: Policy,
    ) -> Result<Tiering, String> {
        Tiering::start_with(runtime, None, program, policy)
    }

    /// [`Tiering::start`] on a JIT that something else shares: the VM's archive loader ([`crate::orc::ArchiveLoader`]) uses the same one, so
    /// native code can call the functions of a static archive the VM loaded (they are the same symbols in the same JIT), and anything else
    /// added to it (more archives, other modules) is visible to the code compiled here.
    pub fn start_with(
        runtime: Arc<Runtime>,
        jit: Option<Arc<OrcJit>>,
        program: impl Into<crate::frontend::Program>,
        policy: Policy,
    ) -> Result<Tiering, String> {
        let program: crate::frontend::Program = program.into();
        // Always install the native guard so `exit`, `_exit`, `abort`, `cf.panic`, and memory checks
        // trap cleanly back to the VM call instead of terminating the host compiler process.
        crate::guard::install();
        // Discover defined functions cheaply without running the full 25-pass MLIR pipeline on startup.
        // Only fall back to eager `compile_beside_vm` when the module has nested `builtin.module` ops
        // that require `flatten-modules` to discover top-level symbol names.
        let scan_module = |ctx: &dark_lang_dil::parser::ir::context::Context,
                           module: &dark_lang_dil::parser::ir::module::Module|
         -> Result<(Vec<(String, FuncId)>, Vec<FuncId>), String> {
            let mut functions = Vec::new();
            let mut forced = Vec::new();
            for op in module.block_ops(module.module_block()) {
                let data = module.op(op);
                let defined = ir_attr(ctx, module, op, "function_type").is_some()
                    && data
                        .regions
                        .iter()
                        .any(|&r| !module.region(r).blocks.is_empty());
                if !defined {
                    continue;
                }
                let name = module.get_ident(data.sym_name).to_owned();
                let id = runtime.declare_function(&name)?;
                if ir_attr(ctx, module, op, "force-jit").is_some() {
                    forced.push(id);
                }
                functions.push((name, id));
            }
            Ok((functions, forced))
        };
        let has_nested_modules = |module: &dark_lang_dil::parser::ir::module::Module| -> bool {
            module.block_ops(module.module_block()).any(|op| {
                matches!(
                    module.get_string(module.op(op).name),
                    "builtin.module" | "module"
                )
            })
        };
        let (functions, forced, precompiled) = match &program {
            crate::frontend::Program::Built(built) if !has_nested_modules(&built.module) => {
                let (functions, forced) = scan_module(&built.ctx, &built.module)?;
                (functions, forced, None)
            }
            crate::frontend::Program::Text(text) => {
                let ctx = Arc::new(dark_lang_dil::parser::ir::context::Context::new());
                let module = dark_lang_dil::vm::parse_module(&ctx, text, "<input>")?;
                if !has_nested_modules(&module) {
                    let (functions, forced) = scan_module(&ctx, &module)?;
                    (functions, forced, None)
                } else {
                    let probe = program.compile_beside_vm(policy.check)?;
                    let (functions, forced) = scan_module(&probe.ctx, &probe.module)?;
                    (functions, forced, Some(probe))
                }
            }
            _ => {
                let probe = program.compile_beside_vm(policy.check)?;
                let (functions, forced) = scan_module(&probe.ctx, &probe.module)?;
                (functions, forced, Some(probe))
            }
        };

        static ONCE: std::sync::Once = std::sync::Once::new();
        // SAFETY: `wait_for_the_jit` is a plain function that takes no locks the process holds
        ONCE.call_once(|| unsafe {
            libc::atexit(wait_for_the_jit);
        });
        let shared = Arc::new(Shared::default());
        let profiles = Arc::new(Profiles::new(
            functions
                .iter()
                .map(|(_, id)| id.0 as usize + 1)
                .max()
                .unwrap_or(0),
        ));
        let (sender, receiver) = channel();
        let worker = {
            let (runtime, shared) = (runtime.clone(), shared.clone());
            let profiles_for_worker = profiles.clone();
            let source = program.clone();
            let names: FastMap<FuncId, String> =
                functions.iter().map(|(n, id)| (*id, n.clone())).collect();
            std::thread::Builder::new()
                .name("dark-jit".into())
                .spawn(move || {
                    worker(
                        runtime,
                        shared,
                        receiver,
                        jit,
                        source,
                        names,
                        policy.level,
                        policy.check,
                        profiles_for_worker,
                        precompiled,
                    )
                })
                .map_err(|e| e.to_string())?
        };
        let tiering = Tiering {
            runtime,
            policy,
            shared,
            requested: AtomicBitSet::new(),
            sender: Mutex::new(Some(sender)),
            osr_threshold: AtomicU32::new(OSR_THRESHOLD),
            worker: Mutex::new(Some(worker)),
            functions,
            profiles,
        };
        for id in forced {
            tiering.request(id);
        }
        Ok(tiering)
    }

    /// The functions the program defines.
    pub fn functions(&self) -> &[(String, FuncId)] {
        &self.functions
    }

    pub fn id(&self, name: &str) -> Option<FuncId> {
        self.functions
            .iter()
            .find(|(n, _)| n == name)
            .map(|(_, id)| *id)
    }

    /// The VM reports a call of `id`. Returns the entry to run now. The call that reaches the threshold hands the function to the JIT.
    pub fn called(&self, id: FuncId) -> usize {
        // each time the native code was given up, the next try waits for twice as many calls (up to 1024 times the threshold)
        let wanted = self
            .policy
            .threshold
            .saturating_mul(1 << self.runtime.reverts(id).min(10));
        if self.runtime.note_call(id) + 1 == wanted {
            self.request(id);
        }
        self.runtime.entry(id)
    }

    /// Gives up the native code of a function: its entry goes back to the VM, its calls are counted again, and it may be handed to the JIT
    /// again (after more calls each time). Native code already running finishes. `false` if it was not native.
    pub fn deoptimize(&self, id: FuncId) -> bool {
        if !self.runtime.revert(id) {
            return false;
        }
        self.requested.remove(id.0 as usize);
        self.shared.outcomes.remove(&id);
        true
    }

    /// Connects the VM to the tiering with every hook there is: calls are counted (a hot function goes native), its first arguments are watched (the JIT bets
    /// on them), a loop that runs hot continues natively from where it is, and a block that never ran is left out of native code and given back to the
    /// interpreter if it is entered after all.
    pub fn attach(self: &Arc<Self>, vm: &dark_lang_dil::vm::Vm) {
        let (calls, profile) = (self.clone(), self.clone());
        vm.set_call_hook(move |id| calls.called(id));
        vm.set_arg_hook(move |id, args| profile.profile(id, args));
        vm.set_osr_hook(Some(self.osr_hook()));
        vm.set_deopt_hook(Some(self.deopt_hook()));
    }

    /// How many entries of a loop header the VM counts before it asks for native code to continue the loop in (default [`OSR_THRESHOLD`]).
    pub fn set_osr_threshold(&self, n: u32) {
        self.osr_threshold
            .store(n.max(1), std::sync::atomic::Ordering::Relaxed);
    }

    /// The hook to give the VM (`Vm::set_osr_hook`): a loop that runs hot in the interpreter continues in native code from where it is. The code is
    /// made in the background; the loop goes on in the VM until it is ready, and takes it at its next entry of the header after that.
    pub fn osr_hook(self: &Arc<Self>) -> Arc<dyn OsrHook> {
        Arc::new(TieringOsr(self.clone()))
    }

    /// The VM reports the arguments of a call it interprets (`Vm::set_arg_hook`): what the JIT learns to bet on. The first calls of each function are
    /// looked at; a parameter that was the same integer in all of them is built as a constant next to the code as written, with a check
    /// of the argument in front (see [`build::Speculation`]).
    pub fn profile(&self, id: FuncId, args: &[dark_lang_dil::vm::Value]) {
        self.profiles.note(id, args);
    }

    /// Stops the JIT from betting on arguments: every function it compiles from now on is built as written. For comparing.
    pub fn disable_speculation(&self) {
        self.shared
            .no_speculation
            .store(true, std::sync::atomic::Ordering::Relaxed);
    }

    /// The hook to give the VM (`Vm::set_deopt_hook`): a function whose first calls never entered some blocks is built without them, and the call goes back
    /// to the interpreter if one is entered after all.
    pub fn deopt_hook(self: &Arc<Self>) -> Arc<dyn dark_lang_dil::vm::deopt::DeoptHook> {
        Arc::new(TieringDeopt(self.clone()))
    }

    /// The blocks (positions in the function) a function was built without, if it was.
    pub fn deopted(&self, id: FuncId) -> Option<Vec<usize>> {
        self.shared.deopted.get(&id).map(|v| v.clone())
    }

    /// Whether a function was built without its rare blocks and had to go back to the interpreter because they were not rare.
    pub fn deopt_failed(&self, id: FuncId) -> bool {
        self.shared.deopt_failed.contains(id.0 as usize)
    }

    /// Stops the JIT from building functions without their rare blocks. For comparing.
    pub fn disable_deopt(&self) {
        self.shared
            .no_deopt
            .store(true, std::sync::atomic::Ordering::Relaxed);
    }

    /// Stops the JIT from making private copies of functions compiled earlier to inline them into the ones it compiles from now on. For comparing.
    pub fn disable_inlining(&self) {
        self.shared
            .no_inlining
            .store(true, std::sync::atomic::Ordering::Relaxed);
    }

    /// Whether the JIT gave up its bet on a function because too many calls did not fit it (the function runs as written then).
    pub fn withdrawn(&self, id: FuncId) -> bool {
        self.shared.withdrawn.contains(id.0 as usize)
    }

    /// What the JIT bet on for a function it compiled, if it did.
    pub fn speculation(&self, id: FuncId) -> Option<build::Speculation> {
        self.shared.speculations.get(&id).map(|s| s.clone())
    }

    /// Hands a function to the JIT now (once; asking again does nothing).
    pub fn request(&self, id: FuncId) {
        if !self.requested.insert(id.0 as usize) {
            return;
        }
        let sender = self.sender.lock().expect("not poisoned");
        if let Some(sender) = sender.as_ref() {
            *self.shared.pending.lock().expect("not poisoned") += 1;
            // as hot as the calls counted so far (a function forced at start has none: it goes first, before what is merely warm)
            let priority = u64::from(self.runtime.calls(id)).max(1);
            if sender
                .send(Asked {
                    priority,
                    request: Request::Func(id),
                })
                .is_err()
            {
                self.finish(id, Outcome::Failed("the JIT thread is gone".into()));
            }
        }
    }

    fn finish(&self, id: FuncId, outcome: Outcome) {
        finish(&self.shared, id, outcome);
    }

    pub fn outcome(&self, id: FuncId) -> Option<Outcome> {
        self.shared.outcomes.get(&id).map(|o| o.clone())
    }

    /// Waits until every request so far is done (a test or a shutdown; the VM never needs to).
    pub fn wait_idle(&self, timeout: Duration) -> bool {
        let deadline = Instant::now() + timeout;
        let mut pending = self.shared.pending.lock().expect("not poisoned");
        while *pending > 0 {
            let Some(left) = deadline.checked_duration_since(Instant::now()) else {
                return false;
            };
            pending = self
                .shared
                .idle
                .wait_timeout(pending, left)
                .expect("not poisoned")
                .0;
        }
        true
    }
}

struct TieringDeopt(Arc<Tiering>);

impl dark_lang_dil::vm::deopt::DeoptHook for TieringDeopt {
    fn rare_blocks(&self, site: &dark_lang_dil::vm::deopt::DeoptSite<'_>) {
        let t = &self.0;
        if t.shared.no_deopt.load(std::sync::atomic::Ordering::Relaxed) {
            return;
        }
        // a function of the program, not yet native
        let Some(id) = t.id(site.function) else { return };
        if t.runtime.tier(id) == Tier::Native {
            return;
        }
        let mut rare = Vec::new();
        for &block in &site.rare {
            if let Ok(resume) = (site.resume)(block) {
                rare.push((block, resume));
            }
        }
        if rare.is_empty() {
            return;
        }
        let sender = t.sender.lock().expect("not poisoned");
        if let Some(sender) = sender.as_ref() {
            *t.shared.pending.lock().expect("not poisoned") += 1;
            let _ = sender.send(Asked {
                priority: u64::from(site.calls),
                request: Request::Deopt(DeoptJob {
                    unit: site.unit.clone(),
                    function: site.function.to_owned(),
                    func: site.func,
                    rare,
                }),
            });
        }
    }
}

struct TieringOsr(Arc<Tiering>);

impl OsrHook for TieringOsr {
    fn threshold(&self) -> u32 {
        self.0
            .osr_threshold
            .load(std::sync::atomic::Ordering::Relaxed)
    }

    fn back_edge(&self, site: &OsrSite<'_>) -> Option<OsrEntry> {
        let key = (site.function.to_owned(), site.header);
        if let Some(state) = self.0.shared.osr.get(&key) {
            return match &*state {
                OsrState::Ready(address, sig, inputs) => Some(OsrEntry {
                    address: *address,
                    sig: sig.clone(),
                    inputs: inputs.clone(),
                }),
                _ => None,
            };
        }
        // ask once; the loop goes on in the VM meanwhile
        let entry = self.0.shared.osr.entry(key);
        let dark_lang_adt::map::ConcurrentEntry::Vacant(slot) = entry else {
            return None;
        };
        let sender = self.0.sender.lock().expect("not poisoned");
        let sent = sender.as_ref().is_some_and(|s| {
            *self.0.shared.pending.lock().expect("not poisoned") += 1;
            // a loop is as hot as the trips round it so far, counted like calls
            let job = Request::Osr(OsrJob {
                unit: site.unit.clone(),
                function: site.function.to_owned(),
                func: site.func,
                header: site.header,
            });
            s.send(Asked {
                priority: u64::from(site.count),
                request: job,
            })
            .is_ok()
        });
        slot.insert(if sent {
            OsrState::Pending
        } else {
            OsrState::Failed("the JIT thread is gone".into())
        });
        None
    }
}

impl Tiering {
    /// What became of the request to continue `function` in native code from its loop header number `header`: `Some(Ok(()))` when the code is there,
    /// `Some(Err(why))` when it could not be made (the loop stays in the VM), `None` when none was asked for or it is still being made.
    pub fn osr_outcome(&self, function: &str, header: usize) -> Option<Result<(), String>> {
        match &*self.shared.osr.get(&(function.to_owned(), header))? {
            OsrState::Ready(..) => Some(Ok(())),
            OsrState::Failed(why) => Some(Err(why.clone())),
            OsrState::Pending => None,
        }
    }
}

/// Work the JIT threads are in the middle of, and whether the process is ending: when it ends, global state of LLVM is destroyed, and a compile that is
/// still running then crashes. A thread that is not told to stop (the tiering of a VM that is never dropped) is waited for, and starts nothing more.
static COMPILING: AtomicUsize = AtomicUsize::new(0);
static ENDING: AtomicBool = AtomicBool::new(false);

/// Marks a stretch of JIT work; `None` when the process is ending (do nothing then).
struct Compiling;

impl Compiling {
    fn start() -> Option<Compiling> {
        COMPILING.fetch_add(1, Ordering::SeqCst);
        if ENDING.load(Ordering::SeqCst) {
            COMPILING.fetch_sub(1, Ordering::SeqCst);
            return None;
        }
        Some(Compiling)
    }
}

impl Drop for Compiling {
    fn drop(&mut self) {
        COMPILING.fetch_sub(1, Ordering::SeqCst);
    }
}

extern "C" fn wait_for_the_jit() {
    ENDING.store(true, Ordering::SeqCst);
    let give_up = Instant::now() + Duration::from_secs(5);
    while COMPILING.load(Ordering::SeqCst) > 0 && Instant::now() < give_up {
        std::thread::sleep(Duration::from_millis(1));
    }
}

fn dec_pending(shared: &Shared) {
    let mut pending = shared.pending.lock().expect("not poisoned");
    *pending = pending.saturating_sub(1);
    shared.idle.notify_all();
}

/// A function the JIT cannot build stays in the VM, and most such reasons are its limits. A module MLIR refuses is a bug, so it is said, once.
fn warn_rejected(why: &str) {
    static SAID: std::sync::Once = std::sync::Once::new();
    if why.starts_with(crate::build::REJECTED) {
        SAID.call_once(|| eprintln!("warning: the native build failed, so this runs in the interpreter (a compiler bug, please report it): {why}"));
    }
}

fn finish(shared: &Shared, id: FuncId, outcome: Outcome) {
    if let Outcome::Failed(why) = &outcome {
        warn_rejected(why);
    }
    shared.outcomes.insert(id, outcome);
    dec_pending(shared);
}

impl Drop for Tiering {
    fn drop(&mut self) {
        // closing the channel ends the worker's loop
        self.sender.lock().expect("not poisoned").take();
        if let Some(worker) = self.worker.lock().expect("not poisoned").take() {
            let _ = worker.join();
        }
    }
}

fn worker(
    runtime: Arc<Runtime>,
    shared: Arc<Shared>,
    requests: Receiver<Asked>,
    jit: Option<Arc<OrcJit>>,
    source: crate::frontend::Program,
    names: FastMap<FuncId, String>,
    level: u8,
    check: bool,
    profiles: Arc<Profiles>,
    precompiled: Option<crate::frontend::Compiled>,
) {
    // Initialize MLIR/ORC lazily on the first actual JIT request so programs whose functions stay
    // cold in the VM pay zero MLIR/LLVM compilation overhead.
    let mut precompiled = precompiled;
    let mut native: Option<Result<Native, String>> = None;
    let mut queue = Queue::default();
    let mut counted = 0usize;
    loop {
        // the functions to be made again are work too: whoever waits for the JIT to be idle waits for them
        if let Some(Ok(native)) = native.as_ref() {
            if native.upgrades_queued > counted {
                *shared.pending.lock().expect("not poisoned") += native.upgrades_queued - counted;
                counted = native.upgrades_queued;
            }
        }
        // everything asked for so far is ranked, and the hottest is compiled next; when nothing is waiting,
        // immediately process any queued background upgrades or sleep until a new request arrives.
        if queue.is_empty() {
            let has_upgrades = native.as_ref().and_then(|r| r.as_ref().ok()).is_some_and(|n| {
                !n.upgrades.is_empty()
                    || !n.spec_upgrades.is_empty()
                    || !n.osr_upgrades.is_empty()
                    || n.finalizing.is_some()
            });
            if has_upgrades {
                match requests.try_recv() {
                    Ok(asked) => queue.push(asked.priority, asked.request),
                    Err(std::sync::mpsc::TryRecvError::Empty) => {
                        if let Some(Ok(native)) = native.as_mut() {
                            let Some(_busy) = Compiling::start() else { break };
                            native.upgrade(&runtime, &shared);
                        }
                        continue;
                    }
                    Err(std::sync::mpsc::TryRecvError::Disconnected) => break,
                }
            } else if native.is_none() {
                // Nothing compiled yet: block cleanly until the first request or shutdown.
                match requests.recv() {
                    Ok(asked) => queue.push(asked.priority, asked.request),
                    Err(_) => break,
                }
            } else {
                match requests.recv_timeout(Duration::from_millis(50)) {
                    Ok(asked) => queue.push(asked.priority, asked.request),
                    Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {
                        if let Some(Ok(native)) = native.as_mut() {
                            let Some(_busy) = Compiling::start() else { break };
                            native.review(&runtime, &shared);
                        }
                        continue;
                    }
                    Err(_) => break,
                }
            }
        }
        loop {
            match requests.try_recv() {
                Ok(asked) => queue.push(asked.priority, asked.request),
                Err(std::sync::mpsc::TryRecvError::Empty) => break,
                Err(std::sync::mpsc::TryRecvError::Disconnected) => return,
            }
        }
        let Some(request) = queue.pop(&runtime) else {
            continue;
        };
        let Some(_busy) = Compiling::start() else { break };
        let native_ref = native
            .get_or_insert_with(|| build_native(jit.clone(), &source, level, check, precompiled.take()));
        let id = match request {
            Request::Func(id) => {
                // built without its rare blocks already: that is the native code it has
                if shared.deopted.contains_key(&id) {
                    finish(&shared, id, Outcome::Native);
                    continue;
                }
                id
            }
            Request::Deopt(job) => {
                if let Ok(native) = native_ref.as_mut() {
                    if let Ok((id, positions)) = native.compile_deopt(&runtime, &job) {
                        shared.deopted.insert(id, positions);
                    }
                }
                dec_pending(&shared);
                continue;
            }
            Request::Osr(job) => {
                let key = (job.function.clone(), job.header);
                let state = match native_ref.as_mut() {
                    Err(why) => OsrState::Failed(why.clone()),
                    Ok(native) => match native.prepare_osr(&job) {
                        Err(why) => OsrState::Failed(why),
                        Ok(prepared) => {
                            let cells: Vec<Arc<AtomicU64>> = if native.level > QUICK_LEVEL {
                                (0..1 + prepared.extra_headers.len())
                                    .map(|_| Arc::new(AtomicU64::new(0)))
                                    .collect()
                            } else {
                                Vec::new()
                            };
                            match native.compile_osr(
                                &runtime,
                                &job,
                                &prepared,
                                native.level.min(QUICK_LEVEL),
                                "",
                                &cells,
                            ) {
                                Ok((address, sig, inputs)) => {
                                    // made quickly: upgrade at the full level in the background, sharing `prepared`
                                    if !cells.is_empty() {
                                        native.osr_cells.extend(cells.iter().cloned());
                                        native.upgrades_queued += 1;
                                        native.osr_upgrades.push_back((job, prepared, cells));
                                    }
                                    OsrState::Ready(address, sig, inputs)
                                }
                                Err(why) => OsrState::Failed(why),
                            }
                        }
                    },
                };
                if let OsrState::Failed(why) = &state {
                    warn_rejected(why);
                }
                shared.osr.insert(key, state);
                dec_pending(&shared);
                continue;
            }
        };
        let outcome = match native_ref.as_mut() {
            Err(why) => Outcome::Failed(why.clone()),
            Ok(native) => match names.get(&id) {
                None => Outcome::Failed("not a function of the program".into()),
                Some(name) => native
                    .compile_for(&runtime, name, id, &profiles, &shared)
                    .map(|address| {
                        // patch the entry only if nobody changed it since we looked
                        let seen = runtime.entry(id);
                        if runtime.patch_entry(id, seen, address) {
                            Outcome::Native
                        } else {
                            Outcome::Failed("the entry changed while compiling".into())
                        }
                    })
                    .unwrap_or_else(Outcome::Failed),
            },
        };
        // (the functions this one's module made are work before the request is done: a waiter must not see the JIT idle in between)
        if let Ok(native) = native_ref.as_ref() {
            if native.upgrades_queued > counted {
                *shared.pending.lock().expect("not poisoned") += native.upgrades_queued - counted;
                counted = native.upgrades_queued;
            }
        }
        finish(&shared, id, outcome);
    }
}

fn build_native(
    jit: Option<Arc<OrcJit>>,
    source: &crate::frontend::Program,
    level: u8,
    check: bool,
    precompiled: Option<crate::frontend::Compiled>,
) -> Result<Native, String> {
    let compiled = match precompiled {
        Some(compiled) => compiled,
        None => source.compile_beside_vm(check)?,
    };
    let orc = match jit {
        Some(shared) => shared,
        None => Arc::new(OrcJit::new()?),
    };
    // soft-float and wide integer routines for code that needs them; an install without the archive just lacks them
    let _ = orc.add_builtins();
    Ok(Native {
        orc,
        compiled,
        context: jit::context(),
        done: FastSet::default(),
        first: true,
        level,
        check,
        registered: Vec::new(),
        bets: Vec::new(),
        speculated: FastMap::default(),
        upgrades: VecDeque::new(),
        spec_upgrades: VecDeque::new(),
        upgrades_queued: 0,
        osr_upgrades: VecDeque::new(),
        osr_cells: Vec::new(),
        finalizing: None,
        copies: 0,
        full: FastSet::default(),
    })
}

/// Whether a function runs natively now.
pub fn is_native(runtime: &Runtime, id: FuncId) -> bool {
    runtime.tier(id) == Tier::Native
}

#[cfg(test)]
mod queue_tests {
    use super::*;

    fn id_of(request: Request) -> u32 {
        match request {
            Request::Func(id) => id.0,
            Request::Osr(_) | Request::Deopt(_) => u32::MAX,
        }
    }

    #[test]
    fn the_hottest_function_is_compiled_first_and_heat_counts_as_it_is_when_the_turn_comes() {
        let runtime = Runtime::new();
        let ids: Vec<FuncId> = (0..4)
            .map(|i| runtime.declare_function(&format!("f{i}")).unwrap())
            .collect();
        // f0 asked first and warm; f1 hotter; f2 as hot as f0 but asked later; f3 cold
        for (id, calls) in [(0, 10), (1, 500), (2, 10), (3, 1)] {
            for _ in 0..calls {
                runtime.note_call(ids[id]);
            }
        }
        let mut queue = Queue::default();
        for id in &ids {
            queue.push(u64::from(runtime.calls(*id)).max(1), Request::Func(*id));
        }
        // f3 keeps being called while it waits: it overtakes the others
        for _ in 0..1000 {
            runtime.note_call(ids[3]);
        }
        let order: Vec<u32> = std::iter::from_fn(|| queue.pop(&runtime))
            .map(id_of)
            .collect();
        assert_eq!(
            order,
            [ids[3].0, ids[1].0, ids[0].0, ids[2].0],
            "hottest now first, then the older of equals"
        );
        assert!(queue.is_empty());
    }
}
