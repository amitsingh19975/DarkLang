//! `verify-contracts`: proves that a function cannot fail a check and meets its `post`, given its `pre`
//! (`doc/verification.md`).
//!
//! A function is run on symbolic values. Its blocks are taken in an order where each follows what leads to it, every block under
//! the condition that control reaches it. A loop is cut where it goes round: what its header checks is proved on entry, everything
//! the loop writes is then anything, the checks are taken as given, the body is run once, and they are proved again at the end of
//! it, with what the loop says `decreases` (or `increases` to a bound) having moved. A `cf.assert`, a `contract.ensures`, an `llvm.unreachable`
//! or a claim the optimizer would take on trust (`overflowFlags`, `llvm.intr.assume`) is an **obligation**: the solver is asked
//! whether it can be false where it is reached, and is then told it holds. The function's own `contract.requires` is only told; a
//! followed callee's is an obligation. Calls to the library's inlined functions (the operators) and to `@inline` ones are followed
//! into their bodies. Any other call is known by its contract alone ([`Run::call`]). Any op not listed here is refused, so
//! nothing is passed over.
//!
//! The solver is the compiler's own (the `smt` dialect's), asked in SMT-LIB text, which `smtlib` reads. Its budget counts work,
//! never time, so that an answer does not depend on the machine: the same query gets the same answer, `unknown` included, and all
//! three are remembered. Only `unsat` is a proof.
//!
//! The module has to be lowered with every check in it: a check that was left out is not proved.

#[cfg(test)]
mod corpus;
#[cfg(test)]
mod fuzz;
#[cfg(test)]
mod programs;
mod facts;
mod memory;
mod smtlib;

use std::hash::{DefaultHasher, Hash as _, Hasher as _};
use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::LazyLock;

use ahash::{AHashMap, AHashSet};
use rayon::iter::{IntoParallelRefIterator as _, ParallelIterator as _};

use super::{AFTER_NEVER, ASSERT_SINK, CLAIMS_UNREACHABLE, USER_ASSERT};

use dark_lang_diagnostics::errors::diganostic_error::{CannotVerify, ContradictoryPre, KeptAssert, SolverFailed, Unproved};
use dark_lang_diagnostics::errors::Diag;

use memory::{Cell, Memory, Summary};

use crate::parser::dialects::tables::smt_solver::Verdict;
use crate::parser::passes::{inline::inline_call, simplify_cfg::simplify_region, strip_checks::erase_with_inputs};
use crate::parser::{
    analysis::SymbolTableInfo,
    ir::{
        attr::AttrValue,
        context::Context,
        ids::{BlockId, OpId, RegionId, TypeId, ValueId},
        module::Module,
        types::Type,
        value::ValueDef,
        walk::ops_under,
    },
    pass::{Editor, Pass, PassCx, PassFailure, PassLoc, PassResult},
    report as rep,
};

/// How deep calls are followed.
pub(crate) const CALL_DEPTH: u32 = 32;

#[derive(Clone, Default)]
pub struct VerifyContractsPass {
    /// The symbols of the functions to prove; `None`: every function with a body.
    pub functions: Option<Vec<String>>,
    /// Where proved queries are remembered ([`proof_cache_dir`]); `None` asks the solver every time.
    pub cache: Option<PathBuf>,
    /// Print what the proofs took on trust.
    pub report: bool,
}

/// The folder proofs are shared through by every project: `$DARK_CACHE_DIR/proofs`, else `~/.dark/cache/proofs`.
pub fn proof_cache_dir() -> Option<PathBuf> {
    let set = |name: &str| std::env::var_os(name).filter(|v| !v.is_empty()).map(PathBuf::from);
    let cache = set("DARK_CACHE_DIR").or_else(|| Some(set("HOME").or_else(|| set("USERPROFILE"))?.join(".dark").join("cache")))?;
    Some(cache.join("proofs"))
}

/// What the solver is made of: a proof remembered from an earlier solver is not this one's.
static SOLVER: LazyLock<u64> = LazyLock::new(|| {
    let mut hasher = DefaultHasher::new();
    include_str!("../dialects/tables/smt_sat.rs").hash(&mut hasher);
    include_str!("../dialects/tables/smt_solver.rs").hash(&mut hasher);
    include_str!("verify_contracts/smtlib.rs").hash(&mut hasher);
    include_str!("verify_contracts/facts.rs").hash(&mut hasher);
    include_str!("../dialects/tables/smt_poly.rs").hash(&mut hasher);
    include_str!("../analysis/ranges.rs").hash(&mut hasher);
    hasher.finish()
});

/// An answer and, where it is `sat`, the values the query asked for.
type Answer = (Verdict, Vec<(String, u128)>);

/// Where the answer to one query is kept. The file holds the whole query, with which solver was asked, then the answer, so
/// that only the very same question is ever answered from it; the name is just where to look.
struct Proof {
    file: PathBuf,
    asked: String,
}

impl Proof {
    fn new(dir: &Path, query: &str) -> Proof {
        let asked = format!("dark solver {:016x}\n{query}", *SOLVER);
        let mut hasher = DefaultHasher::new();
        asked.hash(&mut hasher);
        Proof { file: dir.join(format!("{:016x}", hasher.finish())), asked }
    }

    /// The answer remembered for this very query.
    fn known(&self) -> Option<Answer> {
        let held = std::fs::read_to_string(&self.file).ok()?;
        let mut lines = held.strip_prefix(&self.asked)?.strip_prefix('\0')?.lines();
        let verdict = match lines.next()? {
            "sat" => Verdict::Sat,
            "unsat" => Verdict::Unsat,
            "unknown" => Verdict::Unknown,
            _ => return None,
        };
        let model = lines.map(|line| line.split_once(' ').and_then(|(name, value)| Some((name.to_owned(), value.parse().ok()?))));
        Some((verdict, model.collect::<Option<_>>()?))
    }

    /// Written aside and renamed, so a build beside this one never reads half a proof. A cache that can't be written
    /// only costs the next build the time.
    fn remember(&self, (verdict, model): &Answer) {
        let Some(dir) = self.file.parent() else { return };
        // (a name of its own: two threads may be asked the very same question)
        static ASIDE: AtomicU64 = AtomicU64::new(0);
        let aside = self.file.with_extension(format!("{}-{}", std::process::id(), ASIDE.fetch_add(1, Ordering::Relaxed)));
        let model: String = model.iter().map(|(name, value)| format!("{name} {value}\n")).collect();
        let held = format!("{}\0{}\n{model}", self.asked, word(*verdict));
        if std::fs::create_dir_all(dir).is_ok() && std::fs::write(&aside, held).is_ok() {
            let _ = std::fs::rename(&aside, &self.file);
        }
    }
}

/// The verdict as SMT-LIB says it.
fn word(verdict: Verdict) -> &'static str {
    match verdict {
        Verdict::Sat => "sat",
        Verdict::Unsat => "unsat",
        Verdict::Unknown => "unknown",
    }
}

/// Adds `query` and its answer to the folder `DARK_QUERY_LOG` names: how the corpus the solver is tested on is gathered
/// (`corpus.rs`). Its name is the query's hash, so a question asked again is one file.
fn record(query: &str, verdict: &str) {
    let Some(dir) = std::env::var_os("DARK_QUERY_LOG").map(PathBuf::from) else { return };
    let mut hasher = DefaultHasher::new();
    query.hash(&mut hasher);
    let file = dir.join(format!("{:016x}.smt2", hasher.finish()));
    if let Err(e) = std::fs::create_dir_all(&dir).and_then(|()| std::fs::write(&file, format!("; {verdict}\n{query}"))) {
        eprintln!("DARK_QUERY_LOG: {}: {e}", file.display());
    }
}

/// What proving one function gave.
struct Outcome {
    function: OpId,
    /// Whether its checks are all proved, but for the `asserts` that stay.
    proved: bool,
    found: Vec<Failure>,
    asserts: Vec<(OpId, OpId, Diag)>,
    trusted: Vec<OpId>,
}

impl Pass for VerifyContractsPass {
    fn name(&self) -> &'static str {
        "verify-contracts"
    }

    fn run(&mut self, cx: &mut PassCx<'_>, target: OpId) -> PassResult {
        let symbols = cx.analysis::<SymbolTableInfo>(target)?;
        let (module, ctx) = (cx.module(), cx.ctx());
        let chosen: Vec<OpId> = ops_under(module, target)
            .into_iter()
            // (a declaration with no body has nothing to prove: its clauses are trusted, and reported as such)
            .filter(|&op| module.get_string(module.op(op).name) == "func.func" && !module.op(op).regions.is_empty())
            .filter(|&op| self.functions.as_ref().is_none_or(|names| names.iter().any(|n| *n == module.get_ident(module.op(op).sym_name))))
            .collect();
        // the functions whose checks are all proved
        let mut proved = Vec::new();
        let mut found = Vec::new();
        let cache = self.cache.as_deref();
        let outcomes: Vec<Outcome> = chosen
            .par_iter()
            .map(|&function| {
                let mut rejected = AHashSet::new();
                loop {
                    let mut run = Run::new(module, ctx, &symbols, cache);
                    run.proved_here = &chosen;
                    run.rejected.clone_from(&rejected);
                    let outcome = run.function(function);
                    // the body was proved with a guess that is not true: again without it
                    if !run.failed.is_empty() {
                        rejected.extend(run.failed);
                        continue;
                    }
                    // the checks stay where they rest on asserts this build leaves out
                    let proved = outcome.is_ok() && run.found.is_empty() && !run.unchecked;
                    let mut found = run.found;
                    found.extend(outcome.err());
                    break Outcome { function, proved, found, asserts: run.kept, trusted: run.trusted };
                }
            })
            .collect();
        let name = |op: OpId| {
            let symbol = module.get_ident(module.op(op).sym_name);
            symbol.split('$').next().unwrap_or_default().to_owned()
        };
        // (in the order of the functions, however they finished)
        let mut warned = AHashSet::new();
        for Outcome { function, proved: ok, found: failures, asserts, trusted } in outcomes {
            if self.report {
                let mut lines: Vec<String> = trusted
                    .into_iter()
                    .filter_map(|callee| {
                        let declared = module.op(callee).regions.is_empty();
                        // (what is proved here too is not taken on trust)
                        if chosen.contains(&callee) {
                            return None;
                        }
                        let what = match declared && attr(module, ctx, callee, "declared_post").is_some() {
                            true => "for its `post`, which nothing checks, and not to panic",
                            false => "not to panic",
                        };
                        Some(format!("trusted: `{}` is relied on by `{}` {what}", name(callee), name(function)))
                    })
                    .collect();
                lines.sort();
                lines.dedup();
                lines.iter().for_each(|line| eprintln!("{line}"));
            }
            let mut stay = AHashSet::new();
            for (keep, at, diag) in asserts {
                stay.insert(keep);
                if warned.insert(at) {
                    cx.diagnostics().warning_at(PassLoc::Op(at), diag);
                }
            }
            if ok {
                proved.push((function, stay));
            }
            found.extend(failures);
        }
        let failed = !found.is_empty();
        for (at, diag) in found {
            cx.diagnostics().report(&rep::Report { kind: rep::Kind::Raw(diag), primary: PassLoc::Op(at), labels: Vec::new() });
        }
        if failed {
            return Err(PassFailure);
        }
        // what each proved function keeps is read before anything is inlined: a callee brings marks and checks of its own
        let kept: Vec<(OpId, AHashSet<OpId>)> = proved
            .into_iter()
            .map(|(function, mut stay)| {
                stay.extend(kept_checks(module, ctx, function));
                (function, stay)
            })
            .collect();
        let ops = ops_under(module, target);
        let marked = ops.iter().any(|&op| is_mark(module, ctx, op));
        let contracts: Vec<OpId> = ops.iter().copied().filter(|&op| attr(module, ctx, op, "contract_of").is_some()).collect();
        let named: Vec<OpId> = ops
            .into_iter()
            .filter(|&op| ["contract_pre", "contract_post", "contract_measure"].iter().any(|k| attr(module, ctx, op, k).is_some()))
            .collect();
        if kept.is_empty() && !marked && contracts.is_empty() {
            return Ok(());
        }
        let ctx = cx.ctx_shared();
        let mut editor = cx.edit()?;
        for (function, kept) in kept {
            drop_proved_checks(&mut editor, ctx, &symbols, function, &kept);
        }
        // the contracts have been read
        for function in named {
            editor.remove_attr(ctx, function, "contract_pre");
            editor.remove_attr(ctx, function, "contract_post");
            editor.remove_attr(ctx, function, "contract_measure");
        }
        for contract in contracts {
            editor.erase_op(contract);
        }
        // the marks around leading asserts have been read
        let marks: Vec<OpId> = ops_under(editor.module(), target).into_iter().filter(|&op| is_mark(editor.module(), ctx, op)).collect();
        for mark in marks {
            editor.erase_op(mark);
        }
        Ok(())
    }
}

fn is_mark(module: &Module, ctx: &Context, op: OpId) -> bool {
    module.get_string(module.op(op).name) == "arith.constant"
        && ["liftBegin", "liftEnd", "owedBegin", "owedEnd", "loopChecks", "measureBounded"].iter().any(|k| attr(module, ctx, op, k).is_some())
}

/// The checks of `function` that stay though it was proved: its `pre`, which callers that proved nothing rely on, and its
/// leading asserts, which its own proof took as given.
fn kept_checks(module: &Module, ctx: &Context, function: OpId) -> AHashSet<OpId> {
    let mut kept = AHashSet::new();
    let mut lifting = false;
    let in_loops = loop_check_ops(module, ctx, function);
    for op in ops_under(module, function) {
        if attr(module, ctx, op, "liftBegin").is_some() || attr(module, ctx, op, "liftEnd").is_some() {
            lifting = attr(module, ctx, op, "liftBegin").is_some();
        } else if lifting || (module.get_string(module.op(op).name) == "contract.requires" && !in_loops.contains(&op)) {
            kept.insert(op);
        }
    }
    kept
}

/// Whether `op` is the region a loop's header checks in (`invariant`, `decreases`, `increases`).
fn is_loop_checks(module: &Module, ctx: &Context, op: OpId) -> bool {
    let data = module.op(op);
    if module.get_string(data.name) != "scf.execute_region" {
        return false;
    }
    let first = data.regions.first().and_then(|&r| module.region(r).blocks.first()).and_then(|&b| module.block_ops(b).next());
    first.is_some_and(|op| attr(module, ctx, op, "loopChecks").is_some())
}

/// Everything inside the loop checks of `function`: a check there is the loop's, not a `pre`.
fn loop_check_ops(module: &Module, ctx: &Context, function: OpId) -> AHashSet<OpId> {
    let checks = ops_under(module, function).into_iter().filter(|&op| is_loop_checks(module, ctx, op));
    checks.flat_map(|op| ops_under(module, op)).collect()
}

/// The callee of `call`, where the verifier follows it: the library's operators and conversions, and `@inline` functions.
pub(crate) fn followed(module: &Module, ctx: &Context, symbols: &SymbolTableInfo, call: OpId) -> Option<OpId> {
    if module.get_string(module.op(call).name) != "func.call" {
        return None;
    }
    let Some(AttrValue::SymbolRef(path, _)) = attr(module, ctx, call, "callee") else { return None };
    let callee = symbols.resolve_from(module, call, path)?;
    let inline = ["alwaysinline", "inlinehint"].iter().any(|k| attr(module, ctx, callee, k).is_some());
    (inline && !module.op(callee).regions.is_empty()).then_some(callee)
}

/// Deletes every check a proof covered. What `function` calls was followed by the proof, so it is inlined first: the checks
/// are then this function's copy, and the callee keeps its own for who proved nothing. What an operation claims (that it
/// can't overflow) has been proved too, so it stays claimed in a build that leaves the checks out.
fn drop_proved_checks(editor: &mut Editor<'_>, ctx: &Context, symbols: &SymbolTableInfo, function: OpId, kept: &AHashSet<OpId>) {
    for _ in 0..CALL_DEPTH {
        let module = editor.module();
        let calls: Vec<(OpId, OpId)> = ops_under(module, function)
            .into_iter()
            .filter(|op| !kept.contains(op))
            .filter_map(|op| followed(module, ctx, symbols, op).map(|callee| (op, callee)))
            .collect();
        let mut any = false;
        for (call, callee) in calls {
            any |= inline_call(editor, ctx, call, callee).is_some();
        }
        if !any {
            break;
        }
    }
    let module = editor.module();
    let mut checks = Vec::new();
    let mut claims = Vec::new();
    for op in ops_under(module, function) {
        if kept.contains(&op) {
            continue;
        }
        match module.get_string(module.op(op).name) {
            "cf.assert" | "contract.ensures" | "contract.requires" => checks.push(op),
            _ if attr(module, ctx, op, "debugCheck").is_some() => claims.push(op),
            _ => {}
        }
    }
    for claim in claims {
        editor.remove_attr(ctx, claim, "debugCheck");
    }
    let Some(&region) = editor.module().op(function).regions.first() else { return };
    for check in checks {
        erase_with_inputs(editor, check);
    }
    simplify_region(editor, ctx, region);
}

pub(crate) fn attr<'a>(module: &'a Module, ctx: &'a Context, op: OpId, key: &str) -> Option<&'a AttrValue> {
    let AttrValue::Dict(entries, _) = ctx.get_attr(module.op(op).attrs)? else { return None };
    let (_, id) = entries.iter().find(|(k, _)| module.get_string(*k) == key)?;
    ctx.get_attr(*id)
}

/// Whether the `index`-th parameter of `function` is lent to it alone to write (`inout`).
fn exclusive(module: &Module, ctx: &Context, function: OpId, index: usize) -> bool {
    let Some(AttrValue::List(params, _)) = attr(module, ctx, function, "arg_attrs") else { return false };
    let Some(AttrValue::Dict(entries, _)) = params.get(index) else { return false };
    entries.iter().any(|(k, _)| module.get_string(*k) == "mut")
}

/// A symbolic value. Terms are SMT-LIB text: a literal or the name of a definition.
#[derive(Clone, PartialEq)]
enum Term {
    Bool(String),
    Bits(String, u32),
    /// What a `llvm.intr.*.with.overflow` gives.
    Pair(Box<Term>, Box<Term>),
    /// A struct or a short array, by part.
    Record(Vec<Term>),
    /// A slice or other `memref` of one dimension: its length, and the size of an element.
    View { len: String, stride: u64 },
    /// The address of a byte of a variable.
    Place(ValueId, u64),
    /// An address somewhere in a variable, with this many bytes of room, at an offset known only when it runs.
    Within(ValueId, u64),
    /// The address of the element `at` of a slice of `len`, or one past its end.
    Data { len: String, at: String, stride: u64 },
    /// An address inside one element of a slice, with this many bytes of room.
    Inside(u64),
    /// A value of a type nothing here computes with (a float, a string): no operation on it is accepted.
    Opaque,
}

impl Term {
    fn is_address(&self) -> bool {
        matches!(self, Term::Place(..) | Term::Within(..) | Term::Data { .. } | Term::Inside(_))
    }
}

type Failure = (OpId, Diag);

/// What a loop or a recursive function says gets closer to its end: one side going `decreases`, or `increases` up to `bound`.
#[derive(Clone)]
struct Measure {
    value: String,
    width: u32,
    up: bool,
    /// The most an `increases` may reach (`to n`).
    bound: Option<String>,
}

impl Measure {
    /// What has to hold for `next` to be closer to the end than `self`, and how to say it; `None` if they measure differently.
    fn progress(&self, next: &Measure) -> Option<(String, &'static str)> {
        let (before, after) = (&self.value, &next.value);
        if self.width != next.width || self.up != next.up {
            return None;
        }
        // (strictly one way through the values of an integer: it runs out of them, with a `to` or without)
        Some(match (&next.bound, self.up) {
            (_, false) => (format!("(bvult {after} {before})"), "brings `decreases` down"),
            (None, true) => (format!("(bvugt {after} {before})"), "takes `increases` up"),
            (Some(most), true) => (format!("(and (bvugt {after} {before}) (bvule {after} {most}))"), "takes `increases` up, no further than its bound"),
        })
    }
}

/// What a loop's condition suggests where it says nothing of its end: its counter gets closer to the limit, and so never passes
/// it (`while i < n`). Nothing is taken from a guess that is not proved.
#[derive(Clone)]
struct Guess {
    /// The variable, or part of one, the loop writes.
    counter: Cell,
    /// What it is compared with, which the loop does not write.
    limit: String,
    up: bool,
    signed: bool,
    /// The comparison with the limit that is taken to hold in the header (`bvule`).
    invariant: Option<String>,
}

/// What is known about a loop before its header runs.
struct Entry {
    reach: String,
    /// What memory holds on the way in.
    memory: Memory,
    /// The variables the loop writes, and the last name made before they became anything.
    written: AHashSet<ValueId>,
    names: u32,
}

/// What the checks of a loop's header say about its end.
#[derive(Clone, Default)]
struct Ends {
    measure: Option<Measure>,
    /// A counter stepping to the end of its range, which needs no measure.
    bounded: bool,
    guess: Option<Guess>,
}

/// How the checks of a loop's header are being run.
#[derive(Clone, Copy)]
enum Checking {
    /// To be proved: the text says where.
    Prove(&'static str),
    /// Taken as given, in an arbitrary time round.
    Assume,
}

/// A way into a block, or out of a region: the condition it is taken under, the values handed over, and the slots as they are then.
struct Edge {
    reach: String,
    values: Vec<Term>,
    memory: Memory,
}

struct Run<'a> {
    module: &'a Module,
    ctx: &'a Context,
    symbols: &'a SymbolTableInfo,
    /// Declarations, definitions and what has been shown or assumed so far.
    script: String,
    names: u32,
    env: AHashMap<ValueId, Term>,
    /// The verified function's parameters: their names in the source and in the script.
    params: Vec<(String, Term)>,
    found: Vec<Failure>,
    /// The `assert`s not shown, which stay: what of the function to keep for each, where to say so, and what.
    kept: Vec<(OpId, OpId, Diag)>,
    /// The call of the function being proved that is being followed.
    site: Option<OpId>,
    depth: u32,
    /// Between the marks around this function's leading asserts, which count as its `pre`.
    lifting: bool,
    /// The same in a followed callee, whose caller has them to prove.
    callee_lifting: bool,
    /// Between the marks around the `pre` of a callee the front end spliced in, which is this function's to prove.
    owed: bool,
    /// Running a callee's `post` at a call: the callee owes it, so it is taken as given, and so is nothing else there.
    assuming: bool,
    /// The function being proved.
    proving: OpId,
    /// What memory holds after the call whose `post` is running: its `old`s are read before this takes over.
    after: Option<Memory>,
    /// Two references were joined into one, which nothing here can follow.
    mixed: bool,
    /// The functions this build proves.
    proved_here: &'a [OpId],
    /// The `decreases` or `increases` of the function being proved, on entry.
    measure: Option<Measure>,
    /// Set while the checks of a loop's header run, with what they say of its end.
    checking: Option<Checking>,
    ends: Ends,
    /// What each Boolean made by a comparison compares.
    compared: AHashMap<String, (String, Term, Term)>,
    /// The loops whose guessed invariant did not hold up, and those found so in this run.
    rejected: AHashSet<BlockId>,
    failed: AHashSet<BlockId>,
    /// The functions known only by their contracts that this proof relies on.
    trusted: Vec<OpId>,
    /// Whether a callee can call it back.
    calls_back: AHashMap<OpId, bool>,
    /// This build leaves those asserts out, so nothing checks what was taken as given.
    unchecked: bool,
    /// The value each leaf of a variable has in an era before anything writes it.
    initial: AHashMap<(ValueId, u32, u64, TypeId), Term>,
    /// The last era a variable was moved to.
    eras: u32,
    /// The bytes each variable has.
    extents: AHashMap<ValueId, u64>,
    /// The variables a slice was made of, which can be written through it unseen.
    escaped: AHashSet<ValueId>,
    /// The parameters that are variables, by the names they have in the source.
    param_names: AHashMap<ValueId, String>,
    /// What each inlined function writes.
    summaries: AHashMap<OpId, Rc<Summary>>,
    cache: Option<&'a Path>,
    /// Where a failure is reported: the op of the verified function that is being run (a check inside an operator is at its use).
    at: OpId,
}

impl<'a> Run<'a> {
    fn new(module: &'a Module, ctx: &'a Context, symbols: &'a SymbolTableInfo, cache: Option<&'a Path>) -> Self {
        Run { module, ctx, symbols, script: String::new(), names: 0, env: AHashMap::new(), params: Vec::new(), found: Vec::new(), kept: Vec::new(), site: None, depth: 0, lifting: false, callee_lifting: false, owed: false, assuming: false, proving: OpId::default(), calls_back: AHashMap::new(), trusted: Vec::new(), proved_here: &[], measure: None, checking: None, ends: Ends::default(), compared: AHashMap::new(), rejected: AHashSet::new(), failed: AHashSet::new(), after: None, mixed: false, unchecked: false, initial: AHashMap::new(), eras: 0, extents: AHashMap::new(), escaped: AHashSet::new(), param_names: AHashMap::new(), summaries: AHashMap::new(), cache, at: OpId::default() }
    }

    fn op_name(&self, op: OpId) -> &'a str {
        self.module.get_string(self.module.op(op).name)
    }

    fn unsupported(&self, why: &str) -> Failure {
        (self.at, CannotVerify::diag(why))
    }

    fn width(&self, value: ValueId) -> Option<u32> {
        match self.ctx.get_type(self.module.value(value).ty.base())? {
            Type::Integer(w) => Some(*w),
            Type::Index { .. } => Some(self.module.target.pointer_width()),
            _ => None,
        }
    }

    fn define(&mut self, sort: &str, term: String) -> String {
        self.names += 1;
        let name = format!("v{}", self.names);
        self.script.push_str(&format!("(define-fun {name} () {sort} {term})\n"));
        name
    }

    fn bool(&mut self, term: String) -> Term {
        Term::Bool(self.define("Bool", term))
    }

    fn bits(&mut self, term: String, width: u32) -> Term {
        Term::Bits(self.define(&format!("(_ BitVec {width})"), term), width)
    }

    /// An arbitrary value of `value`'s type.
    fn arbitrary(&mut self, value: ValueId) -> Term {
        self.arbitrary_of(self.module.value(value).ty)
    }

    fn constant(&mut self, value: ValueId, n: i128) -> Term {
        match self.width(value) {
            Some(1) => Term::Bool((n != 0).to_string()),
            Some(w) if w <= 128 => {
                let low = if w == 128 { n as u128 } else { (n as u128) & ((1u128 << w) - 1) };
                Term::Bits(format!("(_ bv{low} {w})"), w)
            }
            _ => Term::Opaque,
        }
    }

    /// Asks whether `condition` (a term that is true where something goes wrong) can hold; the solver's answer and model.
    fn solve(&self, condition: &str) -> Result<Answer, Failure> {
        let names: Vec<&str> = self
            .params
            .iter()
            .filter_map(|(_, t)| match t {
                Term::Bool(n) | Term::Bits(n, _) => Some(n.as_str()),
                _ => None,
            })
            .collect();
        let mut query = format!("{}(assert {condition})\n(check-sat)\n", self.script);
        if !names.is_empty() {
            query.push_str(&format!("(get-value ({}))\n", names.join(" ")));
        }
        let proof = self.cache.map(|dir| Proof::new(dir, &query));
        let answer = match proof.as_ref().and_then(Proof::known) {
            Some(answer) => answer,
            None => {
                // (a query the reader does not know is a script this pass got wrong: never a proof)
                let answer = smtlib::answer(&query).map_err(|why| (self.at, SolverFailed::diag(&why)))?;
                if let Some(proof) = proof {
                    proof.remember(&answer);
                }
                answer
            }
        };
        record(&query, word(answer.0));
        Ok(answer)
    }

    /// The parameters' values in a model, as `a = 1, b = 2`.
    fn counterexample(&self, model: &[(String, u128)]) -> String {
        let mut out = Vec::new();
        for (name, term) in &self.params {
            let (term, width) = match term {
                Term::Bool(n) => (n, None),
                Term::Bits(n, w) => (n, Some(*w)),
                _ => continue,
            };
            let Some(&(_, n)) = model.iter().find(|(asked, _)| asked == term) else { continue };
            out.push(match width {
                None => format!("{name} = {}", n != 0),
                // (the IR does not say whether an integer is signed)
                Some(width) if width < 128 && n >> (width - 1) != 0 => format!("{name} = {} ({n} unsigned)", n as i128 - (1i128 << width)),
                Some(_) => format!("{name} = {n}"),
            });
        }
        if out.is_empty() { "there is a path where it is false".to_owned() } else { format!("false when {}", out.join(", ")) }
    }

    /// `holds` has to be true wherever `reach` is; it is taken as true from here on.
    fn prove(&mut self, reach: &str, holds: &str, what: &str) -> Result<(), Failure> {
        if let Some(why) = self.unproved(reach, holds)? {
            self.found.push((self.at, Unproved::diag(what, &why)));
        }
        Ok(())
    }

    /// An `assert` at `op` that need not be proved where the program wrote it itself: it stays in the program, which stops
    /// there when it is false, so what follows may rely on it.
    fn prove_assert(&mut self, op: OpId, reach: &str, holds: &str, what: &str) -> Result<(), Failure> {
        // (in what is followed, only a call of the program's leaves something to keep it in)
        let stays = attr(self.module, self.ctx, op, USER_ASSERT).is_some() && !self.callee_lifting && (self.depth == 0 || self.site.is_some());
        if !stays {
            return self.prove(reach, holds, what);
        }
        if let Some(why) = self.unproved(reach, holds)? {
            self.kept.push((self.site.unwrap_or(op), self.at, KeptAssert::diag(&why)));
        }
        Ok(())
    }

    /// Asks whether `holds` wherever `reach` does, and takes it as given from here; why not, where it is not shown.
    fn unproved(&mut self, reach: &str, holds: &str) -> Result<Option<String>, Failure> {
        // (a check inside a `post` may be one this build leaves out: nothing follows from it)
        if self.assuming {
            return Ok(None);
        }
        let (verdict, model) = self.solve(&format!("(and {reach} (not {holds}))"))?;
        let why = match verdict {
            Verdict::Unsat => None,
            Verdict::Sat => {
                // small numbers read better, where there are any
                let small: Vec<String> = self
                    .params
                    .iter()
                    .filter_map(|(_, t)| match t {
                        Term::Bits(n, w) if (9..128).contains(w) => Some(format!("(bvsle (_ bv{} {w}) {n}) (bvsle {n} (_ bv100 {w}))", (1u128 << w) - 100)),
                        _ => None,
                    })
                    .collect();
                let near = self.solve(&format!("(and {reach} (not {holds}) {})", small.join(" ")))?;
                let model = if near.0 == Verdict::Sat { near.1 } else { model };
                Some(self.counterexample(&model))
            }
            Verdict::Unknown => Some("the solver could not decide it within its limit".to_owned()),
        };
        self.assume(reach, holds);
        Ok(why)
    }

    fn assume(&mut self, reach: &str, holds: &str) {
        self.script.push_str(&format!("(assert (=> {reach} {holds}))\n"));
    }

    fn function(&mut self, function: OpId) -> Result<(), Failure> {
        self.at = function;
        self.proving = function;
        if attr(self.module, self.ctx, function, "generics").is_some() || attr(self.module, self.ctx, function, "sym_generics").is_some() {
            return Err(self.unsupported("a generic function"));
        }
        let Some(&region) = self.module.op(function).regions.first() else {
            return Err(self.unsupported("a function with no body"));
        };
        let Some(&entry) = self.module.region(region).blocks.first() else {
            return Err(self.unsupported("a function with no body"));
        };
        let mut args = Vec::new();
        for (index, &param) in self.module.block(entry).args.iter().enumerate() {
            let name = self.module.get_ident(self.module.value(param).name).to_string();
            // (an `inout` or borrowed parameter: what it refers to is a variable like a local)
            if let Some(extent) = self.behind(function, index) {
                self.extents.insert(param, extent);
                self.param_names.insert(param, name);
                args.push(Term::Place(param, 0));
                continue;
            }
            let term = self.arbitrary(param);
            let ty = self.module.value(param).ty;
            self.name_value(&name, ty, &term);
            args.push(term);
        }
        let memory = Memory::new();
        let entered = self.measured(function, args.clone(), "true", &memory)?;
        self.measure = entered;
        self.region(region, args, "true".to_owned(), memory, true)?;
        if self.mixed {
            return Err(self.unsupported("a reference chosen between two variables"));
        }
        Ok(())
    }

    /// The blocks of `region`, each after every block that leads to it, but for the ways round a loop, which are returned too.
    fn order(&self, region: RegionId) -> (Vec<BlockId>, AHashSet<(BlockId, BlockId)>) {
        let (mut order, mut back) = (Vec::new(), AHashSet::new());
        let Some(&entry) = self.module.region(region).blocks.first() else { return (order, back) };
        let mut open = AHashSet::new();
        let mut done = AHashSet::new();
        // (block, whether its successors have been visited)
        let mut stack = vec![(entry, false)];
        while let Some((block, leaving)) = stack.pop() {
            if leaving {
                open.remove(&block);
                if done.insert(block) {
                    order.push(block);
                }
                continue;
            }
            if done.contains(&block) || !open.insert(block) {
                continue;
            }
            stack.push((block, true));
            for op in self.module.block_ops(block) {
                for successor in &self.module.op(op).successors {
                    if open.contains(&successor.block) {
                        back.insert((block, successor.block));
                    } else {
                        stack.push((successor.block, false));
                    }
                }
            }
        }
        order.reverse();
        (order, back)
    }

    /// The blocks of the loop at `header`: those that reach a way round without passing it.
    fn members(&self, order: &[BlockId], back: &AHashSet<(BlockId, BlockId)>, header: BlockId) -> Result<AHashSet<BlockId>, Failure> {
        let mut into: AHashMap<BlockId, Vec<BlockId>> = AHashMap::new();
        for &block in order {
            for op in self.module.block_ops(block) {
                for successor in &self.module.op(op).successors {
                    into.entry(successor.block).or_default().push(block);
                }
            }
        }
        let mut members: AHashSet<BlockId> = [header].into_iter().collect();
        let mut rest: Vec<BlockId> = back.iter().filter(|(_, to)| *to == header).map(|&(from, _)| from).collect();
        while let Some(block) = rest.pop() {
            if members.insert(block) {
                // (a loop entered anywhere but at its header is not one this can cut)
                if order.first() == Some(&block) {
                    return Err(self.unsupported("a loop entered in two places"));
                }
                rest.extend(into.get(&block).into_iter().flatten().copied());
            }
        }
        Ok(members)
    }

    /// What the loop of `members` can write is anything from here on.
    fn forget_written(&mut self, members: &AHashSet<BlockId>, memory: &mut Memory) -> AHashSet<ValueId> {
        let slots = self.written_in(members, memory);
        for &slot in &slots {
            self.forget(slot, memory);
        }
        slots
    }

    /// Runs the checks the loop at `header` starts with, if it has any, and returns what they say of its end.
    fn loop_checks(&mut self, header: BlockId, reach: &str, memory: &Memory, how: Checking) -> Result<Ends, Failure> {
        let checks = self.module.block_ops(header).find(|&op| is_loop_checks(self.module, self.ctx, op));
        let Some(region) = checks.and_then(|op| self.module.op(op).regions.first().copied()) else { return Ok(Ends::default()) };
        let checking = self.checking.replace(how);
        let ends = std::mem::take(&mut self.ends);
        let assuming = self.assuming;
        self.assuming |= matches!(how, Checking::Assume);
        let ran = self.region(region, Vec::new(), reach.to_owned(), memory.clone(), false);
        self.assuming = assuming;
        self.checking = checking;
        let found = std::mem::replace(&mut self.ends, ends);
        ran.map(|_| found)
    }

    /// Whether nothing leaves the loop of the blocks `members`: no branch out of it, and no return from inside it.
    fn endless(&self, members: &AHashSet<BlockId>) -> bool {
        members.iter().flat_map(|&block| self.module.block_ops(block)).all(|op| {
            !matches!(self.op_name(op), "func.return" | "scf.yield") && self.module.op(op).successors.iter().all(|s| members.contains(&s.block))
        })
    }

    /// Runs `region` from `reach` with `args`, and returns the ways out of it. `outer`: it is the verified function's own body, so its
    /// ops are where a failure is reported.
    fn region(
        &mut self,
        region: RegionId,
        args: Vec<Term>,
        reach: String,
        memory: Memory,
        outer: bool,
    ) -> Result<Vec<Edge>, Failure> {
        let (order, back) = self.order(region);
        // what each loop's header said of its end, on the arbitrary time round
        let mut heads: AHashMap<BlockId, Ends> = AHashMap::new();
        let mut entries: AHashMap<BlockId, Entry> = AHashMap::new();
        // memory in the header on the arbitrary time round
        let mut heads_memory: AHashMap<BlockId, Memory> = AHashMap::new();
        let mut incoming: AHashMap<BlockId, Vec<Edge>> = AHashMap::new();
        if let Some(&entry) = order.first() {
            incoming.insert(entry, vec![Edge { reach, values: args, memory }]);
        }
        let mut exits = Vec::new();
        for &block in &order {
            let Some(edges) = incoming.remove(&block) else { continue };
            let (reach, values, mut memory) = self.join(edges);
            for (&param, value) in self.module.block(block).args.iter().zip(values) {
                self.env.insert(param, value);
            }
            if back.iter().any(|&(_, to)| to == block) {
                self.loop_checks(block, &reach, &memory, Checking::Prove("on entry"))?;
                // from here it is any time round
                let members = self.members(&order, &back, block)?;
                let entry = memory.clone();
                let names = self.names;
                let written = self.forget_written(&members, &mut memory);
                entries.insert(block, Entry { reach: reach.clone(), memory: entry, written, names });
                for &param in &self.module.block(block).args {
                    let value = self.arbitrary(param);
                    self.env.insert(param, value);
                }
                let mut ends = self.loop_checks(block, &reach, &memory, Checking::Assume)?;
                // (a loop with no way out never returns, on purpose: nothing comes after it that would need it to end)
                ends.bounded |= self.endless(&members);
                heads.insert(block, ends);
                heads_memory.insert(block, memory.clone());
            }
            let ops: Vec<OpId> = self.module.block_ops(block).collect();
            for op in ops {
                if outer {
                    self.at = op;
                }
                let data = self.module.op(op);
                let operands: Vec<Term> = data.operands.iter().map(|u| self.env.get(&u.value).cloned().unwrap_or(Term::Opaque)).collect();
                match self.op_name(op) {
                    "cf.br" | "cf.cond_br" => {
                        if let (Some(entry), Some(Term::Bool(condition)), Some(head)) = (entries.get(&block), operands.first(), heads.get_mut(&block))
                            && head.measure.is_none()
                        {
                            head.guess = self.guess(block, condition, entry, &memory)?;
                        }
                        let conditions = match (self.op_name(op), operands.first()) {
                            ("cf.br", _) => vec![reach.clone()],
                            (_, Some(Term::Bool(c))) => vec![
                                self.define("Bool", format!("(and {reach} {c})")),
                                self.define("Bool", format!("(and {reach} (not {c}))")),
                            ],
                            _ => return Err(self.unsupported("a branch on a value it does not follow")),
                        };
                        for (successor, condition) in data.successors.iter().zip(conditions) {
                            let values: Vec<Term> = successor.args.iter().map(|u| self.env.get(&u.value).cloned().unwrap_or(Term::Opaque)).collect();
                            if !back.contains(&(block, successor.block)) {
                                incoming.entry(successor.block).or_default().push(Edge { reach: condition, values, memory: memory.clone() });
                                continue;
                            }
                            let head = heads.get(&successor.block).cloned().unwrap_or_default();
                            let at_head = heads_memory.get(&successor.block).cloned().unwrap_or_default();
                            self.again(successor.block, head, &at_head, values, &condition, &memory)?;
                        }
                    }
                    "func.return" | "scf.yield" => exits.push(Edge { reach: reach.clone(), values: operands, memory: memory.clone() }),
                    _ => self.op(op, &operands, &reach, &mut memory)?,
                }
            }
        }
        Ok(exits)
    }

    /// What the condition of the loop at `header` suggests, with its invariant taken as given if it holds on the way in.
    fn guess(&mut self, header: BlockId, condition: &str, entry: &Entry, memory: &Memory) -> Result<Option<Guess>, Failure> {
        let Some((predicate, a, b)) = self.compared.get(condition).cloned() else { return Ok(None) };
        let variable = |t: &Term| {
            entry.written.iter().copied().find_map(|slot| {
                let leaves = &memory.get(&slot)?.leaves;
                leaves.iter().find(|(_, leaf)| leaf.term == *t).map(|(&offset, _)| (slot, offset))
            })
        };
        // made before the loop's variables became anything, or written out
        let fixed = |t: &Term| match t {
            Term::Bits(n, _) => n.starts_with("(_ bv") || n.strip_prefix('v').and_then(|n| n.parse::<u32>().ok()).is_some_and(|n| n <= entry.names),
            _ => false,
        };
        // as `counter relation limit`, whichever side the counter is written on
        let turned = match predicate.as_str() {
            "ult" => "ugt",
            "ugt" => "ult",
            "slt" => "sgt",
            "sgt" => "slt",
            "ule" => "uge",
            "uge" => "ule",
            "sle" => "sge",
            "sge" => "sle",
            other => other,
        };
        let (counter, limit, relation) = match (variable(&a), variable(&b)) {
            (Some(counter), None) if fixed(&b) => (counter, b, predicate.as_str()),
            (None, Some(counter)) if fixed(&a) => (counter, a, turned),
            _ => return Ok(None),
        };
        let Term::Bits(limit, _) = limit else { return Ok(None) };
        let zero = limit.starts_with("(_ bv0 ");
        let signed = relation.starts_with('s');
        let (up, invariant) = match relation {
            "ult" => (true, Some("bvule")),
            "slt" => (true, Some("bvsle")),
            "ugt" => (false, (!zero).then_some("bvuge")),
            "sgt" => (false, Some("bvsge")),
            "ule" | "sle" => (true, None),
            "uge" | "sge" => (false, None),
            "ne" if zero => (false, None),
            "ne" => (true, Some("bvule")),
            _ => return Ok(None),
        };
        let (slot, offset) = counter;
        let Some(ty) = memory.get(&slot).and_then(|var| var.leaves.get(&offset)).map(|leaf| leaf.ty) else { return Ok(None) };
        let counter = Cell { slot, offset, ty };
        let mut invariant = invariant.filter(|_| !self.rejected.contains(&header)).map(str::to_owned);
        if let Some(relation) = &invariant {
            match (self.leaf(&mut entry.memory.clone(), counter), self.leaf(&mut memory.clone(), counter)) {
                (Term::Bits(first, _), Term::Bits(now, _)) => {
                    let (on_entry, holds) = (format!("({relation} {first} {limit})"), format!("({relation} {now} {limit})"));
                    if self.holds(&entry.reach, &on_entry)? {
                        self.assume(&entry.reach, &holds);
                    } else {
                        invariant = None;
                    }
                }
                _ => invariant = None,
            }
        }
        Ok(Some(Guess { counter, limit, up, signed, invariant }))
    }

    /// Whether `condition` is true wherever `reach` is, without saying so.
    fn holds(&self, reach: &str, condition: &str) -> Result<bool, Failure> {
        Ok(self.solve(&format!("(and {reach} (not {condition}))"))?.0 == Verdict::Unsat)
    }

    /// A way round the loop at `header`: its checks hold again, and it is closer to its end than `head` was.
    #[allow(clippy::too_many_arguments)]
    fn again(&mut self, header: BlockId, head: Ends, at_head: &Memory, values: Vec<Term>, reach: &str, memory: &Memory) -> Result<(), Failure> {
        // (the code after the loop still reads the header's values of the arbitrary time round)
        let params = &self.module.block(header).args;
        let held: Vec<Option<Term>> = params.iter().map(|p| self.env.get(p).cloned()).collect();
        for (&param, value) in params.iter().zip(values) {
            self.env.insert(param, value);
        }
        let next = self.loop_checks(header, reach, memory, Checking::Prove("again after each time round"));
        for (&param, value) in params.iter().zip(held) {
            if let Some(value) = value {
                self.env.insert(param, value);
            }
        }
        let next = next?;
        let mut guessed = None;
        if let Some(guess) = &head.guess
            && let (Term::Bits(before, _), Term::Bits(after, _)) = (self.leaf(&mut at_head.clone(), guess.counter), self.leaf(&mut memory.clone(), guess.counter))
        {
            if let Some(relation) = &guess.invariant
                && !self.holds(reach, &format!("({relation} {after} {})", guess.limit))?
            {
                self.failed.insert(header);
            }
            let sign = if guess.signed { 's' } else { 'u' };
            let (way, how) = if guess.up { ("gt", "takes its counter up, towards the condition's limit") } else { ("lt", "brings its counter down, towards the condition's limit") };
            guessed = Some((format!("(bv{sign}{way} {after} {before})"), how));
        }
        if head.bounded {
            return Ok(());
        }
        let progress = head.measure.as_ref().zip(next.measure.as_ref()).and_then(|(before, after)| before.progress(after));
        let Some((holds, how)) = progress.or_else(|| guessed.filter(|_| head.measure.is_none())) else {
            return Err(self.unsupported("a loop that says neither what `decreases` nor what `increases`"));
        };
        self.prove(reach, &holds, &format!("each time round the loop {how}"))
    }

    /// One value for each place the edges hand one to, chosen by the edge that is taken.
    fn join(&mut self, mut edges: Vec<Edge>) -> (String, Vec<Term>, Memory) {
        let Some(mut joined) = edges.pop() else { return ("false".to_owned(), Vec::new(), Memory::new()) };
        for edge in edges {
            let mut values = Vec::with_capacity(joined.values.len());
            for (a, b) in edge.values.into_iter().zip(joined.values) {
                values.push(self.choose(&edge.reach, a, b));
            }
            joined.values = values;
            joined.memory = self.join_memory(&edge.reach, &edge.memory, joined.memory);
            joined.reach = self.define("Bool", format!("(or {} {})", edge.reach, joined.reach));
        }
        (joined.reach, joined.values, joined.memory)
    }

    fn choose(&mut self, when: &str, a: Term, b: Term) -> Term {
        if a == b {
            return a;
        }
        match (a, b) {
            (Term::Bool(a), Term::Bool(b)) => self.bool(format!("(ite {when} {a} {b})")),
            (Term::Bits(a, w), Term::Bits(b, v)) if w == v => self.bits(format!("(ite {when} {a} {b})"), w),
            (Term::Record(a), Term::Record(b)) if a.len() == b.len() => Term::Record(a.into_iter().zip(b).map(|(a, b)| self.choose(when, a, b)).collect()),
            (Term::View { len: a, stride }, Term::View { len: b, stride: other }) if stride == other => {
                let width = self.module.target.pointer_width();
                Term::View { len: self.define(&format!("(_ BitVec {width})"), format!("(ite {when} {a} {b})")), stride }
            }
            (a, b) => {
                self.mixed |= a.is_address() || b.is_address();
                Term::Opaque
            }
        }
    }

    fn op(&mut self, op: OpId, operands: &[Term], reach: &str, memory: &mut Memory) -> Result<(), Failure> {
        let data = self.module.op(op);
        let name = self.op_name(op);
        let results: Vec<ValueId> = data.results.iter().map(|&(r, _)| r).collect();
        let out = match (name, operands) {
            ("arith.constant", _) => {
                self.ends.bounded |= attr(self.module, self.ctx, op, "measureBounded").is_some();
                if attr(self.module, self.ctx, op, "oldsRead").is_some()
                    && let Some(after) = &self.after
                {
                    memory.clone_from(after);
                }
                let owed = attr(self.module, self.ctx, op, "owedBegin").is_some();
                if owed || attr(self.module, self.ctx, op, "owedEnd").is_some() {
                    self.owed = owed;
                }
                let begins = attr(self.module, self.ctx, op, "liftBegin").is_some();
                if begins || attr(self.module, self.ctx, op, "liftEnd").is_some() {
                    if self.depth == 0 {
                        self.lifting = begins;
                        self.unchecked |= attr(self.module, self.ctx, op, "liftUnchecked").is_some();
                    } else {
                        self.callee_lifting = begins;
                    }
                }
                let result = results[0];
                // (the guard of a check the build leaves out: what is inside it is proved, but not known after it)
                let stripped = !self.lifting && !self.callee_lifting && attr(self.module, self.ctx, op, "safetyCheck").is_some();
                let value = attr(self.module, self.ctx, op, "value").filter(|_| !stripped);
                Some(match value.and_then(|v| self.integer(v)) {
                    Some(n) => self.constant(result, n),
                    None => self.arbitrary(result),
                })
            }
            ("arith.cmpi", [Term::Bits(a, _), Term::Bits(b, _)]) => {
                let predicate = self.text(op, "predicate").unwrap_or_default();
                let term = match predicate.as_str() {
                    "eq" => format!("(= {a} {b})"),
                    "ne" => format!("(distinct {a} {b})"),
                    p @ ("slt" | "sle" | "sgt" | "sge" | "ult" | "ule" | "ugt" | "uge") => format!("(bv{p} {a} {b})"),
                    _ => return Err(self.unsupported("a comparison it does not know")),
                };
                for (key, up, bounded) in [("measureDown", false, false), ("measureUp", true, false), ("measureUpTo", true, true)] {
                    if attr(self.module, self.ctx, op, key).is_some()
                        && let Some(Term::Bits(_, width)) = operands.first()
                    {
                        self.ends.measure = Some(Measure { value: a.clone(), width: *width, up, bound: bounded.then(|| b.clone()) });
                    }
                }
                let value = self.bool(term);
                if let Term::Bool(name) = &value {
                    self.compared.insert(name.clone(), (predicate, operands[0].clone(), operands[1].clone()));
                }
                Some(value)
            }
            ("arith.select", [Term::Bool(c), a, b]) => Some(self.choose(c, a.clone(), b.clone())),
            ("arith.minsi" | "arith.minui" | "arith.maxsi" | "arith.maxui", [Term::Bits(a, w), Term::Bits(b, _)]) => {
                let compare = match name {
                    "arith.minsi" => "bvsle",
                    "arith.minui" => "bvule",
                    "arith.maxsi" => "bvsge",
                    _ => "bvuge",
                };
                Some(self.bits(format!("(ite ({compare} {a} {b}) {a} {b})"), *w))
            }
            (_, [Term::Bits(a, w), Term::Bits(b, _)]) if binary(name).is_some() => {
                let (a, b, w) = (a.clone(), b.clone(), *w);
                self.unsafe_claims(op, name, &a, &b, w, reach)?;
                let Some(operator) = binary(name) else { return Err(self.unsupported(name)) };
                Some(self.bits(format!("({operator} {a} {b})"), w))
            }
            ("arith.andi" | "arith.ori" | "arith.xori", [Term::Bool(a), Term::Bool(b)]) => {
                let operator = match name {
                    "arith.andi" => "and",
                    "arith.ori" => "or",
                    _ => "xor",
                };
                Some(self.bool(format!("({operator} {a} {b})")))
            }
            ("arith.extsi" | "arith.extui" | "arith.trunci" | "arith.index_cast" | "arith.index_castui" | "gen.cast", [value]) => {
                let signed = match name {
                    "arith.extsi" | "arith.index_cast" => true,
                    "gen.cast" => attr(self.module, self.ctx, op, "unsigned").is_none(),
                    _ => false,
                };
                Some(self.cast(value.clone(), results[0], signed)?)
            }
            (
                "llvm.intr.sadd.with.overflow" | "llvm.intr.uadd.with.overflow" | "llvm.intr.ssub.with.overflow"
                | "llvm.intr.usub.with.overflow" | "llvm.intr.smul.with.overflow" | "llvm.intr.umul.with.overflow",
                [Term::Bits(a, w), Term::Bits(b, _)],
            ) => {
                let (a, b, w) = (a.clone(), b.clone(), *w);
                let signed = if name.starts_with("llvm.intr.s") { 's' } else { 'u' };
                let kind = if name.contains("add") {
                    "add"
                } else if name.contains("sub") {
                    "sub"
                } else {
                    "mul"
                };
                let value = self.bits(format!("(bv{kind} {a} {b})"), w);
                let overflow = self.bool(format!("(bv{signed}{kind}o {a} {b})"));
                Some(Term::Pair(Box::new(value), Box::new(overflow)))
            }
            ("llvm.extractvalue", [Term::Pair(value, overflow)]) => {
                let at = match attr(self.module, self.ctx, op, "position") {
                    Some(AttrValue::List(at, _) | AttrValue::DenseArray { values: at, .. }) => at.first().and_then(|v| self.integer(v)),
                    _ => None,
                };
                match at {
                    Some(0) => Some((**value).clone()),
                    Some(1) => Some((**overflow).clone()),
                    _ => return Err(self.unsupported("this `llvm.extractvalue`")),
                }
            }
            ("memref.alloca" | "llvm.alloca", _) => {
                let Some(extent) = self.allocated(op, results[0]) else { return Err(self.unsupported("a variable of no known size")) };
                self.extents.insert(results[0], extent);
                // (it holds nothing yet, though the same code may have run before)
                self.forget(results[0], memory);
                Some(Term::Place(results[0], 0))
            }
            ("memref.load" | "llvm.load", [address @ (Term::Place(..) | Term::Within(..) | Term::Data { .. } | Term::Inside(_))]) => {
                Some(self.load(address, results[0], reach, memory)?)
            }
            ("memref.load", [view @ Term::View { .. }, index]) => {
                self.element(view, index, reach)?;
                Some(self.arbitrary(results[0]))
            }
            ("memref.store" | "llvm.store", [value, address @ (Term::Place(..) | Term::Within(..) | Term::Data { .. } | Term::Inside(_))]) => {
                let ty = self.module.value(data.operands[0].value).ty;
                self.store(value, ty, address, reach, memory)?;
                None
            }
            ("memref.store", [value, view @ Term::View { .. }, index]) => {
                if value.is_address() {
                    return Err(self.unsupported("a reference kept in a slice"));
                }
                self.element(view, index, reach)?;
                None
            }
            ("llvm.getelementptr", [_, ..]) => Some(self.gep(op, operands, reach)?),
            // (a slice has one dimension)
            ("memref.dim", [Term::View { len, .. }, _]) => Some(Term::Bits(len.clone(), self.module.target.pointer_width())),
            ("memref.as_ptr", [Term::View { len, stride }]) => {
                let (len, stride) = (len.clone(), *stride);
                Some(Term::Data { len, at: format!("(_ bv0 {})", self.module.target.pointer_width()), stride })
            }
            ("memref.from_ptr", [address, count]) => Some(self.view(address, count, results[0], reach)?),
            ("struct.make" | "array.make", _) => {
                if operands.iter().any(Term::is_address) {
                    return Err(self.unsupported("a reference kept in a struct"));
                }
                Some(Term::Record(operands.to_vec()))
            }
            ("struct.extract" | "array.extract", [Term::Record(items)]) => {
                let at = self.position(op, self.module.value(data.operands[0].value).ty);
                match at.and_then(|at| items.get(at)) {
                    Some(item) => Some(item.clone()),
                    None => return Err(self.unsupported("a field it does not follow")),
                }
            }
            ("struct.insert" | "array.insert", [value, Term::Record(items)]) => {
                if value.is_address() {
                    return Err(self.unsupported("a reference kept in a struct"));
                }
                let mut items = items.clone();
                let at = self.position(op, self.module.value(results[0]).ty);
                let Some(item) = at.and_then(|at| items.get_mut(at)) else { return Err(self.unsupported("a field it does not follow")) };
                *item = value.clone();
                Some(Term::Record(items))
            }
            ("struct.unpack", [Term::Record(items)]) => {
                for (&result, item) in results.iter().zip(items.clone()) {
                    self.env.insert(result, item);
                }
                return Ok(());
            }
            ("cf.assert", [Term::Bool(c), ..]) => {
                let c = c.clone();
                // an overflow check inside a leading assert's condition is still this function's to prove
                let own = attr(self.module, self.ctx, op, "debugCheck").is_none();
                if own && self.lifting {
                    self.require(reach, &c)?;
                } else if own && self.callee_lifting {
                    self.prove(reach, &c, "the callee's leading `assert`, which counts as its `pre`")?;
                } else {
                    let what = self.check_name(op);
                    match own {
                        true => self.prove_assert(op, reach, &c, &what)?,
                        false => self.prove(reach, &c, &what)?,
                    }
                }
                None
            }
            ("llvm.intr.assume", [Term::Bool(c)]) => {
                let c = c.clone();
                self.prove(reach, &c, "what is assumed here")?;
                None
            }
            ("contract.ensures", [Term::Bool(c), ..]) => {
                let c = c.clone();
                if self.assuming {
                    self.assume(reach, &c);
                } else {
                    self.prove(reach, &c, "the `post`")?;
                }
                None
            }
            ("contract.requires", [Term::Bool(c), ..]) if self.checking.is_some() => {
                let c = c.clone();
                match self.checking {
                    Some(Checking::Prove(when)) => self.prove(reach, &c, &format!("the loop's `invariant` holds {when}"))?,
                    _ => self.assume(reach, &c),
                }
                None
            }
            // what a followed callee asks of its caller is this function's to prove
            ("contract.requires", [Term::Bool(c), ..]) if self.depth > 0 || self.owed => {
                let c = c.clone();
                self.prove(reach, &c, "the callee's `pre`")?;
                None
            }
            ("contract.requires", [Term::Bool(c), ..]) => {
                let c = c.clone();
                self.require(reach, &c)?;
                None
            }
            // what follows a call that never returns
            ("llvm.unreachable", _) if attr(self.module, self.ctx, op, AFTER_NEVER).is_some() => None,
            // what a message is put together from
            ("llvm.mlir.addressof" | "llvm.inttoptr", _) => None,
            // an `assert` can be left out of a build, so it is never a way for a path to end: one whose message is put together on the way out: as for `cf.assert`, it is not to be reached
            ("cf.panic", _) if attr(self.module, self.ctx, op, ASSERT_SINK).is_some() => {
                if self.lifting {
                    self.require(reach, "false")?;
                } else {
                    self.prove_assert(op, reach, "false", "this assertion")?;
                }
                None
            }
            // the program ends here: nothing after it has anything to prove
            ("cf.panic", _) => None,
            ("llvm.unreachable", _) if self.lifting => {
                self.require(reach, "false")?;
                None
            }
            ("llvm.unreachable", _) => {
                self.prove(reach, "false", "that this is never reached")?;
                None
            }
            // (run by the loop, in its own time)
            ("scf.execute_region", _) if is_loop_checks(self.module, self.ctx, op) => return Ok(()),
            ("scf.execute_region", _) => {
                let region = data.regions[0];
                let exits = self.region(region, Vec::new(), reach.to_owned(), memory.clone(), false)?;
                self.leave(exits, &results, memory);
                return Ok(());
            }
            ("func.call", _) => {
                let callee = match attr(self.module, self.ctx, op, "callee") {
                    Some(AttrValue::SymbolRef(path, _)) => self.symbols.resolve_from(self.module, op, path),
                    _ => None,
                };
                // the operators and conversions of the library, and `@inline` functions, are followed; anything else is known
                // by its contract alone
                let followed = callee.filter(|&f| {
                    ["alwaysinline", "inlinehint"].iter().any(|k| attr(self.module, self.ctx, f, k).is_some()) && self.depth < CALL_DEPTH
                });
                // `unreachable()` panics only with safety checks on, so it is a claim to prove whatever the build does
                if callee.is_some_and(|f| attr(self.module, self.ctx, f, CLAIMS_UNREACHABLE).is_some()) {
                    if self.lifting {
                        self.require(reach, "false")?;
                    } else {
                        self.prove(reach, "false", "that this is never reached")?;
                    }
                    return Ok(());
                }
                let Some(&region) = followed.and_then(|f| self.module.op(f).regions.first()) else {
                    let Some(callee) = callee else { return Err(self.unsupported("a call to what is not a function")) };
                    return self.call(callee, operands, &results, reach, memory);
                };
                let outermost = self.depth == 0;
                if outermost {
                    self.site = Some(op);
                }
                self.depth += 1;
                let exits = self.region(region, operands.to_vec(), reach.to_owned(), memory.clone(), false)?;
                self.depth -= 1;
                if outermost {
                    self.site = None;
                }
                self.leave(exits, &results, memory);
                return Ok(());
            }
            _ => return Err(self.unsupported(&format!("`{name}`"))),
        };
        if let (Some(out), Some(&result)) = (out, results.first()) {
            self.env.insert(result, out);
        }
        Ok(())
    }

    /// A call of a function known by its contract: its `pre` is proved, what it gives back and what it was lent to write are
    /// anything, and its `post` holds.
    fn call(&mut self, callee: OpId, operands: &[Term], results: &[ValueId], reach: &str, memory: &mut Memory) -> Result<(), Failure> {
        // what the callee is lent to write: all but what it only borrows
        let lent: Vec<ValueId> = operands.iter().enumerate().filter_map(|(index, t)| match t {
            Term::Place(slot, _) | Term::Within(slot, _) => (exclusive(self.module, self.ctx, callee, index) || self.behind(callee, index).is_none()).then_some(*slot),
            _ => None,
        }).collect();
        // (a reference given back might be to what was lent, and be written through unseen)
        if operands.iter().any(|t| matches!(t, Term::Place(..) | Term::Within(..))) && results.iter().any(|&r| !self.holds_no_reference(self.module.value(r).ty)) {
            return Err(self.unsupported("a call that is lent a variable and gives back a reference or a slice"));
        }
        let recursive = self.calls_back(callee);
        self.trusted.push(callee);
        let has = |key: &str| attr(self.module, self.ctx, callee, key).is_some();
        // (a `pre` that could not be set apart can't be proved, so the call can't be)
        let in_loops = loop_check_ops(self.module, self.ctx, callee);
        if !has("contract_pre") && ops_under(self.module, callee).into_iter().any(|op| self.op_name(op) == "contract.requires" && !in_loops.contains(&op)) {
            return Err(self.unsupported("a call to a function whose `pre` can't be read at the call"));
        }
        self.contract(callee, "contract_pre", operands.to_vec(), reach, memory)?;
        for (index, range) in self.declared(callee, "declared_pre", operands) {
            self.prove(reach, &range, &format!("the declared `pre` of parameter {}", index + 1))?;
        }
        // each call round a cycle brings the measure down, so the cycle ends
        if recursive {
            // (every function of the cycle has to be proved, or one of its calls goes unchecked)
            let next = match self.proved_here.contains(&callee) {
                true => self.measured(callee, operands.to_vec(), reach, memory)?,
                false => None,
            };
            let progress = self.measure.as_ref().zip(next.as_ref()).and_then(|(entry, next)| entry.progress(next));
            let (Some((holds, how)), false) = (progress, self.assuming) else {
                return Err(self.unsupported("recursion where not every function of it is proved and says what `decreases`, or what `increases`, alike"));
            };
            self.prove(reach, &holds, &format!("the recursive call {how}"))?;
        }
        let before = memory.clone();
        for slot in lent {
            self.forget(slot, memory);
        }
        let mut inputs = operands.to_vec();
        for &result in results {
            let value = self.arbitrary(result);
            self.env.insert(result, value.clone());
            inputs.push(value);
        }
        for (_, range) in self.declared(callee, "declared_post", &inputs[operands.len()..]) {
            self.assume(reach, &range);
        }
        let outer = std::mem::replace(&mut self.assuming, true);
        let after = self.after.replace(memory.clone());
        // (a `post` that can't be read tells the caller nothing)
        let _ = self.contract(callee, "contract_post", inputs, reach, &before);
        self.after = after;
        self.assuming = outer;
        Ok(())
    }

    /// What `function` says `decreases` or `increases`, of `inputs`; `None` if it says nothing.
    fn measured(&mut self, function: OpId, inputs: Vec<Term>, reach: &str, memory: &Memory) -> Result<Option<Measure>, Failure> {
        let Some(AttrValue::SymbolRef(path, _)) = attr(self.module, self.ctx, function, "contract_measure") else { return Ok(None) };
        let region = self.symbols.resolve_from(self.module, function, path).and_then(|f| self.module.op(f).regions.first().copied());
        let Some(region) = region else { return Err(self.unsupported("a `decreases` that can't be read")) };
        // (it is never run, so what it computes needs no checks: any function into unsigned integers will do)
        let outer = std::mem::replace(&mut self.assuming, true);
        self.depth += 1;
        let exits = self.region(region, inputs, reach.to_owned(), memory.clone(), false);
        self.depth -= 1;
        self.assuming = outer;
        let exits = exits?;
        if exits.is_empty() {
            return Ok(None);
        }
        let (_, values, _) = self.join(exits);
        let mut values = values.into_iter();
        let Some(Term::Bits(value, width)) = values.next() else { return Ok(None) };
        let bound = match values.next() {
            Some(Term::Bits(bound, _)) => Some(bound),
            _ => None,
        };
        let up = self.symbols.resolve_from(self.module, function, path).is_some_and(|f| attr(self.module, self.ctx, f, "increases").is_some());
        Ok(Some(Measure { value, width, up, bound }))
    }

    /// The ranges a declaration with no body writes its clauses as (`lo..hi:index`), said of `values`.
    fn declared(&self, callee: OpId, key: &str, values: &[Term]) -> Vec<(usize, String)> {
        let written = self.text(callee, key).unwrap_or_default();
        written
            .split(',')
            .filter_map(|fact| {
                let (range, index) = fact.split_once(':')?;
                let (lo, hi) = range.split_once("..")?;
                let (lo, hi, index): (i128, i128, usize) = (lo.parse().ok()?, hi.parse().ok()?, index.parse().ok()?);
                let Term::Bits(value, width) = values.get(index)? else { return None };
                let low = |n: i128| if *width >= 128 { n as u128 } else { (n as u128) & ((1u128 << width) - 1) };
                // (one comparison for signed, unsigned and wrapped ranges alike)
                let (from, span) = (low(lo), low(hi.wrapping_sub(lo)));
                Some((index, format!("(bvule (bvsub {value} (_ bv{from} {width})) (_ bv{span} {width}))")))
            })
            .collect()
    }

    /// Runs the function `callee` names as its `key`, if it has one.
    fn contract(&mut self, callee: OpId, key: &str, inputs: Vec<Term>, reach: &str, memory: &Memory) -> Result<(), Failure> {
        let Some(AttrValue::SymbolRef(path, _)) = attr(self.module, self.ctx, callee, key) else { return Ok(()) };
        let region = self.symbols.resolve_from(self.module, callee, path).and_then(|f| self.module.op(f).regions.first().copied());
        let Some(region) = region else { return Err(self.unsupported("a contract that can't be read")) };
        if self.depth >= CALL_DEPTH {
            return Err(self.unsupported("contracts that call this deep"));
        }
        self.depth += 1;
        let ran = self.region(region, inputs, reach.to_owned(), memory.clone(), false);
        self.depth -= 1;
        ran.map(|_| ())
    }

    /// Whether `callee` calls the function being proved, itself or through others.
    fn calls_back(&mut self, callee: OpId) -> bool {
        if let Some(&known) = self.calls_back.get(&callee) {
            return known;
        }
        let mut seen = AHashSet::new();
        let mut rest = vec![callee];
        let mut back = false;
        while let Some(function) = rest.pop() {
            if function == self.proving {
                back = true;
                break;
            }
            if !seen.insert(function) {
                continue;
            }
            for op in ops_under(self.module, function) {
                if self.op_name(op) == "func.call"
                    && let Some(AttrValue::SymbolRef(path, _)) = attr(self.module, self.ctx, op, "callee")
                    && let Some(next) = self.symbols.resolve_from(self.module, op, path)
                {
                    rest.push(next);
                }
            }
        }
        self.calls_back.insert(callee, back);
        back
    }

    /// Takes what a region or a callee gave back as the results of `op`.
    fn leave(&mut self, exits: Vec<Edge>, results: &[ValueId], memory: &mut Memory) {
        if exits.is_empty() {
            return;
        }
        let (_, values, after) = self.join(exits);
        for (&result, value) in results.iter().zip(values) {
            self.env.insert(result, value);
        }
        *memory = after;
    }

    fn cast(&mut self, value: Term, result: ValueId, signed: bool) -> Result<Term, Failure> {
        let Some(to) = self.width(result) else { return Err(self.unsupported("a conversion to or from a type that is not an integer")) };
        let (term, from) = match value {
            Term::Bool(b) => (format!("(ite {b} #b1 #b0)"), 1),
            Term::Bits(t, w) => (t, w),
            _ => return Err(self.unsupported("a conversion to or from a type that is not an integer")),
        };
        if to == 1 {
            return Ok(self.bool(format!("(= ((_ extract 0 0) {term}) #b1)")));
        }
        let term = if to > from {
            let extend = if signed { "sign_extend" } else { "zero_extend" };
            format!("((_ {extend} {}) {term})", to - from)
        } else if to < from {
            format!("((_ extract {} 0) {term})", to - 1)
        } else {
            // (the same value: a number written out stays one)
            return Ok(Term::Bits(term, to));
        };
        Ok(self.bits(term, to))
    }

    /// What has to be true for an arithmetic op to be defined, and to be what its flags claim.
    fn unsafe_claims(&mut self, op: OpId, name: &str, a: &str, b: &str, w: u32, reach: &str) -> Result<(), Failure> {
        let zero = format!("(_ bv0 {w})");
        if matches!(name, "arith.divsi" | "arith.divui" | "arith.remsi" | "arith.remui") {
            self.prove(reach, &format!("(distinct {b} {zero})"), "that the divisor is not zero")?;
        }
        if matches!(name, "arith.divsi" | "arith.remsi") {
            self.prove(reach, &format!("(not (bvsdivo {a} {b}))"), "that the division does not overflow")?;
        }
        if matches!(name, "arith.shli" | "arith.shrsi" | "arith.shrui") {
            self.prove(reach, &format!("(bvult {b} (_ bv{w} {w}))"), "that the shift is shorter than the value")?;
        }
        let flags = self.text(op, "overflowFlags").unwrap_or_default();
        let kind = match name {
            "arith.addi" => "add",
            "arith.subi" => "sub",
            "arith.muli" => "mul",
            _ if flags.is_empty() => return Ok(()),
            _ => return Err(self.unsupported("overflow flags on this op")),
        };
        for (flag, signed) in [("nsw", 's'), ("nuw", 'u')] {
            if flags.contains(flag) {
                self.prove(reach, &format!("(not (bv{signed}{kind}o {a} {b}))"), "that there is no overflow")?;
            }
        }
        if attr(self.module, self.ctx, op, "exact").is_some() || attr(self.module, self.ctx, op, "isExact").is_some() {
            return Err(self.unsupported("an `exact` flag"));
        }
        Ok(())
    }

    fn integer(&self, value: &AttrValue) -> Option<i128> {
        match value {
            AttrValue::Bool(b, _) => Some(i128::from(*b)),
            AttrValue::Int(id, _) => self.module.get_int(*id).and_then(|n| i128::try_from(n).ok()),
            AttrValue::Typed { value, .. } => self.integer(self.ctx.get_attr(*value)?),
            _ => None,
        }
    }

    /// An attribute that is written as a word, a string or a list of them.
    fn text(&self, op: OpId, key: &str) -> Option<String> {
        fn of(module: &Module, value: &AttrValue) -> String {
            match value {
                AttrValue::Str(s, _) => module.get_string(*s).to_owned(),
                AttrValue::Id(s, _) => module.get_ident(*s).to_string(),
                AttrValue::List(items, _) => items.iter().map(|v| of(module, v)).collect::<Vec<_>>().join(""),
                _ => String::new(),
            }
        }
        attr(self.module, self.ctx, op, key).map(|v| of(self.module, v))
    }

    /// The bytes of the variable an `alloca` makes.
    fn allocated(&self, op: OpId, result: ValueId) -> Option<u64> {
        if self.op_name(op) == "memref.alloca" {
            return match self.ctx.get_type(self.module.value(result).ty.base())? {
                Type::Memref { elem, dims, .. } if dims.is_empty() => self.size(*elem),
                _ => None,
            };
        }
        let Some(AttrValue::Type(elem, _)) = attr(self.module, self.ctx, op, "elem_type") else { return None };
        // (the count is how many values of the type)
        let count = self.module.op(op).operands.first().and_then(|u| match self.env.get(&u.value)? {
            Term::Bits(t, _) => t.strip_prefix("(_ bv")?.split(' ').next()?.parse::<u64>().ok(),
            _ => None,
        });
        let count = match count {
            Some(count) => count,
            None => self.written_count(op)?,
        };
        self.size(*elem)?.checked_mul(count)
    }

    /// The count of an `llvm.alloca` as its `arith.constant` writes it.
    fn written_count(&self, op: OpId) -> Option<u64> {
        let value = self.module.op(op).operands.first()?.value;
        let ValueDef::OpResult { op } = self.module.value(value).def else { return None };
        let n = attr(self.module, self.ctx, op, "value").and_then(|v| self.integer(v))?;
        u64::try_from(n).ok()
    }

    /// Whether a value of `ty` is only numbers, all the way down.
    fn holds_no_reference(&self, ty: TypeId) -> bool {
        match self.ctx.get_type(ty.base()) {
            Some(Type::Integer(_) | Type::Index { .. } | Type::Float(_)) => true,
            Some(Type::Struct { fields, .. }) => fields.iter().all(|f| self.holds_no_reference(f.ty)),
            Some(Type::Array { elem, .. }) => self.holds_no_reference(*elem),
            _ => false,
        }
    }

    /// What a failed `cf.assert` checks, from the start of its message.
    /// Takes `condition` as given where `reach` holds: a `pre`, or a leading assert that counts as one.
    fn require(&mut self, reach: &str, condition: &str) -> Result<(), Failure> {
        self.assume(reach, condition);
        // a `pre` that can never hold would prove anything
        if self.solve(reach)?.0 == Verdict::Unsat {
            return Err((self.at, ContradictoryPre::diag()));
        }
        Ok(())
    }

    fn check_name(&self, op: OpId) -> String {
        let message = self.text(op, "msg").unwrap_or_default();
        let head = message.split(['{', ':', '(']).next().unwrap_or_default().trim();
        match head {
            "" | "assertion failed" => "this assertion".to_owned(),
            head => format!("there is no {head}"),
        }
    }
}

fn binary(name: &str) -> Option<&'static str> {
    Some(match name {
        "arith.addi" => "bvadd",
        "arith.subi" => "bvsub",
        "arith.muli" => "bvmul",
        "arith.divsi" => "bvsdiv",
        "arith.divui" => "bvudiv",
        "arith.remsi" => "bvsrem",
        "arith.remui" => "bvurem",
        "arith.andi" => "bvand",
        "arith.ori" => "bvor",
        "arith.xori" => "bvxor",
        "arith.shli" => "bvshl",
        "arith.shrsi" => "bvashr",
        "arith.shrui" => "bvlshr",
        _ => return None,
    })
}
