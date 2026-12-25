//! `verify-contracts`: proves that a function marked `verified` cannot fail a check and meets its `post`, given its `pre`
//! (`doc/verification.md`, phase 1: straight-line code and branches).
//!
//! A function is run on symbolic values. Its blocks are taken in an order where each follows what leads to it (a loop has none, and
//! is refused), every block under the condition that control reaches it. A `cf.assert`, a `contract.ensures`, an `llvm.unreachable`
//! or a claim the optimizer would take on trust (`overflowFlags`, `llvm.intr.assume`) is an **obligation**: the solver is asked
//! whether it can be false where it is reached, and is then told it holds. The function's own `contract.requires` is only told; a
//! followed callee's is an obligation. Calls to the library's inlined functions (the operators) and to `@inline` ones are followed
//! into their bodies. Any other call is known by its contract alone ([`Run::call`]). Any op not listed here is refused, so
//! nothing is passed over.
//!
//! The solver is Z3, spoken to in SMT-LIB (`DARK_Z3` names it, else `z3` on the path), with a resource limit, not a time limit, so
//! that an answer does not depend on the machine: the same query gets the same answer, `unknown` included, and all three are
//! remembered. Only `unsat` is a proof. Functions are proved side by side, each thread with a solver process of its own that is
//! reset before every query.
//!
//! The module has to be lowered with every check in it: a check that was left out is not proved.

use std::ffi::{OsStr, OsString};
use std::hash::{DefaultHasher, Hash as _, Hasher as _};
use std::io::{BufRead as _, BufReader, Write as _};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;

use ahash::{AHashMap, AHashSet};
use rayon::iter::{IntoParallelRefIterator as _, ParallelIterator as _};

use dark_lang_diagnostics::errors::diganostic_error::{CannotVerify, ContradictoryPre, SolverFailed, Unproved};
use dark_lang_diagnostics::errors::Diag;

use crate::parser::passes::{inline::inline_call, simplify_cfg::simplify_region, strip_checks::erase_with_inputs};
use crate::parser::{
    analysis::SymbolTableInfo,
    ir::{
        attr::AttrValue,
        context::Context,
        ids::{BlockId, OpId, RegionId, ValueId},
        module::Module,
        types::Type,
        walk::ops_under,
    },
    pass::{Editor, Pass, PassCx, PassFailure, PassLoc, PassResult},
    report as rep,
};

/// Z3's own count of the work a query may take.
const RESOURCE_LIMIT: u64 = 50_000_000;
/// A solver process that answers one query after another.
struct Solver {
    child: Child,
    input: Option<ChildStdin>,
    output: BufReader<ChildStdout>,
}

impl Solver {
    fn start(path: &OsStr) -> Result<Solver, String> {
        let mut child = Command::new(path)
            .args(["-in", "-smt2"])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .map_err(|e| format!("`{}` did not start: {e}", path.to_string_lossy()))?;
        let (input, output) = (child.stdin.take(), child.stdout.take().map(BufReader::new));
        let Some(output) = output else { return Err("its answers can't be read".to_owned()) };
        Ok(Solver { child, input, output })
    }

    /// What it prints for `query`, asked as if it were the first.
    fn ask(&mut self, query: &str) -> Result<String, String> {
        const END: &str = "end-of-answer";
        let input = self.input.as_mut().ok_or("it is closed")?;
        write!(input, "(reset)\n{query}(echo \"{END}\")\n").and_then(|()| input.flush()).map_err(|e| e.to_string())?;
        let mut answer = String::new();
        loop {
            let start = answer.len();
            if self.output.read_line(&mut answer).map_err(|e| e.to_string())? == 0 {
                return Err(format!("it stopped after `{}`", answer.trim()));
            }
            // (some versions quote what they echo)
            if answer[start..].trim().trim_matches('"') == END {
                answer.truncate(start);
                return Ok(answer);
            }
        }
    }
}

impl Drop for Solver {
    fn drop(&mut self) {
        // end of input ends it
        self.input = None;
        let _ = self.child.wait();
    }
}

/// How deep calls are followed.
const CALL_DEPTH: u32 = 32;

#[derive(Clone, Default)]
pub struct VerifyContractsPass {
    /// The symbols of the functions to prove; `None`: the ones with a `verified` attribute.
    pub functions: Option<Vec<String>>,
    /// Where proved queries are remembered ([`proof_cache_dir`]); `None` asks the solver every time.
    pub cache: Option<PathBuf>,
}

/// The folder proofs are shared through by every project: `$DARK_CACHE_DIR/proofs`, else `~/.dark/cache/proofs`.
pub fn proof_cache_dir() -> Option<PathBuf> {
    let set = |name: &str| std::env::var_os(name).filter(|v| !v.is_empty()).map(PathBuf::from);
    let cache = set("DARK_CACHE_DIR").or_else(|| Some(set("HOME").or_else(|| set("USERPROFILE"))?.join(".dark").join("cache")))?;
    Some(cache.join("proofs"))
}

/// Where the answer to one query is kept. The file holds the whole query, with the solver and its version, then the answer,
/// so that only the very same question is ever answered from it; the name is just where to look.
struct Proof {
    file: PathBuf,
    asked: String,
}

impl Proof {
    fn new(dir: &Path, solver: &OsStr, query: &str) -> Option<Proof> {
        static VERSIONS: Mutex<Vec<(OsString, String)>> = Mutex::new(Vec::new());
        let mut versions = VERSIONS.lock().unwrap_or_else(|e| e.into_inner());
        if !versions.iter().any(|(of, _)| of == solver) {
            let out = Command::new(solver).arg("-version").output().ok().filter(|o| o.status.success())?;
            versions.push((solver.to_owned(), String::from_utf8_lossy(&out.stdout).trim().to_owned()));
        }
        let (_, version) = versions.iter().find(|(of, _)| of == solver)?;
        let asked = format!("{}\n{version}\n{query}", solver.to_string_lossy());
        let mut hasher = DefaultHasher::new();
        asked.hash(&mut hasher);
        Some(Proof { file: dir.join(format!("{:016x}", hasher.finish())), asked })
    }

    /// The verdict and the model remembered for this very query.
    fn known(&self) -> Option<(String, String)> {
        let held = std::fs::read_to_string(&self.file).ok()?;
        let (verdict, model) = held.strip_prefix(&self.asked)?.strip_prefix('\0')?.split_once('\n')?;
        Some((verdict.to_owned(), model.to_owned()))
    }

    /// Written aside and renamed, so a build beside this one never reads half a proof. A cache that can't be written
    /// only costs the next build the time.
    fn remember(&self, verdict: &str, model: &str) {
        let Some(dir) = self.file.parent() else { return };
        // (a name of its own: two threads may be asked the very same question)
        static ASIDE: AtomicU64 = AtomicU64::new(0);
        let aside = self.file.with_extension(format!("{}-{}", std::process::id(), ASIDE.fetch_add(1, Ordering::Relaxed)));
        if std::fs::create_dir_all(dir).is_ok() && std::fs::write(&aside, format!("{}\0{verdict}\n{model}", self.asked)).is_ok() {
            let _ = std::fs::rename(&aside, &self.file);
        }
    }
}

impl Pass for VerifyContractsPass {
    fn name(&self) -> &'static str {
        "verify-contracts"
    }

    fn run(&mut self, cx: &mut PassCx<'_>, target: OpId) -> PassResult {
        let symbols = cx.analysis::<SymbolTableInfo>(target)?;
        let (module, ctx) = (cx.module(), cx.ctx());
        if std::env::var_os("DARKPROBE").is_some() {
            let mut out = String::new();
            let _ = crate::parser::ir::dumper::Writer::new(&mut out).write_module(ctx, module);
            std::fs::write("/private/tmp/claude-501/s/194929881697/scratchpad/p/probe.dil", out).unwrap();
        }
        let chosen: Vec<OpId> = ops_under(module, target)
            .into_iter()
            .filter(|&op| module.get_string(module.op(op).name) == "func.func")
            .filter(|&op| match &self.functions {
                Some(names) => names.iter().any(|n| *n == module.get_ident(module.op(op).sym_name)),
                None => attr(module, ctx, op, "verified").is_some(),
            })
            .collect();
        // the functions whose checks are all proved
        let mut proved = Vec::new();
        let mut found = Vec::new();
        // a thread takes a solver that is free, or starts one; they end with the pass
        let solvers = Mutex::new(Vec::new());
        let cache = self.cache.as_deref();
        let outcomes: Vec<(OpId, bool, Vec<Failure>)> = chosen
            .par_iter()
            .map(|&function| {
                let mut run = Run::new(module, ctx, &symbols, &solvers, cache);
                let outcome = run.function(function);
                // the checks stay where they rest on asserts this build leaves out
                let proved = outcome.is_ok() && run.found.is_empty() && !run.unchecked;
                let mut found = run.found;
                found.extend(outcome.err());
                (function, proved, found)
            })
            .collect();
        // (in the order of the functions, however they finished)
        for (function, ok, failures) in outcomes {
            if ok {
                proved.push(function);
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
        let kept: Vec<(OpId, AHashSet<OpId>)> = proved.into_iter().map(|function| (function, kept_checks(module, ctx, function))).collect();
        let ops = ops_under(module, target);
        let marked = ops.iter().any(|&op| is_mark(module, ctx, op));
        let contracts: Vec<OpId> = ops.iter().copied().filter(|&op| attr(module, ctx, op, "contract_of").is_some()).collect();
        let named: Vec<OpId> = ops
            .into_iter()
            .filter(|&op| ["contract_pre", "contract_post"].iter().any(|k| attr(module, ctx, op, k).is_some()))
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
        && ["liftBegin", "liftEnd", "owedBegin", "owedEnd"].iter().any(|k| attr(module, ctx, op, k).is_some())
}

/// The checks of `function` that stay though it was proved: its `pre`, which callers that proved nothing rely on, and its
/// leading asserts, which its own proof took as given.
fn kept_checks(module: &Module, ctx: &Context, function: OpId) -> AHashSet<OpId> {
    let mut kept = AHashSet::new();
    let mut lifting = false;
    for op in ops_under(module, function) {
        if attr(module, ctx, op, "liftBegin").is_some() || attr(module, ctx, op, "liftEnd").is_some() {
            lifting = attr(module, ctx, op, "liftBegin").is_some();
        } else if lifting || module.get_string(module.op(op).name) == "contract.requires" {
            kept.insert(op);
        }
    }
    kept
}

/// The callee of `call`, where the verifier follows it: the library's operators and conversions, and `@inline` functions.
fn followed(module: &Module, ctx: &Context, symbols: &SymbolTableInfo, call: OpId) -> Option<OpId> {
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

fn attr<'a>(module: &'a Module, ctx: &'a Context, op: OpId, key: &str) -> Option<&'a AttrValue> {
    let AttrValue::Dict(entries, _) = ctx.get_attr(module.op(op).attrs)? else { return None };
    let (_, id) = entries.iter().find(|(k, _)| module.get_string(*k) == key)?;
    ctx.get_attr(*id)
}

/// A symbolic value. Terms are SMT-LIB text: a literal or the name of a definition.
#[derive(Clone, PartialEq)]
enum Term {
    Bool(String),
    Bits(String, u32),
    /// What a `llvm.intr.*.with.overflow` gives.
    Pair(Box<Term>, Box<Term>),
    /// The stack slot a `memref.alloca` made.
    Slot(ValueId),
    /// A value of a type nothing here computes with (a float, a string): no operation on it is accepted.
    Opaque,
}

type Failure = (OpId, Diag);

/// A way into a block, or out of a region: the condition it is taken under, the values handed over, and the slots as they are then.
struct Edge {
    reach: String,
    values: Vec<Term>,
    memory: AHashMap<ValueId, Term>,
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
    /// Whether a callee can call it back.
    calls_back: AHashMap<OpId, bool>,
    /// This build leaves those asserts out, so nothing checks what was taken as given.
    unchecked: bool,
    cache: Option<&'a Path>,
    /// The solver processes no thread is using.
    solvers: &'a Mutex<Vec<Solver>>,
    /// Where a failure is reported: the op of the verified function that is being run (a check inside an operator is at its use).
    at: OpId,
}

impl<'a> Run<'a> {
    fn new(module: &'a Module, ctx: &'a Context, symbols: &'a SymbolTableInfo, solvers: &'a Mutex<Vec<Solver>>, cache: Option<&'a Path>) -> Self {
        Run { module, ctx, symbols, script: String::new(), names: 0, env: AHashMap::new(), params: Vec::new(), found: Vec::new(), depth: 0, lifting: false, callee_lifting: false, owed: false, assuming: false, proving: OpId::default(), calls_back: AHashMap::new(), unchecked: false, cache, solvers, at: OpId::default() }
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
        let sort = match self.width(value) {
            Some(1) => "Bool".to_owned(),
            Some(w) => format!("(_ BitVec {w})"),
            None => return Term::Opaque,
        };
        self.names += 1;
        let name = format!("v{}", self.names);
        self.script.push_str(&format!("(declare-const {name} {sort})\n"));
        match self.width(value) {
            Some(1) => Term::Bool(name),
            Some(w) => Term::Bits(name, w),
            None => Term::Opaque,
        }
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
    fn solve(&self, condition: &str) -> Result<(String, String), Failure> {
        let names: Vec<&str> = self
            .params
            .iter()
            .filter_map(|(_, t)| match t {
                Term::Bool(n) | Term::Bits(n, _) => Some(n.as_str()),
                _ => None,
            })
            .collect();
        let mut query = format!("(set-option :rlimit {RESOURCE_LIMIT})\n{}(assert {condition})\n(check-sat)\n", self.script);
        if !names.is_empty() {
            query.push_str(&format!("(get-value ({}))\n", names.join(" ")));
        }
        let solver = std::env::var_os("DARK_Z3").unwrap_or_else(|| "z3".into());
        let proof = self.cache.and_then(|dir| Proof::new(dir, &solver, &query));
        if let Some(answer) = proof.as_ref().and_then(Proof::known) {
            return Ok(answer);
        }
        let failed = |why: String| (self.at, SolverFailed::diag(&why));
        let free = self.solvers.lock().unwrap_or_else(|e| e.into_inner()).pop();
        let mut process = match free {
            Some(process) => process,
            None => Solver::start(&solver).map_err(failed)?,
        };
        let text = process.ask(&query).map_err(failed)?;
        let (verdict, model) = text.split_once('\n').unwrap_or((&text, ""));
        // (an error before the verdict is a script this pass got wrong: never a proof, and that process is not used again)
        match verdict.trim() {
            v @ ("sat" | "unsat" | "unknown") => {
                self.solvers.lock().unwrap_or_else(|e| e.into_inner()).push(process);
                if let Some(proof) = proof {
                    proof.remember(v, model);
                }
                Ok((v.to_owned(), model.to_owned()))
            }
            other => Err(failed(format!("it answered `{other}`"))),
        }
    }

    /// The parameters' values in a model, as `a = 1, b = 2`.
    fn counterexample(&self, model: &str) -> String {
        let flat = model.split_whitespace().collect::<Vec<_>>().join(" ");
        let mut out = Vec::new();
        for (name, term) in &self.params {
            let (term, width) = match term {
                Term::Bool(n) => (n, 1),
                Term::Bits(n, w) => (n, *w),
                _ => continue,
            };
            let Some(rest) = flat.split(&format!("({term} ")).nth(1) else { continue };
            let Some(raw) = rest.split(')').next() else { continue };
            let number = if let Some(hex) = raw.strip_prefix("#x") {
                u128::from_str_radix(hex, 16).ok()
            } else {
                raw.strip_prefix("#b").and_then(|bin| u128::from_str_radix(bin, 2).ok())
            };
            out.push(match number {
                // (the IR does not say whether an integer is signed)
                Some(n) if width < 128 && n >> (width - 1) != 0 => format!("{name} = {} ({n} unsigned)", n as i128 - (1i128 << width)),
                Some(n) => format!("{name} = {n}"),
                None => format!("{name} = {raw}"),
            });
        }
        if out.is_empty() { "there is a path where it is false".to_owned() } else { format!("false when {}", out.join(", ")) }
    }

    /// `holds` has to be true wherever `reach` is; it is taken as true from here on.
    fn prove(&mut self, reach: &str, holds: &str, what: &str) -> Result<(), Failure> {
        // (a check inside a `post` may be one this build leaves out: nothing follows from it)
        if self.assuming {
            return Ok(());
        }
        let (verdict, model) = self.solve(&format!("(and {reach} (not {holds}))"))?;
        match verdict.as_str() {
            "unsat" => {}
            "sat" => {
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
                let model = if near.0 == "sat" { near.1 } else { model };
                let why = self.counterexample(&model);
                self.found.push((self.at, Unproved::diag(what, &why)));
            }
            _ => self.found.push((self.at, Unproved::diag(what, "the solver could not decide it within its limit"))),
        }
        self.assume(reach, holds);
        Ok(())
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
        for &param in &self.module.block(entry).args {
            let term = self.arbitrary(param);
            let name = self.module.get_ident(self.module.value(param).name);
            self.params.push((name.to_string(), term.clone()));
            args.push(term);
        }
        self.region(region, args, "true".to_owned(), AHashMap::new(), true)?;
        Ok(())
    }

    /// The blocks of `region`, each after every block that leads to it.
    fn order(&self, region: RegionId) -> Result<Vec<BlockId>, Failure> {
        let Some(&entry) = self.module.region(region).blocks.first() else { return Ok(Vec::new()) };
        let mut order = Vec::new();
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
            if done.contains(&block) {
                continue;
            }
            if !open.insert(block) {
                return Err(self.unsupported("a loop"));
            }
            stack.push((block, true));
            for op in self.module.block_ops(block) {
                for successor in &self.module.op(op).successors {
                    if open.contains(&successor.block) {
                        return Err(self.unsupported("a loop"));
                    }
                    stack.push((successor.block, false));
                }
            }
        }
        order.reverse();
        Ok(order)
    }

    /// Runs `region` from `reach` with `args`, and returns the ways out of it. `outer`: it is the verified function's own body, so its
    /// ops are where a failure is reported.
    fn region(
        &mut self,
        region: RegionId,
        args: Vec<Term>,
        reach: String,
        memory: AHashMap<ValueId, Term>,
        outer: bool,
    ) -> Result<Vec<Edge>, Failure> {
        let order = self.order(region)?;
        let mut incoming: AHashMap<BlockId, Vec<Edge>> = AHashMap::new();
        if let Some(&entry) = order.first() {
            incoming.insert(entry, vec![Edge { reach, values: args, memory }]);
        }
        let mut exits = Vec::new();
        for block in order {
            let Some(edges) = incoming.remove(&block) else { continue };
            let (reach, values, mut memory) = self.join(edges);
            for (&param, value) in self.module.block(block).args.iter().zip(values) {
                self.env.insert(param, value);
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
                        let conditions = match (self.op_name(op), operands.first()) {
                            ("cf.br", _) => vec![reach.clone()],
                            (_, Some(Term::Bool(c))) => vec![
                                self.define("Bool", format!("(and {reach} {c})")),
                                self.define("Bool", format!("(and {reach} (not {c}))")),
                            ],
                            _ => return Err(self.unsupported("a branch on a value it does not follow")),
                        };
                        for (successor, condition) in data.successors.iter().zip(conditions) {
                            let values = successor.args.iter().map(|u| self.env.get(&u.value).cloned().unwrap_or(Term::Opaque)).collect();
                            incoming.entry(successor.block).or_default().push(Edge { reach: condition, values, memory: memory.clone() });
                        }
                    }
                    "func.return" | "scf.yield" => exits.push(Edge { reach: reach.clone(), values: operands, memory: memory.clone() }),
                    _ => self.op(op, &operands, &reach, &mut memory)?,
                }
            }
        }
        Ok(exits)
    }

    /// One value for each place the edges hand one to, chosen by the edge that is taken.
    fn join(&mut self, mut edges: Vec<Edge>) -> (String, Vec<Term>, AHashMap<ValueId, Term>) {
        let Some(mut joined) = edges.pop() else { return ("false".to_owned(), Vec::new(), AHashMap::new()) };
        for edge in edges {
            let mut values = Vec::with_capacity(joined.values.len());
            for (a, b) in edge.values.into_iter().zip(joined.values) {
                values.push(self.choose(&edge.reach, a, b));
            }
            joined.values = values;
            let mut memory = AHashMap::new();
            for (slot, b) in joined.memory {
                if let Some(a) = edge.memory.get(&slot) {
                    let value = self.choose(&edge.reach, a.clone(), b);
                    memory.insert(slot, value);
                }
            }
            joined.memory = memory;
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
            _ => Term::Opaque,
        }
    }

    fn op(&mut self, op: OpId, operands: &[Term], reach: &str, memory: &mut AHashMap<ValueId, Term>) -> Result<(), Failure> {
        let data = self.module.op(op);
        let name = self.op_name(op);
        let results: Vec<ValueId> = data.results.iter().map(|&(r, _)| r).collect();
        let out = match (name, operands) {
            ("arith.constant", _) => {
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
                let value = attr(self.module, self.ctx, op, "value");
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
                Some(self.bool(term))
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
            ("memref.alloca", _) if operands.is_empty() => Some(Term::Slot(results[0])),
            // (a buffer of the body's, made in a contract function too: nothing can be done with it)
            ("llvm.alloca", _) => Some(Term::Opaque),
            ("memref.load", [Term::Slot(slot)]) => Some(match memory.get(slot) {
                Some(value) => value.clone(),
                None => self.arbitrary(results[0]),
            }),
            ("memref.store", [value, Term::Slot(slot)]) => {
                memory.insert(*slot, value.clone());
                None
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
                    self.prove(reach, &c, &what)?;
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
            ("llvm.unreachable", _) if self.lifting => {
                self.require(reach, "false")?;
                None
            }
            ("llvm.unreachable", _) => {
                self.prove(reach, "false", "that this is never reached")?;
                None
            }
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
                let Some(&region) = followed.and_then(|f| self.module.op(f).regions.first()) else {
                    let Some(callee) = callee else { return Err(self.unsupported("a call to what is not a function")) };
                    return self.call(callee, operands, &results, reach, memory);
                };
                self.depth += 1;
                let exits = self.region(region, operands.to_vec(), reach.to_owned(), memory.clone(), false)?;
                self.depth -= 1;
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

    /// A call of a function known by its contract: its `pre` is proved, what it gives back is anything, and its `post` holds.
    fn call(&mut self, callee: OpId, operands: &[Term], results: &[ValueId], reach: &str, memory: &AHashMap<ValueId, Term>) -> Result<(), Failure> {
        // only values go in and come out, so the callee can write nothing this function reads
        let scalar = operands.iter().all(|t| matches!(t, Term::Bool(_) | Term::Bits(..))) && results.iter().all(|&r| self.width(r).is_some());
        if !scalar {
            return Err(self.unsupported("a call that takes or gives more than integers and `bool`s"));
        }
        // a `post` is only true of a call that returns, which recursion does not promise
        if self.calls_back(callee) {
            return Err(self.unsupported("a recursive call"));
        }
        self.contract(callee, "contract_pre", operands.to_vec(), reach, memory)?;
        let mut inputs = operands.to_vec();
        for &result in results {
            let value = self.arbitrary(result);
            self.env.insert(result, value.clone());
            inputs.push(value);
        }
        let outer = std::mem::replace(&mut self.assuming, true);
        let assumed = self.contract(callee, "contract_post", inputs, reach, memory);
        self.assuming = outer;
        assumed
    }

    /// Runs the function `callee` names as its `key`, if it has one.
    fn contract(&mut self, callee: OpId, key: &str, inputs: Vec<Term>, reach: &str, memory: &AHashMap<ValueId, Term>) -> Result<(), Failure> {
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
    fn leave(&mut self, exits: Vec<Edge>, results: &[ValueId], memory: &mut AHashMap<ValueId, Term>) {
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
            term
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

    /// What a failed `cf.assert` checks, from the start of its message.
    /// Takes `condition` as given where `reach` holds: a `pre`, or a leading assert that counts as one.
    fn require(&mut self, reach: &str, condition: &str) -> Result<(), Failure> {
        self.assume(reach, condition);
        // a `pre` that can never hold would prove anything
        if self.solve(reach)?.0 == "unsat" {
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
