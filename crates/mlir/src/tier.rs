//! Tiering: which functions leave the VM for native code, and when.
//!
//! The VM runs everything first. It reports each call ([`Tiering::called`]); a function whose count reaches the policy's threshold is
//! handed to a background thread, which builds the MLIR module for the program once (the IR it compiles from is its own, so the VM's
//! IR is never shared), adds it to the ORC JIT, looks the function up (compiling it) and **patches its entry cell** in the shared
//! [`Runtime`]. Nobody waits: calls already running finish on the old entry, the next call takes the new one. A function marked
//! `force-jit` is requested at start, with no counting.
//!
//! A function that fails to build or compile stays in the VM for good (its failure is kept, see [`Tiering::outcome`]); it is not retried.

use std::collections::{HashMap, HashSet};
use std::sync::mpsc::{Receiver, Sender, channel};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use dark_lang_common::runtime::{FuncId, Runtime, Tier};
use dark_lang_dil::parser::ir::mlir::ir_attr;

use crate::{build, frontend, jit, orc::OrcJit};

/// When a function is worth compiling.
#[derive(Clone, Copy, Debug)]
pub struct Policy {
    /// Calls before a function is handed to the JIT.
    pub threshold: u32,
    /// The optimization level (0 to 3) of the native code.
    pub level: u8,
}

impl Default for Policy {
    fn default() -> Self {
        Policy { threshold: 1000, level: 2 }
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

#[derive(Default)]
struct Shared {
    outcomes: Mutex<HashMap<FuncId, Outcome>>,
    /// Requests sent and not finished.
    pending: Mutex<usize>,
    idle: Condvar,
}

pub struct Tiering {
    runtime: Arc<Runtime>,
    policy: Policy,
    shared: Arc<Shared>,
    requested: Mutex<HashSet<FuncId>>,
    sender: Mutex<Option<Sender<FuncId>>>,
    worker: Mutex<Option<JoinHandle<()>>>,
    functions: Vec<(String, FuncId)>,
}

/// The native side, made when the first request arrives.
struct Native {
    orc: Arc<OrcJit>,
}

impl Tiering {
    /// Starts tiering for the program `source`: every function it defines is declared in `runtime` (so the VM can give it an entry),
    /// and the ones marked `force-jit` are handed to the JIT now.
    pub fn start(runtime: Arc<Runtime>, source: &str, target: Option<&str>, policy: Policy) -> Result<Tiering, String> {
        Tiering::start_with(runtime, None, source, target, policy)
    }

    /// [`Tiering::start`] on a JIT that something else shares: the VM's archive loader ([`crate::orc::ArchiveLoader`]) uses the same one, so
    /// native code can call the functions of a static archive the VM loaded (they are the same symbols in the same JIT), and anything else
    /// added to it (more archives, other modules) is visible to the code compiled here.
    pub fn start_with(runtime: Arc<Runtime>, jit: Option<Arc<OrcJit>>, source: &str, target: Option<&str>, policy: Policy) -> Result<Tiering, String> {
        // the program is compiled here once to learn its functions; the worker compiles its own copy
        let probe = frontend::compile(source, target)?;
        let mut functions = Vec::new();
        let mut forced = Vec::new();
        for op in probe.module.block_ops(probe.module.module_block()) {
            let data = probe.module.op(op);
            let defined = probe.module.get_string(data.name) == "func.func" && data.regions.iter().any(|&r| !probe.module.region(r).blocks.is_empty());
            if !defined {
                continue;
            }
            let name = probe.module.get_ident(data.sym_name).to_owned();
            let id = runtime.declare_function(&name)?;
            if ir_attr(&probe.ctx, &probe.module, op, "force-jit").is_some() {
                forced.push(id);
            }
            functions.push((name, id));
        }
        drop(probe);

        let shared = Arc::new(Shared::default());
        let (sender, receiver) = channel();
        let worker = {
            let (runtime, shared) = (runtime.clone(), shared.clone());
            let (source, target) = (source.to_owned(), target.map(str::to_owned));
            let names: HashMap<FuncId, String> = functions.iter().map(|(n, id)| (*id, n.clone())).collect();
            std::thread::Builder::new()
                .name("dark-jit".into())
                .spawn(move || worker(runtime, shared, receiver, jit, source, target, names, policy.level))
                .map_err(|e| e.to_string())?
        };
        let tiering = Tiering {
            runtime,
            policy,
            shared,
            requested: Mutex::new(HashSet::new()),
            sender: Mutex::new(Some(sender)),
            worker: Mutex::new(Some(worker)),
            functions,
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
        self.functions.iter().find(|(n, _)| n == name).map(|(_, id)| *id)
    }

    /// The VM reports a call of `id`. Returns the entry to run now. The call that reaches the threshold hands the function to the JIT.
    pub fn called(&self, id: FuncId) -> usize {
        if self.runtime.note_call(id) + 1 == self.policy.threshold {
            self.request(id);
        }
        self.runtime.entry(id)
    }

    /// Hands a function to the JIT now (once; asking again does nothing).
    pub fn request(&self, id: FuncId) {
        if !self.requested.lock().expect("not poisoned").insert(id) {
            return;
        }
        let sender = self.sender.lock().expect("not poisoned");
        if let Some(sender) = sender.as_ref() {
            *self.shared.pending.lock().expect("not poisoned") += 1;
            if sender.send(id).is_err() {
                self.finish(id, Outcome::Failed("the JIT thread is gone".into()));
            }
        }
    }

    fn finish(&self, id: FuncId, outcome: Outcome) {
        finish(&self.shared, id, outcome);
    }

    pub fn outcome(&self, id: FuncId) -> Option<Outcome> {
        self.shared.outcomes.lock().expect("not poisoned").get(&id).cloned()
    }

    /// Waits until every request so far is done (a test or a shutdown; the VM never needs to).
    pub fn wait_idle(&self, timeout: Duration) -> bool {
        let deadline = Instant::now() + timeout;
        let mut pending = self.shared.pending.lock().expect("not poisoned");
        while *pending > 0 {
            let Some(left) = deadline.checked_duration_since(Instant::now()) else { return false };
            pending = self.shared.idle.wait_timeout(pending, left).expect("not poisoned").0;
        }
        true
    }
}

fn finish(shared: &Shared, id: FuncId, outcome: Outcome) {
    shared.outcomes.lock().expect("not poisoned").insert(id, outcome);
    let mut pending = shared.pending.lock().expect("not poisoned");
    *pending = pending.saturating_sub(1);
    shared.idle.notify_all();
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

fn worker(runtime: Arc<Runtime>, shared: Arc<Shared>, requests: Receiver<FuncId>, jit: Option<Arc<OrcJit>>, source: String, target: Option<String>, names: HashMap<FuncId, String>, level: u8) {
    // built when the first request arrives; a failure to build fails every request the same way
    let mut native: Option<Result<Native, String>> = None;
    for id in requests {
        let built = native.get_or_insert_with(|| build_native(&runtime, jit.clone(), &source, target.as_deref(), level));
        let outcome = match built {
            Err(why) => Outcome::Failed(why.clone()),
            Ok(native) => match names.get(&id) {
                None => Outcome::Failed("not a function of the program".into()),
                Some(name) => native.orc.lookup(&format!("{name}$boxed")).map(|address| {
                    // patch the entry only if nobody changed it since we looked
                    let seen = runtime.entry(id);
                    if runtime.patch_entry(id, seen, address) { Outcome::Native } else { Outcome::Failed("the entry changed while compiling".into()) }
                }).unwrap_or_else(Outcome::Failed),
            },
        };
        finish(&shared, id, outcome);
    }
}

fn build_native(runtime: &Runtime, jit: Option<Arc<OrcJit>>, source: &str, target: Option<&str>, level: u8) -> Result<Native, String> {
    let compiled = frontend::compile(source, target)?;
    let context = jit::context();
    let mut module = build::build_with(&context, &compiled, Some(runtime))?;
    jit::lower(&context, &mut module)?;
    let orc = match jit {
        Some(shared) => shared,
        None => Arc::new(OrcJit::new()?),
    };
    orc.publish(runtime)?;
    orc.add_module(&module, level)?;
    // `orc` owns the translated code now; the MLIR module and context can go
    Ok(Native { orc })
}

/// Whether a function runs natively now.
pub fn is_native(runtime: &Runtime, id: FuncId) -> bool {
    runtime.tier(id) == Tier::Native
}
