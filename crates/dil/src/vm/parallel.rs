//! Parallel loops (`scf.parallel`, `scf.forall`): the iterations of the body, spread over rayon's threads.
//!
//! The body is a region of the function that holds the loop. It runs as a function of its own whose register file starts as a copy of the loop's
//! (`FuncCode::build_nested` gives its values the slots they have there), so what the body reads from outside is there, and what it defines is its own:
//! iterations share nothing but memory, which the program has to keep from conflicting. The order of the iterations is not defined, and a combiner
//! must be associative and commutative (a float sum can differ from run to run in the last bits).
//!
//! A failing iteration stops the loop: the failure of the first is the loop's, and it comes back to the thread that ran the loop with its backtrace and
//! report, so the rest of the VM sees it as it would see a failure in a call made there.

use std::sync::{Arc, Mutex};

use rayon::prelude::*;

use super::{Value, VmFrame, backtrace, code::FuncCode};
use crate::parser::ir::ids::OpId;

/// The most chunks a reduction is cut into.
const CHUNKS: i64 = 64;

/// `f` for each chunk number below `n`, in parallel (or one after the other), the results in the order of the numbers.
fn for_each_chunk<T: Send>(n: i64, f: impl Fn(i64) -> T + Sync + Send) -> Vec<T> {
    (0..n).into_par_iter().map(f).collect()
}

/// Runs `f` where the iterations of a loop run: on rayon's threads, and under a debugger on a few threads of its own, named `worker-N`, so that a debugger
/// lists them (and stops them all together) instead of running the loop in the thread that stepped into it.
fn on_workers<R: Send>(debugging: bool, f: impl FnOnce() -> R + Send) -> R {
    static POOL: std::sync::OnceLock<Option<rayon::ThreadPool>> = std::sync::OnceLock::new();
    if !debugging {
        return f();
    }
    let pool = POOL.get_or_init(|| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(4)
            .thread_name(|i| format!("worker-{i}"))
            .build()
            .ok()
    });
    match pool {
        Some(pool) => pool.install(f),
        None => f(),
    }
}

/// How the values the iterations give are combined: the regions (of `owner`) that say how, and the values to start from.
pub struct Reduction {
    pub owner: OpId,
    pub init: Vec<Value>,
}

impl VmFrame<'_> {
    /// The code of region `index` of `op`, made once.
    pub(super) fn region_code(&self, op: OpId, index: usize) -> Result<Arc<FuncCode>, String> {
        let key = (self.module as *const _ as usize, op, index);
        if let Some(done) = self.vm.inner.regions.get(&key) {
            return Ok(done.clone());
        }
        let region = *self
            .module
            .op(op)
            .regions
            .get(index)
            .ok_or("a parallel loop with no body")?;
        let code = Arc::new(FuncCode::build_nested(
            self.ctx,
            self.module,
            region,
            self.code,
        )?);
        self.vm.inner.regions.insert(key, code.clone());
        Ok(code)
    }

    /// Runs region `index` of `op` once, on a register file that starts as a copy of this one: what it reads from outside is there, and what it defines
    /// is its own (a `target.if` arm in a kernel: see `gpu`).
    pub fn run_region(&self, op: OpId, index: usize) -> Result<(), String> {
        let code = self.region_code(op, index)?;
        let seed: Vec<Value> = self.regs.to_vec();
        self.vm
            .run_seeded(self.function, self.unit, self.func, code, &[], Some(&seed))
            .map(|_| ())
    }

    /// Runs region 0 of `op` for each index below `count`, with `args(k)` as the arguments of its first block, in parallel. A body that ends in a
    /// `scf.reduce` gives its values (a struct of them): with a `reduction` they are combined and returned, from its `init`.
    pub fn parallel(
        &self,
        op: OpId,
        count: i64,
        args: &(dyn Fn(i64) -> Vec<Value> + Sync),
        reduction: Option<Reduction>,
    ) -> Result<Option<Vec<Value>>, String> {
        let body = self.region_code(op, 0)?;
        let combiners = match &reduction {
            Some(r) => {
                let n = self.module.op(r.owner).regions.len();
                (0..n)
                    .map(|j| self.region_code(r.owner, j))
                    .collect::<Result<Vec<_>, _>>()?
            }
            None => Vec::new(),
        };
        // every iteration starts from the registers as they are now
        let seed: Vec<Value> = self.regs.to_vec();
        let run = |code: &Arc<FuncCode>, args: Vec<Value>| {
            self.vm
                .run_seeded(self.function, self.unit, self.func, code.clone(), &args, Some(&seed))
        };
        let failure: Mutex<Option<(String, Option<backtrace::VmError>)>> = Mutex::new(None);
        let fail = |error: String| {
            let kept = backtrace::take();
            let mut slot = failure.lock().expect("not poisoned");
            if slot.is_none() {
                *slot = Some((error.clone(), kept));
            }
            error
        };
        let count = count.max(0);
        // a debugger sees the iterations on threads of their own (the same chunks, so the values are the same)
        let debugging = self
            .vm
            .inner
            .debugging
            .load(std::sync::atomic::Ordering::Relaxed);
        // once an iteration has failed the others that have not begun do not
        let stopped = std::sync::atomic::AtomicBool::new(false);
        let contribution = |k: i64| -> Result<Vec<Value>, String> {
            if stopped.load(std::sync::atomic::Ordering::Acquire) {
                return Err("the loop was stopped".into());
            }
            match run(&body, args(k)) {
                Ok(Value::Struct(values)) => Ok(values.to_vec()),
                Ok(other) => Ok(vec![other]),
                Err(e) => {
                    // kept before the others stop, so the loop's error is this one and not an iteration that saw the flag
                    let e = fail(e);
                    stopped.store(true, std::sync::atomic::Ordering::Release);
                    Err(e)
                }
            }
        };
        // one combiner region per value: (accumulator, new value) -> accumulator
        let combine = |a: Vec<Value>, b: Vec<Value>| -> Result<Vec<Value>, String> {
            combiners
                .iter()
                .zip(a.into_iter().zip(b))
                .map(|(code, (x, y))| run(code, vec![x, y]))
                .collect()
        };
        let done = match &reduction {
            Some(reduction) => {
                // The iterations are cut into chunks whose bounds depend on the count alone. Each chunk is combined in order, and the chunks are combined in
                // order from the initial value, so the result is the same on any number of threads and on every run (a float sum too).
                let size = (count + CHUNKS - 1) / CHUNKS.min(count.max(1));
                let size = size.max(1);
                let chunks = (count + size - 1) / size;
                let partials = on_workers(debugging, || for_each_chunk(chunks, |c| {
                    let (first, end) = (c * size, ((c + 1) * size).min(count));
                    let mut total = contribution(first).map_err(&fail)?;
                    for k in first + 1..end {
                        let next = contribution(k).map_err(&fail)?;
                        total = combine(total, next).map_err(&fail)?;
                    }
                    Ok::<Vec<Value>, String>(total)
                }));
                let mut total = reduction.init.clone();
                let mut failed = None;
                for partial in partials {
                    match partial {
                        Ok(values) => match combine(total.clone(), values).map_err(&fail) {
                            Ok(next) => total = next,
                            Err(e) => {
                                failed = Some(e);
                                break;
                            }
                        },
                        Err(e) => {
                            failed = Some(e);
                            break;
                        }
                    }
                }
                match failed {
                    Some(e) => Err(e),
                    None => Ok(Some(total)),
                }
            }
            None => on_workers(debugging, || {
                (0..count)
                    .into_par_iter()
                    .try_for_each(|k| contribution(k).map(|_| ()).map_err(&fail))
                    .map(|()| None)
            }),
        };
        match done {
            Ok(values) => Ok(values),
            Err(first) => {
                // the failure that was kept first is the loop's
                match failure.lock().expect("not poisoned").take() {
                    Some((error, kept)) => {
                        if let Some(kept) = kept {
                            backtrace::restore(kept);
                        }
                        Err(error)
                    }
                    None => Err(first),
                }
            }
        }
    }
}
