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

/// How the values the iterations give are combined: the regions (of `owner`) that say how, and the values to start from.
pub struct Reduction {
    pub owner: OpId,
    pub init: Vec<Value>,
}

impl VmFrame<'_> {
    /// The code of region `index` of `op`, made once.
    fn region_code(&self, op: OpId, index: usize) -> Result<Arc<FuncCode>, String> {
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
        let contribution = |k: i64| -> Result<Vec<Value>, String> {
            match run(&body, args(k))? {
                Value::Struct(values) => Ok(values.to_vec()),
                other => Ok(vec![other]),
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
                let total = (0..count)
                    .into_par_iter()
                    .map(|k| contribution(k).map_err(&fail))
                    .try_reduce_with(|a, b| combine(a, b).map_err(&fail));
                match total {
                    None => Ok(Some(reduction.init.clone())),
                    Some(Ok(values)) => combine(reduction.init.clone(), values)
                        .map(Some)
                        .map_err(&fail),
                    Some(Err(e)) => Err(e),
                }
            }
            None => (0..count)
                .into_par_iter()
                .try_for_each(|k| contribution(k).map(|_| ()).map_err(&fail))
                .map(|()| None),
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
