//! `scf` in the VM: the parallel loops, which run their iterations on several threads (`vm::parallel`). The other `scf` ops are lowered to blocks before
//! anything runs, and the ops that end the body of a loop end the run of the region it is.

use std::sync::Arc;

use crate::{
    parser::ir::ids::OpId,
    vm::{Flow, Value, VmFrame, parallel::Reduction},
};

use super::ScfOp;

pub(super) fn exec(frame: &mut VmFrame<'_>, op: OpId) -> Result<Option<Flow>, String> {
    Ok(Some(match frame.op_id() {
        ScfOp::PARALLEL => {
            run_loop(frame, op, true)?;
            Flow::Next
        }
        ScfOp::FORALL => {
            run_loop(frame, op, false)?;
            Flow::Next
        }
        // the end of the body of a loop that runs as a region: what it gives to be combined, as a struct
        ScfOp::REDUCE => {
            let values = frame.operands(op)?;
            Flow::Return(Some(Value::Struct(Arc::new(values))))
        }
        // the end of a combiner: the combined value
        ScfOp::REDUCE_RETURN => Flow::Return(Some(frame.operand(op, 0)?)),
        ScfOp::YIELD | ScfOp::FORALL_IN_PARALLEL => Flow::Return(None),
        _ => return Ok(None),
    }))
}

/// `scf.parallel (%i, %j) = (lbs) to (ubs) step (steps) init (values) { … scf.reduce … }`, or `scf.forall` (`parallel` false): from the bounds, the
/// iterations are numbered `0 .. count₀·count₁·…` and the induction variables worked out from the number, the last dimension changing fastest.
fn run_loop(frame: &mut VmFrame<'_>, op: OpId, parallel: bool) -> Result<(), String> {
    let module = frame.module;
    let body = *module
        .op(op)
        .regions
        .first()
        .ok_or("a parallel loop with no body")?;
    let entry = *module
        .region(body)
        .blocks
        .first()
        .ok_or("a parallel loop with no body")?;
    let n = module.block(entry).args.len();
    let operands = frame.operands(op)?;
    let ints = |from: usize, to: usize| -> Result<Vec<i64>, String> {
        operands[from..to].iter().map(|v| v.int()).collect()
    };
    let (lbs, ubs, steps, inits) = if parallel {
        if operands.len() < 3 * n {
            return Err("a parallel loop with too few bounds".into());
        }
        (
            ints(0, n)?,
            ints(n, 2 * n)?,
            ints(2 * n, 3 * n)?,
            operands[3 * n..].to_vec(),
        )
    } else if operands.len() == n {
        // only the upper bounds: from 0 by 1
        (vec![0; n], ints(0, n)?, vec![1; n], Vec::new())
    } else if operands.len() == 3 * n {
        (ints(0, n)?, ints(n, 2 * n)?, ints(2 * n, 3 * n)?, Vec::new())
    } else {
        return Err("a parallel loop with the wrong number of bounds".into());
    };
    let mut counts = Vec::with_capacity(n);
    for d in 0..n {
        if steps[d] <= 0 {
            return Err("a parallel loop with a step that is not positive".into());
        }
        let span = ubs[d].saturating_sub(lbs[d]);
        counts.push(if span <= 0 {
            0
        } else {
            (span - 1) / steps[d] + 1
        });
    }
    let total = counts
        .iter()
        .try_fold(1i64, |a, &c| a.checked_mul(c))
        .ok_or("a parallel loop with too many iterations")?;
    let ivs = |k: i64| -> Vec<Value> {
        let mut rest = k;
        let mut out = vec![Value::Int(0); n];
        for d in (0..n).rev() {
            let at = rest % counts[d].max(1);
            rest /= counts[d].max(1);
            out[d] = Value::Int(lbs[d] + at * steps[d]);
        }
        out
    };

    // the values the iterations give are combined by the regions of the `scf.reduce` that ends the body
    let reduction = if parallel && !inits.is_empty() {
        let owner = module
            .region(body)
            .blocks
            .iter()
            .map(|&b| module.block_tail(b))
            .find(|&t| t.is_valid() && module.get_string(module.op(t).name) == "scf.reduce")
            .ok_or("a parallel loop that reduces ends in no scf.reduce")?;
        Some(Reduction { owner, init: inits })
    } else {
        None
    };
    let reduces = reduction.is_some();
    let values = frame.parallel(op, total, &ivs, reduction)?;
    if reduces {
        for (j, value) in values.unwrap_or_default().into_iter().enumerate() {
            frame.set(op, j, value)?;
        }
    }
    Ok(())
}
