//! The costs of the integer ops on this machine, as the row `DARK_COSTS` takes.
//!
//! ```text
//! cargo run --release -p dark-lang-dil --example measure_costs
//! DARK_COSTS=1,1,3,2,9 dark ...        # the row it prints, for the e-graph in `simplify`
//! ```
//!
//! Each op is timed as a chain: every result is the operand of the next, so a step takes the latency of the op, not the time its throughput allows. A chain of
//! one op can be folded into a closed form (a sum of `k` thirty million times is a multiplication), so each step first does something that cannot be: it mixes
//! its operand with itself shifted (`x ^ (x >> 7)`, two ops), and the time of that alone is the base. What an op costs is what the chain with it takes over the base,
//! in units of the base's time for one op, rounded: the e-graph needs to know which of two forms is cheaper, not how many picoseconds.

use std::hint::black_box;
use std::time::Instant;

const STEPS: u64 = 40_000_000;

/// The time of one step of `f`, in nanoseconds, the best of three runs.
fn latency(f: impl Fn(u64) -> u64) -> f64 {
    let mut best = f64::MAX;
    for _ in 0..3 {
        let started = Instant::now();
        let mut x = black_box(0x1234_5678_9abc_def1u64);
        for _ in 0..STEPS {
            x = f(x);
        }
        black_box(x);
        best = best.min(started.elapsed().as_secs_f64() * 1e9 / STEPS as f64);
    }
    best
}

/// The operand every step mixes in, a number the compiler does not know.
fn mix(x: u64) -> u64 {
    x ^ (x >> 7)
}

fn main() {
    let (k, amount, divisor) = (black_box(0x9e37_79b9_7f4a_7c15u64 | 1), black_box(13u32), black_box((1u64 << 40) | 12345));
    let base = latency(mix);
    // one op of the base is half of it (a shift and an xor)
    let unit = (base / 2.0).max(0.01);
    let over = |t: f64| ((t - base) / unit).round().max(1.0) as u32;
    let add = latency(|x| mix(x).wrapping_add(k));
    let shift = latency(|x| mix(x).wrapping_shl(amount));
    let mul = latency(|x| mix(x).wrapping_mul(k));
    let min = latency(|x| mix(x).min(k));
    let div = latency(|x| mix(x | 1 << 63) / divisor + 1);
    println!("base {base:.2} ns for two ops; over it: add {:.2}, shift {:.2}, multiply {:.2}, minimum {:.2}, divide {:.2} ns", add - base, shift - base, mul - base, min - base, div - base);
    println!("DARK_COSTS={},{},{},{},{}", over(add), over(shift), over(mul), over(min), over(div));
}
