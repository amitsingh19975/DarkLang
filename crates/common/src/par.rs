//! Running work on several threads.
//!
//! Everything parallel in the front end goes through [rayon]: one work-stealing pool, parallel
//! iterators that keep item order (`collect` returns results in input order, so output never
//! depends on which thread ran what), and no thread of our own to manage.

use rayon::ThreadPoolBuilder;

/// How many threads the work will use: the pool's, or `threads` if that is not `0`.
pub fn threads(threads: usize) -> usize {
    match threads {
        0 => rayon::current_num_threads(),
        n => n,
    }
}

/// Runs `f` (and the parallel iterators in it) on the global pool, or on a pool of exactly
/// `threads` threads if that is not `0` (tests, benchmarks).
pub fn install<R: Send>(threads: usize, f: impl FnOnce() -> R + Send) -> R {
    match threads {
        0 => f(),
        n => ThreadPoolBuilder::new()
            .num_threads(n)
            .build()
            .expect("thread pool")
            .install(f),
    }
}
