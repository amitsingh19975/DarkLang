//! What the tracker costs when the addresses differ (a program that allocates and frees many blocks, not one in a loop): a ring of live blocks, each freed
//! after the next `LIVE` are made, with checking on and sites off.
//!
//! ```text
//! cargo run --release -p dark-lang-dil --example track_bench
//! ```
//!
//! What it showed (release, Apple silicon): about 210 ns for a block made and freed, of which about 160 ns is the ordered map of live blocks and the rest the
//! map of freed ones. A page-indexed table and a size-class hash for the freed ones were tried: 182 ns (a long scan when many small blocks share a page) and
//! 277 ns (two hash operations for each insert and remove). Neither is worth what it adds, so the freed blocks stay in an ordered map.

use dark_lang_dil::vm::track::Tracker;
use std::time::Instant;

fn main() {
    const LIVE: usize = 1000;
    const N: usize = 2_000_000;
    let tracker = Tracker::new();
    tracker.set_checking(true);
    tracker.set_sites(false);
    // distinct, increasing addresses, 64 bytes apart: no reuse, so the map of freed blocks fills and then evicts
    let start = Instant::now();
    for i in 0..N {
        let address = 0x1_0000_0000usize + i * 64;
        tracker.track(address, 48);
        if i >= LIVE {
            let old = 0x1_0000_0000usize + (i - LIVE) * 64;
            let _ = tracker.untrack(old);
        }
    }
    let took = start.elapsed();
    println!(
        "{N} blocks tracked and freed: {:?} ({:.0} ns for each)",
        took,
        took.as_nanos() as f64 / N as f64
    );
    // and the checks that follow: reads of freed blocks (a use after free is a lookup in the freed map)
    let start = Instant::now();
    let mut found = 0usize;
    for i in 0..200_000usize {
        let address = 0x1_0000_0000usize + (i * 7 % (N - LIVE)) * 64;
        if tracker.check(address, 8, false).is_err() {
            found += 1;
        }
    }
    let took = start.elapsed();
    println!(
        "200000 reads of freed blocks: {:?} ({:.0} ns each, {found} refused)",
        took,
        took.as_nanos() as f64 / 200_000.0
    );
}
