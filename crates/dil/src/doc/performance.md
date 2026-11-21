# Performance tools

`cargo run --release -p dark-lang-mlir --example perf` runs seven workloads made with the builder (so the lexer and parser are not part of it) and
prints, for each: the cold start (`load`, `first` call), the interpreter and native speed in nanoseconds per unit of work (`vm`, `jit`), the time the
JIT takes to make native code (`compile`, background work included), and a VM that tiers by itself (`tiered`).

```text
perf                          the table
perf --save FILE              and keep it
perf --compare FILE           change since a kept file (negative is faster)
perf --check FILE             --compare, failing when a speed column went back
perf vm NAME                  only the interpreter, for a profiler (`sample <pid> 5 -file out`)
perf osr NAME [N]             what became of each loop header
perf dump NAME                the IR the VM runs for a workload
perf load N                   cold start of a module of N functions
perf compile NAME             native code made again and again, for a profiler
PERF_LEVEL=0..3               the JIT's optimization level
```

`crates/mlir/perf-after.tsv` holds the latest recorded numbers; `crates/mlir/perf-baseline.tsv` holds the pre-bytecode baseline.

For lexer, CST parser, CST-to-IR conversion, and pass throughput against MLIR, run:

```text
cargo run --release -p dark-lang-mlir --example ir_vs_mlir
```

`perf --check FILE [--max PERCENT]` is `--compare` that fails (exit status 1, naming the columns) when the interpreter, compile, native or tiered column of
a workload is more than PERCENT (40 by default) slower than the kept file; run it after a change to the VM or the JIT. Timings vary by about 10% from run
to run, so the default leaves room for that.
