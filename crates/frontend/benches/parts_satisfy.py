#!/usr/bin/env python3
"""Compile-time cost of the structural `PartialEq` default (`partsSatisfy` and what it drives).

    cargo build --release -p dark-lang-cli
    python3 crates/frontend/benches/parts_satisfy.py [--runs 7] [--sizes 50,200,800]

For each size N it writes a program with N structs and N enums and times `dark <file> --run main` twice: once comparing
every type with `==` (the structural default is chosen, and its parts are asked about, for each), and once with the same
declarations and no comparison. The difference is what structural equality costs; run it before and after a change.
"""
import argparse, pathlib, subprocess, sys, tempfile, time


def program(n: int, compare: bool) -> str:
    out = []
    for i in range(n):
        # a short chain of nested structs: parts are themselves structural, without unbounded depth
        inner = f"    d: S{i - 1},\n" if i % 8 else ""
        out.append(f"E{i} :: enum {{ none{i}, one(i64), two(i64, bool) }}\n")
        out.append(f"S{i} :: struct {{\n    a: i64,\n    b: bool,\n    c: E{i},\n{inner}}}\n")

    def value(i: int) -> str:
        inner = f", d = {value(i - 1)}" if i % 8 else ""
        return f"S{i}.{{ a = {i}, b = true, c = .two({i}, false){inner} }}"

    for i in range(n):
        body = f"    x := {value(i)}\n    y := {value(i)}\n"
        body += "    if !(x == y) { return 1 }\n" if compare else "    if x.a != y.a { return 1 }\n"
        out.append(f"check{i} :: fn() -> i64 {{\n{body}    return 0\n}}\n")
    calls = "".join(f"    if check{i}() != 0 {{ return {i + 1} }}\n" for i in range(n))
    out.append(f"main :: fn() -> i64 {{\n{calls}    return 0\n}}\n")
    return "".join(out)


def best(binary: pathlib.Path, source: pathlib.Path, runs: int) -> float:
    times = []
    for _ in range(runs):
        start = time.perf_counter()
        done = subprocess.run([str(binary), str(source), "--run", "main"], capture_output=True, text=True, timeout=900)
        times.append(time.perf_counter() - start)
        if "Int(0)" not in done.stdout:
            sys.exit(f"{source.name} failed:\n{(done.stdout + done.stderr)[:2000]}")
    return min(times) * 1000


def main() -> None:
    args = argparse.ArgumentParser()
    args.add_argument("--runs", type=int, default=7)
    args.add_argument("--sizes", default="50,200,800")
    args.add_argument("--dark", default="target/release/dark")
    opts = args.parse_args()
    binary = pathlib.Path(opts.dark).resolve()
    print(f"{'types':>6} {'with == (ms)':>14} {'without (ms)':>14} {'difference':>12} {'per type':>10}")
    with tempfile.TemporaryDirectory() as tmp:
        for n in map(int, opts.sizes.split(",")):
            paths = {}
            for name, compare in (("eq", True), ("plain", False)):
                paths[name] = pathlib.Path(tmp) / f"{name}{n}.dk"
                paths[name].write_text(program(n, compare))
            with_eq = best(binary, paths["eq"], opts.runs)
            without = best(binary, paths["plain"], opts.runs)
            diff = with_eq - without
            print(f"{2 * n:>6} {with_eq:>14.1f} {without:>14.1f} {diff:>12.1f} {diff * 1000 / (2 * n):>8.0f}us")


if __name__ == "__main__":
    main()
