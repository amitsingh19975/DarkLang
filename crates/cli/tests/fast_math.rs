//! `dark FILE.dk --fast-math[=flags]`: what `core.build.info().fastMath` says.

use std::process::Command;

const PROGRAM: &str = r#"use std.core.compiler.{ info }

main :: fn() -> i64 {
    f := info().fastMath
    z: FixedArray(f64, 2) = [0.0, 1.0]
    n: FixedArray(f64, 2) = [-0.0, 1.0]
    bits: i64 = 0
    if f.noNans { bits += 1000 }
    if f.noSignedZeros { bits += 100 }
    if f.contract { bits += 10 }
    // a zero's sign never makes two floats differ, in an array either
    if z == n { bits += 1 }
    return bits
}
"#;

const SNIPPETS: &str = r#"
use std.core.mem.{ blackBox }

follows :: fn(a: f64, b: f64) -> f64 = #ir(%a = a, %b = b) -> f64 {
    %r = arith.addf %a, %b : f64
    %n = math.isnan %r : f64
    scf.yield %r : f64
}
strict :: fn(a: f64, b: f64) -> f64 = #ir.strict(%a = a, %b = b) -> f64 {
    %r = arith.subf %a, %b : f64
    scf.yield %r : f64
}
own :: fn(a: f64, b: f64) -> f64 = #ir(%a = a, %b = b) -> f64 {
    %r = arith.mulf %a, %b {fastmath = "none"} : f64
    scf.yield %r : f64
}
spread :: fn(a: f64, b: f64) -> f64 = #ir(%a = a, %b = b, ..(fastmath = "nsz")) -> f64 {
    %r = arith.divf %a, %b : f64
    scf.yield %r : f64
}

nsw :: fn() -> (overflowFlags: str) = (overflowFlags = "nsw")
ints :: fn(a: i64) -> i64 = #ir.strict(%a = a, ..nsw()) -> i64 {
    %r = arith.addi %a, %a : i64
    scf.yield %r : i64
}

main :: fn() -> i64 {
    zero := blackBox(0.0)
    x := blackBox(#ir.strict(%z = zero) -> f64 {
        %r = arith.divf %z, %z : f64
        scf.yield %r : f64
    })
    s := follows(1.0, 2.0) + strict(3.0, 1.0) + own(2.0, 2.0) + spread(8.0, 2.0)
    clamped := x.to(i32, .clamp)
    return s.to(i64, .clamp) + ints(2) + clamped.to(i64) - 17
}
"#;

#[test]
fn the_build_says_which_fast_math_flags_are_on() {
    let dir = std::env::temp_dir().join(format!("dark-fast-math-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let file = dir.join("flags.dk");
    std::fs::write(&file, PROGRAM).unwrap();
    let lib = concat!(env!("CARGO_MANIFEST_DIR"), "/../frontend/src/stdlib");
    let run = |flags: &[&str]| {
        let out = Command::new(env!("CARGO_BIN_EXE_dark"))
            .arg(&file)
            .args(["--lib-dir", lib, "--run", "main", "--no-jit"])
            .args(flags)
            .current_dir(&dir)
            .output()
            .unwrap();
        (out.status.success(), String::from_utf8_lossy(&out.stdout).trim().to_owned(), String::from_utf8_lossy(&out.stderr).into_owned())
    };
    for (flags, said) in [(&[][..], "1"), (&["--fast-math=nsz"], "101"), (&["--fast-math=nnan,contract"], "1011"), (&["--fast-math"], "1111")] {
        let (ok, out, err) = run(flags);
        assert!(ok && out == said, "{flags:?}: {out}\n{err}");
    }
    // `#ir` ops take them; a strict snippet, an op's own flags and a spread say otherwise
    std::fs::write(&file, SNIPPETS).unwrap();
    for (flags, built) in [(&["--dump-ir"][..], None), (&["--dump-ir", "--fast-math=nnan,reassoc"], Some("reassoc,nnan"))] {
        let (ok, out, err) = run(flags);
        assert!(ok, "{flags:?}: {err}");
        let line = |func: &str, op: &str| {
            let at = out.find(&format!("@{func}(")).or_else(|| out.find(&format!("@\"{func}$"))).unwrap_or(0);
            out[at..].lines().find(|l| l.contains(op)).unwrap_or("").split(" loc(").next().unwrap_or("").to_owned()
        };
        let flagged = |l: String, with: Option<&str>| match with {
            Some(f) => assert!(l.contains(&format!("{{fastmath = \"{f}\"}}")), "{flags:?}: {l}"),
            None => assert!(!l.is_empty() && !l.contains("fastmath"), "{flags:?}: {l}"),
        };
        flagged(line("follows", "arith.addf"), built);
        // what looks for NaN is never told there is none
        flagged(line("follows", "math.isnan"), None);
        flagged(line("strict", "arith.subf"), None);
        flagged(line("own", "arith.mulf"), Some("none"));
        flagged(line("spread", "arith.divf"), Some("nsz"));
        assert!(line("ints", "arith.addi").contains("{overflowFlags = \"nsw\"}"), "{out}");
        // and a NaN still converts to 0 where `.clamp` says so, in a release build too
        let mut args: Vec<&str> = flags[1..].to_vec();
        args.push("--release");
        let (ok, out, err) = run(&args);
        assert!(ok && out == "0", "{args:?}: {out}\n{err}");
    }
    let (ok, _, err) = run(&["--fast-math=quick"]);
    assert!(!ok && err.contains("`quick` is not a fast-math flag"), "{err}");
    std::fs::remove_dir_all(&dir).ok();
}
