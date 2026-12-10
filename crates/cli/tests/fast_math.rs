//! `dark FILE.dk --fast-math[=flags]`: what `core.build.info().fastMath` says.

use std::process::Command;

const PROGRAM: &str = r#"use std.core.build.{ info }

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
    // the float operators carry them
    std::fs::write(&file, "twice :: fn(a: f64) -> f64 = a * a - a / a\nmain :: fn() -> i64 = if twice(2.0) > 0.0 { 0 } else { 1 }\n").unwrap();
    for (flags, said) in [(&["--dump-ir"][..], "none"), (&["--dump-ir", "--fast-math=nnan,reassoc"], "reassoc,nnan")] {
        let (ok, out, err) = run(flags);
        for op in ["arith.mulf", "arith.subf", "arith.divf", "arith.cmpf ogt"] {
            let line = out.lines().find(|l| l.contains(op)).unwrap_or("");
            assert!(ok && line.contains(&format!("{{fastmath = \"{said}\"}}")), "{flags:?} {op}: {line}\n{err}");
        }
    }
    let (ok, _, err) = run(&["--fast-math=quick"]);
    assert!(!ok && err.contains("`quick` is not a fast-math flag"), "{err}");
    std::fs::remove_dir_all(&dir).ok();
}
