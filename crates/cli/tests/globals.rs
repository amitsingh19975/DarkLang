//! A global passed by reference to a function that also uses it by name: the parameter is `noalias`, so the program is refused.

use std::process::Command;

#[test]
fn a_global_is_not_passed_by_reference_to_its_user() {
    let program = |through: &str| {
        format!(
            "counter: i32 = 0\npoke :: fn() {{ counter = 10 }}\nbump :: fn(x: inout i32, f: fn()) {{\n    x += 1\n    {through}\n}}\nmain :: fn() {{\n    bump(&counter, poke)\n}}\n"
        )
    };
    let dir = std::env::temp_dir().join(format!("dark-globals-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let file = dir.join("main.dk");
    let said = |through: &str| {
        std::fs::write(&file, program(through)).unwrap();
        let out = Command::new(env!("CARGO_BIN_EXE_dark")).arg(&file).args(["--run", "main"]).output().unwrap();
        (out.status.success(), String::from_utf8_lossy(&out.stderr).into_owned())
    };
    for through in ["poke()", "f()"] {
        let (ok, report) = said(through);
        assert!(!ok && report.contains("E378"), "{through}: {report}");
    }
    let (ok, report) = said("");
    std::fs::remove_dir_all(&dir).ok();
    assert!(ok, "{report}");
}

/// Where the callee reaches other bytes of the global than the ones it is handed, the call is accepted, and the VM and native code agree.
#[test]
fn other_bytes_of_the_global_may_be_reached_by_name() {
    const HEAD: &str = "use std.io.{ println }
P :: struct { a: i32, b: i32 }
S :: struct { ps: [3]P, n: i32 }
g: S = .{ ps = [.{ a = 1, b = 2 }, .{ a = 3, b = 4 }, .{ a = 5, b = 6 }], n = 7 }
limits: [2]i32 = [5, 6]
at: usize = 1
poke :: fn() { limits[0] = 9 }
";
    let dir = std::env::temp_dir().join(format!("dark-ranges-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let (file, binary) = (dir.join("main.dk"), dir.join("main"));
    let dark = |body: &str, args: &[&str]| {
        std::fs::write(&file, format!("{HEAD}{body}\n")).unwrap();
        Command::new(env!("CARGO_BIN_EXE_dark")).arg(&file).args(args).output().unwrap()
    };
    let apart = [
        ("take :: fn(x: inout i32) { x += limits[0] }\nmain :: fn() { take(&limits[1]); println(f\"{limits[1]}\") }", "11"),
        ("take :: fn(x: inout i32) { x += 1; poke(); x += 1 }\nmain :: fn() { take(&limits[1]); println(f\"{limits[0]} {limits[1]}\") }", "9 8"),
        (
            "take :: fn(x: inout i32) { x += g.ps[1].a; g.n = 20; x += 1 }\nmain :: fn() { take(&g.ps[2].b); println(f\"{g.ps[2].b} {g.n}\") }",
            "10 20",
        ),
    ];
    for (body, printed) in apart {
        let vm = dark(body, &["--run", "main", "--no-jit"]);
        assert!(String::from_utf8_lossy(&vm.stdout).starts_with(printed), "{body}: {}", String::from_utf8_lossy(&vm.stderr));
        let built = dark(body, &["--release", "-o", binary.to_str().unwrap()]);
        assert!(built.status.success(), "{body}: {}", String::from_utf8_lossy(&built.stderr));
        let native = Command::new(&binary).output().unwrap();
        assert_eq!(String::from_utf8_lossy(&native.stdout).trim(), printed, "{body}");
    }
    let overlapping = [
        "take :: fn(x: inout i32) { x += limits[1] }\nmain :: fn() { take(&limits[1]) }",
        "take :: fn(x: inout i32) { x += 1; g.n = 20 }\nmain :: fn() { take(&g.n) }",
        "take :: fn(x: inout i32) { x += g.ps[2].b }\nmain :: fn() { take(&g.ps[2].b) }",
        // (an index not known while compiling could be any element)
        "take :: fn(x: inout i32) { x += limits[0] }\nmain :: fn() { take(&limits[at]) }",
    ];
    for body in overlapping {
        let out = dark(body, &["--run", "main"]);
        assert!(!out.status.success() && String::from_utf8_lossy(&out.stderr).contains("E378"), "{body}");
    }
    std::fs::remove_dir_all(&dir).ok();
}
