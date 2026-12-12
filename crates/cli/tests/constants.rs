//! A constant struct, tuple or array is a value at run time, as one written where it is used is.

use std::process::Command;

const PROGRAM: &str = r#"Inner :: struct { a: i32, b: i64 }
T :: struct { n: i64, inner: Inner, flag: bool }
extend T { get :: fn(in self) -> i64 = self.n + self.inner.b }
Color :: enum { red, green }
P :: struct { c: Color, name: str }

None :: struct {}
extend None { hi :: fn(in self) -> i64 = 0 }
nothing :: None.{}
t :: T.{ n = 4, inner = Inner.{ a = 1, b = 10 }, flag = true }
pair :: (3, true)
arr :: [5, 6, 7]
p :: P.{ c = .green, name = "x" }

take :: fn(v: in T) -> i64 = v.inner.a.to(i64, .wrap)

main :: fn() -> i64 {
    local := t
    local.n += 1
    s: i64 = 0
    for x in arr { s += x.to(i64, .wrap) }
    q := pair
    i: usize = 1
    r := arr[i]
    named: i64 = if p.name == "x" { 1 } else { 0 }
    return t.get() * 100000 + local.n * 10000 + take(t) * 1000 + q.0.to(i64, .wrap) * 100 + s + r.to(i64, .wrap) * 2 + named + nothing.hi()
}
"#;

#[test]
fn a_constant_of_any_shape_is_a_value_at_run_time() {
    let dir = std::env::temp_dir().join(format!("dark-constants-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let file = dir.join("constants.dk");
    std::fs::write(&file, PROGRAM).unwrap();
    let lib = concat!(env!("CARGO_MANIFEST_DIR"), "/../frontend/src/stdlib");
    for mode in ["--no-jit", "--jit-eager"] {
        let out = Command::new(env!("CARGO_BIN_EXE_dark"))
            .arg(&file)
            .args(["--lib-dir", lib, "--run", "main", mode])
            .output()
            .unwrap();
        let said = String::from_utf8_lossy(&out.stdout).into_owned() + &String::from_utf8_lossy(&out.stderr);
        assert!(said.trim() == "1451331" || said.contains("Int(1451331)"), "{mode}: {said}");
    }
    std::fs::remove_dir_all(&dir).ok();
}
