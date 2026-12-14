use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

fn make_temp_dir(prefix: &str) -> PathBuf {
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let n = COUNTER.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!("dark_{prefix}_{}_{}", std::process::id(), n));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

fn run_dark(src: &str) {
    let dir = make_temp_dir("json");
    let main_dk = dir.join("main.dk");
    std::fs::write(&main_dk, src).expect("write main.dk");

    let dark = env!("CARGO_BIN_EXE_dark");
    let lib_dir = concat!(env!("CARGO_MANIFEST_DIR"), "/../frontend/src/stdlib");

    for flag in ["--no-jit", "--jit-eager"] {
        let out = Command::new(dark)
            .arg(&main_dk)
            .arg("--run")
            .arg("main")
            .arg("--lib-dir")
            .arg(lib_dir)
            .arg(flag)
            .output()
            .expect("spawn dark");
        assert!(
            out.status.success(),
            "{flag} failed (status {:?}):\nstdout:\n{}\nstderr:\n{}",
            out.status.code(),
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr),
        );
    }
}

#[test]
fn json_cross_target_check_passes() {
    let dir = make_temp_dir("json_target");
    let main_dk = dir.join("main.dk");
    std::fs::write(
        &main_dk,
        r#"
json :: use std.json

Point :: struct {
    x: i32,
    y: i32,
}

main :: fn() {
    _ = json.validate("{\"a\":1,\"b\":[true,false,null]}")
    _ = json.Document.parse("{\"k\":\"hello\"}")
    _ = json.parse("[1, 2, 3]")
    p := Point.{ x = 10i32, y = 20i32 }
    _ = json.stringify(p)
}
"#,
    )
    .expect("write main.dk");

    let dark = env!("CARGO_BIN_EXE_dark");
    let lib_dir = concat!(env!("CARGO_MANIFEST_DIR"), "/../frontend/src/stdlib");
    for target in [
        "wasm32-unknown-wasi",
        "x86_64-unknown-linux-gnu",
        "aarch64-unknown-linux-gnu",
        "x86_64-pc-windows-msvc",
        "aarch64-apple-darwin",
    ] {
        let out = Command::new(dark)
            .arg(&main_dk)
            .arg("--check")
            .arg("--target")
            .arg(target)
            .arg("--lib-dir")
            .arg(lib_dir)
            .output()
            .expect("spawn dark --check");
        assert!(
            out.status.success(),
            "--check --target {target} failed:\nstdout:\n{}\nstderr:\n{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr),
        );
    }
}

#[test]
fn json_simd_tape_dom_validate_and_anyview_stringify_work() {
    run_dark(
        r#"
use std.core.assert.assert
use std.string.String
json :: use std.json

User :: struct {
    id: i64,
    name: String,
    active: bool,
    scores: [3]i32,
    tag: str,
}

main :: fn() {
    // 1. SIMD Tape (Document / DocView): long strings, pretty whitespace, nested subtrees, escapes + surrogates
    payload := "   \n\t\r\n   { \"long\": \"abcdefghijklmnopqrstuvwxyz0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ\", \"nested\": { \"skip\": [1, 2, 3, {\"deep\": true}], \"val\": -42 }, \"pi\": 3.14159, \"esc\": \"line1\\nline2\\t\\\"ok\\\"\\u0041\\uD83D\\uDE00\", \"flags\": [true, false, null] }   "
    doc := match json.Document.parse(payload) {
        .ok(d) => d,
        .err(_) => panic("Document.parse failed"),
    }
    root := doc.root()
    assert(root.len() == 5usize)
    assert(root.get("long") is .some(v) && v.asStr() is .some(s) && s == "abcdefghijklmnopqrstuvwxyz0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ")
    assert(root.get("nested") is .some(nv) && nv.get("val") is .some(iv) && iv.asI64() is .some(n) && n == -42i64)
    assert(root.get("pi") is .some(pv) && pv.asF64() is .some(f) && f > 3.14f64 && f < 3.15f64)
    assert(root.get("esc") is .some(ev) && ev.asStr() is .some(es) && es == "line1\nline2\t\"ok\"A😀")
    assert(root.get("flags") is .some(fv) && fv.len() == 3usize)
    assert(root.get("flags") is .some(fv2) && fv2.at(0usize) is .some(b0) && b0.asBool() is .some(t) && t)
    assert(root.get("flags") is .some(fv3) && fv3.at(1usize) is .some(b1) && b1.asBool() is .some(f2) && !f2)
    assert(root.get("flags") is .some(fv4) && fv4.at(2usize) is .some(b2) && b2.isNull())

    // 2. Mutable Value DOM + compact & pretty serialization round-trip
    val := match json.parse("{\"a\":1,\"b\":\"hi\\nthere\",\"c\":[10,20]}") {
        .ok(v) => v,
        .err(_) => panic("json.parse failed"),
    }
    compact := val.toJson()
    assert(compact.view() == "{\"a\":1,\"b\":\"hi\\nthere\",\"c\":[10,20]}")
    pretty := val.toJsonPretty(2usize)
    assert(json.validate(pretty.view()) is .ok(_))

    // 3. RFC 8259 strict validation errors
    assert(json.validate("01") is .err(_))
    assert(json.validate("[1, 2,]") is .err(_))
    assert(json.validate("{\"a\": 1} extra") is .err(_))
    assert(json.validate("\"unterminated") is .err(_))
    assert(json.validate("\"\\uD800\"") is .err(_))
    assert(json.validate("") is .err(_))

    // 4. Zero-boilerplate AnyView reflection serialization (`json.stringify`)
    u := User.{
        id = 42i64,
        name = String.fromStr("Alice \"Dev\""),
        active = true,
        scores = [10i32, 20i32, 30i32],
        tag = "core",
    }
    s := json.stringify(u)
    assert(s.view() == "{\"id\":42,\"name\":\"Alice \\\"Dev\\\"\",\"active\":true,\"scores\":[10,20,30],\"tag\":\"core\"}")
    doc2 := match json.Document.parse(s.view()) {
        .ok(d) => d,
        .err(_) => panic("reparse stringify failed"),
    }
    r2 := doc2.root()
    assert(r2.get("id") is .some(idv) && idv.asI64() is .some(idn) && idn == 42i64)
    assert(r2.get("name") is .some(nmv) && nmv.asStr() is .some(nms) && nms == "Alice \"Dev\"")
    assert(r2.get("scores") is .some(scv) && scv.at(2usize) is .some(s2) && s2.asI64() is .some(v30) && v30 == 30i64)
}
"#,
    );
}
