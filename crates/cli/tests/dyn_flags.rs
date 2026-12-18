//! A `Dyn` handle carries what its concrete type is: the vtable's `flags` word has `Send` (bit 0) and `Sync` (bit 1), so a function that
//! only has the handle (the context fork at a thread boundary) can still ask.

use std::process::Command;

fn dark(source: &str) -> String {
    let dir = std::env::temp_dir().join(format!("dark-dyn-flags-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let file = dir.join("main.dk");
    std::fs::write(&file, source).unwrap();
    let lib = concat!(env!("CARGO_MANIFEST_DIR"), "/../frontend/src/stdlib");
    let out = Command::new(env!("CARGO_BIN_EXE_dark"))
        .arg(&file)
        .args(["--lib-dir", lib, "--run", "main", "--no-jit"])
        .current_dir(&dir)
        .output()
        .unwrap();
    std::fs::remove_dir_all(&dir).ok();
    String::from_utf8_lossy(&out.stdout).into_owned() + &String::from_utf8_lossy(&out.stderr)
}

const THREAD_FLAGS: &str = "
use std.core.base
use std.core.ops
use std.core.index
use std.core.dyn.{ Dyn }
use std.core.ptr.{ Ptr }
use std.io.{ println }

Tr :: trait {
    get :: fn(self) -> i64
}

Plain :: struct { n: i64 }
extend Plain: Tr {
    get :: fn(self) -> i64 = self.n
}

Raw :: struct { p: Ptr(u8) }
extend Raw: Tr {
    get :: fn(self) -> i64 = 1
}

OnlySend :: struct { p: Ptr(u8) }
extend OnlySend: Send {}
extend OnlySend: Tr {
    get :: fn(self) -> i64 = 2
}

show :: fn(d: Dyn(Tr)) {
    println(f\"{d.isSend()} {d.isSync()}\")
}

main :: fn() -> i32 {
    a := Plain.{ n = 1 }
    b := Raw.{ p = Ptr(u8).dangling() }
    c := OnlySend.{ p = Ptr(u8).dangling() }
    show(a.asDyn(Tr))
    show(b.asDyn(Tr))
    show(c.asDyn(Tr))
    return 0
}
";

#[test]
fn a_dyn_handle_carries_whether_its_type_is_send_and_sync() {
    // read through a function that only has the `Dyn`: the vtable is where the type is still known
    let out = dark(THREAD_FLAGS);
    assert!(out.starts_with("true true\nfalse false\ntrue false\n"), "{out}");
}
