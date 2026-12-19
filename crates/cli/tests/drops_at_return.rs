//! A value whose address was stored somewhere lives to the end of its block, so a `return` in the block drops it as the
//! function is left, not at its last mention before.

use std::process::Command;

const PROGRAM: &str = r#"use std.core.base
use std.core.ops
use std.core.ptr.{ Ptr }
use std.io.{ println }

Noisy :: struct { name: i64 }
extend Noisy {
    @drop
    drop :: fn(move self) { println(f"dropped {self.name}") }
}

// the address is kept by the caller's slot: what `v` holds may still be read through it
plain :: fn(out: Ptr(Ptr(Noisy))) -> i64 {
    v := Noisy.{ name = 1 }
    unsafe { out.* = Ptr.of(v) }
    println(f"plain returns")
    return 10
}

// the value returned is itself a branch
branch :: fn(out: Ptr(Ptr(Noisy)), n: i64) -> i64 {
    v := Noisy.{ name = 2 }
    unsafe { out.* = Ptr.of(v) }
    return if n > 0 {
        println(f"branch returns")
        20
    } else { 30 }
}

main :: fn() -> i32 {
    slot := Ptr(Noisy).dangling()
    a := plain(Ptr.of(slot))
    b := branch(Ptr.of(slot), 1)
    println(f"{a} {b}")
    return 0
}
"#;

#[test]
fn a_value_whose_address_was_kept_is_dropped_as_the_function_is_left() {
    let dir = std::env::temp_dir().join(format!("dark-drops-at-return-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let file = dir.join("main.dk");
    std::fs::write(&file, PROGRAM).unwrap();
    let lib = concat!(env!("CARGO_MANIFEST_DIR"), "/../frontend/src/stdlib");
    let out = Command::new(env!("CARGO_BIN_EXE_dark"))
        .arg(&file)
        .args(["--lib-dir", lib, "--run", "main", "--no-jit"])
        .current_dir(&dir)
        .output()
        .unwrap();
    std::fs::remove_dir_all(&dir).ok();
    let said = String::from_utf8_lossy(&out.stdout).into_owned() + &String::from_utf8_lossy(&out.stderr);
    assert!(said.starts_with("plain returns\ndropped 1\nbranch returns\ndropped 2\n10 20\n"), "{said}");
}
