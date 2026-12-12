//! Things a generic function over a struct's fields needs: handlers that use the error, writing fields through a pointer,
//! and defaults written `.{}`.

use std::process::Command;

fn dark(name: &str, source: &str, mode: &str, args: &[&str]) -> String {
    let dir = std::env::temp_dir().join(format!("dark-{name}-{}-{mode}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let file = dir.join("main.dk");
    std::fs::write(&file, source).unwrap();
    let lib = concat!(env!("CARGO_MANIFEST_DIR"), "/../frontend/src/stdlib");
    let mut command = Command::new(env!("CARGO_BIN_EXE_dark"));
    command.arg(&file).args(["--lib-dir", lib, "--run", "main", mode]);
    for arg in args {
        command.args(["--arg", arg]);
    }
    let out = command.output().unwrap();
    std::fs::remove_dir_all(&dir).ok();
    String::from_utf8_lossy(&out.stdout).into_owned() + &String::from_utf8_lossy(&out.stderr)
}

const PROGRAM: &str = r#"use std.core.ptr.{ Ptr }
use std.allocator.{ Allocator }

E :: enum { a, b(str) }
rep :: fn(e: E) -> i64 = 2
f :: fn($T: type) -> T ! E = .err(.a)

B :: struct { x: ?u8 = .none, y: bool = true }
A :: struct { n: i64 = 3, b: B = .{}, k: i64 = 4 }
a :: A.{ k = 5 }
whole :: fn(c: A = .{}) -> i64 = c.n + c.k

P :: struct { k: i64, z: bool }
through :: fn() -> i64 {
    allocator := context.allocator
    p := allocator.alloc(P) ?? panic("out of memory")
    unsafe {
        Ptr.of(p.*.z).write(true)
        Ptr.of(p.*.k).write(41)
        v := p.read()
        allocator.free(p)
        return if v.z { v.k + 1 } else { 0 }
    }
}

bump :: fn(x: inout i64) { x += 10 }
spliced :: fn($T: type) -> i64 {
    value := P.{ k = 1, z = false }
    #match T.Info.detail {
        .some(info) => {
            #match info.* {
                .record(r) => {
                    #for m in r.members {
                        {
                            F :: m.ty()
                            #if F == i64 {
                                bump(&value.#insert(m.ident()))
                                place := context.allocator.alloc(F) ?? panic("out of memory")
                                unsafe {
                                    place.cast(u8).cast(F).write(value.#insert(m.ident()) + 1)
                                    value.#insert(m.ident()) = place.read()
                                    context.allocator.free(place)
                                }
                            }
                        }
                    }
                }
                _ => {}
            }
        }
        .none => {}
    }
    return value.k
}

main :: fn() -> i64 {
    handled := f(A) ?? { |e| return rep(e) * 0 + rest() }
    return handled.n
}

rest :: fn() -> i64 = a.n * 10 + a.k + (if a.b.y { 1000 } else { 0 }) + whole() * 10000 + through() * 1000000 + spliced(P) * 100000000
"#;

#[test]
fn fields_are_written_and_errors_handled_as_written() {
    for mode in ["--no-jit", "--jit-eager"] {
        let said = dark("reflected", PROGRAM, mode, &[]);
        assert!(said.contains("1242071035"), "{mode}: {said}");
    }
}
