//! A parameter default that only the compile-time VM can compute (`dt: f32 = 1.0 / 60.0` in `std.ui`) is filled in
//! at a call that leaves it out.
#![cfg(target_os = "macos")]

use std::path::Path;
use std::process::Command;

const SRC: &str = r#"
use std.io.{ println }
use std.ui.{ Theme, UiInspector, button, vstack }

view :: fn() {
    vstack(gap = 4.0) {
        _ = button("Go")
    }
}

main :: fn() {
    insp := UiInspector.new(width = 160u32, height = 100u32, scale = 1.0, theme = Theme.dark())
    insp.renderFrame { view() }
    _ = insp.tick { view() }
    insp.tickFrames(2usize) { view() }
    insp.settle { view() }
    println(f"found={insp.click("Go") { view() }}")
}
"#;

#[test]
fn a_float_arithmetic_default_of_another_module_is_filled_in() {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join("vm_default");
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("main.dk"), SRC).unwrap();
    let run = Command::new(env!("CARGO_BIN_EXE_dark")).args(["main.dk", "--run", "main"]).current_dir(&dir).output().unwrap();
    let (out, err) = (String::from_utf8_lossy(&run.stdout), String::from_utf8_lossy(&run.stderr));
    assert!(run.status.success() && out.contains("found=true"), "{out}\n{err}");
}
