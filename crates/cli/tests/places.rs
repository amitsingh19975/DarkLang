//! `explain-places` over IR text: what a function takes from its arguments is found through the vtable of a trait of any name
//! (the text holds the offsets as typed numbers), from the word the declaration says.

use std::process::Command;

const PROGRAM: &str = r#"llvm.mlir.global private constant @table(0 : i64) {vtable_trait = "Pool", relocs = [{offset = 24 : i64, symbol = @grab, addend = 0 : i64}]} : i64
func.func private @grab(%self: !llvm.ptr) {
  func.return
}
func.func private @push(%vec: !llvm.ptr, %table: !llvm.ptr) {
  %field = llvm.getelementptr %vec[8] : (!llvm.ptr) -> !llvm.ptr, i8
  %a = llvm.load %field : !llvm.ptr -> !llvm.ptr
  dyn.call %a, %table, "Pool"[3]() {recv = "mut", semantics = "takes_from_self"} : () -> ()
  func.return
}
"#;

#[test]
fn growth_is_inferred_through_a_vtable_read_from_text() {
    let dir = std::env::temp_dir().join(format!("dark-places-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let file = dir.join("main.dil");
    std::fs::write(&file, PROGRAM).unwrap();
    let out = Command::new(env!("CARGO_BIN_EXE_dark")).arg(&file).args(["--pipeline", "explain-places"]).output().unwrap();
    std::fs::remove_dir_all(&dir).ok();
    let said = String::from_utf8_lossy(&out.stdout).into_owned() + &String::from_utf8_lossy(&out.stderr);
    assert!(said.contains("places push inferred=[take(param(0).8.*)]"), "{said}");
}
