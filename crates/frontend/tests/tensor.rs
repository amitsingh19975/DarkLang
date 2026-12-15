//! End-to-end tests for `std.core.tensor` (`Tensor`, `TensorView`, `DYN`),
//! N-D `builtin.memref.make(T, Dims)`, and `[d0, d1, ?]T` type sugar.

use std::sync::Arc;

use dark_lang_diagnostics::consumer::StringConsumer;
use dark_lang_dil::vm::{Value, Vm};
use dark_lang_frontend::ids::EntityId;
use dark_lang_frontend::lower::lower;
use dark_lang_frontend::sched::Outcome;
use dark_lang_frontend::session::Frontend;
use dark_lang_frontend::units::entity::EntityKind;
use dark_lang_frontend::units::{FileStage, UnitId};
use dark_lang_frontend::workspace::Workspace;

fn build_with_std(src: &str) -> (Frontend, Arc<StringConsumer>, EntityId) {
    let consumer = StringConsumer::new();
    let mut fe = Frontend::new(consumer.clone());
    fe.allow_project_code();
    let std_pkg = fe.add_package("std");
    fe.set_workspace(Workspace::std(std_pkg));
    fe.add_dir(
        std_pkg,
        std::path::Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/src/stdlib/std")),
    )
    .expect("the std library");
    let app = fe.add_package("app");
    let file = fe.add_file(app, "main.dk", src);
    assert!(matches!(
        fe.run(&[fe.key(UnitId::File(file), FileStage::Imported)]),
        Outcome::Done
    ));
    let main = (0..fe.session.entities.len())
        .map(|i| EntityId::new(i as i32))
        .find(|&e| {
            let entity = fe.session.entities.get(e);
            entity.file == file
                && matches!(entity.kind, EntityKind::Function(_))
                && entity
                    .name
                    .is_some_and(|n| fe.session.stores.identifiers().get(n) == "main")
        })
        .expect("a main");
    (fe, consumer, main)
}

fn lower_and_run_tensor(src: &str) -> Result<(Value, String), String> {
    let (mut fe, consumer, main) = build_with_std(src);
    let lowered = lower(&mut fe, &[main]);
    let report = consumer.take();
    let lowered = match lowered {
        Ok(p) => p,
        Err(e) => return Err(format!("{e}\n{report}")),
    };
    assert!(report.is_empty(), "unexpected diagnostics:\n{report}");
    let mut ir = String::new();
    dark_lang_dil::parser::ir::dumper::Writer::new(&mut ir)
        .write_module(&lowered.built.ctx, &lowered.built.module)
        .unwrap();
    let main_sym = lowered.roots[0].1.clone();
    let vm = Vm::new();
    vm.set_leak_report(false);
    vm.add_built(&lowered.built).map_err(|e| format!("loads: {e}"))?;
    let val = vm.call(&main_sym, &[]).map_err(|e| format!("vm error: {e}\nIR:\n{ir}"))?;
    Ok((val, ir))
}

#[test]
fn tensor_static_2d_and_type_sugar() {
    let (got, ir) = lower_and_run_tensor(
        "
main :: fn() -> i32 {
    t: [2, 3]i32 = Tensor(i32, [2, 3]).filled(2)
    t[0, 1] = 10
    t[1, 2] = 20

    // Mutable `for inout v in t` via Shaped + Index:
    for inout v in t {
        v = v + 1
    }
    // Elements were [2, 10, 2, 2, 2, 20] -> +1 -> [3, 11, 3, 3, 3, 21] = 44
    total: i32 = 0
    for v in t {
        total = total + v
    }
    // rank = 2, len = 6, dim(0) = 2, dim(1) = 3 => 44 + 2 + 6 + 2 + 3 = 57
    return total + t.rank().to(i32) + t.len().to(i32) + t.dim(0).to(i32) + t.dim(1).to(i32)
}
",
    )
    .expect("tensor_static_2d_and_type_sugar");
    assert_eq!(got, Value::Int(57));
    assert!(ir.contains("memref<2x3xi32>"), "expected N-D memref<2x3xi32> in IR:\n{ir}");
}

#[test]
fn tensor_dynamic_dims_and_question_sugar() {
    let (got, ir) = lower_and_run_tensor(
        "
use std.core.iter.{ Shaped }

sumScaled :: fn(rows: usize) -> i32 {
    // Both `[?, 4]i32` and `Tensor(i32, [DYN, 4])` are identical types;
    // constructors take ONLY the dynamic (`?`) dimensions:
    t: [?, 4]i32 = Tensor(i32, [DYN, 4]).filled(3, rows)
    for c in t.indices() {
        t[...c] = t[...c] + c[0].to(i32) + c[1].to(i32)
    }
    sum: i32 = 0
    for v in t {
        sum = sum + v
    }
    return sum
}

main :: fn() -> i32 {
    // rows = 2, cols = 4:
    // row 0: [3, 4, 5, 6] = 18
    // row 1: [4, 5, 6, 7] = 22 => 40
    a := sumScaled(2)
    // rows = 0 (empty dynamic tensor) => 0
    b := sumScaled(0)
    // 1D dynamic `[?]i32`:
    v: [?]i32 = ([?]i32).zeros(5)
    v[2] = 7
    return a + b + v[2] + v.dim(0).to(i32)
}
",
    )
    .expect("tensor_dynamic_dims_and_question_sugar");
    // 40 + 0 + 7 + 5 = 52
    assert_eq!(got, Value::Int(52));
    assert!(ir.contains("memref<?x4xi32>"), "expected memref<?x4xi32> in IR:\n{ir}");
}

#[test]
fn tensor_view_memref_view_and_to_owned() {
    let (got, ir) = lower_and_run_tensor(
        "
main :: fn() -> i32 {
    raw: [6]i32 = [1, 2, 3, 4, 5, 6]
    v := TensorView(i32, [2, 3]).fromSlice(raw.asSlice())
    v[1, 0] = 40

    // Clone view into an owning Tensor, then borrow a view back via `asView()`:
    owned := Tensor(i32, [2, 3]).fromView(v)
    v2 := owned.asView()
    for inout x in v2 {
        x = x * 2
    }
    // owned is now [2, 4, 6, 80, 10, 12] => sum = 114
    sum: i32 = 0
    for x in owned {
        sum = sum + x
    }
    // raw[3] was mutated to 40 through v, not doubled by v2 (since owned is a copy)
    return sum + raw[3]
}
",
    )
    .expect("tensor_view_memref_view_and_to_owned");
    // 114 + 40 = 154
    assert_eq!(got, Value::Int(154));
    assert!(ir.contains("memref.view"), "expected memref.view in IR:\n{ir}");
}

#[test]
fn tensor_3d_static_and_dynamic_on_gpu() {
    let (got, ir) = lower_and_run_tensor(
        "
gpu :: use std.gpu
use std.core.iter.{ Shaped }

main :: fn() -> i32 {
    // Static 3D tensor `[2, 2, 3]f32`:
    t1: [2, 2, 3]f32 = ([2, 2, 3]f32).filled(1.0)
    gpu.run {
        for inout v in t1 {
            v = v * 2.0 + 1.0
        }
    }
    // 12 * 3.0 = 36

    // Fully dynamic 3D tensor `[?, ?, ?]f32` using `[i, j, k]` array destructuring pattern:
    t2: [?, ?, ?]f32 = ([?, ?, ?]f32).filled(2.0, 3, 1, 5)
    gpu.run {
        for [i, j, k] in t2.indices() {
            t2[i, j, k] = t2[i, j, k] * 3.0
        }
    }
    // 15 * 6.0 = 90

    total: f32 = 0.0
    for v in t1 { total = total + v }
    for v in t2 { total = total + v }
    return total.to(i32)
}
",
    )
    .expect("tensor_3d_static_and_dynamic_on_gpu");
    // 36 + 90 = 126
    assert_eq!(got, Value::Int(126));
    assert!(ir.contains("memref<2x2x3xf32>"), "expected memref<2x2x3xf32> in IR:\n{ir}");
    assert!(ir.contains("memref<?x?x?xf32>"), "expected memref<?x?x?xf32> in IR:\n{ir}");
}
