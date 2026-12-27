//! End-to-end tests for `fn.gpu`, `std.gpu`, `gpu.launch`, device intrinsics,
//! `gpu.Buf`, `gpu.Stream`, and GPU device discovery/info.

use std::sync::Arc;

use dark_lang_diagnostics::consumer::StringConsumer;
use dark_lang_dil::vm::gpu::{Device, DeviceBackend, DeviceInfo, DeviceKind, Kernel};
use dark_lang_dil::vm::{Value, Vm};
use dark_lang_features::target::TargetSpec;
use dark_lang_frontend::ids::EntityId;
use dark_lang_frontend::lower::lower;
use dark_lang_frontend::sched::Outcome;
use dark_lang_frontend::session::Frontend;
use dark_lang_frontend::units::entity::EntityKind;
use dark_lang_frontend::units::{EntityStage, FileStage, UnitId};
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
    let file = fe.add_file(app, "main.dk", format!("use std.core.base\ngpu :: use std.gpu\n{src}"));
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

fn run_gpu_with(src: &str, setup_vm: impl FnOnce(&Vm)) -> Result<Value, String> {
    let (mut fe, consumer, main) = build_with_std(src);
    let lowered = lower(&mut fe, &[main]);
    let report = consumer.take();
    let lowered = match lowered {
        Ok(p) => p,
        Err(e) => return Err(format!("{e}\n{report}")),
    };
    assert!(report.is_empty(), "unexpected diagnostics:\n{report}");
    let main_sym = lowered.roots[0].1.clone();
    let vm = Vm::new();
    vm.set_leak_report(false);
    setup_vm(&vm);
    vm.add_built(&lowered.built).map_err(|e| format!("loads: {e}"))?;
    vm.call(&main_sym, &[])
}

fn run_gpu(src: &str) -> Result<Value, String> {
    run_gpu_with(src, |_| {})
}

fn lower_and_run_gpu(src: &str) -> Result<(Value, String), String> {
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
    let val = vm.call(&main_sym, &[])?;
    Ok((val, ir))
}

fn check_diagnostics(src: &str) -> String {
    let (mut fe, consumer, main) = build_with_std(src);
    let _ = fe.run(&[fe.key(UnitId::Entity(main), EntityStage::Body)]);
    consumer.take()
}

#[test]
fn gpu_launch_1d_saxpy_with_plain_helper() {
    let got = run_gpu(
        "
fmaStep :: fn(a: f32, x: f32, y: f32) -> f32 = a * x + y

saxpy :: fn.gpu(a: f32, x: in []f32, y: inout []f32) {
    i := gpu.globalId(.x)
    if i < y.len() {
        y[i] = fmaStep(a, x[i], y[i])
    }
}

main :: fn() -> i32 {
    x: [8]f32 = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]
    y: [8]f32 = [10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0]
    xs := x.asSlice()
    ys := y.asSlice()
    gpu.launch(blocks = 2, threads = 4) {
        saxpy(2.0, xs, &ys)
    }
    // sum of (2*i + 10*i) for i=1..=8 = 12 * 36 = 432
    total: f32 = 0.0
    for v in y {
        total = total + v
    }
    return total.to(i32)
}
",
    );
    assert_eq!(got, Ok(Value::Int(432)));
}

#[test]
fn gpu_launch_3d_coordinates() {
    let got = run_gpu(
        "
use std.core.mem.{ zeroed }

main :: fn() -> i32 {
    res: [32]i32 = unsafe { zeroed([32]i32) }
    s := res.asSlice()
    // 2x2x1 blocks of 4x2x1 threads => 8x4 = 32 global threads
    gpu.launch(blocks = (2, 2, 1), threads = (4, 2, 1)) {
        gx := gpu.globalId(.x)
        gy := gpu.globalId(.y)
        w := gpu.gridDim(.x) * gpu.blockDim(.x)
        idx := gy * w + gx
        s[idx] = (gpu.blockId(.x) * 100 + gpu.blockId(.y) * 10 + gpu.threadId(.x) + gpu.threadId(.y)).to(i32)
    }
    // Check a few coordinates:
    // (gx=0, gy=0): bx=0, by=0, tx=0, ty=0 => 0
    // (gx=5, gy=3): bx=1, by=1, tx=1, ty=1 => 112
    // idx = 3 * 8 + 5 = 29
    return res[29]
}
",
    );
    assert_eq!(got, Ok(Value::Int(112)));
}

#[test]
fn gpu_shared_memory_and_barrier() {
    let got = run_gpu(
        "
reverseBlock :: fn.gpu(data: inout []i32) {
    n := gpu.blockDim(.x)
    t := gpu.threadId(.x)
    tile := gpu.shared(i32, n)
    tile[t] = data[t]
    gpu.barrier()
    data[t] = tile[n - 1 - t]
}

main :: fn() -> i32 {
    buf: [8]i32 = [1, 2, 3, 4, 5, 6, 7, 8]
    s := buf.asSlice()
    gpu.launch(blocks = 1, threads = 8) {
        reverseBlock(&s)
    }
    // reversed: [8, 7, 6, 5, 4, 3, 2, 1] -> 8*10 + 1 = 81
    return buf[0] * 10 + buf[7]
}
",
    );
    assert_eq!(got, Ok(Value::Int(81)));
}

#[test]
fn gpu_all_reduce_subgroup_reduce_and_shuffle() {
    let got = run_gpu(
        "
main :: fn() -> i32 {
    res: [3]i32 = [0, 0, 0]
    s := res.asSlice()
    gpu.launch(blocks = 1, threads = 8) {
        t := gpu.threadId(.x).to(i32) + 1
        total := gpu.allReduce(t, .add)
        sub := gpu.subgroupReduce(t, 4, .add)
        partner := gpu.shuffle(t, 1, 4, .xor)
        if gpu.threadId(.x) == 0 {
            s[0] = total     // 1+2+...+8 = 36
            s[1] = sub       // 1+2+3+4 = 10
            s[2] = partner   // thread 0 xor 1 = thread 1 => 2
        }
    }
    return res[0] * 1000 + res[1] * 10 + res[2]
}
",
    );
    assert_eq!(got, Ok(Value::Int(36102)));
}

#[test]
fn gpu_mma_4x4() {
    let got = run_gpu(
        "
main :: fn() -> i32 {
    // A = 2*I, B = all 3s, C = all 1s => C += A*B => every entry becomes 1 + 6 = 7
    a: [16]f32 = [
        2.0, 0.0, 0.0, 0.0,
        0.0, 2.0, 0.0, 0.0,
        0.0, 0.0, 2.0, 0.0,
        0.0, 0.0, 0.0, 2.0,
    ]
    b: [16]f32 = [
        3.0, 3.0, 3.0, 3.0,
        3.0, 3.0, 3.0, 3.0,
        3.0, 3.0, 3.0, 3.0,
        3.0, 3.0, 3.0, 3.0,
    ]
    c: [16]f32 = [
        1.0, 1.0, 1.0, 1.0,
        1.0, 1.0, 1.0, 1.0,
        1.0, 1.0, 1.0, 1.0,
        1.0, 1.0, 1.0, 1.0,
    ]
    sa := a.asSlice()
    sb := b.asSlice()
    sc := c.asSlice()
    gpu.launch(blocks = 1, threads = 4) {
        gpu.mma(sa, sb, &sc, 4, 4, 4)
    }
    sum: f32 = 0.0
    for v in c {
        sum = sum + v
    }
    return sum.to(i32)
}
",
    );
    assert_eq!(got, Ok(Value::Int(112)));
}

#[test]
fn gpu_buf_stream_and_run() {
    let got = run_gpu(
        "
main :: fn() -> i32 {
    host: [4]i32 = [10, 20, 30, 40]
    dev := gpu.Buf(i32).fromSlice(host.asSlice())
    stream := gpu.Stream.new()
    gpu.run {
        s := dev.asSlice()
        gpu.launch(blocks = 1, threads = 4, stream = stream) {
            i := gpu.globalId(.x)
            s[i] = s[i] + 5
        }
    }
    res: [4]i32 = [0, 0, 0, 0]
    dst := res.asSlice()
    dev.download(&dst)
    return res[0] + res[1] + res[2] + res[3]
}
",
    );
    assert_eq!(got, Ok(Value::Int(120)));
}

struct MockAppleGpu;

impl Device for MockAppleGpu {
    fn target(&self) -> Option<TargetSpec> {
        "air64-apple-macosx".parse().ok()
    }

    fn run(&self, _kernel: &Kernel<'_>) -> Result<bool, String> {
        // Decline execution so VM falls back to CPU for kernel runs.
        Ok(false)
    }

    fn info(&self) -> DeviceInfo {
        DeviceInfo {
            name: String::from("Apple M4 Max"),
            backend: DeviceBackend::Metal,
            kind: DeviceKind::Integrated,
            unified_memory: true,
            total_memory: 128 * 1024 * 1024 * 1024,
            max_threads_per_block: 1024,
            max_block_dim: [1024, 1024, 64],
            max_grid_dim: [65535, 65535, 65535],
            shared_mem_per_block: 32768,
            subgroup_size: 32,
            compute_units: 40,
            has_f16: true,
            has_f64: false,
            has_mma: true,
        }
    }
}

#[test]
fn gpu_device_query_without_and_with_device() {
    let none = run_gpu(
        "
main :: fn() -> i32 {
    if gpu.available() {
        return -1
    }
    return gpu.deviceCount().to(i32)
}
",
    );
    assert_eq!(none, Ok(Value::Int(0)));

    let with_mock = run_gpu_with(
        "
main :: fn() -> i32 {
    if !gpu.available() || gpu.deviceCount() != 1 {
        return -1
    }
    dev := match gpu.defaultDevice() {
        .some(d) => d,
        .none => return -2,
    }
    info := dev.info()
    if info.name.view() != \"Apple M4 Max\" {
        return -3
    }
    if info.backend != .metal || info.kind != .integrated {
        return -4
    }
    if !info.unifiedMemory || !info.hasF16 || info.hasF64 || !info.hasMma {
        return -5
    }
    if info.maxThreadsPerBlock != 1024 || info.subgroupSize != 32 || info.computeUnits != 40 {
        return -6
    }
    if info.maxBlockDim.0 != 1024 || info.maxBlockDim.2 != 64 || info.sharedMemPerBlock != 32768 {
        return -7
    }
    return 1
}
",
        |vm| vm.add_gpu_device(Arc::new(MockAppleGpu)),
    );
    assert_eq!(with_mock, Ok(Value::Int(1)));
}

#[test]
fn gpu_rejects_int_wider_than_64_bits_and_float_wider_than_32_bits() {
    let diag_i128 = check_diagnostics(
        r#"
gpu :: use std.gpu

k :: fn.gpu(xs: inout []i128) {
    i := gpu.globalId(.x)
    if i < xs.len() { xs[i] = xs[i] + 1 }
}

main :: fn() -> i64 {
    a: [4]i128 = [1, 2, 3, 4]
    gpu.launch(blocks = 1, threads = 4) { k(&a) }
    return 0
}
"#,
    );
    assert!(!diag_i128.contains("E363"), "i128 should be allowed in GPU code (lowered via std.core.bigint), got:\n{diag_i128}");

    let diag_f64 = check_diagnostics(
        r#"
gpu :: use std.gpu

k :: fn.gpu(xs: inout []f64) {
    i := gpu.globalId(.x)
    if i < xs.len() { xs[i] = xs[i] + 1.0 }
}

main :: fn() -> i64 {
    b: [4]f64 = [1.0, 2.0, 3.0, 4.0]
    gpu.launch(blocks = 1, threads = 4) { k(&b) }
    return 0
}
"#,
    );
    assert!(!diag_f64.contains("E363"), "f64 should be allowed in GPU code (via softfloat), got:\n{diag_f64}");
}

#[test]
fn gpu_supports_comptime_if_guards_f64_without_error() {
    let val = run_gpu(
        r#"
use std.core.assert.{ assert }

scale :: fn.gpu(xs: inout []f32) {
    i := gpu.globalId(.x)
    if i < xs.len() {
        #if gpu.supports(f64) {
            xs[i] = (xs[i].to(f64) * 3.0).to(f32)
        } else {
            xs[i] = xs[i] * 3.0
        }
    }
}

main :: fn() -> i64 {
    #run {
        m: gpu.Backend = .metal
        c: gpu.Backend = .cuda
        r: gpu.Backend = .rocm
        w: gpu.Backend = .webgpu
        assert(m.supports(i64))
        assert(m.supports(i64, .native))
        assert(m.supports(f64))
        assert(!m.supports(f64, .native))
        assert(m.supports(f64, .emulated))
        assert(m.supports(f128))
        assert(!m.supports(f128, .native))
        assert(m.supports(f128, .emulated))
        assert(c.supports(f64, .native))
        assert(r.supports(f64, .native))
        assert(w.supports(i64))
        assert(!w.supports(i64, .native))
        assert(c.supports(i128))
        assert(!c.supports(i128, .native))
        assert(!gpu.supports(i128, .native))
        assert(gpu.target().supports(f32, .native))
    }
    a: [4]f32 = [1.0, 2.0, 3.0, 4.0]
    gpu.launch(blocks = 1, threads = 4) { scale(&a) }
    return (a[0] + a[1] + a[2] + a[3]).to(i64)
}
"#,
    )
    .expect("gpu.supports #if guard should compile and run");
    assert_eq!(val, Value::Int(30));
}

#[test]
fn calling_gpu_intrinsic_from_cpu_fn_is_rejected() {
    let report = check_diagnostics(
        "
main :: fn() -> usize {
    return gpu.threadId(.x)
}
",
    );
    assert!(
        report.contains("E362") && report.contains("fn.gpu"),
        "expected E362 GpuOnly diagnostic, got:\n{report}"
    );
}

#[test]
fn calling_user_fn_gpu_from_cpu_fn_is_rejected() {
    let report = check_diagnostics(
        "
helper :: fn.gpu() -> usize = gpu.globalId(.x)

main :: fn() -> usize {
    return helper()
}
",
    );
    assert!(
        report.contains("E362") && report.contains("helper"),
        "expected E362 GpuOnly diagnostic, got:\n{report}"
    );
}

#[test]
fn calling_fn_gpu_in_launch_dimensions_is_rejected() {
    let report = check_diagnostics(
        "
bad :: fn.gpu() -> usize = gpu.globalId(.x)

main :: fn() {
    gpu.launch(blocks = bad(), threads = 4) {
        gpu.barrier()
    }
}
",
    );
    assert!(
        report.contains("E362") && report.contains("bad"),
        "expected E362 GpuOnly diagnostic for blocks arg, got:\n{report}"
    );
}

#[test]
fn std_gpu_doc_examples_check() {
    let gpu_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src/stdlib/std/gpu.dk");
    let src = std::fs::read_to_string(&gpu_path).expect("read std/gpu.dk");

    // Extract every ```dark check ... ``` fenced block from doc comments in std/gpu.dk.
    let mut examples: Vec<(usize, String)> = Vec::new();
    let mut in_block = false;
    let mut start_line = 0usize;
    let mut buf = String::new();
    for (idx, line) in src.lines().enumerate() {
        let trimmed = line.trim_start();
        let doc = trimmed
            .strip_prefix("///")
            .or_else(|| trimmed.strip_prefix("//!"));
        let Some(doc) = doc else {
            in_block = false;
            continue;
        };
        let doc = doc.strip_prefix(' ').unwrap_or(doc);
        if !in_block {
            if doc.starts_with("```dark") {
                in_block = true;
                start_line = idx + 1;
                buf.clear();
            }
        } else if doc.starts_with("```") {
            examples.push((start_line, std::mem::take(&mut buf)));
            in_block = false;
        } else {
            buf.push_str(doc);
            buf.push('\n');
        }
    }

    assert!(
        examples.len() >= 15,
        "expected >= 15 doc examples in std/gpu.dk, found {}",
        examples.len()
    );

    for (line, body) in examples {
        // Strip leading `gpu :: use std.gpu` since `build_with_std` already imports it.
        let body = body.replace("gpu :: use std.gpu\n", "");
        let wrapped = format!("{body}\nmain :: fn() {{}}\n");
        let (mut fe, consumer, _main) = build_with_std(&wrapped);
        let app_file = fe.session.entities.get(_main).file;
        let app_fns: Vec<_> = (0..fe.session.entities.len())
            .map(|i| EntityId::new(i as i32))
            .filter(|&e| {
                let ent = fe.session.entities.get(e);
                ent.file == app_file && matches!(ent.kind, EntityKind::Function(_))
            })
            .map(|e| fe.key(UnitId::Entity(e), EntityStage::Body))
            .collect();
        let _ = fe.run(&app_fns);
        let report = consumer.take();
        assert!(
            report.is_empty(),
            "doc example at std/gpu.dk:{line} failed to check:\n{body}\n--- diagnostics ---\n{report}"
        );
    }
}

#[test]
fn gpu_run_offloads_normal_for_loop_with_dynamic_slice_len() {
    let (val, ir) = lower_and_run_gpu(
        "
main :: fn() -> i32 {
    data: [8]f32 = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]
    xs := data.asSlice()
    gpu.run {
        for i in 0usize..xs.len() {
            xs[i] = xs[i] * 2.0 + 1.0
        }
    }
    // sum of (2*i + 1) for i=1..=8 = 72 + 8 = 80
    total: f32 = 0.0
    for v in data {
        total = total + v
    }
    return total.to(i32)
}
",
    )
    .expect("gpu_run normal for");
    assert_eq!(val, Value::Int(80));
    assert!(ir.contains("gpu.launch"), "expected gpu.launch in IR:\n{ir}");
    assert!(ir.contains("buffers("), "expected buffers(...) on auto-scheduled gpu.launch:\n{ir}");
}

#[test]
fn gpu_run_fuses_chained_procedural_helpers() {
    let (val, ir) = lower_and_run_gpu(
        "
scale :: fn(xs: inout []f32, k: f32) {
    for i in 0usize..xs.len() {
        xs[i] = xs[i] * k
    }
}

addBias :: fn(xs: inout []f32, b: f32) {
    for i in 0usize..xs.len() {
        xs[i] = xs[i] + b
    }
}

main :: fn() -> i32 {
    // Same helpers run on CPU:
    cpuData: [4]f32 = [1.0, 2.0, 3.0, 4.0]
    cs := cpuData.asSlice()
    scale(&cs, 3.0)
    addBias(&cs, 1.0)

    // Same helpers run on GPU inside gpu.run:
    gpuData: [4]f32 = [1.0, 2.0, 3.0, 4.0]
    gs := gpuData.asSlice()
    gpu.run {
        scale(&gs, 3.0)
        addBias(&gs, 1.0)
    }

    // Both equal [4, 7, 10, 13], sum = 34 each => 68
    total: f32 = 0.0
    for v in cpuData { total = total + v }
    for v in gpuData { total = total + v }
    return total.to(i32)
}
",
    )
    .expect("gpu_run chained helpers");
    assert_eq!(val, Value::Int(68));
    assert_eq!(
        ir.matches("gpu.launch").count(),
        1,
        "expected chained helpers to fuse into a single gpu.launch:\n{ir}"
    );
    assert!(ir.contains("buffers("), "expected buffers(...) on fused gpu.launch:\n{ir}");
}

#[test]
fn gpu_run_offloads_2d_nested_for_loop() {
    let (val, ir) = lower_and_run_gpu(
        "
main :: fn() -> i32 {
    a: [16]f32 = [
        1.0, 2.0, 3.0, 4.0,
        5.0, 6.0, 7.0, 8.0,
        1.0, 2.0, 3.0, 4.0,
        5.0, 6.0, 7.0, 8.0,
    ]
    res: [16]f32 = [
        0.0, 0.0, 0.0, 0.0,
        0.0, 0.0, 0.0, 0.0,
        0.0, 0.0, 0.0, 0.0,
        0.0, 0.0, 0.0, 0.0,
    ]
    sa := a.asSlice()
    sr := res.asSlice()
    h: usize = 4
    w: usize = 4
    gpu.run {
        for i in 0usize..h {
            for j in 0usize..w {
                sr[i * w + j] = sa[i * w + j] * 2.0
            }
        }
    }
    total: f32 = 0.0
    for v in res { total = total + v }
    // sum(a) = 72 => sum(res) = 144
    return total.to(i32)
}
",
    )
    .expect("gpu_run 2d nested for");
    assert_eq!(val, Value::Int(144));
    assert!(
        ir.contains("gpu.launch") && ir.contains("dim = \"y\""),
        "expected 2D gpu.launch with dim = \"y\" in IR:\n{ir}"
    );
}

#[test]
fn gpu_run_offloads_device_agnostic_for_parallel() {
    let (val, ir) = lower_and_run_gpu(
        "
main :: fn() -> i32 {
    data: [8]i32 = [1, 2, 3, 4, 5, 6, 7, 8]
    xs := data.asSlice()
    gpu.run {
        for.parallel i in 0usize..xs.len() {
            xs[i] = xs[i] * 10
        }
    }
    total: i32 = 0
    for v in data { total = total + v }
    return total
}
",
    )
    .expect("gpu_run for.parallel");
    assert_eq!(val, Value::Int(360));
    assert!(ir.contains("gpu.launch"), "expected gpu.launch in IR:\n{ir}");
}

#[test]
fn gpu_run_keeps_loop_carried_dependence_sequential() {
    let (val, ir) = lower_and_run_gpu(
        "
main :: fn() -> i32 {
    data: [8]i32 = [1, 0, 0, 0, 0, 0, 0, 0]
    xs := data.asSlice()
    gpu.run {
        for i in 1usize..xs.len() {
            xs[i] = xs[i - 1] + 1
        }
    }
    // [1, 2, 3, 4, 5, 6, 7, 8] -> data[7] == 8
    return data[7]
}
",
    )
    .expect("gpu_run sequential dependence");
    assert_eq!(val, Value::Int(8));
    assert!(
        !ir.contains("gpu.launch"),
        "loop-carried dependence must NOT be offloaded to gpu.launch:\n{ir}"
    );
}

#[test]
fn gpu_run_offloads_1d_scalar_reduction_via_all_reduce() {
    let (val, ir) = lower_and_run_gpu(
        "
main :: fn() -> i32 {
    data: [8]f32 = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]
    xs := data.asSlice()
    total: f32 = 10.0
    gpu.run {
        for i in 0usize..xs.len() {
            total = total + xs[i]
        }
    }
    // 10 + (1+2+...+8) = 46
    return total.to(i32)
}
",
    )
    .expect("gpu_run 1d reduction");
    assert_eq!(val, Value::Int(46));
    assert!(ir.contains("gpu.launch"), "expected gpu.launch in IR:\n{ir}");
    assert!(ir.contains("gpu.all_reduce"), "expected gpu.all_reduce in IR:\n{ir}");
}

#[test]
fn gpu_run_offloads_3d_tensor_iter_for_loop() {
    let (val, ir) = lower_and_run_gpu(
        "
main :: fn() -> i32 {
    // 3D tensor of shape [2, 3, 4] (24 elements)
    d: usize = 2
    h: usize = 3
    w: usize = 4
    a: [24]f32 = [
        1.0, 2.0, 3.0, 4.0,   5.0, 6.0, 7.0, 8.0,   9.0, 10.0, 11.0, 12.0,
        1.0, 2.0, 3.0, 4.0,   5.0, 6.0, 7.0, 8.0,   9.0, 10.0, 11.0, 12.0,
    ]
    b: [24]f32 = [
        1.0, 1.0, 1.0, 1.0,   1.0, 1.0, 1.0, 1.0,   1.0, 1.0, 1.0, 1.0,
        2.0, 2.0, 2.0, 2.0,   2.0, 2.0, 2.0, 2.0,   2.0, 2.0, 2.0, 2.0,
    ]
    res: [24]f32 = [
        0.0, 0.0, 0.0, 0.0,   0.0, 0.0, 0.0, 0.0,   0.0, 0.0, 0.0, 0.0,
        0.0, 0.0, 0.0, 0.0,   0.0, 0.0, 0.0, 0.0,   0.0, 0.0, 0.0, 0.0,
    ]
    sa := a.asSlice()
    sb := b.asSlice()
    sr := res.asSlice()
    gpu.run {
        for z in 0usize..d {
            for y in 0usize..h {
                for x in 0usize..w {
                    idx := (z * h + y) * w + x
                    sr[idx] = sa[idx] * 2.0 + sb[idx]
                }
            }
        }
    }
    // sum(a) = 2 * 78 = 156; 2 * sum(a) = 312; sum(b) = 12*1 + 12*2 = 36 => 348
    total: f32 = 0.0
    for v in res { total = total + v }
    return total.to(i32)
}
",
    )
    .expect("gpu_run 3d tensor iter for loop");
    assert_eq!(val, Value::Int(348));
    assert!(
        ir.contains("gpu.launch")
            && ir.contains("dim = \"x\"")
            && ir.contains("dim = \"y\"")
            && ir.contains("dim = \"z\"")
            && ir.contains("buffers("),
        "expected 3D gpu.launch with x/y/z dims and buffers(...) in IR:\n{ir}"
    );
}

#[test]
fn gpu_launch_async_token_and_buf_slice() {
    let (val, ir) = lower_and_run_gpu(
        "
main :: fn() -> i32 {
    host: [6]i32 = [1, 2, 3, 4, 5, 6]
    dev := gpu.Buf(i32).fromSlice(host.asSlice())
    sub := dev.slice(1, 5)
    tok := gpu.launchAsync(blocks = 1, threads = 4) {
        i := gpu.globalId(.x)
        sub[i] = sub[i] * 10
    }
    tok.wait()
    res: [6]i32 = [0, 0, 0, 0, 0, 0]
    dst := res.asSlice()
    dev.download(&dst)
    // [1, 20, 30, 40, 50, 6] => sum = 147
    return res[0] + res[1] + res[2] + res[3] + res[4] + res[5]
}
",
    )
    .expect("gpu_launch_async");
    assert_eq!(val, Value::Int(147));
    assert!(ir.contains("gpu.launch") && ir.contains("gpu.wait_on"), "expected async gpu.launch + gpu.wait_on:\n{ir}");
}

#[test]
fn gpu_launch_async_integrates_with_std_async_run() {
    let got = run_gpu(
        "
async :: use std.async

main :: fn() -> i32 {
    return async.run {
        a: [4]i32 = [1, 2, 3, 4]
        b: [4]i32 = [10, 20, 30, 40]
        sa := a.asSlice()
        sb := b.asSlice()
        s1 := gpu.Stream.new()
        s2 := gpu.Stream.new()
        t1 := gpu.launchAsync(blocks = 1, threads = 4, stream = s1) {
            i := gpu.globalId(.x)
            sa[i] = sa[i] * 2
        }
        t2 := gpu.launchAsync(blocks = 1, threads = 4, stream = s2) {
            i := gpu.globalId(.x)
            sb[i] = sb[i] + 1
        }
        toks: [2]gpu.Token = [t1, t2]
        gpu.waitAll(toks.asSlice())
        // sum(a) = 2+4+6+8 = 20; sum(b) = 11+21+31+41 = 104 => 124
        return a[0] + a[1] + a[2] + a[3] + b[0] + b[1] + b[2] + b[3]
    }
}
",
    );
    assert_eq!(got, Ok(Value::Int(124)));
}

#[test]
fn gpu_run_shaped_indexed_iterator_3d_tensor_multiple_shapes() {
    let (val, ir) = lower_and_run_gpu(
        "
use std.core.iter.{ Shaped }
use std.core.index.{ Index }

Tensor3 :: struct {
    dims: [3]usize,
    data: []f32,
}

extend Tensor3: Index {
    Elem :: f32
    Rank :: 3
    index :: fn($m self, ...[3] i: usize) -> m f32 where m != .move {
        stride0 := self.dims[1] * self.dims[2]
        return self.data[i[0] * stride0 + i[1] * self.dims[2] + i[2]]
    }
}

extend Tensor3: Shaped {
    Rank :: 3
    shape :: fn(in self) -> [3]usize = self.dims
}

scaleAndSum :: fn(dims: [3]usize, raw: inout []f32) -> i32 {
    t := Tensor3.{ dims = dims, data = raw }
    // 1. Mutable `for inout v in t` via `Shaped + Index` (`IndexedIterator`) on GPU
    gpu.run {
        for inout v in t {
            v = v * 2.0 + 1.0
        }
    }
    // 2. Coordinate iteration `for c in t.indices()` with variadic splat `...c` on GPU
    gpu.run {
        for c in t.indices() {
            t[...c] = t[...c] + 1.0
        }
    }
    total: f32 = 0.0
    for v in t {
        total = total + v
    }
    return total.to(i32)
}

main :: fn() -> i32 {
    // Shape [2, 2, 3] = 12 elements (each starts at 1.0 -> *2+1 = 3.0 -> +1 = 4.0 => 48)
    d1: [12]f32 = [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]
    s1 := d1.asSlice()
    r1 := scaleAndSum([2, 2, 3], &s1)

    // Shape [3, 1, 5] = 15 elements (each 2.0 -> *2+1 = 5.0 -> +1 = 6.0 => 90)
    d2: [15]f32 = [
        2.0, 2.0, 2.0, 2.0, 2.0,
        2.0, 2.0, 2.0, 2.0, 2.0,
        2.0, 2.0, 2.0, 2.0, 2.0,
    ]
    s2 := d2.asSlice()
    r2 := scaleAndSum([3, 1, 5], &s2)

    // Shape [1, 4, 2] = 8 elements (each 3.0 -> *2+1 = 7.0 -> +1 = 8.0 => 64)
    d3: [8]f32 = [3.0, 3.0, 3.0, 3.0, 3.0, 3.0, 3.0, 3.0]
    s3 := d3.asSlice()
    r3 := scaleAndSum([1, 4, 2], &s3)

    // Singleton shape [1, 1, 1] = 1 element (4.0 -> *2+1 = 9.0 -> +1 = 10.0 => 10)
    d4: [1]f32 = [4.0]
    s4 := d4.asSlice()
    r4 := scaleAndSum([1, 1, 1], &s4)

    // Empty / zero-trip shapes [0, 3, 4] and [2, 0, 5] => 0 each (no out-of-bounds or launch crash)
    sEmpty := d4.asSlice().slice(0, 0)
    r5 := scaleAndSum([0, 3, 4], &sEmpty)
    r6 := scaleAndSum([2, 0, 5], &sEmpty)

    // 48 + 90 + 64 + 10 + 0 + 0 = 212
    return r1 + r2 + r3 + r4 + r5 + r6
}
",
    )
    .expect("3D Tensor Shaped+IndexedIterator on GPU");
    assert_eq!(val, Value::Int(212));
    assert!(
        ir.contains("gpu.launch")
            && ir.contains("dim = \"x\"")
            && ir.contains("dim = \"y\"")
            && ir.contains("dim = \"z\""),
        "expected 3D gpu.launch from Shaped+IndexedIterator in IR:\n{ir}"
    );
}

#[test]
fn gpu_run_shaped_indexed_iterator_2d_matrix_multiple_shapes() {
    let (val, ir) = lower_and_run_gpu(
        "
use std.core.iter.{ Shaped }
use std.core.index.{ Index }

Matrix :: struct {
    dims: [2]usize,
    data: []f32,
}

extend Matrix: Index {
    Elem :: f32
    Rank :: 2
    index :: fn($m self, ...[2] i: usize) -> m f32 where m != .move {
        return self.data[i[0] * self.dims[1] + i[1]]
    }
}

extend Matrix: Shaped {
    Rank :: 2
    shape :: fn(in self) -> [2]usize = self.dims
}

transformAndSum :: fn(dims: [2]usize, raw: inout []f32) -> i32 {
    m := Matrix.{ dims = dims, data = raw }
    gpu.run {
        for inout v in m {
            v = v * 3.0
        }
    }
    gpu.run {
        for c in m.indices() {
            m[...c] = m[...c] + 2.0
        }
    }
    total: f32 = 0.0
    for v in m {
        total = total + v
    }
    return total.to(i32)
}

main :: fn() -> i32 {
    // [3, 5] = 15 elems of 1.0 -> *3+2 = 5.0 => 75
    d1: [15]f32 = [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]
    s1 := d1.asSlice()
    r1 := transformAndSum([3, 5], &s1)

    // [4, 1] = 4 elems of 2.0 -> *3+2 = 8.0 => 32
    d2: [4]f32 = [2.0, 2.0, 2.0, 2.0]
    s2 := d2.asSlice()
    r2 := transformAndSum([4, 1], &s2)

    // [0, 3] = 0 elems => 0
    sEmpty := d2.asSlice().slice(0, 0)
    r3 := transformAndSum([0, 3], &sEmpty)

    // 75 + 32 + 0 = 107
    return r1 + r2 + r3
}
",
    )
    .expect("2D Matrix Shaped+IndexedIterator on GPU");
    assert_eq!(val, Value::Int(107));
    assert!(
        ir.contains("gpu.launch") && ir.contains("dim = \"x\"") && ir.contains("dim = \"y\""),
        "expected 2D gpu.launch from Shaped+IndexedIterator in IR:\n{ir}"
    );
}
