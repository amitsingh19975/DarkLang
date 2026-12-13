//! End-to-end tests for `std.core.time` and `std.time`:
//! `Duration`, `fn.suffix` literals (`ns`, `us`, `ms`, `s`, `min`, `h`, `d`), arithmetic,
//! adaptive `Display`, `ManualClock`, `Instant.now()`, `SystemTime.now()`, `Stopwatch`, and `sleep`.

use dark_lang_diagnostics::consumer::StringConsumer;
use dark_lang_dil::vm::{Value, Vm};
use dark_lang_frontend::ids::EntityId;
use dark_lang_frontend::lower::lower;
use dark_lang_frontend::sched::Outcome;
use dark_lang_frontend::session::Frontend;
use dark_lang_frontend::units::entity::EntityKind;
use dark_lang_frontend::units::{FileStage, UnitId};
use dark_lang_frontend::workspace::Workspace;

fn run_main(src: &str) -> Result<Value, String> {
    let consumer = StringConsumer::new();
    let mut fe = Frontend::new(consumer.clone());
    let std_pkg = fe.add_package("std");
    fe.set_workspace(Workspace::std(std_pkg));
    fe.add_dir(
        std_pkg,
        std::path::Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/src/stdlib/std")),
    )
    .expect("std");
    let app = fe.add_package("app");
    let file = fe.add_file(app, "main.dk", src);
    let key = fe.key(UnitId::File(file), FileStage::Imported);
    assert!(matches!(fe.run(&[key]), Outcome::Done));
    let main = (0..fe.session.entities.len())
        .map(|i| EntityId::new(i as i32))
        .find(|&e| {
            let ent = fe.session.entities.get(e);
            ent.file == file
                && matches!(ent.kind, EntityKind::Function(_))
                && ent.name.map(|n| fe.session.stores.identifiers().get(n)) == Some("main")
        })
        .expect("main function");
    let lowered = lower(&mut fe, &[main]);
    let diags = consumer.take();
    let lowered = lowered.map_err(|e| format!("lower error: {e}\n{diags}"))?;
    if !diags.is_empty() {
        return Err(format!("diagnostics:\n{diags}"));
    }
    let vm = Vm::new();
    vm.set_leak_report(false);
    vm.add_built(&lowered.built).map_err(|e| format!("vm load: {e}"))?;
    vm.call(&lowered.roots[0].1, &[]).map_err(|e| format!("vm call: {e}"))
}

#[test]
fn core_time_duration_suffixes_display_and_manual_clock() {
    let src = r#"
use std.core.time.{ Duration, Instant, ManualClock, ns, us, ms, s, min, h, d }
use std.string.{ String }

main :: fn() -> i64 {
    // 1. Integer & float duration literal suffixes
    if 500ns.asNanos() != 500u128 { return 1 }
    if 250us.asMicros() != 250u128 { return 2 }
    if 125ms.asMillis() != 125u128 { return 3 }
    if 5s.asSecs() != 5u64 { return 4 }
    if 2min != 120s { return 5 }
    if 1h != 60min { return 6 }
    if 1d != 24h { return 7 }
    if 1.5s != 1500ms { return 8 }
    if 12.5ms != 12500us { return 9 }

    // 2. Arithmetic, saturation, checked ops, and ordering
    sum := 250ms + 500us + 20ns
    if sum.asNanos() != 250_500_020u128 { return 10 }
    if (100ms - 250ms) != Duration.zero() { return 11 }
    if 100ms.checkedSub(250ms).isSome() { return 12 }
    if (250ms * 4u64) != 1s { return 13 }
    if (1s / 4u64) != 250ms { return 14 }
    if 1s.checkedDiv(0u64).isSome() { return 15 }
    if !(500ms < 1s && 2s > 1s) { return 16 }
    if 5s.clamp(1s, 3s) != 3s { return 17 }
    if (1s + 250ms).subsecMillis() != 250u32 { return 18 }

    // 3. Adaptive `Display` formatting
    dNs: String = f"{420ns}"
    if dNs.view() != "420ns" { return 19 }
    dUs: String = f"{12_400ns}"
    if dUs.view() != "12.4µs" { return 20 }
    dMs: String = f"{388_300_000ns}"
    if dMs.view() != "388.3ms" { return 21 }
    dS: String = f"{1_250ms}"
    if dS.view() != "1.25s" { return 22 }
    dMin: String = f"{125s}"
    if dMin.view() != "2m 5s" { return 23 }

    // 4. Deterministic `ManualClock`
    clk := ManualClock.new()
    t0 := clk.now()
    clk.advance(3s + 500ms)
    t1 := clk.now()
    if t1.durationSince(t0) != 3500ms { return 24 }
    if t0.checkedDurationSince(t1).isSome() { return 25 }

    return 0
}
"#;
    assert_eq!(run_main(src).unwrap(), Value::Int(0));
}

#[test]
fn std_time_monotonic_system_stopwatch_and_sleep() {
    let src = r#"
use std.time.{ Instant, SystemTime, UNIX_EPOCH, Stopwatch, sleep, ms }

main :: fn() -> i64 {
    // 1. Wall clock is well past year 2020 (1_577_836_800s)
    nowSys := SystemTime.now()
    if nowSys.toUnixSecs() < 1_577_836_800u64 { return 1 }
    if nowSys.durationSince(UNIX_EPOCH) is .err(_) { return 2 }

    // 2. Monotonic stopwatch + `sleep(5ms)`
    sw := Stopwatch.start()
    sleep(5ms)
    el := sw.elapsed()
    if el < 4ms { return 3 }

    lap := sw.lap()
    if lap < 4ms { return 4 }

    // 3. `Instant.now()` is monotonically non-decreasing
    a := Instant.now()
    b := Instant.now()
    if b < a { return 5 }

    return 0
}
"#;
    assert_eq!(run_main(src).unwrap(), Value::Int(0));
}
