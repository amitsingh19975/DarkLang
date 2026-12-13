//! End-to-end tests for `std.term` (capabilities, colors/downgrading, `visibleWidth`, boxes, rules, badges).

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
fn term_styles_downgrading_visible_width_boxes_rules_and_badges() {
    let src = r#"
term :: use std.term
use std.string.{ String }

main :: fn() -> i64 {
    // 1. Color styling & level downgrading (truecolor -> ansi256 -> ansi16 -> none)
    rgbStyle := term.Style.{ fg = .rgb(255u8, 0u8, 0u8), bold = true }

    sTrue := String.new()
    term.writeStyled(&sTrue, "hi", rgbStyle, .truecolor)
    if sTrue.view() != "\x1b[1;38;2;255;0;0mhi\x1b[0m" { return 1 }

    s256 := String.new()
    term.writeStyled(&s256, "hi", rgbStyle, .ansi256)
    if s256.view() != "\x1b[1;38;5;196mhi\x1b[0m" { return 2 }

    s16 := String.new()
    term.writeStyled(&s16, "hi", rgbStyle, .ansi16)
    if s16.view() != "\x1b[1;91mhi\x1b[0m" { return 3 }

    sNone := String.new()
    term.writeStyled(&sNone, "hi", rgbStyle, .none)
    if sNone.view() != "hi" { return 4 }

    // 2. `Styled` inside `f"..."` interpolation
    interp: String = f"{term.styled("ok", .{ fg = .green }, .ansi16)}"
    if interp.view() != "\x1b[32mok\x1b[0m" { return 5 }

    // 3. `visibleWidth` ignores ANSI CSI escapes and counts UTF-8 codepoints
    if term.visibleWidth("hello") != 5 { return 6 }
    if term.visibleWidth(sTrue.view()) != 2 { return 7 }
    if term.visibleWidth("╭──╮") != 4 { return 8 }

    // 4. `drawBox` with Unicode rounded border and ASCII fallback
    plainCaps := term.Capabilities.plain()
    boxAscii := String.new()
    term.drawBox(&boxAscii, ["hello", "world!"], .{ title = .some("test"), border = .rounded }, plainCaps)
    if !boxAscii.view().startsWith("+- test -+\n") { return 9 }
    if !boxAscii.view().contains("| hello  |\n") { return 10 }
    if !boxAscii.view().contains("| world! |\n") { return 11 }
    if !boxAscii.view().endsWith("+--------+\n") { return 12 }

    richCaps := term.Capabilities.{ isTty = true, color = .none, unicode = true, size = .{} }
    boxUni := String.new()
    term.drawBox(&boxUni, ["ok"], .{ border = .rounded }, richCaps)
    if boxUni.view() != "╭────╮\n│ ok │\n╰────╯\n" { return 13 }

    // 5. `drawRule` & `drawBadge`
    rule := String.new()
    term.drawRule(&rule, title = .some("summary"), width = 20, border = .light, caps = plainCaps)
    if rule.view() != "-- summary ---------\n" { return 14 }

    badge := String.new()
    term.drawBadge(&badge, "PASS", .{ fg = .black, bg = .green, bold = true }, .ansi16)
    if badge.view() != "\x1b[1;30;42m PASS \x1b[0m" { return 15 }

    // 6. Runtime capability detection does not crash
    caps := term.stdoutCaps(.never)
    if caps.color != .none { return 16 }
    if caps.size.cols == 0 || caps.size.rows == 0 { return 17 }

    return 0
}
"#;
    assert_eq!(run_main(src).unwrap(), Value::Int(0));
}
