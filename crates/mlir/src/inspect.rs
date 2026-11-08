//! The stages a program goes through on the way to machine code, as text, to look at when native code does something the VM does not: the IR the
//! front end checked, the MLIR module built from it, the module in the `llvm` dialect, the LLVM IR, the LLVM IR after optimization and the
//! host's assembly. Used by the debugger's code pane, and handy on its own.

use crate::{build, frontend, jit, orc::OrcJit};

/// One stage: a name for a tab and the whole module as text.
pub struct Stage {
    pub name: &'static str,
    pub text: String,
}

/// The program `source` at each stage. `level` is the LLVM optimization level (0 to 3) used for the last two.
pub fn stages(source: &str, level: u8) -> Result<Vec<Stage>, String> {
    let context = jit::context();
    let compiled = frontend::compile(source)?;
    let ir = compiled.text();
    let mut module = build::build(&context, &compiled)?;
    let mlir = module.as_operation().to_string();
    jit::lower(&context, &mut module)?;
    let llvm_dialect = module.as_operation().to_string();
    let orc = OrcJit::new()?;
    let native = orc.native_text(&module, level)?;
    Ok(vec![
        Stage { name: "dil", text: ir },
        Stage { name: "mlir", text: mlir },
        Stage { name: "llvm-dialect", text: llvm_dialect },
        Stage { name: "llvm-ir", text: native.llvm },
        Stage { name: "optimized", text: native.optimized },
        Stage { name: "asm", text: native.asm },
    ])
}

/// The part of a stage's text that is function `name`: its definition, as the stage writes it. `None` when the stage has no such function (the
/// optimizer inlined or removed it, say).
pub fn function_text(stage: &str, text: &str, name: &str) -> Option<String> {
    let lines: Vec<&str> = text.lines().collect();
    match stage {
        "asm" => {
            // the label is `_name:` on macOS and `name:` elsewhere
            let start = lines.iter().position(|l| *l == format!("_{name}:") || *l == format!("{name}:"))?;
            // the directives right before the label belong to it (.globl, .p2align, .type)
            let mut first = start;
            while first > 0 && matches!(lines[first - 1].trim_start().split_whitespace().next(), Some(".globl" | ".p2align" | ".type" | ".align" | ".private_extern")) {
                first -= 1;
            }
            // it ends where the next function's directives begin (or at .cfi_endproc, which belongs to it)
            let mut end = lines.len();
            for (i, l) in lines.iter().enumerate().skip(start + 1) {
                let word = l.trim_start().split_whitespace().next();
                if word == Some(".cfi_endproc") {
                    end = i + 1;
                    break;
                }
                if matches!(word, Some(".globl" | ".p2align" | ".section" | ".subsections_via_symbols" | ".private_extern" | ".text")) {
                    end = i;
                    break;
                }
            }
            let mut body = lines[first..end].to_vec();
            while body.last().is_some_and(|l| l.trim().is_empty()) {
                body.pop();
            }
            Some(body.join("\n"))
        }
        "llvm-ir" | "optimized" => {
            let start = lines.iter().position(|l| (l.starts_with("define") || l.starts_with("declare")) && l.contains(&format!("@{name}(")))?;
            if lines[start].starts_with("declare") {
                return Some(lines[start].to_owned());
            }
            let end = lines[start..].iter().position(|l| *l == "}").map(|i| start + i + 1)?;
            Some(lines[start..end].join("\n"))
        }
        _ => {
            // MLIR text: `func.func @name(...) ... {` to the matching brace (`llvm.func` in the llvm dialect)
            let start = lines.iter().position(|l| (l.contains("func.func") || l.contains("llvm.func")) && l.contains(&format!("@{name}(")))?;
            let mut depth = 0i32;
            let mut opened = false;
            for (i, l) in lines[start..].iter().enumerate() {
                for c in l.chars() {
                    match c {
                        '{' => {
                            depth += 1;
                            opened = true;
                        }
                        '}' => depth -= 1,
                        _ => {}
                    }
                }
                if !opened && i == 0 {
                    return Some(lines[start].to_owned());
                }
                if opened && depth <= 0 {
                    return Some(lines[start..=start + i].join("\n"));
                }
            }
            Some(lines[start..].join("\n"))
        }
    }
}
