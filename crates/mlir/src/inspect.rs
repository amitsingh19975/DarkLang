//! The stages a program goes through on the way to machine code, as text, to look at when native code does something the VM does not: the IR the
//! front end checked, the MLIR module built from it, the module in the `llvm` dialect, the LLVM IR, the LLVM IR after optimization and the
//! host's assembly. Used by the debugger's code pane, and handy on its own.

use crate::{build, frontend, jit, orc::OrcJit};

/// One stage: a name for a tab, the whole module as text, and for each line of the text the line (1 based) of the program source it comes from,
/// when it has one. The debug information the lines are traced with (`loc(...)`, `!dbg`, `.loc`) is taken out of the text and kept in `lines`.
pub struct Stage {
    pub name: &'static str,
    pub text: String,
    pub lines: Vec<Option<usize>>,
}

impl Stage {
    fn plain(name: &'static str, text: String) -> Stage {
        let lines = vec![None; text.lines().count()];
        Stage { name, text, lines }
    }

    fn mapped(name: &'static str, (text, lines): (String, Vec<Option<usize>>)) -> Stage {
        Stage { name, text, lines }
    }
}

/// The program `source` at each stage. `level` is the LLVM optimization level (0 to 3) used for the last two.
pub fn stages(source: &str, level: u8) -> Result<Vec<Stage>, String> {
    stages_checked(source, level, false)
}

/// [`stages`] for the code the JIT builds with memory checking on (`check`).
pub fn stages_checked(source: &str, level: u8, check: bool) -> Result<Vec<Stage>, String> {
    use melior::ir::operation::{OperationLike, OperationPrintingFlags};
    let context = jit::context();
    let compiled = frontend::compile_checked(source, check)?;
    let ir = compiled.text();
    let mut module = build::build(&context, &compiled)?;
    let flags = || OperationPrintingFlags::new().enable_debug_info(true, false);
    let mlir = module
        .as_operation()
        .to_string_with_flags(flags())
        .map_err(|e| e.to_string())?;
    jit::lower(&context, &mut module)?;
    // one DISubprogram for each function, from its location: the LLVM IR and the machine code then carry the lines
    jit::add_debug_info(&context, &mut module)?;
    let llvm_dialect = module
        .as_operation()
        .to_string_with_flags(flags())
        .map_err(|e| e.to_string())?;
    let orc = OrcJit::new()?;
    let native = orc.native_text(&module, level)?;
    Ok(vec![
        Stage::plain("dil", ir),
        Stage::mapped("mlir", clean_mlir(&mlir)),
        Stage::mapped("llvm-dialect", clean_mlir(&llvm_dialect)),
        Stage::mapped("llvm-ir", clean_llvm(&native.llvm)),
        Stage::mapped("optimized", clean_llvm(&native.optimized)),
        Stage::mapped("asm", clean_asm(&native.asm)),
    ])
}

/// `N` of the first `"source":N:` or `<digits>` after `key` in `text`.
fn number_after(text: &str, key: &str) -> Option<usize> {
    let at = text.find(key)? + key.len();
    let digits: String = text[at..]
        .chars()
        .take_while(|c| c.is_ascii_digit())
        .collect();
    digits.parse().ok()
}

/// MLIR text printed with debug info: the `loc(...)` of each line (inline, or an alias defined at the end) becomes the line's source line.
fn clean_mlir(text: &str) -> (String, Vec<Option<usize>>) {
    // `#loc3 = loc("source":5:1)`, `#loc4 = loc(fused<#di_subprogram>[#loc3])`, `#loc = loc(unknown)`
    let mut aliases: std::collections::HashMap<String, String> = std::collections::HashMap::new();
    for line in text.lines() {
        if let Some((name, rest)) = line.split_once(" = loc(") {
            if name.starts_with("#loc") {
                aliases.insert(name.to_owned(), rest.trim_end_matches(')').to_owned());
            }
        }
    }
    fn resolve(
        aliases: &std::collections::HashMap<String, String>,
        loc: &str,
        depth: usize,
    ) -> Option<usize> {
        if let Some(n) = number_after(loc, "\"source\":") {
            return (n > 0).then_some(n);
        }
        if depth > 6 {
            return None;
        }
        // the first alias inside (`#loc3`, or `fused<...>[#loc3, ...]`)
        let at = loc.find("#loc")?;
        let name: String = loc[at..]
            .chars()
            .take_while(|c| c.is_alphanumeric() || *c == '#' || *c == '_')
            .collect();
        aliases
            .get(&name)
            .and_then(|inner| resolve(aliases, inner, depth + 1))
    }
    let (mut out, mut lines) = (String::new(), Vec::new());
    for line in text.lines() {
        // the alias definitions (locations and debug attributes) are not part of the program
        if line.starts_with('#') {
            continue;
        }
        let (code, mapped) = match line.rfind(" loc(") {
            Some(at) => {
                // the matching parenthesis ends the location
                let rest = &line[at + 5..];
                let mut depth = 1;
                let mut end = rest.len();
                for (i, c) in rest.char_indices() {
                    match c {
                        '(' => depth += 1,
                        ')' => {
                            depth -= 1;
                            if depth == 0 {
                                end = i;
                                break;
                            }
                        }
                        _ => {}
                    }
                }
                (
                    format!("{}{}", &line[..at], &rest[(end + 1).min(rest.len())..]),
                    resolve(&aliases, &rest[..end], 0),
                )
            }
            None => (line.to_owned(), None),
        };
        out.push_str(&code);
        out.push('\n');
        lines.push(mapped);
    }
    (out, lines)
}

/// LLVM IR with `!dbg !N` on its instructions: `!N = !DILocation(line: L, ...)` (and `!DISubprogram(... line: L ...)` for a function) says the line.
fn clean_llvm(text: &str) -> (String, Vec<Option<usize>>) {
    let mut metadata: std::collections::HashMap<String, usize> = std::collections::HashMap::new();
    for line in text.lines() {
        if let Some((name, rest)) = line.split_once(" = ") {
            if name.starts_with('!')
                && (rest.contains("!DILocation(") || rest.contains("!DISubprogram("))
            {
                if let Some(n) = number_after(rest, "line: ").filter(|n| *n > 0) {
                    metadata.insert(name.to_owned(), n);
                }
            }
        }
    }
    let (mut out, mut lines) = (String::new(), Vec::new());
    for line in text.lines() {
        if line.starts_with('!') {
            continue;
        }
        let mut code = line.to_owned();
        let mut mapped = None;
        // `, !dbg !12` (or ` !dbg !12 {` on a definition)
        if let Some(at) = line.find("!dbg !") {
            let id: String = line[at + 5..]
                .chars()
                .take_while(|c| c.is_ascii_digit() || *c == '!')
                .collect();
            mapped = metadata.get(&id).copied();
            let start = line[..at]
                .trim_end_matches(' ')
                .strip_suffix(',')
                .map(|s| s.len())
                .unwrap_or(at);
            code = format!("{}{}", &line[..start], &line[at + 5 + id.len()..]);
        }
        out.push_str(&code);
        out.push('\n');
        lines.push(mapped);
    }
    (out, lines)
}

/// Assembly with `.loc file line column` directives: the instructions after one come from that line.
fn clean_asm(text: &str) -> (String, Vec<Option<usize>>) {
    let (mut out, mut lines) = (String::new(), Vec::new());
    let mut current: Option<usize> = None;
    for line in text.lines() {
        let word = line.trim_start().split_whitespace().next().unwrap_or("");
        match word {
            ".loc" => {
                let numbers: Vec<usize> = line
                    .trim_start()
                    .split_whitespace()
                    .skip(1)
                    .take(3)
                    .filter_map(|n| n.parse().ok())
                    .collect();
                current = numbers.get(1).copied().filter(|n| *n > 0);
                continue;
            }
            ".file" => continue,
            _ => {}
        }
        // a label or a directive is not an instruction; a function's label starts a new one
        let instruction = line.starts_with(char::is_whitespace)
            && !word.is_empty()
            && !word.starts_with('.')
            && !word.starts_with(';')
            && !word.starts_with("//");
        if !line.starts_with(char::is_whitespace) && !line.is_empty() {
            current = None;
        }
        out.push_str(line);
        out.push('\n');
        lines.push(if instruction { current } else { None });
    }
    (out, lines)
}

/// The part of a stage that is function `name`, with the source line of each of its lines.
pub fn function_lines(stage: &Stage, name: &str) -> Option<(String, Vec<Option<usize>>)> {
    let (start, end) = function_range(stage.name, &stage.text, name)?;
    let text = stage
        .text
        .lines()
        .skip(start)
        .take(end - start)
        .collect::<Vec<_>>()
        .join("\n");
    Some((
        text,
        stage
            .lines
            .get(start..end.min(stage.lines.len()))
            .map(<[_]>::to_vec)
            .unwrap_or_default(),
    ))
}

/// The part of a stage's text that is function `name`: its definition, as the stage writes it. `None` when the stage has no such function (the
/// optimizer inlined or removed it, say).
pub fn function_text(stage: &str, text: &str, name: &str) -> Option<String> {
    let (start, end) = function_range(stage, text, name)?;
    Some(
        text.lines()
            .skip(start)
            .take(end - start)
            .collect::<Vec<_>>()
            .join("\n"),
    )
}

/// The lines (`start..end`, 0 based) of a stage's text that are function `name`.
pub fn function_range(stage: &str, text: &str, name: &str) -> Option<(usize, usize)> {
    let lines: Vec<&str> = text.lines().collect();
    match stage {
        "asm" => {
            // the label is `_name:` on macOS and `name:` elsewhere
            let start = lines
                .iter()
                .position(|l| *l == format!("_{name}:") || *l == format!("{name}:"))?;
            // the directives right before the label belong to it (.globl, .p2align, .type)
            let mut first = start;
            while first > 0
                && matches!(
                    lines[first - 1].trim_start().split_whitespace().next(),
                    Some(".globl" | ".p2align" | ".type" | ".align" | ".private_extern")
                )
            {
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
                if matches!(
                    word,
                    Some(
                        ".globl"
                            | ".p2align"
                            | ".section"
                            | ".subsections_via_symbols"
                            | ".private_extern"
                            | ".text"
                    )
                ) {
                    end = i;
                    break;
                }
            }
            while end > first && lines[end - 1].trim().is_empty() {
                end -= 1;
            }
            Some((first, end))
        }
        "llvm-ir" | "optimized" => {
            let start = lines.iter().position(|l| {
                (l.starts_with("define") || l.starts_with("declare"))
                    && l.contains(&format!("@{name}("))
            })?;
            if lines[start].starts_with("declare") {
                return Some((start, start + 1));
            }
            let end = lines[start..]
                .iter()
                .position(|l| *l == "}")
                .map(|i| start + i + 1)?;
            Some((start, end))
        }
        _ => {
            // MLIR text: `func.func @name(...) ... {` to the matching brace (`llvm.func` in the llvm dialect)
            let start = lines.iter().position(|l| {
                (l.contains("func.func") || l.contains("llvm.func"))
                    && l.contains(&format!("@{name}("))
            })?;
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
                    return Some((start, start + 1));
                }
                if opened && depth <= 0 {
                    return Some((start, start + i + 1));
                }
            }
            Some((start, lines.len()))
        }
    }
}
