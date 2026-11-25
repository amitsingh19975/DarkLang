//! The stages of a program as the JIT builds them, with the memory checks in (`--check`) or not, cut to one function.
//!
//! ```text
//! cargo run -p dark-lang-mlir --example dump_stages -- examples/dil/native_check.dil cell llvm-ir
//! cargo run -p dark-lang-mlir --example dump_stages -- examples/dil/native_check.dil cell optimized --check
//! cargo run -p dark-lang-mlir --example dump_stages -- examples/dil/native_check.dil cell asm --level 0
//! ```

fn main() -> Result<(), String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let (path, function, stage) = (
        args.first().ok_or("a file")?,
        args.get(1).ok_or("a function")?,
        args.get(2).map(String::as_str).unwrap_or("optimized"),
    );
    let level = args.iter().position(|a| a == "--level").and_then(|i| args.get(i + 1)).and_then(|n| n.parse().ok()).unwrap_or(2);
    let check = args.iter().any(|a| a == "--check");
    let source = std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?;
    let stages = dark_lang_mlir::inspect::stages_checked(&source, level, check)?;
    let found = stages.iter().find(|s| s.name == stage).ok_or_else(|| {
        format!(
            "no stage `{stage}`: {}",
            stages.iter().map(|s| s.name).collect::<Vec<_>>().join(", ")
        )
    })?;
    // `-` as the function: the whole stage
    if function == "-" {
        println!("{}", found.text);
        return Ok(());
    }
    // the text of `define … @function(` up to its closing brace
    let marker = format!("@{function}(");
    let mut on = false;
    for line in found.text.lines() {
        if !on
            && (line.starts_with("define")
                || line.starts_with("func.func")
                || line.contains("llvm.func"))
            && line.contains(&marker)
        {
            on = true;
        }
        if on {
            println!("{line}");
            if line == "}" || line == "  }" && stage.starts_with("mlir") {
                break;
            }
        }
    }
    Ok(())
}
