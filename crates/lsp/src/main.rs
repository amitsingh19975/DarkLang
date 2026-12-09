//! `dark-lsp`: Language Server Protocol binary for Dark Intermediate Language (`.dil`).

use std::error::Error;

use lsp_server::Connection;

fn main() -> Result<(), Box<dyn Error + Send + Sync>> {
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--version" | "-V" => {
                println!("dark-lsp {}", env!("CARGO_PKG_VERSION"));
                return Ok(());
            }
            "--help" | "-h" => {
                println!("dark-lsp — Language Server for Dark Intermediate Language (.dil)");
                println!();
                println!("Usage: dark-lsp [--stdio] [--version]");
                return Ok(());
            }
            "--stdio" => {}
            other => {
                eprintln!("dark-lsp: ignoring unknown argument `{other}`");
            }
        }
    }

    // Never write non-LSP output to stdout; route panic diagnostics strictly to stderr.
    std::panic::set_hook(Box::new(|info| {
        eprintln!("dark-lsp panic: {info}");
    }));

    let (connection, io_threads) = Connection::stdio();
    let result = dark_lang_lsp::run_connection(&connection);
    // The writer thread only ends once every sender is gone: joining while `connection` is alive hangs
    // forever and leaves the process behind after the editor quits.
    drop(connection);
    io_threads.join()?;
    result?;
    Ok(())
}
