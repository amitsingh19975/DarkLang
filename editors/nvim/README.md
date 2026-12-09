# Neovim Support for `dark-lsp` (`.dk` and `.dil`)

Self-contained Neovim plugin for **Dark** (`.dk`, filetype `dark`) and Dark Intermediate Language (`.dil`) with zero external plugin dependencies (works on Neovim 0.10 and 0.11+). One `dark-lsp` binary serves both languages.

Dark (`.dk`) gets: compiler diagnostics + quick fixes, type-aware hover, completion (members, `@attr`, `#directive`, `.tag`, locals, stdlib), go-to-definition / type definition (cross-file incl. `std`), references, highlights, rename, document/workspace symbols, semantic tokens, folding, inlay hints (inferred local types, parameter names), signature help, formatting, plus a Vim syntax fallback.

The Dark stdlib is auto-detected (`opts.lib_dir` → `$DARK_LIB_DIR` → walking up to `crates/frontend/src/stdlib`).

## Quick Test (Isolated Config)

Build the server (debug or release) and launch Neovim directly with the included minimal config:

```bash
cargo build -p dark-lang-lsp --bin dark-lsp
nvim -u editors/nvim/minimal_init.lua crates/frontend/examples/rewrite_unique_and_join.dk   # Dark
nvim -u editors/nvim/minimal_init.lua examples/dil/jump_table.dil                           # DIL
```

Point at any specific `dark-lsp` binary or profile via environment variables:

```bash
# Explicit binary path
DARK_LSP_BIN=/path/to/dark-lsp nvim -u editors/nvim/minimal_init.lua examples/dil/alias.dil

# Prefer debug or release build from this repo's target/ directory
DARK_LSP_PROFILE=release nvim -u editors/nvim/minimal_init.lua crates/frontend/examples/rewrite_unique_and_join.dk   # Dark
nvim -u editors/nvim/minimal_init.lua examples/dil/jump_table.dil                           # DIL

# Enable full STANDARD verification pipeline
DARK_LSP_FULL_CHECKS=1 nvim -u editors/nvim/minimal_init.lua crates/frontend/examples/rewrite_unique_and_join.dk   # Dark
nvim -u editors/nvim/minimal_init.lua examples/dil/jump_table.dil                           # DIL
```

## Loading in Your Neovim Config

### `lazy.nvim`

```lua
{
  dir = "/path/to/dark-lang/editors/nvim",
  name = "dark-lsp",
  ft = { "dark", "dil" },
  opts = {
    -- Optional: point to a specific binary, or leave nil to auto-detect
    -- `target/release/dark-lsp` / `target/debug/dark-lsp` / `$PATH`.
    -- bin = "/path/to/dark-lsp",
    -- profile = "release", -- or "debug"
    -- lib_dir = "/path/to/dark-lang/crates/frontend/src/stdlib", -- optional Dark stdlib root
    full_checks = false,
    inlay_hints = true,
    -- codelens = true,   -- `▶ Run`, `▶ Run examples`, reference counts above declarations
    -- dark_bin = "/path/to/dark", -- compiler driver for `▶ Run` (default: $DARK_BIN, repo build, $PATH)
  },
  config = function(_, opts)
    vim.g.dark_lsp_auto_setup = false
    require("dark_lsp").setup(opts)
  end,
}
```

### Plain `init.lua` (`runtimepath`)

```lua
vim.opt.runtimepath:append("/path/to/dark-lang/editors/nvim")
require("dark_lsp").setup({
  -- bin = "/path/to/dark-lsp", -- optional; defaults to repo build or $PATH
})
```

### Binary Resolution Order

1. `opts.cmd` (table or string)
2. `opts.bin`
3. `DARK_LSP_BIN` environment variable
4. Built binary inside this repo (`target/release/dark-lsp` or `target/debug/dark-lsp`, preferring `opts.profile` or the most recently built binary)
5. `dark-lsp` on `$PATH`

## Projects

`dark-lsp` treats the editor's workspace folder as the project root and mounts every `.dk` file under it the way the
compiler mounts a package folder: a file's module name is its path relative to the root (`util/strings.dk` is
`util.strings`). `use .util.strings.{ f }` and `use .sibling` resolve from there, and `use app.helper.{ f }` reaches a
root-level module from a subfolder. Rename, references and call hierarchy search all of these files.

- The root is the folder `root_markers` finds (default `Cargo.toml`, `.git`); with none, the open file's own folder.
- Hidden folders (`.git`, `.dark`), `target`, `node_modules`, `build`, `dist`, `out` and the standard library are skipped.
- A project of more than 300 `.dk` files, or too many files to scan, falls back to the open file's folder.
- Saving a file, or changing one on disk (git checkout, a formatter), refreshes the diagnostics of the other open files.

## Commands

| Command | Description |
|---|---|
| `:DarkLspInfo` | Prints resolved binary path, client ID, root directory, filetype, `lib_dir`, and `full_checks` status |
| `:DarkLspRestart [debug\|release]` | Restarts `dark-lsp` on all open `.dk` / `.dil` buffers, optionally switching to the `debug` or `release` build |
| `:DarkRun [function] [args...]` | Runs `main` (or the named function) of the current `.dk` file with the `dark` compiler in a terminal split; numbers after the name are passed as `--arg` (`:DarkRun add 7 8`, `:DarkRun 40 2`). `▶ Run` on a `main` with parameters asks for them |
| `:DarkExpand` | Opens the generated code of the `Code` macro call under the cursor |
| `:DarkCodeLens` | Runs the code lens under the cursor (`▶ Run`, `▶ Run examples`, reference / implementation counts) |
| `:DarkLspBuild [debug\|release]` | Builds `dark-lsp` with Cargo and automatically restarts the LSP client |
| `:DarkLspExplainOwnership` | Runs `dark.explainOwnership` on the current buffer and shows the report in a split |
| `:DarkLspAuditOwnership` | Runs `dark.auditOwnership` on the current buffer and shows the report in a split |
| `:DarkLspFormatCanonical` | Runs `dark.formatCanonical` via DIL's compiler dumper |
