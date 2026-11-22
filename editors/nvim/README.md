# Neovim Support for `dark-lsp` (`.dil`)

Self-contained Neovim plugin for Dark Intermediate Language (`.dil`) with zero external plugin dependencies (works on Neovim 0.10 and 0.11+).

## Quick Test (Isolated Config)

Build the server (debug or release) and launch Neovim directly with the included minimal config:

```bash
cargo build -p dark-lang-lsp --bin dark-lsp
nvim -u editors/nvim/minimal_init.lua examples/dil/jump_table.dil
```

Point at any specific `dark-lsp` binary or profile via environment variables:

```bash
# Explicit binary path
DARK_LSP_BIN=/path/to/dark-lsp nvim -u editors/nvim/minimal_init.lua examples/dil/alias.dil

# Prefer debug or release build from this repo's target/ directory
DARK_LSP_PROFILE=release nvim -u editors/nvim/minimal_init.lua examples/dil/jump_table.dil

# Enable full STANDARD verification pipeline
DARK_LSP_FULL_CHECKS=1 nvim -u editors/nvim/minimal_init.lua examples/dil/jump_table.dil
```

## Loading in Your Neovim Config

### `lazy.nvim`

```lua
{
  dir = "/path/to/dark-lang/editors/nvim",
  name = "dark-lsp",
  ft = "dil",
  opts = {
    -- Optional: point to a specific binary, or leave nil to auto-detect
    -- `target/release/dark-lsp` / `target/debug/dark-lsp` / `$PATH`.
    -- bin = "/path/to/dark-lsp",
    -- profile = "release", -- or "debug"
    full_checks = false,
    inlay_hints = true,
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

## Commands

| Command | Description |
|---|---|
| `:DarkLspInfo` | Prints resolved binary path, client ID, root directory, and `full_checks` status |
| `:DarkLspRestart` | Restarts `dark-lsp` on all open `.dil` buffers |
| `:DarkLspBuild [debug\|release]` | Builds `dark-lsp` with Cargo and automatically restarts the LSP client |
| `:DarkLspExplainOwnership` | Runs `dark.explainOwnership` on the current buffer and shows the report in a split |
| `:DarkLspAuditOwnership` | Runs `dark.auditOwnership` on the current buffer and shows the report in a split |
| `:DarkLspFormatCanonical` | Runs `dark.formatCanonical` via DIL's compiler dumper |
