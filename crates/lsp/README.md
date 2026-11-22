# `dark-lsp` — Language Server for Dark Intermediate Language (`.dil`)

`dark-lsp` embeds the real `dark-lang-dil` lexer, lossless CST parser, IR converter, dialect registry, and verification passes into a fast, synchronous Language Server Protocol server over stdio.

## Build

```bash
cargo build --release -p dark-lang-lsp --bin dark-lsp
```

The binary is produced at `target/release/dark-lsp`.

## Capabilities

- **Live diagnostics** with secondary `relatedInformation` spans and compiler Quick Fixes
- **Hover** for SSA `%values` (resolved type & defining op), ops (`OpSpec` operands/results/effects/format), `@symbols`, `^blocks`, and `#`/`!` aliases
- **Navigation**: go-to-definition (including cross-file `.dil` / `.dilm` workspace lookup), go-to-type-definition (`type.def`), find references, document highlights
- **Outline & Search**: hierarchical document symbols + workspace symbols
- **Semantic tokens**: comments, keywords, dialects, ops, SSA values, types, block labels, attributes, numbers, strings, and inline `asm.block` mnemonics/registers
- **Folding ranges**: regions, blocks, inline asm bodies, attribute dicts/lists, comment blocks
- **Context-aware completion**: dialect prefixes, ops with `OpSpec` snippets, `%values`, `^blocks`, `@symbols`, `#`/`!` aliases, builtin & dialect types, and `asm.block` architectures/clauses
- **Safe rename**: `%values`, `^blocks`, `@symbols`, `#`/`!` aliases
- **Inlay hints**: resolved SSA value types and successor block-arg parameter names
- **Signature help**: `func.call @sym(...)` and declarative ops
- **Code actions & commands**: compiler Quick Fixes + `dark.explainOwnership`, `dark.auditOwnership`, `dark.formatCanonical`
- **Formatting**: comment- and alias-preserving DIL indentation formatter

## Configuration

Pass initialization options or `workspace/didChangeConfiguration`:

```json
{
  "dark": {
    "fullChecks": false
  }
}
```

Setting `fullChecks: true` runs the full `STANDARD` compiler pass pipeline instead of the fast live-editing verification subset.

## Dialect Participation (`DialectLsp`)

Any dialect implementing `IrDialect` can opt into LSP features without depending on LSP protocol crates by implementing `dark_lang_dil::parser::ir::dialect::lsp::DialectLsp` and returning `Some(self)` from `IrDialect::as_lsp(&self)`:

- `hover_op` / `hover_type`: custom markdown documentation for ops and dialect types
- `completions`: context-aware completions (e.g., `arith.cmpi` predicates, `asm.block` architectures and clauses)
- `signature_help`: custom syntax signature help beyond declarative `OpSpec`
- `inlay_hints`: dialect-specific inline annotations
- `code_actions`: dialect-specific quick fixes and refactors
- `semantic_tokens`: custom syntax highlighting spans

## Editor Setup

### Neovim

A ready-to-load Neovim plugin (with filetype detection, fallback syntax, binary auto-detection from `target/`, `DARK_LSP_BIN` override, commands, and a standalone `minimal_init.lua`) lives in [`editors/nvim/`](../../editors/nvim/README.md):

```bash
# Test directly against the built binary
nvim -u editors/nvim/minimal_init.lua examples/dil/jump_table.dil

# Or point at a custom binary path
DARK_LSP_BIN=/path/to/dark-lsp nvim -u editors/nvim/minimal_init.lua examples/dil/jump_table.dil
```

Or with Neovim 0.11's built-in `vim.lsp.config`:

```lua
vim.filetype.add({ extension = { dil = "dil" } })

vim.lsp.config("dark_lsp", {
  cmd = { "/path/to/dark-lang/target/release/dark-lsp", "--stdio" },
  filetypes = { "dil" },
  root_markers = { "Cargo.toml", ".git" },
})
vim.lsp.enable("dark_lsp")
```

### Helix (`~/.config/helix/languages.toml`)

```toml
[[language]]
name = "dil"
scope = "source.dil"
file-types = ["dil"]
comment-token = "//"
language-servers = ["dark-lsp"]

[language-server.dark-lsp]
command = "/path/to/dark-lang/target/release/dark-lsp"
args = ["--stdio"]
```

### VS Code

Configure with any generic LSP client extension (or a minimal extension) pointing to:

- **Command**: `/path/to/dark-lang/target/release/dark-lsp`
- **Args**: `["--stdio"]`
- **File glob**: `**/*.dil`

### Zed (`settings.json`)

```json
{
  "lsp": {
    "dark-lsp": {
      "binary": {
        "path": "/path/to/dark-lang/target/release/dark-lsp",
        "arguments": ["--stdio"]
      }
    }
  }
}
```
