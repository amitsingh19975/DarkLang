--- Standalone Neovim config for testing `dark-lsp` (Dark `.dk` and DIL `.dil`) straight from this repo.
---
--- Usage:
---   nvim -u editors/nvim/minimal_init.lua crates/frontend/examples/example1.dk
---   nvim -u editors/nvim/minimal_init.lua examples/dil/jump_table.dil
---   DARK_LIB_DIR=crates/frontend/src/stdlib nvim -u editors/nvim/minimal_init.lua file.dk
---   nvim -u editors/nvim/minimal_init.lua examples/dil/jump_table.dil
---   DARK_LSP_BIN=./target/debug/dark-lsp nvim -u editors/nvim/minimal_init.lua examples/dil/alias.dil
---   DARK_LSP_FULL_CHECKS=1 nvim -u editors/nvim/minimal_init.lua examples/dil/jump_table.dil

local this_file = debug.getinfo(1, "S").source:sub(2)
local nvim_dir = vim.fn.fnamemodify(this_file, ":p:h")
vim.opt.runtimepath:prepend(nvim_dir)

vim.g.dark_lsp_auto_setup = false

vim.opt.number = true
vim.opt.signcolumn = "yes"
vim.opt.termguicolors = true
vim.opt.updatetime = 250

-- Neovim's built-in `default` theme renders most LSP tokens in plain white/gray.
-- Apply a clean dark palette in this isolated test config so DIL tokens match modern themes.
vim.cmd.colorscheme("habamax")
local palette = {
  Normal = { fg = "#cdd6f4", bg = "#1e1e2e" },
  ["@comment"] = { fg = "#6c7086", italic = true },
  ["@keyword"] = { fg = "#cba6f7" },
  ["@module"] = { fg = "#b4befe" },
  ["@function"] = { fg = "#89b4fa" },
  ["@function.macro"] = { fg = "#94e2d5" },
  ["@variable"] = { fg = "#cdd6f4" },
  ["@variable.parameter"] = { fg = "#eba0ac" },
  ["@type"] = { fg = "#89dceb" },
  ["@type.builtin"] = { fg = "#89dceb" },
  ["@label"] = { fg = "#f9e2af" },
  ["@attribute"] = { fg = "#f5c2e7" },
  ["@number"] = { fg = "#fab387" },
  ["@string"] = { fg = "#a6e3a1" },
  ["@operator"] = { fg = "#89dceb" },
  ["@property"] = { fg = "#74c7ec" },
  ["@constant"] = { fg = "#fab387" },
  LspInlayHint = { fg = "#6c7086", italic = true },
}
for group, spec in pairs(palette) do
  vim.api.nvim_set_hl(0, group, spec)
end

vim.diagnostic.config({
  virtual_text = true,
  severity_sort = true,
})

vim.opt.completeopt = { "menu", "menuone", "noinsert", "popup" }

-- Ergonomic completion & snippet keymaps for isolated testing:
--   <CR>      accept selected (or first) completion item when menu is visible
--   <Tab>     select next item or jump to next snippet placeholder
--   <S-Tab>   select previous item or jump to previous snippet placeholder
--   <C-Space> manually trigger LSP completion
vim.keymap.set("i", "<CR>", function()
  if vim.fn.pumvisible() ~= 0 then
    local info = vim.fn.complete_info({ "selected" })
    if info.selected == -1 then
      return "<C-n><C-y>"
    end
    return "<C-y>"
  end
  return "<CR>"
end, { expr = true, desc = "Accept completion or insert newline" })

vim.keymap.set({ "i", "s" }, "<Tab>", function()
  if vim.fn.pumvisible() ~= 0 then
    return "<C-n>"
  end
  if vim.snippet and vim.snippet.active({ direction = 1 }) then
    vim.schedule(function()
      vim.snippet.jump(1)
    end)
    return ""
  end
  return "<Tab>"
end, { expr = true, desc = "Next completion item or snippet tabstop" })

vim.keymap.set({ "i", "s" }, "<S-Tab>", function()
  if vim.fn.pumvisible() ~= 0 then
    return "<C-p>"
  end
  if vim.snippet and vim.snippet.active({ direction = -1 }) then
    vim.schedule(function()
      vim.snippet.jump(-1)
    end)
    return ""
  end
  return "<S-Tab>"
end, { expr = true, desc = "Previous completion item or snippet tabstop" })

vim.keymap.set("i", "<C-Space>", function()
  if vim.lsp.completion then
    vim.lsp.completion.get()
  end
end, { desc = "Trigger LSP completion" })

require("dark_lsp").setup({
  bin = vim.env.DARK_LSP_BIN,
  profile = vim.env.DARK_LSP_PROFILE, -- "debug" or "release" (optional)
  full_checks = vim.env.DARK_LSP_FULL_CHECKS == "1",
  lib_dir = vim.env.DARK_LIB_DIR,
  inlay_hints = true,
  autocompletion = true,
  on_attach = function(_, bufnr)
    local map = function(lhs, rhs, desc, extra)
      local o = vim.tbl_extend("force", { buffer = bufnr, desc = desc }, extra or {})
      vim.keymap.set("n", lhs, rhs, o)
    end
    map("K", vim.lsp.buf.hover, "Dark hover")
    map("gd", vim.lsp.buf.definition, "Dark go to definition", { nowait = true })
    map("gy", vim.lsp.buf.type_definition, "Dark go to type definition", { nowait = true })
    -- `nowait = true` avoids Neovim 0.11+'s 1000ms `timeoutlen` wait against built-in `grr`/`grn`/`gra`.
    map("gr", vim.lsp.buf.references, "Dark references", { nowait = true })
    map("<leader>rn", vim.lsp.buf.rename, "Dark rename")
    map("<leader>ca", vim.lsp.buf.code_action, "Dark code action")
    map("<leader>f", function()
      vim.lsp.buf.format({ async = true })
    end, "Dark format")
    map("<leader>ds", vim.lsp.buf.document_symbol, "Dark document symbols")
    map("<leader>ws", vim.lsp.buf.workspace_symbol, "Dark workspace symbols")
    map("[d", vim.diagnostic.goto_prev, "Previous diagnostic")
    map("]d", vim.diagnostic.goto_next, "Next diagnostic")
  end,
})
