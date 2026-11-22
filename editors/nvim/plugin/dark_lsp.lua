-- Auto-initialize dark-lsp when `editors/nvim` is added to Neovim's runtimepath,
-- unless the user explicitly disables auto-setup (`vim.g.dark_lsp_auto_setup = false`)
-- or configures it manually via `require("dark_lsp").setup(...)`.
vim.schedule(function()
  if vim.g.dark_lsp_auto_setup == false then
    return
  end
  local ok, dark_lsp = pcall(require, "dark_lsp")
  if ok and not dark_lsp.is_configured() then
    dark_lsp.setup(vim.g.dark_lsp_opts or {})
  end
end)
