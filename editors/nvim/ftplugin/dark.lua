-- Dark (`.dk`) buffer options.
vim.bo.commentstring = "// %s"
vim.bo.comments = "s1:/*,mb:*,ex:*/,:///,://!,://"
vim.bo.expandtab = true
vim.bo.shiftwidth = 4
vim.bo.softtabstop = 4
vim.bo.tabstop = 4
vim.bo.formatoptions = vim.bo.formatoptions:gsub("[ro]", "") .. "rjql"
vim.bo.iskeyword = vim.bo.iskeyword .. ",$"
vim.b.undo_ftplugin = "setl cms< com< et< sw< sts< ts< fo< isk<"
