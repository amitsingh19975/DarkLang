--- Neovim LSP integration for Dark (`.dk`) and Dark Intermediate Language (`.dil`) via `dark-lsp`.
---
--- Supports:
---   - Explicit binary path (`opts.bin` or `DARK_LSP_BIN` env var) or custom `opts.cmd`
---   - Automatic detection of this repo's built binary (`target/release/dark-lsp` / `target/debug/dark-lsp`)
---   - Fallback to `dark-lsp` on `$PATH`
---   - Works on Neovim 0.10 and 0.11+ without external plugin dependencies.

local M = {}

local state = {
  configured = false,
  opts = {},
  augroup = nil,
  last_args = {},
}

--- Resolves the repository root containing `editors/nvim/lua/dark_lsp/init.lua`.
local function detect_repo_root()
  local src = debug.getinfo(1, "S").source
  if src:sub(1, 1) == "@" then
    src = src:sub(2)
  end
  -- .../editors/nvim/lua/dark_lsp/init.lua -> 5 parent steps up to repo root.
  return vim.fn.fnamemodify(src, ":p:h:h:h:h:h")
end

--- Resolves the `dark-lsp` command list from user options, `DARK_LSP_BIN`, repo build outputs,
--- or `$PATH`.
--- @param opts table
--- @return string[]|nil cmd, string|nil err
function M.resolve_cmd(opts)
  opts = opts or state.opts or {}

  if type(opts.cmd) == "table" and #opts.cmd > 0 then
    return opts.cmd, nil
  end
  if type(opts.cmd) == "string" and opts.cmd ~= "" then
    return { opts.cmd, "--stdio" }, nil
  end

  local extra_args = opts.args or { "--stdio" }
  local function with_args(bin)
    local cmd = { bin }
    for _, a in ipairs(extra_args) do
      table.insert(cmd, a)
    end
    return cmd
  end

  -- 1. Explicit binary path (`opts.bin` or `DARK_LSP_BIN`).
  local explicit = opts.bin or vim.env.DARK_LSP_BIN
  if explicit and explicit ~= "" then
    local expanded = vim.fn.expand(explicit)
    if vim.fn.executable(expanded) == 1 then
      return with_args(expanded), nil
    end
    return nil, ("dark-lsp binary is not executable: %s"):format(expanded)
  end

  -- 2. Repo build outputs (`target/release/dark-lsp`, `target/debug/dark-lsp`).
  local repo_root = opts.repo_root or detect_repo_root()
  local profile_pref = opts.profile or vim.g.dark_lsp_profile or vim.env.DARK_LSP_PROFILE
  local profiles
  if profile_pref == "debug" then
    profiles = { "debug", "release" }
  elseif profile_pref == "release" then
    profiles = { "release", "debug" }
  else
    -- Prefer whichever built binary is newest, defaulting to release then debug.
    local rel = repo_root .. "/target/release/dark-lsp"
    local dbg = repo_root .. "/target/debug/dark-lsp"
    local rel_ok = vim.fn.executable(rel) == 1
    local dbg_ok = vim.fn.executable(dbg) == 1
    if rel_ok and dbg_ok then
      if vim.fn.getftime(dbg) > vim.fn.getftime(rel) then
        profiles = { "debug", "release" }
      else
        profiles = { "release", "debug" }
      end
    else
      profiles = { "release", "debug" }
    end
  end

  for _, profile in ipairs(profiles) do
    local candidate = repo_root .. "/target/" .. profile .. "/dark-lsp"
    if vim.fn.executable(candidate) == 1 then
      return with_args(candidate), nil
    end
  end

  -- 3. Fallback to `dark-lsp` on `$PATH`.
  if vim.fn.executable("dark-lsp") == 1 then
    return with_args(vim.fn.exepath("dark-lsp")), nil
  end

  return nil, (
    "dark-lsp binary not found. Build it with `cargo build -p dark-lang-lsp --bin dark-lsp` "
    .. "(or run `:DarkLspBuild`), or set `opts.bin` / `DARK_LSP_BIN`."
  )
end

local function find_root_dir(bufnr, markers)
  local name = vim.api.nvim_buf_get_name(bufnr)
  local start = (name ~= "" and vim.fs.dirname(name)) or vim.fn.getcwd()
  if vim.fs.root then
    local root = vim.fs.root(bufnr, markers)
    if root then
      return root
    end
  else
    local found = vim.fs.find(markers, { path = start, upward = true })[1]
    if found then
      return vim.fs.dirname(found)
    end
  end
  return start
end

local function setup_highlights()
  -- Map dark-lsp semantic token types/modifiers cleanly to standard Tree-sitter capture groups
  -- (with `default = true` so the user's active colorscheme controls the exact palette, matching
  -- Rust/tree-sitter highlighting in Catppuccin, TokyoNight, Kanagawa, Gruvbox, RosePine, etc.).
  local links = {
    ["@lsp.type.comment.dil"] = "@comment",
    ["@lsp.type.keyword.dil"] = "@keyword",
    ["@lsp.type.namespace.dil"] = "@module",
    ["@lsp.type.function.dil"] = "@function",
    ["@lsp.type.variable.dil"] = "@variable",
    ["@lsp.type.type.dil"] = "@type",
    ["@lsp.type.label.dil"] = "@label",
    ["@lsp.type.decorator.dil"] = "@attribute",
    ["@lsp.type.number.dil"] = "@number",
    ["@lsp.type.string.dil"] = "@string",
    ["@lsp.type.operator.dil"] = "@operator",
    ["@lsp.type.macro.dil"] = "@function.macro",
    ["@lsp.type.parameter.dil"] = "@variable.parameter",
    ["@lsp.type.property.dil"] = "@property",
    ["@lsp.type.enumMember.dil"] = "@constant",
    ["@lsp.typemod.type.defaultLibrary.dil"] = "@type.builtin",
    ["@lsp.typemod.variable.static.dil"] = "@constant",
    ["@lsp.typemod.function.declaration.dil"] = "@function",
  }
  -- `.dk` (filetype `dark`) shares the exact same token legend as `.dil`.
  local all = {}
  for group, target in pairs(links) do
    all[group] = target
    all[(group:gsub("%.dil$", ".dark"))] = target
  end
  for group, target in pairs(all) do
    vim.api.nvim_set_hl(0, group, { link = target, default = true })
  end
end

local FILETYPES = { "dark", "dil" }

local function is_dark_ft(ft)
  return ft == "dark" or ft == "dil"
end

--- Resolves the Dark standard library root (`opts.lib_dir` or `$DARK_LIB_DIR`), if configured.
local function resolve_lib_dir()
  local dir = state.opts.lib_dir or vim.env.DARK_LIB_DIR
  if dir and dir ~= "" then
    return vim.fn.expand(dir)
  end
  return nil
end

local function open_report_buffer(title, text)
  vim.cmd("botright new")
  local buf = vim.api.nvim_get_current_buf()
  vim.bo[buf].buftype = "nofile"
  vim.bo[buf].bufhidden = "wipe"
  vim.bo[buf].swapfile = false
  vim.bo[buf].filetype = "markdown"
  vim.api.nvim_buf_set_name(buf, title)
  local lines = vim.split(text or "", "\n", { plain = true })
  vim.api.nvim_buf_set_lines(buf, 0, -1, false, lines)
  vim.bo[buf].modifiable = false
end

local function get_client(bufnr)
  local clients = vim.lsp.get_clients({ bufnr = bufnr, name = "dark_lsp" })
  return clients[1]
end

local function exec_command(bufnr, command, title)
  local client = get_client(bufnr)
  if not client then
    vim.notify("dark-lsp is not attached to this buffer", vim.log.levels.WARN)
    return
  end
  local uri = vim.uri_from_bufnr(bufnr)
  client:request("workspace/executeCommand", {
    command = command,
    arguments = { uri },
  }, function(err, result)
    if err then
      vim.notify(("dark-lsp %s failed: %s"):format(command, err.message or vim.inspect(err)), vim.log.levels.ERROR)
      return
    end
    if title and type(result) == "string" then
      open_report_buffer(title, result)
    end
  end, bufnr)
end

local function attach_buffer(bufnr)
  local opts = state.opts
  local cmd, err = M.resolve_cmd(opts)
  if not cmd then
    vim.notify(err, vim.log.levels.WARN)
    return
  end

  local markers = opts.root_markers or { "Cargo.toml", ".git" }
  local root_dir = find_root_dir(bufnr, markers)

  local client_id = vim.lsp.start({
    name = "dark_lsp",
    cmd = cmd,
    root_dir = root_dir,
    capabilities = opts.capabilities or vim.lsp.protocol.make_client_capabilities(),
    init_options = {
      dark = {
        fullChecks = opts.full_checks == true,
        formatOnSave = opts.format_on_save ~= false,
        libDir = resolve_lib_dir(),
      },
    },
    settings = {
      dark = {
        fullChecks = opts.full_checks == true,
        formatOnSave = opts.format_on_save ~= false,
        libDir = resolve_lib_dir(),
      },
    },
    on_attach = function(client, buf)
      if opts.inlay_hints ~= false and vim.lsp.inlay_hint then
        pcall(vim.lsp.inlay_hint.enable, true, { bufnr = buf })
      end
      if opts.codelens ~= false and vim.lsp.codelens and vim.bo[buf].filetype == "dark" then
        if vim.lsp.codelens.enable then
          pcall(vim.lsp.codelens.enable, true, { bufnr = buf })
        else
          -- Neovim < 0.12: refresh lenses by hand.
          vim.api.nvim_create_autocmd({ "BufEnter", "InsertLeave", "BufWritePost" }, {
            buffer = buf,
            callback = function()
              pcall(vim.lsp.codelens.refresh, { bufnr = buf })
            end,
          })
          pcall(vim.lsp.codelens.refresh, { bufnr = buf })
        end
      end
      if opts.autocompletion == true and vim.lsp.completion then
        pcall(vim.lsp.completion.enable, true, client.id, buf, { autotrigger = true })
        -- Neovim's built-in `vim.lsp.completion` only auto-triggers on server `triggerCharacters`
        -- (`.`, `%`, `{`, ...), not when starting a bare word/op on a new line (e.g. `add` inside
        -- `asm.block` or `arith` at statement start). Trigger once on the first letter of a new
        -- op/operand/attribute token when the popup menu is not already visible.
        local comp_group = vim.api.nvim_create_augroup("dark_lsp_complete_" .. buf, { clear = true })
        vim.api.nvim_create_autocmd("TextChangedI", {
          group = comp_group,
          buffer = buf,
          callback = function()
            if vim.fn.pumvisible() ~= 0 then
              return
            end
            local col = vim.api.nvim_win_get_cursor(0)[2]
            local before = vim.api.nvim_get_current_line():sub(1, col)
            -- Skip line comments and inside string literals.
            if before:find("//", 1, true) then
              return
            end
            -- Dark: trigger on `@attr`, `#directive`, `.member` / `.tag` as you type the first letter.
            if vim.bo[buf].filetype == "dark" then
              if before:match("[@#]%a*$") or before:match("%.%a*$") then
                vim.lsp.completion.get()
                return
              end
            end
            local _, quotes = before:gsub('"', "")
            if quotes % 2 == 1 then
              return
            end
            if
              before:match("^%s*%a$")
              or before:match("^%s*[%w_.]+:%s*%a$")
              or before:match("=%s*%a$")
              or before:match("[,({]%s*%a$")
              or before:match("^%s*[%w_.]+%s+%a$")
            then
              vim.lsp.completion.get()
            end
          end,
        })
      end
      if type(opts.on_attach) == "function" then
        opts.on_attach(client, buf)
      end
    end,
  }, {
    bufnr = bufnr,
  })

  return client_id
end

--- The `dark` compiler driver: `opts.dark_bin`, `$DARK_BIN`, the repo's `target/{release,debug}/dark`, or
--- `dark` on `$PATH`; as a last resort `cargo run` from the repo root.
--- @return string[] cmd prefix, string|nil cwd
local function dark_command()
  local explicit = state.opts.dark_bin or vim.env.DARK_BIN
  if explicit and explicit ~= "" then
    return { vim.fn.expand(explicit) }, nil
  end
  local root = detect_repo_root()
  for _, profile in ipairs({ "release", "debug" }) do
    local bin = root .. "/target/" .. profile .. "/dark"
    if vim.fn.executable(bin) == 1 then
      return { bin }, nil
    end
  end
  if vim.fn.executable("dark") == 1 then
    return { "dark" }, nil
  end
  return { "cargo", "run", "-q", "-p", "dark-lang-cli", "--" }, root
end

--- The stdlib folder to hand the compiler (`core/` + `std/`): the configured one, else the repo's.
local function compiler_lib_dir()
  local dir = resolve_lib_dir()
  if dir then
    return dir
  end
  local repo = detect_repo_root() .. "/crates/frontend/src/stdlib"
  if vim.fn.isdirectory(repo) == 1 then
    return repo
  end
  return nil
end

--- `--run fn --arg a --arg b`: the compiler takes each argument of the called function as its own `--arg`
--- (integers and floats).
local function run_args(fn, values)
  local args = { "--run", fn }
  for _, v in ipairs(values) do
    vim.list_extend(args, { "--arg", v })
  end
  return args
end

--- Runs `args` (after the compiler driver and the file) in a terminal split at the bottom.
local function run_dark(file, args)
  local cmd, cwd = dark_command()
  cmd = vim.list_extend(vim.deepcopy(cmd), { file })
  local lib = compiler_lib_dir()
  if lib then
    vim.list_extend(cmd, { "--lib-dir", lib })
  end
  vim.list_extend(cmd, args)
  vim.cmd("botright 14new")
  if vim.fn.has("nvim-0.11") == 1 then
    vim.fn.jobstart(cmd, { term = true, cwd = cwd })
  else
    vim.fn.termopen(cmd, { cwd = cwd })
  end
  vim.cmd("normal! G")
end

--- Code-lens commands run by the client (the server returns them in lenses but does not advertise them).
local function register_lens_commands()
  -- `▶ Run` on a `main` with parameters asks for their values (numbers, space separated) and remembers them.
  vim.lsp.commands["dark.run"] = function(command)
    local uri, fn, params = command.arguments[1], command.arguments[2], command.arguments[3] or {}
    local file = vim.uri_to_fname(uri)
    if #params == 0 then
      run_dark(file, { "--run", fn })
      return
    end
    local key = file .. "::" .. fn
    vim.ui.input({
      prompt = ("%s(%s) arguments: "):format(fn, table.concat(params, ", ")),
      default = state.last_args[key] or "",
    }, function(input)
      if input == nil then
        return
      end
      state.last_args[key] = input
      run_dark(file, run_args(fn, vim.split(input, "%s+", { trimempty = true })))
    end)
  end
  vim.lsp.commands["dark.doctest"] = function(command)
    local uri, name = command.arguments[1], command.arguments[2]
    run_dark(vim.uri_to_fname(uri), { "--doctest", "--doctest-filter", name })
  end
  local function at_position(command, action)
    local uri, pos = command.arguments[1], command.arguments[2]
    local buf = vim.uri_to_bufnr(uri)
    vim.api.nvim_set_current_buf(buf)
    vim.api.nvim_win_set_cursor(0, { pos.line + 1, pos.character })
    action()
  end
  vim.lsp.commands["dark.showReferences"] = function(command)
    at_position(command, function()
      vim.lsp.buf.references()
    end)
  end
  vim.lsp.commands["dark.showImplementations"] = function(command)
    at_position(command, function()
      vim.lsp.buf.implementation()
    end)
  end
end

local function register_commands()
  register_lens_commands()
  -- `:DarkRun`, `:DarkRun add 7 8`, `:DarkRun 40 2` (a leading number means `main`'s arguments).
  vim.api.nvim_create_user_command("DarkRun", function(cmd_opts)
    local words = cmd_opts.fargs
    local fn = "main"
    if words[1] and not words[1]:match("^%-?[%d.]") then
      fn = table.remove(words, 1)
    end
    run_dark(vim.api.nvim_buf_get_name(0), run_args(fn, words))
  end, {
    nargs = "*",
    desc = "Run `main` (or the named function) of the current .dk file; trailing numbers are passed as --arg",
  })
  vim.api.nvim_create_user_command("DarkCodeLens", function()
    vim.lsp.codelens.run()
  end, { desc = "Run the code lens under the cursor (▶ Run, references, ...)" })
  vim.api.nvim_create_user_command("DarkLspInfo", function()
    local bufnr = vim.api.nvim_get_current_buf()
    local cmd, err = M.resolve_cmd(state.opts)
    local client = get_client(bufnr)
    local lines = {
      "dark-lsp status:",
      "  resolved cmd : " .. (cmd and table.concat(cmd, " ") or ("<missing: " .. tostring(err) .. ">")),
      "  attached     : " .. (client and ("yes (client id " .. client.id .. ")") or "no"),
      "  root_dir     : " .. (client and tostring(client.config.root_dir) or "<none>"),
      "  filetype     : " .. vim.bo[bufnr].filetype,
      "  lib_dir      : " .. tostring(resolve_lib_dir() or "<auto-detect>"),
      "  full_checks  : " .. tostring(state.opts.full_checks == true),
      "  format_on_save: " .. tostring(state.opts.format_on_save ~= false),
    }
    vim.notify(table.concat(lines, "\n"), vim.log.levels.INFO)
  end, { desc = "Show dark-lsp binary path and connection info" })

  vim.api.nvim_create_user_command("DarkLspRestart", function(cmd_opts)
    local arg = cmd_opts.args
    if arg == "debug" or arg == "release" then
      state.opts.profile = arg
      vim.g.dark_lsp_profile = arg
    elseif arg ~= "" then
      vim.notify("DarkLspRestart: expected `debug` or `release`, got `" .. arg .. "`", vim.log.levels.ERROR)
      return
    end
    for _, client in ipairs(vim.lsp.get_clients({ name = "dark_lsp" })) do
      client:stop(true)
    end
    vim.defer_fn(function()
      for _, bufnr in ipairs(vim.api.nvim_list_bufs()) do
        if vim.api.nvim_buf_is_loaded(bufnr) and is_dark_ft(vim.bo[bufnr].filetype) then
          attach_buffer(bufnr)
        end
      end
      local cmd = M.resolve_cmd(state.opts)
      if cmd then
        vim.notify("dark-lsp restarted: " .. cmd[1], vim.log.levels.INFO)
      end
    end, 150)
  end, {
    nargs = "?",
    complete = function()
      return { "debug", "release" }
    end,
    desc = "Restart dark-lsp on all open .dk / .dil buffers (optionally `debug` or `release`)",
  })

  vim.api.nvim_create_user_command("DarkLspBuild", function(cmd_opts)
    local profile = (cmd_opts.args ~= "" and cmd_opts.args) or state.opts.profile or "debug"
    local repo_root = state.opts.repo_root or detect_repo_root()
    local args = { "cargo", "build", "-p", "dark-lang-lsp", "--bin", "dark-lsp" }
    if profile == "release" then
      table.insert(args, "--release")
    end
    vim.notify("Building dark-lsp (" .. profile .. ")...", vim.log.levels.INFO)
    vim.system(args, { cwd = repo_root, text = true }, function(res)
      vim.schedule(function()
        if res.code ~= 0 then
          vim.notify("dark-lsp build failed:\n" .. (res.stderr or ""), vim.log.levels.ERROR)
          return
        end
        state.opts.profile = profile
        vim.notify("dark-lsp (" .. profile .. ") built successfully; restarting...", vim.log.levels.INFO)
        vim.cmd("DarkLspRestart")
      end)
    end)
  end, {
    nargs = "?",
    complete = function()
      return { "debug", "release" }
    end,
    desc = "Build dark-lsp (debug or release) and restart",
  })

  vim.api.nvim_create_user_command("DarkLspExplainOwnership", function()
    exec_command(vim.api.nvim_get_current_buf(), "dark.explainOwnership", "DIL: Explain Ownership")
  end, { desc = "Run dark.explainOwnership on the current .dil buffer" })

  vim.api.nvim_create_user_command("DarkLspAuditOwnership", function()
    exec_command(vim.api.nvim_get_current_buf(), "dark.auditOwnership", "DIL: Audit Ownership")
  end, { desc = "Run dark.auditOwnership on the current .dil buffer" })

  vim.api.nvim_create_user_command("DarkExpand", function()
    -- Opens `.dark/expansions.dk` at the `Code` expansion of the call under the cursor.
    local bufnr = vim.api.nvim_get_current_buf()
    local client = get_client(bufnr)
    if not client then
      vim.notify("dark-lsp is not attached to this buffer", vim.log.levels.WARN)
      return
    end
    local pos = vim.api.nvim_win_get_cursor(0)
    local params = vim.lsp.util.make_range_params(0, client.offset_encoding)
    client:request("textDocument/codeAction", { textDocument = params.textDocument, range = params.range, context = { diagnostics = {} } }, function(err, actions)
      local act
      for _, a in ipairs(actions or {}) do
        if a.command and a.command.command == "dark.showExpansion" then act = a.command break end
      end
      if err or not act then
        vim.notify("No Code expansion under the cursor", vim.log.levels.INFO)
        return
      end
      client:exec_cmd(act, { bufnr = bufnr })
    end, bufnr)
  end, { desc = "Open the generated Code expansion of the call under the cursor" })

  vim.api.nvim_create_user_command("DarkLspFormatCanonical", function()
    exec_command(vim.api.nvim_get_current_buf(), "dark.formatCanonical", nil)
  end, { desc = "Format current .dil buffer canonically via compiler dumper" })
end

--- Configures and enables `dark-lsp` for `.dk` (Dark) and `.dil` (DIL) files.
---
--- Options (`opts`):
--- - `bin` (`string?`): Explicit path to the `dark-lsp` executable (overrides `DARK_LSP_BIN` & auto-detect).
--- - `cmd` (`string[]|string?`): Full command override (e.g. `{ "/path/to/dark-lsp", "--stdio" }`).
--- - `profile` (`"debug"|"release"|nil`): Preferred Cargo build profile when auto-detecting from `target/`.
--- - `repo_root` (`string?`): Path to the `dark-lang` workspace root (auto-detected by default).
--- - `lib_dir` (`string?`): Dark stdlib root containing `std/` (default: `$DARK_LIB_DIR`, else auto-detected).
--- - `full_checks` (`boolean?`): Enable full `STANDARD` verification pipeline (default `false`).
--- - `format_on_save` (`boolean?`): Auto-format `.dk` / `.dil` buffers on save via `dark-lsp` (default `true`).
--- - `inlay_hints` (`boolean?`): Auto-enable LSP inlay hints on attach (default `true`).
--- - `codelens` (`boolean?`): Show code lenses (`▶ Run`, reference counts) in `.dk` buffers (default `true`).
--- - `dark_bin` (`string?`): The `dark` compiler driver used by `▶ Run` / `:DarkRun` (default: `$DARK_BIN`, repo build, `$PATH`, else `cargo run`).
--- - `root_markers` (`string[]?`): Workspace root markers (default `{ "Cargo.toml", ".git" }`).
--- - `capabilities` (`table?`): Custom LSP client capabilities (e.g. from `blink.cmp` / `cmp_nvim_lsp`).
--- - `on_attach` (`fun(client, bufnr)?`): Callback invoked when `dark-lsp` attaches to a buffer.
function M.setup(opts)
  state.opts = vim.tbl_deep_extend("force", {}, opts or {})
  state.configured = true

  vim.filetype.add({ extension = { dil = "dil", dk = "dark" } })
  setup_highlights()
  register_commands()

  if state.augroup then
    vim.api.nvim_del_augroup_by_id(state.augroup)
  end
  state.augroup = vim.api.nvim_create_augroup("dark_lsp", { clear = true })

  vim.api.nvim_create_autocmd("ColorScheme", {
    group = state.augroup,
    callback = setup_highlights,
  })

  vim.api.nvim_create_autocmd("FileType", {
    group = state.augroup,
    pattern = FILETYPES,
    callback = function(ev)
      attach_buffer(ev.buf)
    end,
  })

  vim.api.nvim_create_autocmd("BufWritePre", {
    group = state.augroup,
    pattern = { "*.dk", "*.dil" },
    callback = function(ev)
      if state.opts.format_on_save == false then
        return
      end
      if not get_client(ev.buf) then
        return
      end
      vim.lsp.buf.format({
        bufnr = ev.buf,
        async = false,
        filter = function(c)
          return c.name == "dark_lsp"
        end,
      })
    end,
  })

  -- Attach immediately to any already-open `.dk` / `.dil` buffers.
  for _, bufnr in ipairs(vim.api.nvim_list_bufs()) do
    if vim.api.nvim_buf_is_loaded(bufnr) and is_dark_ft(vim.bo[bufnr].filetype) then
      attach_buffer(bufnr)
    end
  end
end

function M.is_configured()
  return state.configured
end

return M
