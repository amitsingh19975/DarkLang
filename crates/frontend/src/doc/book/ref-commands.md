# Commands

## Projects

A folder with `main.dk` builds without any configuration. A `build.dk` describes anything more, see [build.dk](project-build.html).

| Command | Does |
|---|---|
| `dark new NAME` | makes a project, `--lib` a library |
| `dark init [DIR]` | sets up an existing folder |
| `dark build [TARGET]` | compiles |
| `dark run [TARGET] -- args` | builds and runs |
| `dark check` | type-checks, without building or running |
| `dark test` | runs tests, `--skip-slow` leaves out slow ones |
| `dark fmt [FILES]` | formats |
| `dark doc` | writes and opens the documentation |
| `dark debug [TARGET]` | the debugger, `--dap` serves an editor |
| `dark add NAME` | adds a dependency: `--path`, `--git` (with `--tag`, `--branch` or `--commit`) or `--version` |
| `dark publish` | publishes a package: `--registry DIR --version X.Y.Z` |

A `build.dk` may add commands of its own, which `dark --help` lists.

## Building options

`build`, `run` and `test` take these.

| Option | Meaning |
|---|---|
| `--release`, `--mode debug\|release\|profile\|test` | build profile |
| `--opt none\|size\|speed` | what to optimise for |
| `--safety auto\|on\|off` | run-time safety checks |
| `--verify contracts\|all\|off` | which functions are proved (those with a contract by default) |
| `--verify-unused` | prove the functions nothing calls too |
| `--contracts check\|off` | whether contracts are checked as the program runs (`check` by default) |
| `--verify-report` | print what the proofs rely on without proving it |
| `--unproven ignore\|warn\|error` | what to do about an `assert` that cannot be shown to always hold (`ignore` by default) |
| `--check-elim[=trap]` | delete the checks that cannot fail; `trap` keeps them and panics naming the prover if one does (experimental) |
| `--fast-math fast\|none\|nnan,nsz,...` | floating point freedoms |
| `--target TRIPLE` | cross compile, such as `aarch64-macos` or `x86_64-linux-musl` |
| `--cpu NAME` | `native`, `apple-m4`, `x86-64-v3` |
| `--lto none\|thin\|full` | link-time optimisation |
| `--debug-info none\|line-tables\|full`, `--strip` | debug information |
| `--linker system\|lld\|mold\|...`, `-l LIB`, `--link-arg ARG`, `--sysroot DIR` | linking |
| `-D NAME=VALUE` | define a compile-time constant |
| `--lib std\|core\|none` | how much of the library is there implicitly |
| `-o FILE` | where to write the result |

## Formatting

`dark fmt --check` reports, `--diff` shows the changes, `--stdout` prints. `--indent N`, `--max-width N` and `--tabs` set the style.

## A single file

```bash
dark file.dk --run main
```

```bash
dark file.dk -o program
```

| Option | Meaning |
|---|---|
| `--run NAME`, `--arg VALUE` | run a function in the VM and print its result after the program's output |
| `--check` | check the program |
| `--test`, `--test-filter NAME` | run its `#[test]` functions |
| `--doctest`, `--check-docs`, `--doc DIR` | [documentation](book-docs.html) |
| `-o FILE`, `--emit-dylib`, `--emit-header`, `--emit-obj` | build a program, a library, a C header or an object file |
| `--emit-llvm`, `--emit-asm` | look at what is generated |
| `--release` | optimise, without safety checks on `assert` |
| `--safety-checks`, `--no-safety-checks` | turn the checks on or off |
| `--fail-on-leaks` | fail when memory is never freed |
| `--check-memory` | check every load and store in the VM |
| `--no-jit`, `--jit-eager` | interpret only, or compile at once |
| `--debug` | the terminal debugger |
| `--diff` | run in the VM and natively, and compare |
| `--gpu TRIPLE` | the GPU to build for |
| `--timing` | where compile time went |

## Editor support

`dark-lsp` is the language server, for `.dk` and `.dil` files: errors with fixes, completion, hover, go to definition, rename, formatting and more. A Neovim plugin is in `editors/nvim`.

```bash
cargo build -p dark-lang-lsp --bin dark-lsp
```

## The intermediate form

`dark dil file.dil` compiles, checks and runs DIL, the compiler's intermediate language. `dark file.dk --dump-ir` shows the DIL a program becomes.
