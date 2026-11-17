# A program of several files

`main.dil` calls a library, `shapes`, that is not in the file. `shapes.dil` is the library: two classes with a virtual method, each a constant table of function pointers (see `../vtable.dil`).

From the root of the repository (`cargo build -p dark-lang-cli` first; the binary is `target/debug/dark`):

```sh
# the library as a source file: it joins the program as `module shapes { … }`
dark examples/dil/imports/main.dil --import shapes=examples/dil/imports/shapes.dil --run main --arg 3 --arg 4

# the library as a `.dilm` file: only what the program reaches is read (`unused` is not)
dark examples/dil/imports/shapes.dil --check --emit-dilm shapes.dilm
dark examples/dil/imports/main.dil --import shapes=shapes.dilm --run main --arg 3 --arg 4

# see the program the two files make
dark examples/dil/imports/main.dil --import shapes=shapes.dilm --check --dump-ir
```

Each prints `main([Int(3), Int(4)]) = Int(21)`: a 3x3 square (9) and a 3x4 rectangle (12). Add `--no-jit` to run only in the VM, leave it off to let the JIT take what is hot, or add `--diff` to run the VM and the JIT and compare every value.
