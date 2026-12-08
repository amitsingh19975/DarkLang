# C++ Interop Examples (`use @cpp(...)`)

Imports C++20 headers directly through Dark's Clang C++ AST shim — supporting namespaces, overloaded free functions (via Dark's native overloading + Itanium mangled symbols), standard-layout structs with direct fields, non-trivial classes (`create`/`new`/`init`/`delete`/`destroy` + automatic RAII `@drop`), virtual inheritance, `const T&`/`T&` references, `enum class`, explicit template instantiations (`instantiate = [...]`), `noexcept`-aware exception handling (`exceptions = true`), and automatic container traits (`len`, `isEmpty`, `asSlice`, `asStr`, `fromStr`, `Index`, `Shaped` for `for x in v`, `View(Slice(T))`, and `View(str)`).

## C++20 STL (`stl_vector_demo.dk`)

Instantiates real `std::vector<int>` and `std::string` from `<vector>` and `<string>` on the stack (`create()` / `fromStr()`), mutates elements with `v[1] = 25`, iterates natively with `for x in v`, passes C++ containers zero-copy into pure Dark functions via `View(Slice(i32))` and `View(str)`, and automatically runs `~std::vector<int>()` and `~std::string()` via `@drop`.

```sh
cargo run --bin dark -- examples/cpp_interop/stl_vector_demo.dk --run main
```

Expected result: `94` (`65` from `std::vector<int>` + `29` from `std::string`).
