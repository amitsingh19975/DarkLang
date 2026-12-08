# C++ Interop Examples (`use @cpp(...)`)

Imports C++20 headers directly through Dark's Clang C++ AST shim — supporting namespaces, overloaded free functions (via Dark's native overloading + Itanium mangled symbols), standard-layout structs with direct fields, non-trivial classes (`new`/`init`/`delete`/`destroy`), virtual inheritance, `const T&`/`T&` references, `enum class`, and explicit template instantiations (`instantiate = [...]`).

## C++20 STL (`stl_vector_demo.dk`)

Instantiates real `std::vector<int>` and `std::string` from `<vector>` and `<string>`, mutates elements through `at(i).*`, prints `s.c_str()` via `stdio.h`, and cleans up with `defer v.delete()`.

```sh
cargo run --bin dark -- examples/cpp_interop/stl_vector_demo.dk --run main
```

Expected result: `94` (`65` from `std::vector<int>` + `29` from `std::string::size()`).
