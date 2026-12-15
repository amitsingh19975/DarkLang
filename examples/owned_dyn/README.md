# `OwnedDyn` (Swift-style SBO Existential Container) Example

Demonstrates `std.any.OwnedDyn(Tr)` — a fixed-size owning dynamic trait container with 24-byte (3-word) Small-Buffer Optimization:

- **Inline SBO (`<= 24B`)**: `Rect` (16B), `Square` (8B), and `UnitDot` (0B ZST) live inline with zero heap allocation.
- **Automatic heap spill (`> 24B`)**: `Mesh` (48B) spills onto `context.allocator` and runs its `@drop` destructor automatically when dropped.
- **In-place mutation**: `inout self` trait methods (`scale`) mutate inline and spilled values directly in place.
- **Heterogeneous collections & `fn.thin` factories**: `Vec(OwnedDyn(Shape))` and `fn.thin(i64, Ptr(i64)) -> OwnedDyn(Shape)`.
- **Zero-cost borrowing & downcasting**: implicit `View(Dyn(Shape))` coercion for `in`/`inout Dyn(Shape)` parameters, `.borrow() -> Dyn(Shape)`, `.is(T)`, `.get(T)`, and `.take(T)`.

## Run

```sh
cd examples/owned_dyn && dark run
```
