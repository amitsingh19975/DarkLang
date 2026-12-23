# Modules and packages

## Importing

Apart from the prelude, nothing is imported for you.

```text
use std.io.{ println }          // selected names
use geom                        // every public name of a module
thread :: use std.thread        // a module under a name: thread.spawn
```

A declaration is visible outside its file unless it is marked `@private`.

## Packages

```bash
dark add mathlib --path ../mathlib
```

```bash
dark add colors --git https://example.com/colors.git
```

A dependency is recorded in `build.dk`, or in `pkg.dk` for a library. A package may only link native code when the root `build.dk` grants it permission.
