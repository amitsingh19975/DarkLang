window.DARK_SRC_FILE = {
  "module": "std.os",
  "file": "std/os.dk",
  "docHref": "std_os.html",
  "lines": [
    "<span class=\"tok-cmt\">//! Safe, ownership-tracked operating system primitives for Dark.</span>",
    "<span class=\"tok-cmt\">//!</span>",
    "<span class=\"tok-cmt\">//! `std.os` reimagines POSIX/Win32 system interfaces for Dark:</span>",
    "<span class=\"tok-cmt\">//! - Structured `Result(T, OsError)` errors instead of ambient thread-local `errno` (`std.os.error`).</span>",
    "<span class=\"tok-cmt\">//! - Linear `@drop(.explicit)` `OwnedFd` handles and non-owning `BorrowedFd` views instead of raw integer fds (`std.os.fd`).</span>",
    "<span class=\"tok-cmt\">//! - Slice-based I/O (`read`, `write`, `writeAll`, `writev`, `pread`, `pwrite`) with automatic `EINTR` retry and zero raw `Ptr` exposure.</span>",
    "<span class=\"tok-cmt\">//! - `O_CLOEXEC` / `FD_CLOEXEC` enabled by default and interior-NUL path validation (`std.os.fs`).</span>",
    "<span class=\"tok-cmt\">//!</span>",
    "<span class=\"tok-cmt\">//! For direct `@unsafe` access to host C/Win32 ABI bindings, import `std.os.raw` explicitly.</span>",
    "",
    "<span class=\"tok-kw\">use</span>.export std.os.error",
    "<span class=\"tok-kw\">use</span>.export std.os.fd",
    "<span class=\"tok-kw\">use</span>.export std.os.fs"
  ]
};
