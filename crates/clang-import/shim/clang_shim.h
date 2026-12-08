#ifndef DARK_CLANG_SHIM_H
#define DARK_CLANG_SHIM_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct DarkClangResult {
    /// Non-zero on success, 0 on error.
    int ok;
    /// Heap-allocated UTF-8 JSON payload (on success) or error message (on failure).
    /// Must be freed with `dark_clang_free_result`.
    char *data;
    size_t len;
} DarkClangResult;

/// Parses `code` (a virtual translation unit, e.g. `#include <stdio.h>`) with `argc`/`argv`
/// Clang driver flags and returns a JSON description of all C/ObjC/C++ records, enums,
/// typedefs, functions, globals, and preprocessor macros extracted from Clang's AST & Preprocessor.
DarkClangResult dark_clang_import(
    const char *filename,
    const char *code,
    size_t code_len,
    const char *const *argv,
    size_t argc
);

/// Frees the buffer returned in `DarkClangResult.data`.
void dark_clang_free_result(DarkClangResult res);

#ifdef __cplusplus
}
#endif

#endif
