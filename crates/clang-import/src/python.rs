//! Python 3 interop (`use @python(...)`) backed by embedded CPython (`libpython3`).
//!
//! Supports:
//! - Importing installed Python modules (`use @python("math")`, `use @python("numpy")`)
//! - Importing local `.py` files (`use @python("stats.py")`) with automatic typed wrappers extracted via Python `ast`
//! - Inline Python snippets (`use @python(code = "def add(a: int, b: int) -> int: ...")`)
//! - Automatic reference counting (`PyObj` with `@drop` -> `Py_DECREF` + `.retain()` -> `Py_INCREF`)
//! - Zero-copy CPython buffer protocol (`PyBuffer` with `@drop` -> `PyBuffer_Release`, `asBytes()`, `asF64Slice()`, `asI64Slice()`)
//! - Python exception propagation into Dark `Result(T, str)`.

use std::collections::hash_map::DefaultHasher;
use std::fmt::Write as _;
use std::hash::{Hash, Hasher};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::OnceLock;

use serde::Deserialize;

use crate::emit::{escape_dark_str, is_valid_ident, sanitize_ident};
use crate::{CImportSpec, detect_sysroot};

#[derive(Clone, Debug)]
struct PythonConfig {
    include_dir: String,
    lib_path: String,
}

fn detect_python_config() -> Result<&'static PythonConfig, String> {
    static PY_CFG: OnceLock<Result<PythonConfig, String>> = OnceLock::new();
    PY_CFG
        .get_or_init(|| {
            let py_bin = std::env::var("DARK_PYTHON_BIN")
                .ok()
                .filter(|s| !s.is_empty())
                .unwrap_or_else(|| "python3".to_owned());
            let script = r#"
import json, os, sysconfig
inc = sysconfig.get_path('include') or ''
libdir = sysconfig.get_config_var('LIBDIR') or ''
ldlib = sysconfig.get_config_var('LDLIBRARY') or ''
fw = sysconfig.get_config_var('PYTHONFRAMEWORKPREFIX') or ''
cands = []
if fw and ldlib:
    cands.append(os.path.join(fw, ldlib))
if libdir and ldlib:
    cands.append(os.path.join(libdir, ldlib))
lib = next((p for p in cands if p and os.path.exists(p)), cands[0] if cands else '')
print(json.dumps({"include_dir": inc, "lib_path": lib}))
"#;
            let out = Command::new(&py_bin)
                .args(["-I", "-c"])
                .arg(script)
                .output()
                .map_err(|e| format!("failed to run `{py_bin}` to probe CPython config: {e}"))?;
            if !out.status.success() {
                return Err(format!(
                    "`{py_bin}` failed to probe CPython config:\n{}",
                    String::from_utf8_lossy(&out.stderr)
                ));
            }
            #[derive(Deserialize)]
            struct Raw {
                include_dir: String,
                lib_path: String,
            }
            let raw: Raw = serde_json::from_slice(&out.stdout)
                .map_err(|e| format!("failed to parse CPython config JSON: {e}"))?;
            if raw.include_dir.is_empty() || !Path::new(&raw.include_dir).join("Python.h").exists() {
                return Err(format!(
                    "CPython headers (`Python.h`) not found in `{}`",
                    raw.include_dir
                ));
            }
            if raw.lib_path.is_empty() || !Path::new(&raw.lib_path).exists() {
                return Err(format!(
                    "CPython shared library not found at `{}`",
                    raw.lib_path
                ));
            }
            Ok(PythonConfig {
                include_dir: raw.include_dir,
                lib_path: raw.lib_path,
            })
        })
        .as_ref()
        .map_err(Clone::clone)
}

#[derive(Clone, Debug, Deserialize)]
struct PyFnSig {
    name: String,
    params: Vec<PyParamSig>,
    ret: String,
}

#[derive(Clone, Debug, Deserialize)]
struct PyParamSig {
    name: String,
    ty: String,
}

/// Uses Python's own `ast` module to extract top-level function names and PEP-484 annotations
/// from a `.py` file or inline Python snippet.
fn inspect_python_source_sigs(py_source: &str) -> Vec<PyFnSig> {
    let py_bin = std::env::var("DARK_PYTHON_BIN")
        .ok()
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "python3".to_owned());
    let script = r#"
import ast, json, sys
src = sys.stdin.read()
try:
    tree = ast.parse(src)
except SyntaxError:
    print("[]")
    sys.exit(0)
def norm(ann):
    if ann is None: return "obj"
    if isinstance(ann, ast.Name):
        if ann.id in ("int", "float", "bool", "str", "None"): return ann.id
    if isinstance(ann, ast.Constant) and ann.value is None:
        return "None"
    return "obj"
out = []
for node in tree.body:
    if isinstance(node, ast.FunctionDef) and not node.name.startswith("_"):
        if node.args.vararg or node.args.kwarg or node.args.kwonlyargs:
            continue
        ps = [{"name": a.arg, "ty": norm(a.annotation)} for a in node.args.args]
        out.append({"name": node.name, "params": ps, "ret": norm(node.returns)})
print(json.dumps(out))
"#;
    let Ok(mut child) = Command::new(&py_bin)
        .args(["-I", "-c"])
        .arg(script)
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::null())
        .spawn()
    else {
        return Vec::new();
    };
    if let Some(mut stdin) = child.stdin.take() {
        use std::io::Write;
        let _ = stdin.write_all(py_source.as_bytes());
    }
    let Ok(out) = child.wait_with_output() else {
        return Vec::new();
    };
    if !out.status.success() {
        return Vec::new();
    }
    serde_json::from_slice(&out.stdout).unwrap_or_default()
}

fn is_safe_item(spec: &CImportSpec, names: &[&str]) -> bool {
    if spec.safe_all {
        return true;
    }
    names.iter().any(|n| spec.safe_fns.iter().any(|s| s == n))
}

fn escape_c_str(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c => out.push(c),
        }
    }
    out
}

/// Emits a complete Dark module backed by embedded CPython (`use @python(...)`).
pub fn emit_python_module(spec: &CImportSpec) -> Result<String, String> {
    let cfg = detect_python_config()?;

    // Determine target: inline Python snippet, local `.py` file, or importable Python module name.
    let mut py_inline_code: Option<String> = spec
        .inline_header
        .clone()
        .filter(|s| !s.trim().is_empty());
    let mut py_file_dir: Option<String> = None;
    let mut py_mod_name: String = spec
        .swift_module
        .clone()
        .unwrap_or_else(|| "builtins".to_owned());
    let mut extracted_sigs: Vec<PyFnSig> = Vec::new();

    if let Some(first) = spec.headers.first() {
        if first.ends_with(".py") {
            let p = PathBuf::from(first);
            let resolved = if p.exists() {
                p
            } else {
                spec.include_dirs
                    .iter()
                    .map(|d| Path::new(d).join(first))
                    .chain(crate::default_search_dirs().into_iter().map(|d| d.join(first)))
                    .find(|cand| cand.exists())
                    .ok_or_else(|| format!("Python file `{first}` not found"))?
            };
            let canonical = std::fs::canonicalize(&resolved).unwrap_or(resolved);
            let src = std::fs::read_to_string(&canonical)
                .map_err(|e| format!("failed to read `{}`: {e}", canonical.display()))?;
            extracted_sigs = inspect_python_source_sigs(&src);
            if let Some(parent) = canonical.parent() {
                py_file_dir = Some(parent.to_string_lossy().into_owned());
            }
            py_mod_name = canonical
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("dark_py_mod")
                .to_owned();
            // Embed the source directly when using inline execution or load via sys.path.
            if py_inline_code.is_none() {
                py_inline_code = Some(src);
            }
        } else {
            py_mod_name = first.clone();
        }
    } else if let Some(ref code) = py_inline_code {
        extracted_sigs = inspect_python_source_sigs(code);
        if spec.swift_module.is_none() {
            py_mod_name = "__dark_inline_py__".to_owned();
        }
    }

    let mut mod_hasher = DefaultHasher::new();
    py_mod_name.hash(&mut mod_hasher);
    py_inline_code.hash(&mut mod_hasher);
    py_file_dir.hash(&mut mod_hasher);
    spec.catch_exceptions.hash(&mut mod_hasher);
    let mod_hash = mod_hasher.finish();
    let sym_pfx = format!("__dark_py_{:012x}", mod_hash & 0xffff_ffff_ffff);

    // Build CPython C bridge compiled to cached `.bc` bitcode.
    let c_mod_name = escape_c_str(&py_mod_name);
    let c_sys_dir = py_file_dir.as_deref().map(escape_c_str);
    let c_inline_src = py_inline_code.as_deref().map(escape_c_str);

    let mut c_src = String::with_capacity(8192);
    c_src.push_str("#define PY_SSIZE_T_CLEAN\n#include <Python.h>\n#include <stdbool.h>\n#include <stddef.h>\n#include <stdint.h>\n#include <stdio.h>\n#include <stdlib.h>\n#include <string.h>\n\n");
    c_src.push_str("static _Thread_local char __dark_py_err_buf[1024];\n");
    c_src.push_str("static PyObject *__dark_py_cached_mod = NULL;\n\n");
    c_src.push_str(
        r#"static void __dark_py_ensure_init(void) {
    if (!Py_IsInitialized()) {
        Py_InitializeEx(0);
    }
}

static void __dark_py_capture_err(const char *fallback) {
    if (!PyErr_Occurred()) {
        snprintf(__dark_py_err_buf, sizeof(__dark_py_err_buf), "%s", fallback ? fallback : "Python error");
        return;
    }
    PyObject *ptype = NULL, *pvalue = NULL, *ptrace = NULL;
    PyErr_Fetch(&ptype, &pvalue, &ptrace);
    PyErr_NormalizeException(&ptype, &pvalue, &ptrace);
    const char *msg = NULL;
    PyObject *s = NULL;
    if (pvalue) {
        s = PyObject_Str(pvalue);
        if (s) msg = PyUnicode_AsUTF8(s);
    }
    if (!msg && ptype) {
        Py_XDECREF(s);
        s = PyObject_Str(ptype);
        if (s) msg = PyUnicode_AsUTF8(s);
    }
    snprintf(__dark_py_err_buf, sizeof(__dark_py_err_buf), "%s", msg ? msg : (fallback ? fallback : "Python exception"));
    Py_XDECREF(s);
    Py_XDECREF(ptype);
    Py_XDECREF(pvalue);
    Py_XDECREF(ptrace);
}

static __attribute__((noreturn)) void __dark_py_abort(const char *label) {
    __dark_py_capture_err(label);
    fprintf(stderr, "dark: uncaught Python exception in %s: %s\n", label, __dark_py_err_buf);
    abort();
}
"#,
    );

    // Module loader helper
    c_src.push_str("static PyObject *__dark_py_load_mod(void) {\n    __dark_py_ensure_init();\n    if (__dark_py_cached_mod) {\n        Py_INCREF(__dark_py_cached_mod);\n        return __dark_py_cached_mod;\n    }\n");
    if let Some(dir) = &c_sys_dir {
        let _ = writeln!(
            c_src,
            "    PyObject *sys_path = PySys_GetObject(\"path\");\n    if (sys_path) {{ PyObject *pdir = PyUnicode_FromString(\"{dir}\"); if (pdir) {{ PyList_Insert(sys_path, 0, pdir); Py_DECREF(pdir); }} }}"
        );
    }
    if let Some(code) = &c_inline_src {
        let _ = writeln!(
            c_src,
            "    PyObject *mod = PyModule_New(\"{c_mod_name}\");\n    if (!mod) return NULL;\n    PyObject *dict = PyModule_GetDict(mod);\n    PyDict_SetItemString(dict, \"__builtins__\", PyEval_GetBuiltins());\n    PyObject *res = PyRun_String(\"{code}\", Py_file_input, dict, dict);\n    if (!res) {{ Py_DECREF(mod); return NULL; }}\n    Py_DECREF(res);\n    __dark_py_cached_mod = mod;\n    Py_INCREF(__dark_py_cached_mod);\n    return mod;\n}}\n"
        );
    } else {
        let _ = writeln!(
            c_src,
            "    PyObject *mod = PyImport_ImportModule(\"{c_mod_name}\");\n    if (!mod) return NULL;\n    __dark_py_cached_mod = mod;\n    Py_INCREF(__dark_py_cached_mod);\n    return mod;\n}}\n"
        );
    }

    // Standard CPython runtime bridge functions
    let _ = writeln!(
        c_src,
        r#"
__attribute__((visibility("default"))) const char *{sym_pfx}_last_error(void) {{ return __dark_py_err_buf; }}
__attribute__((visibility("default"))) void *{sym_pfx}_incref(void *p) {{ if (!p) return NULL; Py_INCREF((PyObject *)p); return p; }}
__attribute__((visibility("default"))) void {sym_pfx}_decref(void *p) {{ if (p && Py_IsInitialized()) Py_DECREF((PyObject *)p); }}
__attribute__((visibility("default"))) void *{sym_pfx}_get_module(void) {{
    PyObject *m = __dark_py_load_mod();
    if (!m) {{ __dark_py_capture_err("import module"); return NULL; }}
    return (void *)m;
}}
__attribute__((visibility("default"))) void *{sym_pfx}_from_i64(int64_t v) {{ __dark_py_ensure_init(); return (void *)PyLong_FromLongLong(v); }}
__attribute__((visibility("default"))) void *{sym_pfx}_from_f64(double v) {{ __dark_py_ensure_init(); return (void *)PyFloat_FromDouble(v); }}
__attribute__((visibility("default"))) void *{sym_pfx}_from_bool(bool v) {{ __dark_py_ensure_init(); return (void *)PyBool_FromLong(v ? 1 : 0); }}
__attribute__((visibility("default"))) void *{sym_pfx}_from_str(const void *p, size_t n) {{ __dark_py_ensure_init(); return (void *)PyUnicode_FromStringAndSize((const char *)p, (Py_ssize_t)n); }}
__attribute__((visibility("default"))) bool {sym_pfx}_to_i64(void *obj, int64_t *out) {{
    long long v = PyLong_AsLongLong((PyObject *)obj);
    if (v == -1 && PyErr_Occurred()) {{ __dark_py_capture_err("toInt"); return false; }}
    *out = (int64_t)v;
    return true;
}}
__attribute__((visibility("default"))) bool {sym_pfx}_to_f64(void *obj, double *out) {{
    double v = PyFloat_AsDouble((PyObject *)obj);
    if (v == -1.0 && PyErr_Occurred()) {{ __dark_py_capture_err("toFloat"); return false; }}
    *out = v;
    return true;
}}
__attribute__((visibility("default"))) bool {sym_pfx}_to_bool(void *obj) {{
    int r = PyObject_IsTrue((PyObject *)obj);
    if (r < 0) {{ PyErr_Clear(); return false; }}
    return r != 0;
}}
__attribute__((visibility("default"))) const char *{sym_pfx}_as_utf8(void *obj, size_t *out_len) {{
    Py_ssize_t n = 0;
    const char *s = PyUnicode_AsUTF8AndSize((PyObject *)obj, &n);
    if (!s) {{ __dark_py_capture_err("asStr"); *out_len = 0; return NULL; }}
    *out_len = (size_t)n;
    return s;
}}
__attribute__((visibility("default"))) void *{sym_pfx}_getattr(void *obj, const void *name_p, size_t name_n) {{
    PyObject *k = PyUnicode_FromStringAndSize((const char *)name_p, (Py_ssize_t)name_n);
    if (!k) {{ __dark_py_capture_err("getattr"); return NULL; }}
    PyObject *r = PyObject_GetAttr((PyObject *)obj, k);
    Py_DECREF(k);
    if (!r) {{ __dark_py_capture_err("getattr"); return NULL; }}
    return (void *)r;
}}
__attribute__((visibility("default"))) bool {sym_pfx}_len(void *obj, size_t *out) {{
    Py_ssize_t n = PyObject_Length((PyObject *)obj);
    if (n < 0) {{ __dark_py_capture_err("len"); return false; }}
    *out = (size_t)n;
    return true;
}}
__attribute__((visibility("default"))) void *{sym_pfx}_getitem_i64(void *obj, int64_t idx) {{
    PyObject *k = PyLong_FromLongLong(idx);
    PyObject *r = PyObject_GetItem((PyObject *)obj, k);
    Py_DECREF(k);
    if (!r) {{ __dark_py_capture_err("getItem"); return NULL; }}
    return (void *)r;
}}
__attribute__((visibility("default"))) void *{sym_pfx}_call0(void *fn_obj) {{
    PyObject *r = PyObject_CallNoArgs((PyObject *)fn_obj);
    if (!r) {{ __dark_py_capture_err("call0"); return NULL; }}
    return (void *)r;
}}
__attribute__((visibility("default"))) void *{sym_pfx}_call1(void *fn_obj, void *a0) {{
    PyObject *r = PyObject_CallOneArg((PyObject *)fn_obj, (PyObject *)a0);
    if (!r) {{ __dark_py_capture_err("call1"); return NULL; }}
    return (void *)r;
}}
__attribute__((visibility("default"))) void *{sym_pfx}_call2(void *fn_obj, void *a0, void *a1) {{
    PyObject *args = PyTuple_Pack(2, (PyObject *)a0, (PyObject *)a1);
    PyObject *r = PyObject_CallObject((PyObject *)fn_obj, args);
    Py_DECREF(args);
    if (!r) {{ __dark_py_capture_err("call2"); return NULL; }}
    return (void *)r;
}}
__attribute__((visibility("default"))) void *{sym_pfx}_call3(void *fn_obj, void *a0, void *a1, void *a2) {{
    PyObject *args = PyTuple_Pack(3, (PyObject *)a0, (PyObject *)a1, (PyObject *)a2);
    PyObject *r = PyObject_CallObject((PyObject *)fn_obj, args);
    Py_DECREF(args);
    if (!r) {{ __dark_py_capture_err("call3"); return NULL; }}
    return (void *)r;
}}
__attribute__((visibility("default"))) void *{sym_pfx}_eval(const void *p, size_t n) {{
    PyObject *mod = __dark_py_load_mod();
    if (!mod) {{ __dark_py_capture_err("eval"); return NULL; }}
    char *buf = (char *)malloc(n + 1);
    memcpy(buf, p, n);
    buf[n] = '\0';
    PyObject *dict = PyModule_GetDict(mod);
    PyObject *r = PyRun_String(buf, Py_eval_input, dict, dict);
    free(buf);
    Py_DECREF(mod);
    if (!r) {{ __dark_py_capture_err("eval"); return NULL; }}
    return (void *)r;
}}
__attribute__((visibility("default"))) bool {sym_pfx}_exec(const void *p, size_t n) {{
    PyObject *mod = __dark_py_load_mod();
    if (!mod) {{ __dark_py_capture_err("exec"); return false; }}
    char *buf = (char *)malloc(n + 1);
    memcpy(buf, p, n);
    buf[n] = '\0';
    PyObject *dict = PyModule_GetDict(mod);
    PyObject *r = PyRun_String(buf, Py_file_input, dict, dict);
    free(buf);
    Py_DECREF(mod);
    if (!r) {{ __dark_py_capture_err("exec"); return false; }}
    Py_DECREF(r);
    return true;
}}
__attribute__((visibility("default"))) void *{sym_pfx}_buf_acquire(void *obj, void **out_data, size_t *out_len) {{
    Py_buffer *view = (Py_buffer *)calloc(1, sizeof(Py_buffer));
    if (!view) return NULL;
    if (PyObject_GetBuffer((PyObject *)obj, view, PyBUF_SIMPLE) != 0) {{
        free(view);
        __dark_py_capture_err("buffer");
        return NULL;
    }}
    *out_data = view->buf;
    *out_len = (size_t)view->len;
    return (void *)view;
}}
__attribute__((visibility("default"))) void {sym_pfx}_buf_release(void *view_ptr) {{
    if (!view_ptr) return;
    Py_buffer *view = (Py_buffer *)view_ptr;
    if (Py_IsInitialized()) PyBuffer_Release(view);
    free(view);
}}
"#
    );

    // Emit typed CPython wrappers for top-level `def ...` functions in `.py` files / inline code!
    let mut typed_externs = String::new();
    let mut typed_dark_fns = String::new();
    let mut reserved_names: std::collections::HashSet<String> = [
        "PyObj", "PyBuffer", "module", "eval", "exec", "null", "cstr", "fromCStr",
    ]
    .into_iter()
    .map(str::to_owned)
    .collect();

    for (idx, f) in extracted_sigs.iter().enumerate() {
        let dname = sanitize_ident(&f.name);
        if !is_valid_ident(&dname) || !reserved_names.insert(dname.clone()) {
            continue;
        }
        let fn_sym = format!("{sym_pfx}_fn_{idx}");
        let is_safe = is_safe_item(spec, &[&f.name, &dname]);
        let unsafe_attr = if is_safe { "" } else { "@unsafe\n" };
        let c_fname = escape_c_str(&f.name);

        let mut c_params = Vec::new();
        let mut ext_params = Vec::new();
        let mut dark_params = Vec::new();
        let mut call_args = Vec::new();
        let mut arg_build = String::new();

        let _ = writeln!(arg_build, "    PyObject *__args = PyTuple_New({});", f.params.len());
        for (pi, p) in f.params.iter().enumerate() {
            let pname = sanitize_ident(&p.name);
            let pname = if is_valid_ident(&pname) { pname } else { format!("arg{pi}") };
            match p.ty.as_str() {
                "int" => {
                    c_params.push(format!("int64_t __p{pi}"));
                    ext_params.push(format!("{pname}: i64"));
                    dark_params.push(format!("{pname}: i64"));
                    call_args.push(pname);
                    let _ = writeln!(arg_build, "    PyTuple_SET_ITEM(__args, {pi}, PyLong_FromLongLong(__p{pi}));");
                }
                "float" => {
                    c_params.push(format!("double __p{pi}"));
                    ext_params.push(format!("{pname}: f64"));
                    dark_params.push(format!("{pname}: f64"));
                    call_args.push(pname);
                    let _ = writeln!(arg_build, "    PyTuple_SET_ITEM(__args, {pi}, PyFloat_FromDouble(__p{pi}));");
                }
                "bool" => {
                    c_params.push(format!("bool __p{pi}"));
                    ext_params.push(format!("{pname}: bool"));
                    dark_params.push(format!("{pname}: bool"));
                    call_args.push(pname);
                    let _ = writeln!(arg_build, "    PyTuple_SET_ITEM(__args, {pi}, PyBool_FromLong(__p{pi} ? 1 : 0));");
                }
                "str" => {
                    c_params.push(format!("const void *__p{pi}_ptr, size_t __p{pi}_len"));
                    ext_params.push(format!("{pname}_ptr: Ptr(u8), {pname}_len: usize"));
                    dark_params.push(format!("{pname}: str"));
                    call_args.push(format!("{pname}.asBytes().asPtr(), {pname}.len()"));
                    let _ = writeln!(arg_build, "    PyTuple_SET_ITEM(__args, {pi}, PyUnicode_FromStringAndSize((const char *)__p{pi}_ptr, (Py_ssize_t)__p{pi}_len));");
                }
                _ => {
                    c_params.push(format!("void *__p{pi}"));
                    ext_params.push(format!("{pname}: Ptr(u8)"));
                    dark_params.push(format!("{pname}: in PyObj"));
                    call_args.push(format!("{pname}.ptr"));
                    let _ = writeln!(arg_build, "    Py_INCREF((PyObject *)__p{pi}); PyTuple_SET_ITEM(__args, {pi}, (PyObject *)__p{pi});");
                }
            }
        }

        let common_call = format!(
            "    PyObject *__mod = __dark_py_load_mod();\n    if (!__mod) {{ {} }}\n    PyObject *__fn = PyObject_GetAttrString(__mod, \"{c_fname}\");\n    Py_DECREF(__mod);\n    if (!__fn) {{ {} }}\n{arg_build}    PyObject *__res = PyObject_CallObject(__fn, __args);\n    Py_DECREF(__args);\n    Py_DECREF(__fn);\n    if (!__res) {{ {} }}\n",
            if spec.catch_exceptions { format!("__dark_py_capture_err(\"{c_fname}\"); return false;") } else { format!("__dark_py_abort(\"{c_fname}\");") },
            if spec.catch_exceptions { format!("__dark_py_capture_err(\"{c_fname}\"); return false;") } else { format!("__dark_py_abort(\"{c_fname}\");") },
            if spec.catch_exceptions { format!("__dark_py_capture_err(\"{c_fname}\"); return false;") } else { format!("__dark_py_abort(\"{c_fname}\");") },
        );

        let c_pl = if c_params.is_empty() { "void".to_owned() } else { c_params.join(", ") };
        match (spec.catch_exceptions, f.ret.as_str()) {
            (false, "int") => {
                let _ = writeln!(
                    c_src,
                    "__attribute__((visibility(\"default\"))) int64_t {fn_sym}({c_pl}) {{\n{common_call}    long long __v = PyLong_AsLongLong(__res); Py_DECREF(__res);\n    if (__v == -1 && PyErr_Occurred()) __dark_py_abort(\"{c_fname}\");\n    return (int64_t)__v;\n}}"
                );
                let _ = writeln!(typed_externs, "@unsafe\n@import(__py_wrap_lib, name = \"{fn_sym}\", cc = .c)\n{fn_sym} :: fn({}) -> i64", ext_params.join(", "));
                let _ = writeln!(typed_dark_fns, "{unsafe_attr}@inline\n{dname} :: fn({}) -> i64 = unsafe {{ {fn_sym}({}) }}", dark_params.join(", "), call_args.join(", "));
            }
            (true, "int") => {
                c_params.push("int64_t *__out".to_owned());
                ext_params.push("out_ptr: Ptr(i64)".to_owned());
                call_args.push("Ptr.of(ret_val)".to_owned());
                let _ = writeln!(
                    c_src,
                    "__attribute__((visibility(\"default\"))) bool {fn_sym}({}) {{\n{common_call}    long long __v = PyLong_AsLongLong(__res); Py_DECREF(__res);\n    if (__v == -1 && PyErr_Occurred()) {{ __dark_py_capture_err(\"{c_fname}\"); return false; }}\n    *__out = (int64_t)__v; return true;\n}}",
                    c_params.join(", ")
                );
                let _ = writeln!(typed_externs, "@unsafe\n@import(__py_wrap_lib, name = \"{fn_sym}\", cc = .c)\n{fn_sym} :: fn({}) -> bool", ext_params.join(", "));
                let _ = writeln!(typed_dark_fns, "{unsafe_attr}@inline\n{dname} :: fn({}) -> Result(i64, str) {{\n    ret_val := 0i64\n    if unsafe {{ {fn_sym}({}) }} {{ return .ok(ret_val) }}\n    return .err(unsafe {{ fromCStr(__dark_py_last_error()) }})\n}}", dark_params.join(", "), call_args.join(", "));
            }
            (false, "float") => {
                let _ = writeln!(
                    c_src,
                    "__attribute__((visibility(\"default\"))) double {fn_sym}({c_pl}) {{\n{common_call}    double __v = PyFloat_AsDouble(__res); Py_DECREF(__res);\n    if (__v == -1.0 && PyErr_Occurred()) __dark_py_abort(\"{c_fname}\");\n    return __v;\n}}"
                );
                let _ = writeln!(typed_externs, "@unsafe\n@import(__py_wrap_lib, name = \"{fn_sym}\", cc = .c)\n{fn_sym} :: fn({}) -> f64", ext_params.join(", "));
                let _ = writeln!(typed_dark_fns, "{unsafe_attr}@inline\n{dname} :: fn({}) -> f64 = unsafe {{ {fn_sym}({}) }}", dark_params.join(", "), call_args.join(", "));
            }
            (true, "float") => {
                c_params.push("double *__out".to_owned());
                ext_params.push("out_ptr: Ptr(f64)".to_owned());
                call_args.push("Ptr.of(ret_val)".to_owned());
                let _ = writeln!(
                    c_src,
                    "__attribute__((visibility(\"default\"))) bool {fn_sym}({}) {{\n{common_call}    double __v = PyFloat_AsDouble(__res); Py_DECREF(__res);\n    if (__v == -1.0 && PyErr_Occurred()) {{ __dark_py_capture_err(\"{c_fname}\"); return false; }}\n    *__out = __v; return true;\n}}",
                    c_params.join(", ")
                );
                let _ = writeln!(typed_externs, "@unsafe\n@import(__py_wrap_lib, name = \"{fn_sym}\", cc = .c)\n{fn_sym} :: fn({}) -> bool", ext_params.join(", "));
                let _ = writeln!(typed_dark_fns, "{unsafe_attr}@inline\n{dname} :: fn({}) -> Result(f64, str) {{\n    ret_val := 0.0\n    if unsafe {{ {fn_sym}({}) }} {{ return .ok(ret_val) }}\n    return .err(unsafe {{ fromCStr(__dark_py_last_error()) }})\n}}", dark_params.join(", "), call_args.join(", "));
            }
            (false, "bool") => {
                let _ = writeln!(
                    c_src,
                    "__attribute__((visibility(\"default\"))) bool {fn_sym}({c_pl}) {{\n{common_call}    int __v = PyObject_IsTrue(__res); Py_DECREF(__res);\n    if (__v < 0) __dark_py_abort(\"{c_fname}\");\n    return __v != 0;\n}}"
                );
                let _ = writeln!(typed_externs, "@unsafe\n@import(__py_wrap_lib, name = \"{fn_sym}\", cc = .c)\n{fn_sym} :: fn({}) -> bool", ext_params.join(", "));
                let _ = writeln!(typed_dark_fns, "{unsafe_attr}@inline\n{dname} :: fn({}) -> bool = unsafe {{ {fn_sym}({}) }}", dark_params.join(", "), call_args.join(", "));
            }
            (true, "bool") => {
                c_params.push("bool *__out".to_owned());
                ext_params.push("out_ptr: Ptr(bool)".to_owned());
                call_args.push("Ptr.of(ret_val)".to_owned());
                let _ = writeln!(
                    c_src,
                    "__attribute__((visibility(\"default\"))) bool {fn_sym}({}) {{\n{common_call}    int __v = PyObject_IsTrue(__res); Py_DECREF(__res);\n    if (__v < 0) {{ __dark_py_capture_err(\"{c_fname}\"); return false; }}\n    *__out = __v != 0; return true;\n}}",
                    c_params.join(", ")
                );
                let _ = writeln!(typed_externs, "@unsafe\n@import(__py_wrap_lib, name = \"{fn_sym}\", cc = .c)\n{fn_sym} :: fn({}) -> bool", ext_params.join(", "));
                let _ = writeln!(typed_dark_fns, "{unsafe_attr}@inline\n{dname} :: fn({}) -> Result(bool, str) {{\n    ret_val := false\n    if unsafe {{ {fn_sym}({}) }} {{ return .ok(ret_val) }}\n    return .err(unsafe {{ fromCStr(__dark_py_last_error()) }})\n}}", dark_params.join(", "), call_args.join(", "));
            }
            (false, "None") => {
                let _ = writeln!(
                    c_src,
                    "__attribute__((visibility(\"default\"))) void {fn_sym}({c_pl}) {{\n{common_call}    Py_DECREF(__res);\n}}"
                );
                let _ = writeln!(typed_externs, "@unsafe\n@import(__py_wrap_lib, name = \"{fn_sym}\", cc = .c)\n{fn_sym} :: fn({})", ext_params.join(", "));
                let _ = writeln!(typed_dark_fns, "{unsafe_attr}@inline\n{dname} :: fn({}) {{ unsafe {{ {fn_sym}({}) }} }}", dark_params.join(", "), call_args.join(", "));
            }
            (true, "None") => {
                let _ = writeln!(
                    c_src,
                    "__attribute__((visibility(\"default\"))) bool {fn_sym}({c_pl}) {{\n{common_call}    Py_DECREF(__res); return true;\n}}"
                );
                let _ = writeln!(typed_externs, "@unsafe\n@import(__py_wrap_lib, name = \"{fn_sym}\", cc = .c)\n{fn_sym} :: fn({}) -> bool", ext_params.join(", "));
                let _ = writeln!(typed_dark_fns, "{unsafe_attr}@inline\n{dname} :: fn({}) -> Result((), str) {{\n    if unsafe {{ {fn_sym}({}) }} {{ return .ok(()) }}\n    return .err(unsafe {{ fromCStr(__dark_py_last_error()) }})\n}}", dark_params.join(", "), call_args.join(", "));
            }
            (false, _) => {
                // `str` or untyped `obj` returns owned `PyObj` (keeping UTF-8 backing buffer alive cleanly via `@drop`!)
                let _ = writeln!(
                    c_src,
                    "__attribute__((visibility(\"default\"))) void *{fn_sym}({c_pl}) {{\n{common_call}    return (void *)__res;\n}}"
                );
                let _ = writeln!(typed_externs, "@unsafe\n@import(__py_wrap_lib, name = \"{fn_sym}\", cc = .c)\n{fn_sym} :: fn({}) -> Ptr(u8)", ext_params.join(", "));
                let _ = writeln!(typed_dark_fns, "{unsafe_attr}@inline\n{dname} :: fn({}) -> PyObj = PyObj.{{ ptr = unsafe {{ {fn_sym}({}) }} }}", dark_params.join(", "), call_args.join(", "));
            }
            (true, _) => {
                c_params.push("void **__out".to_owned());
                ext_params.push("out_ptr: Ptr(Option(Ptr(u8)))".to_owned());
                call_args.push("Ptr.of(ret_val)".to_owned());
                let _ = writeln!(
                    c_src,
                    "__attribute__((visibility(\"default\"))) bool {fn_sym}({}) {{\n{common_call}    *__out = (void *)__res; return true;\n}}",
                    c_params.join(", ")
                );
                let _ = writeln!(typed_externs, "@unsafe\n@import(__py_wrap_lib, name = \"{fn_sym}\", cc = .c)\n{fn_sym} :: fn({}) -> bool", ext_params.join(", "));
                let _ = writeln!(typed_dark_fns, "{unsafe_attr}@inline\n{dname} :: fn({}) -> Result(PyObj, str) {{\n    ret_val: Option(Ptr(u8)) = .none\n    if unsafe {{ {fn_sym}({}) }} {{\n        if ret_val is .some(p) {{ return .ok(PyObj.{{ ptr = p }}) }}\n    }}\n    return .err(unsafe {{ fromCStr(__dark_py_last_error()) }})\n}}", dark_params.join(", "), call_args.join(", "));
            }
        }
    }

    let bc_path = compile_python_bitcode(cfg, &c_src)?;

    // Emit the Dark module!
    let mut out = String::with_capacity(8192);
    out.push_str("// Auto-generated Python 3 CPython bindings (`use @python(...)`)\n");
    out.push_str("use std.core.base\n");
    out.push_str("use std.core.option.{ Option }\n");
    out.push_str("use std.core.result.{ Result }\n");
    out.push_str("use std.core.ptr.{ Ptr }\n");
    out.push_str("use std.core.slice.{ Slice }\n");
    out.push_str("use std.core.str.{ str }\n\n");

    let _ = writeln!(out, "__py_wrap_lib :: @library(\"{}\")", escape_dark_str(&bc_path));
    let _ = writeln!(
        out,
        r#"@unsafe
@import(__py_wrap_lib, name = "{sym_pfx}_last_error", cc = .c)
__dark_py_last_error :: fn() -> Ptr(i8)
@unsafe
@import(__py_wrap_lib, name = "{sym_pfx}_incref", cc = .c)
__dark_py_incref :: fn(p: Ptr(u8)) -> Ptr(u8)
@unsafe
@import(__py_wrap_lib, name = "{sym_pfx}_decref", cc = .c)
__dark_py_decref :: fn(p: Ptr(u8))
@unsafe
@import(__py_wrap_lib, name = "{sym_pfx}_get_module", cc = .c)
__dark_py_get_module :: fn() -> Option(Ptr(u8))
@unsafe
@import(__py_wrap_lib, name = "{sym_pfx}_from_i64", cc = .c)
__dark_py_from_i64 :: fn(v: i64) -> Ptr(u8)
@unsafe
@import(__py_wrap_lib, name = "{sym_pfx}_from_f64", cc = .c)
__dark_py_from_f64 :: fn(v: f64) -> Ptr(u8)
@unsafe
@import(__py_wrap_lib, name = "{sym_pfx}_from_bool", cc = .c)
__dark_py_from_bool :: fn(v: bool) -> Ptr(u8)
@unsafe
@import(__py_wrap_lib, name = "{sym_pfx}_from_str", cc = .c)
__dark_py_from_str :: fn(p: Ptr(u8), n: usize) -> Ptr(u8)
@unsafe
@import(__py_wrap_lib, name = "{sym_pfx}_to_i64", cc = .c)
__dark_py_to_i64 :: fn(obj: Ptr(u8), out: Ptr(i64)) -> bool
@unsafe
@import(__py_wrap_lib, name = "{sym_pfx}_to_f64", cc = .c)
__dark_py_to_f64 :: fn(obj: Ptr(u8), out: Ptr(f64)) -> bool
@unsafe
@import(__py_wrap_lib, name = "{sym_pfx}_to_bool", cc = .c)
__dark_py_to_bool :: fn(obj: Ptr(u8)) -> bool
@unsafe
@import(__py_wrap_lib, name = "{sym_pfx}_as_utf8", cc = .c)
__dark_py_as_utf8 :: fn(obj: Ptr(u8), out_len: Ptr(usize)) -> Option(Ptr(i8))
@unsafe
@import(__py_wrap_lib, name = "{sym_pfx}_getattr", cc = .c)
__dark_py_getattr :: fn(obj: Ptr(u8), p: Ptr(u8), n: usize) -> Option(Ptr(u8))
@unsafe
@import(__py_wrap_lib, name = "{sym_pfx}_len", cc = .c)
__dark_py_len :: fn(obj: Ptr(u8), out: Ptr(usize)) -> bool
@unsafe
@import(__py_wrap_lib, name = "{sym_pfx}_getitem_i64", cc = .c)
__dark_py_getitem_i64 :: fn(obj: Ptr(u8), idx: i64) -> Option(Ptr(u8))
@unsafe
@import(__py_wrap_lib, name = "{sym_pfx}_call0", cc = .c)
__dark_py_call0 :: fn(f: Ptr(u8)) -> Option(Ptr(u8))
@unsafe
@import(__py_wrap_lib, name = "{sym_pfx}_call1", cc = .c)
__dark_py_call1 :: fn(f: Ptr(u8), a0: Ptr(u8)) -> Option(Ptr(u8))
@unsafe
@import(__py_wrap_lib, name = "{sym_pfx}_call2", cc = .c)
__dark_py_call2 :: fn(f: Ptr(u8), a0: Ptr(u8), a1: Ptr(u8)) -> Option(Ptr(u8))
@unsafe
@import(__py_wrap_lib, name = "{sym_pfx}_call3", cc = .c)
__dark_py_call3 :: fn(f: Ptr(u8), a0: Ptr(u8), a1: Ptr(u8), a2: Ptr(u8)) -> Option(Ptr(u8))
@unsafe
@import(__py_wrap_lib, name = "{sym_pfx}_eval", cc = .c)
__dark_py_eval :: fn(p: Ptr(u8), n: usize) -> Option(Ptr(u8))
@unsafe
@import(__py_wrap_lib, name = "{sym_pfx}_exec", cc = .c)
__dark_py_exec :: fn(p: Ptr(u8), n: usize) -> bool
@unsafe
@import(__py_wrap_lib, name = "{sym_pfx}_buf_acquire", cc = .c)
__dark_py_buf_acquire :: fn(obj: Ptr(u8), out_data: Ptr(Option(Ptr(u8))), out_len: Ptr(usize)) -> Option(Ptr(u8))
@unsafe
@import(__py_wrap_lib, name = "{sym_pfx}_buf_release", cc = .c)
__dark_py_buf_release :: fn(view: Ptr(u8))
"#
    );
    out.push_str(&typed_externs);

    out.push_str(
        r#"
@repr(c)
PyBuffer :: struct {
    view: Ptr(u8),
    data: Option(Ptr(u8)),
    byte_len: usize,
}

extend PyBuffer {
    @drop
    @inline
    drop :: fn(move self) { unsafe { __dark_py_buf_release(self.view) } }

    @inline
    byteLen :: fn(in self) -> usize = self.byte_len

    @inline
    asBytes :: fn(in self) -> Slice(u8) {
        if self.byte_len == 0usize { return Slice(u8).empty() }
        if self.data is .some(p) { return unsafe { Slice(u8).fromRaw(p, self.byte_len) } }
        return Slice(u8).empty()
    }

    @inline
    asF64Slice :: fn(in self) -> Slice(f64) {
        n := self.byte_len / 8usize
        if n == 0usize { return Slice(f64).empty() }
        if self.data is .some(p) { return unsafe { Slice(f64).fromRaw(p.cast(f64), n) } }
        return Slice(f64).empty()
    }

    @inline
    asI64Slice :: fn(in self) -> Slice(i64) {
        n := self.byte_len / 8usize
        if n == 0usize { return Slice(i64).empty() }
        if self.data is .some(p) { return unsafe { Slice(i64).fromRaw(p.cast(i64), n) } }
        return Slice(i64).empty()
    }
}

@repr(c)
PyObj :: struct {
    ptr: Ptr(u8),
}

extend PyObj {
    @drop
    @inline
    drop :: fn(move self) { unsafe { __dark_py_decref(self.ptr) } }

    @inline
    retain :: fn(in self) -> PyObj = PyObj.{ ptr = unsafe { __dark_py_incref(self.ptr) } }

    @inline
    @unsafe
    fromInt :: fn(v: i64) -> PyObj = PyObj.{ ptr = unsafe { __dark_py_from_i64(v) } }

    @inline
    @unsafe
    fromFloat :: fn(v: f64) -> PyObj = PyObj.{ ptr = unsafe { __dark_py_from_f64(v) } }

    @inline
    @unsafe
    fromBool :: fn(v: bool) -> PyObj = PyObj.{ ptr = unsafe { __dark_py_from_bool(v) } }

    @inline
    @unsafe
    fromStr :: fn(s: str) -> PyObj = PyObj.{ ptr = unsafe { __dark_py_from_str(s.asBytes().asPtr(), s.len()) } }

    @inline
    toInt :: fn(in self) -> Result(i64, str) {
        out := 0i64
        if unsafe { __dark_py_to_i64(self.ptr, Ptr.of(out)) } { return .ok(out) }
        return .err(unsafe { fromCStr(__dark_py_last_error()) })
    }

    @inline
    toFloat :: fn(in self) -> Result(f64, str) {
        out := 0.0
        if unsafe { __dark_py_to_f64(self.ptr, Ptr.of(out)) } { return .ok(out) }
        return .err(unsafe { fromCStr(__dark_py_last_error()) })
    }

    @inline
    toBool :: fn(in self) -> bool = unsafe { __dark_py_to_bool(self.ptr) }

    @inline
    asStr :: fn(in self) -> Result(str, str) {
        n := 0usize
        if unsafe { __dark_py_as_utf8(self.ptr, Ptr.of(n)) } is .some(p) {
            if n == 0usize { return .ok("") }
            return .ok(unsafe { str.fromBytesUnchecked(Slice(u8).fromRaw(p.cast(u8), n)) })
        }
        return .err(unsafe { fromCStr(__dark_py_last_error()) })
    }

    @inline
    len :: fn(in self) -> Result(usize, str) {
        n := 0usize
        if unsafe { __dark_py_len(self.ptr, Ptr.of(n)) } { return .ok(n) }
        return .err(unsafe { fromCStr(__dark_py_last_error()) })
    }

    @inline
    @unsafe
    getattr :: fn(in self, name: str) -> Result(PyObj, str) {
        if unsafe { __dark_py_getattr(self.ptr, name.asBytes().asPtr(), name.len()) } is .some(p) {
            return .ok(PyObj.{ ptr = p })
        }
        return .err(unsafe { fromCStr(__dark_py_last_error()) })
    }

    @inline
    @unsafe
    getItem :: fn(in self, idx: i64) -> Result(PyObj, str) {
        if unsafe { __dark_py_getitem_i64(self.ptr, idx) } is .some(p) {
            return .ok(PyObj.{ ptr = p })
        }
        return .err(unsafe { fromCStr(__dark_py_last_error()) })
    }

    @inline
    @unsafe
    call0 :: fn(in self) -> Result(PyObj, str) {
        if unsafe { __dark_py_call0(self.ptr) } is .some(p) { return .ok(PyObj.{ ptr = p }) }
        return .err(unsafe { fromCStr(__dark_py_last_error()) })
    }

    @inline
    @unsafe
    call1 :: fn(in self, a0: in PyObj) -> Result(PyObj, str) {
        if unsafe { __dark_py_call1(self.ptr, a0.ptr) } is .some(p) { return .ok(PyObj.{ ptr = p }) }
        return .err(unsafe { fromCStr(__dark_py_last_error()) })
    }

    @inline
    @unsafe
    call2 :: fn(in self, a0: in PyObj, a1: in PyObj) -> Result(PyObj, str) {
        if unsafe { __dark_py_call2(self.ptr, a0.ptr, a1.ptr) } is .some(p) { return .ok(PyObj.{ ptr = p }) }
        return .err(unsafe { fromCStr(__dark_py_last_error()) })
    }

    @inline
    @unsafe
    call3 :: fn(in self, a0: in PyObj, a1: in PyObj, a2: in PyObj) -> Result(PyObj, str) {
        if unsafe { __dark_py_call3(self.ptr, a0.ptr, a1.ptr, a2.ptr) } is .some(p) { return .ok(PyObj.{ ptr = p }) }
        return .err(unsafe { fromCStr(__dark_py_last_error()) })
    }

    @inline
    @unsafe
    buffer :: fn(in self) -> Result(PyBuffer, str) {
        data: Option(Ptr(u8)) = .none
        blen := 0usize
        if unsafe { __dark_py_buf_acquire(self.ptr, Ptr.of(data), Ptr.of(blen)) } is .some(v) {
            return .ok(PyBuffer.{ view = v, data = data, byte_len = blen })
        }
        return .err(unsafe { fromCStr(__dark_py_last_error()) })
    }
}

@unsafe
@inline
module :: fn() -> Result(PyObj, str) {
    if unsafe { __dark_py_get_module() } is .some(p) { return .ok(PyObj.{ ptr = p }) }
    return .err(unsafe { fromCStr(__dark_py_last_error()) })
}

@unsafe
@inline
eval :: fn(expr: str) -> Result(PyObj, str) {
    if unsafe { __dark_py_eval(expr.asBytes().asPtr(), expr.len()) } is .some(p) { return .ok(PyObj.{ ptr = p }) }
    return .err(unsafe { fromCStr(__dark_py_last_error()) })
}

@unsafe
@inline
exec :: fn(code: str) -> Result((), str) {
    if unsafe { __dark_py_exec(code.asBytes().asPtr(), code.len()) } { return .ok(()) }
    return .err(unsafe { fromCStr(__dark_py_last_error()) })
}

@inline
null :: fn($T: type) -> Option(Ptr(T)) = .none
@inline
@unsafe
cstr :: fn(s: str) -> Ptr(i8) = s.asBytes().asPtr().cast(i8)
@unsafe
fromCStr :: fn(p: Ptr(i8)) -> str {
    n := 0usize
    while p.add(n).read() != 0 {
        n = n +% 1
    }
    return str.fromBytesUnchecked(Slice(u8).fromRaw(p.cast(u8), n))
}
"#,
    );

    out.push_str(&typed_dark_fns);
    Ok(out)
}

fn compile_python_bitcode(cfg: &PythonConfig, c_src: &str) -> Result<String, String> {
    let mut hasher = DefaultHasher::new();
    c_src.hash(&mut hasher);
    cfg.include_dir.hash(&mut hasher);
    cfg.lib_path.hash(&mut hasher);
    let hash = hasher.finish();

    let cache_dir = std::env::temp_dir().join("dark_py_bc_cache");
    let _ = std::fs::create_dir_all(&cache_dir);
    let bc_path = cache_dir.join(format!("dark_py_{hash:016x}.bc"));

    if !bc_path.exists() {
        let tmp_c = bc_path.with_extension("c");
        std::fs::write(&tmp_c, c_src)
            .map_err(|e| format!("failed to write temporary CPython bridge `{}`: {e}", tmp_c.display()))?;
        let clang = env!("DARK_CLANG_BIN");
        let mut cmd = Command::new(clang);
        cmd.arg("-emit-llvm")
            .arg("-c")
            .arg("-O2")
            .arg("-fPIC")
            .arg("-std=c11")
            .arg(format!("-I{}", cfg.include_dir));
        if let Some(sysroot) = detect_sysroot() {
            cmd.arg("-isysroot").arg(sysroot);
        }
        cmd.arg("-Wno-everything").arg(&tmp_c).arg("-o").arg(&bc_path);
        let output = cmd
            .output()
            .map_err(|e| format!("failed to run `{clang}` to compile CPython bridge: {e}"))?;
        let _ = std::fs::remove_file(&tmp_c);
        if !output.status.success() {
            let _ = std::fs::remove_file(&bc_path);
            return Err(format!(
                "`{clang}` failed to compile CPython bridge:\n{}",
                String::from_utf8_lossy(&output.stderr)
            ));
        }
    }

    let sidecar = format!("{}.libs", bc_path.display());
    if !Path::new(&sidecar).exists() {
        let _ = std::fs::write(&sidecar, &cfg.lib_path);
    }
    Ok(bc_path.to_string_lossy().into_owned())
}
