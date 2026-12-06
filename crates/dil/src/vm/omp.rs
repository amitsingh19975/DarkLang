//! `__kmpc_fork_call` for the JIT's parallel loops: the real one (`libomp`'s), with the heap of the VM that started the loop given to every thread of the team.
//!
//! MLIR makes a parallel loop an `omp.parallel` region, which LLVM turns into a call of `__kmpc_fork_call(loc, argc, microtask, args…)`: `libomp` runs
//! `microtask` on each thread of a team it makes. Those threads are not the VM's own, so the thread-local heap that native code allocates from (`malloc`,
//! the checks) is not set on them, and a body that allocates would get nothing. The JIT finds this function first (it is exported as a symbol of the runtime),
//! and it calls the real one with a microtask of its own that sets the heap on the thread and then runs the program's microtask with the program's arguments.

use std::ffi::c_void;
use std::sync::OnceLock;

use libffi::middle::{Cif, CodePtr, Type, arg};

use super::heap;
use super::library::Library;

/// Resolves and caches the real OpenMP `__kmpc_fork_call` entry point across platforms.
/// Keeping the [`Library`] in a static `OnceLock` keeps the loaded runtime alive for the process.
fn real_fork_call() -> Option<*mut c_void> {
    static OMP: OnceLock<Option<(Library, usize)>> = OnceLock::new();
    let entry = OMP.get_or_init(|| {
        let candidates: &[&str] = if cfg!(target_os = "windows") {
            &["process", "libomp", "libiomp5md", "omp"]
        } else {
            &["process", "omp", "iomp5", "gomp"]
        };
        for &lib_name in candidates {
            if let Ok(lib) = Library::open(lib_name)
                && let Ok(addr) = lib.symbol("__kmpc_fork_call")
            {
                return Some((lib, addr));
            }
        }
        None
    });
    entry.as_ref().map(|(_, addr)| *addr as *mut c_void)
}

/// The most arguments of a microtask (the pointers it captures) this supports.
const MOST: usize = 10;

/// What a thread of the team runs: the heap of the VM, the program's microtask and the number of its arguments come first, then the program's own.
unsafe extern "C" fn microtask(
    gtid: *mut c_void,
    btid: *mut c_void,
    count: usize,
    heap: *const c_void,
    program: usize,
    a0: *mut c_void,
    a1: *mut c_void,
    a2: *mut c_void,
    a3: *mut c_void,
    a4: *mut c_void,
    a5: *mut c_void,
    a6: *mut c_void,
    a7: *mut c_void,
    a8: *mut c_void,
    a9: *mut c_void,
) {
    // the heap is this thread's for as long as the program's microtask runs
    // SAFETY: the heap is the one of the VM that started the loop, which waits for the team
    let _current = (!heap.is_null()).then(|| unsafe { heap::enter_native_raw(heap as *const heap::Heap) });
    let given = [a0, a1, a2, a3, a4, a5, a6, a7, a8, a9];
    let mut values: Vec<*mut c_void> = vec![gtid, btid];
    values.extend(given.iter().take(count.min(MOST)));
    let cif = Cif::new(
        std::iter::repeat_n(Type::pointer(), values.len()),
        Type::void(),
    );
    let call_args: Vec<_> = values.iter().map(arg).collect();
    // SAFETY: `program` is the microtask the program's code gave `__kmpc_fork_call`, which takes the two ids and the pointers it was given
    unsafe { cif.call::<()>(CodePtr(program as *mut c_void), &call_args) };
}

/// `void __kmpc_fork_call(ident_t *loc, kmp_int32 argc, kmpc_micro microtask, ...)`.
pub(super) unsafe extern "C" fn fork_call(
    loc: *const c_void,
    argc: i32,
    program: *const c_void,
    mut args: ...
) {
    let count = argc.max(0) as usize;
    let mut captured: Vec<*mut c_void> = Vec::with_capacity(count);
    for _ in 0..count {
        // SAFETY: the caller passed `argc` pointers
        captured.push(unsafe { args.next_arg::<*mut c_void>() });
    }
    let Some(real) = real_fork_call() else {
        // no OpenMP runtime to call: nothing to do but stop
        std::process::abort();
    };
    if count > MOST {
        // a microtask with more arguments than this passes on: nothing to do but stop
        std::process::abort();
    }
    // the microtask is given as many arguments as it has places for: the ones the program gave, then nothing
    let mut forwarded: Vec<*mut c_void> = vec![
        count as *mut c_void,
        heap::team_heap() as *mut c_void,
        program as *mut c_void,
    ];
    forwarded.extend(captured);
    forwarded.resize(3 + MOST, std::ptr::null_mut());
    // `__kmpc_fork_call` is variadic: its fixed parameters are the location, the count and the microtask
    let total = 3 + forwarded.len();
    let mut types = vec![Type::pointer(), Type::i32()];
    types.extend(std::iter::repeat_n(Type::pointer(), total - 2));
    let cif = Cif::new_variadic(types, 3, Type::void());
    let (loc_arg, count_arg, task_arg): (*const c_void, i32, *const c_void) = (
        loc,
        forwarded.len() as i32,
        microtask as *const () as *const c_void,
    );
    let mut call_args = vec![arg(&loc_arg), arg(&count_arg), arg(&task_arg)];
    call_args.extend(forwarded.iter().map(arg));
    // SAFETY: `real` is libomp's function of this signature
    unsafe { cif.call::<()>(CodePtr(real), &call_args) };
}
