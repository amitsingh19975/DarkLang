//! Stopping checked native code from inside: the JIT's [`NativeGuard`], over `setjmp` and `longjmp` (in `shim/lljit.cpp`). The VM calls native code through it
//! when it is installed, so a refused access comes back as the error of the call, with the report, instead of ending the process.

use std::{ffi::c_void, sync::Arc};

use dark_lang_dil::vm::heap::{NativeGuard, native_guard, set_native_guard};

unsafe extern "C" {
    fn dark_guard_run(f: extern "C" fn(*mut c_void), data: *mut c_void) -> i32;
    fn dark_guard_active() -> i32;
    fn dark_guard_abort() -> !;
}

struct SetJmp;

extern "C" fn call(data: *mut c_void) {
    // SAFETY: `data` is the `&mut dyn FnMut()` that `run` passed, alive for the whole call
    let f = unsafe { &mut *(data as *mut &mut dyn FnMut()) };
    f();
}

impl NativeGuard for SetJmp {
    fn run(&self, f: &mut dyn FnMut()) -> bool {
        let mut f: &mut dyn FnMut() = f;
        // SAFETY: the callee only uses the pointer during the call
        unsafe { dark_guard_run(call, &mut f as *mut &mut dyn FnMut() as *mut c_void) != 0 }
    }

    fn active(&self) -> bool {
        // SAFETY: a thread-local read
        unsafe { dark_guard_active() != 0 }
    }

    fn abort(&self) -> ! {
        // SAFETY: jumps to the innermost `run` of this thread (the callers checked `active`)
        unsafe { dark_guard_abort() }
    }
}

/// Installs the guard, once (checked native code calls into the VM, which asks for it).
pub fn install() {
    if native_guard().is_none() {
        set_native_guard(Arc::new(SetJmp));
    }
}
