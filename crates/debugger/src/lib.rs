//! A terminal debugger for the VM, like gdb or lldb: step, next, finish, continue, breakpoints, the call stack and the values of the running function.
//!
//! ```ignore
//! let vm = Vm::new();
//! vm.add_source(src, None)?;
//! let debugger = Debugger::attach(&vm)?;     // takes the terminal
//! let result = vm.call("main", &[]);         // stops before the first op
//! drop(debugger);                            // gives the terminal back
//! ```
//!
//! The debugger runs on the thread that interprets (see `dark_lang_dil::vm::debug`), so a stop is a blocking call into the user interface.

mod screen;
mod session;
mod view;

pub use session::Debugger;
pub use view::View;
