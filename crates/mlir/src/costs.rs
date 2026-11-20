//! What LLVM says an integer op costs on a target, for the e-graph of `simplify` (`dark_lang_dil::parser::passes::egraph::cost`).
//!
//! LLVM has a cost table for each core it knows, kept by the people who know the core (`TargetTransformInfo`); this asks it, through `shim/costs.cpp`. The costs are
//! in LLVM's unit (about a cycle of latency), as numbers for the ops the graph chooses between. [`install`] makes them the answer for every target the e-graph is asked about.

use std::ffi::CString;

use dark_lang_dil::parser::passes::egraph::cost::{CostModel, set_provider};
use dark_lang_features::target::TargetSpec;

unsafe extern "C" {
    fn dark_llvm_costs(triple: *const libc::c_char, cpu: *const libc::c_char, features: *const libc::c_char, kind: u32, out: *mut u32) -> i32;
}

/// The eight costs LLVM gives (add, shift, multiply, minimum, unsigned divide, change of width, compare, select) for `kind` (0 latency, 1 reciprocal throughput, 2 size).
pub fn raw(triple: &str, cpu: &str, features: &str, kind: u32) -> Option<[u32; 8]> {
    let (triple, cpu, features) = (CString::new(triple).ok()?, CString::new(cpu).ok()?, CString::new(features).ok()?);
    let mut out = [0u32; 8];
    // SAFETY: the strings are NUL-terminated and live through the call, `out` has the eight places the shim writes.
    let known = unsafe { dark_llvm_costs(triple.as_ptr(), cpu.as_ptr(), features.as_ptr(), kind, out.as_mut_ptr()) };
    (known != 0).then_some(out)
}

/// The row LLVM's tables make for `target`: its latencies, where LLVM has one, and the architecture's usual shape where it says one for everything (a table that
/// answers 1 for all of them says nothing, and the answer is `None` then).
pub fn for_target(target: &TargetSpec) -> Option<CostModel> {
    let triple = target.triple.to_string();
    let cpu = match target.cpu.as_str() {
        "native" => host_cpu(),
        other => other.to_owned(),
    };
    let features = target.features.join(",");
    let c = raw(&triple, &cpu, &features, 0)?;
    // a table that says the same for everything has nothing for the graph to choose by
    if c.iter().take(5).all(|&n| n == c[0]) {
        return None;
    }
    let at_least_one = |n: u32| n.max(1);
    let mut model = CostModel::new(at_least_one(c[0]), at_least_one(c[1]), at_least_one(c[2]), at_least_one(c[3]), at_least_one(c[4]));
    (model.cast, model.compare, model.select) = (at_least_one(c[5]), at_least_one(c[6]), at_least_one(c[7]));
    Some(model)
}

fn host_cpu() -> String {
    // SAFETY: LLVMGetHostCPUName returns a malloc'd string that this frees.
    unsafe {
        let name = llvm_sys::target_machine::LLVMGetHostCPUName();
        let text = std::ffi::CStr::from_ptr(name).to_string_lossy().into_owned();
        llvm_sys::core::LLVMDisposeMessage(name);
        text
    }
}

/// Makes LLVM's costs the answer of the e-graph for every target (once; a second call does nothing).
pub fn install() {
    set_provider(for_target);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn llvm_knows_the_host_and_says_a_division_costs_more_than_an_addition() {
        let host = TargetSpec::host(false);
        let c = raw(&host.triple.to_string(), &host_cpu(), "", 0).expect("LLVM knows the host");
        println!("{host:?}: {c:?}");
        assert!(c[4] > c[0], "{c:?}");
    }

    /// With LLVM's costs installed, the e-graph asks them: the row for the host is the one LLVM gives (or the table's, when LLVM says the same for every op).
    #[test]
    fn installed_costs_are_what_the_e_graph_is_asked() {
        install();
        let host = TargetSpec::host(false);
        let asked = CostModel::for_target(&host);
        match for_target(&host) {
            Some(llvm) => assert_eq!(asked, llvm),
            None => assert_eq!(asked, CostModel::for_target(&host)),
        }
        assert!(asked.divide >= asked.simple);
    }

    /// What LLVM says on a few targets (printed; `cargo test -p dark-lang-mlir --lib llvm_costs_on -- --nocapture`).
    #[test]
    fn llvm_costs_on_a_few_targets() {
        for (triple, cpu) in [
            ("aarch64-apple-darwin", "apple-m1"),
            ("aarch64-unknown-linux-gnu", "cortex-a76"),
            ("x86_64-unknown-linux-gnu", "skylake"),
            ("x86_64-unknown-linux-gnu", "znver4"),
            ("x86_64-unknown-linux-gnu", "generic"),
            ("riscv64-unknown-linux-gnu", "sifive-u74"),
            ("nvptx64-nvidia-cuda", "sm_90"),
            ("amdgcn-amd-amdhsa", "gfx942"),
        ] {
            for (kind, name) in [(0, "latency"), (1, "throughput"), (2, "size")] {
                println!("{triple:28} {cpu:12} {name:10} {:?}", raw(triple, cpu, "", kind));
            }
        }
    }
}
