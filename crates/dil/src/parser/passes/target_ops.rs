//! `verify-target-ops`: an op of a dialect that is an instruction set (`x86`, `arm_neon`, `arm_sve`, `arm_sme`, `nvvm`, `nvgpu`, `rocdl`, `amdgpu`, `xegpu`, `xevm`, `vcix`) is not
//! emulated: it runs on the target it is for. Where such an op stands there is a *context*: the conditions of the `target.if` arms it is in (the arm taken, not an `else`) and the
//! `target` attribute of its function. The op must be one the context is for (`nvvm` ops in `target.if {gpu = "nvidia"}`, in a function with `target = {gpu = "nvidia"}`);
//! with no context at all it is allowed only when the module's target is what the dialect is for. Anything else is `E203`.
//!
//! A call of a function that has a `target` attribute follows the same rule: the caller's context must be at least as specific as the callee's target, so a kernel's helper
//! written for NVIDIA can be called from the NVIDIA arm of a `target.if` in a `gpu.launch`, or from another function for NVIDIA, and from nowhere else.
//! It runs before `target-eval` makes the guards disappear.

use dark_lang_diagnostics::errors::diganostic_error::TargetOnlyOp;
use dark_lang_common::index::Index;
use dark_lang_features::{cpu::CpuArch, gpu::GpuVendor};

use crate::parser::{
    dialects::target::{evaluate, target_attribute},
    ir::{attr::AttrValue, context::Context, ids::OpId, module::Module, walk::ops_under},
    pass::{Effect, Pass, PassCx, PassFailure, PassResult},
};

/// (dialect, the query that says a target is one it is for, as it is written in `target.if`)
const NEEDS: &[(&str, &str, &str)] = &[
    ("x86", "family", "x86"),
    ("arm_neon", "family", "arm"),
    ("arm_sve", "family", "arm"),
    ("arm_sme", "family", "arm"),
    ("vcix", "family", "riscv"),
    ("nvvm", "gpu", "nvidia"),
    ("nvgpu", "gpu", "nvidia"),
    ("rocdl", "gpu", "amd"),
    ("amdgpu", "gpu", "amd"),
    ("xegpu", "gpu", "any"),
    ("xevm", "gpu", "any"),
    // only the ops that mean something on a device: the arithmetic of `spirv` is computation (see `device_bound`)
    ("spirv", "gpu", "khronos"),
];

/// The `spirv` ops that need a device: builtins, images, groups and subgroups, atomics, barriers, cooperative matrices, entry points and the vendor extensions.
fn device_bound(name: &str) -> bool {
    const WORDS: &[&str] = &[
        "Group", "Image", "Atomic", "Barrier", "KHR.", "INTEL.", "ARM.", "EXT.", "EntryPoint", "ExecutionMode", "Sampled", "EmitVertex",
        "EndPrimitive", "Tosa.", "CooperativeMatrix", "Subgroup", "Ballot",
    ];
    WORDS.iter().any(|w| name.contains(w))
}

/// One `key = value` of a condition (with the alternatives of `key = ["a", "b"]`).
type Entry = (String, Vec<String>);

fn entries(module: &Module, ctx: &Context, dict: &AttrValue) -> Vec<Entry> {
    let AttrValue::Dict(items, _) = dict else { return Vec::new() };
    let text = |v: &AttrValue| match v {
        AttrValue::Str(s, _) => Some(module.get_string(*s).to_owned()),
        AttrValue::Int(id, _) => module.integer(*id).map(|n| n.to_string()),
        _ => None,
    };
    items
        .iter()
        .filter_map(|(k, v)| {
            let values = match ctx.get_attr(*v)? {
                AttrValue::List(alternatives, _) => alternatives.iter().filter_map(&text).collect(),
                single => vec![text(single)?],
            };
            Some((module.get_string(*k).to_owned(), values))
        })
        .collect()
}

/// The conditions of the places `op` is in, innermost first: the arms of a `target.if` it is in (not the `else`), and the `target` of a function.
fn contexts(module: &Module, ctx: &Context, op: OpId) -> Vec<Vec<Entry>> {
    let mut out = Vec::new();
    let mut at = op;
    loop {
        let block = module.op(at).parent;
        if !block.is_valid() {
            return out;
        }
        let region = module.block(block).parent;
        let owner = module.region(region).parent;
        if !owner.is_valid() {
            return out;
        }
        let name = module.get_string(module.op(owner).name);
        if name == "target.if" {
            let index = module.op(owner).regions.iter().position(|&r| r == region);
            let key = module.keys.arms;
            if let (Some(i), Some(AttrValue::Dict(items, _))) = (index, ctx.get_attr(module.op(owner).attrs)) {
                if let Some(AttrValue::List(arms, _)) = items.iter().find(|(k, _)| *k == key).and_then(|(_, v)| ctx.get_attr(*v)) {
                    if let Some(arm) = arms.get(i) {
                        out.push(entries(module, ctx, arm));
                    }
                }
            }
        } else if name == "gpu.launch" {
            // `device("nvidia")` makes the body a place for that vendor's instructions
            if let Some(AttrValue::Str(id, _)) = attr_of(module, ctx, owner, "device") {
                let device = module.get_string(id).to_owned();
                if device != "cpu" {
                    out.push(vec![("gpu".to_owned(), vec![device])]);
                }
            }
        } else if name == "func.func" {
            if let Some(dict) = target_attribute(module, ctx, owner).and_then(|d| ctx.get_attr(d)) {
                out.push(entries(module, ctx, dict));
            }
        }
        at = owner;
    }
}

fn same_gpu(a: &str, b: &str) -> bool {
    match (GpuVendor::from_name(a), GpuVendor::from_name(b)) {
        (Some(x), Some(y)) => x == y,
        _ => a.eq_ignore_ascii_case(b),
    }
}

/// Whether some condition says what `key = value` says (or more).
fn implied(key: &str, value: &str, contexts: &[Vec<Entry>]) -> bool {
    contexts.iter().flatten().any(|(k, alternatives)| {
        alternatives.iter().all(|alt| match (k.as_str(), key) {
            ("gpu", "gpu") => value.eq_ignore_ascii_case("any") || same_gpu(alt, value),
            // `family = "x86"` is what `arch = "x86_64"` says too; the device architectures say which GPU
            ("arch", "family") => CpuArch::from_str(alt).is_some_and(|a| a.family().eq_ignore_ascii_case(value)),
            ("arch", "gpu") => {
                let arch = alt.to_ascii_lowercase();
                value.eq_ignore_ascii_case("any") && (arch.starts_with("nvptx") || arch.starts_with("amdgcn") || arch.contains("spirv"))
                    || value.eq_ignore_ascii_case("nvidia") && arch.starts_with("nvptx")
                    || value.eq_ignore_ascii_case("amd") && arch.starts_with("amdgcn")
            }
            (a, b) => a == b && alt.eq_ignore_ascii_case(value),
        })
    })
}

/// Whether the places `op` is in are for `key = value`; with none, whether the target is.
fn allowed(module: &Module, ctx: &Context, op: OpId, key: &str, value: &str) -> bool {
    let contexts = contexts(module, ctx, op);
    if contexts.is_empty() {
        return evaluate(key, value, &module.target).unwrap_or(false);
    }
    implied(key, value, &contexts)
}

fn attr_of(module: &Module, ctx: &Context, op: OpId, key: &str) -> Option<AttrValue> {
    let key = module.attr_key(key);
    match ctx.get_attr(module.op(op).attrs)? {
        AttrValue::Dict(items, _) => items.iter().find(|(k, _)| *k == key).and_then(|(_, v)| ctx.get_attr(*v)).cloned(),
        _ => None,
    }
}

/// `dialect_of` for an op: a `spirv` op that names a storage class (a global variable, a variable, a load, a store, an address of a global) is a device's when the class is one
/// a host has no memory of (`Input`, `Workgroup`, `StorageBuffer`, …).
fn needs_of(module: &Module, ctx: &Context, op: OpId, name: &str) -> Option<(&'static str, &'static str, &'static str)> {
    if let found @ Some(_) = dialect_of(name) {
        return found;
    }
    if name.starts_with("spirv.")
        && matches!(name, "spirv.GlobalVariable" | "spirv.mlir.addressof" | "spirv.Variable" | "spirv.Load" | "spirv.Store" | "spirv.CopyMemory")
        && let Some(AttrValue::Str(class, _)) = attr_of(module, ctx, op, "storage_class")
        && !crate::parser::dialects::tables::spirv_class_is_host(name, module.get_string(class))
    {
        return Some(("spirv", "gpu", "khronos"));
    }
    None
}

fn dialect_of(name: &str) -> Option<(&'static str, &'static str, &'static str)> {
    if name.starts_with("spirv.") && !device_bound(name) {
        return None;
    }
    NEEDS.iter().find(|(d, _, _)| name.strip_prefix(d).is_some_and(|rest| rest.starts_with('.'))).copied()
}

#[derive(Default)]
pub struct VerifyTargetOpsPass;

impl Pass for VerifyTargetOpsPass {
    fn name(&self) -> &'static str {
        "verify-target-ops"
    }

    fn effect(&self) -> Effect {
        Effect::ReadOnly
    }

    fn run(&mut self, cx: &mut PassCx<'_>, target: OpId) -> PassResult {
        let (module, ctx) = (cx.module(), cx.ctx());
        // the functions that have a target of their own, by name
        let mut restricted: Vec<(String, OpId)> = Vec::new();
        let func = module.intern_string("func.func");
        let mut any_instruction = false;
        for (id, op) in module.ops.iter() {
            let name = module.get_string(op.name);
            any_instruction |= needs_of(module, ctx, id, name).is_some();
            if op.name == func {
                if op.sym_name.is_valid() && target_attribute(module, ctx, id).is_some() {
                    restricted.push((module.get_ident(op.sym_name).to_owned(), id));
                }
            }
        }
        if !any_instruction && restricted.is_empty() {
            return Ok(());
        }
        let mut bad = 0;
        for op in ops_under(module, target) {
            let name = module.get_string(module.op(op).name);
            if let Some((dialect, key, value)) = needs_of(module, ctx, op, name) {
                if !allowed(module, ctx, op, key, value) {
                    let here = format!("{:?}", module.target.arch()).to_lowercase();
                    cx.diagnostics().error_at(op, TargetOnlyOp::diag(name, dialect, &format!("{key} = \"{value}\""), &here));
                    bad += 1;
                }
                continue;
            }
            // a call of a function written for a target
            if name == "func.call" {
                let Some(AttrValue::SymbolRef(path, _)) = attr_of(module, ctx, op, "callee") else { continue };
                let Some(&last) = path.last() else { continue };
                let callee = module.get_ident(last);
                let Some(&(_, function)) = restricted.iter().find(|(n, _)| n == callee) else { continue };
                let Some(dict) = target_attribute(module, ctx, function).and_then(|d| ctx.get_attr(d)) else { continue };
                let mut fine = true;
                for (key, alternatives) in entries(module, ctx, dict) {
                    // one of the alternatives has to hold where the call stands
                    fine &= alternatives.iter().any(|v| allowed(module, ctx, op, &key, v));
                }
                if !fine {
                    let here = format!("{:?}", module.target.arch()).to_lowercase();
                    let needs = entries(module, ctx, dict).iter().map(|(k, v)| format!("{k} = {}", v.join("|"))).collect::<Vec<_>>().join(", ");
                    cx.diagnostics().error_at(op, TargetOnlyOp::diag(&format!("func.call @{callee}"), "a function with a target", &needs, &here));
                    bad += 1;
                }
            }
        }
        if bad == 0 { Ok(()) } else { Err(PassFailure) }
    }
}
