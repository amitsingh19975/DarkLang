//! Checks of the `gpu` ops: the dimension an id asks about. (An id outside a `gpu.launch` is allowed: a function a kernel calls reads them.)

use dark_lang_diagnostics::errors::diganostic_error::{BadGpuDim, BadGpuWord};

use crate::parser::{
    ir::{attr::AttrValue, ids::OpId},
    verify::{Severity, VerifyCx, report_diag},
};

use super::GpuDialect;

/// The ops that ask about a dimension.
const WITH_DIM: &[&str] = &["gpu.thread_id", "gpu.block_id", "gpu.block_dim", "gpu.grid_dim", "gpu.global_id"];

impl crate::parser::verify::DialectVerify for GpuDialect {
    fn verify(&self, cx: &VerifyCx<'_>, ops: &[OpId]) {
        let module = cx.module();
        for &op in ops {
            let name = module.get_string(module.op(op).name);
            let word = |key: &str| {
                let k = module.attr_key(key);
                match cx.ctx().get_attr(module.op(op).attrs) {
                    Some(AttrValue::Dict(items, _)) => items.iter().find(|(x, _)| *x == k).and_then(|(_, v)| cx.ctx().get_attr(*v)).and_then(|a| match a {
                        AttrValue::Str(id, _) => Some(module.get_string(*id).to_owned()),
                        AttrValue::Id(id, _) => Some(module.get_ident(*id).to_owned()),
                        _ => None,
                    }),
                    _ => None,
                }
            };
            let (key, allowed): (&str, &[&str]) = match name {
                "gpu.all_reduce" | "gpu.subgroup_reduce" => ("op", &["add", "mul", "min", "max", "and", "or", "xor"]),
                "gpu.shuffle" => ("mode", &["idx", "up", "down", "xor"]),
                "gpu.device_prop" => (
                    "prop",
                    &[
                        "backend",
                        "kind",
                        "unified_memory",
                        "total_memory",
                        "max_threads_per_block",
                        "max_block_dim_x",
                        "max_block_dim_y",
                        "max_block_dim_z",
                        "max_grid_dim_x",
                        "max_grid_dim_y",
                        "max_grid_dim_z",
                        "shared_mem_per_block",
                        "subgroup_size",
                        "compute_units",
                        "has_f16",
                        "has_f64",
                        "has_mma",
                    ],
                ),
                _ => ("", &[]),
            };
            if !key.is_empty() {
                let found = word(key);
                if !found.as_deref().is_some_and(|f| allowed.contains(&f)) {
                    let shown = found.unwrap_or_else(|| "nothing".to_owned());
                    report_diag(cx, op, Severity::Error, BadGpuWord::diag(name, key, &allowed.join(", "), &shown));
                }
            }
            if name == "gpu.launch" {
                if let Some(device) = word("device") {
                    let known = device == "any" || device == "cpu" || dark_lang_features::gpu::GpuVendor::from_name(&device).is_some();
                    if !known {
                        report_diag(cx, op, Severity::Error, BadGpuWord::diag(name, "device", "\"any\", \"cpu\", \"nvidia\", \"amd\", \"apple\" or \"khronos\"", &device));
                    }
                }
            }
            if name == "gpu.mma" && module.op(op).operands.len() == 3 {
                for key in ["m", "n", "k"] {
                    let k = module.attr_key(key);
                    let value = match cx.ctx().get_attr(module.op(op).attrs) {
                        Some(AttrValue::Dict(items, _)) => items.iter().find(|(x, _)| *x == k).and_then(|(_, v)| cx.ctx().get_attr(*v)),
                        _ => None,
                    };
                    let positive = match value {
                        Some(AttrValue::Int(id, _)) => module.integer(*id).is_some_and(|n| *n > 0),
                        Some(AttrValue::Typed { value, .. }) => matches!(cx.ctx().get_attr(*value), Some(AttrValue::Int(id, _)) if module.integer(*id).is_some_and(|n| *n > 0)),
                        _ => false,
                    };
                    if !positive {
                        report_diag(cx, op, Severity::Error, BadGpuWord::diag(name, key, "a positive integer", "something else"));
                    }
                }
            }
            if WITH_DIM.contains(&name) {
                let key = module.attr_key("dim");
                let found = match cx.ctx().get_attr(module.op(op).attrs) {
                    Some(AttrValue::Dict(items, _)) => items.iter().find(|(k, _)| *k == key).and_then(|(_, v)| cx.ctx().get_attr(*v)),
                    _ => None,
                };
                let text = match found {
                    Some(AttrValue::Str(id, _)) => Some(module.get_string(*id).to_owned()),
                    Some(AttrValue::Id(id, _)) => Some(module.get_ident(*id).to_owned()),
                    _ => None,
                };
                if !matches!(text.as_deref(), Some("x" | "y" | "z")) {
                    let shown = text.unwrap_or_else(|| "nothing".to_owned());
                    report_diag(cx, op, Severity::Error, BadGpuDim::diag(name, &shown));
                }
            }
        }
    }
}
