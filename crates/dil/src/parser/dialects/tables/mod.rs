//! The dialects of MLIR that are described by a table: `amdgpu`, `arm_neon`, `arm_sme`, `arm_sve`, `async`, `bufferization`, `emitc`, `irdl`,
//! `linalg`, `mpi`, `nvgpu`, `nvvm`, `acc`, `omp`, `pdl_interp`, `pdl`, `quant`, `rocdl`, `smt`, `spirv`, `shape`, `shard`, `sparse_tensor`, `tosa`,
//! `transform`, `vcix`, `wasmssa`, `x86`, `xegpu`, `xevm`.
//!
//! Each op is a row of [`data`] (made from the dialect pages of mlir.llvm.org by `tools/gen_mlir_dialects.py`): its name, the names of its operands and
//! results (`x?` for an optional one, `x*` for a variadic one) and what its traits say. They are written in the generic form (`"x86.avx.rsqrt"(%a) : …`),
//! which is MLIR's own and always parses; the dialect knows which ops exist (a misspelled one is reported), that an op is not given more operands
//! or results than it has, which are pure and which end a block, and the ops cross to MLIR as they are, so the JIT hands them to MLIR.
//! The VM does not run them: they are the instructions of a device, a vector unit or another compiler (`E161` when one reaches the VM's lowering).
//! The semantics of the ones that have some to lower (`linalg`, `tosa`, `async`, `shape`, …) belong to their own passes, which are separate work.

use std::{collections::HashMap, sync::OnceLock};

use crate::parser::{
    convert::dialect::{ConvertResult, IrConverter, OpConv},
    cst::{
        dialect::{CstParserResult, IrCstParser},
        parser::Parser,
    },
    rewrite::PatternSet,
    ir::{
        dialect::{dialect::IrDialect, match_rule::MatchRule},
        flags::OpFlags,
        ids::OpId,
    },
    verify::{DialectVerify, VerifyCx},
};

pub mod data;

/// The ops of MLIR's `llvm` dialect, for the dialect that is written by hand (`dialects::llvm`): which ops exist, and their arity.
pub static LLVM_TABLE: TableDialect = TableDialect::new("llvm", data::LLVM);
mod async_dialect;
pub mod shard;
mod wasm;
mod wasm_flow;
mod wasm_syntax;
mod spirv;
pub mod quant;
mod spirv_composite;
mod spirv_flow;
mod emitc;
mod sequential;
mod sequential_data;
mod sequential_more;
mod acc_more;
mod mpi;
pub mod shape;
mod shape_dynamic;
pub mod tosa;
mod tosa_more;
pub mod bufferization;
mod smt;
pub mod sparse;
mod sparse_gen;
mod sparse_generic;
mod sparse_ops;
pub mod sparse_storage;
pub mod smt_eval;
mod smt_poly;
mod smt_sat;
pub mod smt_solver;

/// What a dialect of a table does beyond knowing its ops: custom syntax, a converter, a lowering into other dialects, an interpretation in the VM.
#[derive(Clone, Copy, Default)]
pub struct Hooks {
    pub parse: Option<fn(&mut Parser, &str) -> CstParserResult>,
    pub convert: Option<fn(&mut OpConv<'_, '_>, &str) -> ConvertResult>,
    /// The dialect the lowering produces and the patterns that make it.
    pub lower: Option<(&'static str, fn(&mut PatternSet))>,
    pub exec: Option<fn(&mut crate::vm::VmFrame<'_>, OpId) -> Result<Option<crate::vm::Flow>, String>>,
    /// The dialect types that are builtin ones here, and what each is.
    /// The ops the lowering removes: they do not cross to MLIR as they are (the others of the dialect do).
    pub lowered: &'static [&'static str],
    pub types: Option<(&'static [&'static str], fn(&str, &[crate::parser::ir::ids::TypeId], &str) -> Option<crate::parser::ir::dialect::dialect::Builtin>)>,
}

struct Info {
    operands: usize,
    results: usize,
    operand_names: &'static str,
    result_names: &'static str,
    /// More than the named ones may be given (a variadic slot, or segments).
    open_operands: bool,
    open_results: bool,
    flags: OpFlags,
}

struct Parsed {
    names: &'static [&'static str],
    /// The ops that cross to MLIR as they are: those the lowering does not remove.
    mlir_names: &'static [&'static str],
    info: HashMap<&'static str, Info>,
}

pub struct TableDialect {
    name: &'static str,
    rows: &'static [&'static str],
    parsed: OnceLock<Parsed>,
    rules: OnceLock<&'static [MatchRule]>,
    hooks: Hooks,
}

impl TableDialect {
    pub const fn new(name: &'static str, rows: &'static [&'static str]) -> Self {
        Self { name, rows, parsed: OnceLock::new(), rules: OnceLock::new(), hooks: Hooks { parse: None, convert: None, lower: None, exec: None, lowered: &[], types: None } }
    }

    pub const fn with(mut self, hooks: Hooks) -> Self {
        self.hooks = hooks;
        self
    }

    fn parsed(&self) -> &Parsed {
        self.parsed.get_or_init(|| {
            let mut names = Vec::new();
            let mut info = HashMap::new();
            for row in self.rows {
                let mut cols = row.split('|');
                let name = cols.next().unwrap_or_default();
                let slots = |c: Option<&str>| -> (usize, bool) {
                    let c = c.unwrap_or_default();
                    if c.is_empty() {
                        return (0, false);
                    }
                    let list: Vec<&str> = c.split(',').collect();
                    (list.len(), list.iter().any(|s| s.ends_with('*')))
                };
                let op_col = cols.next().unwrap_or_default();
                let res_col = cols.next().unwrap_or_default();
                let (operands, variadic_in) = slots(Some(op_col));
                let (results, variadic_out) = slots(Some(res_col));
                let _regions = cols.next();
                let _successors = cols.next();
                let letters = cols.next().unwrap_or_default();
                let mut flags = OpFlags::empty();
                if letters.contains('P') {
                    flags |= OpFlags::PURE;
                }
                if letters.contains('T') {
                    flags |= OpFlags::TERMINATOR;
                }
                if letters.contains('I') {
                    flags |= OpFlags::ISOLATED_FROM_ABOVE;
                }
                let segments = letters.contains('A');
                names.push(name);
                info.insert(
                    name,
                    Info {
                        operands,
                        results,
                        operand_names: op_col,
                        result_names: res_col,
                        open_operands: variadic_in || segments,
                        open_results: variadic_out || segments,
                        flags,
                    },
                );
            }
            let mlir: Vec<&'static str> = names.iter().copied().filter(|n| !self.hooks.lowered.contains(n)).collect();
            Parsed { names: Box::leak(names.into_boxed_slice()), mlir_names: Box::leak(mlir.into_boxed_slice()), info }
        })
    }
}

impl std::fmt::Debug for TableDialect {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "TableDialect({})", self.name)
    }
}

impl IrDialect for TableDialect {
    fn name(&self) -> &'static str {
        self.name
    }

    fn match_rules(&self) -> &'static [MatchRule] {
        self.rules.get_or_init(|| {
            let prefix: &'static str = Box::leak(format!("{}.", self.name).into_boxed_str());
            // the type of a local is written `!wasmssa<local ref to i32>`: the name is the dialect's alone
            let rules = if self.name == "wasmssa" { vec![MatchRule::Prefix(prefix), MatchRule::Exact("wasmssa")] } else { vec![MatchRule::Prefix(prefix)] };
            Box::leak(rules.into_boxed_slice())
        })
    }

    fn valid_ops(&self) -> &'static [&'static str] {
        self.parsed().names
    }

    fn mlir_ops(&self) -> &'static [&'static str] {
        self.parsed().mlir_names
    }

    fn op_flags(&self, name: &str) -> OpFlags {
        self.parsed().info.get(name).map_or(OpFlags::empty(), |i| i.flags)
    }

    fn as_verifier(&self) -> Option<&dyn DialectVerify> {
        Some(self)
    }

    fn as_lsp(&self) -> Option<&dyn crate::parser::ir::dialect::lsp::DialectLsp> {
        Some(self)
    }

    fn builtin_types(&self) -> &'static [&'static str] {
        self.hooks.types.map_or(&[], |(names, _)| names)
    }

    fn builtin_type(&self, name: &str, params: &[crate::parser::ir::ids::TypeId], text: &str) -> Option<crate::parser::ir::dialect::dialect::Builtin> {
        self.hooks.types.and_then(|(_, make)| make(name, params, text))
    }

    fn as_cst_parser(&self) -> Option<&dyn IrCstParser> {
        self.hooks.parse.map(|_| self as &dyn IrCstParser)
    }

    fn as_converter(&self) -> Option<&dyn IrConverter> {
        self.hooks.convert.map(|_| self as &dyn IrConverter)
    }

    fn lowers_to(&self) -> &'static [&'static str] {
        match self.hooks.lower {
            Some((to, _)) => Box::leak(Box::new([to])),
            None => &[],
        }
    }

    fn lowering_patterns(&self, to: &str, patterns: &mut PatternSet) -> bool {
        match self.hooks.lower {
            Some((target, make)) if target == to => {
                make(patterns);
                true
            }
            _ => false,
        }
    }

    fn vm_exec(&self, frame: &mut crate::vm::VmFrame<'_>, op: OpId) -> Result<Option<crate::vm::Flow>, String> {
        match self.hooks.exec {
            Some(run) => run(frame, op),
            None => Ok(None),
        }
    }
}

impl IrCstParser for TableDialect {
    /// The dialects that have types written in their own way (`!spirv.array<4 x i32>`, `!smt.array<[K -> V]>`, quant types).
    fn parse(&self, p: &mut Parser, name: &str, ctx: crate::parser::ir::dialect::dialect::ParseContext) -> CstParserResult {
        use crate::parser::ir::dialect::dialect::ParseContext;
        match self.name {
            "spirv" => spirv::parse_type(p, name, ctx),
            "wasmssa" => wasm_syntax::parse_type(p, name, ctx),
            "smt" if ctx == ParseContext::TypeInner => smt::parse_type(p, name),
            // the types of `quant` have bodies of their own (`{0.5:10, 0.25:5}`, `i8<-8:7>`): taken as they are written
            "quant" if ctx == ParseContext::TypeInner => quant::parse_type(p, name),
            "emitc" if ctx == ParseContext::TypeInner && name == "emitc.array" => quant::parse_type(p, name),
            "sparse_tensor" => sparse::parse_attr(p, name),
            _ => CstParserResult::Skip,
        }
    }

    fn parse_op(&self, p: &mut Parser, name: &str) -> CstParserResult {
        match self.hooks.parse {
            Some(parse) if self.parsed().info.contains_key(name) => parse(p, name),
            _ => CstParserResult::Skip,
        }
    }
}

impl IrConverter for TableDialect {
    fn convert_op(&self, cx: &mut OpConv<'_, '_>, name: &str) -> ConvertResult {
        match self.hooks.convert {
            Some(convert) if self.parsed().info.contains_key(name) => convert(cx, name),
            _ => ConvertResult::Skip,
        }
    }
}

impl DialectVerify for TableDialect {
    fn verify(&self, cx: &VerifyCx<'_>, ops: &[OpId]) {
        let module = cx.module();
        let parsed = self.parsed();
        for &op in ops {
            let name = module.get_string(module.op(op).name);
            let Some(info) = parsed.info.get(name) else {
                cx.error(op, format!("`{name}` is not an op of the `{}` dialect", self.name));
                continue;
            };
            let (got_in, got_out) = (module.op(op).operands.len(), module.op(op).results.len());
            if !info.open_operands && got_in > info.operands {
                cx.error(op, format!("`{name}` takes at most {} operand(s), got {got_in}", info.operands));
            }
            if !info.open_results && got_out > info.results {
                cx.error(op, format!("`{name}` has at most {} result(s), got {got_out}", info.results));
            }
        }
    }
}

/// The patterns that unwrap a module op into the module around it (`spirv.module`): the JIT runs them before it builds, as it builds the functions of the top level.
pub fn module_patterns(set: &mut PatternSet) {
    spirv_flow::module_patterns(set);
}

/// Whether a `spirv` op that names a storage class (`storage_class`) is one a host can run: a global variable of the class, or a pointer of it.
pub fn spirv_class_is_host(op: &str, class: &str) -> bool {
    match op {
        "spirv.GlobalVariable" | "spirv.mlir.addressof" => spirv_flow::host_global_class(class),
        _ => spirv_flow::host_pointer_class(class),
    }
}

fn spirv_hooks() -> Hooks {
    let mut hooks = spirv::hooks();
    hooks.lowered = spirv::lowered();
    hooks
}

fn tosa_hooks() -> Hooks {
    let (parse, convert) = tosa::syntax();
    Hooks { parse: Some(parse), convert: Some(convert), lower: Some(("tensor", tosa::patterns)), exec: None, lowered: tosa::LOWERED, types: Some((&["tosa.shape"], tosa::shape_type)) }
}

/// One dialect for each table.
pub fn all() -> Vec<TableDialect> {
    vec![
        TableDialect::new("amdgpu", data::AMDGPU),
        TableDialect::new("arm_neon", data::ARM_NEON),
        TableDialect::new("arm_sme", data::ARM_SME),
        TableDialect::new("arm_sve", data::ARM_SVE),
        TableDialect::new("async", data::ASYNC).with(async_dialect::hooks()),
        TableDialect::new("bufferization", data::BUFFERIZATION).with(bufferization::hooks()),
        TableDialect::new("emitc", data::EMITC).with(emitc::hooks()),
        TableDialect::new("irdl", data::IRDL),
        TableDialect::new("mpi", data::MPI).with(mpi::hooks()),
        TableDialect::new("nvgpu", data::NVGPU),
        TableDialect::new("nvvm", data::NVVM),
        TableDialect::new("acc", data::ACC).with(sequential::acc()),
        TableDialect::new("omp", data::OMP).with(sequential::omp()),
        TableDialect::new("pdl_interp", data::PDL_INTERP),
        TableDialect::new("pdl", data::PDL),
        TableDialect::new("quant", data::QUANT).with(quant::hooks()),
        TableDialect::new("rocdl", data::ROCDL),
        TableDialect::new("smt", data::SMT).with(smt::hooks()),
        TableDialect::new("spirv", data::SPIRV).with(spirv_hooks()),
        TableDialect::new("shape", data::SHAPE).with(shape::hooks()),
        TableDialect::new("shard", data::SHARD).with(shard::hooks()),
        TableDialect::new("sparse_tensor", data::SPARSE_TENSOR).with(sparse::hooks()),
        TableDialect::new("tosa", data::TOSA).with(tosa_hooks()),
        TableDialect::new("transform", data::TRANSFORM),
        TableDialect::new("vcix", data::VCIX),
        TableDialect::new("wasmssa", data::WASMSSA).with(wasm::hooks()),
        TableDialect::new("x86", data::X86),
        TableDialect::new("xegpu", data::XEGPU),
        TableDialect::new("xevm", data::XEVM),
    ]
}

#[cfg(test)]
mod tests;

#[cfg(test)]
mod bufferization_tests;

#[cfg(test)]
mod async_tests;

#[cfg(test)]
mod tosa_tests;

#[cfg(test)]
mod shape_tests;

#[cfg(test)]
mod mpi_tests;

#[cfg(test)]
mod sequential_tests;

#[cfg(test)]
mod emitc_tests;

#[cfg(test)]
mod quant_tests;

#[cfg(test)]
mod spirv_tests;

#[cfg(test)]
mod spirv_flow_tests;

#[cfg(test)]
mod spirv_more_tests;

#[cfg(test)]
mod wasm_tests;

#[cfg(test)]
mod target_tests;

#[cfg(test)]
mod shard_tests;

#[cfg(test)]
mod smt_tests;

#[cfg(test)]
mod sparse_generic_tests;

#[cfg(test)]
mod sparse_model_tests;

#[cfg(test)]
mod sparse_ops_tests;

#[cfg(test)]
mod sparse_runtime_tests;

#[cfg(test)]
mod sparse_tests;

#[cfg(test)]
mod sequential_more_tests;

#[cfg(test)]
mod sequential_acc_tests;

#[cfg(test)]
mod sequential_loops_tests;

impl crate::parser::ir::dialect::lsp::DialectLsp for TableDialect {
    fn hover_op(
        &self,
        _lsp: &crate::parser::ir::dialect::lsp::LspContext<'_>,
        _op: OpId,
        op_name: &str,
    ) -> Option<String> {
        let info = self.parsed().info.get(op_name)?;
        let mut lines = Vec::new();
        if !info.operand_names.is_empty() {
            lines.push(format!("Operands: `{}`", info.operand_names));
        }
        if !info.result_names.is_empty() {
            lines.push(format!("Results: `{}`", info.result_names));
        }
        if lines.is_empty() {
            lines.push(format!("`{}` dialect operation.", self.name));
        }
        Some(lines.join("\n\n"))
    }

    fn hover_type(
        &self,
        _lsp: &crate::parser::ir::dialect::lsp::LspContext<'_>,
        type_name: &str,
    ) -> Option<String> {
        if self.builtin_types().contains(&type_name) {
            Some(format!("Builtin type `!{}.{type_name}`.", self.name))
        } else {
            None
        }
    }

    fn signature_help(
        &self,
        _lsp: &crate::parser::ir::dialect::lsp::LspContext<'_>,
        _offset: usize,
        line_prefix: &str,
    ) -> Option<crate::parser::ir::dialect::lsp::LspSignature> {
        use crate::parser::ir::dialect::lsp::{
            LspSignature, active_comma_index, line_op_and_rest,
        };
        let (op_name, rest) = line_op_and_rest(line_prefix)?;
        let info = self.parsed().info.get(op_name)?;
        if info.operand_names.is_empty() {
            return None;
        }
        let params: Vec<String> = info
            .operand_names
            .split(',')
            .map(|s| s.trim().to_owned())
            .filter(|s| !s.is_empty())
            .collect();
        if params.is_empty() {
            return None;
        }
        let inner = rest
            .trim_start()
            .strip_prefix('(')
            .unwrap_or(rest.trim_start());
        let active = active_comma_index(inner).min(params.len().saturating_sub(1) as u32);
        let label = if info.result_names.is_empty() {
            format!("\"{op_name}\"({})", info.operand_names)
        } else {
            format!("\"{op_name}\"({}) -> ({})", info.operand_names, info.result_names)
        };
        Some(LspSignature {
            label,
            documentation: None,
            parameters: params,
            active_parameter: Some(active),
        })
    }
}

#[cfg(test)]
mod sequential_acc_more_tests;
