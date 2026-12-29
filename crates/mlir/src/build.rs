//! Our IR to an MLIR module, built with MLIR's builder API (`melior`). No MLIR text is written or read.
//!
//! Every op is created with `OperationBuilder`: its name, operands, result types, attributes, regions and successors are taken from the IR
//! directly, blocks are created before the ops that branch to them, and the values are tracked by their MLIR handles. Types and attributes
//! are made by their constructors: integer, float and index types, `memref`, `vector` (scalable too), tensors, complex, function types and the
//! `llvm` pointer and struct types; typed integer, float and string attributes, symbols, arrays, dictionaries, dense elements (from the packed bytes),
//! and affine maps and integer sets, built expression by expression.
//!
//! The IR names the attributes of MLIR's ops as MLIR does, so most pass straight through. Where MLIR wants something else than we store (a
//! predicate as an integer, the operand segment sizes of an op with variadic operand groups, the maps of an `affine.for`, the positions and
//! element types of the `llvm` ops), the dialect that owns the op says it (`IrDialect::mlir_op_attrs`, in the terms of `ir::mlir::MlirAttr`) and
//! this module only converts what it is told: it names no op. What cannot be built is an error that names the op or the attribute, and the
//! finished module is verified by MLIR.

use std::sync::{Arc, Mutex};

use dark_lang_adt::map::{FastMap, FastSet};
use dark_lang_common::index::Index as _;
use rayon::prelude::*;
use dark_lang_dil::parser::{
    dialects::{
        affine::{
            AffineBinOp, AffineExpr as DilExpr, AffineExprId, AffineMapId, AffineSetId,
            AffineStore, MAP_KIND, SET_KIND,
        },
        llvm::LlvmTypes,
    },
    ir::{
        attr::{AttrValue, DenseData, ElemKind},
        context::Context as DilContext,
        dense::unpack_int,
        ids::{BlockId, OpId, RegionId, TypeId, ValueId},
        mlir::{MlirAttr, MlirAttrs, MlirTypes, MlirValue as Emitted, ir_attr},
        module::Module as DilModule,
        op::Op,
        types::{Dim, FloatKind, Type as DilType, VecDim},
    },
    passes::to_mlir::{Disposition, classify, fallback_copy, leftovers},
    ir::mlir::NamedGlobals,
};
use dark_lang_dil::vm::ffi::Signature;
use melior::{
    Context,
    dialect::llvm::r#type as llvm_type,
    ir::{
        AffineExpr, AffineMap, Attribute, Block, BlockLike, BlockRef, Identifier, Location, Module,
        Region, RegionLike, Type, TypeLike, Value, ValueLike,
        attribute::{
            ArrayAttribute, BoolAttribute, DenseElementsAttribute, DenseI32ArrayAttribute,
            DenseI64ArrayAttribute, DictionaryAttribute, FlatSymbolRefAttribute, FloatAttribute,
            IntegerAttribute, StridedLayoutAttribute, StringAttribute, TypeAttribute,
        },
        operation::{OperationBuilder, OperationLike, OperationMutLike},
        r#type::{FunctionType, IntegerType, MemRefType, RankedTensorType},
    },
};
use mlir_sys::{MlirBlock, MlirValue};

use crate::frontend::Compiled;

/// The module, or why it could not be built (one line per problem). The IR of `compiled` is not changed: it can be lowered for the VM
/// after (or while another thread reads it).
pub fn build<'c>(context: &'c Context, compiled: &Compiled) -> Result<Module<'c>, String> {
    build_with(context, compiled, None)
}

unsafe extern "C" {
    // `shim/lljit.cpp`: the builtin types MLIR's C API cannot make
    fn dark_mlir_f80(context: mlir_sys::MlirContext) -> mlir_sys::MlirType;
    fn dark_mlir_f128(context: mlir_sys::MlirContext) -> mlir_sys::MlirType;
    fn dark_mlir_fastmath(context: mlir_sys::MlirContext, names: *const std::ffi::c_char) -> mlir_sys::MlirAttribute;
    fn dark_mlir_overflow_flags(context: mlir_sys::MlirContext, names: *const std::ffi::c_char) -> mlir_sys::MlirAttribute;
    fn dark_mlir_vector_kind(
        context: mlir_sys::MlirContext,
        name: *const std::ffi::c_char,
    ) -> mlir_sys::MlirAttribute;
    fn dark_mlir_iterator_type(
        context: mlir_sys::MlirContext,
        name: *const std::ffi::c_char,
    ) -> mlir_sys::MlirAttribute;
    fn dark_mlir_set_gep_nowrap_flags(op: mlir_sys::MlirOperation, flags: u32);
    fn dark_wide_integer_attr(ty: mlir_sys::MlirType, words: *const u64, count: isize) -> mlir_sys::MlirAttribute;
}

/// How the reason for a module MLIR's verifier refuses begins: a bug of the compiler, not of the program.
pub(crate) const REJECTED: &str = "MLIR rejected ";

/// Verifies a module that was built: what MLIR objects to first is in the error instead of on the terminal.
fn verified(context: &Context, module: &Module, what: &str) -> Result<(), String> {
    let first = Arc::new(Mutex::new(None));
    let sink = first.clone();
    let handler = context.attach_diagnostic_handler(move |d| {
        if let Ok(mut first) = sink.lock() {
            first.get_or_insert_with(|| d.to_string());
        }
        true
    });
    let ok = module.as_operation().verify();
    context.detach_diagnostic_handler(handler);
    if ok {
        return Ok(());
    }
    let why = first.lock().ok().and_then(|mut w| w.take()).unwrap_or_default();
    Err(format!("{REJECTED}{what}: {why}"))
}

/// The builtin `f80` type.
pub(crate) fn float80(ctx: &Context) -> Type<'_> {
    // SAFETY: a type of this context, made by MLIR's own constructor
    unsafe { Type::from_raw(dark_mlir_f80(ctx.to_raw())) }
}

/// The builtin `f128` type.
pub(crate) fn float128(ctx: &Context) -> Type<'_> {
    // SAFETY: as above
    unsafe { Type::from_raw(dark_mlir_f128(ctx.to_raw())) }
}

/// [`build`], and the static data the program defines (`llvm.mlir.global`, what `memref.global` lowers to) goes into the shared `runtime`:
/// the module only declares those symbols, [`crate::orc::OrcJit::publish`] makes them resolve to the runtime's bytes.
pub fn build_with<'c>(
    context: &'c Context,
    compiled: &Compiled,
    runtime: Option<&dark_lang_common::runtime::Runtime>,
) -> Result<Module<'c>, String> {
    build_impl(context, compiled, runtime, None, true)
}

/// Whether the function `name` gets a `name$boxed` entry the VM can call: its parameters and result are single values.
/// One that passes a struct by value gets none, and stays in the VM.
pub(crate) fn has_entry(compiled: &Compiled, name: &str) -> bool {
    let module = &compiled.module;
    module.block_ops(module.module_block()).any(|op| {
        let data = module.op(op);
        data.sym_name.is_valid()
            && module.get_ident(data.sym_name) == name
            && matches!(ir_attr(&compiled.ctx, module, op, "function_type"), Some(MlirAttr::Ir(AttrValue::Type(ty, _)))
                if Signature::of(&compiled.ctx, ty, false).and_then(Signature::scalars).is_ok())
    })
}

/// A module with only the functions in `only` defined (and their `f$boxed` entries); every other function of the program is declared, so a
/// call to one compiled earlier in the same JIT resolves to it. The static data is declared in every module and put in the runtime when
/// `register_data` (once per program). This is how the tiering thread compiles a function and what it calls, not the whole program.
pub fn build_functions<'c>(
    context: &'c Context,
    compiled: &Compiled,
    runtime: Option<&dark_lang_common::runtime::Runtime>,
    only: &FastSet<String>,
    register_data: bool,
) -> Result<Module<'c>, String> {
    build_impl(context, compiled, runtime, Some(only), register_data)
}

/// What the runtime saw a function do: arguments that were the same value in every call so far (`args`: parameter position and value; integers and `index`).
/// The function is then built three times: its code as written (`f$gen`), the same with those parameters replaced by the constants (`f$spec`), and `f`
/// itself, which checks the arguments and calls one or the other. No deoptimization is needed: a call that does not fit takes the code as written.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Speculation {
    pub function: String,
    pub args: Vec<(usize, i64)>,
    /// The sizes of the memref parameters that were the same every time: parameter, dimension, size.
    pub dims: Vec<(usize, usize, i64)>,
    /// The floating point parameters that were the same bit for bit: parameter and the `f64` bits (an `f32` is its value as an `f64`).
    pub floats: Vec<(usize, u64)>,
    /// The strides of memref parameters that were constant across profiled calls: `(param, dim, stride)` (e.g. `1` = contiguous).
    pub strides: Vec<(usize, usize, i64)>,
    /// Pairs of memref parameters whose backing memory ranges were disjoint across all profiled calls (`llvm.noalias` + `NoAlias` fact).
    pub noalias_pairs: Vec<(usize, usize)>,
    /// Struct/enum parameters whose field-0 tag was constant across profiled calls: `(param, tag)` (`HotVariant` fact + constant tag folding).
    pub hot_tags: Vec<(usize, i64)>,
    /// The address of two counters (16 bytes the runtime owns, zeroed): how many calls fit the bet, and how many did not. 0 for none.
    pub counters: usize,
}

/// Builds a specialized DIL clone of `compiled.module` for `f$spec` whenever the speculation
/// carries `noalias_pairs` (attaching `{noalias}` to `arg_attrs` so LLVM receives `noalias`) or
/// runtime-proven facts (`Contiguous`, `NoAlias`, `ExactLen`, `HotVariant`) that can fire
/// Stage 1 `rewrite` (`hl-egraph`) rules on `f$spec`.
fn prepare_spec_module(
    compiled: &Compiled,
    speculation: &Speculation,
) -> Option<(DilModule, OpId)> {
    let has_rewrite_rules = compiled
        .module
        .block_ops(compiled.module.module_block())
        .any(|o| compiled.module.get_string(compiled.module.op(o).name) == "rewrite.rule");
    let has_facts = !speculation.dims.is_empty()
        || !speculation.strides.is_empty()
        || !speculation.noalias_pairs.is_empty()
        || !speculation.hot_tags.is_empty();
    let target_has_spec_opportunity = has_facts
        && dark_lang_dil::parser::passes::hl_egraph::func_has_spec_opportunity(
            &compiled.module,
            &speculation.function,
        );
    if speculation.noalias_pairs.is_empty()
        && !(has_rewrite_rules && has_facts)
        && !target_has_spec_opportunity
    {
        return None;
    }

    let mut cloned = compiled.module.clone();
    let func_op = cloned
        .block_ops(cloned.module_block())
        .find(|&o| {
            let d = cloned.op(o);
            d.sym_name.is_valid()
                && cloned.get_ident(d.sym_name) == speculation.function
                && d.regions.iter().any(|&r| !cloned.region(r).blocks.is_empty())
        })?;

    // Attach `{noalias}` to `arg_attrs` on `f$spec` and feed JIT-speculated facts into Stage 1
    // `hl-egraph`, `devirtualize`, `niche-simd`, and `shaped-schedule` so runtime-proven invariants
    // (`Contiguous`, `NoAlias`, `ExactLen`, `HotVariant`) directly unlock rewrites, vectorization,
    // and loop scheduling on `f$spec`!
    let mut noalias_params: Vec<usize> = Vec::new();
    for &(a, b) in &speculation.noalias_pairs {
        if !noalias_params.contains(&a) {
            noalias_params.push(a);
        }
        if !noalias_params.contains(&b) {
            noalias_params.push(b);
        }
    }
    let mut extra_facts: Vec<(usize, String, Option<i64>)> = Vec::new();
    if has_rewrite_rules && has_facts {
        for &(p, d, sz) in &speculation.dims {
            if d == 0 {
                extra_facts.push((p, "ExactLen".to_owned(), Some(sz)));
            }
        }
        for &(p, _, st) in &speculation.strides {
            if st == 1 {
                extra_facts.push((p, "Contiguous".to_owned(), None));
                extra_facts.push((p, "UnitStride".to_owned(), None));
            }
        }
        for &(a, b) in &speculation.noalias_pairs {
            extra_facts.push((a, "NoAlias".to_owned(), None));
            extra_facts.push((b, "NoAlias".to_owned(), None));
        }
        for &(p, tag) in &speculation.hot_tags {
            extra_facts.push((p, "HotVariant".to_owned(), Some(tag)));
            if tag == 1 {
                extra_facts.push((p, "IsSome".to_owned(), None));
            }
        }
    }
    dark_lang_dil::parser::passes::hl_egraph::run_on_function_with_facts(
        &compiled.ctx,
        &mut cloned,
        &speculation.function,
        &noalias_params,
        &extra_facts,
    );

    if target_has_spec_opportunity {
        dark_lang_dil::parser::passes::hl_egraph::run_speculated_opt_passes(
            &compiled.ctx,
            &mut cloned,
        );
    }

    Some((cloned, func_op))
}

fn collect_known_values(
    ctx: &DilContext,
    module: &DilModule,
    op: OpId,
    speculation: &Speculation,
) -> Vec<(ValueId, i64)> {
    let mut known = crate::speculate::known_sizes(ctx, module, op, &speculation.dims);
    known.extend(crate::speculate::known_strides(ctx, module, op, &speculation.strides));
    known.extend(crate::speculate::known_tags(ctx, module, op, &speculation.hot_tags));
    known
}

/// [`build_functions`] with a speculation about one of the functions (see [`Speculation`]). The speculation is dropped, and the function built as
/// it is, when the function is not in `only`, or has ops that need a lowering first.
pub fn build_speculative<'c>(
    context: &'c Context,
    compiled: &Compiled,
    runtime: Option<&dark_lang_common::runtime::Runtime>,
    only: &FastSet<String>,
    register_data: bool,
    speculation: &Speculation,
) -> Result<Module<'c>, String> {
    build_impl_with(
        context,
        compiled,
        runtime,
        Some(only),
        register_data,
        Some(speculation),
    )
}

/// A function to copy privately into a module so LLVM can inline it, and the bet on it, when there is one (the copy is then the check and the two ways, all
/// private, and a call that passes the constants it was bet on goes straight to the specialized one).
#[derive(Clone, Debug)]
pub struct Inline {
    pub name: String,
    pub speculation: Option<Speculation>,
    /// The copy is a function of its own, public with an entry like any other (a function made again at another level: see `Native::upgrade`).
    pub public: bool,
    /// Which module of functions made again the copy is for (0 for the first making): a private copy of the same function in another module needs a name of its
    /// own, as the JIT keeps one namespace.
    pub generation: u32,
    /// The function is not copied: it was made again earlier as `f$full`, and the calls of it in this module go there (a declaration of it is all that is made).
    pub external: bool,
}

impl Inline {
    /// The name of the copy: `f$inl` (private, for the module that inlines it), or `f$full` (a function of its own, made again at another level).
    pub fn copy_name(&self) -> String {
        match (self.public || self.external, self.generation) {
            (true, _) => format!("{}$full", self.name),
            (false, 0) => format!("{}$inl", self.name),
            (false, g) => format!("{}$inl{g}", self.name),
        }
    }
}

/// [`build_functions`], with a bet about one function and private copies of other functions in the module (`inlines`): every call to one of those goes to
/// its copy, which LLVM can inline into the caller even though the function itself was compiled in a module of its own earlier. Which to copy is for the
/// caller to say ([`crate::inline`]).
pub fn build_with_inlines<'c>(
    context: &'c Context,
    compiled: &Compiled,
    runtime: Option<&dark_lang_common::runtime::Runtime>,
    only: &FastSet<String>,
    register_data: bool,
    speculation: Option<&Speculation>,
    inlines: &[Inline],
) -> Result<Module<'c>, String> {
    build_impl_inlining(
        context,
        compiled,
        runtime,
        Some(only),
        register_data,
        speculation,
        inlines,
    )
}

/// A new bet on a function whose first bet did not hold: a module with the function specialized again (`specialized`) and a new guard (`guard`, with its boxed
/// entry) in front of it and of the function as written (`generic`, defined in a module added before).
pub fn build_rebet<'c>(
    context: &'c Context,
    compiled: &Compiled,
    speculation: &Speculation,
    generic: &str,
    specialized: &str,
    guard: &str,
) -> Result<Module<'c>, String> {
    let location = Location::unknown(context);
    let mut module = Module::new(location);
    let target = &compiled.module.target;
    if target.pointer_width() != 64 {
        return Err("the MLIR path builds for 64 bit targets".into());
    }
    {
        let mut operation = module.as_operation_mut();
        operation.set_attribute(
            "llvm.target_triple",
            StringAttribute::new(context, &target.triple.llvm_string()).into(),
        );
    }
    let body = module.body();
    let mut main = Builder::new(context, &compiled.module, &compiled.ctx);
    let op = compiled
        .module
        .block_ops(compiled.module.module_block())
        .find(|&o| {
            let d = compiled.module.op(o);
            d.sym_name.is_valid()
                && compiled.module.get_ident(d.sym_name) == speculation.function
                && d.regions
                    .iter()
                    .any(|&r| !compiled.module.region(r).blocks.is_empty())
        })
        .ok_or_else(|| format!("no function {}", speculation.function))?;
    if !leftovers(&compiled.ctx, &compiled.module, op, &Default::default()).is_empty() {
        return Err("a function with ops that need a lowering first".into());
    }
    let spec_prep = prepare_spec_module(compiled, speculation);
    if let Some((ref spec_mod, spec_op)) = spec_prep {
        let mut spec_builder = Builder::new(context, spec_mod, &compiled.ctx);
        spec_builder.rename = Some(specialized.to_owned());
        spec_builder.spec_args = Some(speculation.args.clone());
        spec_builder.spec_floats = Some(speculation.floats.clone());
        spec_builder.known = collect_known_values(&compiled.ctx, spec_mod, spec_op, speculation);
        spec_builder.place(spec_op, &body)?;
    } else {
        main.rename = Some(specialized.to_owned());
        main.spec_args = Some(speculation.args.clone());
        main.spec_floats = Some(speculation.floats.clone());
        main.known = collect_known_values(&compiled.ctx, &compiled.module, op, speculation);
        let placed = main.place(op, &body);
        main.rename = None;
        main.spec_args = None;
        main.spec_floats = None;
        main.known.clear();
        placed?;
    }
    main.reset();
    let Some(MlirAttr::Ir(AttrValue::Type(function_type, _))) =
        ir_attr(&compiled.ctx, &compiled.module, op, "function_type")
    else {
        return Err("no function type".into());
    };
    let Some(DilType::Func(types)) = compiled.ctx.get_type(function_type.base()).cloned() else {
        return Err("not a function type".into());
    };
    let inputs = types.inputs.iter().map(|t| main.ty(*t)).collect::<Result<Vec<_>, _>>()?;
    let outputs = types.outputs.iter().map(|t| main.ty(*t)).collect::<Result<Vec<_>, _>>()?;
    crate::speculate::declare(context, &body, generic, main.line_of(op), &inputs, &outputs)?;
    crate::speculate::add_guard(
        context,
        &body,
        guard,
        generic,
        specialized,
        main.line_of(op),
        &inputs,
        &outputs,
        &speculation.args,
        &speculation.dims,
        &speculation.floats,
        &speculation.strides,
        &speculation.noalias_pairs,
        &speculation.hot_tags,
        speculation.counters,
        false,
    )?;
    // (a boxed entry has no struct by value: it is only passed to a C function the program declares)
    let sig = Signature::of(&compiled.ctx, function_type, false).and_then(Signature::scalars)?;
    let params = sig
        .params
        .iter()
        .zip(&types.inputs)
        .map(|(k, t)| Ok((*k, main.ty(*t)?)))
        .collect::<Result<Vec<_>, String>>()?;
    let ret = match (sig.ret, types.outputs.first()) {
        (dark_lang_dil::vm::ffi::Kind::Void, _) | (_, None) => None,
        (k, Some(t)) => Some((k, main.ty(*t)?)),
    };
    crate::boxed::add_wrapper(context, &body, guard, main.line_of(op), &params, ret)?;
    for helper in main.helpers.clone() {
        crate::boxed::declare_helper(context, &body, &helper)?;
    }
    verified(context, &module, "the new bet")?;
    Ok(module)
}

mod externs;

fn build_impl<'c>(
    context: &'c Context,
    compiled: &Compiled,
    runtime: Option<&dark_lang_common::runtime::Runtime>,
    only: Option<&FastSet<String>>,
    register_data: bool,
) -> Result<Module<'c>, String> {
    build_impl_with(context, compiled, runtime, only, register_data, None)
}

fn build_impl_with<'c>(
    context: &'c Context,
    compiled: &Compiled,
    runtime: Option<&dark_lang_common::runtime::Runtime>,
    only: Option<&FastSet<String>>,
    register_data: bool,
    speculation: Option<&Speculation>,
) -> Result<Module<'c>, String> {
    build_impl_inlining(context, compiled, runtime, only, register_data, speculation, &[])
}

fn build_impl_inlining<'c>(
    context: &'c Context,
    compiled: &Compiled,
    runtime: Option<&dark_lang_common::runtime::Runtime>,
    only: Option<&FastSet<String>>,
    register_data: bool,
    speculation: Option<&Speculation>,
    inlines: &[Inline],
) -> Result<Module<'c>, String> {
    build_impl_data(context, compiled, runtime, only, register_data, speculation, inlines, None)
}

/// The static data a program defines (`llvm.mlir.global`, `memref.global`): name, bytes, alignment, whether it is constant. A `.dilm` file of MLIR items
/// stores each global as an item with these.
pub fn static_data(context: &Context, compiled: &Compiled) -> Result<Vec<dark_lang_dil::parser::ir::mlir::MlirData>, String> {
    declarations(context, compiled).map(|(_, data)| data)
}

/// The module that defines no function (`build_functions` of an empty set: every function declared) and the static data of the
/// program ([`static_data`]), from one build.
pub fn declarations<'c>(
    context: &'c Context,
    compiled: &Compiled,
) -> Result<(Module<'c>, Vec<dark_lang_dil::parser::ir::mlir::MlirData>), String> {
    let mut data = Vec::new();
    let none = FastSet::default();
    let module = build_impl_data(context, compiled, None, Some(&none), false, None, &[], Some(&mut data))?;
    Ok((module, data))
}

#[allow(clippy::too_many_arguments)]
fn build_impl_data<'c>(
    context: &'c Context,
    compiled: &Compiled,
    runtime: Option<&dark_lang_common::runtime::Runtime>,
    only: Option<&FastSet<String>>,
    register_data: bool,
    speculation: Option<&Speculation>,
    inlines: &[Inline],
    data_out: Option<&mut Vec<dark_lang_dil::parser::ir::mlir::MlirData>>,
) -> Result<Module<'c>, String> {
    // a function the program defines, and whether this module defines it
    let is_function = |op: OpId| {
        let data = compiled.module.op(op);
        data.sym_name.is_valid()
            && data
                .regions
                .iter()
                .any(|&r| !compiled.module.region(r).blocks.is_empty())
            && ir_attr(&compiled.ctx, &compiled.module, op, "function_type").is_some()
    };
    let wanted = |op: OpId| {
        only.is_none_or(|set| {
            set.contains(compiled.module.get_ident(compiled.module.op(op).sym_name))
        })
    };
    let mut defined = Vec::new();
    let mut helpers = std::collections::BTreeSet::new();
    let location = Location::unknown(context);
    let mut module = Module::new(location);
    {
        let target = &compiled.module.target;
        // MLIR reads the width of `index` from a data layout attribute that has no constructor; 64 bits is its default
        if target.pointer_width() != 64 {
            return Err(format!(
                "a pointer width of {} bits: the MLIR path builds for 64 bit targets",
                target.pointer_width()
            ));
        }
        let mut operation = module.as_operation_mut();
        operation.set_attribute(
            "llvm.target_triple",
            StringAttribute::new(context, &target.triple.llvm_string()).into(),
        );
    }
    let body = module.body();
    let mut errors = Vec::new();
    let mut main = Builder::new(context, &compiled.module, &compiled.ctx);
    main.partial = only.is_some();
    let named = main.named.clone();
    main.aliases = inlines
        .iter()
        .map(|n| (n.name.clone(), n.copy_name()))
        .collect();
    let tops: Vec<OpId> = compiled.module.block_ops(compiled.module.module_block()).collect();
    // which have an MLIR form all through: a walk of every body, which changes nothing, so side by side
    let converted: Vec<bool> = tops
        .par_iter()
        .map(|&op| leftovers(&compiled.ctx, &compiled.module, op, &named).is_empty())
        .collect();
    for (&op, &converted) in tops.iter().zip(&converted) {
        main.reset();
        let own_name = if compiled.module.op(op).sym_name.is_valid() {
            compiled.module.get_ident(compiled.module.op(op).sym_name)
        } else {
            ""
        };
        // (the copy for inlining of a function is made here, once, and the function itself is declared or defined as usual)
        let copy = inlines.iter().find(|n| n.name == own_name);
        if let Some(external) = copy.filter(|c| c.external && is_function(op)) {
            main.rename = Some(external.copy_name());
            main.declare_only = true;
            let placed = main.place(op, &body);
            main.rename = None;
            main.declare_only = false;
            if let Err(e) = placed {
                errors.push(e);
            }
            main.reset();
        } else if !own_name.is_empty() && copy.is_some() && is_function(op) {
            if converted {
                // (a copy that is a function of its own keeps its calls of itself: they go to the copy, not to the function it replaces)
                let private = !copy.is_some_and(|c| c.public);
                let alias = if private { main.aliases.remove(own_name) } else { None };
                let base = copy.map_or_else(|| format!("{own_name}$inl"), Inline::copy_name);
                let placed = match copy.and_then(|c| c.speculation.as_ref()) {
                    Some(s) => speculate_function(context, compiled, &mut main, &body, op, s, &base, private),
                    None => {
                        main.rename = Some(base);
                        main.private_next = private;
                        let placed = main.place(op, &body);
                        main.rename = None;
                        main.private_next = false;
                        placed
                    }
                };
                if let Some(alias) = alias {
                    main.aliases.insert(own_name.to_owned(), alias);
                }
                if let Err(e) = placed {
                    errors.push(e);
                }
                defined.append(&mut main.data);
                helpers.extend(main.helpers.drain(..));
                main.reset();
            } else {
                // the ops with no MLIR form are lowered on a copy of the function first, as for the function itself: the copy
                // exists either way (its boxed entry and the calls made to it name it)
                let private = !copy.is_some_and(|c| c.public);
                let base = copy.map_or_else(|| format!("{own_name}$inl"), Inline::copy_name);
                match fallback_copy(&compiled.ctx, &compiled.module, op) {
                    Ok((scratch, root)) if scratch.ops.get(root).is_none() => drop(scratch),
                    Ok((scratch, root)) => {
                        let mut lowered = Builder::new(context, &scratch, &compiled.ctx);
                        lowered.rename = Some(base);
                        lowered.private_next = private;
                        if let Err(e) = lowered.place(root, &body) {
                            errors.push(e);
                        }
                        defined.append(&mut lowered.data);
                        helpers.extend(lowered.helpers.drain(..));
                    }
                    Err(report) => errors.push(report),
                }
            }
        }
        if is_function(op) && !wanted(op) {
            // defined by a module added earlier: only declared here
            main.declare_only = true;
            let placed = if converted {
                main.place(op, &body).map(|_| ())
            } else {
                // a function with no MLIR form (`wasmssa.func`, `spirv.func`) is declared as what it is lowered to
                match fallback_copy(&compiled.ctx, &compiled.module, op) {
                    // (an op that lowers to nothing is gone from the copy, and has nothing to declare)
                    Ok((scratch, root)) if scratch.ops.get(root).is_none() => {
                        drop(scratch);
                        Ok(())
                    }
                    Ok((scratch, root)) => {
                        let mut copy = Builder::new(context, &scratch, &compiled.ctx);
                        copy.declare_only = true;
                        copy.place(root, &body).map(|_| ())
                    }
                    Err(report) => Err(report),
                }
            };
            main.declare_only = false;
            if let Err(e) = placed {
                errors.push(e);
            }
            continue;
        }
        if converted {
            // an op that defines no symbol (a top-level operation of some dialect) has no name to match
            let name = if compiled.module.op(op).defines_symbol() {
                compiled.module.get_ident(compiled.module.op(op).sym_name)
            } else {
                ""
            };
            let speculate = speculation
                .filter(|s| {
                    s.function == name
                        && is_function(op)
                        && !(s.args.is_empty()
                            && s.dims.is_empty()
                            && s.floats.is_empty()
                            && s.strides.is_empty()
                            && s.noalias_pairs.is_empty()
                            && s.hot_tags.is_empty())
                });
            if let Some(s) = speculate {
                match speculate_function(context, compiled, &mut main, &body, op, s, name, false) {
                    Ok(()) => {}
                    Err(e) => errors.push(e),
                }
            } else if let Err(e) = main.place(op, &body) {
                // built from the IR as it is
                errors.push(e);
            }
            defined.append(&mut main.data);
            helpers.extend(main.helpers.drain(..));
        } else {
            // the ops with no MLIR form are lowered the normal way on a copy of the function; the IR is not touched
            match fallback_copy(&compiled.ctx, &compiled.module, op) {
                // (a declaration that lowers to nothing, like an `omp.declare_reduction`, is gone from the copy)
                Ok((scratch, root)) if scratch.ops.get(root).is_none() => drop(scratch),
                Ok((scratch, root)) => {
                    let mut copy = Builder::new(context, &scratch, &compiled.ctx);
                    if let Err(e) = copy.place(root, &body) {
                        errors.push(e);
                    }
                    defined.append(&mut copy.data);
                    helpers.extend(copy.helpers.drain(..));
                }
                Err(report) => errors.push(report),
            }
        }
    }
    // the functions the host provides, called by name and not declared in the program: declared here as the calls use them
    if let Err(e) = externs::declare(context, &compiled.module, &compiled.ctx, &mut main, &body) {
        errors.push(e);
    }
    // the helpers the converted ops call (emulated floats)
    for helper in &helpers {
        if let Err(e) = crate::boxed::declare_helper(context, &body, helper) {
            errors.push(e);
        }
    }
    // every function whose signature is scalars and pointers gets the boxed entry its cell is patched to (`crate::boxed`)
    main.reset();
    for op in compiled
        .module
        .block_ops(compiled.module.module_block())
        .collect::<Vec<_>>()
    {
        let data = compiled.module.op(op);
        let public_copy = data.sym_name.is_valid()
            && inlines.iter().any(|n| n.public && n.name == compiled.module.get_ident(data.sym_name));
        let defined = is_function(op) && (wanted(op) || public_copy);
        // a generic function is no entry: `gen-specialize` makes its instances, and drops it;
        // a `cc = "naked"` function has no standard ABI, so it gets no `$boxed` wrapper either
        let generic = ir_attr(&compiled.ctx, &compiled.module, op, "generics").is_some();
        let naked = matches!(
            ir_attr(&compiled.ctx, &compiled.module, op, "cc"),
            Some(MlirAttr::Ir(AttrValue::Str(s, _))) if compiled.module.get_string(s) == "naked"
        );
        let Some(MlirAttr::Ir(AttrValue::Type(function_type, _))) =
            ir_attr(&compiled.ctx, &compiled.module, op, "function_type").filter(|_| defined && !generic && !naked)
        else {
            continue;
        };
        let (Ok(sig), Some(DilType::Func(types))) = (
            Signature::of(&compiled.ctx, function_type, false).and_then(Signature::scalars),
            compiled.ctx.get_type(function_type.base()).cloned(),
        ) else {
            continue;
        };
        let params: Result<Vec<_>, String> = sig
            .params
            .iter()
            .zip(&types.inputs)
            .map(|(k, t)| Ok((*k, main.ty(*t)?)))
            .collect();
        let ret = match (sig.ret, types.outputs.first()) {
            (dark_lang_dil::vm::ffi::Kind::Void, _) | (_, None) => Ok(None),
            (k, Some(t)) => main.ty(*t).map(|ty| Some((k, ty))),
        };
        match (params, ret) {
            (Ok(params), Ok(ret)) => {
                let name = compiled.module.get_ident(data.sym_name);
                // (the function as written has an entry too: where a bet that did not pay is given up to)
                let also = speculation
                    .filter(|s| s.function == name && !(s.args.is_empty() && s.dims.is_empty() && s.floats.is_empty()))
                    .map(|_| format!("{name}$gen"));
                let own = wanted(op).then(|| name.to_owned());
                let copy = public_copy.then(|| format!("{name}$full"));
                for wrapped in own.into_iter().chain(also.filter(|_| wanted(op))).chain(copy) {
                    if let Err(e) = crate::boxed::add_wrapper(
                        context,
                        &body,
                        &wrapped,
                        main.line_of(op),
                        &params,
                        ret,
                    ) {
                        errors.push(e);
                    }
                }
            }
            (Err(e), _) | (_, Err(e)) => errors.push(e),
        }
    }
    if !errors.is_empty() {
        return Err(errors.join("\n"));
    }
    if let Err(why) = verified(context, &module, "the module it was built") {
        if std::env::var_os("DARK_DUMP_MLIR").is_some() {
            eprintln!("{}", module.as_operation());
        }
        return Err(why);
    }
    if let Some(out) = data_out {
        out.extend(defined.iter().cloned());
    }
    if let Some(runtime) = runtime.filter(|_| register_data) {
        for d in &defined {
            // the VM that shares the runtime put the program's data there when it added the source: the code built here uses the same bytes
            if runtime.lookup(&d.name).is_some() {
                continue;
            }
            if d.constant {
                runtime.add_data(&d.name, &d.bytes, d.align)?;
            } else {
                let id = runtime.add_zeroed(&d.name, d.bytes.len(), d.align)?;
                // SAFETY: just created, nothing else refers to it yet
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        d.bytes.as_ptr(),
                        runtime.data_address(id).ok_or("no address")? as *mut u8,
                        d.bytes.len(),
                    )
                };
            }
        }
    }
    Ok(module)
}

/// Builds the function `op` of a speculation (see [`Speculation`]): as written under `f$gen`, with the constants under `f$spec`, and the guard as `f`.
fn speculate_function<'c>(
    context: &'c Context,
    compiled: &Compiled,
    main: &mut Builder<'c, '_>,
    body: &BlockRef<'c, '_>,
    op: OpId,
    speculation: &Speculation,
    base: &str,
    private: bool,
) -> Result<(), String> {
    let name = &speculation.function;
    let (generic, specialized) = (format!("{base}$gen"), format!("{base}$spec"));
    main.reset();
    main.rename = Some(generic.clone());
    main.private_next = private;
    let placed = main.place(op, body);
    main.rename = None;
    main.private_next = false;
    placed?;
    let spec_prep = prepare_spec_module(compiled, speculation);
    if let Some((ref spec_mod, spec_op)) = spec_prep {
        let mut spec_builder = Builder::new(context, spec_mod, &compiled.ctx);
        spec_builder.rename = Some(specialized.clone());
        spec_builder.private_next = private;
        spec_builder.spec_args = Some(speculation.args.clone());
        spec_builder.spec_floats = Some(speculation.floats.clone());
        spec_builder.known = collect_known_values(&compiled.ctx, spec_mod, spec_op, speculation);
        spec_builder.place(spec_op, body)?;
    } else {
        main.reset();
        main.rename = Some(specialized.clone());
        main.private_next = private;
        main.spec_args = Some(speculation.args.clone());
        main.spec_floats = Some(speculation.floats.clone());
        main.known = collect_known_values(&compiled.ctx, &compiled.module, op, speculation);
        let placed = main.place(op, body);
        main.rename = None;
        main.private_next = false;
        main.spec_args = None;
        main.spec_floats = None;
        main.known.clear();
        placed?;
    }
    main.reset();
    let Some(MlirAttr::Ir(AttrValue::Type(function_type, _))) =
        ir_attr(&compiled.ctx, &compiled.module, op, "function_type")
    else {
        return Err(format!("{name} has no function type"));
    };
    let Some(DilType::Func(sig)) = compiled.ctx.get_type(function_type.base()).cloned() else {
        return Err(format!("{name}: not a function type"));
    };
    let inputs = sig
        .inputs
        .iter()
        .map(|t| main.ty(*t))
        .collect::<Result<Vec<_>, _>>()?;
    let outputs = sig
        .outputs
        .iter()
        .map(|t| main.ty(*t))
        .collect::<Result<Vec<_>, _>>()?;
    crate::speculate::add_guard(
        context,
        body,
        base,
        &generic,
        &specialized,
        main.line_of(op),
        &inputs,
        &outputs,
        &speculation.args,
        &speculation.dims,
        &speculation.floats,
        &speculation.strides,
        &speculation.noalias_pairs,
        &speculation.hot_tags,
        speculation.counters,
        private,
    )
}

/// The file name of the locations the ops are built with when nothing else is said (the debugger maps the line numbers back to the program text).
pub const SOURCE_FILE: &str = "source";

thread_local! {
    static SOURCE_NAME: std::cell::RefCell<String> = std::cell::RefCell::new(SOURCE_FILE.to_owned());
}

/// The file name the locations of the modules built on this thread carry: `source`, or what [`set_source_name`] said (a real path, so that a
/// debugger finds the file).
pub fn source_name() -> String {
    SOURCE_NAME.with(|n| n.borrow().clone())
}

/// Sets the file name for the modules built on this thread from now on.
pub fn set_source_name(name: &str) {
    SOURCE_NAME.with(|n| *n.borrow_mut() = name.to_owned());
}

/// The module for continuing `func` of an IR module (what the VM interprets, lowered) from its block number `header` in native code, with the
/// signature of its boxed entry `{name}$boxed`: a function `name` whose parameters are what [`dark_lang_dil::vm::osr::plan`] says the loop needs,
/// which runs the blocks reachable from the header and returns what `func` returns. Every function of the module is declared (the calls go through
/// the entry cells of the shared runtime) and the static data is the runtime's already.
pub fn build_osr<'c>(
    context: &'c Context,
    dil: &std::sync::Arc<DilContext>,
    ours: &DilModule,
    func: OpId,
    header: usize,
    name: &str,
) -> Result<(Module<'c>, Signature), String> {
    build_osr_with(context, dil, ours, func, header, name, &FastMap::default(), &[], &[], &[])
}

/// An upgrade poll inserted at a loop header inside a quick-tier OSR continuation: when the atomic
/// cell at `cell` becomes non-zero, execution tail-calls the full-tier OSR entry with `inputs`.
pub struct OsrPoll {
    pub block: BlockId,
    pub cell: u64,
    pub inputs: Vec<ValueId>,
}

/// [`build_osr`] with private copies of functions the loop calls (`inlines`, see [`build_with_inlines`]): LLVM inlines them into the continuation, which a
/// call through the entry cell of a function made in another module cannot be.
///
/// `polls` installs upgrade polls at loop headers inside quick-tier OSR code; `extra_entries` emits
/// additional direct OSR entry functions (`(header_index, symbol_name)`) in the same module so
/// full-tier code covers secondary loops reachable from `header` in one compilation unit.
#[allow(clippy::too_many_arguments)]
pub fn build_osr_inlining<'c>(
    context: &'c Context,
    dil: &std::sync::Arc<DilContext>,
    ours: &DilModule,
    func: OpId,
    header: usize,
    name: &str,
    inlines: &[Inline],
    polls: &[OsrPoll],
    extra_entries: &[(usize, String)],
) -> Result<(Module<'c>, Signature), String> {
    build_osr_with(
        context,
        dil,
        ours,
        func,
        header,
        name,
        &FastMap::default(),
        inlines,
        polls,
        extra_entries,
    )
}

/// Where native code gives a call back to the interpreter, at a block that never ran: the VM's entry that runs the function on from there, and how the values
/// go into its slots (see [`dark_lang_dil::vm::deopt`]).
#[derive(Clone)]
pub struct DeoptStub {
    /// The symbol the entry is exported as (the runtime's exports resolve it).
    pub symbol: String,
    /// The values it takes: the block's arguments first, then what the block uses from before.
    pub inputs: Vec<ValueId>,
    pub header_args: usize,
    /// How each travels in a slot, and what the function returns.
    pub params: Vec<dark_lang_dil::vm::ffi::Kind>,
    pub ret: dark_lang_dil::vm::ffi::Kind,
}

/// The whole function `func` of the VM's module as native code named `name`, without the blocks in `stubs`, which hand the call to the interpreter. The
/// signature is that of `func`.
pub fn build_deopt<'c>(
    context: &'c Context,
    dil: &std::sync::Arc<DilContext>,
    ours: &DilModule,
    func: OpId,
    name: &str,
    stubs: &FastMap<BlockId, DeoptStub>,
) -> Result<(Module<'c>, Signature), String> {
    build_osr_with(context, dil, ours, func, 0, name, stubs, &[], &[], &[])
}

#[allow(clippy::too_many_arguments)]
fn build_osr_with<'c>(
    context: &'c Context,
    dil: &std::sync::Arc<DilContext>,
    ours: &DilModule,
    func: OpId,
    header: usize,
    name: &str,
    stubs: &FastMap<BlockId, DeoptStub>,
    inlines: &[Inline],
    polls: &[OsrPoll],
    extra_entries: &[(usize, String)],
) -> Result<(Module<'c>, Signature), String> {
    let location = Location::unknown(context);
    let mut module = Module::new(location);
    if ours.target.pointer_width() != 64 {
        return Err(format!(
            "a pointer width of {} bits: the MLIR path builds for 64 bit targets",
            ours.target.pointer_width()
        ));
    }
    {
        let mut operation = module.as_operation_mut();
        operation.set_attribute(
            "llvm.target_triple",
            StringAttribute::new(context, &ours.target.triple.llvm_string()).into(),
        );
    }
    let body = module.body();
    let mut errors = Vec::new();
    let mut main = Builder::new(context, ours, dil);
    main.aliases = inlines.iter().map(|n| (n.name.clone(), n.copy_name())).collect();
    let mut helpers = std::collections::BTreeSet::new();
    for op in ours.block_ops(ours.module_block()).collect::<Vec<_>>() {
        main.reset();
        // (the copy of a function for inlining is made here, once; the function itself is declared as usual)
        if ours.op(op).sym_name.is_valid() {
            let own_name = ours.get_ident(ours.op(op).sym_name);
            if let Some(copy) = inlines.iter().find(|n| n.name == own_name) {
                if leftovers(dil, ours, op, &Default::default()).is_empty() {
                    let alias = main.aliases.remove(own_name);
                    main.rename = Some(copy.copy_name());
                    main.private_next = !copy.public;
                    let placed = main.place(op, &body);
                    main.rename = None;
                    main.private_next = false;
                    if let Some(alias) = alias {
                        main.aliases.insert(own_name.to_owned(), alias);
                    }
                    if let Err(e) = placed {
                        errors.push(e);
                    }
                    helpers.extend(main.helpers.drain(..));
                    main.reset();
                }
            }
        }
        let is_function = ours.op(op).sym_name.is_valid()
            && ours
                .op(op)
                .regions
                .iter()
                .any(|&r| !ours.region(r).blocks.is_empty())
            && ir_attr(dil, ours, op, "function_type").is_some();
        if is_function {
            // defined elsewhere (the VM, or native code made before): declared here
            main.declare_only = true;
            let placed = main.place(op, &body);
            main.declare_only = false;
            if let Err(e) = placed {
                errors.push(e);
            }
        } else if let Err(e) = main.place(op, &body) {
            errors.push(e);
        }
        helpers.extend(main.helpers.drain(..));
    }
    main.reset();
    let signature = match main.place_osr(func, header, name, &body, stubs, polls) {
        Ok(s) => Some(s),
        Err(e) => {
            errors.push(e);
            None
        }
    };
    helpers.extend(main.helpers.drain(..));
    for &(extra_header, ref extra_name) in extra_entries {
        main.reset();
        if let Err(e) = main.place_osr(func, extra_header, extra_name, &body, stubs, &[]) {
            errors.push(e);
        }
        helpers.extend(main.helpers.drain(..));
    }
    // (the runtime's checks the `check-accesses` pass put calls of, and what else the host provides, are declared as the calls use them)
    if let Err(e) = externs::declare(context, ours, dil, &mut main, &body) {
        errors.push(e);
    }
    for helper in &helpers {
        if let Err(e) = crate::boxed::declare_helper(context, &body, helper) {
            errors.push(e);
        }
    }
    if let Some((types, outputs)) = &signature {
        let osr_type = DilType::Func(dark_lang_dil::parser::ir::types::TypeSig {
            inputs: types.iter().copied().collect(),
            outputs: outputs.iter().copied().collect(),
        });
        let id = dil.intern_type(osr_type);
        match Signature::of(dil, id, false).and_then(Signature::scalars) {
            Ok(sig) => {
                let params: Result<Vec<_>, String> = sig
                    .params
                    .iter()
                    .zip(types)
                    .map(|(k, t)| Ok((*k, main.ty(*t)?)))
                    .collect();
                let ret = match (sig.ret, outputs.first()) {
                    (dark_lang_dil::vm::ffi::Kind::Void, _) | (_, None) => Ok(None),
                    (k, Some(t)) => main.ty(*t).map(|ty| Some((k, ty))),
                };
                match (params, ret) {
                    (Ok(params), Ok(ret)) => {
                        if let Err(e) = crate::boxed::add_wrapper(
                            context,
                            &body,
                            name,
                            main.line_of(func),
                            &params,
                            ret,
                        ) {
                            errors.push(e);
                        }
                        if errors.is_empty() {
                            verified(context, &module, "the continuation of the loop")?;
                            return Ok((module, sig));
                        }
                    }
                    (Err(e), _) | (_, Err(e)) => errors.push(e),
                }
            }
            Err(e) => errors.push(format!("the continuation has no C signature: {e}")),
        }
    }
    Err(errors.join("\n"))
}

/// The places in `blocks` (a region's, the entry first) that are reached from the entry, in reverse postorder of the
/// branches.
fn flow_order(module: &DilModule, blocks: &[dark_lang_dil::parser::ir::ids::BlockId]) -> Vec<usize> {
    let places: FastMap<_, usize> = blocks.iter().enumerate().map(|(i, &b)| (b, i)).collect();
    let targets = |at: usize| -> Vec<usize> {
        let tail = module.block_tail(blocks[at]);
        if !tail.is_valid() {
            return Vec::new();
        }
        module.op(tail).successors.iter().filter_map(|s| places.get(&s.block).copied()).collect()
    };
    let mut seen = vec![false; blocks.len()];
    let mut done = Vec::with_capacity(blocks.len());
    let mut stack: Vec<(usize, Vec<usize>)> = Vec::new();
    if !blocks.is_empty() {
        seen[0] = true;
        stack.push((0, targets(0)));
    }
    while let Some((at, pending)) = stack.last_mut() {
        match pending.pop() {
            Some(next) if !seen[next] => {
                seen[next] = true;
                stack.push((next, targets(next)));
            }
            Some(_) => {}
            None => {
                done.push(*at);
                stack.pop();
            }
        }
    }
    done.reverse();
    done
}

struct Builder<'c, 'm> {
    ctx: &'c Context,
    ours: &'m DilModule,
    dil: &'m DilContext,
    types: MlirTypes<'m>,
    dialects: FastMap<
        dark_lang_dil::parser::ir::dialect::reg::DialectId,
        Option<dark_lang_dil::parser::ir::dialect::reg::ArcDialect>,
    >,
    values: FastMap<ValueId, MlirValue>,
    blocks: FastMap<BlockId, MlirBlock>,
    /// Build the next op as a declaration (no body): a function defined by a module added earlier.
    declare_only: bool,
    /// The helpers the converted ops call (`vm::emu`), to be declared.
    helpers: Vec<String>,
    /// What `ours` says of its globals: found once for all of its ops.
    named: NamedGlobals,
    /// The static data the converted ops defined (for the shared runtime).
    data: Vec<dark_lang_dil::parser::ir::mlir::MlirData>,
    /// The line (1 based) of the source the op being built was written on, 0 when it has no place in it: every MLIR op gets it as its location, which
    /// is how the stages of the pipeline can be traced back to the source (debug info in the LLVM IR and the machine code).
    line: usize,
    /// For the function op built next: its parameters (position, value) that are built as constants.
    spec_args: Option<Vec<(usize, i64)>>,
    /// The same for floating point parameters, as `f64` bits.
    spec_floats: Option<Vec<(usize, u64)>>,
    /// For the function op built next: the symbol it gets instead of its own.
    rename: Option<String>,
    /// Values that are built as constants: the results of the ops that read what a speculation knows (a memref's size).
    known: Vec<(ValueId, i64)>,
    /// Calls of these functions go to another symbol: the private copies made so that LLVM can inline them (see [`build_with_inlines`]).
    aliases: FastMap<String, String>,
    /// The function op built next is private (a copy for inlining).
    private_next: bool,
    /// Symbols targeted by `llvm.mlir.global` relocations: must stay externally visible in ORC JIT
    /// so `OrcJit::write_relocations` can resolve their addresses even if `private` in DIL.
    reloc_targets: FastSet<String>,
    /// This module holds only some of the program's functions (the JIT compiles them a group at a time): none of them is
    /// private to it, since a module made later calls them, and takes their address, by name.
    partial: bool,
    /// Entry block of the enclosing function being built (for hoisting static `llvm.alloca`s out of cold blocks).
    func_entry: Option<MlirBlock>,
    /// Next insertion index at the start of `func_entry` so consecutive `in_entry` ops stay in emission order.
    func_entry_pos: usize,
    /// Memoized DIL `TypeId` → `MlirType` conversions (avoids re-walking deeply nested structs).
    ty_cache: std::cell::RefCell<FastMap<TypeId, Type<'c>>>,
}

type Fix<'c> = Vec<(String, Attribute<'c>)>;

fn collect_reloc_targets(ours: &DilModule, dil: &DilContext) -> FastSet<String> {
    let mut targets = FastSet::default();
    let relocs_key = ours.attr_key("relocs");
    let sym_key = ours.attr_key("symbol");
    for (_, op) in ours.ops.iter() {
        if ours.get_string(op.name) != "llvm.mlir.global" {
            continue;
        }
        let Some(AttrValue::Dict(entries, _)) = dil.get_attr(op.attrs) else {
            continue;
        };
        let Some((_, relocs_attr)) = entries.iter().find(|(k, _)| *k == relocs_key) else {
            continue;
        };
        let Some(AttrValue::List(items, _)) = dil.get_attr(*relocs_attr) else {
            continue;
        };
        for item in items {
            let AttrValue::Dict(fields, _) = item else {
                continue;
            };
            if let Some((_, sym_attr)) = fields.iter().find(|(k, _)| *k == sym_key)
                && let Some(AttrValue::SymbolRef(path, _)) = dil.get_attr(*sym_attr)
                && let Some(&last) = path.last()
            {
                targets.insert(ours.get_ident(last).to_owned());
            }
        }
    }
    targets
}

impl<'c, 'm> Builder<'c, 'm> {
    fn new(ctx: &'c Context, ours: &'m DilModule, dil: &'m DilContext) -> Self {
        let reloc_targets = collect_reloc_targets(ours, dil);
        Self {
            ctx,
            ours,
            dil,
            types: MlirTypes::new(dil, ours),
            dialects: FastMap::default(),
            values: FastMap::default(),
            blocks: FastMap::default(),
            declare_only: false,
            helpers: Vec::new(),
            named: NamedGlobals::default(),
            data: Vec::new(),
            line: 0,
            spec_args: None,
            spec_floats: None,
            rename: None,
            known: Vec::new(),
            aliases: FastMap::default(),
            private_next: false,
            reloc_targets,
            partial: false,
            func_entry: None,
            func_entry_pos: 0,
            ty_cache: std::cell::RefCell::new(FastMap::default()),
        }
    }

    /// Forgets the values and blocks of the op built last (functions are isolated: nothing is shared).
    fn reset(&mut self) {
        self.values.clear();
        self.blocks.clear();
        self.func_entry = None;
        self.func_entry_pos = 0;
    }

    fn dialect(
        &mut self,
        id: dark_lang_dil::parser::ir::dialect::reg::DialectId,
    ) -> Option<dark_lang_dil::parser::ir::dialect::reg::ArcDialect> {
        let (ours, dil) = (self.ours, self.dil);
        self.dialects
            .entry(id)
            .or_insert_with(|| ours.resolve_dialect(dil, id))
            .clone()
    }

    fn location(&self) -> Location<'c> {
        if self.line == 0 {
            Location::unknown(self.ctx)
        } else {
            Location::new(self.ctx, &source_name(), self.line, 1)
        }
    }

    /// The line (1 based) of the source `id` was written on, 0 if a pass made it.
    fn line_of(&self, id: OpId) -> usize {
        let span_id = self.ours.op(id).name_span;
        if !span_id.is_valid() {
            return 0;
        }
        let span = self.ours.get_token_span(span_id);
        if !span.is_valid() {
            return 0;
        }
        self.ours
            .buf
            .get_line_number_from_token_index(span.start_index()) as usize
            + 1
    }

    // ── types ───────────────────────────────────────────────────────────────────────────────────────────────────
    fn ty(&self, id: TypeId) -> Result<Type<'c>, String> {
        if let Some(&cached) = self.ty_cache.borrow().get(&id) {
            return Ok(cached);
        }
        let orig_id = id;
        // the types are the IR's own: the dialects write them as MLIR does (`ptr` is `ptr`)
        let id = self.types.convert(id);
        if id != orig_id {
            let cached = self.ty_cache.borrow().get(&id).copied();
            if let Some(cached) = cached {
                self.ty_cache.borrow_mut().insert(orig_id, cached);
                return Ok(cached);
            }
        }
        let Some(ty) = self.dil.get_type(id.base()).cloned() else {
            return Err("a type that is not there".into());
        };
        let dimension = |d: &Dim| -> Result<i64, String> {
            match d {
                Dim::Fixed(n) => Ok(*n as i64),
                Dim::Dynamic => Ok(i64::MIN),
                // a value parameter: MLIR's sizes are numbers or `?`, so it is `?` here, and the function's `gen.dims` says which parameter it
                // is (`gen-specialize` gives an instance its size)
                Dim::Param(_) => Ok(i64::MIN),
            }
        };
        let result: Type<'c> = match ty {
            DilType::Integer(n) => IntegerType::new(self.ctx, n).into(),
            DilType::Float(FloatKind::F16) => Type::float16(self.ctx),
            // LLVM's SystemZ backend cannot select the rounding to bf16 (`fp_to_bf16`) and its failure ends the process, so there a function with
            // bf16 stays in the VM
            DilType::Float(FloatKind::BF16) if cfg!(target_arch = "s390x") => {
                return Err("bf16 is not compiled for s390x: LLVM's backend cannot round to it".into());
            }
            DilType::Float(FloatKind::BF16) => Type::bfloat16(self.ctx),
            DilType::Float(FloatKind::F32) => Type::float32(self.ctx),
            DilType::Float(FloatKind::F64) => Type::float64(self.ctx),
            DilType::Float(FloatKind::F80) => float80(self.ctx),
            DilType::Float(FloatKind::F128) => float128(self.ctx),
            // the VM keeps the rounding of these exact; the CPU has no registers for them
            DilType::Float(other) => {
                return Err(format!("the type {} (the VM runs it)", other.name()));
            }
            DilType::Signed(n) => IntegerType::signed(self.ctx, n).into(),
            DilType::Unsigned(n) => IntegerType::unsigned(self.ctx, n).into(),
            DilType::Mxi8 | DilType::Token | DilType::Opaque { .. } => {
                return Err("a storage type that MLIR's builder has no constructor for (the VM runs it)".to_owned());
            }
            DilType::Index => Type::index(self.ctx),
            DilType::Func(sig) => {
                let inputs = sig
                    .inputs
                    .iter()
                    .map(|t| self.ty(*t))
                    .collect::<Result<Vec<_>, _>>()?;
                let outputs = sig
                    .outputs
                    .iter()
                    .map(|t| self.ty(*t))
                    .collect::<Result<Vec<_>, _>>()?;
                FunctionType::new(self.ctx, &inputs, &outputs).into()
            }
            DilType::Memref { elem, dims, attrs } => {
                let shape = dims.iter().map(dimension).collect::<Result<Vec<_>, _>>()?;
                // the attribute of a memref type is its layout (`strided<…>`) or its memory space (a number)
                let (mut layout, mut space): (Option<Attribute<'c>>, Option<Attribute<'c>>) = (None, None);
                if attrs.is_valid() {
                    match self.dil.get_attr(attrs) {
                        Some(AttrValue::Dialect { .. }) => {
                            let found = dark_lang_dil::parser::dialects::memref::Layout::of(
                                self.dil,
                                self.ours,
                                attrs,
                            )
                            .ok_or("a memref with a layout that is not strided")?;
                            // a `?` is MLIR's dynamic size
                            let dynamic = i64::MIN;
                            let strides: Vec<i64> =
                                found.strides.iter().map(|s| s.unwrap_or(dynamic)).collect();
                            layout = Some(
                                StridedLayoutAttribute::new(
                                    self.ctx,
                                    found.offset.unwrap_or(dynamic),
                                    &strides,
                                )
                                .into(),
                            );
                        }
                        Some(AttrValue::Int(id, _)) => {
                            let n = self.ours.get_int(*id).ok_or("a memory space that is not a number")?;
                            space = Some(
                                IntegerAttribute::new(IntegerType::new(self.ctx, 64).into(), n as i64)
                                    .into(),
                            );
                        }
                        _ => return Err("a memref with a memory space that is not a number".into()),
                    }
                }
                MemRefType::new(self.ty(elem)?, &shape, layout, space).into()
            }
            DilType::Tensor { elem, dims, attrs } => {
                if attrs.is_valid() {
                    return Err("a tensor with an encoding".into());
                }
                let shape = dims
                    .iter()
                    .map(|d| dimension(d).map(|n| n as u64))
                    .collect::<Result<Vec<_>, _>>()?;
                RankedTensorType::new(&shape, self.ty(elem)?, None).into()
            }
            DilType::Vector { elem, dims } => {
                let elem = self.ty(elem)?;
                let mut shape = Vec::new();
                let mut scalable = Vec::new();
                for d in &dims {
                    match d {
                        VecDim::Fixed(n) => (shape.push(i64::from(*n)), scalable.push(false)),
                        VecDim::Scalable(n) => (shape.push(i64::from(*n)), scalable.push(true)),
                        // a value parameter: a number no real vector has, which `gen-specialize` replaces by the size a call gives
                        VecDim::Param(var) => (shape.push(crate::gen_dialect::PLACEHOLDER + i64::from(var.index)), scalable.push(false)),
                    };
                }
                // SAFETY: the arrays outlive the call, and the element type is a valid type of this context
                unsafe {
                    Type::from_raw(mlir_sys::mlirVectorTypeGetScalable(
                        shape.len() as isize,
                        shape.as_ptr(),
                        scalable.as_ptr(),
                        elem.to_raw(),
                    ))
                }
            }
            DilType::Complex(elem) => {
                // SAFETY: the element type is a valid type of this context
                unsafe { Type::from_raw(mlir_sys::mlirComplexTypeGet(self.ty(elem)?.to_raw())) }
            }
            DilType::Dialect { kind, payload, .. } => match self.ours.get_string(kind) {
                "llvm.ptr" => llvm_type::pointer(self.ctx, 0),
                "llvm.struct" => {
                    let fields = self
                        .dil
                        .extension::<LlvmTypes>()
                        .fields(payload.to_u32s().0 as usize)
                        .ok_or("a struct type that is not there")?;
                    let types = fields
                        .iter()
                        .map(|f| self.ty(*f))
                        .collect::<Result<Vec<_>, _>>()?;
                    llvm_type::r#struct(self.ctx, &types, false)
                }
                "llvm.array" => {
                    let (elem, len) = self
                        .dil
                        .extension::<LlvmTypes>()
                        .array(payload.to_u32s().0 as usize)
                        .ok_or("an array type that is not there")?;
                    llvm_type::array(self.ty(elem)?, len)
                }
                other => return Err(format!("the dialect type !{other}")),
            },
            // a type parameter of a generic function: its position, as the `gen` dialect's type (`shim/gen`)
            DilType::Generic(var) => crate::gen_dialect::param(self.ctx, var.index),
            // a struct or an array with a parameter in it: the `gen` dialect's, which `gen-specialize` lays out once the parameters are known
            // (the `struct` dialect writes the others as `!llvm.struct`/`!llvm.array`)
            DilType::Struct { fields, layout } => {
                let ptr = self.dil.intern_type(DilType::Ptr);
                let fields = fields
                    .iter()
                    .map(|f| match self.dil.get_type(f.ty.base()) {
                        // a function value is its address
                        Some(DilType::Func(_)) => self.ty(ptr),
                        _ => self.ty(f.ty),
                    })
                    .collect::<Result<Vec<_>, _>>()?;
                crate::gen_dialect::structure(self.ctx, &fields, layout)
            }
            DilType::Array { elem, len } => {
                let length = match len {
                    Dim::Fixed(n) => n as i64,
                    Dim::Param(var) => crate::gen_dialect::value_length(var.index),
                    Dim::Dynamic => return Err("an array of a length that is not known".into()),
                };
                crate::gen_dialect::array(self.ctx, length, self.ty(elem)?)
            }
            other => return Err(format!("the type {other:?}")),
        };
        let mut cache = self.ty_cache.borrow_mut();
        cache.insert(orig_id, result);
        if id != orig_id {
            cache.insert(id, result);
        }
        Ok(result)
    }

    /// The element type of a shaped type.
    fn element_of(&self, id: TypeId) -> Option<TypeId> {
        match self.dil.get_type(id.base())? {
            DilType::Vector { elem, .. }
            | DilType::Tensor { elem, .. }
            | DilType::Memref { elem, .. } => Some(*elem),
            _ => None,
        }
    }

    // ── affine maps and sets, expression by expression ──────────────────────────────────────────────────────────────
    fn affine_expr(&self, store: &AffineStore, id: AffineExprId) -> AffineExpr<'c> {
        match store.expr(id).clone() {
            DilExpr::Const(n) => AffineExpr::constant(self.ctx, n),
            DilExpr::Dim(p) => AffineExpr::dim(self.ctx, p as usize),
            DilExpr::Symbol(p) => AffineExpr::symbol(self.ctx, p as usize),
            DilExpr::Binary { op, lhs, rhs } => {
                let (l, r) = (self.affine_expr(store, lhs), self.affine_expr(store, rhs));
                match op {
                    AffineBinOp::Add => l + r,
                    AffineBinOp::Mul => l * r,
                    AffineBinOp::Mod => AffineExpr::modulo(l, r),
                    AffineBinOp::FloorDiv => AffineExpr::floor_div(l, r),
                    AffineBinOp::CeilDiv => AffineExpr::ceil_div(l, r),
                }
            }
        }
    }

    fn affine_map_attr(&self, map: AffineMap<'c>) -> Attribute<'c> {
        // SAFETY: the map is a valid map of this context
        unsafe { Attribute::from_raw(mlir_sys::mlirAffineMapAttrGet(map.to_raw())) }
    }

    fn dialect_attr(
        &self,
        payload: dark_lang_dil::parser::ir::dialect::ids::DialectPayload,
    ) -> Result<Attribute<'c>, String> {
        let (kind, id) = payload.to_u32s();
        let store = self.dil.extension::<AffineStore>();
        match kind {
            k if k == MAP_KIND => Ok(self.affine_map_by_id(AffineMapId::new(id as i32))),
            k if k == SET_KIND => {
                let set = store.set(AffineSetId::new(id as i32)).clone();
                let exprs: Vec<_> = set
                    .constraints
                    .iter()
                    .map(|e| self.affine_expr(&store, *e).to_raw())
                    .collect();
                let flags: Vec<bool> = set.eq_flags.to_vec();
                // SAFETY: the arrays outlive the call and hold as many constraints as are counted
                Ok(unsafe {
                    let integer_set = mlir_sys::mlirIntegerSetGet(
                        self.ctx.to_raw(),
                        set.dims as isize,
                        set.symbols as isize,
                        exprs.len() as isize,
                        exprs.as_ptr(),
                        flags.as_ptr(),
                    );
                    Attribute::from_raw(mlir_sys::mlirIntegerSetAttrGet(integer_set))
                })
            }
            _ => Err("a dialect attribute of a kind the builder does not know".into()),
        }
    }

    // ── attributes ──────────────────────────────────────────────────────────────────────────────────────────────
    fn int_of(&self, value: &AttrValue) -> Option<i64> {
        match value {
            AttrValue::Int(id, _) => self.ours.get_int(*id).and_then(|n| {
                i64::try_from(n)
                    .ok()
                    .or_else(|| u64::try_from(n).ok().map(|u| u as i64))
            }),
            AttrValue::Typed { value, .. } => {
                self.dil.get_attr(*value).and_then(|v| self.int_of(v))
            }
            _ => None,
        }
    }

    /// The value of a real literal.
    fn real_of(&self, id: dark_lang_common::value_store::RealId) -> Result<f64, String> {
        let real = self
            .ours
            .real(id)
            .ok_or("a real literal that is not there")?;
        let (mantissa, exponent) = (real.mantissa.to_string(), real.exponent.to_string());
        let value = if real.is_decimal {
            format!("{mantissa}e{exponent}")
                .parse::<f64>()
                .map_err(|e| e.to_string())?
        } else {
            let (m, e): (f64, i32) = (
                mantissa.parse().map_err(|_| "a mantissa")?,
                exponent.parse().map_err(|_| "an exponent")?,
            );
            m * 2f64.powi(e)
        };
        Ok(value)
    }

    /// The attributes of the dialect-free kinds that have no melior constructor: dense arrays, distinct and opaque attributes, built with the C API.
    fn extra_attr(&self, value: &AttrValue) -> Result<Attribute<'c>, String> {
        use dark_lang_dil::parser::ir::types::{FloatKind, Type as T};
        let reference = |s: &str| mlir_sys::MlirStringRef { data: s.as_ptr() as *const std::os::raw::c_char, length: s.len() };
        match value {
            AttrValue::DenseArray { elem, values, .. } => {
                let floats = values.iter().map(|v| match v {
                    AttrValue::Real(id, _) => self.real_of(*id),
                    other => self.int_of(other).map(|n| n as f64).ok_or_else(|| "an array element that is not a number".to_owned()),
                });
                let ints = values.iter().map(|v| self.int_of(v).ok_or_else(|| "an array element that is not an integer".to_owned()));
                let (ctx, n) = (self.ctx.to_raw(), values.len() as isize);
                // SAFETY: each constructor copies `n` values from a buffer that lives through the call
                Ok(match self.dil.get_type(elem.base()) {
                    Some(T::Integer(1)) => {
                        let v: Vec<i32> = ints.map(|r| r.map(|n| n as i32)).collect::<Result<_, _>>()?;
                        unsafe { Attribute::from_raw(mlir_sys::mlirDenseBoolArrayGet(ctx, n, v.as_ptr())) }
                    }
                    Some(T::Integer(8)) => {
                        let v: Vec<i8> = ints.map(|r| r.map(|n| n as i8)).collect::<Result<_, _>>()?;
                        unsafe { Attribute::from_raw(mlir_sys::mlirDenseI8ArrayGet(ctx, n, v.as_ptr())) }
                    }
                    Some(T::Integer(16)) => {
                        let v: Vec<i16> = ints.map(|r| r.map(|n| n as i16)).collect::<Result<_, _>>()?;
                        unsafe { Attribute::from_raw(mlir_sys::mlirDenseI16ArrayGet(ctx, n, v.as_ptr())) }
                    }
                    Some(T::Integer(32)) => {
                        let v: Vec<i32> = ints.map(|r| r.map(|n| n as i32)).collect::<Result<_, _>>()?;
                        DenseI32ArrayAttribute::new(self.ctx, &v).into()
                    }
                    Some(T::Integer(64)) | Some(T::Index) => {
                        let v: Vec<i64> = ints.collect::<Result<_, _>>()?;
                        DenseI64ArrayAttribute::new(self.ctx, &v).into()
                    }
                    Some(T::Float(FloatKind::F32)) => {
                        let v: Vec<f32> = floats.map(|r| r.map(|x| x as f32)).collect::<Result<_, _>>()?;
                        unsafe { Attribute::from_raw(mlir_sys::mlirDenseF32ArrayGet(ctx, n, v.as_ptr())) }
                    }
                    Some(T::Float(FloatKind::F64)) => {
                        let v: Vec<f64> = floats.collect::<Result<_, _>>()?;
                        unsafe { Attribute::from_raw(mlir_sys::mlirDenseF64ArrayGet(ctx, n, v.as_ptr())) }
                    }
                    _ => return Err("a dense array of this element type".into()),
                })
            }
            AttrValue::Distinct { value, .. } => {
                let inner = self.dil.get_attr(*value).ok_or("a missing attribute")?;
                let inner = self.attr(inner, None)?;
                // SAFETY: a plain constructor over an attribute of this context
                Ok(unsafe { Attribute::from_raw(mlir_sys::mlirDisctinctAttrCreate(melior::ir::attribute::AttributeLike::to_raw(&inner))) })
            }
            AttrValue::Opaque { dialect, text, .. } => {
                let (d, t) = (self.ours.get_string(*dialect), self.ours.get_string(*text));
                // SAFETY: the strings live through the call, which copies them
                Ok(unsafe {
                    Attribute::from_raw(mlir_sys::mlirOpaqueAttrGet(self.ctx.to_raw(), reference(d), t.len() as isize, t.as_ptr() as *const std::os::raw::c_char, Type::none(self.ctx).to_raw()))
                })
            }
            _ => Err("an attribute with no MLIR form here".into()),
        }
    }

    /// `want`: the type an untyped literal is written in.
    fn attr(&self, value: &AttrValue, want: Option<Type<'c>>) -> Result<Attribute<'c>, String> {
        Ok(match value {
            AttrValue::Int(id, _) => {
                let ty = want.unwrap_or_else(|| IntegerType::new(self.ctx, 64).into());
                // MLIR zero-extends the 64 bits it is given into a wider type, so a negative constant there goes by words
                let wider = IntegerType::try_from(ty).is_ok_and(|t| t.width() > 64);
                match self.int_of(value).filter(|&n| n >= 0 || !wider) {
                    Some(n) => IntegerAttribute::new(ty, n).into(),
                    // wider than 64 bits (`i128`): its words, which the C API has no call for
                    None => {
                        let n = self.ours.integer(*id).ok_or("an integer that is not there")?;
                        let width = IntegerType::try_from(ty)
                            .map_err(|_| format!("{n} is no constant of {ty}"))?
                            .width();
                        let bits = n.clone().keep_bits(width);
                        let words: Vec<u64> = (0..width.div_ceil(64))
                            .map(|i| (bits.clone() >> (64 * i)).to_u64_wrapping())
                            .collect();
                        // SAFETY: an integer type, and `words` outlives the call, which copies them
                        unsafe { Attribute::from_raw(dark_wide_integer_attr(ty.to_raw(), words.as_ptr(), words.len() as isize)) }
                    }
                }
            }
            AttrValue::Real(id, _) => FloatAttribute::new(
                self.ctx,
                want.unwrap_or_else(|| Type::float64(self.ctx)),
                self.real_of(*id)?,
            )
            .into(),
            AttrValue::Bool(b, _) => BoolAttribute::new(self.ctx, *b).into(),
            AttrValue::Unit(_) => Attribute::unit(self.ctx),
            AttrValue::Typed {
                value: inner, ty, ..
            } => {
                let inner = self
                    .dil
                    .get_attr(*inner)
                    .ok_or("a literal that is not there")?;
                self.attr(inner, Some(self.ty(*ty)?))?
            }
            AttrValue::Str(id, _) => {
                StringAttribute::new(self.ctx, self.ours.get_string(*id)).into()
            }
            AttrValue::Id(id, _) => StringAttribute::new(self.ctx, self.ours.get_ident(*id)).into(),
            AttrValue::Type(ty, _) => TypeAttribute::new(self.ty(*ty)?).into(),
            AttrValue::SymbolRef(path, _) => {
                let name = path
                    .iter()
                    .map(|p| self.ours.get_ident(*p))
                    .collect::<Vec<_>>()
                    .join("::");
                let name = self.aliases.get(&name).cloned().unwrap_or(name);
                FlatSymbolRefAttribute::new(self.ctx, &name).into()
            }
            AttrValue::List(items, _) => {
                let converted = items
                    .iter()
                    .map(|i| self.attr(i, None))
                    .collect::<Result<Vec<_>, _>>()?;
                ArrayAttribute::new(self.ctx, &converted).into()
            }
            AttrValue::Dict(items, _) => {
                let mut entries = Vec::new();
                for (key, id) in items {
                    let v = self.dil.get_attr(*id).ok_or("a missing attribute")?;
                    entries.push((
                        Identifier::new(self.ctx, self.ours.get_string(*key)),
                        self.attr(v, None)?,
                    ));
                }
                DictionaryAttribute::new(self.ctx, &entries).into()
            }
            AttrValue::Dense { ty, data, .. } => {
                let shaped = self.ty(*ty)?;
                let elem_id = self
                    .element_of(*ty)
                    .ok_or("a dense attribute whose type is not shaped")?;
                let elem = self.ty(elem_id)?;
                match data {
                    DenseData::Splat(inner) => {
                        DenseElementsAttribute::new(shaped, &[self.attr(inner, Some(elem))?])
                            .map_err(|e| e.to_string())?
                            .into()
                    }
                    DenseData::Packed {
                        kind,
                        bits,
                        count,
                        blob,
                    } if bits % 8 == 0 => {
                        let bytes = self
                            .dil
                            .get_blob(*blob)
                            .ok_or("dense data that is not there")?;
                        let _ = (kind, count);
                        // the IR's data is little endian and MLIR's raw buffer is in the host's order (a packed element is at most 64 bits)
                        let swapped: Vec<u8>;
                        let bytes = if cfg!(target_endian = "big") && *bits > 8 {
                            swapped = bytes.chunks(*bits as usize / 8).flat_map(|e| e.iter().rev().copied()).collect();
                            &swapped[..]
                        } else {
                            bytes
                        };
                        // SAFETY: the buffer holds `count` packed elements of the element type, and outlives the call
                        unsafe {
                            Attribute::from_raw(mlir_sys::mlirDenseElementsAttrRawBufferGet(
                                shaped.to_raw(),
                                bytes.len(),
                                bytes.as_ptr() as *const _,
                            ))
                        }
                    }
                    DenseData::Packed {
                        kind: ElemKind::Int,
                        count,
                        ..
                    } => {
                        let values = (0..*count)
                            .map(|i| {
                                unpack_int(self.dil, data, i)
                                    .map(|v| IntegerAttribute::new(elem, v).into())
                                    .ok_or_else(|| "dense data that is not there".to_owned())
                            })
                            .collect::<Result<Vec<Attribute<'c>>, _>>()?;
                        DenseElementsAttribute::new(shaped, &values)
                            .map_err(|e| e.to_string())?
                            .into()
                    }
                    DenseData::Strings(items) => {
                        let texts: Vec<&str> = items.iter().map(|s| self.ours.get_string(*s)).collect();
                        let mut refs: Vec<mlir_sys::MlirStringRef> = texts.iter().map(|t| mlir_sys::MlirStringRef { data: t.as_ptr() as *const std::os::raw::c_char, length: t.len() }).collect();
                        // SAFETY: the references point at strings that live through the call, which copies them
                        unsafe { Attribute::from_raw(mlir_sys::mlirDenseElementsAttrStringGet(shaped.to_raw(), refs.len() as isize, refs.as_mut_ptr())) }
                    }
                    DenseData::Floats(bits) => {
                        let values: Vec<Attribute<'c>> = bits.iter().map(|b| FloatAttribute::new(self.ctx, elem, f64::from_bits(*b)).into()).collect();
                        DenseElementsAttribute::new(shaped, &values).map_err(|e| e.to_string())?.into()
                    }
                    DenseData::Ints(ints) => {
                        let values = ints
                            .iter()
                            .map(|&n| i64::try_from(n).map(|n| IntegerAttribute::new(elem, n).into()).map_err(|_| "a dense integer wider than 64 bits".to_owned()))
                            .collect::<Result<Vec<Attribute<'c>>, _>>()?;
                        DenseElementsAttribute::new(shaped, &values).map_err(|e| e.to_string())?.into()
                    }
                    DenseData::Packed { .. } => {
                        return Err(
                            "dense floats of a width that is not a whole number of bytes".into(),
                        );
                    }
                }
            }
            AttrValue::DenseArray { .. } | AttrValue::Distinct { .. } | AttrValue::Opaque { .. } => self.extra_attr(value)?,
            AttrValue::Dialect { payload, .. } => self.dialect_attr(*payload)?,
            AttrValue::Sparse { .. } | AttrValue::DenseResource { .. } => {
                return Err("a sparse or resource attribute".into());
            }
        })
    }

    /// An affine map attribute, by the id the dialect gave it.
    fn affine_map_by_id(&self, id: AffineMapId) -> Attribute<'c> {
        let store = self.dil.extension::<AffineStore>();
        let map = store.map(id).clone();
        let exprs: Vec<AffineExpr<'c>> = map
            .results
            .iter()
            .map(|e| self.affine_expr(&store, *e))
            .collect();
        self.affine_map_attr(AffineMap::new(
            self.ctx,
            map.dims as usize,
            map.symbols as usize,
            &exprs,
        ))
    }

    /// What a dialect said an attribute is, as an MLIR attribute.
    fn mlir_attr(&self, attr: &MlirAttr) -> Result<Attribute<'c>, String> {
        Ok(match attr {
            MlirAttr::Ir(value) => self.attr(value, None)?,
            MlirAttr::Int(n, ty) => {
                let ty = match ty {
                    Some(t) => self.ty(*t)?,
                    None => IntegerType::new(self.ctx, 64).into(),
                };
                IntegerAttribute::new(ty, *n).into()
            }
            MlirAttr::Bool(b) => {
                IntegerAttribute::new(IntegerType::new(self.ctx, 1).into(), i64::from(*b)).into()
            }
            MlirAttr::Str(text) => StringAttribute::new(self.ctx, text).into(),
            MlirAttr::FastMath(names) => {
                let text = std::ffi::CString::new(names.as_str()).map_err(|_| "a name with a NUL".to_owned())?;
                // SAFETY: the shim makes the attribute (null for a name that is not a flag) in this context
                let raw = unsafe { dark_mlir_fastmath(self.ctx.to_raw(), text.as_ptr()) };
                if raw.ptr.is_null() {
                    return Err(format!("`{names}` is not a list of fast-math flags"));
                }
                // SAFETY: not null
                unsafe { Attribute::from_raw(raw) }
            }
            MlirAttr::OverflowFlags(names) => {
                let text = std::ffi::CString::new(names.as_str()).map_err(|_| "a name with a NUL".to_owned())?;
                // SAFETY: the shim makes `#arith.overflow<...>` (null for an unknown flag) in this context
                let raw = unsafe { dark_mlir_overflow_flags(self.ctx.to_raw(), text.as_ptr()) };
                if raw.ptr.is_null() {
                    return Err(format!("`{names}` is not a list of integer overflow flags"));
                }
                // SAFETY: not null
                unsafe { Attribute::from_raw(raw) }
            }
            MlirAttr::Type(t) => TypeAttribute::new(self.ty(*t)?).into(),
            MlirAttr::Unit => Attribute::unit(self.ctx),
            MlirAttr::Array(items) => {
                let converted = items
                    .iter()
                    .map(|i| self.mlir_attr(i))
                    .collect::<Result<Vec<_>, _>>()?;
                ArrayAttribute::new(self.ctx, &converted).into()
            }
            MlirAttr::DenseI32(values) => DenseI32ArrayAttribute::new(self.ctx, values).into(),
            MlirAttr::DenseI64(values) => DenseI64ArrayAttribute::new(self.ctx, values).into(),
            MlirAttr::Permutation(order) => {
                // SAFETY: a plain constructor of an affine map of this context, from an array that is a permutation (checked by the op)
                let map = unsafe {
                    mlir_sys::mlirAffineMapPermutationGet(
                        self.ctx.to_raw(),
                        order.len() as isize,
                        order.as_ptr() as *mut u32,
                    )
                };
                // SAFETY: the map is made in this context
                unsafe { Attribute::from_raw(mlir_sys::mlirAffineMapAttrGet(map)) }
            }
            MlirAttr::DenseInts(values, elem) => {
                let elem = self.ty(*elem)?;
                let shaped: Type<'c> = RankedTensorType::new(&[values.len() as u64], elem, None).into();
                let numbers = values
                    .iter()
                    .map(|&v| IntegerAttribute::new(elem, v).into())
                    .collect::<Vec<Attribute<'c>>>();
                DenseElementsAttribute::new(shaped, &numbers)
                    .map_err(|e| e.to_string())?
                    .into()
            }
            MlirAttr::AffineMap(id) => self.affine_map_by_id(*id),
            MlirAttr::Symbol(name) => {
                let name = self.aliases.get(name).unwrap_or(name);
                FlatSymbolRefAttribute::new(self.ctx, name).into()
            }
            MlirAttr::VectorKind(name) | MlirAttr::IteratorType(name) => {
                let text = std::ffi::CString::new(name.as_str())
                    .map_err(|_| "a name with a NUL".to_owned())?;
                // SAFETY: the shim makes the attribute (null for a name that is not a kind) in this context
                let raw = unsafe {
                    if matches!(attr, MlirAttr::VectorKind(_)) {
                        dark_mlir_vector_kind(self.ctx.to_raw(), text.as_ptr())
                    } else {
                        dark_mlir_iterator_type(self.ctx.to_raw(), text.as_ptr())
                    }
                };
                if raw.ptr.is_null() {
                    return Err(format!("`{name}` is not a vector kind or iterator type"));
                }
                // SAFETY: not null
                unsafe { Attribute::from_raw(raw) }
            }
            MlirAttr::MinorIdentity { dims, results } => {
                // SAFETY: a plain constructor of an affine map of this context
                let map = unsafe {
                    mlir_sys::mlirAffineMapMinorIdentityGet(
                        self.ctx.to_raw(),
                        *dims as isize,
                        *results as isize,
                    )
                };
                // SAFETY: the map is valid
                unsafe { Attribute::from_raw(mlir_sys::mlirAffineMapAttrGet(map)) }
            }
            // SAFETY: a plain constructor of the `llvm` dialect's attribute, for a context that is alive
            MlirAttr::AvailableExternallyLinkage => unsafe {
                Attribute::from_raw(mlir_sys::mlirLLVMLinkageAttrGet(
                    self.ctx.to_raw(),
                    mlir_sys::MlirLLVMLinkage_MlirLLVMLinkageAvailableExternally,
                ))
            },
            // SAFETY: as above
            MlirAttr::ExternalLinkage => unsafe {
                Attribute::from_raw(mlir_sys::mlirLLVMLinkageAttrGet(
                    self.ctx.to_raw(),
                    mlir_sys::MlirLLVMLinkage_MlirLLVMLinkageExternal,
                ))
            },
        })
    }

    /// The attributes of the op `id` as MLIR gets them: its own, as the IR has them, then what its dialect says MLIR wants otherwise
    /// (`mlir_op_attrs`).
    fn attributes(&self, id: OpId, op: &Op) -> Result<Fix<'c>, String> {
        let mut own = Vec::new();
        if let Some(AttrValue::Dict(items, _)) = self.dil.get_attr(op.attrs) {
            for (key, value) in items {
                let value = self.dil.get_attr(*value).ok_or("a missing attribute")?;
                own.push((
                    self.ours.get_string(*key).to_owned(),
                    MlirAttr::Ir(value.clone()),
                ));
            }
        }
        let mut attrs = MlirAttrs::new(own);
        if let Some(dialect) = self.ours.resolve_dialect(self.dil, op.dialect) {
            dialect.mlir_op_attrs(self.dil, self.ours, id, &mut attrs)?;
        }
        attrs
            .into_vec()
            .into_iter()
            .map(|(name, value)| {
                self.mlir_attr(&value)
                    .map(|v| (name.clone(), v))
                    .map_err(|e| format!("attribute `{name}`: {e}"))
            })
            .collect()
    }

    // ── ops, regions, blocks ─────────────────────────────────────────────────────────────────────────────────────

    fn register_results(&mut self, op: OpId, built: &melior::ir::OperationRef<'c, '_>) {
        for (i, (result, _)) in self.ours.op(op).results.clone().iter().enumerate() {
            if let Ok(r) = built.result(i) {
                self.values.insert(*result, Value::from(r).to_raw());
            }
        }
    }

    /// Builds the MLIR for the IR op `id` into `block`: the op itself, or what its dialect converts it into.
    fn place(&mut self, id: OpId, block: &BlockRef<'c, '_>) -> Result<(), String> {
        // an op whose result a speculation knows is that constant
        if let Some(&(result, value)) = self
            .known
            .iter()
            .find(|(v, _)| self.ours.op(id).results.first().is_some_and(|(r, _)| r == v))
        {
            let ty = self.ty(self.ours.value(result).ty)?;
            let made = crate::speculate::constant(self.ctx, self.location(), block, ty, value)?;
            self.values.insert(result, made.to_raw());
            return Ok(());
        }
        let line = self.line_of(id);
        // a pass-made op sits where the one before it was; the first of a block has none until a real op sets it
        if line != 0 {
            self.line = line;
        }
        let (dialect, name) = (
            self.ours.op(id).dialect,
            self.ours.get_string(self.ours.op(id).name),
        );
        if let Some(d) = self.dialect(dialect) {
            match classify(&d, self.dil, self.ours, id, &self.named) {
                Disposition::Converted(emit) => return self.place_emitted(id, &emit, block),
                Disposition::Failed(why) => return Err(format!("{name}: {why}")),
                Disposition::Left => {
                    return Err(format!("{name} has no MLIR form and no lowering to one"));
                }
                Disposition::Crosses => {}
            }
        }
        let built = self.op(id)?;
        let appended = block.append_operation(built);
        self.register_results(id, &appended);
        Ok(())
    }

    /// Builds the ops a dialect converted the op `id` into, and says which values its results are.
    fn place_emitted(
        &mut self,
        id: OpId,
        emit: &dark_lang_dil::parser::ir::mlir::MlirEmit,
        block: &BlockRef<'c, '_>,
    ) -> Result<(), String> {
        let name = self.ours.get_string(self.ours.op(id).name);
        let at = |e: String| format!("{name}: {e}");
        self.data.extend(emit.data.iter().cloned());
        self.helpers.extend(emit.helpers.iter().cloned());
        let mut made: Vec<Vec<MlirValue>> = Vec::new();
        let resolve =
            |this: &Self, made: &[Vec<MlirValue>], v: Emitted| -> Result<MlirValue, String> {
                match v {
                    Emitted::Ir(value) => this.values.get(&value).copied().ok_or_else(|| {
                        format!(
                            "a value used before it is defined ({})",
                            this.ours.get_ident(this.ours.value(value).name)
                        )
                    }),
                    Emitted::Emitted { op, result } => made
                        .get(op)
                        .and_then(|r| r.get(result))
                        .copied()
                        .ok_or_else(|| "an emitted value that is not there".to_owned()),
                }
            };
        for mop in &emit.ops {
            let raw: Vec<MlirValue> = mop
                .operands
                .iter()
                .map(|v| resolve(self, &made, *v))
                .collect::<Result<_, _>>()
                .map_err(at)?;
            // SAFETY: the handles are of values of blocks that are still alive (everything built here lives in the module being built)
            let operands: Vec<Value<'c, '_>> =
                raw.iter().map(|r| unsafe { Value::from_raw(*r) }).collect();
            let built = self.build_emitted(mop, &operands).map_err(at)?;
            let appended = if mop.in_entry
                && let Some(entry_raw) = self.func_entry
            {
                // SAFETY: `entry_raw` is the entry block of the enclosing function region currently being built.
                let entry_block = unsafe { BlockRef::from_raw(entry_raw) };
                let pos = self.func_entry_pos;
                self.func_entry_pos += 1;
                entry_block.insert_operation(pos, built)
            } else {
                block.append_operation(built)
            };
            made.push(
                (0..mop.results.len())
                    .filter_map(|i| appended.result(i).ok().map(|r| Value::from(r).to_raw()))
                    .collect(),
            );
        }
        let outcomes = self.ours.op(id).results.clone();
        for (i, (result, _)) in outcomes.iter().enumerate() {
            let value = emit
                .results
                .get(i)
                .copied()
                .ok_or_else(|| at("the conversion did not say what a result is".into()))?;
            let raw = resolve(self, &made, value).map_err(at)?;
            self.values.insert(*result, raw);
        }
        Ok(())
    }

    /// One op a dialect converted to, with its attributes, its results and its regions (empty, or holding the ops it was given).
    fn build_emitted(
        &mut self,
        mop: &dark_lang_dil::parser::ir::mlir::MlirOp,
        operands: &[Value<'c, '_>],
    ) -> Result<melior::ir::Operation<'c>, String> {
        let results: Vec<Type<'c>> = mop.results.iter().map(|t| self.ty(*t)).collect::<Result<_, _>>()?;
        let mut identifiers = Vec::new();
        let mut gep_nowrap: Option<u32> = None;
        for (n, a) in &mop.attrs {
            if n == "noWrapFlags"
                && let dark_lang_dil::parser::ir::mlir::MlirAttr::Int(bits, _) = a
            {
                gep_nowrap = Some(*bits as u32);
                continue;
            }
            identifiers.push((
                Identifier::new(self.ctx, n),
                self.mlir_attr(a).map_err(|e| format!("attribute `{n}`: {e}"))?,
            ));
        }
        let mut regions: Vec<Region<'c>> = (0..mop.empty_regions).map(|_| Region::new()).collect();
        for body in &mop.regions {
            regions.push(self.build_region(body)?);
        }
        let built = OperationBuilder::new(mop.name, self.location())
            .add_attributes(&identifiers)
            .add_operands(operands)
            .add_results(&results)
            .add_regions_vec(regions)
            .build()
            .map_err(|e| format!("{}: {e}", mop.name))?;
        if let Some(flags) = gep_nowrap {
            // SAFETY: `built` is a live MLIR operation owned here; the shim dyn_casts to `LLVM::GEPOp`.
            unsafe { dark_mlir_set_gep_nowrap_flags(built.to_raw(), flags) };
        }
        Ok(built)
    }

    /// A region of one block, with no arguments, that holds `ops`: they use each other's results (the values of the IR are not in reach of it).
    fn build_region(&mut self, ops: &[dark_lang_dil::parser::ir::mlir::MlirOp]) -> Result<Region<'c>, String> {
        let block = Block::new(&[]);
        let mut made: Vec<Vec<MlirValue>> = Vec::new();
        for mop in ops {
            let operands: Vec<Value<'c, '_>> = mop
                .operands
                .iter()
                .map(|v| match v {
                    Emitted::Emitted { op, result } => made
                        .get(*op)
                        .and_then(|r: &Vec<MlirValue>| r.get(*result))
                        // SAFETY: a result of an op of this block, which is alive
                        .map(|r| unsafe { Value::from_raw(*r) })
                        .ok_or_else(|| "an emitted value that is not there".to_owned()),
                    Emitted::Ir(_) => Err("a region of an emitted op uses a value of the IR".to_owned()),
                })
                .collect::<Result<_, _>>()?;
            let built = self.build_emitted(mop, &operands)?;
            let appended = block.append_operation(built);
            made.push(
                (0..mop.results.len())
                    .filter_map(|i| appended.result(i).ok().map(|r| Value::from(r).to_raw()))
                    .collect(),
            );
        }
        let region = Region::new();
        region.append_block(block);
        Ok(region)
    }

    fn op(&mut self, id: OpId) -> Result<melior::ir::Operation<'c>, String> {
        let op = self.ours.op(id).clone();
        let mut name = self.ours.get_string(op.name).to_owned();
        // the name MLIR builds it under, when its dialect says another (a call of a generic function)
        if let Some(other) = self.dialect(op.dialect).and_then(|d| d.mlir_name(self.dil, self.ours, id)) {
            name = other.to_owned();
        }
        // an op MLIR does not take on a parameter's type as it is waits for `gen-specialize`, which builds it by this name
        let deferred = dark_lang_dil::parser::passes::defer_for_mlir(self.ours, self.dil, id).then(|| std::mem::replace(&mut name, crate::gen_dialect::DEFERRED.to_owned()));
        let at = |e: String| format!("{name}: {e}");

        // the location is taken now: the ops of its regions change the line while they are built
        let location = self.location();
        let mut attrs = self.attributes(id, &op).map_err(at)?;
        if let Some(real) = &deferred {
            attrs.push((crate::gen_dialect::DEFERRED_NAME.into(), StringAttribute::new(self.ctx, real).into()));
        }
        // (the function of a speculation is built under other names)
        if let Some(new) = self.rename.take() {
            attrs.retain(|(n, _)| n != "sym_name");
            attrs.push((
                "sym_name".into(),
                StringAttribute::new(self.ctx, &new).into(),
            ));
        }
        let is_callable = op
            .flags
            .contains(dark_lang_dil::parser::ir::flags::OpFlags::ISOLATED_FROM_ABOVE)
            && op
                .flags
                .contains(dark_lang_dil::parser::ir::flags::OpFlags::SYMBOL)
            && !op.regions.is_empty();
        let private_forced = std::mem::take(&mut self.private_next);
        if private_forced {
            attrs.retain(|(n, _)| n != "sym_visibility");
            attrs.push((
                "sym_visibility".into(),
                StringAttribute::new(self.ctx, "private").into(),
            ));
        } else if !self.declare_only
            && is_callable
            && op.sym_name.is_valid()
            && (self.partial || self.reloc_targets.contains(self.ours.get_ident(op.sym_name)))
        {
            // Keep functions referenced by surviving runtime relocations (e.g. vtables) exported
            // so `OrcJit::write_relocations` can resolve them.
            attrs.retain(|(n, _)| n != "sym_visibility");
        }
        // an op that defines a symbol says its name
        if op.sym_name.is_valid() && !attrs.iter().any(|(n, _)| n == "sym_name") {
            attrs.push((
                "sym_name".into(),
                StringAttribute::new(self.ctx, self.ours.get_ident(op.sym_name)).into(),
            ));
        }

        let results: Vec<Type<'c>> = op
            .results
            .iter()
            .map(|(r, _)| self.ty(self.ours.value(*r).ty))
            .collect::<Result<_, _>>()
            .map_err(at)?;
        // the operands, and after them the arguments of each successor
        let mut operands: Vec<Value<'c, '_>> = Vec::new();
        let own = self.dialect(op.dialect).and_then(|d| d.mlir_operands(self.dil, self.ours, id));
        let own = own.unwrap_or_else(|| op.operands.iter().map(|u| u.value).collect());
        for value in own.into_iter().chain(op.successors.iter().flat_map(|s| s.args.iter().map(|u| u.value))) {
            let raw = *self.values.get(&value).ok_or_else(|| {
                at(format!(
                    "a value used before it is defined ({})",
                    self.ours.get_ident(self.ours.value(value).name)
                ))
            })?;
            // SAFETY: see `place_emitted`
            operands.push(unsafe { Value::from_raw(raw) });
        }
        let successors: Vec<BlockRef<'c, '_>> = op
            .successors
            .iter()
            .map(|s| {
                let raw = *self
                    .blocks
                    .get(&s.block)
                    .ok_or_else(|| at("a branch to a block that is not built".into()))?;
                // SAFETY: the block belongs to the region being built, which is alive
                Ok(unsafe { BlockRef::from_raw(raw) })
            })
            .collect::<Result<_, String>>()?;
        let successor_refs: Vec<&Block<'c>> = successors.iter().map(|b| &**b).collect();

        let mut regions = Vec::new();
        let is_func = is_callable;
        let saved_entry = (self.func_entry, self.func_entry_pos);
        for (ri, &r) in op.regions.iter().enumerate() {
            if !self.declare_only {
                let res = self.region_with(r, is_func && ri == 0);
                if is_func {
                    (self.func_entry, self.func_entry_pos) = saved_entry;
                }
                regions.push(res?);
            }
        }
        // (an op may want its last region first)
        if regions.len() > 1 && self.dialect(op.dialect).is_some_and(|d| d.mlir_last_region_first(self.ours, id)) {
            let default = regions.pop();
            regions.splice(0..0, default);
        }
        // what is only declared here is private
        if self.declare_only && !attrs.iter().any(|(n, _)| n == "sym_visibility") {
            attrs.push((
                "sym_visibility".into(),
                StringAttribute::new(self.ctx, "private").into(),
            ));
        }
        // MLIR may want more regions than the IR has (an empty body for a declaration)
        let wanted = self.dialect(op.dialect).map_or(regions.len(), |d| {
            d.mlir_region_count(self.dil, self.ours, id)
        });
        while regions.len() < wanted {
            regions.push(Region::new());
        }

        let mut gep_nowrap: Option<u32> = None;
        let identifiers: Vec<(Identifier<'c>, Attribute<'c>)> = attrs
            .iter()
            .filter_map(|(n, v)| {
                if n == "noWrapFlags"
                    && let Ok(ia) = IntegerAttribute::try_from(*v)
                {
                    gep_nowrap = Some(ia.value() as u32);
                    return None;
                }
                Some((Identifier::new(self.ctx, n), *v))
            })
            .collect();
        let built = OperationBuilder::new(&name, location)
            .add_attributes(&identifiers)
            .add_operands(&operands)
            .add_results(&results)
            .add_regions_vec(regions)
            .add_successors(&successor_refs)
            .build()
            .map_err(|e| at(format!("{e}")))?;
        if let Some(flags) = gep_nowrap {
            // SAFETY: `built` is a live MLIR operation owned here; the shim dyn_casts to `LLVM::GEPOp`.
            unsafe { dark_mlir_set_gep_nowrap_flags(built.to_raw(), flags) };
        }
        Ok(built)
    }

    /// Builds the function `name` that continues `func` from the block number `header` (see [`build_osr`]); returns its parameter and result types.
    fn place_osr(
        &mut self,
        func: OpId,
        header: usize,
        name: &str,
        module_body: &BlockRef<'c, '_>,
        stubs: &FastMap<BlockId, DeoptStub>,
        polls: &[OsrPoll],
    ) -> Result<(Vec<TypeId>, Vec<TypeId>), String> {
        let plan = dark_lang_dil::vm::osr::native_plan(self.ours, func, header).ok_or("this loop cannot be continued in native code (it has ops with regions, or uses a value nothing defines)")?;
        let Some(MlirAttr::Ir(AttrValue::Type(function_type, _))) =
            ir_attr(self.dil, self.ours, func, "function_type")
        else {
            return Err("a function with no type".into());
        };
        let Some(DilType::Func(signature)) = self.dil.get_type(function_type.base()).cloned()
        else {
            return Err("a function with no type".into());
        };
        let inputs: Vec<TypeId> = plan.inputs.iter().map(|v| self.ours.value(*v).ty).collect();
        self.line = self.line_of(func).max(1);
        let region = Region::new();
        let typed = inputs
            .iter()
            .map(|t| Ok((self.ty(*t)?, self.location())))
            .collect::<Result<Vec<_>, String>>()?;
        let entry = region.append_block(Block::new(&typed));
        let saved_entry = (self.func_entry, self.func_entry_pos);
        self.func_entry = Some(entry.to_raw());
        self.func_entry_pos = 0;
        let mut refs: Vec<BlockRef<'c, '_>> = Vec::new();
        // the blocks that never ran are left to the interpreter, when every value it needs is there: the blocks native code runs are those reached from the
        // header without going on past one of them
        let mut rare: FastSet<BlockId> = stubs
            .keys()
            .copied()
            .filter(|b| *b != plan.header && plan.blocks.contains(b))
            .collect();
        let live = loop {
            let mut live = FastSet::default();
            let mut pending = vec![plan.header];
            while let Some(b) = pending.pop() {
                if !live.insert(b) || rare.contains(&b) {
                    continue;
                }
                let tail = self.ours.block(b).tail;
                if tail.is_valid() {
                    pending.extend(self.ours.op(tail).successors.iter().map(|s| s.block));
                }
            }
            let mut defined: FastSet<ValueId> = plan.inputs.iter().copied().collect();
            for &b in &live {
                defined.extend(self.ours.block(b).args.iter().copied());
                if !rare.contains(&b) {
                    for op in self.ours.block_ops(b) {
                        defined.extend(self.ours.op(op).results.iter().map(|&(r, _)| r));
                    }
                }
            }
            let bad: Vec<BlockId> = rare
                .iter()
                .copied()
                .filter(|r| stubs[r].inputs.iter().any(|v| !defined.contains(v)))
                .collect();
            if bad.is_empty() {
                break live;
            }
            for b in bad {
                rare.remove(&b);
            }
        };
        let emitted: Vec<BlockId> = plan.blocks.iter().copied().filter(|b| live.contains(b)).collect();
        for &b in &emitted {
            let args: Vec<ValueId> = self.ours.block(b).args.to_vec();
            let typed = args
                .iter()
                .map(|v| Ok((self.ty(self.ours.value(*v).ty)?, self.location())))
                .collect::<Result<Vec<_>, String>>()?;
            let appended = region.append_block(Block::new(&typed));
            self.blocks.insert(b, appended.to_raw());
            for (i, v) in args.iter().enumerate() {
                let argument = appended.argument(i).map_err(|e| e.to_string())?;
                self.values.insert(*v, Value::from(argument).to_raw());
            }
            refs.push(appended);
        }
        // the values the loop uses that were made before it are the parameters, except the constants: those are made again at the entry, so the code sees
        // the numbers (a division by a parameter that is 2 is a division, by the constant 2 a shift)
        for (i, v) in plan.inputs.iter().enumerate().skip(plan.header_args) {
            let constant = match self.ours.value(*v).def {
                dark_lang_dil::parser::ir::value::ValueDef::OpResult { op } => {
                    let data = self.ours.op(op);
                    (data.operands.is_empty()
                        && data.regions.is_empty()
                        && data.results.len() == 1
                        && data.flags.contains(dark_lang_dil::parser::ir::flags::OpFlags::PURE))
                    .then_some(op)
                }
                _ => None,
            };
            if let Some(op) = constant {
                if self.place(op, &entry).is_ok() {
                    continue;
                }
            }
            let argument = entry.argument(i).map_err(|e| e.to_string())?;
            self.values.insert(*v, Value::from(argument).to_raw());
        }
        // Quick-tier OSR code polls its upgrade cells at loop headers so long-running loops
        // (including secondary loops entered after the first loop finishes) switch to full-tier code.
        let polls = if std::env::var_os("DARK_NO_POLL").is_some() {
            &[][..]
        } else {
            polls
        };
        // Place blocks in dominator preorder rooted at `plan.header` so every dominating
        // op result is populated in `self.values` before any dominated block or nested region uses it.
        let in_emitted: FastSet<BlockId> = emitted.iter().copied().collect();
        let dom = dark_lang_adt::dom_tree::KeyedDomTree::build(plan.header, |b, out| {
            let tail = self.ours.block(b).tail;
            if tail.is_valid() {
                for s in self.ours.op(tail).successors.iter() {
                    if in_emitted.contains(&s.block) {
                        out.push(s.block);
                    }
                }
            }
        });
        let block_idx: FastMap<BlockId, usize> =
            emitted.iter().enumerate().map(|(i, &b)| (b, i)).collect();
        let mut place_order: Vec<usize> = dom
            .preorder()
            .filter_map(|b| block_idx.get(&b).copied())
            .collect();
        for i in 0..emitted.len() {
            if !place_order.contains(&i) {
                place_order.push(i);
            }
        }
        let mut polled: Vec<(&OsrPoll, BlockRef<'c, '_>, BlockRef<'c, '_>, BlockRef<'c, '_>)> =
            Vec::new();
        for idx in place_order {
            let b = &emitted[idx];
            let block = &refs[idx];
            if !rare.contains(b) {
                let target = if let Some(poll) = polls.iter().find(|p| p.block == *b) {
                    let cont = region.append_block(Block::new(&[]));
                    let exit = region.append_block(Block::new(&[]));
                    polled.push((poll, *block, cont, exit));
                    cont
                } else {
                    *block
                };
                for op in self.ours.block_ops(*b).collect::<Vec<_>>() {
                    if let Err(e) = self.place(op, &target) {
                        (self.func_entry, self.func_entry_pos) = saved_entry;
                        return Err(e);
                    }
                }
            }
        }
        if !polled.is_empty() {
            let output_types = signature
                .outputs
                .iter()
                .map(|t| self.ty(*t))
                .collect::<Result<Vec<_>, _>>()?;
            for (poll, header, cont, exit) in polled {
                let mut passed = Vec::with_capacity(poll.inputs.len());
                let mut input_types = Vec::with_capacity(poll.inputs.len());
                for v in &poll.inputs {
                    let raw = *self
                        .values
                        .get(v)
                        .ok_or("a value the loop passes on is not made")?;
                    // SAFETY: a value of a block of the function being built
                    passed.push(unsafe { Value::from_raw(raw) });
                    input_types.push(self.ty(self.ours.value(*v).ty)?);
                }
                crate::boxed::poll(self.ctx, self.location(), &header, poll.cell, &exit, &cont)?;
                crate::boxed::forward(
                    self.ctx,
                    self.location(),
                    &exit,
                    poll.cell,
                    FunctionType::new(self.ctx, &input_types, &output_types),
                    &passed,
                )?;
            }
        }
        // (after the others: the values a stub passes are made by them)
        for (b, block) in emitted.iter().zip(&refs) {
            if !rare.contains(b) {
                continue;
            }
            let stub = &stubs[b];
            let mut passed = Vec::new();
            for (v, kind) in stub.inputs.iter().zip(&stub.params) {
                let raw = *self
                    .values
                    .get(v)
                    .ok_or("a value a deoptimization passes is not made")?;
                // SAFETY: a value of a block of the function being built
                passed.push((*kind, unsafe { Value::from_raw(raw) }));
            }
            let ret = match signature.outputs.first() {
                Some(t) => Some((stub.ret, self.ty(*t)?)),
                None => None,
            };
            crate::boxed::declare_resume(self.ctx, module_body, &stub.symbol)?;
            crate::boxed::deopt_exit(self.ctx, self.location(), block, &stub.symbol, &passed, ret)?;
        }
        // the entry goes to the header with the values the header's arguments had
        let at = emitted
            .iter()
            .position(|b| *b == plan.header)
            .ok_or("the header is not among the blocks")?;
        let passed: Vec<Value<'c, '_>> = (0..plan.header_args)
            .map(|i| {
                entry
                    .argument(i)
                    .map(Value::from)
                    .map_err(|e| e.to_string())
            })
            .collect::<Result<_, _>>()?;
        let branch = crate::boxed::branch(self.location(), &passed, &refs[at])?;
        entry.append_operation(branch);
        drop(refs);
        (self.func_entry, self.func_entry_pos) = saved_entry;
        let input_types = inputs
            .iter()
            .map(|t| self.ty(*t))
            .collect::<Result<Vec<_>, _>>()?;
        let output_types = signature
            .outputs
            .iter()
            .map(|t| self.ty(*t))
            .collect::<Result<Vec<_>, _>>()?;
        module_body.append_operation(crate::boxed::function(
            self.ctx,
            self.location(),
            name,
            FunctionType::new(self.ctx, &input_types, &output_types),
            region,
        )?);
        Ok((inputs, signature.outputs.to_vec()))
    }

    fn region_with(&mut self, id: RegionId, is_func_body: bool) -> Result<Region<'c>, String> {
        let region = Region::new();
        // a block nothing reaches is left out: MLIR's conversion to the llvm dialect passes over it, and its ops would stay
        // unconverted unless some other pass happened to remove it first
        let listed = &self.ours.region(id).blocks;
        let mut reached = flow_order(self.ours, listed);
        reached.sort_unstable();
        let blocks: Vec<_> = reached.into_iter().map(|at| listed[at]).collect();
        let mut refs: Vec<BlockRef<'c, '_>> = Vec::new();
        // (the body of the function being speculated about: the first region built)
        let constants = self.spec_args.take().unwrap_or_default();
        let float_constants = self.spec_floats.take().unwrap_or_default();
        // every block first, so that a branch can name one that comes later
        for (at, &b) in blocks.iter().enumerate() {
            let args: Vec<ValueId> = self.ours.block(b).args.to_vec();
            let typed = args
                .iter()
                .map(|v| Ok((self.ty(self.ours.value(*v).ty)?, self.location())))
                .collect::<Result<Vec<_>, String>>()?;
            let appended = region.append_block(Block::new(&typed));
            self.blocks.insert(b, appended.to_raw());
            for (i, v) in args.iter().enumerate() {
                let argument = appended.argument(i).map_err(|e| e.to_string())?;
                // a parameter that is a constant in this build is that constant (the argument is unused)
                if at == 0 {
                    if let Some(&(_, value)) = constants.iter().find(|(p, _)| *p == i) {
                        let ty = self.ty(self.ours.value(*v).ty)?;
                        let result = crate::speculate::constant(
                            self.ctx,
                            self.location(),
                            &appended,
                            ty,
                            value,
                        )?;
                        self.values.insert(*v, Value::from(result).to_raw());
                        continue;
                    }
                }
                if at == 0 {
                    if let Some(&(_, bits)) = float_constants.iter().find(|(p, _)| *p == i) {
                        let ty = self.ty(self.ours.value(*v).ty)?;
                        let result = crate::speculate::float_constant(
                            self.ctx,
                            self.location(),
                            &appended,
                            ty,
                            f64::from_bits(bits),
                        )?;
                        self.values.insert(*v, Value::from(result).to_raw());
                        continue;
                    }
                }
                self.values.insert(*v, Value::from(argument).to_raw());
            }
            refs.push(appended);
        }
        if is_func_body {
            self.func_entry = refs.first().map(|b| b.to_raw());
            self.func_entry_pos = 0;
        }
        // filled in control-flow order, whatever order they are listed in: a value is made where it dominates its uses, which
        // can be a block listed after one that uses it, and it has to have been built by then
        for at in flow_order(self.ours, &blocks) {
            for op in self.ours.block_ops(blocks[at]).collect::<Vec<_>>() {
                self.place(op, &refs[at])?;
            }
        }
        drop(refs);
        Ok(region)
    }
}

