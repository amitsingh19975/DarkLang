//! The structure of `wasmssa` as the VM runs it. A function is a `func.func` whose parameters are locals: each is a cell (`memref<T>`) that the entry fills from the argument. `local`,
//! `local_get`, `local_set` and `local_tee` are `memref` ops on a cell, a global is a `memref.global` read and written through `memref.get_global`, and `block`, `loop`, `if`,
//! `block_return`, `branch_if` and `return` are `cf` branches: the body of a `block` is inlined where the block is and its `block_return` branches to the block that follows (the
//! target after the `>`); a `loop`'s branch targets (`branch_if … to level N`) are its entry. `level 0` is the nearest enclosing `block`, `loop` or `if`.
//!
//! Not here: `import_global`, `import_mem`, `import_table`, `table` and the memory instructions (the table has none): `wasmssa.memory` is only declared, and has no operations.

use crate::parser::{
    ir::{
        attr::{AttrValue, DenseData, ElemKind},
        ids::{BlockId, OpId, TypeId, ValueId},
        loc::TokenSpanIndex,
        types::Type,
    },
    rewrite::{OpSpec, PatternSet, Rewriter},
};

type Rw<'a, 'b> = Rewriter<'a, 'b>;

pub(super) const NAMES: &[&str] = &[
    "wasmssa.func",
    "wasmssa.import_func",
    "wasmssa.local",
    "wasmssa.local_get",
    "wasmssa.local_set",
    "wasmssa.local_tee",
    "wasmssa.global",
    "wasmssa.global_get",
    "wasmssa.global_set",
    "wasmssa.block",
    "wasmssa.loop",
    "wasmssa.if",
    "wasmssa.block_return",
    "wasmssa.branch_if",
    "wasmssa.return",
    "wasmssa.call",
    "wasmssa.memory",
    "wasmssa.table",
    "wasmssa.import_global",
    "wasmssa.import_mem",
    "wasmssa.import_table",
];

fn operands_of(rw: &Rw, op: OpId) -> Vec<ValueId> {
    rw.module().op(op).operands.iter().map(|u| u.value).collect()
}

fn made(rw: &mut Rw, op: OpId, spec: OpSpec) -> OpId {
    rw.create_before(op, spec)
}

fn int_k(rw: &mut Rw, op: OpId, n: i128, ty: TypeId) -> ValueId {
    let id = rw.module().intern_int(n);
    let inner = rw.ctx().intern_attr(AttrValue::Int(id, TokenSpanIndex::INVALID));
    let typed = rw.ctx().intern_attr(AttrValue::Typed { value: inner, ty, span: TokenSpanIndex::INVALID });
    rw.constant(op, typed, ty)
}

fn zero_of(rw: &mut Rw, op: OpId, ty: TypeId) -> Option<ValueId> {
    match rw.ctx().get_type(ty.base())? {
        Type::Integer(_) => Some(int_k(rw, op, 0, ty)),
        Type::Float(_) => {
            let real = dark_lang_common::value_store::Real::new(rug::Integer::from(0), rug::Integer::from(0), true);
            let id = rw.module().buf.value_store.intern_real(real);
            let inner = rw.ctx().intern_attr(AttrValue::Real(id, TokenSpanIndex::INVALID));
            let typed = rw.ctx().intern_attr(AttrValue::Typed { value: inner, ty, span: TokenSpanIndex::INVALID });
            Some(rw.constant(op, typed, ty))
        }
        _ => None,
    }
}

fn cell_of(rw: &mut Rw, elem: TypeId) -> TypeId {
    rw.ctx().intern_type(Type::Memref { elem, dims: smallvec::SmallVec::new(), attrs: crate::parser::ir::ids::AttrId::INVALID })
}

fn contents(rw: &Rw, ty: TypeId) -> Option<TypeId> {
    match rw.ctx().get_type(ty.base())? {
        Type::Memref { elem, dims, .. } if dims.is_empty() => Some(*elem),
        _ => None,
    }
}

fn is(rw: &Rw, op: OpId, name: &str) -> bool {
    rw.module().get_string(rw.module().op(op).name) == name
}

fn int_attr(rw: &Rw, op: OpId, key: &str) -> Option<i64> {
    match rw.m().attr(op, key)? {
        AttrValue::Int(id, _) => rw.module().integer(*id)?.to_i64(),
        AttrValue::Typed { value, .. } => match rw.ctx().get_attr(*value)? {
            AttrValue::Int(id, _) => rw.module().integer(*id)?.to_i64(),
            _ => None,
        },
        _ => None,
    }
}

/// A label a branch can name: where it goes, for a `loop` (its entry) and for the other two (the block after).
struct Frame {
    is_loop: bool,
    entry: Option<BlockId>,
    exit: BlockId,
}

fn is_zero(rw: &mut Rw, op: OpId, flag: ValueId) -> ValueId {
    let ty = rw.module().value(flag).ty;
    let zero = int_k(rw, op, 0, ty);
    let i1 = rw.ctx().intern_type(Type::Integer(1));
    let text = rw.module().intern_string("ne");
    let p = rw.ctx().intern_attr(AttrValue::Str(text, TokenSpanIndex::INVALID));
    let c = made(rw, op, OpSpec::new("arith.cmpi").operands(&[flag, zero]).result(i1).attr("predicate", p));
    rw.results(c)[0]
}

/// The terminators of `blocks` (and, inlined, of the bodies under them) as `cf` branches.
fn lower_blocks(rw: &mut Rw, blocks: Vec<BlockId>, stack: &mut Vec<Frame>, exits: &std::collections::HashMap<OpId, BlockId>) -> Option<()> {
    for b in blocks {
        let Some(term) = rw.terminator(b) else { continue };
        let name = rw.module().get_string(rw.module().op(term).name).to_owned();
        match name.as_str() {
            "wasmssa.block_return" => {
                let exit = stack.last()?.exit;
                let args = operands_of(rw, term);
                rw.replace_with(term, OpSpec::new("cf.br").successor(exit, &args))?;
            }
            "wasmssa.branch_if" => {
                let level = usize::try_from(int_attr(rw, term, "exitLevel")?).ok()?;
                let frame = stack.get(stack.len().checked_sub(level + 1)?)?;
                let dest = if frame.is_loop { frame.entry? } else { frame.exit };
                let operands = operands_of(rw, term);
                let (flag, args) = operands.split_first()?;
                let other = rw.module().op(term).successors.first()?;
                let (other_block, other_args) = (other.block, other.args.iter().map(|u| u.value).collect::<Vec<_>>());
                let c = is_zero(rw, term, *flag);
                rw.replace_with(term, OpSpec::new("cf.cond_br").operand(c).successor(dest, args).successor(other_block, &other_args))?;
            }
            "wasmssa.return" => {
                let values = operands_of(rw, term);
                rw.replace_with(term, OpSpec::new("func.return").operands(&values))?;
            }
            "wasmssa.block" | "wasmssa.loop" | "wasmssa.if" => {
                let is_if = name == "wasmssa.if";
                let operands = operands_of(rw, term);
                let (flag, inputs) = if is_if { (Some(*operands.first()?), operands[1..].to_vec()) } else { (None, operands) };
                let exit = *exits.get(&term)?;
                let regions: Vec<_> = rw.module().op(term).regions.to_vec();
                let entries: Vec<Option<BlockId>> = regions.iter().map(|&r| rw.module().region(r).blocks.first().copied()).collect();
                let bodies: Vec<Vec<BlockId>> = regions.iter().map(|&r| rw.blocks_of(r).to_vec()).collect();
                let mut after = b;
                for (r, region) in regions.iter().enumerate() {
                    if bodies[r].is_empty() {
                        continue;
                    }
                    rw.inline_region_after(*region, after)?;
                    after = *bodies[r].last()?;
                }
                let is_loop = name == "wasmssa.loop";
                if is_if {
                    let then = entries.first().copied().flatten().unwrap_or(exit);
                    let other = entries.get(1).copied().flatten().unwrap_or(exit);
                    let c = is_zero(rw, term, flag?);
                    rw.replace_with(term, OpSpec::new("cf.cond_br").operand(c).successor(then, &inputs).successor(other, &inputs))?;
                } else {
                    let entry = entries.first().copied().flatten().unwrap_or(exit);
                    rw.replace_with(term, OpSpec::new("cf.br").successor(entry, &inputs))?;
                }
                stack.push(Frame { is_loop, entry: entries.first().copied().flatten(), exit });
                let inner: Vec<BlockId> = bodies.into_iter().flatten().collect();
                lower_blocks(rw, inner, stack, exits)?;
                stack.pop();
            }
            _ => {}
        }
    }
    Some(())
}

fn lower_func(rw: &mut Rw, op: OpId) -> Option<()> {
    if let Some(&region) = rw.module().op(op).regions.first() {
        let entry = rw.module().region(region).blocks.first().copied();
        if let Some(entry) = entry {
            // each parameter is a local: one that is only read is the value, one that is written is a cell the entry fills
            let first = rw.module().block_ops(entry).next();
            if let Some(first) = first {
                for arg in rw.block_args(entry) {
                    let mut users = rw.user_ops(arg);
                    users.dedup();
                    let written = users.iter().any(|&u| is(rw, u, "wasmssa.local_set") || is(rw, u, "wasmssa.local_tee"));
                    let cell = if written {
                        let ty = rw.module().value(arg).ty;
                        let cell_ty = cell_of(rw, ty);
                        let cell = made(rw, first, OpSpec::new("memref.alloca").result(cell_ty));
                        let cell = rw.results(cell)[0];
                        made(rw, first, OpSpec::new("memref.store").operands(&[arg, cell]));
                        Some(cell)
                    } else {
                        None
                    };
                    for u in users {
                        let operands = operands_of(rw, u);
                        if operands.first() != Some(&arg) {
                            continue;
                        }
                        match (rw.module().get_string(rw.module().op(u).name).to_owned().as_str(), cell) {
                            ("wasmssa.local_get", Some(cell)) => {
                                let ty = rw.module().value(*rw.results(u).first()?).ty;
                                rw.replace_with(u, OpSpec::new("memref.load").operand(cell).result(ty))?;
                            }
                            ("wasmssa.local_get", None) => {
                                rw.replace(u, &[arg])?;
                            }
                            ("wasmssa.local_set", Some(cell)) => {
                                made(rw, u, OpSpec::new("memref.store").operands(&[*operands.get(1)?, cell]));
                                rw.erase(u)?;
                            }
                            ("wasmssa.local_tee", Some(cell)) => {
                                let value = *operands.get(1)?;
                                made(rw, u, OpSpec::new("memref.store").operands(&[value, cell]));
                                rw.replace(u, &[value])?;
                            }
                            _ => {}
                        }
                    }
                }
            }
        }
        // where each block, loop and if ends, by the label written after its `>`: found before any body is moved, as a label is only unique in its own region
        let mut exits = std::collections::HashMap::new();
        for inner in crate::parser::ir::walk::ops_under(rw.module(), op) {
            if !(is(rw, inner, "wasmssa.block") || is(rw, inner, "wasmssa.loop") || is(rw, inner, "wasmssa.if")) {
                continue;
            }
            let Some(AttrValue::Str(label, _)) = rw.m().attr(inner, "target").cloned() else { return None };
            let label = rw.module().get_string(label).to_owned();
            let block = rw.module().op(inner).parent;
            let region = rw.module().block(block).parent;
            let found = rw.blocks_of(region).into_iter().find(|&b| rw.module().get_ident(rw.module().block(b).label) == label)?;
            exits.insert(inner, found);
        }
        let blocks = rw.blocks_of(region).to_vec();
        lower_blocks(rw, blocks, &mut Vec::new(), &exits)?;
    }
    rw.modify(op, |m| m.rename("func.func"))
}

/// The bytes of a constant of a scalar type, for a global's initial value.
fn constant_bytes(rw: &Rw, value: &AttrValue, ty: TypeId) -> Option<(Vec<u8>, ElemKind, u32)> {
    let inner = match value {
        AttrValue::Typed { value, .. } => rw.ctx().get_attr(*value)?.clone(),
        other => other.clone(),
    };
    match (rw.ctx().get_type(ty.base())?, inner) {
        (Type::Integer(w), AttrValue::Int(id, _)) => {
            let n = rw.module().integer(id)?.to_i128()?;
            let bytes = (*w as usize).div_ceil(8);
            Some((n.to_le_bytes()[..bytes].to_vec(), ElemKind::Int, *w))
        }
        (Type::Float(k), AttrValue::Real(id, _)) => {
            let real = rw.module().buf.value_store.get_real(&id);
            let f: f64 = real.to_string().replace(' ', "").parse().ok()?;
            match k.width() {
                32 => Some(((f as f32).to_le_bytes().to_vec(), ElemKind::Float, 32)),
                64 => Some((f.to_le_bytes().to_vec(), ElemKind::Float, 64)),
                _ => None,
            }
        }
        _ => None,
    }
}

/// The address of the global an op names (`llvm.mlir.addressof`).
fn address_of_global(rw: &mut Rw, op: OpId) -> Option<ValueId> {
    let ptr = rw.ctx().intern_type(Type::Ptr);
    let name = rw.m().attr(op, "global")?.clone();
    let name = rw.ctx().intern_attr(name);
    let g = made(rw, op, OpSpec::new("llvm.mlir.addressof").result(ptr).attr("global_name", name));
    Some(rw.results(g)[0])
}

fn lower_global(rw: &mut Rw, op: OpId) -> Option<()> {
    let ty = match rw.m().attr(op, "type")? {
        AttrValue::Type(t, _) => *t,
        _ => return None,
    };
    let region = *rw.module().op(op).regions.first()?;
    let initial = initial_value(rw, op, ty, 0);
    // the op itself becomes the `llvm.mlir.global` (the symbol it names stays), and the body that computed the value goes. Its bytes are in the runtime's data, so every function of
    // every module the JIT builds reads and writes the same global
    rw.editor.erase_region(region);
    let (module, _, _) = rw.editor.parts();
    module.op_mut(op).regions.clear();
    global_op(rw, op, ty, initial)
}

/// The op `op` (a `wasmssa.global` or an import) as the `llvm.mlir.global` of a value of type `ty` that starts as `initial` (zero for none).
fn global_op(rw: &mut Rw, op: OpId, ty: TypeId, initial: Option<crate::parser::ir::ids::AttrId>) -> Option<()> {
    let held = rw.ctx().intern_attr(AttrValue::Type(ty, TokenSpanIndex::INVALID));
    rw.modify(op, |m| {
        m.rename("llvm.mlir.global");
        m.set_attr("global_type", held);
        for key in ["type", "isMutable", "exported", "importName", "moduleName"] {
            m.remove_attr(key);
        }
        if let Some(v) = initial {
            m.set_attr("value", v);
        }
    })
}

/// The value a global starts as: the constant its body returns, or the starting value of the global it reads (`wasmssa.global_get`), as the bytes of a `llvm.mlir.global`; `None`
/// for zero (which is also what an imported global starts as: the host that links it writes the value in the runtime's data of that name).
fn initial_value(rw: &mut Rw, op: OpId, ty: TypeId, depth: u32) -> Option<crate::parser::ir::ids::AttrId> {
    let region = *rw.module().op(op).regions.first()?;
    let entry = *rw.module().region(region).blocks.first()?;
    let body: Vec<OpId> = rw.module().block_ops(entry).collect();
    for o in body {
        if is(rw, o, "wasmssa.const") {
            let value = rw.m().attr(o, "value").cloned()?;
            let (bytes, kind, bits) = constant_bytes(rw, &value, ty)?;
            if bytes.iter().all(|&b| b == 0) {
                return None;
            }
            let tensor = rw.ctx().intern_type(Type::Tensor { elem: ty, dims: smallvec::SmallVec::new(), attrs: crate::parser::ir::ids::AttrId::INVALID });
            let blob = rw.ctx().intern_blob(bytes);
            return Some(rw.ctx().intern_attr(AttrValue::Dense { ty: tensor, data: DenseData::Packed { kind, bits, count: 1, blob }, span: TokenSpanIndex::INVALID }));
        }
        if is(rw, o, "wasmssa.global_get") && depth < 8 {
            let Some(AttrValue::SymbolRef(path, _)) = rw.m().attr(o, "global").cloned() else { return None };
            let name = rw.module().get_ident(*path.last()?).to_owned();
            use dark_lang_common::index::Index as _;
            let other = crate::parser::ir::walk::ops_under(rw.module(), rw.module().root)
                .into_iter()
                .find(|&g| rw.module().op(g).sym_name.is_valid() && rw.module().get_ident(rw.module().op(g).sym_name) == name)?;
            if is(rw, other, "llvm.mlir.global") {
                // (it is lowered already: its bytes are its `value`)
                let value = rw.m().attr(other, "value").cloned()?;
                return Some(rw.ctx().intern_attr(value));
            }
            return initial_value(rw, other, ty, depth + 1);
        }
    }
    None
}

pub(super) fn patterns(set: &mut PatternSet) {
    set.on("wasmssa.func").named("wasm-structure").run(lower_func);
    // the terminators are lowered with the function that holds them (a pattern that never matches says the op has a lowering)
    for name in ["wasmssa.block", "wasmssa.loop", "wasmssa.if", "wasmssa.block_return", "wasmssa.branch_if", "wasmssa.return"] {
        set.on(name).named("wasm-structure").run(|_, _| None);
    }
    set.on("wasmssa.import_func").named("wasm-structure").run(|rw, op| {
        let vis = rw.module().intern_string("private");
        let vis = rw.ctx().intern_attr(AttrValue::Str(vis, TokenSpanIndex::INVALID));
        // (the docs write the type in the attributes: `{type = (i32) -> ()}`)
        let written = rw.m().attr(op, "type").cloned().map(|a| rw.ctx().intern_attr(a));
        let has_type = rw.m().attr(op, "function_type").is_some();
        rw.modify(op, |m| {
            m.rename("func.func");
            m.set_attr("sym_visibility", vis);
            if let (false, Some(t)) = (has_type, written) {
                m.set_attr("function_type", t);
                m.remove_attr("type");
            }
            for key in ["importName", "moduleName"] {
                m.remove_attr(key);
            }
        })
    });
    // a memory and a table (declared, or imported) are what the dialect has no instruction for: nothing reads, writes, grows or indexes one, so they leave nothing to run
    for name in ["wasmssa.memory", "wasmssa.table", "wasmssa.import_mem", "wasmssa.import_table"] {
        set.on(name).named("wasm-structure").run(|rw, op| rw.erase(op));
    }
    // an imported global is a global that starts as zero: the host that links it writes the value into the runtime's data that is named as the global is
    set.on("wasmssa.import_global").named("wasm-globals").run(|rw, op| {
        let ty = match rw.m().attr(op, "type")? {
            AttrValue::Type(t, _) => *t,
            _ => return None,
        };
        global_op(rw, op, ty, None)
    });
    set.on("wasmssa.local").named("wasm-locals").run(|rw, op| {
        let cell = rw.module().value(*rw.results(op).first()?).ty;
        let elem = contents(rw, cell)?;
        let made_cell = made(rw, op, OpSpec::new("memref.alloca").result(cell));
        let m = rw.results(made_cell)[0];
        let zero = zero_of(rw, op, elem)?;
        made(rw, op, OpSpec::new("memref.store").operands(&[zero, m]));
        rw.replace(op, &[m])
    });
    set.on("wasmssa.local_get").named("wasm-locals").run(|rw, op| {
        let [cell] = <[ValueId; 1]>::try_from(operands_of(rw, op)).ok()?;
        contents(rw, rw.module().value(cell).ty)?;
        let ty = rw.module().value(*rw.results(op).first()?).ty;
        rw.replace_with(op, OpSpec::new("memref.load").operand(cell).result(ty))
    });
    for name in ["wasmssa.local_set", "wasmssa.local_tee"] {
        set.on(name).named("wasm-locals").run(move |rw, op| {
            let [cell, value] = <[ValueId; 2]>::try_from(operands_of(rw, op)).ok()?;
            contents(rw, rw.module().value(cell).ty)?;
            made(rw, op, OpSpec::new("memref.store").operands(&[value, cell]));
            if name == "wasmssa.local_tee" {
                rw.replace(op, &[value])
            } else {
                rw.erase(op)
            }
        });
    }
    set.on("wasmssa.global").named("wasm-globals").run(lower_global);
    set.on("wasmssa.global_get").named("wasm-globals").run(|rw, op| {
        let ty = rw.module().value(*rw.results(op).first()?).ty;
        let g = address_of_global(rw, op)?;
        rw.replace_with(op, OpSpec::new("llvm.load").operand(g).result(ty))
    });
    set.on("wasmssa.global_set").named("wasm-globals").run(|rw, op| {
        let [value] = <[ValueId; 1]>::try_from(operands_of(rw, op)).ok()?;
        let g = address_of_global(rw, op)?;
        made(rw, op, OpSpec::new("llvm.store").operands(&[value, g]));
        rw.erase(op)
    });
    set.on("wasmssa.call").named("wasm-structure").run(|rw, op| {
        let operands = operands_of(rw, op);
        let callee = rw.m().attr(op, "callee")?.clone();
        let attr = rw.ctx().intern_attr(callee);
        let mut spec = OpSpec::new("func.call").operands(&operands).attr("callee", attr);
        for r in rw.results(op) {
            spec = spec.result(rw.module().value(r).ty);
        }
        rw.replace_with(op, spec)
    });
}
