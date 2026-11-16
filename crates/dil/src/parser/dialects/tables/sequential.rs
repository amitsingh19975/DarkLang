//! `omp` and `acc` run in sequence on one thread. This is what they mean here, and where that is not what a device or a team of threads would do:
//!
//! * A region op (`omp.parallel`, `single`, `master`, `masked`, `critical`, `teams`, `simd`, `sections`/`section`, `taskgroup`, `task`, `taskloop`, `scope`, `target`,
//!   `target_data`, `acc.parallel`, `kernels`, `serial`, `data`, `host_data`, …) is run once where it stands. A task runs at once, in place; a `target` or an `acc` compute
//!   region runs on the host (there is no device), and its data (`map`, `copyin`, `create`, …) is the host's own: a data clause op (`omp.map.info`, `acc.copyin`, …) is its
//!   variable, and `acc.enter_data`, `exit_data`, `update`, `wait`, `init`, `shutdown`, `set` and `omp.target_enter_data`, `target_exit_data`, `target_update` do nothing.
//! * A loop (`omp.wsloop`/`simd`/`distribute`/`taskloop`/`loop` around an `omp.loop_nest`, and `acc.loop` with `control(…)`) is nested `scf.for`s, one for each dimension; an
//!   `acc.loop` with no `control` runs its body once.
//! * What only orders or synchronizes threads (`barrier`, `taskwait`, `taskyield`, `flush`) does nothing; `omp.atomic.read/write/update/capture` (and `acc.atomic.*`) are a
//!   load, a store, a load and a store with the body between, and the ops of the body in sequence.
//! * The variables a clause hands to the body (`map_entries(%m -> %a : …)`, `use_device_addr`, …) are the variable itself: the host's data is the device's. The data-sharing
//!   clauses are not: `private`, `firstprivate`, `lastprivate`, `reduction` (and the `acc` recipes) give the body a fresh copy that the declared privatizer, reducer or
//!   recipe makes and settles (see `sequential_data`). A reducer or privatizer that is only named, never declared, leaves the body in the variable itself, which for
//!   one thread is what combining one private copy that started as the identity gives. The declarations (`omp.declare_reduction`, `omp.private`, the recipes of `acc`)
//!   go when no construct names them any more; `omp.critical.declare` only names a thing.
//! * The rest is in `sequential_more` (`omp`: `cancel`, `scan`, `ordered`, `iterator`, `interop`, the canonical loops and their transformations) and `acc_more` (`acc`: bounds, compute
//!   regions, shared memory, the reduction ops, `acc.loop` tiles). What only makes sense on a device has its meaning there: one thread, the host's memory.
//!
//! ```text
//! omp.parallel { omp.wsloop reduction(@add_f32 %acc -> %a : !llvm.ptr) { omp.loop_nest (%i, %j) : i32 = (%l0, %l1) to (%u0, %u1) step (%s0, %s1) { …  omp.yield } } omp.terminator }
//! acc.parallel { … acc.yield }
//! acc.loop control(%i : i32) = (%lb : i32) to (%ub : i32) step (%st : i32) { … acc.yield }
//! %a = acc.copyin varPtr(%x : memref<4xf32>) -> memref<4xf32> {name = "x"}
//! ```

use crate::{
    lexer::tokens::IrTokenKind::*,
    parser::{
        convert::dialect::{ConvertResult, OpConv},
        cst::{NodeId, dialect::CstParserResult, node::NodeKind, parser::Parser},
        ir::{
            attr::AttrValue,
            flags::OpFlags,
            ids::{BlockId, OpId, TypeId, ValueId},
            loc::TokenSpanIndex,
            op::RegionKind,
            types::Type,
        },
        rewrite::{OpSpec, PatternSet, Rewriter},
    },
};

use super::{Hooks, acc_more, sequential_data, sequential_more};

const OMP_REGIONS: &[&str] = &[
    "omp.parallel",
    "omp.wsloop",
    "omp.single",
    "omp.master",
    "omp.masked",
    "omp.critical",
    "omp.teams",
    "omp.simd",
    "omp.ordered.region",
    "omp.taskgroup",
    "omp.sections",
    "omp.section",
    "omp.distribute",
    "omp.workshare",
    "omp.workshare.loop_wrapper",
    "omp.workdistribute",
    "omp.task",
    "omp.taskloop.context",
    "omp.taskloop.wrapper",
    "omp.scope",
    "omp.loop",
    "omp.target",
    "omp.target_data",
    "omp.atomic.capture",
];
const ACC_REGIONS: &[&str] = &["acc.parallel", "acc.kernels", "acc.serial", "acc.data", "acc.host_data", "acc.kernel_environment", "acc.predicate_region"];
const NOTHING: &[&str] = &["omp.barrier", "omp.taskwait", "omp.flush", "omp.taskyield"];
/// Ops that are a list of clauses and do nothing.
const CLAUSE_ONLY: &[&str] = &[
    "omp.target_enter_data",
    "omp.target_exit_data",
    "omp.target_update",
    "acc.enter_data",
    "acc.exit_data",
    "acc.update",
    "acc.wait",
    "acc.init",
    "acc.shutdown",
    "acc.set",
    "acc.declare_enter",
    "acc.declare_exit",
    "acc.declare",
];
/// Ops that are one of their operands (what the host has, the device has).
const IS_VARIABLE: &[&str] = &[
    "omp.map.info",
    "omp.threadprivate",
    "acc.copyin",
    "acc.create",
    "acc.present",
    "acc.nocreate",
    "acc.attach",
    "acc.deviceptr",
    "acc.getdeviceptr",
    "acc.firstprivate",
    "acc.firstprivate_map",
    "acc.private",
    "acc.cache",
    "acc.declare_device_resident",
    "acc.declare_link",
    "acc.use_device",
    "acc.update_device",
    "acc.reduction",
];
/// Data clause ops with no result: the data is where it was.
const NO_RESULT: &[&str] = &["acc.copyout", "acc.delete", "acc.detach", "acc.update_host"];
/// Ops of values that only the clause ops above read.
const BOUNDS: &[&str] = &["omp.map.bounds", "acc.bounds"];
/// Declarations: a symbol that names a reducer, a privatizer or a recipe.
const DECLARATIONS: &[&str] = &[
    "omp.declare_reduction",
    "omp.private",
    "omp.critical.declare",
    "omp.declare_mapper",
    "acc.private.recipe",
    "acc.firstprivate.recipe",
    "acc.reduction.recipe",
    "acc.routine",
    "acc.global_ctor",
    "acc.global_dtor",
];
const ATOMICS: &[&str] = &["omp.atomic.read", "omp.atomic.write", "omp.atomic.update", "acc.atomic.read", "acc.atomic.write", "acc.atomic.update", "acc.atomic.capture"];
/// The clauses whose items are `%variable -> %argument : type`.
const ARGUMENT_CLAUSES: &[&str] = &[
    "private",
    "reduction",
    "in_reduction",
    "task_reduction",
    "map_entries",
    "use_device_addr",
    "use_device_ptr",
    "has_device_addr",
    "is_device_ptr",
    "host_eval",
    "firstprivate",
    "lastprivate",
];
/// The clauses of the region ops whose plain `%x` items are operands: `acc.parallel private(%p : T)`, `acc.loop tile(%a : i32)`.
const CAPTURED_CLAUSES: &[&str] = &["private", "firstprivate", "reduction", "tile"];
/// Words of a clause list that stand alone.
const BARE: &[&str] = &["async", "wait", "if_present", "finalize", "nowait", "attributes"];

pub(super) fn omp() -> Hooks {
    Hooks { parse: Some(parse), convert: Some(convert), lower: Some(("scf", patterns)), exec: None, lowered: OMP_LOWERED, types: Some((&["omp.cli", "omp.iterated"], sequential_more::types)) }
}

pub(super) fn acc() -> Hooks {
    Hooks { parse: Some(parse), convert: Some(convert), lower: Some(("scf", patterns)), exec: None, lowered: ACC_LOWERED, types: Some((&["acc.data_bounds_ty", "acc.private_type"], acc_more::types)) }
}

const OMP_LOWERED: &[&str] = &[
    "omp.new_cli",
    "omp.tile",
    "omp.fuse",
    "omp.interchange",
    "omp.reverse",
    "omp.stripe",
    "omp.unroll_full",
    "omp.unroll_heuristic",
    "omp.unroll_partial",
    "omp.cancel",
    "omp.cancellation_point",
    "omp.scan",
    "omp.ordered",
    "omp.iterator",
    "omp.interop.init",
    "omp.interop.use",
    "omp.interop.destroy",
    "omp.parallel",
    "omp.wsloop",
    "omp.single",
    "omp.master",
    "omp.masked",
    "omp.critical",
    "omp.teams",
    "omp.simd",
    "omp.ordered.region",
    "omp.taskgroup",
    "omp.sections",
    "omp.section",
    "omp.distribute",
    "omp.workshare",
    "omp.workshare.loop_wrapper",
    "omp.workdistribute",
    "omp.task",
    "omp.taskloop.context",
    "omp.taskloop.wrapper",
    "omp.scope",
    "omp.loop",
    "omp.target",
    "omp.target_data",
    "omp.atomic.capture",
    "omp.canonical_loop",
    "omp.barrier",
    "omp.taskwait",
    "omp.flush",
    "omp.taskyield",
    "omp.loop_nest",
    "omp.yield",
    "omp.terminator",
    "omp.target_enter_data",
    "omp.target_exit_data",
    "omp.target_update",
    "omp.map.info",
    "omp.map.bounds",
    "omp.threadprivate",
    "omp.declare_reduction",
    "omp.private",
    "omp.critical.declare",
    "omp.declare_mapper",
    "omp.atomic.read",
    "omp.atomic.write",
    "omp.atomic.update",
];
const ACC_LOWERED: &[&str] = &[
    "acc.get_extent",
    "acc.get_lowerbound",
    "acc.get_upperbound",
    "acc.get_stride",
    "acc.compute_region",
    "acc.par_width",
    "acc.gpu_shared_memory",
    "acc.reduction_init",
    "acc.reduction_combine_region",
    "acc.reduction_accumulate",
    "acc.reduction_accumulate_array",
    "acc.reduction_combine",
    "acc.privatize",
    "acc.private_local",
    "acc.unwrap_private",
    "acc.on_device",
    "acc.parallel",
    "acc.kernels",
    "acc.serial",
    "acc.data",
    "acc.host_data",
    "acc.kernel_environment",
    "acc.predicate_region",
    "acc.yield",
    "acc.terminator",
    "acc.loop",
    "acc.enter_data",
    "acc.exit_data",
    "acc.update",
    "acc.wait",
    "acc.init",
    "acc.shutdown",
    "acc.set",
    "acc.declare_enter",
    "acc.declare_exit",
    "acc.declare",
    "acc.copyin",
    "acc.create",
    "acc.present",
    "acc.nocreate",
    "acc.attach",
    "acc.deviceptr",
    "acc.getdeviceptr",
    "acc.firstprivate",
    "acc.firstprivate_map",
    "acc.private",
    "acc.cache",
    "acc.declare_device_resident",
    "acc.declare_link",
    "acc.use_device",
    "acc.update_device",
    "acc.reduction",
    "acc.copyout",
    "acc.delete",
    "acc.detach",
    "acc.update_host",
    "acc.bounds",
    "acc.private.recipe",
    "acc.firstprivate.recipe",
    "acc.reduction.recipe",
    "acc.routine",
    "acc.global_ctor",
    "acc.global_dtor",
    "acc.atomic.read",
    "acc.atomic.write",
    "acc.atomic.update",
    "acc.atomic.capture",
];

fn terminator_of(name: &str) -> &'static str {
    if name.starts_with("acc.") { "acc.terminator" } else { "omp.terminator" }
}

// MARK: Syntax

/// One clause, `name(…)`, as a `Field` node. With `capture` every variable (`%x`) in it is a `ValueUse` of the op; in the clauses of `ARGUMENT_CLAUSES` the items
/// `%x -> %arg : type` are `ParamItem`s, a use, the argument it becomes in the body, and the type.
pub(super) fn clause(p: &mut Parser, capture: bool) {
    let field = p.start();
    let arguments = ARGUMENT_CLAUSES.contains(&&*p.cur_text());
    p.bump_any();
    p.bump_any();
    let mut depth = 1;
    while depth > 0 && !p.at_eof() {
        if p.at(LParen) {
            depth += 1;
            p.bump_any();
        } else if p.at(RParen) {
            depth -= 1;
            p.bump_any();
        } else if p.at(At) {
            // the privatizer, reducer or recipe the item names: `private(@p %x -> %a : T)`, `recipe(@r)`
            p.symbol_ref();
        } else if p.at(Percentage) && p.nth_at(2, Arrow) && arguments {
            let item = p.start();
            p.value_use();
            p.bump_any();
            p.value_def();
            if p.eat(Colon) {
                p.ty();
            }
            item.complete(p, NodeKind::ParamItem);
        } else if p.at(Percentage) && capture {
            p.value_use();
        } else {
            p.bump_any();
        }
    }
    field.complete(p, NodeKind::Field);
}

/// The clauses before the body, up to `stop` (a `{`, the end of the line is not known so a clause list ends at the first word that is not a clause).
fn clauses_until_body(p: &mut Parser) {
    while !p.at(LBrace) && !p.at_eof() {
        if p.at(Identifier) && p.nth_at(1, LParen) {
            let capture = CAPTURED_CLAUSES.contains(&&*p.cur_text());
            clause(p, capture);
        } else {
            p.bump_any();
        }
    }
}

/// The clauses of an op with no body: words that are clauses, and the ones that stand alone.
pub(super) fn clause_list(p: &mut Parser) {
    loop {
        if p.at(LParen) {
            // `acc.wait(%a : i32)`
            let field = p.start();
            p.bump_any();
            let mut depth = 1;
            while depth > 0 && !p.at_eof() {
                if p.at(LParen) {
                    depth += 1;
                    p.bump_any();
                } else if p.at(RParen) {
                    depth -= 1;
                    p.bump_any();
                } else if p.at(Percentage) {
                    p.value_use();
                } else {
                    p.bump_any();
                }
            }
            field.complete(p, NodeKind::Field);
        } else if p.at(Identifier) && p.nth_at(1, LParen) {
            clause(p, true);
        } else if p.at(Identifier) && BARE.contains(&&*p.cur_text()) && !p.nth_at(1, Eq) {
            if p.cur_text() == "attributes" {
                break;
            }
            p.bump_any();
        } else if p.at(Identifier) && p.cur_text() == "to" && p.nth_at(1, Identifier) && p.nth_at(2, LParen) {
            p.bump_any();
        } else {
            break;
        }
    }
    p.opt_result_types();
    p.opt_attributes();
    p.opt_attr_dict();
}

fn parse(p: &mut Parser, name: &str) -> CstParserResult {
    if let Some(done) = sequential_more::parse(p, name).or_else(|| acc_more::parse(p, name)) {
        return done;
    }
    if OMP_REGIONS.contains(&name) || ACC_REGIONS.contains(&name) {
        clauses_until_body(p);
        p.region();
        p.opt_attributes();
        p.opt_attr_dict();
        return CstParserResult::Success;
    }
    if NOTHING.contains(&name) {
        // `omp.flush(%x : i32)`: a parenthesis is skipped
        if p.at(LParen) {
            let mut depth = 0;
            loop {
                if p.at(LParen) {
                    depth += 1;
                } else if p.at(RParen) {
                    depth -= 1;
                }
                p.bump_any();
                if depth == 0 || p.at_eof() {
                    break;
                }
            }
        }
        return CstParserResult::Success;
    }
    if CLAUSE_ONLY.contains(&name) || IS_VARIABLE.contains(&name) || NO_RESULT.contains(&name) || BOUNDS.contains(&name) {
        if name == "omp.threadprivate" {
            p.value_use();
            if p.eat(Colon) {
                p.ty();
            }
            p.opt_result_types();
            return CstParserResult::Success;
        }
        clause_list(p);
        return CstParserResult::Success;
    }
    if DECLARATIONS.contains(&name) {
        p.opt_attr_dict();
        if p.at(At) {
            p.symbol_ref();
        }
        p.opt_attr_dict();
        // `: type`, then `init { … } combiner { … } alloc { … }`: a word and a region
        if p.at(Colon) {
            p.colon_type();
        }
        while !p.at_eof() {
            if p.at(Identifier) && p.nth_at(1, LBrace) {
                // the word names the region (`init`, `copy`, `combiner`, …): a `Field` of the word and the region
                let field = p.start();
                p.bump_any();
                p.region();
                field.complete(p, NodeKind::Field);
            } else if p.at(Identifier) && p.cur_text() == "reduction_operator" && p.nth_at(1, LAngle) {
                // `reduction_operator<add>`
                let field = p.start();
                p.bump_any();
                p.bump_any();
                while !p.at(RAngle) && !p.at_eof() {
                    p.bump_any();
                }
                p.eat(RAngle);
                field.complete(p, NodeKind::Field);
            } else if p.at(Identifier) && p.nth_at(1, LParen) {
                clause(p, true);
            } else if p.at(LBrace) {
                let field = p.start();
                p.region();
                field.complete(p, NodeKind::Field);
            } else {
                break;
            }
        }
        p.opt_attr_dict();
        return CstParserResult::Success;
    }
    if ATOMICS.contains(&name) {
        match name {
            "omp.atomic.capture" | "acc.atomic.capture" => {
                clauses_until_body(p);
                p.region();
            }
            "omp.atomic.read" | "acc.atomic.read" | "omp.atomic.write" | "acc.atomic.write" => {
                // `omp.atomic.read %v = %x [hint(…)] : types`
                p.value_use();
                p.expect(Eq);
                p.value_use();
                while p.at(Identifier) && p.nth_at(1, LParen) {
                    clause(p, false);
                }
                if p.at(Colon) {
                    p.colon_types();
                }
                p.opt_attr_dict();
            }
            _ => {
                // `omp.atomic.update [hint(…)] %x : type { ^bb0(%v: T): … yield }`
                while p.at(Identifier) && p.nth_at(1, LParen) {
                    clause(p, false);
                }
                p.value_use();
                if p.at(Colon) {
                    p.colon_type();
                }
                p.region();
                p.opt_attr_dict();
            }
        }
        return CstParserResult::Success;
    }
    match name {
        "omp.terminator" | "acc.terminator" => {}
        "omp.yield" | "acc.yield" => {
            // `omp.yield(%x : T)` or `acc.yield %x : T`
            if p.at(LParen) {
                p.bump_any();
                p.operands();
                if p.at(Colon) {
                    p.colon_types();
                }
                p.expect(RParen);
            } else {
                p.operands();
                if p.at(Colon) {
                    p.colon_types();
                }
            }
        }
        // `omp.loop_nest (%i, %j) : i32 = (%lb, %lb2) to (%ub, %ub2) [inclusive] step (%s, %s2) { … }`
        "omp.loop_nest" => {
            let names = p.start();
            p.bump_any();
            p.delimited(RParen, Some(Comma), |p| {
                p.value_def();
            });
            names.complete(p, NodeKind::ParamList);
            if p.at(Colon) {
                p.colon_type();
            }
            p.expect(Eq);
            p.operands_in(LParen, RParen);
            p.expect_kw("to");
            p.operands_in(LParen, RParen);
            let inclusive = p.opt_keyword("inclusive");
            let _ = inclusive;
            p.expect_kw("step");
            p.operands_in(LParen, RParen);
            p.region();
        }
        // `acc.loop [clauses] control(%i : i32) = (%lb : i32) to (%ub : i32) step (%st : i32) { … } [attributes {…}]`
        "acc.loop" => {
            while !p.at(LBrace) && !p.at_eof() && !(p.at(Identifier) && p.cur_text() == "control" && p.nth_at(1, LParen)) && !(p.at(LParen) && p.nth_at(1, Percentage)) {
                if p.at(Identifier) && p.nth_at(1, LParen) {
                    let capture = CAPTURED_CLAUSES.contains(&&*p.cur_text());
                    clause(p, capture);
                } else {
                    p.bump_any();
                }
            }
            if (p.at(Identifier) && p.cur_text() == "control") || (p.at(LParen) && p.nth_at(1, Percentage)) {
                // (`control` is how the dialect prints it; its page writes the list without the word)
                if p.at(Identifier) {
                    p.bump_any();
                }
                let names = p.start();
                p.bump_any();
                p.delimited(RParen, Some(Comma), |p| {
                    p.value_def();
                    if p.eat(Colon) {
                        p.ty();
                    }
                });
                names.complete(p, NodeKind::ParamList);
                p.expect(Eq);
                for word in [None, Some("to"), Some("step")] {
                    if let Some(w) = word {
                        p.expect_kw(w);
                    }
                    let list = p.start();
                    if p.expect(LParen) {
                        p.delimited(RParen, Some(Comma), |p| {
                            // `(%a : i32, %b : i32)` or `(%a, %b : i32, i32)`
                            if p.at(Percentage) {
                                p.value_use();
                                if p.eat(Colon) {
                                    p.ty();
                                }
                            } else {
                                p.ty();
                            }
                        });
                    }
                    list.complete(p, NodeKind::Field);
                }
            }
            p.region();
            p.opt_attributes();
            p.opt_attr_dict();
        }
        _ => return CstParserResult::Skip,
    }
    CstParserResult::Success
}

// MARK: Conversion

fn is_type_node(kind: NodeKind) -> bool {
    matches!(kind, NodeKind::BuiltinType | NodeKind::Type | NodeKind::TypeRef | NodeKind::FuncType)
}

/// What the clauses of an op handed it: an operand for each `%x` of a clause, what `clause.items` says of each, and the arguments the body takes.
pub(super) struct Clauses {
    /// The block arguments of the body, from the items `%x -> %arg : type`.
    pub entry: Vec<(String, TypeId)>,
}

/// The key of the list that tells, of each operand the clauses gave, `clause|symbol|argument` (`private|p|1`: the clause, the privatizer or reducer or recipe it
/// names, and whether the body takes it as an argument).
pub(super) const ITEMS: &str = "clause.items";

fn is_word(text: &str) -> bool {
    text.chars().next().is_some_and(|c| c.is_alphabetic() || c == '_')
}

/// The text of the first token of a clause: its name.
fn clause_name(cx: &OpConv<'_, '_>, field: NodeId) -> String {
    cx.tokens_of(field).first().map(|&t| cx.token_text(t)).filter(|t| is_word(t)).unwrap_or_default()
}

/// Every variable of the clauses as an operand (the `%var -> %arg` items too), and `clause.items` with what each is.
pub(super) fn collect_clauses(cx: &mut OpConv<'_, '_>) -> Clauses {
    collect_clauses_with(cx, Vec::new())
}

/// [`collect_clauses`] for an op that has operands of its own before them (`tags` says what each is).
pub(super) fn collect_clauses_with(cx: &mut OpConv<'_, '_>, mut tags: Vec<String>) -> Clauses {
    let mut entry = Vec::new();
    let fields: Vec<_> = cx.nodes().into_iter().filter(|&n| cx.kind(n) == NodeKind::Field).collect();
    for f in fields {
        let name = clause_name(cx, f);
        if name.is_empty() {
            continue;
        }
        let mut sym = String::new();
        for child in cx.children(f) {
            match cx.kind(child) {
                NodeKind::SymboldRef => {
                    if let Some(n) = cx.find_in(child, NodeKind::Name) {
                        sym = cx.name_text(n);
                    }
                    if name == "recipe" {
                        let text = cx.str_attr(&sym);
                        cx.set_attr("recipe", text);
                    }
                }
                NodeKind::ParamItem => {
                    let use_node = cx.find_in(child, NodeKind::ValueUse);
                    let def = cx.find_in(child, NodeKind::ValueDef);
                    let ty = cx.children(child).into_iter().find(|&n| is_type_node(cx.kind(n))).map(|n| cx.ty(n));
                    if let (Some(u), Some(d)) = (use_node, def) {
                        cx.operand(u, ty);
                        let arg: String = cx.tokens_of(d).iter().skip(1).map(|&t| cx.token_text(t)).collect();
                        entry.push((arg, ty.unwrap_or(TypeId::POISON)));
                        tags.push(format!("{name}|{sym}|1"));
                    }
                    sym.clear();
                }
                NodeKind::ValueUse => {
                    cx.operand(child, None);
                    tags.push(format!("{name}|{sym}|0"));
                }
                _ => {}
            }
        }
    }
    set_items(cx, &tags);
    Clauses { entry }
}

pub(super) fn set_items(cx: &mut OpConv<'_, '_>, tags: &[String]) {
    if tags.is_empty() {
        return;
    }
    let list: Vec<AttrValue> = tags.iter().map(|t| AttrValue::Str(cx.string_id(t), TokenSpanIndex::INVALID)).collect();
    let attr = cx.intern_attr(AttrValue::List(list, TokenSpanIndex::INVALID));
    cx.set_attr(ITEMS, attr);
}

fn result_types(cx: &mut OpConv<'_, '_>) -> Vec<TypeId> {
    let mut results = Vec::new();
    for n in cx.nodes() {
        match cx.kind(n) {
            NodeKind::ExprList => results = cx.types(n),
            k if is_type_node(k) => results.push(cx.ty(n)),
            _ => {}
        }
    }
    results
}

fn convert(cx: &mut OpConv<'_, '_>, name: &str) -> ConvertResult {
    if let Some(dict) = cx.find(NodeKind::AttrDict) {
        cx.attrs_from(dict);
    }
    cx.add_flags(OpFlags::empty());
    if let Some(done) = sequential_more::convert(cx, name).or_else(|| acc_more::convert(cx, name)) {
        return done;
    }
    if OMP_REGIONS.contains(&name) || ACC_REGIONS.contains(&name) {
        let clauses = collect_clauses(cx);
        if let Some(region) = cx.find(NodeKind::Region) {
            let r = cx.region_with(region, RegionKind::SsaCfg, &clauses.entry);
            cx.ensure_terminator(r, terminator_of(name));
        }
        cx.results(&[]);
        return ConvertResult::Success;
    }
    if NOTHING.contains(&name) || name.ends_with("terminator") {
        cx.results(&[]);
        if name.ends_with("terminator") {
            cx.add_flags(OpFlags::TERMINATOR);
        }
        return ConvertResult::Success;
    }
    if name == "omp.threadprivate" {
        let types = result_types(cx);
        let ty = cx.colon_type();
        if let Some(u) = cx.children(cx.node()).into_iter().find(|&n| cx.kind(n) == NodeKind::ValueUse) {
            cx.operand(u, ty);
        }
        cx.results(&types);
        return ConvertResult::Success;
    }
    if CLAUSE_ONLY.contains(&name) || IS_VARIABLE.contains(&name) || NO_RESULT.contains(&name) || BOUNDS.contains(&name) {
        collect_clauses(cx);
        let types = result_types(cx);
        cx.results(&types);
        return ConvertResult::Success;
    }
    if DECLARATIONS.contains(&name) {
        if let Some(sym) = cx.find(NodeKind::SymboldRef) {
            if let Some(n) = cx.find_in(sym, NodeKind::Name) {
                let text = cx.name_text(n);
                let at = cx.at_node(n);
                cx.set_sym_name_at(&text, at);
                let s = cx.str_attr(&text);
                cx.set_attr("sym_name", s);
            }
        }
        // the type the declaration is of, and the name of each of its regions (`init`, `copy`, `combiner`, …) in the order they were made
        if let Some(ty) = cx.colon_type() {
            let t = cx.type_attr(ty);
            cx.set_attr("decl_type", t);
        }
        let mut names: Vec<AttrValue> = Vec::new();
        let fields: Vec<_> = cx.nodes().into_iter().filter(|&n| cx.kind(n) == NodeKind::Field).collect();
        for f in fields {
            let word = clause_name(cx, f);
            if word == "reduction_operator" {
                let text: String = cx.tokens_of(f).iter().skip(2).map(|&t| cx.token_text(t)).filter(|t| t != ">").collect();
                let a = cx.str_attr(&text);
                cx.set_attr("reduction_operator", a);
            } else if let Some(r) = cx.find_in(f, NodeKind::Region) {
                cx.region(r);
                names.push(AttrValue::Str(cx.string_id(&word), TokenSpanIndex::INVALID));
            }
        }
        if !names.is_empty() {
            let a = cx.intern_attr(AttrValue::List(names, TokenSpanIndex::INVALID));
            cx.set_attr("regions", a);
        }
        cx.results(&[]);
        cx.add_flags(OpFlags::SYMBOL);
        return ConvertResult::Success;
    }
    if ATOMICS.contains(&name) {
        match name {
            "omp.atomic.capture" | "acc.atomic.capture" => {
                if let Some(region) = cx.find(NodeKind::Region) {
                    let r = cx.region(region);
                    cx.ensure_terminator(r, terminator_of(name));
                }
            }
            "omp.atomic.read" | "acc.atomic.read" | "omp.atomic.write" | "acc.atomic.write" => {
                let types = cx.colon_types();
                let uses: Vec<_> = cx.children(cx.node()).into_iter().filter(|&n| cx.kind(n) == NodeKind::ValueUse).collect();
                // `%v = %x : ptr, ptr, T` reads `%x` into `%v`; `%x = %e : ptr, T` stores `%e` into `%x`
                let write = name.ends_with("write");
                for (i, u) in uses.into_iter().enumerate() {
                    let ty = if write { if i == 0 { types.first() } else { types.get(1) } } else { types.get(i) };
                    cx.operand(u, ty.copied());
                }
                if let Some(&elem) = types.last() {
                    let t = cx.type_attr(elem);
                    cx.set_attr("elem_type", t);
                }
            }
            _ => {
                let ty = cx.colon_type();
                if let Some(u) = cx.children(cx.node()).into_iter().find(|&n| cx.kind(n) == NodeKind::ValueUse) {
                    cx.operand(u, ty);
                }
                // the body's argument is the element
                let elem = ty.and_then(|t| cx.type_of(t)).and_then(|t| match t {
                    Type::Memref { elem, .. } => Some(elem),
                    _ => None,
                });
                let mut entry: Vec<(String, TypeId)> = Vec::new();
                if let Some(region) = cx.find(NodeKind::Region) {
                    // the block names its argument: `^bb0(%v: T)`, so the region takes it as written
                    let _ = (&mut entry, elem);
                    let r = cx.region(region);
                    cx.ensure_terminator(r, terminator_of(name));
                }
            }
        }
        cx.results(&[]);
        return ConvertResult::Success;
    }
    match name {
        "omp.yield" | "acc.yield" => {
            let mut types: Vec<TypeId> = Vec::new();
            let mut list = None;
            for n in cx.nodes() {
                match cx.kind(n) {
                    NodeKind::OperandList => list = Some(n),
                    NodeKind::ExprList => types = cx.types(n),
                    _ => {}
                }
            }
            if types.is_empty() {
                types = cx.colon_types();
            }
            if let Some(list) = list {
                let uses: Vec<_> = cx.children(list).into_iter().filter(|&n| cx.kind(n) == NodeKind::ValueUse).collect();
                for (i, u) in uses.into_iter().enumerate() {
                    cx.operand(u, types.get(i).copied());
                }
            }
            cx.results(&[]);
            cx.add_flags(OpFlags::TERMINATOR);
        }
        "omp.loop_nest" => {
            let ty = cx.colon_type();
            let names: Vec<String> = cx
                .find(NodeKind::ParamList)
                .map(|l| cx.children(l).into_iter().filter(|&n| cx.kind(n) == NodeKind::ValueDef).map(|d| cx.tokens_of(d).iter().skip(1).map(|&t| cx.token_text(t)).collect()).collect())
                .unwrap_or_default();
            // the three lists of bounds, in order
            let lists = cx.find_all(NodeKind::OperandList);
            for list in lists {
                cx.operands(list, ty);
            }
            if let (Some(ty), Some(region)) = (ty, cx.find(NodeKind::Region)) {
                let entry: Vec<(String, TypeId)> = names.into_iter().map(|n| (n, ty)).collect();
                let r = cx.region_with(region, RegionKind::SsaCfg, &entry);
                cx.ensure_terminator(r, "omp.yield");
            }
            cx.results(&[]);
        }
        "acc.loop" => {
            collect_clauses(cx);
            let entry_names: Vec<String> = cx
                .find(NodeKind::ParamList)
                .map(|l| cx.children(l).into_iter().filter(|&n| cx.kind(n) == NodeKind::ValueDef).map(|d| cx.tokens_of(d).iter().skip(1).map(|&t| cx.token_text(t)).collect()).collect())
                .unwrap_or_default();
            // the types of the induction variables are the types written after them
            let mut entry: Vec<(String, TypeId)> = Vec::new();
            if let Some(l) = cx.find(NodeKind::ParamList) {
                let kids = cx.children(l);
                let mut it = entry_names.iter();
                for n in kids {
                    if is_type_node(cx.kind(n)) {
                        if let Some(name) = it.next() {
                            entry.push((name.clone(), cx.ty(n)));
                        }
                    }
                }
            }
            let bound_lists: Vec<_> = cx.nodes().into_iter().filter(|&n| cx.kind(n) == NodeKind::Field && cx.children(n).iter().any(|&c| cx.kind(c) == NodeKind::ValueUse)).collect();
            // the clauses (`private(…)`) are Fields too, and hold no `ValueUse`s of this kind: the three lists of bounds are the last three
            let skip = bound_lists.len().saturating_sub(3);
            let lists: Vec<_> = if entry_names.is_empty() { Vec::new() } else { bound_lists.into_iter().skip(skip).collect() };
            for l in lists {
                let uses: Vec<_> = cx.children(l).into_iter().filter(|&n| cx.kind(n) == NodeKind::ValueUse).collect();
                for (i, u) in uses.into_iter().enumerate() {
                    cx.operand(u, entry.get(i).map(|e| e.1));
                }
            }
            if let Some(region) = cx.find(NodeKind::Region) {
                let r = cx.region_with(region, RegionKind::SsaCfg, &entry);
                cx.ensure_terminator(r, "acc.yield");
            }
            cx.results(&[]);
        }
        _ => return ConvertResult::Skip,
    }
    ConvertResult::Success
}

// MARK: Lowering

fn patterns(set: &mut PatternSet) {
    sequential_more::patterns(set);
    acc_more::patterns(set);
    for name in OMP_REGIONS.iter().chain(ACC_REGIONS) {
        set.on(name).named("sequential-region").run(|rw, op| inline_region(rw, op));
    }
    for name in NOTHING {
        set.on(name).named("sequential-nothing").run(|rw, op| rw.erase(op));
    }
    for name in CLAUSE_ONLY {
        set.on(name).named("sequential-nothing").run(|rw, op| {
            // a token the op made is read by the op that ends it: that goes first
            for result in rw.results(op) {
                for user in rw.user_ops(result) {
                    if CLAUSE_ONLY.contains(&rw.m().name(user)) {
                        rw.erase(user)?;
                    }
                }
            }
            rw.erase(op)
        });
    }
    for name in IS_VARIABLE {
        set.on(name).named("sequential-data").run(|rw, op| {
            // a recipe is the construct's to run
            if sequential_data::awaits_construct(rw, op) {
                return None;
            }
            let first = rw.module().op(op).operands.first()?.value;
            let results = rw.results(op);
            if results.is_empty() {
                return rw.erase(op);
            }
            let values = vec![first; results.len()];
            rw.replace(op, &values)
        });
    }
    for name in NO_RESULT {
        set.on(name).named("sequential-data").run(|rw, op| rw.erase(op));
    }
    for name in BOUNDS {
        set.on(name).named("sequential-data").run(|rw, op| {
            let unused = rw.results(op).iter().all(|&r| rw.user_ops(r).is_empty());
            if unused { rw.erase(op) } else { None }
        });
    }
    for name in DECLARATIONS {
        // a privatizer, reducer or recipe goes when no construct names it any more
        set.on(name).named("sequential-declaration").run(|rw, op| if symbol_in_use(rw, op) { None } else { rw.erase(op) });
    }
    for name in ["omp.yield", "acc.yield", "omp.terminator", "acc.terminator"] {
        set.on(name).named("sequential-yield").run(|rw, op| {
            // the end of a canonical loop is the loop's to take away: the loop may still be transformed
            let owner = rw.module().region(rw.module().block(rw.module().op(op).parent).parent).parent;
            if crate::parser::ir::ids::OpId::is_valid(owner) && rw.m().name(owner) == "omp.canonical_loop" {
                return None;
            }
            let values: Vec<ValueId> = rw.module().op(op).operands.iter().map(|u| u.value).collect();
            rw.replace_with(op, OpSpec::new("scf.yield").operands(&values))
        });
    }
    set.on("omp.loop_nest").named("sequential-loop").run(|rw, op| nest_of_loops(rw, op));
    set.on("acc.loop").named("sequential-loop").run(|rw, op| {
        if rw.module().op(op).operands.len() == sequential_data::items(rw, op).len() {
            inline_region(rw, op)
        } else {
            nest_of_loops(rw, op)
        }
    });
    for name in ATOMICS {
        set.on(name).named("sequential-atomic").run(move |rw, op| atomic(rw, op, name));
    }
}

/// Some construct (an op with clauses) still names the symbol that `decl` defines.
fn symbol_in_use(rw: &Rewriter<'_, '_>, decl: OpId) -> bool {
    if !matches!(rw.m().name(decl), "omp.private" | "omp.declare_reduction" | "acc.private.recipe" | "acc.firstprivate.recipe" | "acc.reduction.recipe") {
        return false;
    }
    let name = rw.module().get_ident(rw.module().op(decl).sym_name);
    let mut blocks = vec![rw.module().module_block()];
    while let Some(b) = blocks.pop() {
        for o in rw.module().block_ops(b) {
            if o != decl && (sequential_data::items(rw, o).iter().any(|i| i.sym == name) || sequential_data::text_attr(rw, o, "recipe").as_deref() == Some(name)) {
                return true;
            }
            for &r in &rw.module().op(o).regions {
                blocks.extend(rw.module().region(r).blocks.iter().copied());
            }
        }
    }
    false
}

/// The region op as an `scf.execute_region` that holds its body, the body's own terminators made `scf.yield`. What its clauses hand the body (`private`, `reduction`,
/// `map_entries`, …) is made before it and settled after it (see `sequential_data`).
fn inline_region(rw: &mut Rewriter<'_, '_>, op: OpId) -> Option<()> {
    if rw.module().op(op).regions.len() != 1 || !rw.module().op(op).results.is_empty() {
        return None;
    }
    // the construct around goes first: a cancel in this one belongs to it, and it looks for them in its own body
    let around = rw.module().region(rw.module().block(rw.module().op(op).parent).parent).parent;
    if OpId::is_valid(around) && (OMP_REGIONS.contains(&rw.m().name(around)) || ACC_REGIONS.contains(&rw.m().name(around))) {
        return None;
    }
    let region = rw.module().op(op).regions[0];
    let block = *rw.blocks_of(region).first()?;
    let params = rw.block_args(block);
    sequential_more::cancel_in_construct(rw, op)?;
    let sharing = sequential_data::begin(rw, op, &params)?;
    let made = rw.create_before(op, OpSpec::new("scf.execute_region"));
    let (_, inner) = rw.create_region(made, &[]);
    let end = rw.create_at_end(inner, OpSpec::new("scf.yield"));
    let ops: Vec<OpId> = rw.module().block_ops(block).collect();
    for o in ops {
        let name = rw.module().get_string(rw.module().op(o).name);
        if matches!(name, "omp.terminator" | "acc.terminator" | "omp.yield" | "acc.yield") && rw.module().op(o).operands.is_empty() {
            continue;
        }
        rw.move_before(o, end)?;
    }
    sequential_data::finish(rw, op, sharing)?;
    rw.erase(op)
}

/// `omp.loop_nest` and `acc.loop` with `control`: the bounds are the lower bounds, the upper bounds and the steps, of as many dimensions as the body has arguments;
/// each dimension is an `scf.for` inside the one before.
fn nest_of_loops(rw: &mut Rewriter<'_, '_>, op: OpId) -> Option<()> {
    // the construct around goes first (it takes the clauses and the cancels of its body)
    let around = rw.module().region(rw.module().block(rw.module().op(op).parent).parent).parent;
    if OpId::is_valid(around) && (OMP_REGIONS.contains(&rw.m().name(around)) || ACC_REGIONS.contains(&rw.m().name(around))) {
        return None;
    }
    // the clauses of an `acc.loop` come first: what they hand the body is made before the loop, and settled after it
    let given = sequential_data::items(rw, op).len();
    let all: Vec<ValueId> = rw.module().op(op).operands.iter().map(|u| u.value).collect();
    let operands: Vec<ValueId> = all.get(given..)?.to_vec();
    if operands.is_empty() || operands.len() % 3 != 0 || rw.module().op(op).regions.len() != 1 {
        return None;
    }
    sequential_more::cancel_in_loop(rw, op)?;
    let sharing = sequential_data::begin(rw, op, &[])?;
    let n = operands.len() / 3;
    let region = rw.module().op(op).regions[0];
    let body = *rw.blocks_of(region).first()?;
    let args = rw.block_args(body);
    if args.len() != n {
        return None;
    }
    let inclusive = rw.m().attr(op, "loop_inclusive").is_some() || matches!(rw.m().attr(op, "inclusiveUpperbound"), Some(AttrValue::DenseArray { values, .. }) if values.iter().any(|v| matches!(v, AttrValue::Bool(true, _) | AttrValue::Int(..))));
    // the bounds of each dimension, the upper one made exclusive
    let mut dims: Vec<(ValueId, ValueId, ValueId)> = Vec::new();
    for d in 0..n {
        let (lb, mut ub, step) = (operands[d], operands[n + d], operands[2 * n + d]);
        let ty = rw.module().value(ub).ty;
        if inclusive {
            let id = rw.module().intern_int(1);
            let inner = rw.ctx().intern_attr(AttrValue::Int(id, TokenSpanIndex::INVALID));
            let typed = rw.ctx().intern_attr(AttrValue::Typed { value: inner, ty, span: TokenSpanIndex::INVALID });
            let one = rw.constant(op, typed, ty);
            let sum = rw.create_before(op, OpSpec::new("arith.addi").operands(&[ub, one]).result(ty));
            ub = rw.results(sum)[0];
        }
        dims.push((lb, ub, step));
    }
    // `tile(…)`: the first size is the innermost loop's, a size below 1 is the whole range
    let tiles = sequential_data::operands_of_clause(rw, op, "tile");
    let mut blocks: Vec<BlockId> = Vec::new();
    let mut ivs: Vec<ValueId> = Vec::new();
    let mut tile_ivs: Vec<ValueId> = Vec::new();
    let mut tile_steps: Vec<ValueId> = Vec::new();
    let tiled = tiles.len() == n;
    if tiled {
        for (d, &(lb, ub, step)) in dims.iter().enumerate() {
            let ty = rw.module().value(lb).ty;
            let size = cast_int(rw, op, tiles[n - 1 - d], ty);
            let zero = sequential_data::int_constant(rw, op, ty, 0);
            let one = sequential_data::int_constant(rw, op, ty, 1);
            let whole = rw.create_before(op, OpSpec::new("arith.subi").operands(&[ub, lb]).result(ty));
            let whole = rw.results(whole)[0];
            let i1 = rw.ctx().intern_type(Type::Integer(1));
            let sgt = rw.module().intern_string("sgt");
            let sgt = rw.ctx().intern_attr(AttrValue::Str(sgt, TokenSpanIndex::INVALID));
            let positive = rw.create_before(op, OpSpec::new("arith.cmpi").operands(&[whole, zero]).result(i1).attr("predicate", sgt));
            let positive = rw.results(positive)[0];
            let whole = rw.create_before(op, OpSpec::new("arith.select").operands(&[positive, whole, one]).result(ty));
            let whole = rw.results(whole)[0];
            let sized = rw.create_before(op, OpSpec::new("arith.cmpi").operands(&[size, zero]).result(i1).attr("predicate", sgt));
            let sized = rw.results(sized)[0];
            let each = rw.create_before(op, OpSpec::new("arith.select").operands(&[sized, size, whole]).result(ty));
            let each = rw.results(each)[0];
            let by = rw.create_before(op, OpSpec::new("arith.muli").operands(&[each, step]).result(ty));
            tile_steps.push(rw.results(by)[0]);
        }
        for (d, &(lb, ub, _)) in dims.iter().enumerate() {
            let spec = OpSpec::new("scf.for").operands(&[lb, ub, tile_steps[d]]);
            let made = match blocks.last() {
                None => rw.create_before(op, spec),
                Some(&b) => rw.create_at_end(b, spec),
            };
            let ty = rw.module().value(lb).ty;
            let (_, block) = rw.create_region(made, &[ty]);
            tile_ivs.push(rw.block_args(block)[0]);
            blocks.push(block);
        }
    }
    let mut element_uppers: Vec<ValueId> = Vec::new();
    if tiled {
        let inside = *blocks.last()?;
        for (d, &(lb, ub, _)) in dims.iter().enumerate() {
            let ty = rw.module().value(lb).ty;
            let hi = rw.create_at_end(inside, OpSpec::new("arith.addi").operands(&[tile_ivs[d], tile_steps[d]]).result(ty));
            let hi = rw.results(hi)[0];
            let cut = rw.create_at_end(inside, OpSpec::new("arith.minsi").operands(&[hi, ub]).result(ty));
            element_uppers.push(rw.results(cut)[0]);
        }
    }
    for (d, &(lb, ub, step)) in dims.iter().enumerate() {
        let (from, to) = if tiled { (tile_ivs[d], element_uppers[d]) } else { (lb, ub) };
        let spec = OpSpec::new("scf.for").operands(&[from, to, step]);
        let made = match blocks.last() {
            None => rw.create_before(op, spec),
            Some(&b) => rw.create_at_end(b, spec),
        };
        let index_ty = rw.module().value(lb).ty;
        let (_, block) = rw.create_region(made, &[index_ty]);
        ivs.push(rw.block_args(block)[0]);
        blocks.push(block);
    }
    let inner = *blocks.last()?;
    let end = rw.create_at_end(inner, OpSpec::new("scf.yield"));
    for (a, iv) in args.iter().zip(&ivs) {
        rw.replace_all_uses(*a, *iv);
    }
    let ops: Vec<OpId> = rw.module().block_ops(body).collect();
    for o in ops {
        let name = rw.module().get_string(rw.module().op(o).name);
        if matches!(name, "omp.terminator" | "acc.terminator" | "omp.yield" | "acc.yield") {
            continue;
        }
        rw.move_before(o, end)?;
    }
    for &b in blocks.iter().rev().skip(1) {
        rw.create_at_end(b, OpSpec::new("scf.yield"));
    }
    sequential_data::finish(rw, op, sharing)?;
    rw.erase(op)
}

/// `v` as an integer of type `to` (through `index` when the types differ).
fn cast_int(rw: &mut Rewriter<'_, '_>, anchor: OpId, v: ValueId, to: TypeId) -> ValueId {
    let from = rw.module().value(v).ty;
    if from == to {
        return v;
    }
    let index = rw.ctx().intern_type(Type::Index);
    let mut v = v;
    if from != index {
        let made = rw.create_before(anchor, OpSpec::new("arith.index_cast").operand(v).result(index));
        v = rw.results(made)[0];
    }
    if to != index {
        let made = rw.create_before(anchor, OpSpec::new("arith.index_cast").operand(v).result(to));
        v = rw.results(made)[0];
    }
    v
}

/// The element a pointer-like value points to: a `memref` holds its element type, a pointer is told by the op (`elem_type`).
fn element(rw: &Rewriter<'_, '_>, op: OpId, ptr: ValueId) -> Option<TypeId> {
    match rw.ctx().get_type(rw.module().value(ptr).ty.base())? {
        Type::Memref { elem, .. } => Some(*elem),
        _ => match rw.m().attr(op, "elem_type")? {
            AttrValue::Type(t, _) => Some(*t),
            _ => None,
        },
    }
}

/// A load of `ptr` before `anchor`: `memref.load` for a `memref` (of rank 0), `llvm.load` for a pointer.
fn load_from(rw: &mut Rewriter<'_, '_>, anchor: OpId, ptr: ValueId, elem: TypeId) -> ValueId {
    let is_memref = matches!(rw.ctx().get_type(rw.module().value(ptr).ty.base()), Some(Type::Memref { .. }));
    let name = if is_memref { "memref.load" } else { "llvm.load" };
    let made = rw.create_before(anchor, OpSpec::new(name).operand(ptr).result(elem));
    rw.results(made)[0]
}

fn store_to(rw: &mut Rewriter<'_, '_>, anchor: OpId, value: ValueId, ptr: ValueId) {
    let is_memref = matches!(rw.ctx().get_type(rw.module().value(ptr).ty.base()), Some(Type::Memref { .. }));
    let name = if is_memref { "memref.store" } else { "llvm.store" };
    rw.create_before(anchor, OpSpec::new(name).operands(&[value, ptr]));
}

fn atomic(rw: &mut Rewriter<'_, '_>, op: OpId, name: &str) -> Option<()> {
    let operands: Vec<ValueId> = rw.module().op(op).operands.iter().map(|u| u.value).collect();
    if name.ends_with(".capture") {
        // the ops of the body, in order
        let region = *rw.module().op(op).regions.first()?;
        let block = *rw.blocks_of(region).first()?;
        let ops: Vec<OpId> = rw.module().block_ops(block).collect();
        for o in ops {
            let n = rw.module().get_string(rw.module().op(o).name);
            if matches!(n, "omp.terminator" | "acc.terminator") {
                continue;
            }
            rw.move_before(o, op)?;
        }
        return rw.erase(op);
    }
    if name.ends_with(".read") {
        let [dest, source] = <[ValueId; 2]>::try_from(operands).ok()?;
        let elem = element(rw, op, source)?;
        let v = load_from(rw, op, source, elem);
        store_to(rw, op, v, dest);
        return rw.erase(op);
    }
    if name.ends_with(".write") {
        let [target, value] = <[ValueId; 2]>::try_from(operands).ok()?;
        store_to(rw, op, value, target);
        return rw.erase(op);
    }
    // update: the body takes the current value and yields the new one
    let target = *operands.first()?;
    let elem = element(rw, op, target)?;
    let current = load_from(rw, op, target, elem);
    let region = *rw.module().op(op).regions.first()?;
    let block = *rw.blocks_of(region).first()?;
    let params = rw.block_args(block);
    for p in &params {
        rw.replace_all_uses(*p, current);
    }
    let ops: Vec<OpId> = rw.module().block_ops(block).collect();
    let (&last, inner) = ops.split_last()?;
    let yielded = rw.module().op(last).operands.first()?.value;
    for &o in inner {
        rw.move_before(o, op)?;
    }
    store_to(rw, op, yielded, target);
    rw.erase(op)
}
