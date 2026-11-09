//! `trace-values`: after each op that makes a scalar (an integer of up to 64 bits, an `index`, an `f32` or `f64`), a call of
//! `@__internal_dark_trace(site, bits)` that reports the value. The same instrumented IR runs in the VM and in the JIT, so the two runs write the
//! same stream of `(site, value)` pairs and the first place they differ is where one of them is wrong (see the debugger's differential run).
//!
//! ```text
//! %y = arith.addi %x, %one : i32           %y = arith.addi %x, %one : i32
//!                                    =>    %t = arith.extui %y : i32 to i64
//!                                          %s = arith.constant 17 : i64            // the site: an index into the table
//!                                          %_ = func.call @__internal_dark_trace(%s, %t) : (i64, i64) -> i64
//! ```
//!
//! The program must declare `func.func private @__internal_dark_trace(i64, i64) -> i64`. Constants, calls of the tracer and what the pass itself
//! makes are not traced. Pointers are not either (their values differ between runs for no reason).

use std::sync::{Arc, Mutex};

use dark_lang_common::index::Index;
use smallvec::smallvec;

use crate::parser::{
    ir::{
        attr::AttrValue,
        ids::{OpId, ValueId},
        loc::TokenSpanIndex,
        types::{FloatKind, Type},
    },
    rewrite::{GreedyConfig, OpSpec, PatternPass, PatternSet, Rewriter},
};

/// The name of the function the traced values go to.
pub const TRACER: &str = "__internal_dark_trace";

/// One place that is traced: what the debugger shows when two runs differ there.
#[derive(Clone, Debug)]
pub struct TraceSite {
    pub id: u64,
    pub function: String,
    /// The name of the value (`%y`), or `%_`.
    pub value: String,
    /// The type of the value as written.
    pub ty: String,
}

fn is_tracer_call(rw: &Rewriter<'_, '_>, op: OpId) -> bool {
    if rw.m().name(op) != "func.call" {
        return false;
    }
    match rw.m().attr(op, "callee") {
        Some(AttrValue::SymbolRef(path, _)) => path
            .last()
            .is_some_and(|id| rw.module().get_ident(*id) == TRACER),
        _ => false,
    }
}

/// Whether the value of `op` is already reported (or `op` is what reports it).
fn handled(rw: &Rewriter<'_, '_>, op: OpId) -> bool {
    let Some(&result) = rw.results(op).first() else {
        return true;
    };
    rw.user_ops(result).iter().any(|&u| {
        is_tracer_call(rw, u)
            || (matches!(
                rw.m().name(u),
                "arith.extui" | "arith.bitcast" | "arith.index_cast" | "arith.extf"
            ) && rw
                .results(u)
                .first()
                .is_some_and(|&r| rw.user_ops(r).iter().any(|&w| is_tracer_call(rw, w))))
    })
}

fn enclosing_function(rw: &Rewriter<'_, '_>, op: OpId) -> String {
    let m = rw.module();
    let block = m.op(op).parent;
    let function = m.region(m.block(block).parent).parent;
    if function.is_valid() && m.op(function).sym_name.is_valid() {
        m.get_ident(m.op(function).sym_name).to_owned()
    } else {
        String::new()
    }
}

pub fn trace_values(sites: Arc<Mutex<Vec<TraceSite>>>) -> PatternPass {
    let mut set = PatternSet::new();
    set.on_any().named("trace-value").run(move |rw, op| {
        let name = rw.m().name(op);
        if matches!(name, "arith.constant" | "func.func" | "builtin.module")
            || is_tracer_call(rw, op)
            || rw.module().op(op).results.is_empty()
        {
            return None;
        }
        // only inside a function
        if enclosing_function(rw, op).is_empty() {
            return None;
        }
        let value: ValueId = *rw.results(op).first()?;
        let ty = rw.module().value(value).ty;
        let i64t = rw.ctx().intern_type(Type::Integer(64));
        let kind = rw.ctx().get_type(ty.base()).cloned()?;
        if handled(rw, op) {
            return None;
        }
        // the op after this one (every block ends in a terminator, and a terminator has no result, so there is one)
        let next = rw.module().op(op).next;
        if !next.is_valid() {
            return None;
        }
        let as_i64: ValueId = match kind {
            Type::Integer(64) => value,
            Type::Integer(n) if n >= 1 => {
                let made =
                    rw.create_before(next, OpSpec::new("arith.extui").operand(value).result(i64t));
                rw.results(made)[0]
            }
            Type::Index => {
                let made = rw.create_before(
                    next,
                    OpSpec::new("arith.index_cast").operand(value).result(i64t),
                );
                rw.results(made)[0]
            }
            Type::Float(FloatKind::F64) => {
                let made = rw.create_before(
                    next,
                    OpSpec::new("arith.bitcast").operand(value).result(i64t),
                );
                rw.results(made)[0]
            }
            Type::Float(FloatKind::F32) => {
                let f64t = rw.ctx().intern_type(Type::Float(FloatKind::F64));
                let wide =
                    rw.create_before(next, OpSpec::new("arith.extf").operand(value).result(f64t));
                let wide = rw.results(wide)[0];
                let made = rw.create_before(
                    next,
                    OpSpec::new("arith.bitcast").operand(wide).result(i64t),
                );
                rw.results(made)[0]
            }
            _ => return None,
        };
        let id = {
            let mut table = sites.lock().expect("not poisoned");
            let id = table.len() as u64;
            let v = rw.module().value(value);
            let value_name = if v.name.is_valid() {
                format!("%{}", rw.module().get_ident(v.name))
            } else {
                "%_".to_owned()
            };
            let mut ty_text = String::new();
            let _ = crate::parser::ir::dumper::Writer::new(&mut ty_text).write_type(
                rw.ctx(),
                rw.module(),
                ty,
            );
            table.push(TraceSite {
                id,
                function: enclosing_function(rw, op),
                value: value_name,
                ty: ty_text,
            });
            id
        };
        let literal = rw.module().intern_int(i128::from(id));
        let inner = rw
            .ctx()
            .intern_attr(AttrValue::Int(literal, TokenSpanIndex::INVALID));
        let attr = rw.ctx().intern_attr(AttrValue::Typed {
            value: inner,
            ty: i64t,
            span: TokenSpanIndex::INVALID,
        });
        let site = rw.constant(next, attr, i64t);
        let tracer = rw.module().intern_ident(TRACER);
        let sym = rw.ctx().intern_attr(AttrValue::SymbolRef(
            smallvec![tracer],
            TokenSpanIndex::INVALID,
        ));
        rw.create_before(
            next,
            OpSpec::new("func.call")
                .operands(&[site, as_i64])
                .result(i64t)
                .attr("callee", sym),
        );
        Some(())
    });
    PatternPass::new("trace-values", set).with_config(GreedyConfig {
        reseed: false,
        erase_trivially_dead: false,
        ..GreedyConfig::default()
    })
}
