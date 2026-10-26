//! A reference interpreter for the IR.
//!
//! It runs a converted [`Module`] directly: no lowering, no optimisation, no speed goals. Its job
//! is to give every op an executable meaning, so that passes, the verifier and later a VM or JIT
//! have an oracle to be tested against.
//!
//! ```text
//! let out = convert(...);                       // a Module with `func.func @fact(...)`
//! let mut it = Interpreter::new(&out.module, &ctx);
//! let r = it.run("fact", &[Value::int(32, 5)])?;   // [120 : i32]
//! ```
//!
//! Semantics worth knowing:
//! - integers wrap at their width; division by zero, `MIN / -1`, and shifts by the width or more
//!   [`Trap`] rather than yield a value;
//! - float to integer casts saturate;
//! - `tensor` and `vector` values are copied when changed; `memref`s share their buffer, are
//!   bounds checked, and trap after `memref.dealloc`;
//! - a generic function runs on its arguments' own types: no instantiation is needed;
//! - execution has a fuel limit (see [`Interpreter::with_fuel`]) and a call depth limit
//!   ([`Interpreter::with_max_depth`], 200 by default).

use std::collections::HashMap;

use dark_lang_common::lexer::token_buffer::TokenIndex;

use crate::parser::ir::{
    attr::AttrValue,
    context::Context,
    ids::{BlockId, OpId, RegionId, ValueId},
    module::Module,
    op::Op,
    symbols::SymbolUse,
};

mod arith;
mod memory;
mod ops;
mod value;

pub use value::{Aggregate, Buffer, MemrefValue, Value};

/// Why execution stopped without a result.
#[derive(Debug, Clone, PartialEq)]
pub enum Trap {
    DivideByZero,
    /// An operation whose result has no defined value (`MIN / -1`, an oversized shift).
    Overflow(&'static str),
    OutOfBounds { index: usize, size: usize },
    UseAfterFree,
    FuelExhausted,
    StackOverflow,
    /// No function of that name.
    UnknownFunction(String),
    /// The arguments do not fit the function.
    BadArgs(String),
    /// An op or type the interpreter does not run.
    Unsupported(String),
    /// A value of an unexpected kind: the module is not well formed.
    Type(String),
}

impl std::fmt::Display for Trap {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Trap::DivideByZero => write!(f, "division by zero"),
            Trap::Overflow(what) => write!(f, "overflow: {what}"),
            Trap::OutOfBounds { index, size } => write!(f, "index {index} is out of bounds for size {size}"),
            Trap::UseAfterFree => write!(f, "use of a freed buffer"),
            Trap::FuelExhausted => write!(f, "ran out of fuel"),
            Trap::StackOverflow => write!(f, "call depth limit exceeded"),
            Trap::UnknownFunction(name) => write!(f, "no function named {name}"),
            Trap::BadArgs(why) => write!(f, "bad arguments: {why}"),
            Trap::Unsupported(what) => write!(f, "{what} is not supported by the interpreter"),
            Trap::Type(why) => write!(f, "ill-typed: {why}"),
        }
    }
}

impl std::error::Error for Trap {}

pub type Result<T> = std::result::Result<T, Trap>;

/// How a block or region finished.
#[derive(Debug)]
pub(crate) enum Exit {
    Return(Vec<Value>),
    Yield(Vec<Value>),
    Condition(bool, Vec<Value>),
    /// Ran off the end of the last block.
    Fallthrough,
}

/// What executing one op did to control flow.
pub(crate) enum Flow {
    Next,
    Branch(BlockId, Vec<Value>),
    Exit(Exit),
}

#[derive(Default)]
pub(crate) struct Frame {
    values: HashMap<ValueId, Value>,
}

pub struct Interpreter<'m> {
    pub(crate) module: &'m Module,
    pub(crate) ctx: &'m Context,
    fuel: u64,
    depth: usize,
    max_depth: usize,
    callees: HashMap<OpId, OpId>,
}

impl<'m> Interpreter<'m> {
    pub fn new(module: &'m Module, ctx: &'m Context) -> Self {
        Self {
            module,
            ctx,
            fuel: 50_000_000,
            depth: 0,
            max_depth: 200,
            callees: HashMap::new(),
        }
    }

    /// Stops with [`Trap::FuelExhausted`] after `ops` executed ops.
    pub fn with_fuel(mut self, ops: u64) -> Self {
        self.fuel = ops;
        self
    }

    /// Calls nest on the host's stack, a few hundred bytes to a few kilobytes each (more in a
    /// debug build). The default keeps a 2 MiB thread safe; raise it only when running on a thread
    /// spawned with a big stack, as the CLI does.
    pub fn with_max_depth(mut self, depth: usize) -> Self {
        self.max_depth = depth;
        self
    }

    /// The function `name` defined in the module.
    pub fn function(&self, name: &str) -> Option<OpId> {
        let id = self.module.intern_ident(name);
        self.module.symbols.lookup(self.module.root, id)
    }

    /// Runs the function `name` on `args`.
    pub fn run(&mut self, name: &str, args: &[Value]) -> Result<Vec<Value>> {
        let func = self
            .function(name)
            .ok_or_else(|| Trap::UnknownFunction(name.to_owned()))?;
        self.call(func, args.to_vec())
    }

    pub fn call(&mut self, func: OpId, args: Vec<Value>) -> Result<Vec<Value>> {
        let module = self.module;
        let op = module.op(func);
        let name = module.get_string(op.name);
        if name != "func.func" {
            return Err(Trap::BadArgs(format!("{name} is not a function")));
        }
        let Some(&region) = op.regions.first() else {
            return Err(Trap::Unsupported("calling a declaration".into()));
        };
        if self.depth >= self.max_depth {
            return Err(Trap::StackOverflow);
        }
        self.depth += 1;
        let mut frame = Frame::default();
        let result = self.run_region(region, args, &mut frame);
        self.depth -= 1;
        match result? {
            Exit::Return(values) => Ok(values),
            // a function with no explicit return
            Exit::Fallthrough => Ok(Vec::new()),
            other => Err(Trap::Type(format!("a function ended with {other:?}"))),
        }
    }

    /// Parses command line style arguments for `func` by its parameter types: `42` for an
    /// integer or `index`, `1.5` for a float, `true`/`false` for an `i1`.
    pub fn parse_args(&self, func: OpId, args: &[String]) -> Result<Vec<Value>> {
        use crate::parser::ir::types::{FloatKind, Type};
        let op = self.module.op(func);
        let sig = match self.attr(op, "function_type") {
            Some(AttrValue::Type(ty, _)) => match self.ctx.get_type(ty.base()) {
                Some(Type::Func(sig)) => sig.clone(),
                _ => return Err(Trap::BadArgs("not a function".into())),
            },
            _ => return Err(Trap::BadArgs("not a function".into())),
        };
        if args.len() != sig.inputs.len() {
            return Err(Trap::BadArgs(format!(
                "the function takes {} argument(s), got {}",
                sig.inputs.len(),
                args.len()
            )));
        }
        sig.inputs
            .iter()
            .zip(args)
            .map(|(ty, text)| {
                let bad = || Trap::BadArgs(format!("`{text}` is not a valid argument"));
                match self.ctx.get_type(ty.base()) {
                    Some(Type::Integer(1)) => match text.as_str() {
                        "true" | "1" => Ok(Value::boolean(true)),
                        "false" | "0" => Ok(Value::boolean(false)),
                        _ => Err(bad()),
                    },
                    Some(Type::Integer(bits)) if *bits <= value::MAX_BITS => {
                        text.parse::<i128>().map(|v| Value::int(*bits, v)).map_err(|_| bad())
                    }
                    Some(Type::Index) => text.parse::<i64>().map(Value::index).map_err(|_| bad()),
                    Some(Type::Float(FloatKind::F32)) => text.parse().map(Value::F32).map_err(|_| bad()),
                    Some(Type::Float(FloatKind::F64)) => text.parse().map(Value::F64).map_err(|_| bad()),
                    _ => Err(Trap::Unsupported("an argument of this type".into())),
                }
            })
            .collect()
    }

    // MARK: Regions and blocks

    /// Runs `region` from its entry block with `args`, following branches until something exits.
    pub(crate) fn run_region(&mut self, region: RegionId, args: Vec<Value>, frame: &mut Frame) -> Result<Exit> {
        let module = self.module;
        let Some(&entry) = module.region(region).blocks.first() else {
            return Ok(Exit::Fallthrough);
        };
        let mut block = entry;
        let mut args = args;
        'blocks: loop {
            let params = &module.block(block).args;
            if params.len() != args.len() {
                return Err(Trap::BadArgs(format!(
                    "a block takes {} argument(s), got {}",
                    params.len(),
                    args.len()
                )));
            }
            for (param, value) in params.iter().zip(std::mem::take(&mut args)) {
                frame.values.insert(*param, value);
            }
            for op in module.block_ops(block) {
                match self.exec(op, frame)? {
                    Flow::Next => {}
                    Flow::Branch(next, values) => {
                        block = next;
                        args = values;
                        continue 'blocks;
                    }
                    Flow::Exit(exit) => return Ok(exit),
                }
            }
            return Ok(Exit::Fallthrough);
        }
    }

    // MARK: Values

    pub(crate) fn get(&self, frame: &Frame, value: ValueId) -> Result<Value> {
        frame
            .values
            .get(&value)
            .cloned()
            .ok_or_else(|| Trap::Type("use of a value that was never computed".into()))
    }

    pub(crate) fn operands(&self, frame: &Frame, op: &Op) -> Result<Vec<Value>> {
        op.operands.iter().map(|u| self.get(frame, u.value)).collect()
    }

    pub(crate) fn operand(&self, frame: &Frame, op: &Op, index: usize) -> Result<Value> {
        let used = op
            .operands
            .get(index)
            .ok_or_else(|| Trap::Type(format!("missing operand {index}")))?;
        self.get(frame, used.value)
    }

    pub(crate) fn set_results(&self, frame: &mut Frame, op: &Op, values: Vec<Value>) -> Result<()> {
        if values.len() != op.results.len() {
            return Err(Trap::Type(format!(
                "an op produced {} value(s) for {} result(s)",
                values.len(),
                op.results.len()
            )));
        }
        for ((id, _), value) in op.results.iter().zip(values) {
            frame.values.insert(*id, value);
        }
        Ok(())
    }

    /// A copy of an attribute of `op`.
    pub(crate) fn attr(&self, op: &Op, key: &str) -> Option<AttrValue> {
        let key = self.module.intern_string(key);
        match self.ctx.get_attr(op.attrs)? {
            AttrValue::Dict(items, _) => {
                let (_, v) = items.iter().find(|(k, _)| *k == key)?;
                self.ctx.get_attr(*v).cloned()
            }
            _ => None,
        }
    }

    /// The function a `func.call` names (resolved once per call op).
    pub(crate) fn callee(&mut self, id: OpId, op: &Op) -> Result<OpId> {
        if let Some(&c) = self.callees.get(&id) {
            return Ok(c);
        }
        let Some(AttrValue::SymbolRef(path, _)) = self.attr(op, "callee") else {
            return Err(Trap::Type("a call without a callee".into()));
        };
        let use_ = SymbolUse {
            block: op.parent,
            path: path.iter().copied().collect(),
            at: TokenIndex::new(0),
        };
        let callee = self
            .module
            .symbols
            .resolve(self.module, &use_)
            .map_err(|_| Trap::UnknownFunction(self.module.get_ident(path[0]).to_owned()))?;
        self.callees.insert(id, callee);
        Ok(callee)
    }

    pub(crate) fn burn(&mut self) -> Result<()> {
        if self.fuel == 0 {
            return Err(Trap::FuelExhausted);
        }
        self.fuel -= 1;
        Ok(())
    }
}
