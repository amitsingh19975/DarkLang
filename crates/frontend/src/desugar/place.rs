//! Places and operands of the core (`place-checking.md`, section 3): which part of which value a node names, and what a
//! node does with each value it reads. Both are read from the core as it is, so every pass asks here and none has its own
//! idea of them.

use dark_lang_common::value_store::IdentifierId;
use smallvec::SmallVec;

use super::core::{Arg, Body, CoreId, CoreRange, DynSource, Kind, LocalId, Place};
use crate::session::Session;
use crate::types::header::{Header, Mode};
use crate::types::ty::Type;

/// Where a place starts.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Base {
    Local(LocalId),
    Param(u16),
}

/// One part of a value taken from it.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Step {
    Field(IdentifierId),
    Element(u32),
    /// A variant's payload value: the tag, and the other variants' payloads, stay.
    Payload(u32, u32),
}

pub(super) type Path = SmallVec<[Step; 2]>;

impl Body {
    /// The part of a local or a parameter that the node `id` names, if it names one.
    pub(super) fn place_of(&self, id: CoreId) -> Option<(Base, Path)> {
        let (base, step) = match self.node(id).kind {
            Kind::Local(l) => return Some((Base::Local(l), Path::new())),
            Kind::Param(p) => return Some((Base::Param(p), Path::new())),
            Kind::Field { base, name } => (base, Step::Field(name)),
            Kind::Element { base, index } => (base, Step::Element(index)),
            Kind::Payload { value, index, field } => (value, Step::Payload(index, field)),
            _ => return None,
        };
        let (base, mut path) = self.place_of(base)?;
        path.push(step);
        Some((base, path))
    }

    /// The path of a place that is written (an assignment's target, an `inout` argument).
    pub(super) fn path_of(&self, place: Place) -> Path {
        self.fields(place.fields).iter().map(|&f| Step::Field(f)).collect()
    }
}

/// What a node does with a value it reads.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Use {
    /// Reads it: whoever owns it still does.
    Borrow,
    /// Keeps it, or passes it on to what does.
    Take,
}

/// One operand of a node, in the order they run.
#[derive(Clone, Copy)]
pub(super) enum Operand {
    Value(CoreId, Use),
    /// What a part is read out of: it is used as the part is.
    Part(CoreId),
    /// A value that is not to be given a local of its own (a `Dyn` call's receiver, which may be what is called into).
    Receiver(CoreId),
    /// A place passed on as itself.
    Place(Place),
    /// A place passed to an `out` parameter: it holds a value after the call, whatever it held before.
    Written(Place),
    /// A view given to an `out` slice parameter, which writes its elements: an array it views needn't have a value.
    Filled(CoreId),
    /// The same, the array itself passed: viewed by the callee's lowering.
    Lent(Place),
}

/// How `f` takes its argument `i`.
fn takes(s: &Session, f: crate::ids::EntityId, i: usize) -> Use {
    match s.entities.header(f) {
        Some(Header::Function(h)) => match h.params.get(i) {
            Some(p) if p.mode_binder.is_none() && matches!(p.mode, Mode::Default | Mode::In) => Use::Borrow,
            _ => Use::Take,
        },
        _ => Use::Take,
    }
}

/// How `f`'s parameter `i` is written, when it is `out`: a slice's elements through the view it is given, any other
/// value as the place itself.
fn writes(s: &Session, f: crate::ids::EntityId, i: usize) -> Option<Out> {
    match s.entities.header(f) {
        Some(Header::Function(h)) => h.params.get(i).filter(|p| p.mode == Mode::Out).map(|p| {
            if crate::check::Checker::is_slice_ty(s, p.ty) { Out::Elements } else { Out::Value }
        }),
        _ => None,
    }
}

#[derive(Clone, Copy, PartialEq)]
enum Out {
    Value,
    Elements,
}

/// The operands of the expression `id`. A statement or a node with control flow of its own (a block, a branch, a loop, an
/// exit) has none here: each pass walks those as its question needs.
pub(super) fn operands(s: &Session, body: &Body, id: CoreId, out: &mut SmallVec<[Operand; 4]>) {
    let values = |out: &mut SmallVec<[Operand; 4]>, items: CoreRange, how: Use| {
        out.extend(body.items(items).iter().map(|&v| Operand::Value(v, how)));
    };
    let args = |out: &mut SmallVec<[Operand; 4]>, range: CoreRange, how: &dyn Fn(usize) -> Use, is_out: &dyn Fn(usize) -> Option<Out>| {
        for (i, arg) in body.args(range).iter().enumerate() {
            match *arg {
                Arg::Value(v) if is_out(i) == Some(Out::Elements) => out.push(Operand::Filled(v)),
                Arg::Value(v) => out.push(Operand::Value(v, how(i))),
                Arg::Place(p) if is_out(i) == Some(Out::Value) => out.push(Operand::Written(p)),
                Arg::Place(p) if is_out(i) == Some(Out::Elements) && !crate::check::Checker::is_slice_ty(s, p.ty) => {
                    out.push(Operand::Lent(p))
                }
                Arg::Place(p) => out.push(Operand::Place(p)),
                Arg::Type(_)
                | Arg::KnownType(_)
                | Arg::Const { .. }
                | Arg::DefaultConst(_)
                | Arg::ModeBind { .. }
                | Arg::ModeForward { .. } => {}
            }
        }
    };
    match &body.node(id).kind {
        Kind::Call { f, args: a } => args(out, *a, &|i| takes(s, *f, i), &|i| writes(s, *f, i)),
        Kind::IndirectCall { callee, args: a } => {
            let modes = match s.types.get(body.node(*callee).ty) {
                Type::Fn { modes, .. } | Type::SomeFn { modes, .. } => Some(*modes),
                _ => None,
            };
            out.push(Operand::Value(*callee, Use::Borrow));
            let list = body.args(*a);
            args(out, *a, &|i| match modes.map(|modes| modes.get(i)) {
                Some(Mode::Move) | None => Use::Take,
                Some(_) => Use::Borrow,
            }, &|i| {
                (modes?.get(i) == Mode::Out).then(|| match list.get(i) {
                    Some(Arg::Place(p)) if crate::check::Checker::is_slice_ty(s, p.ty) => Out::Elements,
                    _ => Out::Value,
                })
            });
        }
        Kind::DynCall { receiver, args: a, outs, .. } => {
            out.push(Operand::Receiver(*receiver));
            let list = body.args(*a);
            args(out, *a, &|_| Use::Take, &|i| {
                (i < 64 && outs & (1 << i) != 0).then(|| match list.get(i) {
                    Some(Arg::Place(p)) if crate::check::Checker::is_slice_ty(s, p.ty) => Out::Elements,
                    _ => Out::Value,
                })
            });
        }
        Kind::CallClosure { closure, args: a } => {
            let modes = &body.closures[*closure as usize].param_modes;
            args(out, *a, &|i| match modes.get(i) {
                Some(Mode::Default | Mode::In) => Use::Borrow,
                _ => Use::Take,
            }, &|i| (modes.get(i) == Some(&Mode::Out)).then_some(Out::Value));
        }
        Kind::MakeClosure { captures, .. } => args(out, *captures, &|_| Use::Take, &|_| None),
        // (its operands are in `items`, not `args`)
        Kind::CtBuiltin { args: items, .. } => values(out, *items, Use::Borrow),
        Kind::Struct(items) | Kind::Tuple(items) | Kind::Array(items) | Kind::Variant { payload: items, .. } => {
            values(out, *items, Use::Take)
        }
        Kind::VariadicSliceConcat { parts, .. } => values(out, *parts, Use::Borrow),
        Kind::Union { value, .. } => out.push(Operand::Value(*value, Use::Take)),
        Kind::SliceFromArray { array, .. } => out.extend(array.map(|a| Operand::Value(a, Use::Borrow))),
        Kind::Field { base, .. }
        | Kind::Element { base, .. }
        | Kind::ArrayElem { base, .. }
        | Kind::Payload { value: base, .. }
        | Kind::DynField { receiver: base, .. } => out.push(Operand::Part(*base)),
        Kind::ArrayIndex { base, index } => {
            out.extend([Operand::Value(*index, Use::Borrow), Operand::Part(*base)]);
        }
        Kind::KeyPathGet { base, kp } => out.extend([Operand::Value(*kp, Use::Borrow), Operand::Part(*base)]),
        Kind::Deref(v)
        | Kind::AddrOf(v)
        | Kind::Is { value: v, .. }
        | Kind::Not(v)
        | Kind::IntAssume(v)
        | Kind::IntBase(v)
        | Kind::IntHolds { val: v, .. }
        | Kind::VTableMeta { vtable: v, .. }
        | Kind::DynUpcast { source: v, .. } => out.push(Operand::Value(*v, Use::Borrow)),
        Kind::TypeCmp { lhs: a, rhs: b, .. } | Kind::Compare { a, b, .. } | Kind::GenOp { lhs: a, rhs: b, .. } => {
            out.extend([Operand::Value(*a, Use::Borrow), Operand::Value(*b, Use::Borrow)]);
        }
        Kind::TypeInfoField { ty_expr, .. } => out.extend(ty_expr.map(|e| Operand::Value(e, Use::Borrow))),
        Kind::MakeDyn { source, owned, .. } => out.push(match *source {
            DynSource::Place(p) => Operand::Place(p),
            DynSource::Value(v) => Operand::Value(v, if *owned { Use::Take } else { Use::Borrow }),
        }),
        Kind::Ir { values, .. } => out.extend(values.iter().map(|&(_, v)| Operand::Value(v, Use::Take))),
        // no operands (an outlined loop's are all compile-time or places)
        Kind::Unit
        | Kind::Int(_)
        | Kind::BigInt(_)
        | Kind::Real(_)
        | Kind::Bool(_)
        | Kind::Const(_)
        | Kind::Fold { .. }
        | Kind::TraitHolds { .. }
        | Kind::CtQuote(_)
        | Kind::CtTokens(_)
        | Kind::CtInterp(_)
        | Kind::Bytes(_)
        | Kind::Local(_)
        | Kind::Param(_)
        | Kind::Global(_)
        | Kind::KeyPathOffset(_)
        | Kind::KeyPathInfo(_)
        | Kind::OutlinedLoop(_)
        | Kind::WitnessVTable { .. }
        | Kind::WitnessMethod { .. }
        | Kind::WitnessFieldOffset { .. }
        | Kind::WitnessLayout { .. }
        | Kind::MemberDropThunk { .. }
        | Kind::DropFn { .. }
        | Kind::TypeInfo { .. } => {}
        // statements and control flow
        Kind::Block { .. }
        | Kind::Scope { .. }
        | Kind::Let { .. }
        | Kind::Assign { .. }
        | Kind::KeyPathSet { .. }
        | Kind::If { .. }
        | Kind::While { .. }
        | Kind::Counted { .. }
        | Kind::Parallel(_)
        | Kind::Break { .. }
        | Kind::Continue(_)
        | Kind::Return(_)
        | Kind::Yield(_)
        | Kind::Lifting { .. }
        | Kind::Assert { .. }
        | Kind::Panic { .. }
        | Kind::Drop { .. }
        | Kind::IfAlive { .. }
        | Kind::MarkMoved(_) | Kind::Undefined(_)
        | Kind::Unreachable => {}
    }
}
