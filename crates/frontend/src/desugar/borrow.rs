//! What the value of a node may view: one walk of core, asked by the loan pass (what may be read) and by the drop pass
//! (what must be kept alive). They differ in what counts as a borrow, not in which nodes pass one on.

use smallvec::SmallVec;

use super::core::{Arg, Body, CoreId, CoreRange, DynSource, Kind, OutlinedLoop};

pub(super) trait Borrower {
    type Out;

    fn body(&self) -> &Body;

    /// Whether the value of `id` can view anything at all.
    fn carries(&self, id: CoreId) -> bool;

    /// A name, or a part of one. False: what it is read out of is to say.
    fn named(&self, id: CoreId, out: &mut Self::Out) -> bool;

    /// An operand the result views: `arr.view()`, the source of a `dyn` handle.
    fn lent(&self, arg: Arg, out: &mut Self::Out);

    /// A call of any kind: what of its arguments the result views.
    fn call(&self, id: CoreId, out: &mut Self::Out);

    /// A closure made: what it holds of what it captured.
    fn closure(&self, closure: u32, captures: CoreRange, out: &mut Self::Out);

    /// The values the `break`s of the scope `id` leave it with.
    fn exits(&self, id: super::core::LoopId) -> SmallVec<[CoreId; 4]>;

    /// `&x` in core: a raw pointer, which only the drop pass follows.
    fn address(&self, _value: CoreId, _out: &mut Self::Out) {}

    /// A loop made a function of its own.
    fn outlined(&self, _outlined: &OutlinedLoop, _out: &mut Self::Out) {}
}

/// Adds to `out` what the value of `id` may view.
pub(super) fn sources<B: Borrower>(b: &B, id: CoreId, out: &mut B::Out) {
    let body = b.body();
    match &body.node(id).kind {
        Kind::Local(_) | Kind::Param(_) => {
            if b.carries(id) {
                b.named(id, out);
            }
        }
        Kind::Field { base, .. } | Kind::Element { base, .. } | Kind::Payload { value: base, .. } => {
            if b.carries(id) && !b.named(id, out) {
                sources(b, *base, out);
            }
        }
        Kind::Union { value, .. }
        | Kind::ArrayElem { base: value, .. }
        | Kind::ArrayIndex { base: value, .. }
        | Kind::KeyPathGet { base: value, .. }
        | Kind::Deref(value)
        | Kind::DynField { receiver: value, .. } => {
            if b.carries(id) {
                sources(b, *value, out);
            }
        }
        // (a block's or a branch's value is where the views come from, whatever the node's type says)
        Kind::Block { value: Some(value), .. } => sources(b, *value, out),
        Kind::If { then, otherwise, .. } => {
            sources(b, *then, out);
            if let Some(otherwise) = otherwise {
                sources(b, *otherwise, out);
            }
        }
        Kind::Scope { id: scope, body } => {
            sources(b, *body, out);
            for value in b.exits(*scope) {
                sources(b, value, out);
            }
        }
        Kind::Struct(items) | Kind::Tuple(items) | Kind::Array(items) | Kind::Variant { payload: items, .. } => {
            for &item in b.body().items(*items) {
                sources(b, item, out);
            }
        }
        Kind::Call { .. } | Kind::IndirectCall { .. } | Kind::DynCall { .. } | Kind::CallClosure { .. } => b.call(id, out),
        Kind::MakeClosure { closure, captures } => b.closure(*closure, *captures, out),
        Kind::AddrOf(value) => b.address(*value, out),
        Kind::SliceFromArray { array: Some(array), .. } => b.lent(Arg::Value(*array), out),
        Kind::VariadicSliceConcat { parts, .. } => {
            for &part in b.body().items(*parts) {
                b.lent(Arg::Value(part), out);
            }
        }
        // a handle that owns its object views what the object does; any other views where the object is
        Kind::MakeDyn { source, owned, .. } => match *source {
            DynSource::Place(p) => b.lent(Arg::Place(p), out),
            DynSource::Value(v) if *owned => sources(b, v, out),
            DynSource::Value(v) => b.lent(Arg::Value(v), out),
        },
        Kind::OutlinedLoop(outlined) => b.outlined(outlined, out),
        // (nothing that views: constants, tests, statements, and what a branch does not come back from)
        Kind::Global(_)
        | Kind::Unit
        | Kind::Int(_)
        | Kind::BigInt(_)
        | Kind::Real(_)
        | Kind::Bool(_)
        | Kind::Const(_)
        | Kind::Fold { .. }
        | Kind::TraitHolds { .. }
        | Kind::TypeCmp { .. }
        | Kind::CtBuiltin { .. }
        | Kind::CtQuote(_)
        | Kind::CtTokens(_)
        | Kind::CtInterp(_)
        | Kind::Bytes(_)
        | Kind::SliceFromArray { array: None, .. }
        | Kind::Is { .. }
        | Kind::Compare { .. }
        | Kind::GenOp { .. }
        | Kind::Not(_)
        | Kind::KeyPathOffset(_)
        | Kind::KeyPathInfo(_)
        | Kind::KeyPathSet { .. }
        | Kind::WitnessVTable { .. }
        | Kind::WitnessMethod { .. }
        | Kind::WitnessFieldOffset { .. }
        | Kind::WitnessLayout { .. }
        | Kind::VTableMeta { .. }
        | Kind::DynUpcast { .. }
        | Kind::MemberDropThunk { .. }
        | Kind::DropFn { .. }
        | Kind::Ir { .. }
        | Kind::Block { value: None, .. }
        | Kind::Let { .. }
        | Kind::Assign { .. }
        | Kind::While { .. }
        | Kind::Counted { .. }
        | Kind::Parallel(_)
        | Kind::Break { .. }
        | Kind::Continue(_)
        | Kind::Assert { .. }
        | Kind::Panic { .. }
        | Kind::Lifting { .. }
        | Kind::IntAssume(_)
        | Kind::IntBase(_)
        | Kind::IntHolds { .. }
        | Kind::TypeInfoField { .. }
        | Kind::TypeInfo { .. }
        | Kind::Drop { .. }
        | Kind::IfAlive { .. }
        | Kind::MarkMoved(_)
        | Kind::Undefined(_)
        | Kind::Return(_)
        | Kind::Yield(_)
        | Kind::Unreachable => {}
    }
}
