//! A small fine-grained reactive runtime (Solid / Floem style): `Signal`s hold state,
//! `Effect`s re-run when the signals they READ during execution change, `Memo`s cache a
//! derived value. Dependency tracking is automatic — reading a signal inside an effect
//! subscribes that effect; setting the signal re-runs its subscribers.
//!
//! This is the state layer ABOVE the engine: event handlers `set` signals; an effect maps
//! signal changes into engine work (rebuild / relayout / redraw). The engine itself stays
//! reactivity-agnostic.

use std::any::Any;
use std::cell::RefCell;
use std::collections::HashSet;
use std::marker::PhantomData;
use std::rc::Rc;

use dark_lang_adt::arena::Arena;
use dark_lang_adt::new_arena_key;

type Value = Rc<RefCell<dyn Any>>;
type EffectFn = Rc<RefCell<dyn FnMut()>>;

// Generational keys: disposed slots return to the arena free-list and get reused, so a
// long-running app with heavy signal/effect churn (lazy-list row recycling) doesn't leak
// tombstones. ABA-safe — a stale handle to a recycled slot reads `None` instead of aliasing.
new_arena_key! { struct SignalId; }
new_arena_key! { struct EffectId; }
new_arena_key! { struct ScopeId; }

/// A signal's state lives in one arena slot: the value cell + the effects subscribed to it.
struct SignalSlot {
    value: Value,
    subs: HashSet<EffectId>,
}

/// An effect's state: its closure + the signals it read on its last run.
struct EffectSlot {
    f: EffectFn,
    deps: HashSet<SignalId>,
}

#[derive(Default)]
struct Runtime {
    /// The effect currently running (whose reads should subscribe), if any.
    observer: Option<EffectId>,
    signals: Arena<SignalSlot, SignalId>,
    effects: Arena<EffectSlot, EffectId>,
    // batching
    batch_depth: usize,
    pending: Vec<EffectId>,
    // ownership scopes (for disposal / cleanup)
    scopes: Arena<ScopeData, ScopeId>,
    current_scope: Option<ScopeId>,
}

#[derive(Default)]
struct ScopeData {
    effects: Vec<EffectId>,
    signals: Vec<SignalId>,
    children: Vec<ScopeId>,
    cleanups: Vec<Box<dyn FnOnce()>>,
    disposed: bool,
}

thread_local! {
    static RT: RefCell<Runtime> = RefCell::new(Runtime::default());
}

/// A reactive value. Cheap `Copy` handle; the data lives in the runtime.
pub struct Signal<T> {
    id: SignalId,
    _pd: PhantomData<T>,
}

impl<T> Clone for Signal<T> {
    fn clone(&self) -> Self {
        *self
    }
}
impl<T> Copy for Signal<T> {}

/// Create a signal seeded with `value`.
pub fn create_signal<T: 'static>(value: T) -> Signal<T> {
    RT.with(|rt| {
        let mut rt = rt.borrow_mut();
        let id = rt.signals.insert(SignalSlot {
            value: Rc::new(RefCell::new(value)) as Value,
            subs: HashSet::new(),
        });
        if let Some(s) = rt.current_scope {
            rt.scopes[s].signals.push(id);
        }
        Signal {
            id,
            _pd: PhantomData,
        }
    })
}

impl<T: 'static> Signal<T> {
    /// Read with the current observer subscribing. Returns the cell so callers clone/borrow.
    fn track(&self) -> Value {
        RT.with(|rt| {
            let mut rt = rt.borrow_mut();
            if let Some(o) = rt.observer {
                if let Some(sig) = rt.signals.get_mut(self.id) {
                    sig.subs.insert(o);
                }
                if let Some(eff) = rt.effects.get_mut(o) {
                    eff.deps.insert(self.id);
                }
            }
            rt.signals
                .get(self.id)
                .expect("read of a disposed signal")
                .value
                .clone()
        })
    }

    /// Read the value via a closure (no clone needed). Subscribes the current effect.
    pub fn with<R>(&self, f: impl FnOnce(&T) -> R) -> R {
        let cell = self.track();
        let v = cell.borrow();
        f(v.downcast_ref::<T>().unwrap())
    }

    /// Replace the value and notify subscribers.
    pub fn set(&self, value: T) {
        let cell = self.cell();
        *cell.borrow_mut().downcast_mut::<T>().unwrap() = value;
        self.notify();
    }

    /// Mutate the value in place and notify subscribers.
    pub fn update(&self, f: impl FnOnce(&mut T)) {
        let cell = self.cell();
        f(cell.borrow_mut().downcast_mut::<T>().unwrap());
        self.notify();
    }

    fn cell(&self) -> Value {
        RT.with(|rt| {
            rt.borrow()
                .signals
                .get(self.id)
                .expect("write to a disposed signal")
                .value
                .clone()
        })
    }

    fn notify(&self) {
        let subs: Vec<EffectId> = RT.with(|rt| {
            rt.borrow()
                .signals
                .get(self.id)
                .map(|s| s.subs.iter().copied().collect())
                .unwrap_or_default()
        });
        for e in subs {
            schedule(e);
        }
    }
}

impl<T: Clone + 'static> Signal<T> {
    /// Read a clone of the value (subscribes the current effect).
    pub fn get(&self) -> T {
        self.with(|v| v.clone())
    }
}

impl<T: PartialEq + 'static> Signal<T> {
    /// Set only if the value actually changed — skips the notify cascade otherwise.
    pub fn set_if_neq(&self, value: T) {
        let cell = self.cell();
        let changed = {
            let mut b = cell.borrow_mut();
            let cur = b.downcast_mut::<T>().unwrap();
            if *cur != value {
                *cur = value;
                true
            } else {
                false
            }
        };
        if changed {
            self.notify();
        }
    }
}

/// Run `f` now, tracking the signals it reads, and re-run it whenever any of them change.
pub fn create_effect(f: impl FnMut() + 'static) {
    let id = RT.with(|rt| {
        let mut rt = rt.borrow_mut();
        let id = rt.effects.insert(EffectSlot {
            f: Rc::new(RefCell::new(f)),
            deps: HashSet::new(),
        });
        if let Some(s) = rt.current_scope {
            rt.scopes[s].effects.push(id);
        }
        id
    });
    run_effect(id);
}

/// A cached derived value — an effect that recomputes a signal.
pub struct Memo<T> {
    sig: Signal<T>,
}

impl<T> Clone for Memo<T> {
    fn clone(&self) -> Self {
        Memo { sig: self.sig }
    }
}
impl<T> Copy for Memo<T> {}

impl<T: Clone + 'static> Memo<T> {
    pub fn get(&self) -> T {
        self.sig.get()
    }
    pub fn with<R>(&self, f: impl FnOnce(&T) -> R) -> R {
        self.sig.with(f)
    }
}

/// Derive a value that recomputes when its inputs change. Downstream effects only re-run
/// when the memo's value actually changes (equality-guarded).
pub fn create_memo<T: Clone + PartialEq + 'static>(
    mut f: impl FnMut() -> T + 'static,
) -> Memo<T> {
    // Seed untracked, then an effect keeps it in sync (tracking f's reads).
    let sig = create_signal(RT.with(|_| f()));
    create_effect(move || {
        let v = f();
        sig.set_if_neq(v);
    });
    Memo { sig }
}

/// An ownership scope: the effects and signals created inside it can be torn down together
/// with [`Scope::dispose`] (run `on_cleanup` callbacks, drop closures + values, unsubscribe).
pub struct Scope {
    id: ScopeId,
}

/// Run `f` inside a fresh scope; returns the scope handle + `f`'s result. Effects/signals
/// created during `f` belong to the scope until it's disposed.
pub fn create_scope<R>(f: impl FnOnce() -> R) -> (Scope, R) {
    let id = RT.with(|rt| {
        let mut rt = rt.borrow_mut();
        let id = rt.scopes.insert(ScopeData::default());
        if let Some(p) = rt.current_scope {
            rt.scopes[p].children.push(id);
        }
        id
    });
    let prev = RT.with(|rt| {
        let mut rt = rt.borrow_mut();
        let p = rt.current_scope;
        rt.current_scope = Some(id);
        p
    });
    let r = f();
    RT.with(|rt| rt.borrow_mut().current_scope = prev);
    (Scope { id }, r)
}

impl Scope {
    /// Tear down everything owned by this scope (and its child scopes).
    pub fn dispose(self) {
        dispose_scope(self.id);
    }

    /// Run `f` with this scope active — effects/signals created inside belong to it (so they
    /// can be disposed together later). Used to rebuild a dynamic region's children.
    pub fn run<R>(&self, f: impl FnOnce() -> R) -> R {
        let prev = RT.with(|rt| {
            let mut rt = rt.borrow_mut();
            let p = rt.current_scope;
            rt.current_scope = Some(self.id);
            p
        });
        let r = f();
        RT.with(|rt| rt.borrow_mut().current_scope = prev);
        r
    }
}

/// Create an EMPTY child scope of the current one. Run code in it later via [`Scope::run`]
/// (vs `create_scope` which runs immediately). For reactive regions rebuilt on demand.
pub fn create_child_scope() -> Scope {
    RT.with(|rt| {
        let mut rt = rt.borrow_mut();
        let id = rt.scopes.insert(ScopeData::default());
        if let Some(p) = rt.current_scope {
            rt.scopes[p].children.push(id);
        }
        Scope { id }
    })
}

/// Register a cleanup callback fired when the current scope is disposed.
pub fn on_cleanup(f: impl FnOnce() + 'static) {
    RT.with(|rt| {
        let mut rt = rt.borrow_mut();
        if let Some(s) = rt.current_scope {
            rt.scopes[s].cleanups.push(Box::new(f));
        }
    });
}

fn dispose_scope(id: ScopeId) {
    let (effects, signals, children, cleanups) = RT.with(|rt| {
        let mut rt = rt.borrow_mut();
        let s = match rt.scopes.get_mut(id) {
            Some(s) if !s.disposed => s,
            _ => return (Vec::new(), Vec::new(), Vec::new(), Vec::new()),
        };
        s.disposed = true;
        (
            std::mem::take(&mut s.effects),
            std::mem::take(&mut s.signals),
            std::mem::take(&mut s.children),
            std::mem::take(&mut s.cleanups),
        )
    });
    for c in children {
        dispose_scope(c);
    }
    for cl in cleanups {
        cl(); // run cleanups before dropping the state they may touch
    }
    RT.with(|rt| {
        let mut rt = rt.borrow_mut();
        // Free the scope slot itself (back to the free-list).
        rt.scopes.remove(id);
        for e in effects {
            // Removing the effect drops its closure (frees captured state) and yields its
            // deps so we can unsubscribe it from each signal it read.
            if let Some(slot) = rt.effects.remove(e) {
                for s in slot.deps {
                    if let Some(sig) = rt.signals.get_mut(s) {
                        sig.subs.remove(&e);
                    }
                }
            }
        }
        for s in signals {
            // Drops the value + its subscriber set. Any live effect still listing this id in
            // its deps is harmless — the stale key reads `None` on its next run.
            rt.signals.remove(s);
        }
    });
}

/// Defer effect runs until the end of `f`, so multiple `set`s trigger each effect once.
pub fn batch<R>(f: impl FnOnce() -> R) -> R {
    RT.with(|rt| rt.borrow_mut().batch_depth += 1);
    let r = f();
    let flush = RT.with(|rt| {
        let mut rt = rt.borrow_mut();
        rt.batch_depth -= 1;
        if rt.batch_depth == 0 {
            std::mem::take(&mut rt.pending)
        } else {
            Vec::new()
        }
    });
    let mut seen = HashSet::new();
    for e in flush {
        if seen.insert(e) {
            run_effect(e);
        }
    }
    r
}

fn schedule(effect: EffectId) {
    let batching = RT.with(|rt| {
        let mut rt = rt.borrow_mut();
        if rt.batch_depth > 0 {
            rt.pending.push(effect);
            true
        } else {
            false
        }
    });
    if !batching {
        run_effect(effect);
    }
}

fn run_effect(effect: EffectId) {
    // Disposed effect → nothing to run.
    let f = match RT.with(|rt| rt.borrow().effects.get(effect).map(|e| e.f.clone())) {
        Some(f) => f,
        None => return,
    };
    // Drop stale subscriptions (deps are recollected on this run).
    RT.with(|rt| {
        let mut rt = rt.borrow_mut();
        let old = match rt.effects.get_mut(effect) {
            Some(e) => std::mem::take(&mut e.deps),
            None => return,
        };
        for s in old {
            if let Some(sig) = rt.signals.get_mut(s) {
                sig.subs.remove(&effect);
            }
        }
    });
    // Run with this effect as the observer (so its reads subscribe). The closure is cloned
    // out (Rc) so the runtime isn't borrowed while user code runs.
    let prev = RT.with(|rt| {
        let mut rt = rt.borrow_mut();
        let p = rt.observer;
        rt.observer = Some(effect);
        p
    });
    (f.borrow_mut())();
    RT.with(|rt| rt.borrow_mut().observer = prev);
}

/// Live slot counts (signals, effects, scopes) — for tests asserting the arenas recycle.
#[cfg(test)]
fn rt_lens() -> (usize, usize, usize) {
    RT.with(|rt| {
        let r = rt.borrow();
        (r.signals.len(), r.effects.len(), r.scopes.len())
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;
    use std::rc::Rc;

    #[test]
    fn disposed_slots_recycle() {
        // Churn: each iteration makes a scope with a signal + effect, then disposes it. The
        // arenas must reuse the freed slots, not grow unboundedly (the tombstone leak fix).
        let warm = || {
            let (sc, _) = create_scope(|| {
                let s = create_signal(0);
                create_effect(move || {
                    let _ = s.get();
                });
            });
            sc.dispose();
        };
        warm(); // prime the free-list
        let (s0, e0, p0) = rt_lens();
        for _ in 0..100 {
            warm();
        }
        let (s1, e1, p1) = rt_lens();
        assert_eq!((s0, e0, p0), (s1, e1, p1)); // no growth over 100 create/dispose cycles
    }

    #[test]
    fn signal_get_set() {
        let s = create_signal(1);
        assert_eq!(s.get(), 1);
        s.set(5);
        assert_eq!(s.get(), 5);
        s.update(|v| *v += 1);
        assert_eq!(s.get(), 6);
    }

    #[test]
    fn effect_reruns_on_change() {
        let s = create_signal(0);
        let runs = Rc::new(Cell::new(0));
        let last = Rc::new(Cell::new(-1));
        let (r, l) = (runs.clone(), last.clone());
        create_effect(move || {
            r.set(r.get() + 1);
            l.set(s.get());
        });
        assert_eq!(runs.get(), 1); // initial run
        assert_eq!(last.get(), 0);
        s.set(42);
        assert_eq!(runs.get(), 2); // re-ran on change
        assert_eq!(last.get(), 42);
    }

    #[test]
    fn memo_derives() {
        let a = create_signal(2);
        let b = create_signal(3);
        let sum = create_memo(move || a.get() + b.get());
        assert_eq!(sum.get(), 5);
        a.set(10);
        assert_eq!(sum.get(), 13);
    }

    #[test]
    fn batch_coalesces() {
        let a = create_signal(1);
        let b = create_signal(1);
        let runs = Rc::new(Cell::new(0));
        let r = runs.clone();
        create_effect(move || {
            r.set(r.get() + 1);
            let _ = a.get() + b.get();
        });
        assert_eq!(runs.get(), 1);
        batch(|| {
            a.set(2);
            b.set(2); // both in one batch → effect runs once, not twice
        });
        assert_eq!(runs.get(), 2);
    }

    #[test]
    fn dispose_scope_stops_effects() {
        let s = create_signal(0);
        let runs = Rc::new(Cell::new(0));
        let r = runs.clone();
        let (scope, _) = create_scope(|| {
            create_effect(move || {
                r.set(r.get() + 1);
                let _ = s.get();
            });
        });
        assert_eq!(runs.get(), 1);
        s.set(1);
        assert_eq!(runs.get(), 2);
        scope.dispose();
        s.set(2); // effect torn down → does NOT run
        assert_eq!(runs.get(), 2);
    }

    #[test]
    fn on_cleanup_fires_on_dispose() {
        let cleaned = Rc::new(Cell::new(false));
        let c = cleaned.clone();
        let (scope, _) = create_scope(|| {
            on_cleanup(move || c.set(true));
        });
        assert!(!cleaned.get());
        scope.dispose();
        assert!(cleaned.get());
    }

    #[test]
    fn memo_eq_guard_skips_redundant() {
        let n = create_signal(5);
        let is_even = create_memo(move || n.get() % 2 == 0); // changes only when parity flips
        let runs = Rc::new(Cell::new(0));
        let r = runs.clone();
        create_effect(move || {
            r.set(r.get() + 1);
            let _ = is_even.get();
        });
        assert_eq!(runs.get(), 1);
        n.set(7); // still odd → memo unchanged → downstream effect NOT re-run
        assert_eq!(runs.get(), 1);
        n.set(8); // now even → memo changes → effect re-runs
        assert_eq!(runs.get(), 2);
    }

    #[test]
    fn untracked_dep_drops() {
        // Effect reads `cond`; when cond flips false it stops reading `b`, so later b.set
        // must NOT re-run it.
        let cond = create_signal(true);
        let b = create_signal(0);
        let runs = Rc::new(Cell::new(0));
        let r = runs.clone();
        create_effect(move || {
            r.set(r.get() + 1);
            if cond.get() {
                let _ = b.get();
            }
        });
        assert_eq!(runs.get(), 1);
        cond.set(false); // re-runs; now b is not read
        assert_eq!(runs.get(), 2);
        b.set(99); // b no longer a dep → no re-run
        assert_eq!(runs.get(), 2);
    }
}
