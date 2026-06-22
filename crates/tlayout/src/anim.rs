//! Animation: a value changing over time, surfaced as a [`Signal`] so ANY reactive param
//! animates for free — `width(rx(move || Length::Cells(w.get())))`, `fg(...)`, scroll, etc.
//!
//! Shape (shared infra for tween now, spring later):
//!  - [`Lerp`]  — interpolate a value (`u16`/`f32`/`Length`/`Color`).
//!  - [`Curve`] — how progress evolves each frame → `(value, done)`. Tween + (later) Spring.
//!  - a thread-local runtime of running animations; [`tick`] advances them once per frame.
//!  - the live loop owns the clock: it calls [`tick`] with the frame `dt`, and renders every
//!    frame while [`active`] (animations write signals → effects → repaint).
//!
//! GUIDE: the infra + a LINEAR tween are wired so it animates end-to-end today. The curve MATH
//! is yours — fill the `TODO(you)` spots: the easing functions, richer `Lerp` (Color/Length),
//! and the `Spring` curve. Say "write it" for any piece and I'll fill it.

use std::cell::RefCell;

use crate::reactive::{Signal, create_signal};
use crate::style::Color;

/// Linear interpolation. `t` is the eased progress in `0.0..=1.0`.
pub trait Lerp: Copy + 'static {
    fn lerp(self, to: Self, t: f32) -> Self;
}

impl Lerp for f32 {
    fn lerp(self, to: Self, t: f32) -> Self {
        self + (to - self) * t
    }
}

impl Lerp for u16 {
    fn lerp(self, to: Self, t: f32) -> Self {
        (self as f32).lerp(to as f32, t).round().clamp(0.0, u16::MAX as f32) as u16
    }
}

impl Lerp for u8 {
    fn lerp(self, to: Self, t: f32) -> Self {
        (self as f32).lerp(to as f32, t).round().clamp(0.0, 255.0) as u8
    }
}

impl Lerp for Color {
    fn lerp(self, to: Self, t: f32) -> Self {
        // Only truecolor pairs blend per-channel (incl. alpha). Mixed/palette/Default endpoints
        // have no numeric channels to interpolate → snap at the midpoint.
        match (self, to) {
            (Color::Rgba(r1, g1, b1, a1), Color::Rgba(r2, g2, b2, a2)) => {
                Color::Rgba(r1.lerp(r2, t), g1.lerp(g2, t), b1.lerp(b2, t), a1.lerp(a2, t))
            }
            _ => if t < 0.5 { self } else { to },
        }
    }
}

impl Lerp for crate::layout::Length {
    fn lerp(self, to: Self, t: f32) -> Self {
        use crate::layout::Length;
        match (self, to) {
            (Length::Cells(a), Length::Cells(b)) => Length::Cells(a.lerp(b, t)),
            (Length::Percent(a), Length::Percent(b)) => Length::Percent(a.lerp(b, t)),
            _ => if t < 0.5 { self } else { to }, // mismatched units (Cells↔Percent/Auto) snap
        }
    }
}

/// Easing curve: maps linear progress `0..1` → eased `0..1` (overshoot allowed for springs-ish).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Easing {
    Linear,
    EaseIn,
    EaseOut,
    EaseInOut,
    /// Cubic Bézier control points (CSS `cubic-bezier(x1,y1,x2,y2)`).
    Cubic(f32, f32, f32, f32),
}

impl Easing {
    pub fn apply(self, t: f32) -> f32 {
        let t = t.clamp(0.0, 1.0);
        match self {
            Easing::Linear => t,
            Easing::EaseIn => t * t,                 // quadratic accelerate
            Easing::EaseOut => t * (2.0 - t),        // = 1-(1-t)²  decelerate
            Easing::EaseInOut => t * t * (3.0 - 2.0 * t), // smoothstep (symmetric S-curve)
            Easing::Cubic(x1, y1, x2, y2) => cubic_bezier(x1, y1, x2, y2, t),
        }
    }
}

/// CSS `cubic-bezier(x1,y1,x2,y2)` with implicit endpoints P0=(0,0), P3=(1,1). The input `t` is
/// the x (progress); we solve for the curve parameter `s` where `x(s)==t`, then return `y(s)`.
fn cubic_bezier(x1: f32, y1: f32, x2: f32, y2: f32, t: f32) -> f32 {
    // One coordinate of the Bézier at parameter `s` (P0=0, P3=1).
    let bez = |p1: f32, p2: f32, s: f32| {
        let u = 1.0 - s;
        3.0 * u * u * s * p1 + 3.0 * u * s * s * p2 + s * s * s
    };
    // d/ds of the above.
    let dbez = |p1: f32, p2: f32, s: f32| {
        let u = 1.0 - s;
        3.0 * u * u * p1 + 6.0 * u * s * (p2 - p1) + 3.0 * s * s * (1.0 - p2)
    };
    // Newton from s=t, with a bisection fallback (keeps it robust on flat segments).
    let mut s = t;
    for _ in 0..8 {
        let x = bez(x1, x2, s) - t;
        if x.abs() < 1e-5 {
            return bez(y1, y2, s);
        }
        let d = dbez(x1, x2, s);
        if d.abs() < 1e-6 {
            break;
        }
        s = (s - x / d).clamp(0.0, 1.0);
    }
    let (mut lo, mut hi) = (0.0f32, 1.0f32);
    for _ in 0..20 {
        s = 0.5 * (lo + hi);
        let x = bez(x1, x2, s);
        if (x - t).abs() < 1e-5 {
            break;
        }
        if x < t {
            lo = s;
        } else {
            hi = s;
        }
    }
    bez(y1, y2, s)
}

/// One animation step: advance by `dt` seconds, return `(current value, finished)`.
trait Curve {
    /// Drive the underlying signal and report whether the animation has settled.
    fn step(&mut self, dt: f32) -> bool;
}

/// A duration-based tween from `from` to `to` over `dur` seconds with an easing curve.
struct Tween<T: Lerp> {
    sig: Signal<T>,
    from: T,
    to: T,
    elapsed: f32,
    dur: f32,
    easing: Easing,
}

impl<T: Lerp> Curve for Tween<T> {
    fn step(&mut self, dt: f32) -> bool {
        self.elapsed += dt;
        let t = if self.dur > 0.0 { (self.elapsed / self.dur).min(1.0) } else { 1.0 };
        self.sig.set(self.from.lerp(self.to, self.easing.apply(t)));
        t >= 1.0
    }
}

/// A mass-spring-damper on a scalar progress `x` driving `x: 0 → 1`; the value is
/// `from.lerp(to, x)`, so the spring can OVERSHOOT (x>1) for a natural bounce. Velocity-aware →
/// retargeting/interruption is smooth (just change `from`/`to` and reset, or push a new spring).
struct Spring<T: Lerp> {
    sig: Signal<T>,
    from: T,
    to: T,
    x: f32, // progress, starts 0
    v: f32, // velocity
    k: f32, // stiffness
    c: f32, // damping
}

impl<T: Lerp> Curve for Spring<T> {
    fn step(&mut self, dt: f32) -> bool {
        // Sub-step so a stiff spring stays stable across a large frame gap (explicit Euler).
        let mut rem = dt.min(0.1); // ignore huge stalls
        let h = 1.0 / 240.0;
        while rem > 0.0 {
            let step = rem.min(h);
            let a = -self.k * (self.x - 1.0) - self.c * self.v;
            self.v += a * step;
            self.x += self.v * step;
            rem -= step;
        }
        let settled = (self.x - 1.0).abs() < 0.001 && self.v.abs() < 0.001;
        if settled {
            self.sig.set(self.to); // snap to the exact target (no residual)
            true
        } else {
            self.sig.set(self.from.lerp(self.to, self.x));
            false
        }
    }
}

#[derive(Default)]
struct AnimRuntime {
    active: Vec<Box<dyn Curve>>,
}

thread_local! {
    static ANIM: RefCell<AnimRuntime> = RefCell::new(AnimRuntime::default());
}

/// Tween a fresh signal from `from` to `to` over `dur_ms` with `easing`. Read it reactively
/// (`rx(move || w.get())`) to animate any param. The signal keeps living after the tween ends.
pub fn tween<T: Lerp>(from: T, to: T, dur_ms: u32, easing: Easing) -> Signal<T> {
    let sig = create_signal(from);
    ANIM.with(|rt| {
        rt.borrow_mut().active.push(Box::new(Tween {
            sig,
            from,
            to,
            elapsed: 0.0,
            dur: dur_ms as f32 / 1000.0,
            easing,
        }))
    });
    sig
}

/// Retarget an existing signal: tween from its CURRENT value to `to`.
pub fn animate<T: Lerp + Clone>(sig: Signal<T>, to: T, dur_ms: u32, easing: Easing) {
    let from = sig.get();
    ANIM.with(|rt| {
        rt.borrow_mut().active.push(Box::new(Tween {
            sig,
            from,
            to,
            elapsed: 0.0,
            dur: dur_ms as f32 / 1000.0,
            easing,
        }))
    });
}

/// Spring `from → to` with explicit stiffness `k` and damping `c`. Underdamped (`c < 2√k`) →
/// bouncy overshoot; critically damped (`c = 2√k`) → fast, no overshoot.
pub fn spring_with<T: Lerp>(from: T, to: T, k: f32, c: f32) -> Signal<T> {
    let sig = create_signal(from);
    ANIM.with(|rt| {
        rt.borrow_mut().active.push(Box::new(Spring { sig, from, to, x: 0.0, v: 0.0, k, c }))
    });
    sig
}

/// Spring `from → to` with sensible defaults (a gentle bounce). Read it reactively to animate.
pub fn spring<T: Lerp>(from: T, to: T) -> Signal<T> {
    spring_with(from, to, 120.0, 14.0) // k=120, c=14 → mildly underdamped (2√120 ≈ 21.9)
}

/// Spring an EXISTING signal from its current value to `to` (retarget with the default spring).
pub fn spring_to<T: Lerp + Clone>(sig: Signal<T>, to: T) {
    let from = sig.get();
    ANIM.with(|rt| {
        rt.borrow_mut()
            .active
            .push(Box::new(Spring { sig, from, to, x: 0.0, v: 0.0, k: 120.0, c: 14.0 }))
    });
}

/// Advance every running animation by `dt` seconds (drop the finished ones). Returns whether any
/// remain active — the live loop renders continuously while `true`. Signal writes during the
/// step fire reactive effects → a repaint is requested automatically.
pub fn tick(dt: f32) -> bool {
    // Take the list out so a `step` that starts a new animation (chaining) doesn't deadlock the
    // borrow; re-merge afterwards.
    let mut anims = ANIM.with(|rt| std::mem::take(&mut rt.borrow_mut().active));
    anims.retain_mut(|a| !a.step(dt));
    ANIM.with(|rt| {
        let mut rt = rt.borrow_mut();
        anims.append(&mut rt.active); // keep any started during stepping
        rt.active = anims;
    });
    ANIM.with(|rt| !rt.borrow().active.is_empty())
}

/// Are any animations running? (Live loop: tick + render every frame while true.)
pub fn active() -> bool {
    ANIM.with(|rt| !rt.borrow().active.is_empty())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lerp_basics() {
        assert_eq!(0u16.lerp(10, 0.5), 5);
        assert_eq!(0u16.lerp(10, 0.0), 0);
        assert_eq!(0u16.lerp(10, 1.0), 10);
        assert!((0.0f32.lerp(1.0, 0.25) - 0.25).abs() < 1e-6);
    }

    #[test]
    fn linear_tween_runs_to_completion() {
        let s = tween(0u16, 10, 100, Easing::Linear); // 100ms
        assert_eq!(s.get(), 0);
        assert!(active());

        assert!(tick(0.05)); // 50% → 5, still active
        assert_eq!(s.get(), 5);

        assert!(!tick(0.05)); // 100% → 10, finished (no active left)
        assert_eq!(s.get(), 10);
        assert!(!active());

        assert!(!tick(0.05)); // nothing left to advance
    }

    #[test]
    fn easing_endpoints_and_shape() {
        for e in [Easing::Linear, Easing::EaseIn, Easing::EaseOut, Easing::EaseInOut] {
            assert!((e.apply(0.0) - 0.0).abs() < 1e-4, "{e:?} f(0)");
            assert!((e.apply(1.0) - 1.0).abs() < 1e-4, "{e:?} f(1)");
            assert!(e.apply(0.5) > 0.0 && e.apply(0.5) < 1.0);
        }
        // EaseIn starts slow (below linear), EaseOut starts fast (above linear), at t=0.25.
        assert!(Easing::EaseIn.apply(0.25) < 0.25);
        assert!(Easing::EaseOut.apply(0.25) > 0.25);
        // cubic-bezier(0,0,1,1) == linear.
        let lin = Easing::Cubic(0.0, 0.0, 1.0, 1.0);
        assert!((lin.apply(0.3) - 0.3).abs() < 1e-3);
    }

    #[test]
    fn color_lerp_blends_channels() {
        let a = Color::Rgba(0, 0, 0, 255);
        let b = Color::Rgba(100, 200, 50, 255);
        assert_eq!(a.lerp(b, 0.5), Color::Rgba(50, 100, 25, 255));
        // Non-truecolor snaps.
        assert_eq!(Color::Default.lerp(b, 0.4), Color::Default);
        assert_eq!(Color::Default.lerp(b, 0.6), b);
    }

    #[test]
    fn spring_settles_at_target() {
        let s = spring(0u16, 100);
        // Drive ~3s of frames; an underdamped spring overshoots then settles exactly on `to`.
        for _ in 0..200 {
            if !tick(1.0 / 60.0) {
                break;
            }
        }
        assert!(!active(), "spring did not settle");
        assert_eq!(s.get(), 100);
    }
}
