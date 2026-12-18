//! Control: `break` and `continue` (with labels), what a loop or a labeled block gives, `defer`, `unsafe`, and the
//! `is` test with where its bindings live (frontend-syntax.md sections 31 and 38).

use dark_lang_common::index::Index;
use dark_lang_common::value_store::IdentifierId;
use smallvec::SmallVec;

use super::side::NodeState;
use super::{Checker, DefaultType, Problem, Val, Visit, first};
use crate::comptime::value::CtValue;
use crate::ids::TypeId;
use crate::names::scope::suggest;
use crate::syntax::forms::BuiltinForm;
use crate::syntax::{NodeId, NodeKind as K};
use crate::types::ty::Type;

/// Where a `break` or `continue` goes.
enum Exit {
    To(NodeId),
    /// No loop (or no label of that name) around it; the labels that are, for a guess.
    Nowhere(SmallVec<[IdentifierId; 2]>),
    /// A closure's body is between it and the loop.
    Closure,
    /// A `defer` boundary is between it and the target loop or labeled block.
    Defer,
    /// `continue@name` where `name` labels a block.
    Block,
}

impl<'a> Checker<'a> {
    /// `n`'s parent in this body (none for the body itself): the table is built lazily and reused across bodies.
    pub(super) fn parent(&mut self, n: NodeId) -> Option<NodeId> {
        let (start, end) = (self.walk.start, self.walk.end);
        if !self.walk.parents_ready {
            let t = self.tree;
            let len = end - start + 1;
            self.walk.parents.clear();
            self.walk.parents.resize(len, NodeId::INVALID);
            for i in start..=end {
                let p = NodeId::new(i as i32);
                for c in t.nodes(p) {
                    let ci = c.index();
                    if ci >= start && ci <= end {
                        self.walk.parents[ci - start] = p;
                    }
                }
            }
            self.walk.parents_ready = true;
        }
        let p = *self.walk.parents.get(n.index().checked_sub(start)?)?;
        p.is_valid().then_some(p)
    }

    /// Whether `n` is inside an unsafe context: an `@unsafe` function body or an `unsafe { }` block.
    pub(super) fn in_unsafe(&mut self, n: NodeId) -> bool {
        if self.header.is_unsafe {
            return true;
        }
        let mut at = n;
        while let Some(p) = self.parent(at) {
            if self.tree.kind(p) == K::Unsafe {
                return true;
            }
            at = p;
        }
        false
    }

    /// Whether `n` is inside a GPU context: a `fn.gpu` body (or generic instance of one), or the
    /// kernel closure argument of a `@compiler(Gpu.launch)` call.
    pub(super) fn in_gpu_context(&mut self, n: NodeId) -> bool {
        use crate::units::entity::{EntityKind, Flavour};
        let is_gpu_fn = match self.s.entities.get(self.me).kind {
            EntityKind::Function(Flavour::Gpu) => true,
            EntityKind::Instance => self
                .s
                .entities
                .instance_of(self.me)
                .is_some_and(|of| self.s.entities.get(of.f).kind == EntityKind::Function(Flavour::Gpu)),
            _ => false,
        };
        if is_gpu_fn {
            return true;
        }
        if self.walk.gpu_closures.is_empty() {
            return false;
        }
        let mut at = n;
        while let Some(p) = self.parent(at) {
            if self.walk.gpu_closures.contains(&p) {
                return true;
            }
            at = p;
        }
        false
    }

    /// Whether `n` is inside a closure/block argument of an enclosing `Call` that hasn't finished resolving yet.
    /// Used to defer `fn.gpu` context checks until outer `gpu.launch(...) { ... }` calls register their closure body.
    fn in_unresolved_call_closure(&mut self, n: NodeId) -> bool {
        let mut at = n;
        while let Some(p) = self.parent(at) {
            if self.tree.kind(p) == K::Call
                && self.side.state(p) != super::side::NodeState::Done
                && (matches!(self.tree.kind(at), K::Block | K::Closure | K::MoveClosure)
                    || (self.tree.kind(at) == K::NamedArg
                        && self.tree.nodes(at).nth(1).is_some_and(|v| {
                            matches!(self.tree.kind(v), K::Block | K::Closure | K::MoveClosure)
                        })))
            {
                return true;
            }
            at = p;
        }
        false
    }

    /// Re-verifies deferred `fn.gpu` calls after all enclosing calls (including `gpu.launch`) have resolved.
    pub(super) fn check_pending_gpu_calls(&mut self) {
        if self.walk.pending_gpu_checks.is_empty() {
            return;
        }
        let pending = std::mem::take(&mut self.walk.pending_gpu_checks);
        for (call, f) in pending {
            if !self.in_gpu_context(call) {
                let name = self
                    .s
                    .entities
                    .get(f)
                    .name
                    .map(|id| self.s.stores.identifiers().get(id).to_string())
                    .unwrap_or_else(|| "function".to_string());
                self.report(call, super::Problem::GpuOnly(name));
            }
        }
    }

    /// Validates that `fn.gpu` functions and `gpu.launch` kernel bodies only use GPU-supported
    /// scalar/vector types (power-of-two integers up to 64 bits, `f16`/`bf16`/`f32`, non-scalable vectors).
    pub(super) fn check_gpu_types(&mut self) {
        use crate::units::entity::{EntityKind, Flavour};

        let is_gpu_fn = match self.s.entities.get(self.me).kind {
            EntityKind::Function(Flavour::Gpu) => true,
            EntityKind::Instance => self
                .s
                .entities
                .instance_of(self.me)
                .is_some_and(|of| self.s.entities.get(of.f).kind == EntityKind::Function(Flavour::Gpu)),
            _ => false,
        };
        if is_gpu_fn {
            let mut reported = dark_lang_adt::map::FastSet::default();
            let fn_node = self.s.entities.get(self.me).node;
            let params_node = if self.tree.kind(fn_node) == K::Fn {
                self.tree.nodes(fn_node).nth(1)
            } else {
                None
            };
            // Check parameter and return types in the `fn.gpu` signature first.
            for (idx, p) in self.header.params.iter().enumerate() {
                if let Some((ty_name, reason, help)) = self.find_unsupported_gpu_type(p.ty, 0) {
                    if reported.insert(ty_name.clone()) {
                        let at = params_node
                            .and_then(|pn| self.tree.nodes(pn).nth(idx))
                            .unwrap_or(fn_node);
                        self.report(at, super::Problem::GpuUnsupportedType { ty: ty_name, reason, help });
                    }
                }
            }
            if let Some(res_ty) = self.header.result
                && let Some((ty_name, reason, help)) = self.find_unsupported_gpu_type(res_ty, 0)
            {
                if reported.insert(ty_name.clone()) {
                    let at = if self.tree.kind(fn_node) == K::Fn {
                        self.tree
                            .nodes(fn_node)
                            .nth(2)
                            .filter(|&n| self.tree.kind(n) != K::None)
                            .unwrap_or(fn_node)
                    } else {
                        fn_node
                    };
                    self.report(at, super::Problem::GpuUnsupportedType { ty: ty_name, reason, help });
                }
            }
            if self.tree.kind(fn_node) == K::Fn
                && let Some(body) = self.tree.nodes(fn_node).nth(3)
                && self.tree.kind(body) != K::None
            {
                self.check_gpu_subtree_types(body, &mut reported);
            }
        }
        if !self.walk.gpu_closures.is_empty() {
            let closures: Vec<NodeId> = self.walk.gpu_closures.iter().copied().collect();
            for cl in closures {
                let mut reported = dark_lang_adt::map::FastSet::default();
                self.check_gpu_subtree_types(cl, &mut reported);
            }
        }
    }

    fn check_gpu_subtree_types(
        &mut self,
        root: NodeId,
        reported: &mut dark_lang_adt::map::FastSet<String>,
    ) {
        let mut stack = vec![root];
        while let Some(n) = stack.pop() {
            if let Some(ty) = self.side.try_ty(n)
                && let Some((ty_name, reason, help)) = self.find_unsupported_gpu_type(ty, 0)
                && reported.insert(ty_name.clone())
            {
                self.report(n, super::Problem::GpuUnsupportedType { ty: ty_name, reason, help });
            }
            // Push children in reverse so we report the earliest source location first.
            let children: Vec<NodeId> = self.tree.nodes(n).collect();
            for c in children.into_iter().rev() {
                stack.push(c);
            }
        }
    }

    fn find_unsupported_gpu_type(
        &self,
        ty: crate::ids::TypeId,
        depth: u8,
    ) -> Option<(String, &'static str, &'static str)> {
        use crate::types::ty::{FloatFormat, Type};
        if depth > 8 {
            return None;
        }
        let triple = self.s.build.target.triple.to_string();
        let is_metal = triple.contains("apple") || triple.contains("darwin") || triple.contains("macos");
        let is_webgpu = triple.contains("wasm") || triple.contains("wasi");
        match self.s.types.get(ty) {
            Type::Int { scalable: true, .. } => Some((
                crate::types::display::name(self.s, ty),
                "scalable SIMD integer vectors are not supported on GPU",
                "use a fixed-lane vector (2 to 4 lanes) or scalar integer type inside `fn.gpu` / `gpu.launch` kernels",
            )),
            Type::Int { bits, .. } if *bits > 64 => Some((
                crate::types::display::name(self.s, ty),
                "integers wider than 64 bits are not supported on GPU",
                "use a standard integer width up to 64 bits (`i8`, `i16`, `i32`, `i64` / `u8`..`u64`) inside `fn.gpu` / `gpu.launch` kernels",
            )),
            Type::Int { bits: 64, .. } if is_webgpu => Some((
                crate::types::display::name(self.s, ty),
                "64-bit integers are not supported on WebGPU",
                "use `i32`/`u32` or guard with `#if gpu.supports(i64) { ... } else { ... }`",
            )),
            Type::Int { bits, .. } if !matches!(*bits, 1 | 8 | 16 | 32 | 64) => Some((
                crate::types::display::name(self.s, ty),
                "non-power-of-two integer widths are not natively supported on GPU",
                "widen to a standard GPU integer width (`i8`, `i16`, `i32`, or `i64` / `u8`..`u64`) inside `fn.gpu` / `gpu.launch` kernels",
            )),
            Type::Float { scalable: true, .. } => Some((
                crate::types::display::name(self.s, ty),
                "scalable SIMD float vectors are not supported on GPU",
                "use a fixed-lane float vector (2 to 4 lanes) or scalar `f32`/`f16`/`bf16` inside `fn.gpu` / `gpu.launch` kernels",
            )),
            Type::Float { format: FloatFormat::F128, .. } => Some((
                crate::types::display::name(self.s, ty),
                "128-bit floats (`f128`) are not supported on GPU",
                "use `f32`, `f16`, or `bf16` inside `fn.gpu` / `gpu.launch` kernels",
            )),
            Type::Float { format: FloatFormat::F64, .. } if is_metal || is_webgpu => Some((
                crate::types::display::name(self.s, ty),
                "64-bit floats (`f64`) are not supported on Apple Metal or WebGPU",
                "use `f32`/`f16`, or guard with `#if gpu.supports(f64) { ... } else { ... }`",
            )),
            Type::Float { format: FloatFormat::BF16, .. } if is_webgpu => Some((
                crate::types::display::name(self.s, ty),
                "bfloat16 (`bf16`) is not supported on WebGPU",
                "use `f32`/`f16`, or guard with `#if gpu.supports(bf16) { ... } else { ... }`",
            )),
            Type::Mask { scalable: true, .. } => Some((
                crate::types::display::name(self.s, ty),
                "scalable SIMD masks are not supported on GPU",
                "use a fixed-lane mask or `bool` inside `fn.gpu` / `gpu.launch` kernels",
            )),
            Type::Ptr { pointee } => self.find_unsupported_gpu_type(*pointee, depth + 1),
            Type::MemRef { elem, .. } | Type::Array { elem, .. } => self.find_unsupported_gpu_type(*elem, depth + 1),
            Type::Within { base, .. } => self.find_unsupported_gpu_type(*base, depth + 1),
            Type::Tuple { elems, .. } => elems.iter().find_map(|&e| self.find_unsupported_gpu_type(e, depth + 1)),
            Type::Nominal { args, .. } => args.iter().find_map(|a| {
                if let crate::comptime::value::CtValue::Type(t) = a {
                    self.find_unsupported_gpu_type(*t, depth + 1)
                } else {
                    None
                }
            }),
            _ => None,
        }
    }

    /// What calling `f` asks of the caller: an `@unsafe` one needs an `unsafe { ... }` block or an enclosing `@unsafe`
    /// function, a `fn.gpu` one needs a GPU context, and an `fn.ir` that takes the context can't be called where there is none.
    pub(super) fn check_callee(&mut self, call: NodeId, f: crate::ids::EntityId) -> Result<(), Visit> {
        // a C function has no context, so it has none to hand over, one it builds itself included
        if self.header.export.as_ref().is_some_and(|e| e.cc != "dark")
            && matches!(self.s.entities.header(f), Some(crate::types::header::Header::Function(h)) if h.context_slot.is_some())
        {
            let name = self.s.entities.get(f).name.map(|id| self.s.stores.identifiers().get(id).to_string());
            return self.problem(call, super::Problem::NoContextHere(name.unwrap_or_default()));
        }
        let is_gpu = {
            use crate::units::entity::{EntityKind, Flavour};
            match self.s.entities.get(f).kind {
                EntityKind::Function(Flavour::Gpu) => true,
                EntityKind::Instance => self
                    .s
                    .entities
                    .instance_of(f)
                    .is_some_and(|of| self.s.entities.get(of.f).kind == EntityKind::Function(Flavour::Gpu)),
                _ => false,
            }
        };
        if is_gpu && !self.in_gpu_context(call) {
            if self.in_unresolved_call_closure(call) {
                self.walk.pending_gpu_checks.push((call, f));
            } else {
                let name = self
                    .s
                    .entities
                    .get(f)
                    .name
                    .map(|id| self.s.stores.identifiers().get(id).to_string())
                    .unwrap_or_else(|| "function".to_string());
                return self.problem(call, super::Problem::GpuOnly(name));
            }
        }
        let is_unsafe = match self.s.entities.header(f) {
            Some(crate::types::header::Header::Function(h)) => h.is_unsafe,
            _ => false,
        };
        if is_unsafe && !self.in_unsafe(call) {
            let name = self
                .s
                .entities
                .get(f)
                .name
                .map(|id| self.s.stores.identifiers().get(id))
                .unwrap_or("function");
            let help = format!(
                "`{name}` is marked `@unsafe`; verify its safety contract before calling it, or mark the enclosing function `@unsafe`"
            );
            return self.needs_unsafe(call, "calling an `@unsafe` function", &help);
        }
        Ok(())
    }

    #[inline]
    fn is_loop(&self, n: NodeId) -> bool {
        matches!(self.tree.builtin_form(n), Some(BuiltinForm::Loop | BuiltinForm::For | BuiltinForm::While))
    }

    #[inline]
    fn is_breakable_form(&self, n: NodeId) -> bool {
        matches!(
            self.tree.builtin_form(n),
            Some(BuiltinForm::Loop | BuiltinForm::For | BuiltinForm::While | BuiltinForm::If | BuiltinForm::Match)
        )
    }

    /// Implicit Kotlin-style keyword label of a control-flow form (`while`, `for`, `if`, `match`).
    #[inline]
    fn control_keyword_label(&self, n: NodeId) -> Option<IdentifierId> {
        match self.tree.builtin_form(n) {
            Some(BuiltinForm::While) => Some(self.s.common.while_),
            Some(BuiltinForm::For | BuiltinForm::Loop) => Some(self.s.common.for_),
            Some(BuiltinForm::If) => Some(self.s.common.if_),
            Some(BuiltinForm::Match) => Some(self.s.common.match_),
            _ => None,
        }
    }

    /// If `labeled` is a `K::Labeled` directly attached as the body of a loop (`while c test@{ ... }`,
    /// `for x in xs test@{ ... }`, `for test@{ ... }`), returns that enclosing loop node.
    fn loop_of_body_label(&mut self, labeled: NodeId) -> Option<NodeId> {
        let parent = self.parent(labeled)?;
        if !self.is_loop(parent) {
            return None;
        }
        if self.tree.nodes(parent).last() != Some(labeled) {
            return None;
        }
        Some(parent)
    }

    /// Whether expression `n` is in a value-consuming position (not a discarded statement in a block,
    /// void function body, loop body, or `defer`).
    pub(super) fn is_value_position(&mut self, mut n: NodeId) -> bool {
        loop {
            let Some(p) = self.parent(n) else {
                return self.result() != self.unit();
            };
            match self.tree.kind(p) {
                K::Paren | K::Unsafe | K::Scoped => n = p,
                K::Labeled => {
                    if self.loop_of_body_label(p).is_some() {
                        return false;
                    }
                    n = p;
                }
                K::Block => {
                    if self.tree.nodes(p).last() != Some(n) {
                        return false;
                    }
                    if self.walk.closure_ret.get(&p) == Some(&self.unit()) {
                        return false;
                    }
                    n = p;
                }
                K::Defer | K::Discard => return false,
                K::Form => match self.tree.builtin_form(p) {
                    Some(BuiltinForm::While | BuiltinForm::For | BuiltinForm::Loop) => {
                        return self.tree.nodes(p).last() != Some(n);
                    }
                    Some(BuiltinForm::If | BuiltinForm::CtIf) => {
                        if self.tree.child(p, 0) == n {
                            return true;
                        }
                        n = p;
                    }
                    Some(BuiltinForm::ElseIf) => {
                        if self.tree.child(p, 0) == n {
                            return true;
                        }
                        let Some(list) = self.parent(p) else { return false };
                        n = list;
                    }
                    Some(BuiltinForm::Arm) => {
                        let Some(list) = self.parent(p) else { return false };
                        let Some(m) = self.parent(list) else { return false };
                        n = m;
                    }
                    _ => return true,
                },
                K::List => n = p,
                K::Closure | K::MoveClosure | K::Fn => {
                    return self.walk.closure_ret.get(&p) != Some(&self.unit());
                }
                _ => return true,
            }
        }
    }

    /// Whether `n` (`BuiltinForm::If`) can return a value (has an `else` branch, or is in value position
    /// with an implicit `else` yielding `Option(T)`).
    fn is_value_if(&mut self, n: NodeId) -> bool {
        if self.tree.builtin_form(n) != Some(BuiltinForm::If) {
            return false;
        }
        let captures: SmallVec<[NodeId; 4]> = self.tree.nodes(n).collect();
        if captures.len() >= 4 && self.tree.kind(captures[3]) != K::None {
            return true;
        }
        self.is_value_position(n)
    }

    /// The control-flow construct or labeled block a `break`/`continue` at `n` leaves: the innermost loop,
    /// an explicitly labeled block/loop (`while c outer@{ ... }`, `for x in xs outer@{ ... }`, `outer@{ ... }`),
    /// or the closest enclosing form matching a Kotlin-style keyword label (`break@while`, `continue@for`,
    /// `break@if`, `break@match`); never across a closure.
    ///
    /// For a valued `break@if val`, skips statement-only guard `if`s (no `else` and not in value position) so
    /// `if score > 0 { if score == 140 { break@if 10i64 }; 999i64 }` targets the enclosing value-returning `if`.
    fn exit(&mut self, n: NodeId, label: Option<IdentifierId>, has_value: bool) -> Exit {
        let t = self.tree;
        let mut seen = SmallVec::new();
        let mut fallback_stmt_if = None;
        let mut at = n;
        while let Some(p) = self.parent(at) {
            at = p;
            match t.kind(p) {
                K::Closure | K::MoveClosure | K::Fn => return Exit::Closure,
                K::Defer => return Exit::Defer,
                K::Block
                    if self.walk.shorthand_blocks.contains_key(&p)
                        || self.walk.closure_ret.contains_key(&p) =>
                {
                    return Exit::Closure;
                }
                K::Labeled => {
                    if let Some(tok) = t.token(t.child(p, 0)) {
                        let id = self.tokens.get_identifier(tok);
                        if label == Some(id) {
                            if let Some(loop_node) = self.loop_of_body_label(p) {
                                return Exit::To(loop_node);
                            }
                            return Exit::To(p);
                        }
                        seen.push(id);
                    }
                }
                _ if self.is_breakable_form(p) => {
                    if label.is_none() && self.is_loop(p) {
                        return Exit::To(p);
                    }
                    if let Some(kw) = self.control_keyword_label(p) {
                        if label == Some(kw) {
                            if has_value
                                && t.builtin_form(p) == Some(BuiltinForm::If)
                                && !self.is_value_if(p)
                            {
                                fallback_stmt_if.get_or_insert(p);
                            } else {
                                return Exit::To(p);
                            }
                        }
                        seen.push(kw);
                    }
                }
                _ => {}
            }
        }
        if let Some(fb) = fallback_stmt_if {
            return Exit::To(fb);
        }
        Exit::Nowhere(seen)
    }

    /// The problem of an exit that goes nowhere.
    fn bad_exit(&mut self, n: NodeId, what: &'static str, label: Option<IdentifierId>, exit: Exit) -> Visit {
        let label_node = self.tree.child(n, 0);
        let ids = self.s.stores.identifiers();
        match (exit, label) {
            (Exit::Closure, _) => {
                let help = format!("a closure's body is not part of the loop around it: `{what}` can't leave it; return a value and test it after the call");
                self.report(n, Problem::OutsideLoop(what).help(help))
            }
            (Exit::Defer, _) => {
                let help = format!("the enclosing scope is already exiting; `{what}` cannot leave a `defer` (loops and labeled blocks inside `defer` may still use `{what}` locally)");
                self.report(n, Problem::DeferEscape(what).help(help))
            }
            (Exit::Block, Some(id)) => {
                let name = ids.get(id).to_string();
                let help = format!("`continue` starts a loop's next turn; leave the block with `break@{name}`");
                self.report(n, Problem::ContinueBlock(name).help(help))
            }
            (Exit::Nowhere(seen), Some(id)) => {
                let name = ids.get(id).to_string();
                let suggestion = suggest(&name, seen.iter().map(|&s| ids.get(s)));
                let help = "label a block (`while c outer@{ }`, `for x in xs outer@{ }`, `done@{ }`) or target a keyword (`break@while`, `break@for`, `break@if`, `break@match`)";
                self.report(label_node, Problem::UnknownLabel { name, suggestion }.help(help))
            }
            (_, None) => {
                let help = format!("`{what}` is written inside `for` or `while`; a labeled block (`done@ {{ }}`) is left with `break@done`");
                self.report(n, Problem::OutsideLoop(what).help(help))
            }
            (Exit::To(_), Some(_)) => Visit::Error,
        }
    }

    /// `break`, `break v`, `break@l v`: it has type `never`; its value is the loop's (read by the loop).
    pub(super) fn break_(&mut self, n: NodeId) -> Visit {
        let label = self.tree.child(n, 0);
        let label = (self.tree.kind(label) != K::None)
            .then(|| self.tree.token(label).map(|at| self.tokens.get_identifier(at)))
            .flatten();
        let has_value = self.tree.kind(self.tree.child(n, 1)) != K::None;
        match self.exit(n, label, has_value) {
            Exit::To(target) => {
                self.walk.breaks.entry(target).or_default().push(n);
                Visit::Done(self.never())
            }
            exit => self.bad_exit(n, "break", label, exit),
        }
    }

    /// `continue`, `continue@l`: a loop's next turn.
    pub(super) fn continue_(&mut self, n: NodeId) -> Visit {
        let label = self.tree.child(n, 0);
        let label = (self.tree.kind(label) != K::None)
            .then(|| self.tree.token(label).map(|at| self.tokens.get_identifier(at)))
            .flatten();
        match self.exit(n, label, false) {
            Exit::To(target) if !self.is_loop(target) => self.bad_exit(n, "continue", label, Exit::Block),
            Exit::To(_) => Visit::Done(self.never()),
            exit => self.bad_exit(n, "continue", label, exit),
        }
    }

    /// Whether a `return` at `n` targeting `owner` (closure / inline `fn`, or `None` for the enclosing function)
    /// would escape across a `K::Defer` boundary.
    pub(super) fn return_escapes_defer(&mut self, n: NodeId, owner: Option<NodeId>) -> bool {
        let mut at = n;
        while let Some(p) = self.parent(at) {
            if Some(p) == owner {
                return false;
            }
            if self.tree.kind(p) == K::Defer {
                return true;
            }
            at = p;
        }
        false
    }

    /// Collects the valid Kotlin-style `return@label` targets directly belonging to a closure / inline `fn` node `c`:
    /// its explicit label (`work@{ |x| ... }`), its enclosing call's callee name (`apply(x) { return@apply ... }`,
    /// `xs.map { return@map ... }`), and the keyword labels `@fn` (and `@closure` for closures).
    fn closure_return_labels(&mut self, c: NodeId) -> SmallVec<[IdentifierId; 4]> {
        let mut labels = SmallVec::<[IdentifierId; 4]>::new();
        let mut cur = c;
        while let Some(p) = self.parent(cur) {
            match self.tree.kind(p) {
                K::MoveClosure | K::Paren => cur = p,
                K::Labeled => {
                    if let Some(tok) = self.tree.token(self.tree.child(p, 0)) {
                        labels.push(self.tokens.get_identifier(tok));
                    }
                    cur = p;
                }
                K::NamedArg => cur = p,
                K::Call => {
                    let callee = self.tree.child(p, 0);
                    if callee != cur {
                        let name_node = match self.tree.kind(callee) {
                            K::Name => Some(callee),
                            K::Member => Some(self.tree.child(callee, 1)),
                            _ => None,
                        };
                        if let Some(nn) = name_node
                            && let Some(tok) = self.tree.token(nn)
                        {
                            let id = self.tokens.get_identifier(tok);
                            if !labels.contains(&id) {
                                labels.push(id);
                            }
                        }
                    }
                    break;
                }
                _ => break,
            }
        }
        if !labels.contains(&self.s.common.fn_) {
            labels.push(self.s.common.fn_);
        }
        if self.tree.kind(c) != K::Fn && !labels.contains(&self.s.common.closure) {
            labels.push(self.s.common.closure);
        }
        labels
    }

    /// Validates a Kotlin-style qualified `return@label [v]` against its enclosing closure or function.
    /// Returns `None` when valid, or `Some(Visit::Error)` after reporting a diagnostic.
    pub(super) fn check_return_label(&mut self, n: NodeId, label_node: NodeId, owner: Option<NodeId>) -> Option<Visit> {
        let tok = self.tree.token(label_node)?;
        let label_id = self.tokens.get_identifier(tok);
        let ids = self.s.stores.identifiers();
        match owner {
            Some(c) => {
                let valid = self.closure_return_labels(c);
                if valid.contains(&label_id) {
                    return None;
                }
                // Check if `label_id` names an outer closure or the enclosing function (non-local return across closure).
                let mut is_outer = self.s.entities.get(self.me).name == Some(label_id);
                if !is_outer {
                    let mut at = c;
                    while let Some(p) = self.parent(at) {
                        at = p;
                        if matches!(self.tree.kind(p), K::Closure | K::MoveClosure | K::Fn)
                            && self.closure_return_labels(p).contains(&label_id)
                        {
                            is_outer = true;
                            break;
                        }
                    }
                }
                let name = ids.get(label_id).to_string();
                if is_outer {
                    let local_hint = valid.first().map(|&id| ids.get(id)).unwrap_or("fn");
                    let help = format!(
                        "a closure cannot return directly to outer `{name}` across a closure boundary; use `return@{local_hint}` or `return` to return from this closure"
                    );
                    return Some(self.report(n, Problem::OutsideLoop("return").help(help)));
                }
                let suggestion = suggest(&name, valid.iter().map(|&s| ids.get(s)));
                let help = "qualify `return@label` with this closure's label (`work@{ |x| return@work x }`), enclosing call (`apply(x) { return@apply x }`), or `return@fn`";
                Some(self.report(label_node, Problem::UnknownLabel { name, suggestion }.help(help)))
            }
            None => {
                let mut valid = SmallVec::<[IdentifierId; 2]>::new();
                if let Some(fn_name) = self.s.entities.get(self.me).name {
                    valid.push(fn_name);
                }
                if !valid.contains(&self.s.common.fn_) {
                    valid.push(self.s.common.fn_);
                }
                if valid.contains(&label_id) {
                    return None;
                }
                let name = ids.get(label_id).to_string();
                let suggestion = suggest(&name, valid.iter().map(|&s| ids.get(s)));
                let help = "qualify `return@label` with this function's name or `return@fn`";
                Some(self.report(label_node, Problem::UnknownLabel { name, suggestion }.help(help)))
            }
        }
    }

    /// The `break` values that leave `target`: `(break, value)`, the value none for a bare `break`. Their mix is an
    /// error: every `break` of a loop gives a value or none does.
    pub(super) fn break_values(&mut self, target: NodeId) -> Result<SmallVec<[(NodeId, Option<Val>); 4]>, Visit> {
        let breaks = self.walk.breaks.get(&target).cloned().unwrap_or_default();
        let mut values: SmallVec<[(NodeId, Option<Val>); 4]> = SmallVec::new();
        for b in breaks {
            let v = self.tree.child(b, 1);
            if self.tree.kind(v) == K::None {
                values.push((b, None));
            } else {
                values.push((v, Some(self.value(v)?)));
            }
        }
        let with = values.iter().filter(|(_, v): &&(NodeId, Option<Val>)| v.is_some()).count();
        if with != 0 && with != values.len() {
            let help = "a loop gives one kind of value: write `break v` everywhere, or `break` everywhere";
            return Err(self.report(target, Problem::BreakValues.help(help)));
        }
        Ok(values)
    }

    /// What a loop gives (section 38): `for { }` the type of its `break` values (`never` with no `break`); `for` with a
    /// header and `while` can also run out, so with `break v` they give `Option(T)`, else `()`.
    pub(super) fn loop_value(&mut self, n: NodeId, form: BuiltinForm) -> Visit {
        // nothing takes the body's last value, so whatever is still undecided in it is decided here (`Box.new(1)`)
        if let Some(body) = self.tree.nodes(n).last()
            && self.tree.kind(body) == K::Block
            && let Err(v) = self.settle_block_statements(body, true)
        {
            return v;
        }
        let values = match self.break_values(n) {
            Ok(v) => v,
            Err(v) => return v,
        };
        let valued = values.iter().any(|(_, v)| v.is_some());
        if form == BuiltinForm::Loop {
            if values.is_empty() {
                return Visit::Done(self.never());
            }
            if !valued {
                return Visit::Done(self.unit());
            }
            return match self.join(&values) {
                Ok(t) => Visit::Done(t),
                Err(v) => v,
            };
        }
        if !valued {
            return Visit::Done(self.unit());
        }
        let t = match self.join(&values) {
            Ok(t) => t,
            Err(v) => return v,
        };
        match self.option_of(n, t) {
            Ok(t) => Visit::Done(t),
            Err(v) => v,
        }
    }

    /// `Option(t)`, through the library's `@compiler(Option)`.
    pub(super) fn option_of(&mut self, n: NodeId, t: TypeId) -> Result<TypeId, Visit> {
        match self.s.well_known.option {
            Some(e) => Ok(self.s.types.intern(Type::Nominal { entity: e, args: Box::new([CtValue::Type(t)]) })),
            None => self.problem(n, Problem::NoDefault("Option")),
        }
    }

    /// `name@ stmt` or `name@{ ... }`: a labeled loop gives what the loop gives; a loop's body-attached label
    /// (`while c name@{ ... }`) settles its body statements and forwards `break@name` to the loop; a standalone
    /// labeled block joins its `break` values with its last expression.
    pub(super) fn labeled(&mut self, n: NodeId) -> Visit {
        let stmt = self.tree.child(n, 1);
        if self.tree.kind(stmt) != K::Block {
            if matches!(self.tree.kind(stmt), K::Closure | K::MoveClosure | K::Fn)
                && self.side.state(stmt) == NodeState::Soft
            {
                return Visit::Soft;
            }
            return match self.value(stmt) {
                Ok(Val::Typed(t)) => Visit::Done(t),
                Ok(_) => Visit::Done(self.unit()),
                Err(v) => v,
            };
        }
        if self.loop_of_body_label(n).is_some() {
            if let Err(v) = self.settle_block_statements(stmt, true) {
                return v;
            }
            return Visit::Done(self.unit());
        }
        let mut values = match self.break_values(n) {
            Ok(v) => v,
            Err(v) => return v,
        };
        match self.branch_value(stmt) {
            Ok(v) => values.push((self.tree.nodes(stmt).last().unwrap_or(stmt), v)),
            Err(v) => return v,
        }
        match self.join(&values) {
            Ok(t) => Visit::Done(t),
            Err(v) => v,
        }
    }

    /// `unsafe { ... }`: its block's value.
    pub(super) fn unsafe_(&mut self, n: NodeId) -> Visit {
        let block = self.tree.contained(n);
        let last = self.tree.nodes(block).last();
        match self.branch_value(block) {
            Ok(Some(v)) => match self.settle(last.unwrap_or(block), v) {
                Ok(t) => Visit::Done(t),
                Err(v) => v,
            },
            Ok(None) => Visit::Done(self.unit()),
            Err(v) => v,
        }
    }

    /// `x is p`, `x !is p`: a `bool`, once its pattern is checked against `x`. A bare new name matches everything.
    pub(super) fn is(&mut self, n: NodeId) -> Visit {
        let root = self.tree.child(n, 1);
        match self.side.state(root) {
            NodeState::Deferred | NodeState::Unvisited | NodeState::Skipped => return Visit::Blocked,
            NodeState::Poison => return Visit::Error,
            _ => {}
        }
        if self.tree.kind(root) == K::PatBind {
            let name = self.text(self.tree.child(root, 1));
            let help = format!("a test of a shape binds its parts: `x is .some({name})`");
            let p = Problem::IsMatchesAll(name).help(help);
            let p = match self.tree.token(n) {
                Some(op) if self.tree.kind(n) == K::Is => {
                    p.fixed(crate::report::replace(self.tokens, op, "==", "compare with `==`".into()))
                }
                _ => p,
            };
            return self.report(root, p);
        }
        match self.default_type(DefaultType::Bool) {
            Ok(b) => Visit::Done(b),
            Err(v) => v,
        }
    }

    /// `.some(x) := value else { ... }`: once the pattern and the value are checked, the block must leave.
    pub(super) fn let_else(&mut self, n: NodeId) -> Visit {
        let (pattern, block) = (self.tree.child(n, 0), self.tree.child(n, 2));
        for part in [pattern, block] {
            match self.side.state(part) {
                NodeState::Deferred | NodeState::Unvisited => return Visit::Blocked,
                NodeState::Poison => return Visit::Error,
                _ => {}
            }
        }
        // whether a call leaves (`panic`) is its type's to say
        let statements: SmallVec<[NodeId; 4]> = self.tree.nodes(block).collect();
        for s in statements {
            match self.side.state(s) {
                NodeState::Deferred | NodeState::Unvisited => return Visit::Blocked,
                NodeState::Soft => {
                    if let Ok(v) = self.value(s)
                        && let Err(visit) = self.settle(s, v)
                    {
                        return visit;
                    }
                }
                _ => {}
            }
        }
        if self.completes(&self.side, block) {
            let expected = "a block that leaves (`return`, `break`, `continue` or `panic`)".into();
            return self.report(block, Problem::Mismatch { expected, found: "one that goes on".into() });
        }
        Visit::Done(self.unit())
    }

    /// After an `is` test's pattern is checked: where each of its bindings may be read.
    pub(super) fn is_scopes(&mut self, root: NodeId) {
        let Some(test) = self.parent(root) else { return };
        let negated = match self.tree.kind(test) {
            K::Is => false,
            K::NotIs => true,
            _ => return,
        };
        let mut ranges = SmallVec::<[(u32, u32); 2]>::new();
        self.held_in(test, !negated, &mut ranges);
        let guard = negated.then(|| self.held_after(test)).flatten();
        for i in first(self.tree, root).index()..=root.index() {
            let b = NodeId::new(i as i32);
            if self.is_binding(b) {
                self.walk.is_scopes.insert(b, (ranges.clone(), negated, guard));
            }
        }
    }

    /// The code after the `if` a `!is` test `test` guards, when its block leaves: the rest of the block the `if` is a
    /// statement of (or the value of a declaration of). With the call that has to be of `never` when that is what leaves.
    fn held_after(&mut self, test: NodeId) -> Option<((u32, u32), Option<NodeId>)> {
        let t = self.tree;
        let mut c = test;
        let form = loop {
            let p = self.parent(c)?;
            match t.kind(p) {
                K::Paren => {}
                K::Binary if t.token(p).is_some_and(|at| self.tokens.get_identifier(at) == self.s.common.or_or) => {}
                K::Form
                    if matches!(t.builtin_form(p), Some(BuiltinForm::If | BuiltinForm::CtIf))
                        && t.nodes(p).next() == Some(c) =>
                {
                    break p;
                }
                _ => return None,
            }
            c = p;
        };
        let last = t.nodes(t.nodes(form).nth(1)?).last()?;
        let call = match t.kind(last) {
            K::Return | K::Break | K::Continue => None,
            K::Call => Some(last),
            _ => return None,
        };
        let mut statement = form;
        let mut block = self.parent(statement)?;
        if t.kind(block) == K::Var {
            statement = block;
            block = self.parent(statement)?;
        }
        (t.kind(block) == K::Block).then_some(((statement.index() as u32 + 1, block.index() as u32), call))
    }

    /// The code that runs only when `c` is `truth`: the right of `&&` (`||` for false), and the block of the `if` or
    /// `while` it is the condition of (an `if`'s `else` branches for false). Not through `!`.
    fn held_in(&mut self, c: NodeId, truth: bool, out: &mut SmallVec<[(u32, u32); 2]>) {
        let t = self.tree;
        let subtree = |n: NodeId| (first(t, n).index() as u32, n.index() as u32);
        let op = if truth { self.s.common.and_and } else { self.s.common.or_or };
        let mut c = c;
        while let Some(p) = self.parent(c) {
            match t.kind(p) {
                K::Paren => {}
                K::Binary if t.token(p).is_some_and(|at| self.tokens.get_identifier(at) == op) => {
                    if t.child(p, 0) == c {
                        out.push(subtree(t.child(p, 1)));
                    }
                }
                K::Form => {
                    let captures: SmallVec<[NodeId; 4]> = t.nodes(p).collect();
                    if captures.first() != Some(&c) {
                        return;
                    }
                    match (t.builtin_form(p), truth) {
                        (Some(BuiltinForm::If | BuiltinForm::CtIf | BuiltinForm::ElseIf), true) => {
                            out.push(subtree(captures[1]));
                        }
                        (Some(BuiltinForm::While), true) => {
                            if let Some(&body) = captures.last() {
                                out.push(subtree(body));
                            }
                        }
                        (Some(BuiltinForm::If | BuiltinForm::CtIf), false) => {
                            for &rest in &captures[2..] {
                                if t.kind(rest) != K::None {
                                    out.push(subtree(rest));
                                }
                            }
                        }
                        // `else if x !is p { }`: the arms after it and the last `else`
                        (Some(BuiltinForm::ElseIf), false) => {
                            let Some(list) = self.parent(p) else { return };
                            let Some(chain) = self.parent(list) else { return };
                            for arm in t.nodes(list).filter(|&a| a.index() > p.index()) {
                                out.push(subtree(arm));
                            }
                            let last = t.child(chain, 3);
                            if t.kind(last) != K::None {
                                out.push(subtree(last));
                            }
                        }
                        _ => {}
                    }
                    return;
                }
                _ => return,
            }
            c = p;
        }
    }
}
