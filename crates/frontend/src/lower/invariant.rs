//! Where a function that writes a field of an `@invariant` struct shows the invariant again (`dil/src/doc/verification.md`, section 6).
//!
//! A write may leave the struct broken, so that two fields can change one after the other. The invariant is asserted again before the
//! whole value is used (passed, stored, returned, dropped) and, for a value the caller keeps, at every return. A function that writes a
//! type's invariant fields assumes nothing about that type. A write through a projection, a pointer or a global is asserted at once, as
//! nothing here follows that place. With safety checks off nothing is asserted, so no invariant is assumed at all.

use dark_lang_adt::map::{FastMap, FastSet};
use dark_lang_common::value_store::IdentifierId;
use dark_lang_dil::builder::prelude::*;
use smallvec::SmallVec;

use super::{FnCx, Lowerer, Slot};
use crate::desugar::core::{Arg, CoreId, DropTarget, DynSource, Kind, Place, Root};
use crate::ids::{EntityId, TypeId};
use crate::syntax::NodeId;
use crate::types::header::{Header, InvariantTerm, Mode};
use crate::types::ty::Type;

/// An invariant struct this function writes into: `root.prefix`.
struct Site {
    root: Root,
    root_ty: TypeId,
    prefix: SmallVec<[IdentifierId; 2]>,
    entity: EntityId,
}

#[derive(Default)]
pub(crate) struct Restore {
    sites: Vec<Site>,
    /// Sites asserted before a node is lowered: it uses the whole value.
    before: FastMap<u32, SmallVec<[usize; 1]>>,
    /// Sites asserted after a node is lowered: it wrote a place that isn't followed.
    after: FastMap<u32, SmallVec<[usize; 1]>>,
    /// Sites in a parameter the caller keeps: asserted at every return.
    exit: SmallVec<[usize; 2]>,
    /// The structs written here: their invariants are not assumed.
    pub(super) written: SmallVec<[EntityId; 2]>,
    /// The pointer expression of an `after` site, with the address it came to.
    pub(super) watch: Option<(CoreId, Option<Value>)>,
    /// The `after` node being lowered.
    running: Option<CoreId>,
}

impl Restore {
    pub(super) fn has_before(&self, id: CoreId) -> bool {
        !self.before.is_empty() && self.before.contains_key(&id.0)
    }

    pub(super) fn has_after(&self, id: CoreId) -> bool {
        !self.after.is_empty() && self.running != Some(id) && self.after.contains_key(&id.0)
    }
}

impl<'a> FnCx<'a> {
    /// Finds this body's writes to invariant fields, and where each is shown again. Once per body.
    pub(super) fn find_restores(&mut self, lw: &mut Lowerer, at: NodeId) -> Result<(), String> {
        if self.restore.is_some() {
            return Ok(());
        }
        let mut found = Restore::default();
        if self.s.build.safety_checks {
            let core = self.core;
            // each written place, with the node that writes it
            let mut writes: SmallVec<[(CoreId, Place); 4]> = SmallVec::new();
            for (i, node) in core.nodes.iter().enumerate() {
                let id = CoreId(i as u32);
                match &node.kind {
                    Kind::Assign { place, .. } => writes.push((id, *place)),
                    _ => {
                        for (arg, mode) in self.call_places(&node.kind) {
                            if !matches!(mode, Some(Mode::In | Mode::Default)) {
                                writes.push((id, arg));
                            }
                        }
                    }
                }
            }
            // a key path may name any field, so the struct it writes into is asserted at once
            for (i, node) in core.nodes.iter().enumerate() {
                let Kind::KeyPathSet { place, .. } = node.kind else {
                    continue;
                };
                let root_ty = self.concrete(place.ty);
                let mut prefix: SmallVec<[IdentifierId; 2]> = core.fields(place.fields).into();
                let mut ty = Some(root_ty);
                for &name in &prefix {
                    ty = ty.and_then(|ty| self.member_type(ty, name));
                }
                let Some(ty) = ty else {
                    continue;
                };
                let mut reached = Vec::new();
                self.keyed_sites(place.root, root_ty, ty, &mut prefix, &mut reached);
                for site in reached {
                    if !found.written.contains(&site.entity) {
                        found.written.push(site.entity);
                    }
                    push_once(found.after.entry(i as u32).or_default(), found.sites.len());
                    found.sites.push(site);
                }
            }
            for &(id, place) in &writes {
                let Some(site) = self.written_site(&place) else {
                    continue;
                };
                if !found.written.contains(&site.entity) {
                    found.written.push(site.entity);
                }
                let followed = matches!(site.root, Root::Local(_) | Root::Param(_));
                let n = found.sites.iter().position(|s| followed && same_place(s, &site)).unwrap_or(found.sites.len());
                if n == found.sites.len() {
                    if let Root::Param(p) = site.root
                        && self.param_by_ptr(p)
                    {
                        found.exit.push(n);
                    }
                    found.sites.push(site);
                }
                if !followed {
                    push_once(found.after.entry(id.0).or_default(), n);
                }
            }
            if !found.sites.is_empty() {
                self.find_uses(lw, at, &mut found)?;
            }
        }
        self.restore = Some(Box::new(found));
        Ok(())
    }

    /// The nodes that use a written struct whole.
    fn find_uses(&mut self, lw: &mut Lowerer, at: NodeId, found: &mut Restore) -> Result<(), String> {
        let core = self.core;
        // a node only a field is read from is no use of the whole
        let bases: FastSet<u32> = core
            .nodes
            .iter()
            .filter_map(|n| match n.kind {
                Kind::Field { base, .. } => Some(base.0),
                _ => None,
            })
            .collect();
        for (i, node) in core.nodes.iter().enumerate() {
            let id = CoreId(i as u32);
            for (n, site) in found.sites.iter().enumerate() {
                if !matches!(site.root, Root::Local(_) | Root::Param(_)) {
                    continue;
                }
                let holds = |root: Root, fields: &[IdentifierId]| root == site.root && site.prefix.starts_with(fields);
                let used = match &node.kind {
                    Kind::Drop { target: DropTarget::Local(l), ty } => {
                        holds(Root::Local(*l), &[]) && self.invariant_needs_drop(lw, at, *ty)?
                    }
                    Kind::Drop { target: DropTarget::Param(p), ty } => {
                        holds(Root::Param(*p), &[]) && self.invariant_needs_drop(lw, at, *ty)?
                    }
                    // overwriting drops the old value, whose drop reads it
                    Kind::Assign { place, value } => {
                        holds(place.root, core.fields(place.fields)) && {
                            let ty = core.node(*value).ty;
                            self.invariant_needs_drop(lw, at, ty)?
                        }
                    }
                    Kind::Yield(_) => found.exit.contains(&n),
                    Kind::MakeDyn { source: DynSource::Place(p), .. } => holds(p.root, core.fields(p.fields)),
                    kind => {
                        self.node_place(id).is_some_and(|(root, path)| !bases.contains(&id.0) && holds(root, &path))
                            || self.call_places(kind).iter().any(|&(p, mode)| {
                                // an `out` argument has no value yet
                                mode != Some(Mode::Out) && holds(p.root, core.fields(p.fields))
                            })
                    }
                };
                if used {
                    push_once(found.before.entry(id.0).or_default(), n);
                }
            }
        }
        Ok(())
    }

    fn invariant_needs_drop(&mut self, lw: &mut Lowerer, at: NodeId, ty: TypeId) -> Result<bool, String> {
        let ty = self.concrete(ty);
        match crate::types::layout::needs_drop_of_ty(self.s, self.stages, ty) {
            Ok(yes) => Ok(yes),
            // asked again when the layout is known
            Err(_) => Ok(self.ir(lw, at, ty)?.is_some()),
        }
    }

    /// The places a call takes, each with the parameter's mode where the callee is known.
    fn call_places(&self, kind: &Kind) -> SmallVec<[(Place, Option<Mode>); 2]> {
        let (f, args) = match kind {
            Kind::Call { f, args } => (Some(*f), *args),
            Kind::IndirectCall { args, .. } | Kind::DynCall { args, .. } | Kind::CallClosure { args, .. } => (None, *args),
            Kind::MakeClosure { captures, .. } => (None, *captures),
            _ => return SmallVec::new(),
        };
        let params = f.and_then(|f| match self.s.entities.header(f) {
            Some(Header::Function(h)) => Some(&h.params),
            _ => None,
        });
        self.core
            .args(args)
            .iter()
            .enumerate()
            .filter_map(|(i, a)| match a {
                Arg::Place(p) => Some((*p, params.and_then(|ps| ps.get(i)).map(|p| p.mode))),
                _ => None,
            })
            .collect()
    }

    /// The variable and fields a node reads, when it is a place.
    fn node_place(&self, id: CoreId) -> Option<(Root, SmallVec<[IdentifierId; 2]>)> {
        match &self.core.node(id).kind {
            Kind::Local(l) => Some((Root::Local(*l), SmallVec::new())),
            Kind::Param(p) => Some((Root::Param(*p), SmallVec::new())),
            Kind::Field { base, name } => {
                let (root, mut path) = self.node_place(*base)?;
                path.push(*name);
                Some((root, path))
            }
            _ => None,
        }
    }

    /// The invariant struct `place` writes a named field of, if it does.
    fn written_site(&self, place: &Place) -> Option<Site> {
        let fields = self.core.fields(place.fields);
        let (&last, prefix) = fields.split_last()?;
        let root_ty = self.concrete(place.ty);
        let mut ty = root_ty;
        for &name in prefix {
            ty = self.member_type(ty, name)?;
        }
        let (entity, h, _) = self.record(ty)?;
        let named = |t: &InvariantTerm| matches!(t, InvariantTerm::Field(f) | InvariantTerm::FieldLen(f) if *f == last);
        h.invariants.iter().any(|i| named(&i.lhs) || named(&i.rhs)).then(|| Site {
            root: place.root,
            root_ty,
            prefix: prefix.into(),
            entity,
        })
    }

    /// The invariant structs held by value in `ty` (at `root.prefix`): any of them is one a key path may write into.
    fn keyed_sites(
        &self,
        root: Root,
        root_ty: TypeId,
        ty: TypeId,
        prefix: &mut SmallVec<[IdentifierId; 2]>,
        out: &mut Vec<Site>,
    ) {
        if let Type::Tuple { elems, names } = self.s.types.get(ty) {
            // a tuple with unnamed elements has no member names to follow
            for (&name, &elem) in names.iter().zip(elems.iter()) {
                prefix.push(name);
                self.keyed_sites(root, root_ty, self.concrete(elem), prefix, out);
                prefix.pop();
            }
            return;
        }
        let Some((entity, h, args)) = self.record(ty) else {
            return;
        };
        if !h.invariants.is_empty() {
            out.push(Site { root, root_ty, prefix: prefix.clone(), entity });
        }
        let Ok(fields) = self.s.resolve_record_fields_cached(self.stages, entity, args, h) else {
            return;
        };
        for field in fields.iter().filter(|f| !f.compile_time) {
            let fty = self.concrete(crate::types::subst::subst(self.s, field.ty, entity, args));
            prefix.push(field.name);
            self.keyed_sites(root, root_ty, fty, prefix, out);
            prefix.pop();
        }
    }

    /// The type of the member `name` of a struct or a tuple.
    fn member_type(&self, ty: TypeId, name: IdentifierId) -> Option<TypeId> {
        if let Type::Tuple { elems, names } = self.s.types.get(ty) {
            let at = names
                .iter()
                .position(|&n| n == name)
                .or_else(|| self.s.stores.identifiers().get(name).parse().ok())?;
            return elems.get(at).map(|&t| self.concrete(t));
        }
        let (entity, h, args) = self.record(ty)?;
        let fields = self.s.resolve_record_fields_cached(self.stages, entity, args, h).ok()?;
        let field = fields.iter().find(|f| !f.compile_time && f.name == name)?;
        Some(self.concrete(crate::types::subst::subst(self.s, field.ty, entity, args)))
    }

    pub(super) fn assert_before(&mut self, lw: &mut Lowerer, b: &mut Builder, source: u32, at: NodeId, id: CoreId) -> Result<(), String> {
        let sites = self.restore.as_ref().and_then(|r| r.before.get(&id.0).cloned()).unwrap_or_default();
        self.assert_sites(lw, b, source, at, &sites)
    }

    pub(super) fn assert_at_exit(&mut self, lw: &mut Lowerer, b: &mut Builder, source: u32) -> Result<(), String> {
        let at = self.core.node(self.core.root).at;
        self.find_restores(lw, at)?;
        let sites = self.restore.as_ref().map(|r| r.exit.clone()).unwrap_or_default();
        self.assert_sites(lw, b, source, at, &sites)
    }

    /// Lowers a node that writes a place nothing follows, then asserts the invariant there.
    pub(super) fn lower_then_assert(
        &mut self,
        lw: &mut Lowerer,
        b: &mut Builder,
        source: u32,
        id: CoreId,
    ) -> Result<Option<Value>, String> {
        let core = self.core;
        let at = core.node(id).at;
        let sites = self.restore.as_ref().and_then(|r| r.after.get(&id.0).cloned()).unwrap_or_default();
        // the address is taken as the write computes it, so its expression runs once
        let expr = sites.iter().find_map(|&n| match self.restore.as_ref()?.sites[n].root {
            Root::Expr(e) => Some(e),
            _ => None,
        });
        let (mut running, mut watch) = (Some(id), expr.map(|e| (e, None)));
        self.swap_restore(&mut running, &mut watch);
        let value = self.lower(lw, b, source, id);
        self.swap_restore(&mut running, &mut watch);
        let value = value?;
        if b.is_terminated() {
            return Ok(value);
        }
        for n in sites {
            let site = &self.restore.as_ref().expect("found").sites[n];
            let base = match (site.root, watch) {
                (Root::Expr(e), Some((w, Some(ptr)))) if e == w => Some(ptr),
                (Root::Expr(_), _) => return Err(self.not_yet(at, "an `@invariant` field written through this place")),
                _ => None,
            };
            self.assert_site(lw, b, source, at, n, base)?;
        }
        Ok(value)
    }

    fn swap_restore(&mut self, running: &mut Option<CoreId>, watch: &mut Option<(CoreId, Option<Value>)>) {
        let r = self.restore.as_mut().expect("found");
        std::mem::swap(&mut r.running, running);
        std::mem::swap(&mut r.watch, watch);
    }

    fn assert_sites(&mut self, lw: &mut Lowerer, b: &mut Builder, source: u32, at: NodeId, sites: &[usize]) -> Result<(), String> {
        for &n in sites {
            if b.is_terminated() {
                break;
            }
            self.assert_site(lw, b, source, at, n, None)?;
        }
        Ok(())
    }

    /// Reads the struct of site `n` (from `base`, the root's address, when given) and asserts its invariant.
    fn assert_site(
        &mut self,
        lw: &mut Lowerer,
        b: &mut Builder,
        source: u32,
        at: NodeId,
        n: usize,
        base: Option<Value>,
    ) -> Result<(), String> {
        let site = &self.restore.as_ref().expect("found").sites[n];
        let (root, root_ty, prefix) = (site.root, site.root_ty, site.prefix.clone());
        let mut ty = root_ty;
        for &name in &prefix {
            ty = self.member_type(ty, name).ok_or_else(|| self.not_yet(at, "the member of an `@invariant` struct"))?;
        }
        let (entity, h, args) = self.record(ty).ok_or_else(|| self.not_yet(at, "an `@invariant` struct"))?;
        let ptr = match (base, root) {
            (Some(ptr), _) => Some(ptr),
            (None, Root::Global(g)) => Some(self.global_addr(lw, b, at, g)?),
            (None, Root::Local(l)) => match self.slots[l.0 as usize] {
                Slot::Ptr(ptr, _) => Some(ptr),
                _ => None,
            },
            (None, Root::Param(p)) if self.param_by_ptr(p) => self.params.get(p as usize).copied().flatten(),
            _ => None,
        };
        let value = match ptr {
            Some(ptr) => {
                let ptr = self.gep_field_offset(b, at, ptr, root_ty, &prefix)?;
                match self.ir(lw, at, ty)? {
                    Some(ir) => b.op("llvm.load").operand(ptr).result(ir).build().iter().next().copied(),
                    None => None,
                }
            }
            None => {
                let mut value = match root {
                    Root::Local(l) => self.read(b, l),
                    Root::Param(p) => self.params.get(p as usize).copied().flatten(),
                    _ => None,
                };
                let mut outer = root_ty;
                for &name in &prefix {
                    if !self.record(outer).is_some_and(|(_, h, _)| self.transparent(h)) {
                        value = value.map(|v| b.struct_extract(v, self.s.stores.identifiers().get(name)));
                    }
                    outer = self.member_type(outer, name).ok_or_else(|| self.not_yet(at, "a member"))?;
                }
                value
            }
        };
        // a local that holds nothing at run time, or isn't bound yet
        let Some(value) = value else {
            return Ok(());
        };
        let declared = self
            .s
            .resolve_record_fields_cached(self.stages, entity, args, h)
            .unwrap_or(std::borrow::Cow::Borrowed(&h.fields));
        let mut fields = SmallVec::<[(IdentifierId, TypeId, Value); 4]>::new();
        for inv in &h.invariants {
            for term in [&inv.lhs, &inv.rhs] {
                let (InvariantTerm::Field(name) | InvariantTerm::FieldLen(name)) = term else {
                    continue;
                };
                if fields.iter().any(|(f, _, _)| f == name) {
                    continue;
                }
                let Some(field) = declared.iter().find(|f| !f.compile_time && f.name == *name) else {
                    continue;
                };
                let fty = self.concrete(crate::types::subst::subst(self.s, field.ty, entity, args));
                if self.ir(lw, at, fty)?.is_none() {
                    continue;
                }
                let v = if self.transparent(h) {
                    value
                } else {
                    b.struct_extract(value, self.s.stores.identifiers().get(*name))
                };
                fields.push((*name, fty, v));
            }
        }
        self.locate(b, source, at);
        self.emit_struct_invariant_checks(b, h, &fields);
        Ok(())
    }
}

fn same_place(a: &Site, b: &Site) -> bool {
    a.root == b.root && a.prefix == b.prefix
}

fn push_once(sites: &mut SmallVec<[usize; 1]>, n: usize) {
    if !sites.contains(&n) {
        sites.push(n);
    }
}
