//! Entities (frontend-arch.md sections 2 and 12.5): the declarations others reach by name. A file's `DeclareTask` makes
//! one per top-level declaration and puts its name in the file's scope (`names::scope`). Each is a unit with its own
//! stages (`EntityStage`), from `Declared` (its name and kind known) to `Runnable`.

use std::sync::atomic::{AtomicBool, AtomicI32, Ordering};
use std::sync::OnceLock;

use dark_lang_adt::map::AppendVec;
use dark_lang_common::index::Index;
use dark_lang_common::value_store::IdentifierId;

use crate::comptime::value::CtValue;
use crate::ids::{EntityId, FileId, TypeId};
use crate::syntax::NodeId;
use crate::types::header::Header;
use crate::types::layout::Layout;

/// What a declaration is, known from its syntax alone: the value after `::` for a constant, `fn` and its flavour for a
/// function. A constant that is a type (`T :: A | B`) is still a `Constant` here; its header says it is a type.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum EntityKind {
    Function(Flavour),
    Struct,
    Enum,
    Union,
    Trait,
    /// `- :: @operator(.prefix, ...)`: an operator's declaration (section 22). An operator has one per fixity, so
    /// several share its name.
    Operator,
    /// `libc :: @library("c")`: a library whose functions `@import` declares (section 7).
    Library,
    /// An argument of an attribute or a directive that is computed (`findLib("ssl")` in `@library(...)`, section 3): its
    /// node is the expression; checked (`Body`), then run at compile time (`Runnable`), its value kept
    /// (`Session::comptime`).
    Comptime,
    /// A generic function made for some arguments (section 19): its body checked again with them (`Entities::instance_of`),
    /// so nothing in it is left open. Made by lowering when it reaches the function with them.
    Instance,
    /// `name :: value` of any other value.
    Constant,
    /// `name := value`, `name: T = value`: a global.
    Variable,
    /// `extend T { ... }`: no name; its members are its type's (section 20), not the module's.
    Extension,
    /// `use m.{x}`, `x :: use m.y`, `c :: use m`, `b :: use @compiler(b)`: a name that stands for another module's
    /// declaration or for a module. Visible only in its own file: there is no re-export.
    Import(Import),
}

/// What a function declaration's flavour makes it (section 7): how it is read and lowered.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Flavour {
    Plain,
    Ir,
    Syntax,
    Op,
    Trait,
    /// `fn.suffix`: a literal suffix (`ms :: fn.suffix(n: i64) -> Duration`, written `5ms`): a plain function a literal is
    /// given to.
    Suffix,
    /// `fn.prefix`: a string prefix (`sql :: fn.prefix(text: str) -> Query`, written `sql"select 1"`): a plain function a
    /// string is given to.
    Prefix,
    /// `fn.ident`: a patterned identifier resolver (`signedInt :: fn.ident("i", $bits: usize) -> type = SInt(bits)`).
    Ident,
    /// `fn.gpu`: a GPU-only function that may call `gpu.*` device intrinsics and other `fn.gpu` functions.
    Gpu,
}

/// What an import names, as far as its path says without looking into the module.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Import {
    /// `c :: use m`: the module, written `c.x`.
    Module(FileId),
    /// `use m.{x}`, `x :: use m.y`: the declaration `item` of the module `from`.
    Item { from: FileId, item: IdentifierId },
    /// `b :: use @compiler(b)`: a compiler binding (the compiler tree's).
    Compiler,
    /// The path names no module (reported when it was declared).
    Unresolved,
}

/// Who may use a name (section 6).
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
pub enum Visibility {
    /// `@private(file)`: its file.
    File,
    /// `@private`: its package.
    Package,
    Public,
}

#[derive(Clone, Copy, Debug)]
pub struct Entity {
    pub kind: EntityKind,
    /// None for an extension, and for a declaration named by a path (`fn.syntax :: @fn.flavour(...)` is a member of
    /// the `fn` family, not a name of the module).
    pub name: Option<IdentifierId>,
    pub file: FileId,
    /// Its declaration: a `Const`, `Var`, `Extend` node, or for an import of a `use` list, the item's name.
    pub node: NodeId,
    pub visibility: Visibility,
    /// A member of an extension (`extend T { f :: fn(self) ... }`): the extension. Its type's member, not the module's.
    pub owner: Option<EntityId>,
}

impl Entity {
    /// Whether another module may name it (`use`, a glob), `same_package` saying whether that module is in its
    /// package: `Import::Item` is visible when re-exported (`use.export` or public alias), while plain `use`
    /// imports (`Visibility::File`), compiler bindings, and module aliases stay private.
    pub fn visible_from(&self, same_package: bool) -> bool {
        if matches!(
            self.kind,
            EntityKind::Import(Import::Compiler | Import::Module(_) | Import::Unresolved)
        ) {
            return false;
        }
        match self.visibility {
            Visibility::Public => true,
            Visibility::Package => same_package,
            Visibility::File => false,
        }
    }
}

/// Every entity of the session, by id; appended while others read (the ids are the stage table's).
#[derive(Default)]
pub struct Entities {
    all: AppendVec<Entity>,
    /// Fast guard avoiding `DashMap` shard lock acquisition when no `Comptime` entities exist.
    has_computed: AtomicBool,
    /// Each computed argument's entity, by where it is written.
    computed: dark_lang_adt::map::ConcurrentMap<(FileId, NodeId), EntityId>,
    /// Implicit `Comptime` entities synthesized as VM fallbacks for `::` constants (fail quietly on lower error).
    implicit_comptime: dark_lang_adt::map::ConcurrentMap<EntityId, ()>,
    /// Anonymous inline `using struct { ... }` / `using union { ... }` entities, keyed by `(file, record_node)`.
    anon_records: dark_lang_adt::map::ConcurrentMap<(FileId, NodeId), EntityId>,
    anon_record_ids: dark_lang_adt::map::ConcurrentMap<EntityId, ()>,
    /// Each one's header, set once by its `HeaderTask` (its `Header` stage says it is there).
    headers: AppendVec<OnceLock<Header>>,
    /// Each type's layout, set once by its `SizeTask` (its `Sized` stage).
    layouts: AppendVec<OnceLock<Layout>>,
    /// Cached parameterless `Type::Nominal { entity, args: [] }` per `EntityId` (`-1` until first interned),
    /// eliminating repeated `TypeTable::intern` / `DashMap` locks across header folding and body checking.
    nominal_types: AppendVec<AtomicI32>,
    /// Explicit float type of a `Header::Constant` (e.g. `CA :: 1.5f` → `f32`), `-1` if untyped.
    const_types: AppendVec<AtomicI32>,
    /// Fast guard avoiding `DashMap` shard lock acquisition when no generic instances exist.
    has_instances: AtomicBool,
    /// Each instance's generic function and arguments, and each made instance by them.
    instances: dark_lang_adt::map::ConcurrentMap<EntityId, std::sync::Arc<InstanceOf>>,
    instance_by: dark_lang_adt::map::ConcurrentMap<InstanceOf, EntityId>,
    /// Instantiation call-site file for a generic instance (side-table, not part of `InstanceOf` identity),
    /// allowing trait/method lookup in monomorphized bodies to see external conformances on built-in/foreign types.
    instance_call_sites: dark_lang_adt::map::ConcurrentMap<EntityId, crate::ids::FileId>,
    /// Serializes `stages.add_entity()` + `self.push()` so parallel workers can create generic instances safely.
    create_lock: std::sync::Mutex<()>,
}

/// What an instance is: its generic function, the binders' types (one per parameter, none for one no binder takes),
/// sparse compile-time value binders (e.g. `...[$N]` inferred variadic counts), and its extension's arguments.
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub struct InstanceOf {
    pub f: EntityId,
    pub binders: Box<[Option<TypeId>]>,
    pub const_binders: Box<[(u16, CtValue)]>,
    pub ext: Box<[CtValue]>,
    /// For the instance of a `#run` inside the generic function `f` (not of `f` itself): the `#run`'s expression. It is
    /// computed once per instance of `f`, with that instance's binders, so it can read the function's `$` parameters.
    pub run: Option<crate::syntax::NodeId>,
}

impl Entities {
    pub(crate) fn push(&self, id: EntityId, entity: Entity) {
        if entity.kind == EntityKind::Comptime {
            self.computed.insert((entity.file, entity.node), id);
            self.has_computed.store(true, Ordering::Release);
        }
        let index = self.all.push(entity);
        self.headers.push(OnceLock::new());
        self.layouts.push(OnceLock::new());
        self.nominal_types.push(AtomicI32::new(-1));
        self.const_types.push(AtomicI32::new(-1));
        assert_eq!(
            index,
            id.index(),
            "entities and their units are added together"
        );
    }

    /// Returns the cached parameterless `Type::Nominal { entity: id, args: [] }`, interning once on first call.
    #[inline]
    pub fn nominal_type(&self, id: EntityId, types: &crate::types::ty::TypeTable) -> TypeId {
        let slot = &self.nominal_types[id.index()];
        let raw = slot.load(Ordering::Relaxed);
        if raw >= 0 {
            return TypeId::new(raw);
        }
        let ty = types.intern(crate::types::ty::Type::Nominal {
            entity: id,
            args: Box::new([]),
        });
        slot.store(ty.value(), Ordering::Relaxed);
        ty
    }

    /// The instance made for `of`, if it was made.
    #[inline]
    pub fn instance(&self, of: &InstanceOf) -> Option<EntityId> {
        if !self.has_instances.load(Ordering::Acquire) {
            return None;
        }
        self.instance_by.get(of).map(|e| *e)
    }

    /// Whether `e`'s body is a computed expression with no parameters of its own: a `#run` (or a computed attribute
    /// argument), or the instance of a `#run` that reads its function's `$` parameters.
    pub fn is_computed(&self, e: EntityId) -> bool {
        let entity = self.get(e);
        entity.kind == EntityKind::Comptime || self.instance_of(e).is_some_and(|of| of.run.is_some())
    }

    /// What the instance `e` is.
    #[inline]
    pub fn instance_of(&self, e: EntityId) -> Option<std::sync::Arc<InstanceOf>> {
        if !self.has_instances.load(Ordering::Acquire) || self.get(e).kind != EntityKind::Instance {
            return None;
        }
        self.instances.get(&e).map(|i| i.clone())
    }

    pub(crate) fn add_instance(&self, e: EntityId, of: InstanceOf) {
        self.instance_by.insert(of.clone(), e);
        self.instances.insert(e, std::sync::Arc::new(of));
        self.has_instances.store(true, Ordering::Release);
    }

    /// Records the call-site file that instantiated generic instance `e` (first caller wins).
    #[inline]
    pub fn set_instance_call_site(&self, e: EntityId, file: crate::ids::FileId) {
        self.instance_call_sites.entry(e).or_insert(file);
    }

    /// Returns the recorded call-site file for generic instance `e`, if any.
    #[inline]
    pub fn instance_call_site(&self, e: EntityId) -> Option<crate::ids::FileId> {
        if !self.has_instances.load(Ordering::Acquire) {
            return None;
        }
        self.instance_call_sites.get(&e).map(|r| *r)
    }

    /// Looks up or atomically creates a concrete generic `EntityKind::Instance` entity for `of`.
    /// Safe to call concurrently from parallel worker threads.
    pub(crate) fn get_or_create_instance(
        &self,
        stages: &crate::units::Stages,
        of: InstanceOf,
        template: Entity,
    ) -> EntityId {
        if let Some(e) = self.instance(&of) {
            return e;
        }
        let _guard = self.create_lock.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(e) = self.instance(&of) {
            return e;
        }
        let id = stages.add_entity();
        self.push(id, Entity { kind: EntityKind::Instance, ..template });
        self.add_instance(id, of);
        stages.advance(stages.key(crate::units::UnitId::Entity(id), crate::units::EntityStage::Declared));
        id
    }

    /// The instance of the `#run` written at `expr` inside the instance `enclosing` of a generic function: its entity,
    /// made on first use. Its binders are the function instance's, so what the expression reads of `$T` is known.
    pub(crate) fn get_or_create_run_instance(
        &self,
        stages: &crate::units::Stages,
        enclosing: &InstanceOf,
        expr: crate::syntax::NodeId,
    ) -> EntityId {
        let function = *self.get(enclosing.f);
        let of = InstanceOf { run: Some(expr), ..enclosing.clone() };
        let template = Entity { node: expr, ..function };
        self.get_or_create_instance(stages, of, template)
    }

    /// Creates or retrieves an `EntityKind::Comptime` entity for a `#run` expression (including one inside a `#code` quote).
    pub(crate) fn get_or_create_comptime(
        &self,
        stages: &crate::units::Stages,
        file: FileId,
        node: NodeId,
    ) -> EntityId {
        if let Some(e) = self.computed(file, node) {
            return e;
        }
        let _guard = self.create_lock.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(e) = self.computed(file, node) {
            return e;
        }
        let id = stages.add_entity();
        self.push(
            id,
            Entity {
                kind: EntityKind::Comptime,
                name: None,
                file,
                node,
                visibility: Visibility::File,
                owner: None,
            },
        );
        stages.advance(stages.key(crate::units::UnitId::Entity(id), crate::units::EntityStage::Declared));
        id
    }

    /// Creates or retrieves an anonymous `EntityKind::Struct` / `EntityKind::Union` entity
    /// for an inline `using struct { ... }` or `using union { ... }` field.
    pub(crate) fn get_or_create_anon_record(
        &self,
        stages: &crate::units::Stages,
        file: FileId,
        node: NodeId,
        kind: EntityKind,
        visibility: Visibility,
    ) -> EntityId {
        if let Some(e) = self.anon_records.get(&(file, node)).map(|r| *r) {
            return e;
        }
        let _guard = self.create_lock.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(e) = self.anon_records.get(&(file, node)).map(|r| *r) {
            return e;
        }
        let id = stages.add_entity();
        self.push(
            id,
            Entity {
                kind,
                name: None,
                file,
                node,
                visibility,
                owner: None,
            },
        );
        self.anon_records.insert((file, node), id);
        self.anon_record_ids.insert(id, ());
        stages.advance(stages.key(crate::units::UnitId::Entity(id), crate::units::EntityStage::Declared));
        id
    }

    #[inline]
    pub fn is_anon_record(&self, e: EntityId) -> bool {
        self.anon_record_ids.contains_key(&e)
    }

    /// Creates or retrieves an implicit `EntityKind::Comptime` entity for a `::` constant expression
    /// that fell back from `Folder` to the DIL VM.
    pub(crate) fn get_or_create_implicit_comptime(
        &self,
        stages: &crate::units::Stages,
        file: FileId,
        node: NodeId,
    ) -> EntityId {
        let id = self.get_or_create_comptime(stages, file, node);
        self.implicit_comptime.insert(id, ());
        id
    }

    /// Marks `id` (e.g. a `run_instance` synthesized for a local `::` constant) as an implicit comptime fallback.
    pub(crate) fn mark_implicit_comptime(&self, id: EntityId) {
        self.implicit_comptime.insert(id, ());
    }

    /// Whether `id` is an implicit comptime VM fallback synthesized for a `::` constant.
    #[inline]
    pub(crate) fn is_implicit_comptime(&self, id: EntityId) -> bool {
        self.implicit_comptime.contains_key(&id)
    }

    /// Whether any `Comptime` (`#run` / computed attribute arg) entity has been declared in this session.
    #[inline]
    pub fn has_computed(&self) -> bool {
        self.has_computed.load(Ordering::Acquire)
    }

    /// The computed argument written at `node` of `file` (an attribute's `findLib("ssl")`), if it is one.
    #[inline]
    pub fn computed(&self, file: FileId, node: NodeId) -> Option<EntityId> {
        if !self.has_computed.load(Ordering::Acquire) {
            return None;
        }
        self.computed.get(&(file, node)).map(|e| *e)
    }

    pub fn get(&self, id: EntityId) -> &Entity {
        self.all
            .get(id.index())
            .unwrap_or_else(|| panic!("{id} was never added"))
    }

    /// Its header, once made.
    pub fn header(&self, id: EntityId) -> Option<&Header> {
        self.headers.get(id.index()).and_then(OnceLock::get)
    }

    pub(crate) fn set_header(&self, id: EntityId, header: Header) {
        let slot = self.headers.get(id.index()).expect("an entity");
        if slot.set(header).is_err() {
            unreachable!("{id}'s header made twice");
        }
    }

    /// Its layout, once sized.
    pub fn layout(&self, id: EntityId) -> Option<&Layout> {
        self.layouts.get(id.index()).and_then(OnceLock::get)
    }

    pub(crate) fn set_layout(&self, id: EntityId, layout: Layout) {
        let slot = self.layouts.get(id.index()).expect("an entity");
        if slot.set(layout).is_err() {
            unreachable!("{id} sized twice");
        }
    }

    /// Explicit constant type recorded during header folding (e.g. `CA :: 1.5f` → `f32`).
    pub fn const_type(&self, id: EntityId) -> Option<TypeId> {
        let raw = self.const_types.get(id.index())?.load(Ordering::Acquire);
        (raw >= 0).then(|| TypeId::new(raw))
    }

    pub(crate) fn set_const_type(&self, id: EntityId, ty: TypeId) {
        if let Some(slot) = self.const_types.get(id.index()) {
            slot.store(ty.value(), Ordering::Release);
        }
    }

    pub fn len(&self) -> usize {
        self.all.count()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}
