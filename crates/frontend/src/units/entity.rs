//! Entities (frontend-arch.md sections 2 and 12.5): the declarations others reach by name. A file's `DeclareTask` makes
//! one per top-level declaration and puts its name in the file's scope (`names::scope`). Each is a unit with its own
//! stages (`EntityStage`), from `Declared` (its name and kind known) to `Runnable`.

use std::sync::OnceLock;

use dark_lang_adt::map::AppendVec;
use dark_lang_common::index::Index;
use dark_lang_common::value_store::IdentifierId;

use crate::ids::{EntityId, FileId};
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
    /// package: an import never, since there is no re-export.
    pub fn visible_from(&self, same_package: bool) -> bool {
        !matches!(self.kind, EntityKind::Import(_))
            && match self.visibility {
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
    /// Each one's header, set once by its `HeaderTask` (its `Header` stage says it is there).
    headers: AppendVec<OnceLock<Header>>,
    /// Each type's layout, set once by its `SizeTask` (its `Sized` stage).
    layouts: AppendVec<OnceLock<Layout>>,
}

impl Entities {
    pub(crate) fn push(&self, id: EntityId, entity: Entity) {
        let index = self.all.push(entity);
        self.headers.push(OnceLock::new());
        self.layouts.push(OnceLock::new());
        assert_eq!(
            index,
            id.index(),
            "entities and their units are added together"
        );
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

    pub fn len(&self) -> usize {
        self.all.count()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}
