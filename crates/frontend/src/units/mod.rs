pub mod entity;
pub mod stages;

use std::fmt;

use dark_lang_common::index::Index;

use crate::ids::{EntityId, FileId, PackageId};

pub use stages::Stages;

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug, Default)]
pub struct Gen(pub u32);

#[repr(u8)]
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub enum UnitKind {
    File,
    Entity,
    Package,
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub enum UnitId {
    File(FileId),
    Entity(EntityId),
    Package(PackageId),
}

impl UnitId {
    pub const fn kind(self) -> UnitKind {
        match self {
            UnitId::File(_) => UnitKind::File,
            UnitId::Entity(_) => UnitKind::Entity,
            UnitId::Package(_) => UnitKind::Package,
        }
    }

    fn raw(self) -> u32 {
        match self {
            UnitId::File(f) => f.as_unsigned(),
            UnitId::Entity(e) => e.as_unsigned(),
            UnitId::Package(p) => p.as_unsigned(),
        }
    }

    fn from_raw(kind: UnitKind, raw: u32) -> Self {
        let raw = raw as i32;
        match kind {
            UnitKind::File => UnitId::File(FileId::new(raw)),
            UnitKind::Entity => UnitId::Entity(EntityId::new(raw)),
            UnitKind::Package => UnitId::Package(PackageId::new(raw)),
        }
    }
}

impl fmt::Display for UnitId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            UnitId::File(x) => x.fmt(f),
            UnitId::Entity(x) => x.fmt(f),
            UnitId::Package(x) => x.fmt(f),
        }
    }
}

pub trait Stage: Copy + Into<u8> {
    const KIND: UnitKind;
    const LAST: Self;
}

macro_rules! stages {
    ($(#[$meta:meta])* $name:ident: $kind:ident { $($variant:ident),+ $(,)? }) => {
        $(#[$meta])*
        #[repr(u8)]
        #[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
        pub enum $name { $($variant),+ }

        impl $name {
            pub const NAMES: &'static [&'static str] = &[$(stringify!($variant)),+];
        }

        impl From<$name> for u8 {
            fn from(s: $name) -> u8 { s as u8 }
        }

        impl Stage for $name {
            const KIND: UnitKind = UnitKind::$kind;
            const LAST: Self = { let all = [$($name::$variant),+]; all[all.len() - 1] };
        }
    };
}

stages!(FileStage: File { Found, Lexed, Grammar, Parsed, Declared, Imported });
stages!(EntityStage: Entity { Parsed, Declared, Header, Sized, Body, Desugared, Lowered, Runnable });
stages!(PackageStage: Package { Found, Declared, Checked, Lowered, Emitted });

impl UnitKind {
    pub const fn last_stage(self) -> u8 {
        match self {
            UnitKind::File => FileStage::LAST as u8,
            UnitKind::Entity => EntityStage::LAST as u8,
            UnitKind::Package => PackageStage::LAST as u8,
        }
    }

    pub fn stage_name(self, stage: u8) -> &'static str {
        let names = match self {
            UnitKind::File => FileStage::NAMES,
            UnitKind::Entity => EntityStage::NAMES,
            UnitKind::Package => PackageStage::NAMES,
        };
        names.get(stage as usize).copied().unwrap_or("?")
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub struct Key {
    id: u32,
    generation: Gen,
    kind: UnitKind,
    stage: u8,
}

impl Key {
    pub fn new<S: Stage>(unit: UnitId, stage: S, generation: Gen) -> Self {
        debug_assert_eq!(unit.kind(), S::KIND, "a {:?} stage on {unit}", S::KIND);
        Self::raw(unit, stage.into(), generation)
    }

    pub fn file(f: FileId, stage: FileStage, generation: Gen) -> Self {
        Self::new(UnitId::File(f), stage, generation)
    }

    pub fn entity(e: EntityId, stage: EntityStage, generation: Gen) -> Self {
        Self::new(UnitId::Entity(e), stage, generation)
    }

    pub fn package(p: PackageId, stage: PackageStage, generation: Gen) -> Self {
        Self::new(UnitId::Package(p), stage, generation)
    }

    pub(crate) fn raw(unit: UnitId, stage: u8, generation: Gen) -> Self {
        debug_assert!(stage <= unit.kind().last_stage());
        Key {
            id: unit.raw(),
            generation,
            kind: unit.kind(),
            stage,
        }
    }

    pub fn unit(self) -> UnitId {
        UnitId::from_raw(self.kind, self.id)
    }

    pub fn stage(self) -> u8 {
        self.stage
    }

    pub fn generation(self) -> Gen {
        self.generation
    }

    pub fn with_stage(self, stage: u8) -> Self {
        Key::raw(self.unit(), stage, self.generation)
    }
}

impl fmt::Debug for Key {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(self, f)
    }
}

impl fmt::Display for Key {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}@{}", self.unit(), self.kind.stage_name(self.stage))?;
        if self.generation.0 != 0 {
            write!(f, "#{}", self.generation.0)?;
        }
        Ok(())
    }
}

const _: () = assert!(std::mem::size_of::<Key>() == 12);
