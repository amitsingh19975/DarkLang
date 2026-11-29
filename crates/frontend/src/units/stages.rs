use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, Ordering};

use dark_lang_adt::map::AppendVec;
use dark_lang_common::index::{Index, checked_index};

use super::{Gen, Key, Stage, UnitId, UnitKind};
use crate::ids::{EntityId, FileId, PackageId};

#[derive(Default)]
struct UnitRecord {
    stage: AtomicU8,
    generation: AtomicU32,
    failed: AtomicBool,
}

impl UnitRecord {
    fn at(stage: u8) -> Self {
        UnitRecord {
            stage: AtomicU8::new(stage),
            ..Default::default()
        }
    }
}

#[derive(Default)]
pub struct Stages {
    files: AppendVec<UnitRecord>,
    entities: AppendVec<UnitRecord>,
    packages: AppendVec<UnitRecord>,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Advanced {
    /// The unit moved from `from` (exclusive) to the key's stage.
    Moved { from: u8 },
    /// It was already there or past it.
    Already,
    /// The key names an older generation: nothing changed.
    Stale,
}

impl Stages {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn add_file(&self) -> FileId {
        FileId::new(checked_index(self.files.push(UnitRecord::at(0))))
    }

    pub fn add_entity(&self) -> EntityId {
        EntityId::new(checked_index(self.entities.push(UnitRecord::at(0))))
    }

    pub fn add_package(&self) -> PackageId {
        PackageId::new(checked_index(self.packages.push(UnitRecord::at(0))))
    }

    fn record(&self, unit: UnitId) -> &UnitRecord {
        let rec = match unit {
            UnitId::File(f) => self.files.get(f.index()),
            UnitId::Entity(e) => self.entities.get(e.index()),
            UnitId::Package(p) => self.packages.get(p.index()),
        };
        rec.unwrap_or_else(|| panic!("{unit} was never added"))
    }

    pub fn len(&self, kind: UnitKind) -> usize {
        match kind {
            UnitKind::File => self.files.count(),
            UnitKind::Entity => self.entities.count(),
            UnitKind::Package => self.packages.count(),
        }
    }

    pub fn generation(&self, unit: UnitId) -> Gen {
        Gen(self.record(unit).generation.load(Ordering::Acquire))
    }

    pub fn stage(&self, unit: UnitId) -> u8 {
        self.record(unit).stage.load(Ordering::Acquire)
    }

    pub fn key<S: Stage>(&self, unit: UnitId, stage: S) -> Key {
        Key::new(unit, stage, self.generation(unit))
    }

    pub fn reached(&self, key: Key) -> bool {
        let rec = self.record(key.unit());
        rec.generation.load(Ordering::Acquire) == key.generation().0
            && rec.stage.load(Ordering::Acquire) >= key.stage()
    }

    pub fn failed(&self, key: Key) -> bool {
        let rec = self.record(key.unit());
        let generation = rec.generation.load(Ordering::Acquire);
        generation > key.generation().0
            || (generation == key.generation().0
                && rec.failed.load(Ordering::Acquire)
                && rec.stage.load(Ordering::Acquire) < key.stage())
    }

    pub fn advance(&self, key: Key) -> Advanced {
        let rec = self.record(key.unit());
        if rec.generation.load(Ordering::Acquire) != key.generation().0 {
            return Advanced::Stale;
        }
        let from = rec.stage.fetch_max(key.stage(), Ordering::AcqRel);
        if from >= key.stage() {
            Advanced::Already
        } else {
            Advanced::Moved { from }
        }
    }

    pub fn fail(&self, key: Key) -> bool {
        let rec = self.record(key.unit());
        rec.generation.load(Ordering::Acquire) == key.generation().0
            && !rec.failed.swap(true, Ordering::AcqRel)
    }
}
