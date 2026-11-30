use std::sync::atomic::{AtomicU64, Ordering};

use dark_lang_adt::map::AppendVec;
use dark_lang_common::index::{Index, checked_index};

use super::{Gen, Key, Stage, UnitId, UnitKind};
use crate::ids::{EntityId, FileId, PackageId};

/// Packed unit state in one atomic word:
/// - bits 0..7:   reached stage (`0..=127`)
/// - bit  7:      failed flag (`FAILED_BIT`)
/// - bits 32..64: generation (`u32`)
///
/// Packing all three into one `AtomicU64` makes `reached`, `failed`, and `settled` a single Acquire load
/// and keeps generation/stage/failed updates race-free under concurrent access.
#[derive(Default)]
struct UnitRecord(AtomicU64);

const STAGE_MASK: u64 = 0x7f;
const FAILED_BIT: u64 = 0x80;
const GEN_SHIFT: u32 = 32;

#[inline(always)]
const fn pack(generation: u32, stage: u8, failed: bool) -> u64 {
    ((generation as u64) << GEN_SHIFT)
        | ((stage as u64) & STAGE_MASK)
        | if failed { FAILED_BIT } else { 0 }
}

#[inline(always)]
const fn unpack_gen(word: u64) -> u32 {
    (word >> GEN_SHIFT) as u32
}

#[inline(always)]
const fn unpack_stage(word: u64) -> u8 {
    (word & STAGE_MASK) as u8
}

#[inline(always)]
const fn unpack_failed(word: u64) -> bool {
    (word & FAILED_BIT) != 0
}

impl UnitRecord {
    fn at(stage: u8) -> Self {
        debug_assert!(stage <= STAGE_MASK as u8);
        UnitRecord(AtomicU64::new(pack(0, stage, false)))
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

    #[inline(always)]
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

    #[inline]
    pub fn generation(&self, unit: UnitId) -> Gen {
        Gen(unpack_gen(self.record(unit).0.load(Ordering::Acquire)))
    }

    #[inline]
    pub fn stage(&self, unit: UnitId) -> u8 {
        unpack_stage(self.record(unit).0.load(Ordering::Acquire))
    }

    #[inline]
    pub fn key<S: Stage>(&self, unit: UnitId, stage: S) -> Key {
        Key::new(unit, stage, self.generation(unit))
    }

    #[inline]
    pub fn reached(&self, key: Key) -> bool {
        let word = self.record(key.unit()).0.load(Ordering::Acquire);
        unpack_gen(word) == key.generation().0 && unpack_stage(word) >= key.stage()
    }

    #[inline]
    pub fn failed(&self, key: Key) -> bool {
        let word = self.record(key.unit()).0.load(Ordering::Acquire);
        let generation = unpack_gen(word);
        generation > key.generation().0
            || (generation == key.generation().0
                && unpack_failed(word)
                && unpack_stage(word) < key.stage())
    }

    /// True if `key` is either reached or failed, in a single atomic load.
    #[inline]
    pub fn settled(&self, key: Key) -> bool {
        let word = self.record(key.unit()).0.load(Ordering::Acquire);
        let generation = unpack_gen(word);
        let target = key.generation().0;
        generation > target
            || (generation == target && (unpack_stage(word) >= key.stage() || unpack_failed(word)))
    }

    /// Returns `(reached, failed)` for `key` in a single atomic load.
    #[inline]
    pub(crate) fn status(&self, key: Key) -> (bool, bool) {
        let word = self.record(key.unit()).0.load(Ordering::Acquire);
        let generation = unpack_gen(word);
        let target = key.generation().0;
        if generation == target {
            if unpack_stage(word) >= key.stage() {
                (true, false)
            } else {
                (false, unpack_failed(word))
            }
        } else {
            (false, generation > target)
        }
    }

    /// Checks whether `unit` has reached `stage` in its current generation in a single atomic load.
    #[inline]
    pub(crate) fn check_stage<S: Stage>(&self, unit: UnitId, stage: S) -> Result<(), Option<Key>> {
        let target: u8 = stage.into();
        let word = self.record(unit).0.load(Ordering::Acquire);
        if unpack_stage(word) >= target {
            Ok(())
        } else if unpack_failed(word) {
            Err(None)
        } else {
            Err(Some(Key::new(unit, stage, Gen(unpack_gen(word)))))
        }
    }

    pub fn advance(&self, key: Key) -> Advanced {
        let atomic = &self.record(key.unit()).0;
        let target_gen = key.generation().0;
        let target_stage = key.stage();
        let mut cur = atomic.load(Ordering::Acquire);
        loop {
            if unpack_gen(cur) != target_gen {
                return Advanced::Stale;
            }
            let from = unpack_stage(cur);
            if from >= target_stage {
                return Advanced::Already;
            }
            let next = pack(target_gen, target_stage, unpack_failed(cur));
            match atomic.compare_exchange_weak(cur, next, Ordering::AcqRel, Ordering::Acquire) {
                Ok(_) => return Advanced::Moved { from },
                Err(seen) => cur = seen,
            }
        }
    }

    pub fn fail(&self, key: Key) -> bool {
        let atomic = &self.record(key.unit()).0;
        let target_gen = key.generation().0;
        let mut cur = atomic.load(Ordering::Acquire);
        loop {
            if unpack_gen(cur) != target_gen || unpack_failed(cur) {
                return false;
            }
            let next = cur | FAILED_BIT;
            match atomic.compare_exchange_weak(cur, next, Ordering::AcqRel, Ordering::Acquire) {
                Ok(_) => return true,
                Err(seen) => cur = seen,
            }
        }
    }
}
