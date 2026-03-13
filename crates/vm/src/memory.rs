// =============================================================================
// MARK: Module memory layout
//
//  ┌─────────────────────────────────────────────────────┐
//  │  data section  (read-only after init)               │  ← DataId offsets
//  │  [entry0][entry1][entry2]...                        │
//  ├─────────────────────────────────────────────────────┤
//  │  static section  (read-write)                       │  ← StaticId offsets
//  │  [entry0][entry1][entry2]...                        │
//  └─────────────────────────────────────────────────────┘
//   ^base
// =============================================================================

use std::ops::Range;

use dark_lang_common::index::Index;

use crate::{
    context::VMPtr,
    ids::{DataId, FunctionId, StaticId, TypeId},
};

#[derive(Debug)]
pub(crate) struct ModuleMemory {
    /// Single contiguous backing store for the whole module.
    /// Box<[u8]> guarantees the address never moves.
    pub(crate) arena: Box<[u8]>,
    /// Per-DataId byte ranges within the arena.
    pub(crate) data_ranges: Vec<Range<usize>>,
    /// Per-StaticId byte ranges within the arena.
    pub(crate) static_ranges: Vec<Range<usize>>,
}

impl ModuleMemory {
    #[inline]
    pub(crate) fn base(&self) -> *mut u8 {
        self.arena.as_ptr() as *mut u8
    }

    #[inline]
    pub(crate) fn data_ptr(&self, id: DataId) -> *const u8 {
        let range = &self.data_ranges[id.value() as usize];
        unsafe { self.base().add(range.start) }
    }

    #[inline]
    pub(crate) fn data_bytes(&self, id: DataId) -> &[u8] {
        let range = self.data_ranges[id.value() as usize].clone();
        &self.arena[range]
    }

    #[inline]
    pub(crate) fn static_ptr(&self, idx: usize) -> VMPtr {
        let range = &self.static_ranges[idx];
        VMPtr::external(unsafe { self.base().add(range.start) })
    }

    #[inline]
    pub(crate) fn static_bytes_mut(&mut self, idx: usize) -> &mut [u8] {
        let range = self.static_ranges[idx].clone();
        &mut self.arena[range]
    }
}

#[derive(Debug)]
pub(crate) struct PendingData {
    pub(crate) type_id: TypeId,
    pub(crate) bytes: Vec<u8>,
}

#[derive(Debug)]
pub(crate) struct PendingStatic {
    pub(crate) size: usize,
    pub(crate) align: usize,
    pub(crate) init: StaticInit,
}

#[derive(Debug)]
pub enum StaticInit {
    /// Zero-fill on module load.
    Zero,
    /// Copy these bytes verbatim on module load.
    Bytes(Vec<u8>),
    /// Run this VM function to initialize. Called once during module init
    /// with a vec<1, ptr> to the allocation as its sole argument.
    Function(FunctionId),
    /// Relocatable pointer — another static's address stored here.
    /// Resolved at load time after all statics are allocated.
    Reloc(StaticId),
}
