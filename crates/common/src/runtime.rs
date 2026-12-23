//! The one runtime context the VM and the JIT share.
//!
//! It holds the functions and the data (plain or dense) of the running program. Everything here is safe to use from any
//! thread without a lock around the whole context:
//!
//! * items are appended and never move or die before the context does, so an address handed out stays valid;
//! * data is written once, before it is published (its id/name becomes visible only after the bytes are in place);
//! * a function is called through an **entry cell** (an atomic word). The VM stores its own entry there first; when the
//!   JIT has compiled the function it swaps the cell to the native address. Callers load the cell on every call, so a
//!   patch takes effect without stopping anybody;
//! * the JIT refers to data and to entry cells by symbol (see [`Runtime::exports`]), never by copy.

use dark_lang_adt::{
    atomic_stack::AtomicStack,
    map::{AppendVec, ConcurrentEntry, ConcurrentMap},
};
use std::alloc::{Layout, alloc_zeroed, dealloc};
use std::cell::RefCell;
use std::collections::HashMap;
use std::sync::atomic::{AtomicU8, AtomicU32, AtomicU64, AtomicUsize, Ordering};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct DataId(pub u32);
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct FuncId(pub u32);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Symbol {
    Data(DataId),
    Func(FuncId),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DataKind {
    /// Bytes with an alignment.
    Bytes,
    /// A dense array of `count` elements of `elem_size` bytes.
    Dense { elem_size: usize, count: usize },
}

/// Which code a function entry cell points at.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Tier {
    /// Declared; nothing to run yet.
    Declared = 0,
    /// The VM interprets it.
    Vm = 1,
    /// Native code from the JIT.
    Native = 2,
}

/// Bytes of its own that a block keeps on each side. The memory checker (`--check-memory`) takes an address it does not
/// track that lies within 16 bytes of a block the program allocated as running off that block; these globals are not
/// tracked, so without room around them one the allocator put next to a program's block was reported as a bad access.
const GUARD: usize = 32;

/// A heap block with a fixed address and alignment.
struct Block {
    ptr: *mut u8,
    /// Of the whole allocation: the guards and the bytes between them.
    layout: Layout,
}

impl Block {
    fn new(size: usize, align: usize) -> Result<Block, String> {
        if !align.is_power_of_two() {
            return Err(format!("alignment {align} is not a power of two"));
        }
        // a zero-sized block still gets a unique, aligned address
        let front = Self::front(align);
        let total = size.max(1).checked_add(front + GUARD).ok_or("global is too large")?;
        let layout = Layout::from_size_align(total, align).map_err(|e| e.to_string())?;
        let raw = unsafe { alloc_zeroed(layout) };
        if raw.is_null() {
            return Err("out of memory".into());
        }
        // SAFETY: `front` is within the allocation
        Ok(Block { ptr: unsafe { raw.add(front) }, layout })
    }

    /// The guard before the bytes: a multiple of their alignment, so that they keep it.
    fn front(align: usize) -> usize {
        GUARD.next_multiple_of(align)
    }
}

impl Drop for Block {
    fn drop(&mut self) {
        // SAFETY: `ptr` is `front` bytes into the allocation `layout` describes
        unsafe { dealloc(self.ptr.sub(Self::front(self.layout.align())), self.layout) }
    }
}

// SAFETY: the block is only reached through `Data`, which hands out shared bytes for immutable data and a raw address for
// mutable data (whose synchronization is the program's).
unsafe impl Send for Block {}
unsafe impl Sync for Block {}

struct Data {
    block: Block,
    len: usize,
    kind: DataKind,
    mutable: bool,
    thread_local: bool,
}

static NEXT_RUNTIME_ID: AtomicU64 = AtomicU64::new(1);

thread_local! {
    /// Per-OS-thread storage for `thread_local` runtime globals, keyed by `(runtime_id, data_id)`.
    /// Dropped automatically when the OS thread exits.
    static TLS_SLOTS: RefCell<HashMap<(u64, u32), Block>> = RefCell::new(HashMap::new());
}

/// C ABI helper called by ORC JIT code to resolve a `thread_local` global's address on the current thread.
///
/// # Safety
/// `rt` must be a valid pointer to a live [`Runtime`] containing `DataId(id)`.
pub unsafe extern "C" fn dark_runtime_tls_addr(rt: usize, id: u32) -> usize {
    let runtime = unsafe { &*(rt as *const Runtime) };
    runtime.data_address(DataId(id)).unwrap_or(0)
}

struct Func {
    /// The entry cell: what a call jumps to. 0 until there is code.
    entry: AtomicUsize,
    tier: AtomicU8,
    calls: AtomicU32,
    /// The entry to go back to (the VM's own) when native code is given up.
    fallback: AtomicUsize,
    /// How many times native code was given up.
    reverts: AtomicU32,
    /// How many times native code gave a call back to the interpreter, from the middle of the function.
    resumes: AtomicU32,
}

/// A symbol the JIT can be given: a name and an address.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Export {
    pub name: String,
    pub address: usize,
}

/// The suffix of the symbol that names a function's entry cell (`f` is called through the word at `f$entry`).
pub const ENTRY_SUFFIX: &str = "$entry";

/// An address that is to be written into data when the symbol it names is defined (a table of function pointers that names a function of a source added
/// later).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PendingReloc {
    /// The data the address goes in.
    pub data: String,
    pub offset: usize,
    pub symbol: String,
    pub addend: i64,
    /// How many bytes of the address are written.
    pub width: usize,
}

pub struct Runtime {
    id: u64,
    pending: AtomicStack<PendingReloc>,
    data: AppendVec<Data>,
    funcs: AppendVec<(Box<str>, Func)>,
    names: ConcurrentMap<Box<str>, Symbol>,
    /// Symbols that are neither data nor entry cells: C function pointers of host functions, for native code to call.
    extra: ConcurrentMap<Box<str>, usize>,
}

impl Default for Runtime {
    fn default() -> Self {
        Self {
            id: NEXT_RUNTIME_ID.fetch_add(1, Ordering::Relaxed),
            pending: AtomicStack::default(),
            data: AppendVec::default(),
            funcs: AppendVec::default(),
            names: ConcurrentMap::default(),
            extra: ConcurrentMap::default(),
        }
    }
}

impl Runtime {
    pub fn new() -> Runtime {
        Runtime::default()
    }

    /// Remembers an address to write into data once its symbol exists.
    pub fn defer_relocation(&self, reloc: PendingReloc) {
        self.pending.push(reloc);
    }

    /// The addresses still waiting for a symbol; they are taken, so what is not written now is deferred again.
    pub fn take_pending_relocations(&self) -> Vec<PendingReloc> {
        self.pending.take_all()
    }

    /// How many addresses are waiting for a symbol.
    pub fn pending_relocations(&self) -> usize {
        self.pending.len()
    }

    fn add(
        &self,
        name: &str,
        block: Block,
        len: usize,
        kind: DataKind,
        mutable: bool,
        thread_local: bool,
    ) -> Result<DataId, String> {
        // the name is claimed under the map's shard lock, so two threads cannot publish the same name
        match self.names.entry(name.into()) {
            ConcurrentEntry::Occupied(_) => Err(format!("`{name}` is already defined")),
            ConcurrentEntry::Vacant(slot) => {
                let id = DataId(self.data.push(Data {
                    block,
                    len,
                    kind,
                    mutable,
                    thread_local,
                }) as u32);
                slot.insert(Symbol::Data(id));
                Ok(id)
            }
        }
    }

    /// Publishes read-only bytes.
    pub fn add_data(&self, name: &str, bytes: &[u8], align: usize) -> Result<DataId, String> {
        let block = Block::new(bytes.len(), align)?;
        unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), block.ptr, bytes.len()) };
        self.add(name, block, bytes.len(), DataKind::Bytes, false, false)
    }

    /// Publishes a read-only dense array (`count` elements of `elem_size` bytes, aligned to the element).
    pub fn add_dense(
        &self,
        name: &str,
        elem_size: usize,
        count: usize,
        bytes: &[u8],
    ) -> Result<DataId, String> {
        if elem_size.checked_mul(count) != Some(bytes.len()) {
            return Err(format!(
                "dense `{name}`: {count} elements of {elem_size} bytes is not {} bytes",
                bytes.len()
            ));
        }
        let align = elem_size.next_power_of_two().clamp(1, 64);
        let block = Block::new(bytes.len(), align)?;
        unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), block.ptr, bytes.len()) };
        self.add(
            name,
            block,
            bytes.len(),
            DataKind::Dense { elem_size, count },
            false,
            false,
        )
    }

    /// Publishes zeroed, writable memory (a global). Who writes it and when is up to the program.
    pub fn add_zeroed(&self, name: &str, size: usize, align: usize) -> Result<DataId, String> {
        let block = Block::new(size, align)?;
        self.add(name, block, size, DataKind::Bytes, true, false)
    }

    /// Publishes a thread-local global template initialized to `bytes`. Each OS thread gets its own
    /// lazily initialized copy via [`Runtime::data_address`], freed automatically on thread exit.
    pub fn add_thread_local(&self, name: &str, bytes: &[u8], align: usize) -> Result<DataId, String> {
        let block = Block::new(bytes.len(), align)?;
        if !bytes.is_empty() {
            unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), block.ptr, bytes.len()) };
        }
        self.add(name, block, bytes.len(), DataKind::Bytes, true, true)
    }

    fn datum(&self, id: DataId) -> Option<&Data> {
        self.data.get(id.0 as usize)
    }

    /// Whether `id` is a `thread_local` global.
    pub fn is_thread_local(&self, id: DataId) -> bool {
        self.datum(id).is_some_and(|d| d.thread_local)
    }

    /// The fixed address of the template block (identical to `data_address` for non-TLS globals;
    /// for TLS globals, returns the template bytes used for initial relocation patching).
    pub fn template_address(&self, id: DataId) -> Option<usize> {
        self.datum(id).map(|d| d.block.ptr as usize)
    }

    /// The fixed address of the data (or the current thread's private copy for `thread_local` globals).
    pub fn data_address(&self, id: DataId) -> Option<usize> {
        let d = self.datum(id)?;
        if !d.thread_local {
            return Some(d.block.ptr as usize);
        }
        let key = (self.id, id.0);
        TLS_SLOTS.with(|slots| {
            let mut map = slots.borrow_mut();
            if let Some(block) = map.get(&key) {
                return Some(block.ptr as usize);
            }
            let block = Block::new(d.len, d.block.layout.align()).ok()?;
            if d.len > 0 {
                // SAFETY: `d.block` holds `d.len` initialized template bytes; `block` is freshly allocated.
                unsafe { std::ptr::copy_nonoverlapping(d.block.ptr, block.ptr, d.len) };
            }
            let addr = block.ptr as usize;
            map.insert(key, block);
            Some(addr)
        })
    }

    /// Lists all `thread_local` globals registered in this runtime: `(symbol_name, data_id)`.
    pub fn tls_exports(&self) -> Vec<(String, DataId)> {
        let mut out = Vec::new();
        for e in self.names.iter() {
            if let Symbol::Data(d) = *e.value()
                && self.is_thread_local(d)
            {
                out.push((e.key().to_string(), d));
            }
        }
        out
    }

    /// The bytes of read-only data (writable data has no shared view).
    pub fn data_bytes(&self, id: DataId) -> Option<&[u8]> {
        let d = self.datum(id)?;
        if d.mutable {
            None
        } else {
            Some(unsafe { std::slice::from_raw_parts(d.block.ptr, d.len) })
        }
    }

    pub fn data_kind(&self, id: DataId) -> Option<DataKind> {
        self.datum(id).map(|d| d.kind)
    }

    /// Returns `true` if `[address, address + len)` lies completely within a registered runtime data block.
    pub fn contains_data(&self, address: usize, len: usize) -> bool {
        let Some(end) = address.checked_add(len) else {
            return false;
        };
        for i in 0..self.data.count() {
            if let Some(d) = self.data.get(i) {
                let start = d.block.ptr as usize;
                let Some(block_end) = start.checked_add(d.len) else {
                    continue;
                };
                if address >= start && end <= block_end {
                    return true;
                }
            }
        }
        TLS_SLOTS.with(|slots| {
            let map = slots.borrow();
            for (&(rt_id, data_idx), block) in map.iter() {
                if rt_id != self.id {
                    continue;
                }
                let Some(d) = self.data.get(data_idx as usize) else {
                    continue;
                };
                let start = block.ptr as usize;
                let Some(block_end) = start.checked_add(d.len) else {
                    continue;
                };
                if address >= start && end <= block_end {
                    return true;
                }
            }
            false
        })
    }

    /// Declares a function (or finds it). Its entry is empty until the VM or the JIT sets one.
    pub fn declare_function(&self, name: &str) -> Result<FuncId, String> {
        match self.names.entry(name.into()) {
            ConcurrentEntry::Occupied(found) => match *found.get() {
                Symbol::Func(id) => Ok(id),
                Symbol::Data(_) => Err(format!("`{name}` is data, not a function")),
            },
            ConcurrentEntry::Vacant(slot) => {
                let func = Func {
                    entry: AtomicUsize::new(0),
                    tier: AtomicU8::new(Tier::Declared as u8),
                    calls: AtomicU32::new(0),
                    fallback: AtomicUsize::new(0),
                    reverts: AtomicU32::new(0),
                    resumes: AtomicU32::new(0),
                };
                let id = FuncId(self.funcs.push((name.into(), func)) as u32);
                slot.insert(Symbol::Func(id));
                Ok(id)
            }
        }
    }

    pub fn lookup(&self, name: &str) -> Option<Symbol> {
        self.names.get(name).map(|s| *s)
    }

    fn func(&self, id: FuncId) -> &Func {
        &self.funcs[id.0 as usize].1
    }

    pub fn function_name(&self, id: FuncId) -> &str {
        &self.funcs[id.0 as usize].0
    }

    /// What a call jumps to now.
    pub fn entry(&self, id: FuncId) -> usize {
        self.func(id).entry.load(Ordering::Acquire)
    }

    pub fn tier(&self, id: FuncId) -> Tier {
        match self.func(id).tier.load(Ordering::Acquire) {
            1 => Tier::Vm,
            2 => Tier::Native,
            _ => Tier::Declared,
        }
    }

    /// Sets the entry unconditionally (the VM, first).
    pub fn set_entry(&self, id: FuncId, address: usize, tier: Tier) {
        let f = self.func(id);
        f.entry.store(address, Ordering::Release);
        f.tier.store(tier as u8, Ordering::Release);
    }

    /// The JIT's patch: the entry becomes `native` only if it still is `expected` (so a racing patch is not undone).
    /// Callers that already loaded the old entry finish on it; later calls take the new one.
    pub fn patch_entry(&self, id: FuncId, expected: usize, native: usize) -> bool {
        let f = self.func(id);
        let swapped = f
            .entry
            .compare_exchange(expected, native, Ordering::AcqRel, Ordering::Acquire)
            .is_ok();
        if swapped {
            f.tier.store(Tier::Native as u8, Ordering::Release);
        }
        swapped
    }

    /// Counts a call and returns the count so far (what the tiering heuristic reads).
    /// How many calls of `id` have been counted.
    pub fn calls(&self, id: FuncId) -> u32 {
        self.func(id).calls.load(Ordering::Relaxed)
    }

    pub fn note_call(&self, id: FuncId) -> u32 {
        self.func(id).calls.fetch_add(1, Ordering::Relaxed)
    }

    /// Records the entry to go back to when native code is given up: the VM's own.
    pub fn set_fallback(&self, id: FuncId, address: usize) {
        self.func(id).fallback.store(address, Ordering::Release);
    }

    /// Gives up the native code of a function: the entry goes back to the fallback, the call count starts again, and the revert is counted
    /// (a policy can ask for more calls before trying again). Calls in flight finish on the native code. `false` when there is no fallback
    /// or the function is not native.
    pub fn revert(&self, id: FuncId) -> bool {
        let f = self.func(id);
        let fallback = f.fallback.load(Ordering::Acquire);
        if fallback == 0 || f.tier.load(Ordering::Acquire) != Tier::Native as u8 {
            return false;
        }
        f.entry.store(fallback, Ordering::Release);
        f.tier.store(Tier::Vm as u8, Ordering::Release);
        f.calls.store(0, Ordering::Relaxed);
        f.reverts.fetch_add(1, Ordering::Relaxed);
        true
    }

    /// Counts a call that native code gave back to the interpreter from the middle of the function.
    pub fn note_resume(&self, id: FuncId) -> u32 {
        self.func(id).resumes.fetch_add(1, Ordering::Relaxed) + 1
    }

    /// How many calls of `id` native code gave back to the interpreter.
    pub fn resumes(&self, id: FuncId) -> u32 {
        self.func(id).resumes.load(Ordering::Relaxed)
    }

    /// How many times the native code of the function was given up.
    pub fn reverts(&self, id: FuncId) -> u32 {
        self.func(id).reverts.load(Ordering::Relaxed)
    }

    /// The fixed address of the entry cell, which native code loads and jumps through.
    pub fn entry_cell(&self, id: FuncId) -> usize {
        &self.func(id).entry as *const AtomicUsize as usize
    }

    /// Every symbol published so far: data under its name, a function's entry cell under `name$entry`.
    /// Cheap to call again; the items it already returned stay valid.
    /// Publishes `name` as a symbol at `address` (a C function pointer, say): native code refers to it by name.
    pub fn export(&self, name: &str, address: usize) {
        self.extra.insert(name.into(), address);
    }

    pub fn exports(&self) -> Vec<Export> {
        let mut out = Vec::with_capacity(self.data.count() + self.funcs.count());
        for (id, name) in self.names.iter().map(|e| (*e.value(), e.key().to_string())) {
            match id {
                Symbol::Data(d) => {
                    if !self.is_thread_local(d)
                        && let Some(address) = self.data_address(d)
                    {
                        out.push(Export { name, address });
                    }
                }
                Symbol::Func(f) => out.push(Export {
                    name: format!("{name}{ENTRY_SUFFIX}"),
                    address: self.entry_cell(f),
                }),
            }
        }
        for e in self.extra.iter() {
            out.push(Export {
                name: e.key().to_string(),
                address: *e.value(),
            });
        }
        out.sort_by(|a, b| a.name.cmp(&b.name));
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_block_keeps_room_of_its_own_around_its_bytes() {
        for align in [1, 8, 64] {
            let block = Block::new(8, align).unwrap();
            assert_eq!(block.ptr as usize % align, 0);
            assert!(Block::front(align) >= GUARD);
            assert!(block.layout.size() >= Block::front(align) + 8 + GUARD);
        }
    }
    use std::sync::Arc;

    #[test]
    fn data_keeps_its_address_while_more_is_added() {
        let rt = Runtime::new();
        let first = rt.add_data("a", &[1, 2, 3, 4], 8).unwrap();
        let address = rt.data_address(first).unwrap();
        assert_eq!(address % 8, 0);
        for i in 0..1000 {
            rt.add_data(&format!("d{i}"), &[i as u8; 64], 16).unwrap();
        }
        assert_eq!(rt.data_address(first), Some(address));
        assert_eq!(rt.data_bytes(first), Some(&[1u8, 2, 3, 4][..]));
    }

    #[test]
    fn dense_data_checks_its_shape_and_aligns_to_the_element() {
        let rt = Runtime::new();
        assert!(rt.add_dense("bad", 4, 3, &[0; 11]).is_err());
        let id = rt.add_dense("ok", 8, 2, &[7; 16]).unwrap();
        assert_eq!(
            rt.data_kind(id),
            Some(DataKind::Dense {
                elem_size: 8,
                count: 2
            })
        );
        assert_eq!(rt.data_address(id).unwrap() % 8, 0);
    }

    #[test]
    fn names_are_unique_across_data_and_functions() {
        let rt = Runtime::new();
        rt.add_data("x", &[0], 1).unwrap();
        assert!(rt.add_data("x", &[0], 1).is_err());
        assert!(rt.declare_function("x").is_err());
        let f = rt.declare_function("f").unwrap();
        assert_eq!(rt.declare_function("f").unwrap(), f);
        assert!(rt.add_zeroed("f", 8, 8).is_err());
    }

    #[test]
    fn writable_data_has_no_shared_view() {
        let rt = Runtime::new();
        let g = rt.add_zeroed("g", 8, 8).unwrap();
        assert!(rt.data_bytes(g).is_none());
        assert!(rt.data_address(g).is_some());
    }

    #[test]
    fn a_patch_loses_to_a_newer_entry() {
        let rt = Runtime::new();
        let f = rt.declare_function("f").unwrap();
        assert_eq!(rt.tier(f), Tier::Declared);
        rt.set_entry(f, 0x10, Tier::Vm);
        assert!(!rt.patch_entry(f, 0x99, 0x20));
        assert_eq!((rt.entry(f), rt.tier(f)), (0x10, Tier::Vm));
        assert!(rt.patch_entry(f, 0x10, 0x20));
        assert_eq!((rt.entry(f), rt.tier(f)), (0x20, Tier::Native));
    }

    #[test]
    fn exports_name_data_and_entry_cells() {
        let rt = Runtime::new();
        rt.add_data("tbl", &[9], 1).unwrap();
        let f = rt.declare_function("f").unwrap();
        let names: Vec<_> = rt.exports().into_iter().map(|e| e.name).collect();
        assert_eq!(names, ["f$entry", "tbl"]);
        assert_eq!(rt.exports()[0].address, rt.entry_cell(f));
    }

    #[test]
    fn threads_add_and_patch_without_losing_anything() {
        let rt = Arc::new(Runtime::new());
        let shared = rt.declare_function("shared").unwrap();
        rt.set_entry(shared, 1, Tier::Vm);
        let mut handles = vec![];
        for t in 0..8u8 {
            let rt = rt.clone();
            handles.push(std::thread::spawn(move || {
                let mut won = 0;
                for i in 0..200 {
                    let id = rt.add_data(&format!("t{t}_{i}"), &[t; 32], 8).unwrap();
                    assert_eq!(rt.data_bytes(id).unwrap(), &[t; 32][..]);
                    rt.declare_function(&format!("f{t}_{i}")).unwrap();
                    rt.note_call(shared);
                    // everyone races to be the one that patches the shared function
                    if rt.patch_entry(shared, 1, 100 + t as usize) {
                        won += 1;
                    }
                }
                won
            }));
        }
        let wins: i32 = handles.into_iter().map(|h| h.join().unwrap()).sum();
        assert_eq!(wins, 1, "exactly one patch wins");
        assert_eq!(rt.tier(shared), Tier::Native);
        assert_eq!(rt.note_call(shared), 8 * 200);
        // 8*200 data + 8*200 functions + `shared`
        assert_eq!(rt.exports().len(), 8 * 200 * 2 + 1);
    }
}
