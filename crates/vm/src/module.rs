use ahash::AHashMap;
use dark_lang_common::{
    index::Index,
    value_store::{StringValueStore, UniqueValueStore, ValueStore},
};

use crate::{
    eval::{EvalError, Evaluator},
    r#extern::{ExternId, ExternSymbol},
    function::Function,
    ids::{DataId, FunctionId, StaticId, TypeId},
    memory::{ModuleMemory, PendingData, PendingStatic, StaticInit},
    types::TypeDescriptor,
    value::Value,
};

#[derive(Debug)]
pub struct Module {
    pub(crate) functions: ValueStore<Function, FunctionId>,
    /// Types mapping
    pub(crate) types: UniqueValueStore<TypeDescriptor, TypeId>,
    /// Dedup map for types
    types_dedup: AHashMap<TypeDescriptor, TypeId>,
    /// String store
    pub(crate) strings: StringValueStore,
    /// External symbols for calling foreign functions
    pub(crate) externs: UniqueValueStore<ExternSymbol, ExternId>,
    // MARK: pending entries (before seal())
    /// Dedup map: (TypeId, byte slice hash) -> DataId.
    data_dedup: AHashMap<(u32, u64), DataId>,
    pending_data: Vec<PendingData>,
    pending_statics: Vec<PendingStatic>,

    // MARK: live after seal()
    pub(crate) memory: Option<ModuleMemory>,
}

impl Module {
    pub fn new() -> Self {
        let mut res = Self {
            functions: ValueStore::new(),
            types: Default::default(),
            types_dedup: Default::default(),
            strings: Default::default(),
            externs: Default::default(),
            data_dedup: Default::default(),
            pending_data: Vec::new(),
            pending_statics: Vec::new(),
            memory: None,
        };

        for t in TypeDescriptor::get_basic_types() {
            res.get_or_create_type(t);
        }

        res
    }

    pub fn add_function(&mut self, mut func: Function) -> FunctionId {
        func.fixup();
        let id = self.functions.add(func);
        self.functions.get_mut(&id).self_id = id;
        return id;
    }

    pub fn get_function(&self, id: &FunctionId) -> &Function {
        self.functions.get(id)
    }

    pub fn get_function_mut(&mut self, id: &FunctionId) -> &mut Function {
        self.functions.get_mut(id)
    }

    pub fn get_types_mapping(&self) -> &[Box<TypeDescriptor>] {
        self.types.as_slice()
    }

    pub fn get_or_create_type(&mut self, ty: TypeDescriptor) -> TypeId {
        if let Some(id) = self.types_dedup.get(&ty) {
            return *id;
        }

        let idx = self.types.add(ty);
        self.types_dedup.insert(ty, idx);
        return idx;
    }

    pub fn get_type(&self, ty: TypeDescriptor) -> Option<TypeId> {
        self.types_dedup.get(&ty).copied()
    }

    pub fn void_ty() -> TypeId {
        // This is '0' by design
        TypeId::new(0)
    }

    pub fn opaque_ptr_ty() -> TypeId {
        // This is '1' by design
        TypeId::new(1)
    }

    pub fn get_c_str_type(&mut self) -> (TypeId, TypeDescriptor) {
        let t = TypeDescriptor::U8;
        let id = self.get_or_create_type(t);
        let d = TypeDescriptor::pointer(id);
        (self.get_or_create_type(d), d)
    }

    pub fn get_or_create_extern_symbol(
        &mut self,
        path: &str,
        args: Vec<TypeDescriptor>,
        ret: TypeDescriptor,
    ) -> ExternId {
        let e = ExternSymbol::from_path(path, self, args, ret);
        self.externs.add(e)
    }

    pub fn get_or_create_extern_symbol_raw(
        &mut self,
        lib: Option<&str>,
        name: &str,
        args: Vec<TypeDescriptor>,
        ret: TypeDescriptor,
    ) -> ExternId {
        let raw = if let Some(lib) = lib {
            format!("{lib}:{name}")
        } else {
            name.to_owned()
        };

        self.get_or_create_extern_symbol(&raw, args, ret)
    }

    pub fn intern_raw(&mut self, ty: TypeId, bytes: &[u8]) -> DataId {
        assert!(self.memory.is_none(), "cannot intern data after seal()");

        let hash = Self::hash_bytes(bytes);
        let key = (ty.as_unsigned(), hash);

        if let Some(&id) = self.data_dedup.get(&key) {
            // Hash collision guard: verify bytes actually match.
            if self.pending_data[id.value() as usize].bytes == bytes {
                return id;
            }
        }

        let id = DataId::new(self.pending_data.len() as i32);
        self.pending_data.push(PendingData {
            type_id: ty,
            bytes: bytes.to_vec(),
        });
        self.data_dedup.insert(key, id);
        id
    }

    pub fn intern_str(&mut self, ty: TypeId, s: &str) -> DataId {
        self.intern_raw(ty, s.as_bytes())
    }

    fn hash_bytes(bytes: &[u8]) -> u64 {
        let mut h: u64 = 0xcbf29ce484222325;
        for &b in bytes {
            h ^= b as u64;
            h = h.wrapping_mul(0x100000001b3);
        }
        h
    }

    pub fn get_data(&self, id: DataId) -> &[u8] {
        self.memory().data_bytes(id)
    }
}

macro_rules! impl_intern_lanes {
    // Integer types — cast directly to le_bytes
    ($name:ident, $ty:ty, $width:expr) => {
        pub fn $name(&mut self, ty: TypeId, lanes: &[$ty]) -> DataId {
            let mut bytes = Vec::with_capacity(lanes.len() * $width);
            for &v in lanes {
                bytes.extend_from_slice(&v.to_le_bytes());
            }
            self.intern_raw(ty, &bytes)
        }
    };
    ($name:ident, $ty:ty, $width:expr, bits) => {
        pub fn $name(&mut self, ty: TypeId, lanes: &[$ty]) -> DataId {
            let mut bytes = Vec::with_capacity(lanes.len() * $width);
            for &v in lanes {
                bytes.extend_from_slice(&v.to_bits().to_le_bytes());
            }
            self.intern_raw(ty, &bytes)
        }
    };
}

impl Module {
    pub fn intern_u8s(&mut self, ty: TypeId, lanes: &[u8]) -> DataId {
        self.intern_raw(ty, lanes) // u8 needs no conversion
    }
    pub fn intern_i8s(&mut self, ty: TypeId, lanes: &[i8]) -> DataId {
        // i8 → u8 reinterpret, no allocation needed
        let bytes: &[u8] =
            unsafe { std::slice::from_raw_parts(lanes.as_ptr() as *const u8, lanes.len()) };
        self.intern_raw(ty, bytes)
    }

    impl_intern_lanes!(intern_i16s, i16, 2);
    impl_intern_lanes!(intern_u16s, u16, 2);
    impl_intern_lanes!(intern_i32s, i32, 4);
    impl_intern_lanes!(intern_u32s, u32, 4);
    impl_intern_lanes!(intern_i64s, i64, 8);
    impl_intern_lanes!(intern_u64s, u64, 8);

    impl_intern_lanes!(intern_f32s, f32, 4, bits);
    impl_intern_lanes!(intern_f64s, f64, 8, bits);
    impl_intern_lanes!(intern_f16s, half::f16, 2, bits);
    impl_intern_lanes!(intern_bf16s, half::bf16, 2, bits);
}

impl Module {
    /// Freeze the module's data and static layout into a single arena.
    /// Must be called before any evaluation. After this point no new
    /// data or static entries can be added.
    pub(crate) fn seal(&mut self) -> Result<(), EvalError> {
        // Pass 1: layout data section
        let mut cursor = 0usize;
        let mut data_ranges = Vec::with_capacity(self.pending_data.len());

        for pd in &self.pending_data {
            // Data entries have no alignment requirement beyond 1 — they are
            // always accessed via typed load which handles unaligned reads.
            let start = cursor;
            cursor += pd.bytes.len();
            data_ranges.push(start..cursor);
        }

        let static_base = cursor;

        // Pass 2: layout static section
        let mut static_ranges = Vec::with_capacity(self.pending_statics.len());
        for ps in &self.pending_statics {
            cursor = (cursor + ps.align - 1) & !(ps.align - 1);
            let start = cursor;
            cursor += ps.size;
            static_ranges.push(start..cursor);
        }

        let mut arena = vec![0u8; cursor].into_boxed_slice();

        // Pass 3: copy data bytes
        for (i, pd) in self.pending_data.iter().enumerate() {
            let range = data_ranges[i].clone();
            arena[range].copy_from_slice(&pd.bytes);
        }

        // Pass 4: initialize statics (except Function inits)
        for (i, ps) in self.pending_statics.iter().enumerate() {
            let range = static_ranges[i].clone();

            match &ps.init {
                StaticInit::Zero => {} // arena is already zeroed
                StaticInit::Bytes(bytes) => {
                    arena[range].copy_from_slice(bytes);
                }
                StaticInit::Reloc(target_idx) => {
                    let target_start = static_ranges[target_idx.value() as usize].start;
                    let addr = arena.as_ptr() as usize + static_base + target_start;
                    let dst = &mut arena[range];
                    debug_assert_eq!(dst.len(), std::mem::size_of::<usize>());
                    dst.copy_from_slice(&addr.to_ne_bytes());
                }
                StaticInit::Function(_) => {} // deferred to run_static_inits()
            }
        }

        self.memory = Some(ModuleMemory {
            arena,
            data_ranges,
            static_ranges,
        });

        Ok(())
    }

    /// Run all Function static initializers. Call after seal() and after
    /// constructing the Evaluator, since initializers may call VM functions.
    pub(crate) fn run_static_inits(&self, eval: &mut Evaluator) -> Result<(), EvalError> {
        for (i, ps) in self.pending_statics.iter().enumerate() {
            if let StaticInit::Function(fn_id) = ps.init {
                let ptr = self.memory().static_ptr(i);
                eval.eval(fn_id, vec![Value::ptr(ptr)])?;
            }
        }
        Ok(())
    }

    #[inline]
    pub(crate) fn memory(&self) -> &ModuleMemory {
        self.memory.as_ref().expect("Module::seal() not called")
    }

    #[inline]
    pub(crate) fn data_bytes_of(&self, id: DataId) -> &[u8] {
        self.memory().data_bytes(id)
    }
}

impl Module {
    /// Add a zero-initialised static allocation.
    /// Returns a `StaticId` that can be passed to `NativeAddr` instructions.
    pub fn add_static_zeroed(&mut self, size: usize, align: usize) -> StaticId {
        assert!(self.memory.is_none(), "cannot add statics after seal()");
        let id = StaticId::new(self.pending_statics.len() as i32);
        self.pending_statics.push(PendingStatic {
            size,
            align,
            init: StaticInit::Zero,
        });
        id
    }

    /// Add a static initialised with a byte slice copy.
    pub fn add_static_bytes(&mut self, bytes: &[u8], align: usize) -> StaticId {
        assert!(self.memory.is_none(), "cannot add statics after seal()");
        let id = StaticId::new(self.pending_statics.len() as i32);
        self.pending_statics.push(PendingStatic {
            size: bytes.len(),
            align,
            init: StaticInit::Bytes(bytes.to_vec()),
        });
        id
    }

    /// Add a static whose initial value is the address of another static.
    /// `target` must have been created before this call (no forward relocs).
    pub fn add_static_reloc(&mut self, target: StaticId, align: usize) -> StaticId {
        assert!(self.memory.is_none(), "cannot add statics after seal()");
        assert!(
            (target.value() as usize) < self.pending_statics.len(),
            "reloc target StaticId is out of range"
        );
        let id = StaticId::new(self.pending_statics.len() as i32);
        self.pending_statics.push(PendingStatic {
            size: std::mem::size_of::<usize>(),
            align,
            init: StaticInit::Reloc(target),
        });
        id
    }

    /// Add a static initialised by running a VM function at module init time.
    /// The function receives a `vec<1, ptr>` to the allocation as its sole arg.
    pub fn add_static_init_fn(&mut self, size: usize, align: usize, fn_id: FunctionId) -> StaticId {
        assert!(self.memory.is_none(), "cannot add statics after seal()");
        let id = StaticId::new(self.pending_statics.len() as i32);
        self.pending_statics.push(PendingStatic {
            size,
            align,
            init: StaticInit::Function(fn_id),
        });
        id
    }

    /// Add a static holding a single value of a known scalar type.
    /// Convenience wrapper over `add_static_bytes` for common scalar globals.
    pub fn add_static_scalar<T: bytemuck::Pod>(&mut self, value: T) -> StaticId {
        let bytes = bytemuck::bytes_of(&value);
        self.add_static_bytes(bytes, std::mem::align_of::<T>())
    }

    /// Add a static holding a typed array of `Pod` values.
    pub fn add_static_array<T: bytemuck::Pod>(&mut self, values: &[T]) -> StaticId {
        let bytes = bytemuck::cast_slice(values);
        self.add_static_bytes(bytes, std::mem::align_of::<T>())
    }

    /// Total number of pending static entries (before or after seal).
    #[inline]
    pub fn static_count(&self) -> usize {
        self.pending_statics.len()
    }
}

impl Module {
    pub fn make_evaluator(&mut self) -> Result<Evaluator<'_>, EvalError> {
        self.seal()?;
        let mut eval = Evaluator::new(self);
        self.run_static_inits(&mut eval)?;
        Ok(eval)
    }
}
