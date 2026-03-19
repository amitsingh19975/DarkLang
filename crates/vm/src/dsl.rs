/// Compact bytecode DSL. Invoke as `vm_code!(f; ...stmts...)`.
///
/// # Syntax reference
///
/// ## Constants
/// ```text
/// TypeId dst int(42);             → const_int
/// TypeId dst float(3.14);         → const_float
/// TypeId dst bool(true);          → const_bool
/// TypeId dst bool(false);         → const_bool
/// TypeId dst char('A');           → const_char
/// TypeId dst null;                → const_null
/// TypeId dst undef;               → undef
/// TypeId dst data(data_id);       → const_data
/// ```
///
/// ## Addresses
/// ```text
/// func_addr   dst = fn_id;
/// extern_addr dst = extern_id;
/// static_addr dst = static_id;
/// data_addr   dst = data_id;
/// ```
///
/// ## Integer arithmetic  (TypeId dst = lhs OP rhs)
/// ```text
/// TypeId dst = lhs + rhs;
/// TypeId dst = lhs - rhs;
/// TypeId dst = lhs * rhs;
/// TypeId dst = lhs /s rhs;        signed div
/// TypeId dst = lhs /u rhs;        unsigned div
/// TypeId dst = lhs %s rhs;        signed rem
/// TypeId dst = lhs %u rhs;        unsigned rem
/// TypeId dst = lhs << rhs;
/// TypeId dst = lhs >>l rhs;       logical shr
/// TypeId dst = lhs >>a rhs;       arithmetic shr
/// TypeId dst = lhs & rhs;
/// TypeId dst = lhs | rhs;
/// TypeId dst = lhs ^ rhs;
/// TypeId dst = lhs rol rhs;
/// TypeId dst = lhs ror rhs;
/// TypeId dst = lhs smin rhs;
/// TypeId dst = lhs smax rhs;
/// TypeId dst = lhs umin rhs;
/// TypeId dst = lhs umax rhs;
/// TypeId dst = lhs sadd_sat rhs;
/// TypeId dst = lhs uadd_sat rhs;
/// TypeId dst = lhs ssub_sat rhs;
/// TypeId dst = lhs usub_sat rhs;
/// ```
///
/// ## Unary  (TypeId dst = OP src)
/// ```text
/// TypeId dst = -src;
/// TypeId dst = ~src;
/// TypeId dst = clz(src);
/// TypeId dst = ctz(src);
/// TypeId dst = popcnt(src);
/// TypeId dst = bswap(src);
/// TypeId dst = absi(src);
/// ```
///
/// ## Overflow-checked  (TypeId dst, ov = lhs OP rhs)
/// ```text
/// TypeId dst, ov = lhs sadd_ov rhs;
/// TypeId dst, ov = lhs uadd_ov rhs;
/// TypeId dst, ov = lhs ssub_ov rhs;
/// TypeId dst, ov = lhs usub_ov rhs;
/// TypeId dst, ov = lhs smul_ov rhs;
/// TypeId dst, ov = lhs umul_ov rhs;
/// ```
///
/// ## Float arithmetic
/// ```text
/// TypeId dst = lhs f+ rhs;
/// TypeId dst = lhs f- rhs;
/// TypeId dst = lhs f* rhs;
/// TypeId dst = lhs f/ rhs;
/// TypeId dst = lhs f% rhs;
/// TypeId dst = lhs fmin rhs;
/// TypeId dst = lhs fmax rhs;
/// TypeId dst = lhs fcopysign rhs;
/// TypeId dst = -f src;            fneg
/// TypeId dst = |f src|;           fabs
/// TypeId dst = sqrt(src);
/// TypeId dst = floor(src);
/// TypeId dst = ceil(src);
/// TypeId dst = ftrunc(src);
/// TypeId dst = fround(src);
/// TypeId dst = fma(a, b, c);
/// ```
///
/// ## Float predicates
/// ```text
/// bool dst = isnan(src)    [SrcTy];
/// bool dst = isinf(src)    [SrcTy];
/// bool dst = isfinite(src) [SrcTy];
/// ```
///
/// ## Comparisons  (bool dst = lhs CMP rhs [SrcTypeId])
/// ```text
/// bool dst = lhs == rhs   [SrcTy];
/// bool dst = lhs != rhs   [SrcTy];
/// bool dst = lhs <s  rhs  [SrcTy];
/// bool dst = lhs <=s rhs  [SrcTy];
/// bool dst = lhs >s  rhs  [SrcTy];
/// bool dst = lhs >=s rhs  [SrcTy];
/// bool dst = lhs <u  rhs  [SrcTy];
/// bool dst = lhs <=u rhs  [SrcTy];
/// bool dst = lhs >u  rhs  [SrcTy];
/// bool dst = lhs >=u rhs  [SrcTy];
/// bool dst = lhs f==  rhs [SrcTy];   ordered
/// bool dst = lhs f!=  rhs [SrcTy];
/// bool dst = lhs f<   rhs [SrcTy];
/// bool dst = lhs f<=  rhs [SrcTy];
/// bool dst = lhs f>   rhs [SrcTy];
/// bool dst = lhs f>=  rhs [SrcTy];
/// bool dst = lhs fu== rhs [SrcTy];   unordered
/// bool dst = lhs fu!= rhs [SrcTy];
/// bool dst = lhs fu<  rhs [SrcTy];
/// bool dst = lhs fu<= rhs [SrcTy];
/// bool dst = lhs fu>  rhs [SrcTy];
/// bool dst = lhs fu>= rhs [SrcTy];
/// ```
///
/// ## Type conversions  (DstTy dst = CONV SrcTy src)
/// ```text
/// DstTy dst = zext     SrcTy src;
/// DstTy dst = sext     SrcTy src;
/// DstTy dst = trunc    SrcTy src;
/// DstTy dst = sitofp   SrcTy src;
/// DstTy dst = uitofp   SrcTy src;
/// DstTy dst = fptosi   SrcTy src;
/// DstTy dst = fptoui   SrcTy src;
/// DstTy dst = fpext    SrcTy src;
/// DstTy dst = fptrunc  SrcTy src;
/// DstTy dst = bitcast  SrcTy src;
/// DstTy dst = ptrtoint SrcTy src;
/// DstTy dst = inttoptr SrcTy src;
/// bool  dst = isnull src;
/// ```
///
/// ## Vector / lane ops
/// ```text
/// DstTy dst = extract(src, lane) [SrcTy];
/// DstTy dst = insert(vec, scalar, lane);
/// DstTy dst = splat(src);
/// DstTy dst = shuffle(src, idx);
/// TypeId dst = select(cond, a, b);
/// DstTy dst = reduce_add(src);
/// DstTy dst = reduce_mul(src);
/// DstTy dst = reduce_and(src);
/// DstTy dst = reduce_or(src);
/// DstTy dst = reduce_xor(src);
/// DstTy dst = reduce_min(src);
/// DstTy dst = reduce_max(src);
/// bool  dst = all_true(src, lanes);
/// bool  dst = any_true(src, lanes);
/// DstTy dst = narrow_sat(lo, hi);
/// DstTy dst = widen_lo SrcTy src;
/// DstTy dst = widen_hi SrcTy src;
/// ```
///
/// ## Memory — allocators
/// ```text
/// alloc_stack dst size_lit align_lit;
/// heap_alloc  dst sz al;
/// heap_realloc dst ptr sz al;
/// heap_alloc_zeroed dst count sz al;
/// heap_free ptr;
/// bounds_check ptr region_size offset access_size;
/// ```
///
/// ## Memory — load / store
/// ```text
/// load      TypeId dst <- ptr;
/// store     TypeId ptr <- val;
/// load_off  TypeId dst <- ptr[offset_lit];
/// store_off TypeId ptr[offset_lit] <- val;
/// gep TypeId dst = ptr + offset_reg;
/// mem_zero ptr sz;
/// mem_copy dst src sz;
/// mem_set  ptr val sz;
/// mem_move dst src sz;
/// ```
///
/// ## Atomics  (order = Relaxed | Acquire | Release | AcqRel | SeqCst)
/// ```text
/// atomic_load  TypeId dst = ptr [order];
/// atomic_store TypeId ptr <- val [order];
/// atomic_add   TypeId old = ptr += val [order];
/// atomic_sub   TypeId old = ptr -= val [order];
/// atomic_and   TypeId old = ptr &= val [order];
/// atomic_or    TypeId old = ptr |= val [order];
/// atomic_xor   TypeId old = ptr ^= val [order];
/// atomic_swap  TypeId old = ptr <=> val [order];
/// atomic_cas   TypeId old, ok = ptr(exp -> des) [succ_order, fail_order];
/// fence [order];
/// ```
///
/// ## Control flow
/// ```text
/// @label_name;
/// jump label;
/// branch      cond => then_lbl, else_lbl;
/// branch_zero cond => zero_lbl, nonzero_lbl;
/// ret TypeId val;
/// ret;
/// trap TrapCode;
/// switch idx default => [lbl0, lbl1, ...];
/// ```
///
/// ## Guards
/// ```text
/// guard          cond, resume_pc, msg;
/// guard_non_null ptr, resume_pc;
/// guard_in_range TypeId val, resume_pc;
/// guard_alloc    ptr, resume_pc;
/// ```
///
/// ## Calls
/// ```text
/// call          TypeId dst = fn_id(a, b, ...);
/// call_tail     fn_id(a, b, ...);
/// call_ffi      TypeId dst = symbol_id CallingConv (a, b, ...);
/// make_callback dst = fn_id CallingConv;
/// destroy_callback cb_ptr;
/// ```
///
/// ## Intrinsics
/// ```text
/// size_of    dst [TypeId];
/// align_of   dst [TypeId];
/// lane_count dst [TypeId];
/// call_depth dst;
/// prefetch ptr, read,  Locality;
/// prefetch ptr, write, Locality;
/// mem_barrier;
/// spin_hint;
/// breakpoint;
/// ```
#[macro_export]
macro_rules! vm_code {

    // =========================================================================
    // MARK: Entry point — two-pass
    //
    // Pass 1: scan for @label, emit `let label = f.alloc_label()` for each.
    // Pass 2: emit instructions, bind labels with `f.bind_label(label, None)`.
    // =========================================================================

    ($f:ident; $($body:tt)*) => {{
        $crate::vm_code!(@alloc $f; [] [$($body)*]);
    }};

    // =========================================================================
    // MARK: Pass 1 — label allocation
    // =========================================================================

    // Found @label — emit the let binding, move token through, keep scanning.
    (@alloc $f:ident; [$($done:tt)*] [@ $lbl:ident ; $($rest:tt)*]) => {
        let $lbl = $f.alloc_label();
        $crate::vm_code!(@alloc $f; [$($done)* @ $lbl ;] [$($rest)*]);
    };
    // Any other token — move it through unchanged.
    (@alloc $f:ident; [$($done:tt)*] [$t:tt $($rest:tt)*]) => {
        $crate::vm_code!(@alloc $f; [$($done)* $t] [$($rest)*]);
    };
    // Pass 1 done — hand the reconstructed token stream to the emit pass.
    (@alloc $f:ident; [$($body:tt)*] []) => {
        $crate::vm_code!(@stmts $f; $($body)*);
    };

    // =========================================================================
    // MARK: Pass 2 — instruction emission
    // =========================================================================

    (@stmts $f:ident;) => {};

    // =========================================================================
    // MARK: Constants
    // =========================================================================

    (@stmts $f:ident; $ty:ident $dst:ident int($val:literal); $($rest:tt)*) => {
        $f.const_int(None, $ty, $dst, $val as i128);
        $crate::vm_code!(@stmts $f; $($rest)*)
    };
    (@stmts $f:ident; $ty:ident $dst:ident float($val:literal); $($rest:tt)*) => {
        $f.const_float(None, $ty, $dst, $val as f64);
        $crate::vm_code!(@stmts $f; $($rest)*)
    };
    (@stmts $f:ident; $ty:ident $dst:ident bool(true); $($rest:tt)*) => {
        $f.const_bool(None, $ty, $dst, true);
        $crate::vm_code!(@stmts $f; $($rest)*)
    };
    (@stmts $f:ident; $ty:ident $dst:ident bool(false); $($rest:tt)*) => {
        $f.const_bool(None, $ty, $dst, false);
        $crate::vm_code!(@stmts $f; $($rest)*)
    };
    (@stmts $f:ident; $ty:ident $dst:ident char($val:literal); $($rest:tt)*) => {
        $f.const_char(None, $ty, $dst, $val);
        $crate::vm_code!(@stmts $f; $($rest)*)
    };
    (@stmts $f:ident; $ty:ident $dst:ident null; $($rest:tt)*) => {
        $f.const_null(None, $ty, $dst);
        $crate::vm_code!(@stmts $f; $($rest)*)
    };
    (@stmts $f:ident; $ty:ident $dst:ident undef; $($rest:tt)*) => {
        $f.undef(None, $ty, $dst);
        $crate::vm_code!(@stmts $f; $($rest)*)
    };
    (@stmts $f:ident; $ty:ident $dst:ident data($did:ident); $($rest:tt)*) => {
        $f.const_data(None, $ty, $dst, $did);
        $crate::vm_code!(@stmts $f; $($rest)*)
    };

// ── u8 ────────────────────────────────────────────────────────────────────

    (@stmts $f:ident; $ty:ident $dst:ident simd_u8([$($v:expr),* $(,)?]); $($rest:tt)*) => {
        $f.const_inline_data(None, $ty, $dst,
            $crate::_vm_simd_literal!($crate::dsl::simd_bytes_u8, u8, [$($v),*]));
        $crate::vm_code!(@stmts $f; $($rest)*)
    };
    (@stmts $f:ident; $ty:ident $dst:ident simd_u8_splat($val:expr); $($rest:tt)*) => {
        $f.const_inline_data(None, $ty, $dst,
            $crate::dsl::simd_bytes_u8_splat($val as u8));
        $crate::vm_code!(@stmts $f; $($rest)*)
    };
    (@stmts $f:ident; $ty:ident $dst:ident simd_u8($vals:expr); $($rest:tt)*) => {
        $f.const_inline_data(None, $ty, $dst,
            $crate::dsl::simd_bytes_u8(&$vals));
        $crate::vm_code!(@stmts $f; $($rest)*)
    };

    // ── i8 ────────────────────────────────────────────────────────────────────

    (@stmts $f:ident; $ty:ident $dst:ident simd_i8([$($v:expr),* $(,)?]); $($rest:tt)*) => {
        $f.const_inline_data(None, $ty, $dst,
            $crate::_vm_simd_literal!($crate::dsl::simd_bytes_i8, i8, [$($v),*]));
        $crate::vm_code!(@stmts $f; $($rest)*)
    };
    (@stmts $f:ident; $ty:ident $dst:ident simd_i8_splat($val:expr); $($rest:tt)*) => {
        $f.const_inline_data(None, $ty, $dst,
            $crate::dsl::simd_bytes_i8_splat($val as i8));
        $crate::vm_code!(@stmts $f; $($rest)*)
    };
    (@stmts $f:ident; $ty:ident $dst:ident simd_i8($vals:expr); $($rest:tt)*) => {
        $f.const_inline_data(None, $ty, $dst,
            $crate::dsl::simd_bytes_i8(&$vals));
        $crate::vm_code!(@stmts $f; $($rest)*)
    };

    // ── u16 ───────────────────────────────────────────────────────────────────

    (@stmts $f:ident; $ty:ident $dst:ident simd_u16([$($v:expr),* $(,)?]); $($rest:tt)*) => {
        $f.const_inline_data(None, $ty, $dst,
            $crate::_vm_simd_literal!($crate::dsl::simd_bytes_u16, u16, [$($v),*]));
        $crate::vm_code!(@stmts $f; $($rest)*)
    };
    (@stmts $f:ident; $ty:ident $dst:ident simd_u16_splat($val:expr); $($rest:tt)*) => {
        $f.const_inline_data(None, $ty, $dst,
            $crate::dsl::simd_bytes_u16_splat($val as u16));
        $crate::vm_code!(@stmts $f; $($rest)*)
    };
    (@stmts $f:ident; $ty:ident $dst:ident simd_u16($vals:expr); $($rest:tt)*) => {
        $f.const_inline_data(None, $ty, $dst,
            $crate::dsl::simd_bytes_u16(&$vals));
        $crate::vm_code!(@stmts $f; $($rest)*)
    };

    // ── i16 ───────────────────────────────────────────────────────────────────

    (@stmts $f:ident; $ty:ident $dst:ident simd_i16([$($v:expr),* $(,)?]); $($rest:tt)*) => {
        $f.const_inline_data(None, $ty, $dst,
            $crate::_vm_simd_literal!($crate::dsl::simd_bytes_i16, i16, [$($v),*]));
        $crate::vm_code!(@stmts $f; $($rest)*)
    };
    (@stmts $f:ident; $ty:ident $dst:ident simd_i16_splat($val:expr); $($rest:tt)*) => {
        $f.const_inline_data(None, $ty, $dst,
            $crate::dsl::simd_bytes_i16_splat($val as i16));
        $crate::vm_code!(@stmts $f; $($rest)*)
    };
    (@stmts $f:ident; $ty:ident $dst:ident simd_i16($vals:expr); $($rest:tt)*) => {
        $f.const_inline_data(None, $ty, $dst,
            $crate::dsl::simd_bytes_i16(&$vals));
        $crate::vm_code!(@stmts $f; $($rest)*)
    };

    // ── u32 ───────────────────────────────────────────────────────────────────

    (@stmts $f:ident; $ty:ident $dst:ident simd_u32([$($v:expr),* $(,)?]); $($rest:tt)*) => {
        $f.const_inline_data(None, $ty, $dst,
            $crate::_vm_simd_literal!($crate::dsl::simd_bytes_u32, u32, [$($v),*]));
        $crate::vm_code!(@stmts $f; $($rest)*)
    };
    (@stmts $f:ident; $ty:ident $dst:ident simd_u32_splat($val:expr); $($rest:tt)*) => {
        $f.const_inline_data(None, $ty, $dst,
            $crate::dsl::simd_bytes_u32_splat($val as u32));
        $crate::vm_code!(@stmts $f; $($rest)*)
    };
    (@stmts $f:ident; $ty:ident $dst:ident simd_u32($vals:expr); $($rest:tt)*) => {
        $f.const_inline_data(None, $ty, $dst,
            $crate::dsl::simd_bytes_u32(&$vals));
        $crate::vm_code!(@stmts $f; $($rest)*)
    };

    // ── i32 ───────────────────────────────────────────────────────────────────

    (@stmts $f:ident; $ty:ident $dst:ident simd_i32([$($v:expr),* $(,)?]); $($rest:tt)*) => {
        $f.const_inline_data(None, $ty, $dst,
            $crate::_vm_simd_literal!($crate::dsl::simd_bytes_i32, i32, [$($v),*]));
        $crate::vm_code!(@stmts $f; $($rest)*)
    };
    (@stmts $f:ident; $ty:ident $dst:ident simd_i32_splat($val:expr); $($rest:tt)*) => {
        $f.const_inline_data(None, $ty, $dst,
            $crate::dsl::simd_bytes_i32_splat($val as i32));
        $crate::vm_code!(@stmts $f; $($rest)*)
    };
    (@stmts $f:ident; $ty:ident $dst:ident simd_i32($vals:expr); $($rest:tt)*) => {
        $f.const_inline_data(None, $ty, $dst,
            $crate::dsl::simd_bytes_i32(&$vals));
        $crate::vm_code!(@stmts $f; $($rest)*)
    };

    // ── u64 ───────────────────────────────────────────────────────────────────

    (@stmts $f:ident; $ty:ident $dst:ident simd_u64([$($v:expr),* $(,)?]); $($rest:tt)*) => {
        $f.const_inline_data(None, $ty, $dst,
            $crate::_vm_simd_literal!($crate::dsl::simd_bytes_u64, u64, [$($v),*]));
        $crate::vm_code!(@stmts $f; $($rest)*)
    };
    (@stmts $f:ident; $ty:ident $dst:ident simd_u64_splat($val:expr); $($rest:tt)*) => {
        $f.const_inline_data(None, $ty, $dst,
            $crate::dsl::simd_bytes_u64_splat($val as u64));
        $crate::vm_code!(@stmts $f; $($rest)*)
    };
    (@stmts $f:ident; $ty:ident $dst:ident simd_u64($vals:expr); $($rest:tt)*) => {
        $f.const_inline_data(None, $ty, $dst,
            $crate::dsl::simd_bytes_u64(&$vals));
        $crate::vm_code!(@stmts $f; $($rest)*)
    };

    // ── i64 ───────────────────────────────────────────────────────────────────

    (@stmts $f:ident; $ty:ident $dst:ident simd_i64([$($v:expr),* $(,)?]); $($rest:tt)*) => {
        $f.const_inline_data(None, $ty, $dst,
            $crate::_vm_simd_literal!($crate::dsl::simd_bytes_i64, i64, [$($v),*]));
        $crate::vm_code!(@stmts $f; $($rest)*)
    };
    (@stmts $f:ident; $ty:ident $dst:ident simd_i64_splat($val:expr); $($rest:tt)*) => {
        $f.const_inline_data(None, $ty, $dst,
            $crate::dsl::simd_bytes_i64_splat($val as i64));
        $crate::vm_code!(@stmts $f; $($rest)*)
    };
    (@stmts $f:ident; $ty:ident $dst:ident simd_i64($vals:expr); $($rest:tt)*) => {
        $f.const_inline_data(None, $ty, $dst,
            $crate::dsl::simd_bytes_i64(&$vals));
        $crate::vm_code!(@stmts $f; $($rest)*)
    };

    // ── u128 ──────────────────────────────────────────────────────────────────

    (@stmts $f:ident; $ty:ident $dst:ident simd_u128([$($v:expr),* $(,)?]); $($rest:tt)*) => {
        $f.const_inline_data(None, $ty, $dst,
            $crate::_vm_simd_literal!($crate::dsl::simd_bytes_u128, u128, [$($v),*]));
        $crate::vm_code!(@stmts $f; $($rest)*)
    };
    (@stmts $f:ident; $ty:ident $dst:ident simd_u128_splat($val:expr); $($rest:tt)*) => {
        $f.const_inline_data(None, $ty, $dst,
            $crate::dsl::simd_bytes_u128_splat($val as u128));
        $crate::vm_code!(@stmts $f; $($rest)*)
    };
    (@stmts $f:ident; $ty:ident $dst:ident simd_u128($vals:expr); $($rest:tt)*) => {
        $f.const_inline_data(None, $ty, $dst,
            $crate::dsl::simd_bytes_u128(&$vals));
        $crate::vm_code!(@stmts $f; $($rest)*)
    };

    // ── i128 ──────────────────────────────────────────────────────────────────

    (@stmts $f:ident; $ty:ident $dst:ident simd_i128([$($v:expr),* $(,)?]); $($rest:tt)*) => {
        $f.const_inline_data(None, $ty, $dst,
            $crate::_vm_simd_literal!($crate::dsl::simd_bytes_i128, i128, [$($v),*]));
        $crate::vm_code!(@stmts $f; $($rest)*)
    };
    (@stmts $f:ident; $ty:ident $dst:ident simd_i128_splat($val:expr); $($rest:tt)*) => {
        $f.const_inline_data(None, $ty, $dst,
            $crate::dsl::simd_bytes_i128_splat($val as i128));
        $crate::vm_code!(@stmts $f; $($rest)*)
    };
    (@stmts $f:ident; $ty:ident $dst:ident simd_i128($vals:expr); $($rest:tt)*) => {
        $f.const_inline_data(None, $ty, $dst,
            $crate::dsl::simd_bytes_i128(&$vals));
        $crate::vm_code!(@stmts $f; $($rest)*)
    };

    // ── usize ─────────────────────────────────────────────────────────────────

    (@stmts $f:ident; $ty:ident $dst:ident simd_usize([$($v:expr),* $(,)?]); $($rest:tt)*) => {
        $f.const_inline_data(None, $ty, $dst,
            $crate::_vm_simd_literal!($crate::dsl::simd_bytes_usize, usize, [$($v),*]));
        $crate::vm_code!(@stmts $f; $($rest)*)
    };
    (@stmts $f:ident; $ty:ident $dst:ident simd_usize_splat($val:expr); $($rest:tt)*) => {
        $f.const_inline_data(None, $ty, $dst,
            $crate::dsl::simd_bytes_usize_splat($val as usize));
        $crate::vm_code!(@stmts $f; $($rest)*)
    };
    (@stmts $f:ident; $ty:ident $dst:ident simd_usize($vals:expr); $($rest:tt)*) => {
        $f.const_inline_data(None, $ty, $dst,
            $crate::dsl::simd_bytes_usize(&$vals));
        $crate::vm_code!(@stmts $f; $($rest)*)
    };

    // ── isize ─────────────────────────────────────────────────────────────────

    (@stmts $f:ident; $ty:ident $dst:ident simd_isize([$($v:expr),* $(,)?]); $($rest:tt)*) => {
        $f.const_inline_data(None, $ty, $dst,
            $crate::_vm_simd_literal!($crate::dsl::simd_bytes_isize, isize, [$($v),*]));
        $crate::vm_code!(@stmts $f; $($rest)*)
    };
    (@stmts $f:ident; $ty:ident $dst:ident simd_isize_splat($val:expr); $($rest:tt)*) => {
        $f.const_inline_data(None, $ty, $dst,
            $crate::dsl::simd_bytes_isize_splat($val as isize));
        $crate::vm_code!(@stmts $f; $($rest)*)
    };
    (@stmts $f:ident; $ty:ident $dst:ident simd_isize($vals:expr); $($rest:tt)*) => {
        $f.const_inline_data(None, $ty, $dst,
            $crate::dsl::simd_bytes_isize(&$vals));
        $crate::vm_code!(@stmts $f; $($rest)*)
    };

    // ── f32 ───────────────────────────────────────────────────────────────────

    (@stmts $f:ident; $ty:ident $dst:ident simd_f32([$($v:expr),* $(,)?]); $($rest:tt)*) => {
        $f.const_inline_data(None, $ty, $dst,
            $crate::_vm_simd_literal!($crate::dsl::simd_bytes_f32, f32, [$($v),*]));
        $crate::vm_code!(@stmts $f; $($rest)*)
    };
    (@stmts $f:ident; $ty:ident $dst:ident simd_f32_splat($val:expr); $($rest:tt)*) => {
        $f.const_inline_data(None, $ty, $dst,
            $crate::dsl::simd_bytes_f32_splat($val as f32));
        $crate::vm_code!(@stmts $f; $($rest)*)
    };
    (@stmts $f:ident; $ty:ident $dst:ident simd_f32($vals:expr); $($rest:tt)*) => {
        $f.const_inline_data(None, $ty, $dst,
            $crate::dsl::simd_bytes_f32(&$vals));
        $crate::vm_code!(@stmts $f; $($rest)*)
    };

    // ── f64 ───────────────────────────────────────────────────────────────────

    (@stmts $f:ident; $ty:ident $dst:ident simd_f64([$($v:expr),* $(,)?]); $($rest:tt)*) => {
        $f.const_inline_data(None, $ty, $dst,
            $crate::_vm_simd_literal!($crate::dsl::simd_bytes_f64, f64, [$($v),*]));
        $crate::vm_code!(@stmts $f; $($rest)*)
    };
    (@stmts $f:ident; $ty:ident $dst:ident simd_f64_splat($val:expr); $($rest:tt)*) => {
        $f.const_inline_data(None, $ty, $dst,
            $crate::dsl::simd_bytes_f64_splat($val as f64));
        $crate::vm_code!(@stmts $f; $($rest)*)
    };
    (@stmts $f:ident; $ty:ident $dst:ident simd_f64($vals:expr); $($rest:tt)*) => {
        $f.const_inline_data(None, $ty, $dst,
            $crate::dsl::simd_bytes_f64(&$vals));
        $crate::vm_code!(@stmts $f; $($rest)*)
    };

    // =========================================================================
    // MARK: Addresses
    // =========================================================================

    (@stmts $f:ident; func_addr $dst:ident = $fid:ident; $($rest:tt)*) => {
        $f.func_addr(None, $dst, $fid);
        $crate::vm_code!(@stmts $f; $($rest)*)
    };
    (@stmts $f:ident; extern_addr $dst:ident = $eid:ident; $($rest:tt)*) => {
        $f.extern_addr(None, $dst, $eid);
        $crate::vm_code!(@stmts $f; $($rest)*)
    };
    (@stmts $f:ident; static_addr $dst:ident = $sid:ident; $($rest:tt)*) => {
        $f.static_addr(None, $dst, $sid);
        $crate::vm_code!(@stmts $f; $($rest)*)
    };
    (@stmts $f:ident; data_addr $dst:ident = $did:ident; $($rest:tt)*) => {
        $f.data_addr(None, $dst, $did);
        $crate::vm_code!(@stmts $f; $($rest)*)
    };

    // =========================================================================
    // MARK: Integer arithmetic — binary
    // =========================================================================

    (@stmts $f:ident; $ty:ident $dst:ident = $l:ident + $r:ident; $($rest:tt)*) => {
        $f.add(None, $ty, $dst, $l, $r); $crate::vm_code!(@stmts $f; $($rest)*)
    };
    (@stmts $f:ident; $ty:ident $dst:ident = $l:ident - $r:ident; $($rest:tt)*) => {
        $f.sub(None, $ty, $dst, $l, $r); $crate::vm_code!(@stmts $f; $($rest)*)
    };
    (@stmts $f:ident; $ty:ident $dst:ident = $l:ident * $r:ident; $($rest:tt)*) => {
        $f.mul(None, $ty, $dst, $l, $r); $crate::vm_code!(@stmts $f; $($rest)*)
    };
    (@stmts $f:ident; $ty:ident $dst:ident = $l:ident /s $r:ident; $($rest:tt)*) => {
        $f.sdiv(None, $ty, $dst, $l, $r); $crate::vm_code!(@stmts $f; $($rest)*)
    };
    (@stmts $f:ident; $ty:ident $dst:ident = $l:ident /u $r:ident; $($rest:tt)*) => {
        $f.udiv(None, $ty, $dst, $l, $r); $crate::vm_code!(@stmts $f; $($rest)*)
    };
    (@stmts $f:ident; $ty:ident $dst:ident = $l:ident %s $r:ident; $($rest:tt)*) => {
        $f.srem(None, $ty, $dst, $l, $r); $crate::vm_code!(@stmts $f; $($rest)*)
    };
    (@stmts $f:ident; $ty:ident $dst:ident = $l:ident %u $r:ident; $($rest:tt)*) => {
        $f.urem(None, $ty, $dst, $l, $r); $crate::vm_code!(@stmts $f; $($rest)*)
    };
    (@stmts $f:ident; $ty:ident $dst:ident = $l:ident << $r:ident; $($rest:tt)*) => {
        $f.shl(None, $ty, $dst, $l, $r); $crate::vm_code!(@stmts $f; $($rest)*)
    };
    (@stmts $f:ident; $ty:ident $dst:ident = $l:ident >>l $r:ident; $($rest:tt)*) => {
        $f.lshr(None, $ty, $dst, $l, $r); $crate::vm_code!(@stmts $f; $($rest)*)
    };
    (@stmts $f:ident; $ty:ident $dst:ident = $l:ident >>a $r:ident; $($rest:tt)*) => {
        $f.ashr(None, $ty, $dst, $l, $r); $crate::vm_code!(@stmts $f; $($rest)*)
    };
    (@stmts $f:ident; $ty:ident $dst:ident = $l:ident & $r:ident; $($rest:tt)*) => {
        $f.and(None, $ty, $dst, $l, $r); $crate::vm_code!(@stmts $f; $($rest)*)
    };
    (@stmts $f:ident; $ty:ident $dst:ident = $l:ident | $r:ident; $($rest:tt)*) => {
        $f.or(None, $ty, $dst, $l, $r); $crate::vm_code!(@stmts $f; $($rest)*)
    };
    (@stmts $f:ident; $ty:ident $dst:ident = $l:ident ^ $r:ident; $($rest:tt)*) => {
        $f.xor(None, $ty, $dst, $l, $r); $crate::vm_code!(@stmts $f; $($rest)*)
    };
    (@stmts $f:ident; $ty:ident $dst:ident = $l:ident rol $r:ident; $($rest:tt)*) => {
        $f.rol(None, $ty, $dst, $l, $r); $crate::vm_code!(@stmts $f; $($rest)*)
    };
    (@stmts $f:ident; $ty:ident $dst:ident = $l:ident ror $r:ident; $($rest:tt)*) => {
        $f.ror(None, $ty, $dst, $l, $r); $crate::vm_code!(@stmts $f; $($rest)*)
    };
    (@stmts $f:ident; $ty:ident $dst:ident = $l:ident smin $r:ident; $($rest:tt)*) => {
        $f.smin(None, $ty, $dst, $l, $r); $crate::vm_code!(@stmts $f; $($rest)*)
    };
    (@stmts $f:ident; $ty:ident $dst:ident = $l:ident smax $r:ident; $($rest:tt)*) => {
        $f.smax(None, $ty, $dst, $l, $r); $crate::vm_code!(@stmts $f; $($rest)*)
    };
    (@stmts $f:ident; $ty:ident $dst:ident = $l:ident umin $r:ident; $($rest:tt)*) => {
        $f.umin(None, $ty, $dst, $l, $r); $crate::vm_code!(@stmts $f; $($rest)*)
    };
    (@stmts $f:ident; $ty:ident $dst:ident = $l:ident umax $r:ident; $($rest:tt)*) => {
        $f.umax(None, $ty, $dst, $l, $r); $crate::vm_code!(@stmts $f; $($rest)*)
    };
    (@stmts $f:ident; $ty:ident $dst:ident = $l:ident sadd_sat $r:ident; $($rest:tt)*) => {
        $f.sadd_sat(None, $ty, $dst, $l, $r); $crate::vm_code!(@stmts $f; $($rest)*)
    };
    (@stmts $f:ident; $ty:ident $dst:ident = $l:ident uadd_sat $r:ident; $($rest:tt)*) => {
        $f.uadd_sat(None, $ty, $dst, $l, $r); $crate::vm_code!(@stmts $f; $($rest)*)
    };
    (@stmts $f:ident; $ty:ident $dst:ident = $l:ident ssub_sat $r:ident; $($rest:tt)*) => {
        $f.ssub_sat(None, $ty, $dst, $l, $r); $crate::vm_code!(@stmts $f; $($rest)*)
    };
    (@stmts $f:ident; $ty:ident $dst:ident = $l:ident usub_sat $r:ident; $($rest:tt)*) => {
        $f.usub_sat(None, $ty, $dst, $l, $r); $crate::vm_code!(@stmts $f; $($rest)*)
    };

    // ── Overflow-checked ─────────────────────────────────────────────────────

    (@stmts $f:ident; $ty:ident $dst:ident, $ov:ident = $l:ident sadd_ov $r:ident; $($rest:tt)*) => {
        $f.sadd_ov(None, $ty, $dst, $ov, $l, $r); $crate::vm_code!(@stmts $f; $($rest)*)
    };
    (@stmts $f:ident; $ty:ident $dst:ident, $ov:ident = $l:ident uadd_ov $r:ident; $($rest:tt)*) => {
        $f.uadd_ov(None, $ty, $dst, $ov, $l, $r); $crate::vm_code!(@stmts $f; $($rest)*)
    };
    (@stmts $f:ident; $ty:ident $dst:ident, $ov:ident = $l:ident ssub_ov $r:ident; $($rest:tt)*) => {
        $f.ssub_ov(None, $ty, $dst, $ov, $l, $r); $crate::vm_code!(@stmts $f; $($rest)*)
    };
    (@stmts $f:ident; $ty:ident $dst:ident, $ov:ident = $l:ident usub_ov $r:ident; $($rest:tt)*) => {
        $f.usub_ov(None, $ty, $dst, $ov, $l, $r); $crate::vm_code!(@stmts $f; $($rest)*)
    };
    (@stmts $f:ident; $ty:ident $dst:ident, $ov:ident = $l:ident smul_ov $r:ident; $($rest:tt)*) => {
        $f.smul_ov(None, $ty, $dst, $ov, $l, $r); $crate::vm_code!(@stmts $f; $($rest)*)
    };
    (@stmts $f:ident; $ty:ident $dst:ident, $ov:ident = $l:ident umul_ov $r:ident; $($rest:tt)*) => {
        $f.umul_ov(None, $ty, $dst, $ov, $l, $r); $crate::vm_code!(@stmts $f; $($rest)*)
    };

    // =========================================================================
    // MARK: Carry / borrow arithmetic
    // =========================================================================

    // ty dst, cout = lhs uadd_carry rhs, cin;
    (@stmts $f:ident; $ty:ident $dst:ident, $cout:ident = $l:ident uadd_carry $r:ident, $cin:ident; $($rest:tt)*) => {
        $f.uadd_carry(None, $ty, $dst, $cout, $l, $r, $cin);
        $crate::vm_code!(@stmts $f; $($rest)*)
    };

    // ty dst, cout = lhs usub_borrow rhs, cin;
    (@stmts $f:ident; $ty:ident $dst:ident, $cout:ident = $l:ident usub_borrow $r:ident, $cin:ident; $($rest:tt)*) => {
        $f.usub_borrow(None, $ty, $dst, $cout, $l, $r, $cin);
        $crate::vm_code!(@stmts $f; $($rest)*)
    };

    // ── Unary ────────────────────────────────────────────────────────────────

    (@stmts $f:ident; $ty:ident $dst:ident = - $src:ident; $($rest:tt)*) => {
        $f.neg(None, $ty, $dst, $src); $crate::vm_code!(@stmts $f; $($rest)*)
    };
    (@stmts $f:ident; $ty:ident $dst:ident = ~ $src:ident; $($rest:tt)*) => {
        $f.not(None, $ty, $dst, $src); $crate::vm_code!(@stmts $f; $($rest)*)
    };
    (@stmts $f:ident; $ty:ident $dst:ident = clz($src:ident); $($rest:tt)*) => {
        $f.clz(None, $ty, $dst, $src); $crate::vm_code!(@stmts $f; $($rest)*)
    };
    (@stmts $f:ident; $ty:ident $dst:ident = ctz($src:ident); $($rest:tt)*) => {
        $f.ctz(None, $ty, $dst, $src); $crate::vm_code!(@stmts $f; $($rest)*)
    };
    (@stmts $f:ident; $ty:ident $dst:ident = popcnt($src:ident); $($rest:tt)*) => {
        $f.popcnt(None, $ty, $dst, $src); $crate::vm_code!(@stmts $f; $($rest)*)
    };
    (@stmts $f:ident; $ty:ident $dst:ident = bswap($src:ident); $($rest:tt)*) => {
        $f.bswap(None, $ty, $dst, $src); $crate::vm_code!(@stmts $f; $($rest)*)
    };
    (@stmts $f:ident; $ty:ident $dst:ident = absi($src:ident); $($rest:tt)*) => {
        $f.absi(None, $ty, $dst, $src); $crate::vm_code!(@stmts $f; $($rest)*)
    };

    // =========================================================================
    // MARK: Float arithmetic
    // =========================================================================

    (@stmts $f:ident; $ty:ident $dst:ident = $l:ident f+       $r:ident; $($rest:tt)*) => { $f.fadd(None, $ty, $dst, $l, $r);      $crate::vm_code!(@stmts $f; $($rest)*) };
    (@stmts $f:ident; $ty:ident $dst:ident = $l:ident f-       $r:ident; $($rest:tt)*) => { $f.fsub(None, $ty, $dst, $l, $r);      $crate::vm_code!(@stmts $f; $($rest)*) };
    (@stmts $f:ident; $ty:ident $dst:ident = $l:ident f*       $r:ident; $($rest:tt)*) => { $f.fmul(None, $ty, $dst, $l, $r);      $crate::vm_code!(@stmts $f; $($rest)*) };
    (@stmts $f:ident; $ty:ident $dst:ident = $l:ident f/       $r:ident; $($rest:tt)*) => { $f.fdiv(None, $ty, $dst, $l, $r);      $crate::vm_code!(@stmts $f; $($rest)*) };
    (@stmts $f:ident; $ty:ident $dst:ident = $l:ident f%       $r:ident; $($rest:tt)*) => { $f.frem(None, $ty, $dst, $l, $r);      $crate::vm_code!(@stmts $f; $($rest)*) };
    (@stmts $f:ident; $ty:ident $dst:ident = $l:ident fmin     $r:ident; $($rest:tt)*) => { $f.fmin(None, $ty, $dst, $l, $r);      $crate::vm_code!(@stmts $f; $($rest)*) };
    (@stmts $f:ident; $ty:ident $dst:ident = $l:ident fmax     $r:ident; $($rest:tt)*) => { $f.fmax(None, $ty, $dst, $l, $r);      $crate::vm_code!(@stmts $f; $($rest)*) };
    (@stmts $f:ident; $ty:ident $dst:ident = $l:ident fcopysign $r:ident; $($rest:tt)*) => { $f.fcopysign(None, $ty, $dst, $l, $r); $crate::vm_code!(@stmts $f; $($rest)*) };
    (@stmts $f:ident; $ty:ident $dst:ident = -f $src:ident; $($rest:tt)*) => {
        $f.fneg(None, $ty, $dst, $src); $crate::vm_code!(@stmts $f; $($rest)*)
    };
    (@stmts $f:ident; $ty:ident $dst:ident = |f $src:ident |; $($rest:tt)*) => {
        $f.fabs(None, $ty, $dst, $src); $crate::vm_code!(@stmts $f; $($rest)*)
    };
    (@stmts $f:ident; $ty:ident $dst:ident = sqrt($src:ident);   $($rest:tt)*) => { $f.fsqrt(None, $ty, $dst, $src);  $crate::vm_code!(@stmts $f; $($rest)*) };
    (@stmts $f:ident; $ty:ident $dst:ident = floor($src:ident);  $($rest:tt)*) => { $f.ffloor(None, $ty, $dst, $src); $crate::vm_code!(@stmts $f; $($rest)*) };
    (@stmts $f:ident; $ty:ident $dst:ident = ceil($src:ident);   $($rest:tt)*) => { $f.fceil(None, $ty, $dst, $src);  $crate::vm_code!(@stmts $f; $($rest)*) };
    (@stmts $f:ident; $ty:ident $dst:ident = ftrunc($src:ident); $($rest:tt)*) => { $f.ftrunc(None, $ty, $dst, $src); $crate::vm_code!(@stmts $f; $($rest)*) };
    (@stmts $f:ident; $ty:ident $dst:ident = fround($src:ident); $($rest:tt)*) => { $f.fround(None, $ty, $dst, $src); $crate::vm_code!(@stmts $f; $($rest)*) };
    (@stmts $f:ident; $ty:ident $dst:ident = fma($a:ident, $b:ident, $c:ident); $($rest:tt)*) => {
        $f.fma(None, $ty, $dst, $a, $b, $c); $crate::vm_code!(@stmts $f; $($rest)*)
    };

    // ── Float predicates ─────────────────────────────────────────────────────

    (@stmts $f:ident; bool $dst:ident = isnan($src:ident)    [$sty:ident]; $($rest:tt)*) => { $f.fis_nan(None, $sty, $dst, $src);    $crate::vm_code!(@stmts $f; $($rest)*) };
    (@stmts $f:ident; bool $dst:ident = isinf($src:ident)    [$sty:ident]; $($rest:tt)*) => { $f.fis_inf(None, $sty, $dst, $src);    $crate::vm_code!(@stmts $f; $($rest)*) };
    (@stmts $f:ident; bool $dst:ident = isfinite($src:ident) [$sty:ident]; $($rest:tt)*) => { $f.fis_finite(None, $sty, $dst, $src); $crate::vm_code!(@stmts $f; $($rest)*) };

    // =========================================================================
    // MARK: Comparisons
    // =========================================================================

    // Integer
    (@stmts $f:ident; bool $dst:ident = $l:ident ==  $r:ident [$ty:ident]; $($rest:tt)*) => { $f.cmp_eq(None,  $ty, $dst, $l, $r); $crate::vm_code!(@stmts $f; $($rest)*) };
    (@stmts $f:ident; bool $dst:ident = $l:ident !=  $r:ident [$ty:ident]; $($rest:tt)*) => { $f.cmp_ne(None,  $ty, $dst, $l, $r); $crate::vm_code!(@stmts $f; $($rest)*) };
    (@stmts $f:ident; bool $dst:ident = $l:ident <s  $r:ident [$ty:ident]; $($rest:tt)*) => { $f.cmp_slt(None, $ty, $dst, $l, $r); $crate::vm_code!(@stmts $f; $($rest)*) };
    (@stmts $f:ident; bool $dst:ident = $l:ident <=s $r:ident [$ty:ident]; $($rest:tt)*) => { $f.cmp_sle(None, $ty, $dst, $l, $r); $crate::vm_code!(@stmts $f; $($rest)*) };
    (@stmts $f:ident; bool $dst:ident = $l:ident >s  $r:ident [$ty:ident]; $($rest:tt)*) => { $f.cmp_sgt(None, $ty, $dst, $l, $r); $crate::vm_code!(@stmts $f; $($rest)*) };
    (@stmts $f:ident; bool $dst:ident = $l:ident >=s $r:ident [$ty:ident]; $($rest:tt)*) => { $f.cmp_sge(None, $ty, $dst, $l, $r); $crate::vm_code!(@stmts $f; $($rest)*) };
    (@stmts $f:ident; bool $dst:ident = $l:ident <u  $r:ident [$ty:ident]; $($rest:tt)*) => { $f.cmp_ult(None, $ty, $dst, $l, $r); $crate::vm_code!(@stmts $f; $($rest)*) };
    (@stmts $f:ident; bool $dst:ident = $l:ident <=u $r:ident [$ty:ident]; $($rest:tt)*) => { $f.cmp_ule(None, $ty, $dst, $l, $r); $crate::vm_code!(@stmts $f; $($rest)*) };
    (@stmts $f:ident; bool $dst:ident = $l:ident >u  $r:ident [$ty:ident]; $($rest:tt)*) => { $f.cmp_ugt(None, $ty, $dst, $l, $r); $crate::vm_code!(@stmts $f; $($rest)*) };
    (@stmts $f:ident; bool $dst:ident = $l:ident >=u $r:ident [$ty:ident]; $($rest:tt)*) => { $f.cmp_uge(None, $ty, $dst, $l, $r); $crate::vm_code!(@stmts $f; $($rest)*) };
    // Ordered float
    (@stmts $f:ident; bool $dst:ident = $l:ident f==  $r:ident [$ty:ident]; $($rest:tt)*) => { $f.fcmp_oeq(None, $ty, $dst, $l, $r); $crate::vm_code!(@stmts $f; $($rest)*) };
    (@stmts $f:ident; bool $dst:ident = $l:ident f!=  $r:ident [$ty:ident]; $($rest:tt)*) => { $f.fcmp_one(None, $ty, $dst, $l, $r); $crate::vm_code!(@stmts $f; $($rest)*) };
    (@stmts $f:ident; bool $dst:ident = $l:ident f<   $r:ident [$ty:ident]; $($rest:tt)*) => { $f.fcmp_olt(None, $ty, $dst, $l, $r); $crate::vm_code!(@stmts $f; $($rest)*) };
    (@stmts $f:ident; bool $dst:ident = $l:ident f<=  $r:ident [$ty:ident]; $($rest:tt)*) => { $f.fcmp_ole(None, $ty, $dst, $l, $r); $crate::vm_code!(@stmts $f; $($rest)*) };
    (@stmts $f:ident; bool $dst:ident = $l:ident f>   $r:ident [$ty:ident]; $($rest:tt)*) => { $f.fcmp_ogt(None, $ty, $dst, $l, $r); $crate::vm_code!(@stmts $f; $($rest)*) };
    (@stmts $f:ident; bool $dst:ident = $l:ident f>=  $r:ident [$ty:ident]; $($rest:tt)*) => { $f.fcmp_oge(None, $ty, $dst, $l, $r); $crate::vm_code!(@stmts $f; $($rest)*) };
    // Unordered float
    (@stmts $f:ident; bool $dst:ident = $l:ident fu==  $r:ident [$ty:ident]; $($rest:tt)*) => { $f.fcmp_ueq(None, $ty, $dst, $l, $r); $crate::vm_code!(@stmts $f; $($rest)*) };
    (@stmts $f:ident; bool $dst:ident = $l:ident fu!=  $r:ident [$ty:ident]; $($rest:tt)*) => { $f.fcmp_une(None, $ty, $dst, $l, $r); $crate::vm_code!(@stmts $f; $($rest)*) };
    (@stmts $f:ident; bool $dst:ident = $l:ident fu<   $r:ident [$ty:ident]; $($rest:tt)*) => { $f.fcmp_ult(None, $ty, $dst, $l, $r); $crate::vm_code!(@stmts $f; $($rest)*) };
    (@stmts $f:ident; bool $dst:ident = $l:ident fu<=  $r:ident [$ty:ident]; $($rest:tt)*) => { $f.fcmp_ule(None, $ty, $dst, $l, $r); $crate::vm_code!(@stmts $f; $($rest)*) };
    (@stmts $f:ident; bool $dst:ident = $l:ident fu>   $r:ident [$ty:ident]; $($rest:tt)*) => { $f.fcmp_ugt(None, $ty, $dst, $l, $r); $crate::vm_code!(@stmts $f; $($rest)*) };
    (@stmts $f:ident; bool $dst:ident = $l:ident fu>=  $r:ident [$ty:ident]; $($rest:tt)*) => { $f.fcmp_uge(None, $ty, $dst, $l, $r); $crate::vm_code!(@stmts $f; $($rest)*) };

    // =========================================================================
    // MARK: Type conversions
    // =========================================================================

    (@stmts $f:ident; $dty:ident $dst:ident = zext     $sty:ident $src:ident; $($rest:tt)*) => { $f.zext(None, $dty, $dst, $sty, $src);       $crate::vm_code!(@stmts $f; $($rest)*) };
    (@stmts $f:ident; $dty:ident $dst:ident = sext     $sty:ident $src:ident; $($rest:tt)*) => { $f.sext(None, $dty, $dst, $sty, $src);       $crate::vm_code!(@stmts $f; $($rest)*) };
    (@stmts $f:ident; $dty:ident $dst:ident = trunc    $sty:ident $src:ident; $($rest:tt)*) => { $f.trunc_int(None, $dty, $dst, $sty, $src);  $crate::vm_code!(@stmts $f; $($rest)*) };
    (@stmts $f:ident; $dty:ident $dst:ident = sitofp   $sty:ident $src:ident; $($rest:tt)*) => { $f.si_to_fp(None, $dty, $dst, $sty, $src);   $crate::vm_code!(@stmts $f; $($rest)*) };
    (@stmts $f:ident; $dty:ident $dst:ident = uitofp   $sty:ident $src:ident; $($rest:tt)*) => { $f.ui_to_fp(None, $dty, $dst, $sty, $src);   $crate::vm_code!(@stmts $f; $($rest)*) };
    (@stmts $f:ident; $dty:ident $dst:ident = fptosi   $sty:ident $src:ident; $($rest:tt)*) => { $f.fp_to_si(None, $dty, $dst, $sty, $src);   $crate::vm_code!(@stmts $f; $($rest)*) };
    (@stmts $f:ident; $dty:ident $dst:ident = fptoui   $sty:ident $src:ident; $($rest:tt)*) => { $f.fp_to_ui(None, $dty, $dst, $sty, $src);   $crate::vm_code!(@stmts $f; $($rest)*) };
    (@stmts $f:ident; $dty:ident $dst:ident = fpext    $sty:ident $src:ident; $($rest:tt)*) => { $f.fp_ext(None, $dty, $dst, $sty, $src);     $crate::vm_code!(@stmts $f; $($rest)*) };
    (@stmts $f:ident; $dty:ident $dst:ident = fptrunc  $sty:ident $src:ident; $($rest:tt)*) => { $f.fp_trunc(None, $dty, $dst, $sty, $src);   $crate::vm_code!(@stmts $f; $($rest)*) };
    (@stmts $f:ident; $dty:ident $dst:ident = bitcast  $sty:ident $src:ident; $($rest:tt)*) => { $f.bitcast(None, $dty, $dst, $sty, $src);    $crate::vm_code!(@stmts $f; $($rest)*) };
    (@stmts $f:ident; $dty:ident $dst:ident = ptrtoint $sty:ident $src:ident; $($rest:tt)*) => { $f.ptr_to_int(None, $dty, $dst, $sty, $src); $crate::vm_code!(@stmts $f; $($rest)*) };
    (@stmts $f:ident; $dty:ident $dst:ident = inttoptr $sty:ident $src:ident; $($rest:tt)*) => { $f.int_to_ptr(None, $dty, $dst, $sty, $src); $crate::vm_code!(@stmts $f; $($rest)*) };
    (@stmts $f:ident; bool $dst:ident = isnull $src:ident; $($rest:tt)*) => {
        $f.is_null(None, $dst, $src); $crate::vm_code!(@stmts $f; $($rest)*)
    };

    // =========================================================================
    // MARK: Vector / lane ops
    // =========================================================================

    (@stmts $f:ident; $dty:ident $dst:ident = extract($src:ident, $lane:literal) [$_sty:ident]; $($rest:tt)*) => {
        $f.extract_lane(None, $dty, $dst, $src, $lane); $crate::vm_code!(@stmts $f; $($rest)*)
    };
    (@stmts $f:ident; $dty:ident $dst:ident = insert($vec:ident, $scalar:ident, $lane:literal); $($rest:tt)*) => {
        $f.insert_lane(None, $dty, $dst, $vec, $scalar, $lane); $crate::vm_code!(@stmts $f; $($rest)*)
    };
    (@stmts $f:ident; $dty:ident $dst:ident = splat($src:ident); $($rest:tt)*) => {
        $f.splat(None, $dty, $dst, $src); $crate::vm_code!(@stmts $f; $($rest)*)
    };
    (@stmts $f:ident; $dty:ident $dst:ident = shuffle($src:ident, $idx:ident); $($rest:tt)*) => {
        $f.shuffle(None, $dty, $dst, $src, $idx); $crate::vm_code!(@stmts $f; $($rest)*)
    };
    (@stmts $f:ident; $ty:ident $dst:ident = select($cond:ident, $a:ident, $b:ident); $($rest:tt)*) => {
        $f.select(None, $ty, $dst, $cond, $a, $b); $crate::vm_code!(@stmts $f; $($rest)*)
    };
    (@stmts $f:ident; $dty:ident $dst:ident = reduce_add($src:ident); $($rest:tt)*) => { $f.reduce_add(None, $dty, $dst, $src); $crate::vm_code!(@stmts $f; $($rest)*) };
    (@stmts $f:ident; $dty:ident $dst:ident = reduce_mul($src:ident); $($rest:tt)*) => { $f.reduce_mul(None, $dty, $dst, $src); $crate::vm_code!(@stmts $f; $($rest)*) };
    (@stmts $f:ident; $dty:ident $dst:ident = reduce_and($src:ident); $($rest:tt)*) => { $f.reduce_and(None, $dty, $dst, $src); $crate::vm_code!(@stmts $f; $($rest)*) };
    (@stmts $f:ident; $dty:ident $dst:ident = reduce_or($src:ident);  $($rest:tt)*) => { $f.reduce_or(None,  $dty, $dst, $src); $crate::vm_code!(@stmts $f; $($rest)*) };
    (@stmts $f:ident; $dty:ident $dst:ident = reduce_xor($src:ident); $($rest:tt)*) => { $f.reduce_xor(None, $dty, $dst, $src); $crate::vm_code!(@stmts $f; $($rest)*) };
    (@stmts $f:ident; $dty:ident $dst:ident = reduce_min($src:ident); $($rest:tt)*) => { $f.reduce_min(None, $dty, $dst, $src); $crate::vm_code!(@stmts $f; $($rest)*) };
    (@stmts $f:ident; $dty:ident $dst:ident = reduce_max($src:ident); $($rest:tt)*) => { $f.reduce_max(None, $dty, $dst, $src); $crate::vm_code!(@stmts $f; $($rest)*) };
    (@stmts $f:ident; bool $dst:ident = all_true($src:ident, $lanes:literal); $($rest:tt)*) => {
        $f.all_true(None, $dst, $src, $lanes); $crate::vm_code!(@stmts $f; $($rest)*)
    };
    (@stmts $f:ident; bool $dst:ident = any_true($src:ident, $lanes:literal); $($rest:tt)*) => {
        $f.any_true(None, $dst, $src, $lanes); $crate::vm_code!(@stmts $f; $($rest)*)
    };
    (@stmts $f:ident; $dty:ident $dst:ident = narrow_sat($lo:ident, $hi:ident); $($rest:tt)*) => {
        $f.narrow_sat(None, $dty, $dst, $lo, $hi); $crate::vm_code!(@stmts $f; $($rest)*)
    };
    (@stmts $f:ident; $dty:ident $dst:ident = widen_lo $sty:ident $src:ident; $($rest:tt)*) => {
        $f.widen_lo(None, $dty, $dst, $sty, $src); $crate::vm_code!(@stmts $f; $($rest)*)
    };
    (@stmts $f:ident; $dty:ident $dst:ident = widen_hi $sty:ident $src:ident; $($rest:tt)*) => {
        $f.widen_hi(None, $dty, $dst, $sty, $src); $crate::vm_code!(@stmts $f; $($rest)*)
    };

    // =========================================================================
    // MARK: Memory — allocators
    // =========================================================================

    (@stmts $f:ident; alloc_stack $dst:ident $sz:literal $al:literal; $($rest:tt)*) => {
        $f.alloc_stack(None, $dst, $sz as u32, $al as u32); $crate::vm_code!(@stmts $f; $($rest)*)
    };
    (@stmts $f:ident; heap_alloc $dst:ident $sz:ident $al:ident; $($rest:tt)*) => {
        $f.heap_alloc(None, $dst, $sz, $al);
        $crate::vm_code!(@stmts $f; $($rest)*)
    };
    (@stmts $f:ident; heap_realloc $dst:ident $ptr:ident $sz:ident $al:ident; $($rest:tt)*) => {
        $f.heap_realloc(None, $dst, $ptr, $sz, $al); $crate::vm_code!(@stmts $f; $($rest)*)
    };
    (@stmts $f:ident; heap_alloc_zeroed $dst:ident $count:ident $sz:ident $al:ident; $($rest:tt)*) => {
        $f.heap_alloc_zeroed(None, $dst, $count, $sz, $al); $crate::vm_code!(@stmts $f; $($rest)*)
    };
    (@stmts $f:ident; heap_free $ptr:ident; $($rest:tt)*) => {
        $f.heap_free(None, $ptr); $crate::vm_code!(@stmts $f; $($rest)*)
    };
    (@stmts $f:ident; bounds_check $ptr:ident $rsz:ident $off:ident $asz:ident; $($rest:tt)*) => {
        $f.bounds_check(None, $ptr, $rsz, $off, $asz); $crate::vm_code!(@stmts $f; $($rest)*)
    };

    // =========================================================================
    // MARK: Memory — load / store / pointer arithmetic
    // =========================================================================

    (@stmts $f:ident; load $ty:ident $dst:ident <- $ptr:ident; $($rest:tt)*) => {
        $f.load(None, $ty, $dst, $ptr); $crate::vm_code!(@stmts $f; $($rest)*)
    };
    (@stmts $f:ident; store $ty:ident $ptr:ident <- $val:ident; $($rest:tt)*) => {
        $f.store(None, $ty, $ptr, $val); $crate::vm_code!(@stmts $f; $($rest)*)
    };
    (@stmts $f:ident; load_off $ty:ident $dst:ident <- $ptr:ident[$off:literal]; $($rest:tt)*) => {
        $f.load_off(None, $ty, $dst, $ptr, $off as i32); $crate::vm_code!(@stmts $f; $($rest)*)
    };
    (@stmts $f:ident; store_off $ty:ident $ptr:ident[$off:literal] <- $val:ident; $($rest:tt)*) => {
        $f.store_off(None, $ty, $ptr, $off as i32, $val); $crate::vm_code!(@stmts $f; $($rest)*)
    };
    (@stmts $f:ident; gep $ty:ident $dst:ident = $ptr:ident + $off:ident; $($rest:tt)*) => {
        $f.get_elem_ptr(None, $ty, $dst, $ptr, $off); $crate::vm_code!(@stmts $f; $($rest)*)
    };
    (@stmts $f:ident; mem_zero $ptr:ident $sz:ident; $($rest:tt)*) => {
        $f.mem_zero(None, $ptr, $sz); $crate::vm_code!(@stmts $f; $($rest)*)
    };
    (@stmts $f:ident; mem_copy $dst:ident $src:ident $sz:ident; $($rest:tt)*) => {
        $f.mem_copy(None, $dst, $src, $sz); $crate::vm_code!(@stmts $f; $($rest)*)
    };
    (@stmts $f:ident; mem_set $ptr:ident $val:ident $sz:ident; $($rest:tt)*) => {
        $f.mem_set(None, $ptr, $val, $sz); $crate::vm_code!(@stmts $f; $($rest)*)
    };
    (@stmts $f:ident; mem_move $dst:ident $src:ident $sz:ident; $($rest:tt)*) => {
        $f.mem_move(None, $dst, $src, $sz); $crate::vm_code!(@stmts $f; $($rest)*)
    };

    // =========================================================================
    // MARK: Atomics
    // =========================================================================

    (@stmts $f:ident; atomic_load  $ty:ident $dst:ident = $ptr:ident [$ord:ident]; $($rest:tt)*) => {
        $f.atomic_load(None, $ty, $dst, $ptr, $crate::ops::MemOrder::$ord);
        $crate::vm_code!(@stmts $f; $($rest)*)
    };
    (@stmts $f:ident; atomic_store $ty:ident $ptr:ident <- $val:ident [$ord:ident]; $($rest:tt)*) => {
        $f.atomic_store(None, $ty, $ptr, $val, $crate::ops::MemOrder::$ord);
        $crate::vm_code!(@stmts $f; $($rest)*)
    };
    (@stmts $f:ident; atomic_add  $ty:ident $old:ident = $ptr:ident += $val:ident [$ord:ident]; $($rest:tt)*) => {
        $f.atomic_add(None, $ty, $old, $ptr, $val, $crate::ops::MemOrder::$ord);
        $crate::vm_code!(@stmts $f; $($rest)*)
    };
    (@stmts $f:ident; atomic_sub  $ty:ident $old:ident = $ptr:ident -= $val:ident [$ord:ident]; $($rest:tt)*) => {
        $f.atomic_sub(None, $ty, $old, $ptr, $val, $crate::ops::MemOrder::$ord);
        $crate::vm_code!(@stmts $f; $($rest)*)
    };
    (@stmts $f:ident; atomic_and  $ty:ident $old:ident = $ptr:ident &= $val:ident [$ord:ident]; $($rest:tt)*) => {
        $f.atomic_and(None, $ty, $old, $ptr, $val, $crate::ops::MemOrder::$ord);
        $crate::vm_code!(@stmts $f; $($rest)*)
    };
    (@stmts $f:ident; atomic_or   $ty:ident $old:ident = $ptr:ident |= $val:ident [$ord:ident]; $($rest:tt)*) => {
        $f.atomic_or(None, $ty, $old, $ptr, $val, $crate::ops::MemOrder::$ord);
        $crate::vm_code!(@stmts $f; $($rest)*)
    };
    (@stmts $f:ident; atomic_xor  $ty:ident $old:ident = $ptr:ident ^= $val:ident [$ord:ident]; $($rest:tt)*) => {
        $f.atomic_xor(None, $ty, $old, $ptr, $val, $crate::ops::MemOrder::$ord);
        $crate::vm_code!(@stmts $f; $($rest)*)
    };
    (@stmts $f:ident; atomic_swap $ty:ident $old:ident = $ptr:ident <=> $val:ident [$ord:ident]; $($rest:tt)*) => {
        $f.atomic_swap(None, $ty, $old, $ptr, $val, $crate::ops::MemOrder::$ord);
        $crate::vm_code!(@stmts $f; $($rest)*)
    };
    // atomic_cas TypeId old, ok = ptr(exp -> des) [succ, fail];
    (@stmts $f:ident; atomic_cas $ty:ident $old:ident, $ok:ident = $ptr:ident($exp:ident -> $des:ident) [$so:ident, $fo:ident]; $($rest:tt)*) => {
        $f.atomic_cmp_xchg(None, $ty, $old, $ok, $ptr, $exp, $des,
            $crate::ops::MemOrder::$so, $crate::ops::MemOrder::$fo);
        $crate::vm_code!(@stmts $f; $($rest)*)
    };
    (@stmts $f:ident; fence [$ord:ident]; $($rest:tt)*) => {
        $f.fence(None, $crate::ops::MemOrder::$ord);
        $crate::vm_code!(@stmts $f; $($rest)*)
    };

    // =========================================================================
    // MARK: Control flow
    // =========================================================================

    // @label  →  bind_label (variable already allocated by pass 1)
    (@stmts $f:ident; @ $lbl:ident; $($rest:tt)*) => {
        $f.bind_label($lbl, None);
        $crate::vm_code!(@stmts $f; $($rest)*)
    };
    (@stmts $f:ident; jump $lbl:ident; $($rest:tt)*) => {
        $f.jump(None, $lbl); $crate::vm_code!(@stmts $f; $($rest)*)
    };
    (@stmts $f:ident; branch $cond:ident => $then:ident, $else_:ident; $($rest:tt)*) => {
        $f.branch(None, $cond, ($then, None), ($else_, None));
        $crate::vm_code!(@stmts $f; $($rest)*)
    };
    (@stmts $f:ident; branch_zero $cond:ident => $zero:ident, $nz:ident; $($rest:tt)*) => {
        $f.branch_zero(None, $cond, ($zero, None), ($nz, None));
        $crate::vm_code!(@stmts $f; $($rest)*)
    };
    (@stmts $f:ident; ret $ty:ident $val:ident; $($rest:tt)*) => {
        $f.ret(None, $ty, $val); $crate::vm_code!(@stmts $f; $($rest)*)
    };
    (@stmts $f:ident; ret; $($rest:tt)*) => {
        $f.ret_void(None); $crate::vm_code!(@stmts $f; $($rest)*)
    };
    (@stmts $f:ident; trap $reason:ident; $($rest:tt)*) => {
        $f.trap(None, $crate::ops::TrapCode::$reason);
        $crate::vm_code!(@stmts $f; $($rest)*)
    };
    // switch idx default => [lbl0, lbl1, ...];
    (@stmts $f:ident; switch $idx:ident $default:ident => [$($tgt:ident),*]; $($rest:tt)*) => {
        $f.switch(None, $idx, ($default, None), &[$(($tgt, None)),*]);
        $crate::vm_code!(@stmts $f; $($rest)*)
    };

    // =========================================================================
    // MARK: Guards
    // =========================================================================

    (@stmts $f:ident; guard $cond:ident, $rpc:literal, $msg:literal; $($rest:tt)*) => {
        $f.guard(None, $cond, $rpc, $msg); $crate::vm_code!(@stmts $f; $($rest)*)
    };
    (@stmts $f:ident; guard_non_null $ptr:ident, $rpc:literal; $($rest:tt)*) => {
        $f.guard_non_null(None, $ptr, $rpc); $crate::vm_code!(@stmts $f; $($rest)*)
    };
    (@stmts $f:ident; guard_in_range $ty:ident $val:ident, $rpc:literal; $($rest:tt)*) => {
        $f.guard_in_range(None, $ty, $val, $rpc); $crate::vm_code!(@stmts $f; $($rest)*)
    };
    (@stmts $f:ident; guard_alloc $ptr:ident, $rpc:literal; $($rest:tt)*) => {
        $f.guard_alloc(None, $ptr, $rpc); $crate::vm_code!(@stmts $f; $($rest)*)
    };

    // =========================================================================
    // MARK: Calls
    // =========================================================================

    (@stmts $f:ident; call $ty:ident $dst:ident = $fn_id:ident($($arg:ident),*); $($rest:tt)*) => {
        $f.call(None, $ty, $dst, $fn_id, &[$($arg),*]);
        $crate::vm_code!(@stmts $f; $($rest)*)
    };
    (@stmts $f:ident; call_tail $fn_id:ident($($arg:ident),*); $($rest:tt)*) => {
        $f.call_tail(None, $fn_id, &[$($arg),*]);
        $crate::vm_code!(@stmts $f; $($rest)*)
    };
    (@stmts $f:ident; call_ffi $ty:ident $dst:ident = $sym:ident $cc:ident ($($arg:ident),*); $($rest:tt)*) => {
        $f.call_ffi(None, $ty, $dst, $sym, $crate::ops::CallingConv::$cc, &[$($arg),*]);
        $crate::vm_code!(@stmts $f; $($rest)*)
    };
    (@stmts $f:ident; vcall_ffi $ty:ident $dst:ident = $sym:ident $cc:ident
        ($($arg:ident),*) ($($vty:ident $varg:ident),+); $($rest:tt)*) => {
        $f.call_ffi_varargs(
            None, $ty, $dst, $sym,
            $crate::ops::CallingConv::$cc,
            &[$($arg),*],
            &[$(($vty, $varg)),*],
        );
        $crate::vm_code!(@stmts $f; $($rest)*)
    };

    // Without varargs — delegates to plain call_ffi
    (@stmts $f:ident; vcall_ffi $ty:ident $dst:ident = $sym:ident $cc:ident
        ($($arg:ident),*); $($rest:tt)*) => {
        $f.call_ffi(
            None, $ty, $dst, $sym,
            $crate::ops::CallingConv::$cc,
            &[$($arg),*],
        );
        $crate::vm_code!(@stmts $f; $($rest)*)
    };
    (@stmts $f:ident; make_callback $dst:ident = $fn_id:ident $cc:ident; $($rest:tt)*) => {
        $f.make_callback(None, $dst, $fn_id, $crate::ops::CallingConv::$cc);
        $crate::vm_code!(@stmts $f; $($rest)*)
    };
    (@stmts $f:ident; destroy_callback $cb:ident; $($rest:tt)*) => {
        $f.destroy_callback(None, $cb); $crate::vm_code!(@stmts $f; $($rest)*)
    };

    // =========================================================================
    // MARK: Intrinsics
    // =========================================================================

    (@stmts $f:ident; size_of    $dst:ident [$ty:ident]; $($rest:tt)*) => { $f.size_of(None, $dst, $ty);    $crate::vm_code!(@stmts $f; $($rest)*) };
    (@stmts $f:ident; align_of   $dst:ident [$ty:ident]; $($rest:tt)*) => { $f.align_of(None, $dst, $ty);   $crate::vm_code!(@stmts $f; $($rest)*) };
    (@stmts $f:ident; lane_count $dst:ident [$ty:ident]; $($rest:tt)*) => { $f.lane_count(None, $dst, $ty); $crate::vm_code!(@stmts $f; $($rest)*) };
    (@stmts $f:ident; call_depth $dst:ident; $($rest:tt)*) => {
        $f.call_depth(None, $dst); $crate::vm_code!(@stmts $f; $($rest)*)
    };
    (@stmts $f:ident; prefetch $ptr:ident, read,  $loc:ident; $($rest:tt)*) => {
        $f.prefetch(None, $ptr, false, $crate::dsl::PrefetchLocality::$loc);
        $crate::vm_code!(@stmts $f; $($rest)*)
    };
    (@stmts $f:ident; prefetch $ptr:ident, write, $loc:ident; $($rest:tt)*) => {
        $f.prefetch(None, $ptr, true, $crate::dsl::PrefetchLocality::$loc);
        $crate::vm_code!(@stmts $f; $($rest)*)
    };
    (@stmts $f:ident; mem_barrier; $($rest:tt)*) => {
        $f.mem_barrier(None); $crate::vm_code!(@stmts $f; $($rest)*)
    };
    (@stmts $f:ident; spin_hint; $($rest:tt)*) => {
        $f.spin_hint(None); $crate::vm_code!(@stmts $f; $($rest)*)
    };
    (@stmts $f:ident; breakpoint; $($rest:tt)*) => {
        $f.breakpoint(None); $crate::vm_code!(@stmts $f; $($rest)*)
    };

    // =========================================================================
    // MARK: Matrix tile ops (SME)
    // =========================================================================

    // mat_tile_alloc ty dst rows cols;
    (@stmts $f:ident; mat_tile_alloc $ty:ident $dst:ident $rows:ident $cols:ident; $($rest:tt)*) => {
        $f.mat_tile_alloc(None, $ty, $dst, $rows, $cols);
        $crate::vm_code!(@stmts $f; $($rest)*)
    };

    // mat_tile_free tile;
    (@stmts $f:ident; mat_tile_free $tile:ident; $($rest:tt)*) => {
        $f.mat_tile_free(None, $tile);
        $crate::vm_code!(@stmts $f; $($rest)*)
    };

    // mat_tile_zero tile;
    (@stmts $f:ident; mat_tile_zero $tile:ident; $($rest:tt)*) => {
        $f.mat_tile_zero(None, $tile);
        $crate::vm_code!(@stmts $f; $($rest)*)
    };

    // mat_tile_get_slice dst_ty dst = tile[Row, idx];
    // mat_tile_get_slice dst_ty dst = tile[Column, idx];
    (@stmts $f:ident; mat_tile_get_slice $dty:ident $dst:ident = $tile:ident[$axis:ident, $idx:ident]; $($rest:tt)*) => {
        $f.mat_tile_get_slice(None, $dty, $dst, $tile, $crate::ops::MatAxis::$axis, $idx);
        $crate::vm_code!(@stmts $f; $($rest)*)
    };

    // mat_tile_set_slice val_ty tile[Row, idx] <- val;
    // mat_tile_set_slice val_ty tile[Column, idx] <- val;
    (@stmts $f:ident; mat_tile_set_slice $vty:ident $tile:ident[$axis:ident, $idx:ident] <- $val:ident; $($rest:tt)*) => {
        $f.mat_tile_set_slice(None, $vty, $tile, $crate::ops::MatAxis::$axis, $idx, $val);
        $crate::vm_code!(@stmts $f; $($rest)*)
    };

    // mat_tile_load ty tile <- ptr stride stride_reg;
    (@stmts $f:ident; mat_tile_load $ty:ident $tile:ident <- $ptr:ident stride $stride:ident; $($rest:tt)*) => {
        $f.mat_tile_load(None, $ty, $tile, $ptr, $stride);
        $crate::vm_code!(@stmts $f; $($rest)*)
    };

    // mat_tile_store ty tile -> ptr stride stride_reg;
    (@stmts $f:ident; mat_tile_store $ty:ident $tile:ident -> $ptr:ident stride $stride:ident; $($rest:tt)*) => {
        $f.mat_tile_store(None, $ty, $tile, $ptr, $stride);
        $crate::vm_code!(@stmts $f; $($rest)*)
    };

    // outer_product_acc acc_ty src_ty tile += col_vec x row_vec [signed];
    // outer_product_acc acc_ty src_ty tile -= col_vec x row_vec [unsigned];
    (@stmts $f:ident; outer_product_acc $aty:ident $sty:ident $tile:ident += $cv:ident x $rv:ident [signed]; $($rest:tt)*) => {
        $f.outer_product_acc(None, $aty, $sty, $tile, $cv, $rv,
            $crate::ops::MatOp::Accumulate, $crate::ops::MatSign::Signed);
        $crate::vm_code!(@stmts $f; $($rest)*)
    };
    (@stmts $f:ident; outer_product_acc $aty:ident $sty:ident $tile:ident += $cv:ident x $rv:ident [unsigned]; $($rest:tt)*) => {
        $f.outer_product_acc(None, $aty, $sty, $tile, $cv, $rv,
            $crate::ops::MatOp::Accumulate, $crate::ops::MatSign::Unsigned);
        $crate::vm_code!(@stmts $f; $($rest)*)
    };
    (@stmts $f:ident; outer_product_acc $aty:ident $sty:ident $tile:ident -= $cv:ident x $rv:ident [signed]; $($rest:tt)*) => {
        $f.outer_product_acc(None, $aty, $sty, $tile, $cv, $rv,
            $crate::ops::MatOp::Subtract, $crate::ops::MatSign::Signed);
        $crate::vm_code!(@stmts $f; $($rest)*)
    };
    (@stmts $f:ident; outer_product_acc $aty:ident $sty:ident $tile:ident -= $cv:ident x $rv:ident [unsigned]; $($rest:tt)*) => {
        $f.outer_product_acc(None, $aty, $sty, $tile, $cv, $rv,
            $crate::ops::MatOp::Subtract, $crate::ops::MatSign::Unsigned);
        $crate::vm_code!(@stmts $f; $($rest)*)
    };

    // mat_mul_acc acc_ty src_ty dst += a * b [signed];
    // mat_mul_acc acc_ty src_ty dst += a * b [unsigned];
    // mat_mul_acc acc_ty src_ty dst -= a * b [signed];
    // mat_mul_acc acc_ty src_ty dst -= a * b [unsigned];
    (@stmts $f:ident; mat_mul_acc $aty:ident $sty:ident $dst:ident += $a:ident * $b:ident [signed]; $($rest:tt)*) => {
        $f.mat_mul_acc(None, $aty, $sty, $dst, $a, $b,
            $crate::ops::MatOp::Accumulate, $crate::ops::MatSign::Signed);
        $crate::vm_code!(@stmts $f; $($rest)*)
    };
    (@stmts $f:ident; mat_mul_acc $aty:ident $sty:ident $dst:ident += $a:ident * $b:ident [unsigned]; $($rest:tt)*) => {
        $f.mat_mul_acc(None, $aty, $sty, $dst, $a, $b,
            $crate::ops::MatOp::Accumulate, $crate::ops::MatSign::Unsigned);
        $crate::vm_code!(@stmts $f; $($rest)*)
    };
    (@stmts $f:ident; mat_mul_acc $aty:ident $sty:ident $dst:ident -= $a:ident * $b:ident [signed]; $($rest:tt)*) => {
        $f.mat_mul_acc(None, $aty, $sty, $dst, $a, $b,
            $crate::ops::MatOp::Subtract, $crate::ops::MatSign::Signed);
        $crate::vm_code!(@stmts $f; $($rest)*)
    };
    (@stmts $f:ident; mat_mul_acc $aty:ident $sty:ident $dst:ident -= $a:ident * $b:ident [unsigned]; $($rest:tt)*) => {
        $f.mat_mul_acc(None, $aty, $sty, $dst, $a, $b,
            $crate::ops::MatOp::Subtract, $crate::ops::MatSign::Unsigned);
        $crate::vm_code!(@stmts $f; $($rest)*)
    };

    // streaming_mode flags enable;
    // streaming_mode flags disable;
    (@stmts $f:ident; streaming_mode $flags:ident enable; $($rest:tt)*) => {
        $f.streaming_mode(None, $crate::ops::StreamingFlags::$flags, true);
        $crate::vm_code!(@stmts $f; $($rest)*)
    };
    (@stmts $f:ident; streaming_mode $flags:ident disable; $($rest:tt)*) => {
        $f.streaming_mode(None, $crate::ops::StreamingFlags::$flags, false);
        $crate::vm_code!(@stmts $f; $($rest)*)
    };
}

macro_rules! impl_simd_bytes {
    ($name:ident, $t:ty) => {
        #[inline]
        pub fn $name(vals: &[$t]) -> [u8; dark_lang_features::simd::native::ALIGN] {
            use dark_lang_features::simd::native;
            let src: &[u8] = bytemuck::cast_slice(vals);
            debug_assert!(
                src.len() <= native::ALIGN,
                concat!(stringify!($name), ": {} bytes exceeds native::BITS ({})"),
                src.len(),
                native::ALIGN,
            );
            let mut out = [0u8; native::ALIGN];
            let len = src.len().min(native::ALIGN);
            out[..len].copy_from_slice(&src[..len]);
            out
        }
    };
}

impl_simd_bytes!(simd_bytes_u8, u8);
impl_simd_bytes!(simd_bytes_i8, i8);
impl_simd_bytes!(simd_bytes_u16, u16);
impl_simd_bytes!(simd_bytes_i16, i16);
impl_simd_bytes!(simd_bytes_u32, u32);
impl_simd_bytes!(simd_bytes_i32, i32);
impl_simd_bytes!(simd_bytes_u64, u64);
impl_simd_bytes!(simd_bytes_i64, i64);
impl_simd_bytes!(simd_bytes_u128, u128);
impl_simd_bytes!(simd_bytes_i128, i128);
impl_simd_bytes!(simd_bytes_usize, usize);
impl_simd_bytes!(simd_bytes_isize, isize);
impl_simd_bytes!(simd_bytes_f32, f32);
impl_simd_bytes!(simd_bytes_f64, f64);

// Internal helper rule — do not call directly.
// Converts a typed literal array [$($v:expr),*] of type $rust_ty into
// [u8; native::BITS] using the appropriate simd_bytes_* helper.
#[doc(hidden)]
#[macro_export]
macro_rules! _vm_simd_literal {
    ($helper:path, $rust_ty:ty, [$($v:expr),* $(,)?]) => {{
        let vals: &[$rust_ty] = &[$($v as $rust_ty),*];
        $helper(vals)
    }};
}

macro_rules! impl_simd_bytes_splat {
    ($name:ident, $t:ty) => {
        #[inline]
        pub fn $name(val: $t) -> [u8; dark_lang_features::simd::native::ALIGN] {
            use dark_lang_features::simd::native;
            let lane: [u8; std::mem::size_of::<$t>()] = bytemuck::cast(val);
            let lane_size = std::mem::size_of::<$t>();
            let lanes = native::ALIGN / lane_size;
            let mut out = [0u8; native::ALIGN];
            for i in 0..lanes {
                out[i * lane_size..(i + 1) * lane_size].copy_from_slice(&lane);
            }
            out
        }
    };
}

impl_simd_bytes_splat!(simd_bytes_u8_splat, u8);
impl_simd_bytes_splat!(simd_bytes_i8_splat, i8);
impl_simd_bytes_splat!(simd_bytes_u16_splat, u16);
impl_simd_bytes_splat!(simd_bytes_i16_splat, i16);
impl_simd_bytes_splat!(simd_bytes_u32_splat, u32);
impl_simd_bytes_splat!(simd_bytes_i32_splat, i32);
impl_simd_bytes_splat!(simd_bytes_u64_splat, u64);
impl_simd_bytes_splat!(simd_bytes_i64_splat, i64);
impl_simd_bytes_splat!(simd_bytes_u128_splat, u128);
impl_simd_bytes_splat!(simd_bytes_i128_splat, i128);
impl_simd_bytes_splat!(simd_bytes_usize_splat, usize);
impl_simd_bytes_splat!(simd_bytes_isize_splat, isize);
impl_simd_bytes_splat!(simd_bytes_f32_splat, f32);
impl_simd_bytes_splat!(simd_bytes_f64_splat, f64);
