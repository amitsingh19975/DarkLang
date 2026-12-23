use super::*;

#[inline(always)]
pub(super) fn word_at(r: *mut i64, i: usize) -> i64 {
    // SAFETY: every slot referenced by `Op` is within the active frame.
    unsafe { *r.add(i) }
}

#[inline(always)]
pub(super) fn set_word(r: *mut i64, i: usize, v: i64) {
    // SAFETY: every slot referenced by `Op` is within the active frame.
    unsafe { *r.add(i) = v }
}

#[inline(always)]
pub(super) fn cmp64(pred: Pred, x: i64, y: i64) -> bool {
    match pred {
        Pred::Eq => x == y,
        Pred::Ne => x != y,
        Pred::Slt => x < y,
        Pred::Sle => x <= y,
        Pred::Sgt => x > y,
        Pred::Sge => x >= y,
        Pred::Ult => (x as u64) < (y as u64),
        Pred::Ule => (x as u64) <= (y as u64),
        Pred::Ugt => (x as u64) > (y as u64),
        Pred::Uge => (x as u64) >= (y as u64),
    }
}

fn mem_bytes(mem: Mem) -> usize {
    match mem {
        Mem::Int(n) => n as usize,
        Mem::F32 => 4,
        Mem::F64 => 8,
    }
}

#[inline(always)]
fn load_word(at: usize, mem: Mem) -> i64 {
    // SAFETY: program pointer validated by memory checker when enabled.
    unsafe {
        match mem {
            Mem::Int(1) => (at as *const u8).read_unaligned() as i64,
            Mem::Int(2) => (at as *const u16).read_unaligned() as i64,
            Mem::Int(4) => (at as *const u32).read_unaligned() as i64,
            Mem::Int(_) => (at as *const u64).read_unaligned() as i64,
            Mem::F32 => ((at as *const f32).read_unaligned() as f64).to_bits() as i64,
            Mem::F64 => (at as *const f64).read_unaligned().to_bits() as i64,
        }
    }
}

#[inline(always)]
fn store_word(at: usize, mem: Mem, n: i64) {
    // SAFETY: program pointer validated by memory checker when enabled.
    unsafe {
        match mem {
            Mem::Int(1) => (at as *mut u8).write_unaligned(n as u8),
            Mem::Int(2) => (at as *mut u16).write_unaligned(n as u16),
            Mem::Int(4) => (at as *mut u32).write_unaligned(n as u32),
            Mem::Int(_) => (at as *mut u64).write_unaligned(n as u64),
            Mem::F32 => (at as *mut f32).write_unaligned(f64::from_bits(n as u64) as f32),
            Mem::F64 => (at as *mut f64).write_unaligned(f64::from_bits(n as u64)),
        }
    }
}

fn site_activations(frames: &[Frame]) -> Vec<crate::vm::Activation> {
    let from = frames.len().saturating_sub(8);
    frames[from..]
        .iter()
        .map(|f| {
            // SAFETY: each frame's `Bc` outlives the run.
            let bc = unsafe { &*f.bc };
            let (block, index) = bc
                .origin
                .get(f.pc.saturating_sub(1))
                .copied()
                .unwrap_or((0, 0));
            crate::vm::Activation {
                name: bc.name.clone(),
                unit: bc.unit.clone(),
                func: bc.func,
                code: bc.code.clone(),
                base: 0,
                block: block as usize,
                pc: index as usize,
                back: None,
                hot: false,
                _allocas: None,
            }
        })
        .collect()
}

#[cold]
#[inline(never)]
pub(super) fn check_mem(at: usize, size: usize, write: bool) -> Result<(), String> {
    heap::check_access(at, size, write)
}

#[cold]
#[inline(never)]
pub(super) fn note_pc_entry(bc: &Bc, pc: usize) {
    if let Some(&(block, _)) = bc.origin.get(pc) {
        bc.code.note_entry(block as usize);
    }
}

impl Vm {
    #[cold]
    #[inline(never)]
    pub(super) fn bc_fail(
        &self,
        mut e: String,
        pc: usize,
        frames: &mut Vec<Frame>,
        regs: &[i64],
        bregs: &[Value],
    ) -> Result<Value, String> {
        frames.last_mut().expect("running").pc = pc;
        self.bc_record(&e, frames, regs, bregs);
        while frames.len() > 1 {
            let f = frames.pop().expect("more than one");
            // SAFETY: a frame's `Bc` is alive.
            e = format!("{}: {e}", unsafe { &*f.bc }.name);
        }
        Err(e)
    }

    #[cold]
    #[inline(never)]
    pub(super) fn bc_exec_extra(
        &self,
        extra: &ExtraOp,
        bc: &Bc,
        pc: usize,
        r: *mut i64,
        bbase: usize,
        bregs: &mut [Value],
        frames: &mut [Frame],
        checking: bool,
    ) -> Result<(), String> {
        macro_rules! rd {
            ($i:expr) => {
                word_at(r, $i as usize)
            };
        }
        macro_rules! wr {
            ($i:expr, $v:expr) => {
                set_word(r, $i as usize, $v)
            };
        }
        macro_rules! rdw {
            ($p:expr) => {{
                let p: (u16, u16) = $p;
                let high = if p.1 != NONE16 {
                    rd!(p.1) as u64 as u128
                } else {
                    0
                };
                (high << 64) | (rd!(p.0) as u64 as u128)
            }};
        }
        macro_rules! wrw {
            ($p:expr, $v:expr) => {{
                let p: (u16, u16) = $p;
                let v: u128 = $v;
                wr!(p.0, v as u64 as i64);
                if p.1 != NONE16 {
                    wr!(p.1, (v >> 64) as u64 as i64);
                }
            }};
        }

        match extra {
            ExtraOp::BinN { op, d, a, b, bits } => {
                let m = mask(*bits);
                let (x, y) = (rd!(*a) as u64, rd!(*b) as u64);
                let res = match op {
                    Bin::Add => x.wrapping_add(y),
                    Bin::Sub => x.wrapping_sub(y),
                    Bin::Mul => x.wrapping_mul(y),
                    Bin::And => x & y,
                    Bin::Or => x | y,
                    Bin::Xor => x ^ y,
                } & m;
                wr!(*d, res as i64);
            }
            ExtraOp::CmpN { pred, d, a, b, bits } => {
                let (x, y) = (rd!(*a), rd!(*b));
                let m = mask(*bits);
                let (ux, uy) = (x as u64 & m, y as u64 & m);
                wr!(*d, pred.test(ux, uy, sext(x, *bits), sext(y, *bits)) as i64);
            }
            ExtraOp::FCmp { pred, d, a, b } => {
                let t = pred.test(
                    f64::from_bits(rd!(*a) as u64),
                    f64::from_bits(rd!(*b) as u64),
                );
                wr!(*d, t as i64);
            }
            ExtraOp::Float32 { op, d, a, b } => {
                let (x, y) = (
                    f64::from_bits(rd!(*a) as u64),
                    f64::from_bits(rd!(*b) as u64),
                );
                let v = match op {
                    FBin::Add => x + y,
                    FBin::Sub => x - y,
                    FBin::Mul => x * y,
                    FBin::Div => x / y,
                };
                wr!(*d, (v as f32 as f64).to_bits() as i64);
            }
            ExtraOp::Cast {
                signed,
                from,
                to,
                d,
                s,
            } => {
                let x = rd!(*s);
                let wide = if *signed {
                    sext(x, *from) as u64
                } else {
                    x as u64 & mask(*from)
                };
                wr!(*d, (wide & mask(*to)) as i64);
            }
            ExtraOp::Load { d, addr, mem } => {
                let at = rd!(*addr) as u64 as usize;
                if checking {
                    heap::check_access(at, mem_bytes(*mem), false)?;
                }
                wr!(*d, load_word(at, *mem));
            }
            ExtraOp::Store { v, addr, mem } => {
                let at = rd!(*addr) as u64 as usize;
                if checking {
                    heap::check_access(at, mem_bytes(*mem), true)?;
                }
                store_word(at, *mem, rd!(*v));
            }
            ExtraOp::Copy { d, s, n } => unsafe {
                std::ptr::copy(r.add(*s as usize), r.add(*d as usize), *n as usize);
            },
            ExtraOp::Shift { op, d, a, by, bits } => {
                let x = rd!(*a);
                let m = mask(*bits);
                let ux = x as u64 & m;
                let res = match op {
                    Sh::Left => ux << by,
                    Sh::RightLogical => ux >> by,
                    Sh::RightArith => (sext(x, *bits) >> by) as u64,
                } & m;
                wr!(*d, res as i64);
            }
            ExtraOp::Div { op, d, a, y, bits } => {
                let x = rd!(*a);
                let m = mask(*bits);
                let (ux, uy) = (x as u64 & m, *y as u64 & m);
                let res = match op {
                    Dv::UDiv => ux / uy,
                    Dv::URem => ux % uy,
                    Dv::SDiv => (sext(x, *bits) / sext(*y, *bits)) as u64,
                    Dv::SRem => (sext(x, *bits) % sext(*y, *bits)) as u64,
                } & m;
                wr!(*d, res as i64);
            }
            ExtraOp::OffsetWide { d, base, count, step } => {
                wr!(*d, rd!(*base).wrapping_add(rd!(*count).wrapping_mul(*step)));
            }
            ExtraOp::Runtime { which, args, ret } => {
                let values: SmallVec<[Value; 4]> =
                    args.iter().map(|&a| Value::Int(rd!(a))).collect();
                let tracking = self.inner.heap.tracking_sites();
                if tracking {
                    frames.last_mut().expect("running").pc = pc;
                    let acts = site_activations(frames);
                    heap::set_site(crate::vm::backtrace::Backtrace::capture_site(&acts));
                }
                if checking && matches!(which, crate::vm::RuntimeFn::Memcpy) {
                    if let [Value::Int(to), _, Value::Int(len)] = &values[..] {
                        self.inner
                            .heap
                            .mark_init(*to as u64 as usize, *len as u64 as usize);
                    }
                }
                let result = self.runtime_direct(*which, &values);
                if tracking {
                    heap::clear_site();
                }
                let v = result?;
                if *ret != NONE16 {
                    wr!(*ret, words_of(&v, Ty::Int).map_or(0, |w| w.0));
                }
            }
            ExtraOp::LoadAgg {
                addr,
                d,
                items,
                extent,
            } => {
                let at = rd!(*addr) as u64 as usize;
                if checking {
                    heap::check_access(at, *extent, false)?;
                }
                for (k, &(offset, mem)) in items.iter().enumerate() {
                    wr!(*d as usize + k, load_word(at + offset as usize, mem));
                }
            }
            ExtraOp::StoreAgg {
                v,
                addr,
                items,
                extent,
            } => {
                let at = rd!(*addr) as u64 as usize;
                if checking {
                    heap::check_access(at, *extent, true)?;
                }
                for (k, &(offset, mem)) in items.iter().enumerate() {
                    store_word(at + offset as usize, mem, rd!(*v as usize + k));
                }
            }
            ExtraOp::BSelect { d, c, a, b } => {
                let v = bregs[bbase + if rd!(*c) & 1 != 0 { *a } else { *b } as usize].clone();
                bregs[bbase + *d as usize] = v;
            }
            ExtraOp::Slow { site } => {
                let s = &bc.slow[*site as usize];
                let instr = &bc.code.blocks[s.block as usize].instrs[s.index as usize];
                let Some(dialect) = &instr.dialect else {
                    return Err(format!("`{}` belongs to no dialect", instr.name));
                };
                let mut tmp: Vec<Value> = vec![Value::Int(0); bc.narrow];
                for &slot in &s.operands {
                    tmp[slot] = bc.read(slot, r, &bregs[bbase..]);
                }
                let done = {
                    let mut frame = crate::vm::VmFrame {
                        vm: self,
                        ctx: &bc.unit.ctx,
                        module: &bc.unit.module,
                        regs: &mut tmp[..],
                        name: instr.name,
                        op_id: instr.op_id,
                        unit: &bc.unit,
                        func: bc.func,
                        code: &bc.code,
                        function: &bc.name,
                    };
                    dialect.vm_exec(&mut frame, s.op)
                };
                match done {
                    Err(e) => return Err(e),
                    Ok(Some(crate::vm::Flow::Next)) => {}
                    Ok(_) => {
                        return Err(format!(
                            "`{}` has no interpretation in dialect `{}`",
                            instr.name,
                            dialect.name()
                        ));
                    }
                }
                for &slot in &s.results {
                    let v = std::mem::replace(&mut tmp[slot], Value::Int(0));
                    if !bc.write(slot, v, r, &mut bregs[bbase..]) {
                        return Err(format!(
                            "`{}` made a value of another kind than its type",
                            instr.name
                        ));
                    }
                }
            }
            ExtraOp::WConst { d, v } => {
                wr!(d.0, *v as u64 as i64);
                wr!(d.1, (*v >> 64) as u64 as i64);
            }
            ExtraOp::WBin { op, d, a, b, bits } => {
                let (x, y) = (rdw!(*a), rdw!(*b));
                let v = match op {
                    Bin::Add => x.wrapping_add(y),
                    Bin::Sub => x.wrapping_sub(y),
                    Bin::Mul => x.wrapping_mul(y),
                    Bin::And => x & y,
                    Bin::Or => x | y,
                    Bin::Xor => x ^ y,
                } & mask128(*bits);
                wrw!(*d, v);
            }
            ExtraOp::WCmp {
                pred,
                d,
                a,
                b,
                bits,
            } => {
                let m = mask128(*bits);
                let (x, y) = (rdw!(*a) & m, rdw!(*b) & m);
                let t = pred.test(x, y, sext128(x, *bits), sext128(y, *bits));
                wr!(*d, t as i64);
            }
            ExtraOp::WCast {
                signed,
                d,
                s,
                from,
                to,
            } => {
                let pattern = rdw!(*s) & mask128(*from);
                let wide = if *signed {
                    sext128(pattern, *from) as u128
                } else {
                    pattern
                };
                wrw!(*d, wide & mask128(*to));
            }
            ExtraOp::WShift {
                op,
                d,
                a,
                by,
                bits,
            } => {
                let x = rdw!(*a) & mask128(*bits);
                let v = match op {
                    Sh::Left => x << by,
                    Sh::RightLogical => x >> by,
                    Sh::RightArith => (sext128(x, *bits) >> by) as u128,
                } & mask128(*bits);
                wrw!(*d, v);
            }
            ExtraOp::WDiv { op, d, a, y, bits } => {
                let x = rdw!(*a) & mask128(*bits);
                let v = match op {
                    Dv::UDiv => x / *y,
                    Dv::URem => x % *y,
                    Dv::SDiv => (sext128(x, *bits) / sext128(*y, *bits)) as u128,
                    Dv::SRem => (sext128(x, *bits) % sext128(*y, *bits)) as u128,
                } & mask128(*bits);
                wrw!(*d, v);
            }
            ExtraOp::FloatK {
                op,
                d,
                a,
                b,
                kind,
            } => {
                let (x, y) = (
                    f64::from_bits(rd!(*a) as u64),
                    f64::from_bits(rd!(*b) as u64),
                );
                let v = match op {
                    FBin::Add => x + y,
                    FBin::Sub => x - y,
                    FBin::Mul => x * y,
                    FBin::Div => x / y,
                };
                wr!(*d, crate::vm::num::round(*kind, v).to_bits() as i64);
            }
            ExtraOp::FRound { d, s, kind } => {
                let x = f64::from_bits(rd!(*s) as u64);
                wr!(*d, crate::vm::num::round(*kind, x).to_bits() as i64);
            }
            ExtraOp::IToF {
                signed,
                d,
                s,
                bits,
                kind,
            } => {
                let x = rd!(*s);
                let out = match kind {
                    FloatKind::F16 | FloatKind::BF16 => {
                        // Avoid double rounding (`i64 -> f64 -> f16/bf16`) by rounding directly
                        // to the target significand precision like `arith.sitofp`/`uitofp`.
                        let p = crate::vm::num::precision(*kind).unwrap_or(53);
                        let f = if *signed {
                            rug::Float::with_val(p, sext(x, *bits))
                        } else {
                            rug::Float::with_val(p, x as u64 & mask(*bits))
                        };
                        crate::vm::num::round(*kind, f.to_f64())
                    }
                    FloatKind::F32 => {
                        if *signed {
                            sext(x, *bits) as f32 as f64
                        } else {
                            (x as u64 & mask(*bits)) as f32 as f64
                        }
                    }
                    _ => {
                        let v = if *signed {
                            sext(x, *bits) as f64
                        } else {
                            (x as u64 & mask(*bits)) as f64
                        };
                        crate::vm::num::round(*kind, v)
                    }
                };
                wr!(*d, out.to_bits() as i64);
            }
            ExtraOp::FToI { signed, d, s, bits } => {
                let f = f64::from_bits(rd!(*s) as u64);
                if !f.is_finite() {
                    return Err("a float out of range converted to an integer".into());
                }
                let t = f.trunc();
                let in_range = if *signed {
                    let min = -(1i128 << (*bits - 1)) as f64;
                    let max_excl = (1u128 << (*bits - 1)) as f64;
                    t >= min && t < max_excl
                } else {
                    let max_excl = (1u128 << *bits) as f64;
                    t >= 0.0 && t < max_excl
                };
                if !in_range {
                    return Err("a float out of range converted to an integer".into());
                }
                let raw = if *signed { t as i64 as u64 } else { t as u64 };
                wr!(*d, (raw & mask(*bits)) as i64);
            }
            ExtraOp::AllocaConst { d, bytes } => {
                wr!(*d, crate::vm::bump_alloc(*bytes as usize) as i64);
            }
            ExtraOp::Alloca { d, count, each } => {
                let bytes = rd!(*count).wrapping_mul(i64::from(*each));
                let n = usize::try_from(bytes).map_err(|_| "a negative size".to_owned())?;
                wr!(*d, crate::vm::bump_alloc(n) as i64);
            }
            ExtraOp::SimdLoad128 { d, addr } => {
                let at = rd!(*addr) as u64 as usize;
                if checking {
                    check_mem(at, 16, false)?;
                }
                unsafe {
                    wr!(*d, (at as *const i64).read_unaligned());
                    wr!(*d as usize + 1, ((at + 8) as *const i64).read_unaligned());
                }
            }
            ExtraOp::SimdStore128 { v, addr } => {
                let at = rd!(*addr) as u64 as usize;
                if checking {
                    check_mem(at, 16, true)?;
                }
                unsafe {
                    (at as *mut i64).write_unaligned(rd!(*v));
                    ((at + 8) as *mut i64).write_unaligned(rd!(*v as usize + 1));
                }
            }
            ExtraOp::SimdSplat { kind, d, scalar } => {
                let raw = rd!(*scalar);
                let (w0, w1) = match *kind {
                    SimdKind::I32x4 => {
                        let lane = raw as u32 as u64;
                        let pair = (lane | (lane << 32)) as i64;
                        (pair, pair)
                    }
                    SimdKind::I64x2 | SimdKind::F64x2 => (raw, raw),
                    SimdKind::F32x4 => {
                        let lane = (f64::from_bits(raw as u64) as f32).to_bits() as u64;
                        let pair = (lane | (lane << 32)) as i64;
                        (pair, pair)
                    }
                };
                wr!(*d, w0);
                wr!(*d as usize + 1, w1);
            }
            ExtraOp::SimdBin { kind, op, d, a, b } => {
                let (a0, a1) = (rd!(*a) as u64, rd!(*a as usize + 1) as u64);
                let (b0, b1) = (rd!(*b) as u64, rd!(*b as usize + 1) as u64);
                let (o0, o1) = match (*kind, *op) {
                    (_, SimdBinOp::And) => (a0 & b0, a1 & b1),
                    (_, SimdBinOp::Or) => (a0 | b0, a1 | b1),
                    (_, SimdBinOp::Xor) => (a0 ^ b0, a1 ^ b1),
                    (SimdKind::I32x4, op) => {
                        let al = [a0 as u32 as i32, (a0 >> 32) as u32 as i32, a1 as u32 as i32, (a1 >> 32) as u32 as i32];
                        let bl = [b0 as u32 as i32, (b0 >> 32) as u32 as i32, b1 as u32 as i32, (b1 >> 32) as u32 as i32];
                        let f = |x: i32, y: i32| match op {
                            SimdBinOp::Add => x.wrapping_add(y),
                            SimdBinOp::Sub => x.wrapping_sub(y),
                            SimdBinOp::Mul => x.wrapping_mul(y),
                            _ => 0,
                        };
                        let r0 = (f(al[0], bl[0]) as u32 as u64) | ((f(al[1], bl[1]) as u32 as u64) << 32);
                        let r1 = (f(al[2], bl[2]) as u32 as u64) | ((f(al[3], bl[3]) as u32 as u64) << 32);
                        (r0, r1)
                    }
                    (SimdKind::I64x2, SimdBinOp::Add) => ((a0 as i64).wrapping_add(b0 as i64) as u64, (a1 as i64).wrapping_add(b1 as i64) as u64),
                    (SimdKind::I64x2, SimdBinOp::Sub) => ((a0 as i64).wrapping_sub(b0 as i64) as u64, (a1 as i64).wrapping_sub(b1 as i64) as u64),
                    (SimdKind::F32x4, op) => {
                        let al = [f32::from_bits(a0 as u32), f32::from_bits((a0 >> 32) as u32), f32::from_bits(a1 as u32), f32::from_bits((a1 >> 32) as u32)];
                        let bl = [f32::from_bits(b0 as u32), f32::from_bits((b0 >> 32) as u32), f32::from_bits(b1 as u32), f32::from_bits((b1 >> 32) as u32)];
                        let f = |x: f32, y: f32| match op {
                            SimdBinOp::Add => x + y,
                            SimdBinOp::Sub => x - y,
                            SimdBinOp::Mul => x * y,
                            SimdBinOp::Div => x / y,
                            _ => 0.0,
                        };
                        let r0 = (f(al[0], bl[0]).to_bits() as u64) | ((f(al[1], bl[1]).to_bits() as u64) << 32);
                        let r1 = (f(al[2], bl[2]).to_bits() as u64) | ((f(al[3], bl[3]).to_bits() as u64) << 32);
                        (r0, r1)
                    }
                    (SimdKind::F64x2, op) => {
                        let f = |x: f64, y: f64| match op {
                            SimdBinOp::Add => x + y,
                            SimdBinOp::Sub => x - y,
                            SimdBinOp::Mul => x * y,
                            SimdBinOp::Div => x / y,
                            _ => 0.0,
                        };
                        (
                            f(f64::from_bits(a0), f64::from_bits(b0)).to_bits(),
                            f(f64::from_bits(a1), f64::from_bits(b1)).to_bits(),
                        )
                    }
                    _ => (0, 0),
                };
                wr!(*d, o0 as i64);
                wr!(*d as usize + 1, o1 as i64);
            }
            ExtraOp::SimdFma { kind, d, a, b, c } => {
                let (a0, a1) = (rd!(*a) as u64, rd!(*a as usize + 1) as u64);
                let (b0, b1) = (rd!(*b) as u64, rd!(*b as usize + 1) as u64);
                let (c0, c1) = (rd!(*c) as u64, rd!(*c as usize + 1) as u64);
                let (o0, o1) = match *kind {
                    SimdKind::F32x4 => {
                        let al = [f32::from_bits(a0 as u32), f32::from_bits((a0 >> 32) as u32), f32::from_bits(a1 as u32), f32::from_bits((a1 >> 32) as u32)];
                        let bl = [f32::from_bits(b0 as u32), f32::from_bits((b0 >> 32) as u32), f32::from_bits(b1 as u32), f32::from_bits((b1 >> 32) as u32)];
                        let cl = [f32::from_bits(c0 as u32), f32::from_bits((c0 >> 32) as u32), f32::from_bits(c1 as u32), f32::from_bits((c1 >> 32) as u32)];
                        let r0 = (al[0].mul_add(bl[0], cl[0]).to_bits() as u64)
                            | ((al[1].mul_add(bl[1], cl[1]).to_bits() as u64) << 32);
                        let r1 = (al[2].mul_add(bl[2], cl[2]).to_bits() as u64)
                            | ((al[3].mul_add(bl[3], cl[3]).to_bits() as u64) << 32);
                        (r0, r1)
                    }
                    SimdKind::F64x2 => (
                        f64::from_bits(a0).mul_add(f64::from_bits(b0), f64::from_bits(c0)).to_bits(),
                        f64::from_bits(a1).mul_add(f64::from_bits(b1), f64::from_bits(c1)).to_bits(),
                    ),
                    _ => (0, 0),
                };
                wr!(*d, o0 as i64);
                wr!(*d as usize + 1, o1 as i64);
            }
            ExtraOp::SimdReduceAdd { kind, d, src } => {
                let (s0, s1) = (rd!(*src) as u64, rd!(*src as usize + 1) as u64);
                let out = match *kind {
                    SimdKind::I32x4 => {
                        let sum = (s0 as u32 as i32)
                            .wrapping_add((s0 >> 32) as u32 as i32)
                            .wrapping_add(s1 as u32 as i32)
                            .wrapping_add((s1 >> 32) as u32 as i32);
                        sum as u32 as i64
                    }
                    SimdKind::I64x2 => (s0 as i64).wrapping_add(s1 as i64),
                    SimdKind::F32x4 => {
                        let l0 = f32::from_bits(s0 as u32);
                        let l1 = f32::from_bits((s0 >> 32) as u32);
                        let l2 = f32::from_bits(s1 as u32);
                        let l3 = f32::from_bits((s1 >> 32) as u32);
                        let sum = (l0 + l1) + (l2 + l3);
                        (sum as f64).to_bits() as i64
                    }
                    SimdKind::F64x2 => (f64::from_bits(s0) + f64::from_bits(s1)).to_bits() as i64,
                };
                wr!(*d, out);
            }
        }
        Ok(())
    }

    pub(super) fn exec_bc(&self, top: &Arc<Bc>, args: &[Value]) -> Result<Value, String> {
        #[cfg(not(debug_assertions))]
        {
            return self.exec_bc_threaded(top, args);
        }
        #[cfg(debug_assertions)]
        {
        let max = self
            .inner
            .max_depth
            .load(std::sync::atomic::Ordering::Relaxed);
        // Hoist hook snapshots once per top-level call to avoid per-call RwLock reads.
        let osr = self.inner.osr.read().expect("not poisoned").clone();
        let has_osr = osr.is_some();
        let call_hook = self.inner.hook.read().expect("not poisoned").clone();
        let deopting = self
            .inner
            .deopting
            .load(std::sync::atomic::Ordering::Relaxed);
        let profiling = self
            .inner
            .profiling
            .load(std::sync::atomic::Ordering::Relaxed);
        let arg_hook = if profiling {
            self.inner.arg_hook.read().expect("not poisoned").clone()
        } else {
            None
        };

        let _current = heap::enter_native(&self.inner.heap);
        let checking = self.inner.heap.checking();
        let _checked = checking.then(|| heap::enter_check(self.inner.heap.tracker()));

        let mut regs: Vec<i64> = vec![0; top.slots.max(64)];
        let mut bregs: Vec<Value> = if top.nboxed > 0 {
            vec![Value::Int(0); top.nboxed]
        } else {
            Vec::new()
        };
        for (p, v) in top.params.iter().zip(args) {
            top.write(p.lo as usize, v.clone(), regs.as_mut_ptr(), &mut bregs);
        }
        let mut bbase = 0usize;
        let mut frames = FrameStack(Vec::with_capacity(16));
        frames.push(Frame {
            bc: Arc::as_ptr(top),
            pc: 0,
            base: 0,
            bbase: 0,
            ret_lo: NONE16,
            ret_hi: NONE16,
            back: None,
            hot: false,
            _allocas: top.uses_stack.then(crate::vm::Frame::enter),
        });

        let mut bc: &Bc = unsafe { &*frames[0].bc };
        let mut ops_ptr: *const Op = bc.ops.as_ptr();
        let mut pc = 0usize;
        let mut base = 0usize;
        let mut r: *mut i64 = regs.as_mut_ptr();
        let slow_edge = has_osr || deopting;

        macro_rules! rd {
            ($i:expr) => {
                word_at(r, $i as usize)
            };
        }
        macro_rules! wr {
            ($i:expr, $v:expr) => {
                set_word(r, $i as usize, $v)
            };
        }
        macro_rules! fail {
            ($e:expr) => {
                return self.bc_fail($e, pc, &mut frames, &regs, &bregs)
            };
        }
        macro_rules! deliver {
            ($ret_lo:expr, $value:expr) => {{
                let lo: u16 = $ret_lo;
                if lo != NONE16 && !bc.write(lo as usize, $value, r, &mut bregs[bbase..]) {
                    fail!("a result of another kind than its type".into());
                }
            }};
        }
        macro_rules! try_osr {
            ($block:expr) => {{
                if let Some(hook) = osr.as_deref() {
                    let frame = frames.last_mut().expect("running");
                    let words = unsafe { std::slice::from_raw_parts(r, bc.slots) };
                    if let Some(done) = self.bc_osr(
                        hook,
                        bc,
                        &mut frame.back,
                        &mut frame.hot,
                        words,
                        &bregs[bbase..],
                        $block,
                    ) {
                        match done {
                            Err(e) => fail!(e),
                            Ok(value) => {
                                let finished = frames.pop().expect("running");
                                regs.truncate(finished.base);
                                bregs.truncate(finished.bbase);
                                if frames.is_empty() {
                                    return Ok(value);
                                }
                                let caller = frames.last().expect("a caller");
                                bc = unsafe { &*caller.bc };
                                ops_ptr = bc.ops.as_ptr();
                                pc = caller.pc;
                                base = caller.base;
                                bbase = caller.bbase;
                                r = unsafe { regs.as_mut_ptr().add(base) };
                                deliver!(finished.ret_lo, value);
                                continue;
                            }
                        }
                    }
                }
            }};
        }
        macro_rules! take_edge {
            ($edge_idx:expr) => {{
                let e = unsafe { *bc.edges.get_unchecked($edge_idx as usize) };
                let mlen = e.moves_len as usize;
                if mlen == 1 {
                    let (from, to) = unsafe { *bc.moves.get_unchecked(e.moves_start as usize) };
                    wr!(to, rd!(from));
                } else if mlen > 1 {
                    let ms = e.moves_start as usize;
                    let slice = unsafe { bc.moves.get_unchecked(ms..ms + mlen) };
                    if likely(!e.parallel) {
                        for &(from, to) in slice {
                            wr!(to, rd!(from));
                        }
                    } else {
                        let held: SmallVec<[i64; 4]> =
                            slice.iter().map(|&(from, _)| rd!(from)).collect();
                        for (&(_, to), v) in slice.iter().zip(held) {
                            wr!(to, v);
                        }
                    }
                }
                if unlikely(e.bmoves_len != 0) {
                    let bs = e.bmoves_start as usize;
                    let blen = e.bmoves_len as usize;
                    let slice = &bc.bmoves[bs..bs + blen];
                    let held: SmallVec<[Value; 2]> = slice
                        .iter()
                        .map(|&(from, _)| bregs[bbase + from as usize].clone())
                        .collect();
                    for (&(_, to), v) in slice.iter().zip(held) {
                        bregs[bbase + to as usize] = v;
                    }
                }
                pc = e.pc as usize;
                if unlikely(slow_edge) {
                    if deopting {
                        bc.code.note_entry(e.block as usize);
                    }
                    if e.back && has_osr {
                        try_osr!(e.block as usize);
                    }
                }
            }};
        }

        loop {
            // SAFETY: every block ends in a jump or return, so `pc` is always in bounds.
            let op = unsafe { *ops_ptr.add(pc) };
            pc += 1;
            let osr_block: u16 = match op {
                Op::Const { d, v } => {
                    wr!(d, v);
                    continue;
                }
                Op::Add64 { d, a, b } => {
                    wr!(d, rd!(a).wrapping_add(rd!(b)));
                    continue;
                }
                Op::Sub64 { d, a, b } => {
                    wr!(d, rd!(a).wrapping_sub(rd!(b)));
                    continue;
                }
                Op::Mul64 { d, a, b } => {
                    wr!(d, rd!(a).wrapping_mul(rd!(b)));
                    continue;
                }
                Op::Add64Imm { d, a, imm } => {
                    wr!(d, rd!(a).wrapping_add(imm as i64));
                    continue;
                }
                Op::Sub64Imm { d, a, imm } => {
                    wr!(d, rd!(a).wrapping_sub(imm as i64));
                    continue;
                }
                Op::Mul64Imm { d, a, imm } => {
                    wr!(d, rd!(a).wrapping_mul(imm as i64));
                    continue;
                }
                Op::DivPow2 { op, d, a, shift } => {
                    let x = rd!(a);
                    let s = shift as u32;
                    let res = match op {
                        Dv::SDiv => {
                            let bias = (x >> 63) & ((1i64 << s) - 1);
                            x.wrapping_add(bias) >> s
                        }
                        Dv::SRem => {
                            let bias = (x >> 63) & ((1i64 << s) - 1);
                            let q = x.wrapping_add(bias) >> s;
                            x.wrapping_sub(q << s)
                        }
                        Dv::UDiv => ((x as u64) >> s) as i64,
                        Dv::URem => ((x as u64) & ((1u64 << s) - 1)) as i64,
                    };
                    wr!(d, res);
                    continue;
                }
                Op::And { d, a, b } => {
                    wr!(d, rd!(a) & rd!(b));
                    continue;
                }
                Op::Or { d, a, b } => {
                    wr!(d, rd!(a) | rd!(b));
                    continue;
                }
                Op::Xor { d, a, b } => {
                    wr!(d, rd!(a) ^ rd!(b));
                    continue;
                }
                Op::Cmp64 { pred, d, a, b } => {
                    wr!(d, cmp64(pred, rd!(a), rd!(b)) as i64);
                    continue;
                }
                Op::FAdd64 { d, a, b } => {
                    let v = f64::from_bits(rd!(a) as u64) + f64::from_bits(rd!(b) as u64);
                    wr!(d, v.to_bits() as i64);
                    continue;
                }
                Op::FSub64 { d, a, b } => {
                    let v = f64::from_bits(rd!(a) as u64) - f64::from_bits(rd!(b) as u64);
                    wr!(d, v.to_bits() as i64);
                    continue;
                }
                Op::FMul64 { d, a, b } => {
                    let v = f64::from_bits(rd!(a) as u64) * f64::from_bits(rd!(b) as u64);
                    wr!(d, v.to_bits() as i64);
                    continue;
                }
                Op::FDiv64 { d, a, b } => {
                    let v = f64::from_bits(rd!(a) as u64) / f64::from_bits(rd!(b) as u64);
                    wr!(d, v.to_bits() as i64);
                    continue;
                }
                Op::FMulAdd64 { d, a, b, c } => {
                    let prod = f64::from_bits(rd!(a) as u64) * f64::from_bits(rd!(b) as u64);
                    let sum = f64::from_bits(rd!(c) as u64) + prod;
                    wr!(d, sum.to_bits() as i64);
                    continue;
                }
                Op::Select { d, c, a, b } => {
                    let v = if rd!(c) & 1 != 0 { rd!(a) } else { rd!(b) };
                    wr!(d, v);
                    continue;
                }
                Op::Offset {
                    d,
                    base: b,
                    count,
                    step,
                } => {
                    wr!(d, rd!(b).wrapping_add(rd!(count).wrapping_mul(step as i64)));
                    continue;
                }
                Op::Load8 { d, addr } => {
                    let at = rd!(addr) as u64 as usize;
                    if unlikely(checking) {
                        if let Err(e) = check_mem(at, 1, false) {
                            fail!(e);
                        }
                    }
                    wr!(d, unsafe { (at as *const u8).read_unaligned() as i64 });
                    continue;
                }
                Op::Load64 { d, addr } => {
                    let at = rd!(addr) as u64 as usize;
                    if unlikely(checking) {
                        if let Err(e) = check_mem(at, 8, false) {
                            fail!(e);
                        }
                    }
                    wr!(d, unsafe { (at as *const i64).read_unaligned() });
                    continue;
                }
                Op::LoadIdx1 { d, base: b, idx } => {
                    let at = rd!(b).wrapping_add(rd!(idx)) as u64 as usize;
                    if unlikely(checking) {
                        if let Err(e) = check_mem(at, 1, false) {
                            fail!(e);
                        }
                    }
                    wr!(d, unsafe { (at as *const u8).read_unaligned() as i64 });
                    continue;
                }
                Op::LoadIdx8 { d, base: b, idx } => {
                    let at = rd!(b).wrapping_add(rd!(idx).wrapping_mul(8)) as u64 as usize;
                    if unlikely(checking) {
                        if let Err(e) = check_mem(at, 8, false) {
                            fail!(e);
                        }
                    }
                    wr!(d, unsafe { (at as *const i64).read_unaligned() });
                    continue;
                }
                Op::Store8 { v, addr } => {
                    let at = rd!(addr) as u64 as usize;
                    if unlikely(checking) {
                        if let Err(e) = check_mem(at, 1, true) {
                            fail!(e);
                        }
                    }
                    unsafe { (at as *mut u8).write_unaligned(rd!(v) as u8) };
                    continue;
                }
                Op::Store64 { v, addr } => {
                    let at = rd!(addr) as u64 as usize;
                    if unlikely(checking) {
                        if let Err(e) = check_mem(at, 8, true) {
                            fail!(e);
                        }
                    }
                    unsafe { (at as *mut i64).write_unaligned(rd!(v)) };
                    continue;
                }
                Op::StoreIdx1 { v, base: b, idx } => {
                    let at = rd!(b).wrapping_add(rd!(idx)) as u64 as usize;
                    if unlikely(checking) {
                        if let Err(e) = check_mem(at, 1, true) {
                            fail!(e);
                        }
                    }
                    unsafe { (at as *mut u8).write_unaligned(rd!(v) as u8) };
                    continue;
                }
                Op::StoreIdx8 { v, base: b, idx } => {
                    let at = rd!(b).wrapping_add(rd!(idx).wrapping_mul(8)) as u64 as usize;
                    if unlikely(checking) {
                        if let Err(e) = check_mem(at, 8, true) {
                            fail!(e);
                        }
                    }
                    unsafe { (at as *mut i64).write_unaligned(rd!(v)) };
                    continue;
                }
                Op::Copy1 { d, s } => {
                    wr!(d, rd!(s));
                    continue;
                }
                Op::LoadAgg2 { d, addr, off1 } => {
                    let at = rd!(addr) as u64 as usize;
                    if unlikely(checking) {
                        if let Err(e) = check_mem(at, off1 as usize + 8, false) {
                            fail!(e);
                        }
                    }
                    unsafe {
                        wr!(d, (at as *const i64).read_unaligned());
                        wr!(d as usize + 1, ((at + off1 as usize) as *const i64).read_unaligned());
                    }
                    continue;
                }
                Op::StoreAgg2 { v, addr, off1 } => {
                    let at = rd!(addr) as u64 as usize;
                    if unlikely(checking) {
                        if let Err(e) = check_mem(at, off1 as usize + 8, true) {
                            fail!(e);
                        }
                    }
                    unsafe {
                        (at as *mut i64).write_unaligned(rd!(v));
                        ((at + off1 as usize) as *mut i64).write_unaligned(rd!(v as usize + 1));
                    }
                    continue;
                }
                Op::JmpFast {
                    pc: target,
                    back_block,
                } => {
                    pc = target as usize;
                    if likely(!slow_edge) {
                        continue;
                    }
                    back_block
                }
                Op::Jmp1 {
                    pc: target,
                    f0,
                    t0,
                    back_block,
                } => {
                    wr!(t0, rd!(f0));
                    pc = target as usize;
                    if likely(!slow_edge) {
                        continue;
                    }
                    back_block
                }
                Op::Jmp2 {
                    pc: target,
                    f0,
                    t0,
                    f1,
                    t1,
                    back_block,
                } => {
                    let v0 = rd!(f0);
                    let v1 = rd!(f1);
                    wr!(t0, v0);
                    wr!(t1, v1);
                    pc = target as usize;
                    if likely(!slow_edge) {
                        continue;
                    }
                    back_block
                }
                Op::Jmp(edge_idx) => {
                    take_edge!(edge_idx);
                    continue;
                }
                Op::JmpIf { c, then, otherwise } => {
                    let edge_idx = if rd!(c) != 0 { then } else { otherwise };
                    take_edge!(edge_idx);
                    continue;
                }
                Op::Cmp64JmpIfFast { pred, a, b, then_pc, else_pc } => {
                    pc = if cmp64(pred, rd!(a), rd!(b)) { then_pc } else { else_pc } as usize;
                    if likely(!deopting) { continue; }
                    NONE16
                }
                Op::CmpEqJmpIfFast { a, b, then_pc, else_pc } => {
                    pc = if rd!(a) == rd!(b) { then_pc } else { else_pc } as usize;
                    if likely(!deopting) { continue; }
                    NONE16
                }
                Op::CmpNeJmpIfFast { a, b, then_pc, else_pc } => {
                    pc = if rd!(a) != rd!(b) { then_pc } else { else_pc } as usize;
                    if likely(!deopting) { continue; }
                    NONE16
                }
                Op::CmpSltJmpIfFast { a, b, then_pc, else_pc } => {
                    pc = if rd!(a) < rd!(b) { then_pc } else { else_pc } as usize;
                    if likely(!deopting) { continue; }
                    NONE16
                }
                Op::CmpSleJmpIfFast { a, b, then_pc, else_pc } => {
                    pc = if rd!(a) <= rd!(b) { then_pc } else { else_pc } as usize;
                    if likely(!deopting) { continue; }
                    NONE16
                }
                Op::CmpSgtJmpIfFast { a, b, then_pc, else_pc } => {
                    pc = if rd!(a) > rd!(b) { then_pc } else { else_pc } as usize;
                    if likely(!deopting) { continue; }
                    NONE16
                }
                Op::CmpSgeJmpIfFast { a, b, then_pc, else_pc } => {
                    pc = if rd!(a) >= rd!(b) { then_pc } else { else_pc } as usize;
                    if likely(!deopting) { continue; }
                    NONE16
                }
                Op::Cmp64JmpIf { pred, a, b, then, otherwise } => {
                    let edge_idx = if cmp64(pred, rd!(a), rd!(b)) { then } else { otherwise };
                    take_edge!(edge_idx);
                    continue;
                }
                Op::CmpEqJmpIf { a, b, then, otherwise } => {
                    let edge_idx = if rd!(a) == rd!(b) { then } else { otherwise };
                    take_edge!(edge_idx);
                    continue;
                }
                Op::CmpSltJmpIf { a, b, then, otherwise } => {
                    let edge_idx = if rd!(a) < rd!(b) { then } else { otherwise };
                    take_edge!(edge_idx);
                    continue;
                }
                Op::CmpSleJmpIf { a, b, then, otherwise } => {
                    let edge_idx = if rd!(a) <= rd!(b) { then } else { otherwise };
                    take_edge!(edge_idx);
                    continue;
                }
                Op::CmpSgeJmpIf { a, b, then, otherwise } => {
                    let edge_idx = if rd!(a) >= rd!(b) { then } else { otherwise };
                    take_edge!(edge_idx);
                    continue;
                }
                Op::Call(call_idx) => {
                    let c = unsafe { *bc.calls.get_unchecked(call_idx as usize) };
                    let s = unsafe { bc.sites.get_unchecked(c.site as usize) };
                    let args_slice = unsafe {
                        bc.call_args
                            .get_unchecked(c.args_start as usize..c.args_start as usize + c.args_len as usize)
                    };
                    if let Callable::Host(host_fn) = &*s.callable {
                        let values: SmallVec<[Value; 4]> = args_slice
                            .iter()
                            .map(|&(lo, _)| bc.read(lo as usize, r, &bregs[bbase..]))
                            .collect();
                        if self.inner.heap.checking() {
                            for v in &values {
                                if let Value::Int(address) = v {
                                    self.inner.heap.escape_containing(*address as u64 as usize);
                                }
                            }
                        }
                        match host_fn(&values) {
                            Ok(v) => {
                                if c.ret_lo != NONE16
                                    && !bc.write(c.ret_lo as usize, v, r, &mut bregs[bbase..])
                                {
                                    fail!("a result of another kind than its type".into());
                                }
                            }
                            Err(e) => fail!(e),
                        }
                        continue;
                    }
                    if let Callable::FastHost { fast, fallback } = &*s.callable {
                        let mut raw = [0i64; 5];
                        let n = args_slice.len();
                        let mut bail = 0u8;
                        let fast_res = if n == fast.arity()
                            && c.ret_hi == NONE16
                            && args_slice.iter().all(|&(_, hi)| hi == NONE16)
                        {
                            for (k, &(lo, _)) in args_slice.iter().enumerate() {
                                raw[k] = unsafe { *r.add(lo as usize) };
                            }
                            fast.call_raw(&raw[..n], &mut bail)
                        } else {
                            bail = 1;
                            None
                        };
                        if bail == 0 {
                            if let Some(val) = fast_res {
                                if c.ret_lo != NONE16 {
                                    unsafe { *r.add(c.ret_lo as usize) = val };
                                }
                            }
                        } else {
                            let values: SmallVec<[Value; 4]> = args_slice
                                .iter()
                                .map(|&(lo, _)| bc.read(lo as usize, r, &bregs[bbase..]))
                                .collect();
                            match fallback(&values) {
                                Ok(v) => {
                                    if c.ret_lo != NONE16
                                        && !bc.write(c.ret_lo as usize, v, r, &mut bregs[bbase..])
                                    {
                                        fail!("a result of another kind than its type".into());
                                    }
                                }
                                Err(e) => fail!(e),
                            }
                        }
                        continue;
                    }
                    let Callable::Ir {
                        unit,
                        op: fop,
                        id,
                        sig,
                        stub,
                        code: fcode,
                        ..
                    } = &*s.callable
                    else {
                        fail!("a call of something that is not a function".into());
                    };
                    let entry = match &call_hook {
                        Some(hook) => hook(*id),
                        None => {
                            self.inner.runtime.note_call(*id);
                            self.inner.runtime.entry(*id)
                        }
                    };
                    if likely(entry == *stub || entry <= IN_VM) {
                        if unlikely(profiling) {
                            if let Some(ah) = &arg_hook {
                                let values: SmallVec<[Value; 4]> = args_slice
                                    .iter()
                                    .map(|&(lo, _)| bc.read(lo as usize, r, &bregs[bbase..]))
                                    .collect();
                                ah(*id, &values);
                            }
                        }
                        if unlikely(deopting) {
                            self.note_interpreted(&s.name, unit, *fop, fcode);
                        }
                        if unlikely(frames.len() >= max) {
                            fail!(format!("calls nested deeper than {max}"));
                        }
                        let callee: &Bc = match s.bc.get() {
                            // SAFETY: the VM owns the code and outlives the run
                            Some(cb) => unsafe { &*cb.as_ptr() },
                            None => match self.bc_for(&s.callable) {
                                Some(cb) => {
                                    let _ = s.bc.set(Arc::downgrade(&cb));
                                    // SAFETY: the VM owns the code and outlives the run
                                    unsafe { &*Arc::as_ptr(&cb) }
                                }
                                None => fail!(format!("`{}` cannot run here", s.name)),
                            },
                        };
                        let new_base = base + bc.slots;
                        let need = new_base + callee.slots;
                        if unlikely(regs.len() < need) {
                            let grown = need.max(regs.len() * 2);
                            regs.resize(grown, 0);
                        }
                        let new_bbase = bbase + bc.nboxed;
                        if unlikely(callee.nboxed > 0 || bc.nboxed > 0) {
                            bregs.resize(new_bbase + callee.nboxed, Value::Int(0));
                        }
                        let caller_r = unsafe { regs.as_mut_ptr().add(base) };
                        let callee_r = unsafe { regs.as_mut_ptr().add(new_base) };
                        if likely(callee.all_scalar_params) {
                            for (&(lo, _), p) in args_slice.iter().zip(&callee.params) {
                                unsafe {
                                    *callee_r.add(p.lo as usize) = *caller_r.add(lo as usize);
                                }
                            }
                        } else {
                            for (&(lo, hi), p) in args_slice.iter().zip(&callee.params) {
                                match p.ty {
                                    Ty::Boxed => {
                                        bregs[new_bbase + p.hi as usize] =
                                            bregs[bbase + hi as usize].clone()
                                    }
                                    Ty::Agg(n) => unsafe {
                                        let count = callee.aggs[n as usize].leaves();
                                        std::ptr::copy_nonoverlapping(
                                            caller_r.add(hi as usize),
                                            callee_r.add(p.hi as usize),
                                            count,
                                        );
                                    },
                                    Ty::Simd128(_) => unsafe {
                                        std::ptr::copy_nonoverlapping(
                                            caller_r.add(hi as usize),
                                            callee_r.add(p.hi as usize),
                                            2,
                                        );
                                    },
                                    _ => unsafe {
                                        *callee_r.add(p.lo as usize) = *caller_r.add(lo as usize);
                                        if p.hi != NONE16 {
                                            *callee_r.add(p.hi as usize) =
                                                *caller_r.add(hi as usize);
                                        }
                                    },
                                }
                            }
                        }
                        frames.last_mut().expect("running").pc = pc;
                        frames.push(Frame {
                            bc: callee as *const Bc,
                            pc: 0,
                            base: new_base,
                            bbase: new_bbase,
                            ret_lo: c.ret_lo,
                            ret_hi: c.ret_hi,
                            back: None,
                            hot: false,
                            _allocas: callee.uses_stack.then(crate::vm::Frame::enter),
                        });
                        bc = callee;
                        ops_ptr = bc.ops.as_ptr();
                        base = new_base;
                        bbase = new_bbase;
                        r = callee_r;
                        pc = 0;
                    } else {
                        let Some(sig) = sig.as_ref() else {
                            fail!(format!(
                                "{}: native code needs a signature of integers, floats and pointers",
                                s.name
                            ));
                        };
                        let values: SmallVec<[Value; 4]> = args_slice
                            .iter()
                            .map(|&(lo, _)| bc.read(lo as usize, r, &bregs[bbase..]))
                            .collect();
                        let _ = crate::vm::take_error();
                        let result = self.native_call(&s.name, entry, sig, &values);
                        let result = match crate::vm::take_error() {
                            Some(error) => Err(error),
                            None => result,
                        };
                        match result {
                            Err(e) => fail!(e),
                            Ok(v) => deliver!(c.ret_lo, v),
                        }
                    }
                    continue;
                }
                Op::Ret { src, hi } => {
                    if unlikely(frames.len() == 1) {
                        return Ok(match bc.ret {
                            Some(_) => bc.read(src as usize, r, &bregs[bbase..]),
                            None => Value::Int(0),
                        });
                    }
                    let (done, done_r, done_bbase) = (bc, r, bbase);
                    let finished = frames.pop().expect("running");
                    let caller = frames.last().expect("a caller");
                    bc = unsafe { &*caller.bc };
                    ops_ptr = bc.ops.as_ptr();
                    pc = caller.pc;
                    base = caller.base;
                    bbase = caller.bbase;
                    r = unsafe { regs.as_mut_ptr().add(base) };
                    if finished.ret_lo != NONE16 {
                        if likely(done.scalar_ret) {
                            wr!(finished.ret_lo, word_at(done_r, src as usize));
                        } else {
                            match done.ret {
                                Some(Ty::Boxed) => {
                                    let v = bregs[done_bbase + hi as usize].clone();
                                    bregs[bbase + finished.ret_hi as usize] = v;
                                }
                                Some(Ty::Agg(n)) => unsafe {
                                    let count = done.aggs[n as usize].leaves();
                                    std::ptr::copy_nonoverlapping(
                                        done_r.add(hi as usize),
                                        r.add(finished.ret_hi as usize),
                                        count,
                                    );
                                },
                                Some(Ty::Simd128(_)) => unsafe {
                                    std::ptr::copy_nonoverlapping(
                                        done_r.add(hi as usize),
                                        r.add(finished.ret_hi as usize),
                                        2,
                                    );
                                },
                                Some(_) => {
                                    wr!(finished.ret_lo, word_at(done_r, src as usize));
                                    if finished.ret_hi != NONE16 {
                                        wr!(finished.ret_hi, word_at(done_r, hi as usize));
                                    }
                                }
                                None => {}
                            }
                        }
                    }
                    if unlikely(finished.bbase < bregs.len()) {
                        bregs.truncate(finished.bbase);
                    }
                    continue;
                }
                Op::Extra(idx) => {
                    let eop = unsafe { bc.extra.get_unchecked(idx as usize) };
                    if let Err(e) =
                        self.bc_exec_extra(eop, bc, pc, r, bbase, &mut bregs, &mut frames, checking)
                    {
                        fail!(e);
                    }
                    continue;
                }
            };
            // Shared cold edge hook (deopt entry tracking + OSR back-edge) for direct jump ops.
            if deopting {
                note_pc_entry(bc, pc);
            }
            if osr_block != NONE16 && has_osr {
                try_osr!(osr_block as usize);
            }
        }
        }
    }

    pub(super) fn bc_record(&self, error: &str, frames: &[Frame], regs: &[i64], bregs: &[Value]) {
        let mut acts: Vec<crate::vm::Activation> = Vec::new();
        let mut values: Vec<Value> = Vec::new();
        for f in frames {
            let bc = unsafe { &*f.bc };
            let at = values.len();
            for slot in 0..bc.narrow {
                values.push(bc.read(
                    slot,
                    regs[f.base..].as_ptr(),
                    bregs.get(f.bbase..).unwrap_or(&[]),
                ));
            }
            let (block, index) = bc
                .origin
                .get(f.pc.saturating_sub(1))
                .copied()
                .unwrap_or((0, 0));
            acts.push(crate::vm::Activation {
                name: bc.name.clone(),
                unit: bc.unit.clone(),
                func: bc.func,
                code: bc.code.clone(),
                base: at,
                block: block as usize,
                pc: index as usize,
                back: None,
                hot: false,
                _allocas: None,
            });
        }
        crate::vm::backtrace::record(error, crate::vm::backtrace::Backtrace::capture(&acts, &values));
    }

    #[cold]
    #[inline(never)]
    pub(super) fn bc_osr(
        &self,
        hook: &dyn osr::OsrHook,
        bc: &Bc,
        back: &mut Option<Box<[u32]>>,
        hot: &mut bool,
        words: &[i64],
        boxed: &[Value],
        to: usize,
    ) -> Option<Result<Value, String>> {
        let counts = back.get_or_insert_with(|| vec![0u32; bc.blocks].into_boxed_slice());
        counts[to] += 1;
        let (count, threshold) = (counts[to], hook.threshold());
        if !*hot && (count < threshold || (count - threshold) % 256 != 0) {
            return None;
        }
        let Some(plan) = bc.code.osr_plan(&bc.unit.module, bc.func, to, true) else {
            if count >= threshold {
                *hot = true;
            }
            return None;
        };
        let site = osr::OsrSite {
            unit: osr::OsrUnit(bc.unit.clone()),
            function: &bc.name,
            func: bc.func,
            header: to,
            count,
        };
        let entry = hook.back_edge(&site)?;
        let wanted = entry.inputs.as_ref().unwrap_or(&plan.inputs);
        let values: Option<Vec<Value>> = wanted
            .iter()
            .map(|v| bc.code.slot(*v).map(|s| bc.read(s, words.as_ptr(), boxed)))
            .collect();
        let values = values?;
        let _ = crate::vm::take_error();
        let result = self.native_call(&bc.name, entry.address, &entry.sig, &values);
        if result.is_err() {
            crate::vm::backtrace::continued_in_native();
        }
        Some(match crate::vm::take_error() {
            Some(error) => Err(error),
            None => result,
        })
    }
}
