use super::*;

/// The word `i` of the running frame (`r` is its first word; every slot an op names is inside the frame, which was sized when it was pushed).
#[inline(always)]
fn word_at(r: *mut i64, i: usize) -> i64 {
    // SAFETY: as above
    unsafe { *r.add(i) }
}

#[inline(always)]
fn set_word(r: *mut i64, i: usize, v: i64) {
    // SAFETY: as above
    unsafe { *r.add(i) = v }
}


/// How many bytes a word of type `mem` takes in memory.
fn mem_bytes(mem: Mem) -> usize {
    match mem {
        Mem::Int(n) => n as usize,
        Mem::F32 => 4,
        Mem::F64 => 8,
    }
}

/// The bytes a struct of numbers takes from its first word to the end of its last.
fn extent(items: &[(u32, Mem)]) -> usize {
    items.iter().map(|&(offset, mem)| offset as usize + mem_bytes(mem)).max().unwrap_or(0)
}

/// The word of type `mem` at `at`, as the engine holds it (the program's pointer, as in the first interpreter's `llvm.load`).
#[inline(always)]
fn load_word(at: usize, mem: Mem) -> i64 {
    // SAFETY: the program's pointer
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
    // SAFETY: the program's pointer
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

/// The innermost frames of the engine's stack as the first interpreter's activations, for the report of where memory was made (see `capture_site`).
fn site_activations(frames: &[Frame]) -> Vec<crate::vm::Activation> {
    let from = frames.len().saturating_sub(8);
    frames[from..]
        .iter()
        .map(|f| {
            // SAFETY: a frame's `Bc` is alive while the frame is
            let bc = unsafe { &*f.bc };
            // (the call is the op before the one the frame goes on with)
            let (block, index) = bc.origin.get(f.pc.saturating_sub(1)).copied().unwrap_or((0, 0));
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


impl Vm {
    pub(super) fn exec_bc(&self, top: &Arc<Bc>, args: &[Value]) -> Result<Value, String> {
        let max = self.inner.max_depth.load(std::sync::atomic::Ordering::Relaxed);
        let osr = self.inner.osr.read().expect("not poisoned").clone();
        let _current = heap::enter_native(&self.inner.heap);
        // with memory checking on, the loads and stores of this run are checked against the heap, as the first interpreter checks them
        let checking = self.inner.heap.checking();
        let _checked = checking.then(|| heap::enter_check(self.inner.heap.tracker()));
        let mut regs: Vec<i64> = vec![0; top.slots.max(64)];
        let mut bregs: Vec<Value> = vec![Value::Int(0); top.nboxed];
        for (p, v) in top.params.iter().zip(args) {
            top.write(p.lo as usize, v.clone(), regs.as_mut_ptr(), &mut bregs);
        }
        let mut bbase = 0usize;
        let mut frames: Vec<Frame> = vec![Frame { bc: Arc::as_ptr(top), pc: 0, base: 0, bbase: 0, ret: (NONE, NONE), back: None, hot: false }];
        // SAFETY (the raw pointers below): a `Bc` outlives the run (the top one is held by the caller, the callees by the call sites of the ones that call
        // them), and `regs` is sized for every frame before one is pushed, so the word pointer is renewed whenever the vector may have moved
        let mut bc: &Bc = unsafe { &*frames[0].bc };
        let mut pc = 0usize;
        let mut base = 0usize;
        let mut r: *mut i64 = regs.as_mut_ptr();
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
                let p: &(u32, u32) = $p;
                let high = if p.1 != NONE { rd!(p.1) as u64 as u128 } else { 0 };
                (high << 64) | (rd!(p.0) as u64 as u128)
            }};
        }
        macro_rules! wrw {
            ($p:expr, $v:expr) => {{
                let p: &(u32, u32) = $p;
                let v: u128 = $v;
                if p.1 != NONE {
                    wr!(p.0, v as u64 as i64);
                    wr!(p.1, (v >> 64) as u64 as i64);
                } else {
                    wr!(p.0, v as u64 as i64);
                }
            }};
        }
        macro_rules! fail {
            ($e:expr) => {{
                let mut e: String = $e;
                // where it happened, while the frames are still there (as the first interpreter records it)
                frames.last_mut().expect("running").pc = pc;
                self.bc_record(&e, &frames, &regs, &bregs);
                // the error goes out through each caller, which puts its name in front (the outermost is named by `interpret`)
                while frames.len() > 1 {
                    let f = frames.pop().expect("more than one");
                    // SAFETY: a frame's `Bc` is alive
                    e = format!("{}: {e}", unsafe { &*f.bc }.name);
                }
                return Err(e);
            }};
        }
        // a value that comes back from a call goes to the slot the call named
        macro_rules! deliver {
            ($ret:expr, $value:expr) => {{
                let ret: (u32, u32) = $ret;
                if ret.0 != NONE && !bc.write(ret.0 as usize, $value, r, &mut bregs[bbase..]) {
                    fail!("a result of another kind than its type".into());
                }
            }};
        }
        // the edge `e` is taken: the arguments move, the entry is counted, and a loop that runs hot may go native
        macro_rules! take {
            ($e:expr) => {{
                let e: &Edge = $e;
                if e.moves.is_empty() {
                } else if !e.parallel {
                    for &(from, to) in &e.moves {
                        wr!(to, rd!(from));
                    }
                } else {
                    let held: SmallVec<[i64; 4]> = e.moves.iter().map(|&(from, _)| rd!(from)).collect();
                    for (&(_, to), v) in e.moves.iter().zip(held) {
                        wr!(to, v);
                    }
                }
                if !e.bmoves.is_empty() {
                    let held: SmallVec<[Value; 2]> = e.bmoves.iter().map(|&(from, _)| bregs[bbase + from as usize].clone()).collect();
                    for (&(_, to), v) in e.bmoves.iter().zip(held) {
                        bregs[bbase + to as usize] = v;
                    }
                }
                bc.code.note_entry(e.block as usize);
                pc = e.pc as usize;
                if e.back {
                    if let Some(hook) = &osr {
                        let frame = frames.last_mut().expect("running");
                        let words = unsafe { std::slice::from_raw_parts(r, bc.slots) };
                        if let Some(done) = self.bc_osr(&**hook, bc, &mut frame.back, &mut frame.hot, words, &bregs[bbase..], e.block as usize) {
                            match done {
                                Err(e) => fail!(e),
                                Ok(value) => {
                                    // the function returns what native code returned
                                    let finished = frames.pop().expect("running");
                                    regs.truncate(finished.base);
                                    bregs.truncate(finished.bbase);
                                    if frames.is_empty() {
                                        return Ok(value);
                                    }
                                    let caller = frames.last().expect("a caller");
                                    // SAFETY: the caller's `Bc` is alive
                                    bc = unsafe { &*caller.bc };
                                    pc = caller.pc;
                                    base = caller.base;
                                    bbase = caller.bbase;
                                    r = unsafe { regs.as_mut_ptr().add(base) };
                                    deliver!(finished.ret, value);
                                    continue;
                                }
                            }
                        }
                    }
                }
            }};
        }
        loop {
            // SAFETY: a block ends in a jump or a return, so `pc` is always an op
            let op = unsafe { bc.ops.get_unchecked(pc) };
            pc += 1;
            match op {
                Op::Const { d, v } => wr!(*d, *v),
                Op::Add { d, a, b, m } => wr!(*d, (rd!(*a) as u64).wrapping_add(rd!(*b) as u64) as i64 & *m as i64),
                Op::Sub { d, a, b, m } => wr!(*d, (rd!(*a) as u64).wrapping_sub(rd!(*b) as u64) as i64 & *m as i64),
                Op::Mul { d, a, b, m } => wr!(*d, (rd!(*a) as u64).wrapping_mul(rd!(*b) as u64) as i64 & *m as i64),
                Op::And { d, a, b } => wr!(*d, rd!(*a) & rd!(*b)),
                Op::Or { d, a, b } => wr!(*d, rd!(*a) | rd!(*b)),
                Op::Xor { d, a, b } => wr!(*d, rd!(*a) ^ rd!(*b)),
                Op::Cmp { pred, d, a, b, bits } => {
                    let (x, y) = (rd!(*a), rd!(*b));
                    let m = mask(*bits);
                    let (ux, uy) = (x as u64 & m, y as u64 & m);
                    let t = pred.test(ux, uy, sext(x, *bits), sext(y, *bits));
                    wr!(*d, t as i64);
                }
                Op::FCmp { pred, d, a, b } => {
                    let t = pred.test(f64::from_bits(rd!(*a) as u64), f64::from_bits(rd!(*b) as u64));
                    wr!(*d, t as i64);
                }
                Op::Cast { signed, d, s, from, to } => {
                    let x = rd!(*s);
                    let wide = if *signed { sext(x, *from) as u64 } else { x as u64 & mask(*from) };
                    wr!(*d, (wide & mask(*to)) as i64);
                }
                Op::Select { d, c, a, b } => {
                    let v = if rd!(*c) & 1 != 0 { rd!(*a) } else { rd!(*b) };
                    wr!(*d, v);
                }
                Op::BSelect { d, c, a, b } => {
                    let v = bregs[bbase + if rd!(*c) & 1 != 0 { *a } else { *b } as usize].clone();
                    bregs[bbase + *d as usize] = v;
                }
                Op::Slow { site } => {
                    let s = &bc.slow[*site as usize];
                    let instr = &bc.code.blocks[s.block as usize].instrs[s.index as usize];
                    let Some(dialect) = &instr.dialect else {
                        fail!(format!("`{}` belongs to no dialect", instr.name));
                    };
                    // the op runs on the values it reads, in a register file of the first interpreter's kind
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
                            value_base: bc.code.value_base(),
                            name: &instr.name,
                            unit: &bc.unit,
                            func: bc.func,
                            code: &bc.code,
                            function: &bc.name,
                        };
                        dialect.vm_exec(&mut frame, s.op)
                    };
                    match done {
                        Err(e) => fail!(e),
                        Ok(Some(crate::vm::Flow::Next)) => {}
                        Ok(_) => fail!(format!("`{}` has no interpretation in dialect `{}`", instr.name, dialect.name())),
                    }
                    for &slot in &s.results {
                        let v = std::mem::replace(&mut tmp[slot], Value::Int(0));
                        if !bc.write(slot, v, r, &mut bregs[bbase..]) {
                            fail!(format!("`{}` made a value of another kind than its type", instr.name));
                        }
                    }
                }
                Op::Copy { d, s, n } => {
                    // SAFETY: the words are inside the frame (`d` and `s` are slots of the function and its aggregates)
                    unsafe { std::ptr::copy(r.add(*s as usize), r.add(*d as usize), *n as usize) };
                }
                Op::LoadAgg { addr, d, items } => {
                    let at = rd!(*addr) as u64 as usize;
                    if checking {
                        if let Err(e) = heap::check_access(at, extent(items), false) {
                            fail!(e);
                        }
                    }
                    for (k, &(offset, mem)) in items.iter().enumerate() {
                        wr!(*d as usize + k, load_word(at + offset as usize, mem));
                    }
                }
                Op::StoreAgg { v, addr, items } => {
                    let at = rd!(*addr) as u64 as usize;
                    if checking {
                        if let Err(e) = heap::check_access(at, extent(items), true) {
                            fail!(e);
                        }
                    }
                    for (k, &(offset, mem)) in items.iter().enumerate() {
                        store_word(at + offset as usize, mem, rd!(*v as usize + k));
                    }
                }
                Op::Shift { op, d, a, by, bits } => {
                    let x = rd!(*a);
                    let ux = x as u64 & mask(*bits);
                    let r = match op {
                        Sh::Left => ux << by,
                        Sh::RightLogical => ux >> by,
                        Sh::RightArith => (sext(x, *bits) >> by) as u64,
                    } & mask(*bits);
                    wr!(*d, r as i64);
                }
                Op::Div { op, d, a, y, bits } => {
                    let x = rd!(*a);
                    let (ux, uy) = (x as u64 & mask(*bits), *y as u64 & mask(*bits));
                    let r = match op {
                        Dv::UDiv => ux / uy,
                        Dv::URem => ux % uy,
                        Dv::SDiv => (sext(x, *bits) / sext(*y, *bits)) as u64,
                        Dv::SRem => (sext(x, *bits) % sext(*y, *bits)) as u64,
                    } & mask(*bits);
                    wr!(*d, r as i64);
                }
                Op::Float { op, d, a, b, single } => {
                    let (x, y) = (f64::from_bits(rd!(*a) as u64), f64::from_bits(rd!(*b) as u64));
                    let v = match op {
                        FBin::Add => x + y,
                        FBin::Sub => x - y,
                        FBin::Mul => x * y,
                        FBin::Div => x / y,
                    };
                    wr!(*d, (if *single { v as f32 as f64 } else { v }).to_bits() as i64);
                }
                Op::Offset { d, base: b, count, step } => wr!(*d, rd!(*b).wrapping_add(rd!(*count).wrapping_mul(*step))),
                Op::Load { d, addr, mem } => {
                    let at = rd!(*addr) as u64 as usize;
                    if checking {
                        if let Err(e) = heap::check_access(at, mem_bytes(*mem), false) {
                            fail!(e);
                        }
                    }
                    wr!(*d, load_word(at, *mem));
                }
                Op::Store { v, addr, mem } => {
                    let at = rd!(*addr) as u64 as usize;
                    if checking {
                        if let Err(e) = heap::check_access(at, mem_bytes(*mem), true) {
                            fail!(e);
                        }
                    }
                    store_word(at, *mem, rd!(*v));
                }
                Op::Jmp(e) => take!(e),
                Op::JmpIf { c, then, otherwise } => {
                    let e: &Edge = if rd!(*c) != 0 { then } else { otherwise };
                    take!(e)
                }
                Op::Call { site, args, ret } => {
                    let s = &bc.sites[*site as usize];
                    let callable = s.callable.get().expect("set when built");
                    let Callable::Ir { unit, op: fop, id, sig, stub, code: fcode, .. } = &**callable else {
                        fail!("a call of something that is not a function".into());
                    };
                    let entry = self.entry_of(*id);
                    if entry == *stub || entry <= IN_VM {
                        if self.inner.profiling.load(std::sync::atomic::Ordering::Relaxed) {
                            let values: Vec<Value> = args.iter().map(|&(lo, _)| bc.read(lo as usize, r, &bregs[bbase..])).collect();
                            self.note_args(*id, &values);
                        }
                        self.note_interpreted(&s.name, unit, *fop, fcode);
                        if frames.len() >= max {
                            fail!(format!("calls nested deeper than {max}"));
                        }
                        // (the site keeps the callee: it is not cloned for a call)
                        let callee: &Bc = match s.bc.get() {
                            Some(c) => &**c,
                            None => match self.bc_for(callable) {
                                Some(c) => {
                                    let _ = s.bc.set(c);
                                    &**s.bc.get().expect("just set")
                                }
                                None => fail!(format!("`{}` cannot run here", s.name)),
                            },
                        };
                        let new_base = base + bc.slots;
                        let need = new_base + callee.slots;
                        if regs.len() < need {
                            let grown = need.max(regs.len() * 2);
                            regs.resize(grown, 0);
                        }
                        let new_bbase = bbase + bc.nboxed;
                        if callee.nboxed > 0 || bc.nboxed > 0 {
                            bregs.resize(new_bbase + callee.nboxed, Value::Int(0));
                        }
                        // (the vector may have moved)
                        let caller_r = unsafe { regs.as_mut_ptr().add(base) };
                        let callee_r = unsafe { regs.as_mut_ptr().add(new_base) };
                        for (&(lo, hi), p) in args.iter().zip(&callee.params) {
                            match p.ty {
                                Ty::Boxed => bregs[new_bbase + p.hi as usize] = bregs[bbase + hi as usize].clone(),
                                // SAFETY: slots of the two frames, which do not overlap
                                Ty::Agg(n) => unsafe {
                                    let count = callee.aggs[n as usize].leaves();
                                    std::ptr::copy_nonoverlapping(caller_r.add(hi as usize), callee_r.add(p.hi as usize), count);
                                },
                                _ => unsafe {
                                    *callee_r.add(p.lo as usize) = *caller_r.add(lo as usize);
                                    if p.hi != NONE {
                                        *callee_r.add(p.hi as usize) = *caller_r.add(hi as usize);
                                    }
                                },
                            }
                        }
                        frames.last_mut().expect("running").pc = pc;
                        frames.push(Frame { bc: callee as *const Bc, pc: 0, base: new_base, bbase: new_bbase, ret: *ret, back: None, hot: false });
                        bc = callee;
                        base = new_base;
                        bbase = new_bbase;
                        r = callee_r;
                        pc = 0;
                    } else {
                        // native code (the JIT's) has the function now: it is called with values
                        let Some(sig) = sig.as_ref() else {
                            fail!(format!("{}: native code needs a signature of integers, floats and pointers", s.name));
                        };
                        let values: Vec<Value> = args.iter().map(|&(lo, _)| bc.read(lo as usize, r, &bregs[bbase..])).collect();
                        let _ = crate::vm::take_error();
                        let result = self.native_call(&s.name, entry, sig, &values);
                        let result = match crate::vm::take_error() {
                            Some(error) => Err(error),
                            None => result,
                        };
                        match result {
                            Err(e) => fail!(e),
                            Ok(v) => deliver!(*ret, v),
                        }
                    }
                }
                Op::Heap { which, args, ret } => {
                    let values: SmallVec<[Value; 4]> = args.iter().map(|&a| Value::Int(rd!(a))).collect();
                    // the place a block is made, for the report of what is never freed
                    let tracking = self.inner.heap.tracking_sites();
                    if tracking {
                        frames.last_mut().expect("running").pc = pc;
                        let acts = site_activations(&frames);
                        heap::set_site(crate::vm::backtrace::Backtrace::capture_site(&acts));
                    }
                    // (what `memcpy` writes is initialized, as far as it goes)
                    if checking && matches!(which, crate::vm::HeapFn::Memcpy) {
                        if let [Value::Int(to), _, Value::Int(len)] = &values[..] {
                            self.inner.heap.mark_init(*to as u64 as usize, *len as u64 as usize);
                        }
                    }
                    let result = self.heap_direct(*which, &values);
                    if tracking {
                        heap::clear_site();
                    }
                    match result {
                        Err(e) => fail!(e),
                        Ok(v) => {
                            if *ret != NONE {
                                wr!(*ret, words_of(&v, Ty::Int).map_or(0, |w| w.0));
                            }
                        }
                    }
                }
                Op::Ret { src, hi } => {
                    if frames.len() == 1 {
                        return Ok(match bc.ret {
                            Some(_) => bc.read(*src as usize, r, &bregs[bbase..]),
                            None => Value::Int(0),
                        });
                    }
                    let (done, done_r, done_bbase) = (bc, r, bbase);
                    let finished = frames.pop().expect("running");
                    let caller = frames.last().expect("a caller");
                    // SAFETY: the caller's `Bc` is alive
                    bc = unsafe { &*caller.bc };
                    pc = caller.pc;
                    base = caller.base;
                    bbase = caller.bbase;
                    r = unsafe { regs.as_mut_ptr().add(base) };
                    if finished.ret.0 != NONE {
                        match done.ret {
                            Some(Ty::Boxed) => {
                                let v = bregs[done_bbase + *hi as usize].clone();
                                bregs[bbase + finished.ret.1 as usize] = v;
                            }
                            // SAFETY: slots of the two frames, which do not overlap
                            Some(Ty::Agg(n)) => unsafe {
                                let count = done.aggs[n as usize].leaves();
                                std::ptr::copy_nonoverlapping(done_r.add(*hi as usize), r.add(finished.ret.1 as usize), count);
                            },
                            Some(_) => {
                                wr!(finished.ret.0, word_at(done_r, *src as usize));
                                if finished.ret.1 != NONE {
                                    wr!(finished.ret.1, word_at(done_r, *hi as usize));
                                }
                            }
                            None => {}
                        }
                    }
                    if finished.bbase < bregs.len() {
                        bregs.truncate(finished.bbase);
                    }
                }
                Op::WConst { d, v } => {
                    wr!(d.0, *v as u64 as i64);
                    wr!(d.1, (*v >> 64) as u64 as i64);
                }
                Op::WBin { op, d, a, b, bits } => {
                    let (x, y) = (rdw!(a), rdw!(b));
                    let m = mask128(*bits);
                    let v = match op {
                        Bin::Add => x.wrapping_add(y),
                        Bin::Sub => x.wrapping_sub(y),
                        Bin::Mul => x.wrapping_mul(y),
                        Bin::And => x & y,
                        Bin::Or => x | y,
                        Bin::Xor => x ^ y,
                    } & m;
                    wrw!(d, v);
                }
                Op::WCmp { pred, d, a, b, bits } => {
                    let m = mask128(*bits);
                    let (x, y) = (rdw!(a) & m, rdw!(b) & m);
                    let t = pred.test(x, y, sext128(x, *bits), sext128(y, *bits));
                    wr!(*d, t as i64);
                }
                Op::WCast { signed, d, s, from, to } => {
                    let pattern = rdw!(s) & mask128(*from);
                    let wide = if *signed { sext128(pattern, *from) as u128 } else { pattern };
                    wrw!(d, wide & mask128(*to));
                }
                Op::WShift { op, d, a, by, bits } => {
                    let x = rdw!(a) & mask128(*bits);
                    let v = match op {
                        Sh::Left => x << by,
                        Sh::RightLogical => x >> by,
                        Sh::RightArith => (sext128(x, *bits) >> by) as u128,
                    } & mask128(*bits);
                    wrw!(d, v);
                }
                Op::WDiv { op, d, a, y, bits } => {
                    let x = rdw!(a) & mask128(*bits);
                    let v = match op {
                        Dv::UDiv => x / *y,
                        Dv::URem => x % *y,
                        Dv::SDiv => (sext128(x, *bits) / sext128(*y, *bits)) as u128,
                        Dv::SRem => (sext128(x, *bits) % sext128(*y, *bits)) as u128,
                    } & mask128(*bits);
                    wrw!(d, v);
                }
                Op::FloatK { op, d, a, b, kind } => {
                    let (x, y) = (f64::from_bits(rd!(*a) as u64), f64::from_bits(rd!(*b) as u64));
                    let v = match op {
                        FBin::Add => x + y,
                        FBin::Sub => x - y,
                        FBin::Mul => x * y,
                        FBin::Div => x / y,
                    };
                    wr!(*d, crate::vm::num::round(*kind, v).to_bits() as i64);
                }
                Op::FRound { d, s, kind } => {
                    let x = f64::from_bits(rd!(*s) as u64);
                    wr!(*d, crate::vm::num::round(*kind, x).to_bits() as i64);
                }
                Op::IToF { signed, d, s, bits, kind } => {
                    let x = rd!(*s);
                    let v = if *signed {
                        let n = sext(x, *bits);
                        if matches!(kind, FloatKind::F32) { n as f32 as f64 } else { n as f64 }
                    } else {
                        let n = x as u64 & mask(*bits);
                        if matches!(kind, FloatKind::F32) { n as f32 as f64 } else { n as f64 }
                    };
                    wr!(*d, crate::vm::num::round(*kind, v).to_bits() as i64);
                }
            }
        }
    }

    /// The error is recorded as the first interpreter records one: the frames from where it happened out, with what they read.
    pub(super) fn bc_record(&self, error: &str, frames: &[Frame], regs: &[i64], bregs: &[Value]) {
        let mut acts: Vec<crate::vm::Activation> = Vec::new();
        let mut values: Vec<Value> = Vec::new();
        for f in frames {
            // SAFETY: a frame's `Bc` is alive while the frame is
            let bc = unsafe { &*f.bc };
            let at = values.len();
            for slot in 0..bc.narrow {
                values.push(bc.read(slot, regs[f.base..].as_ptr(), bregs.get(f.bbase..).unwrap_or(&[])));
            }
            // (the op that was running is the one before the one the frame goes on with)
            let (block, index) = bc.origin.get(f.pc.saturating_sub(1)).copied().unwrap_or((0, 0));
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

    /// A branch back to the loop header block `to` of `bc`'s running frame: counted; once the loop is hot, native code may continue the function from it (see
    /// [`Vm::osr_continue`], which this follows).
    pub(super) fn bc_osr(
        &self,
        hook: &dyn osr::OsrHook,
        bc: &Bc,
        back: &mut Option<Box<Vec<u32>>>,
        hot: &mut bool,
        words: &[i64],
        boxed: &[Value],
        to: usize,
    ) -> Option<Result<Value, String>> {
        let counts = back.get_or_insert_with(Default::default);
        if counts.len() < bc.blocks {
            counts.resize(bc.blocks, 0);
        }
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
