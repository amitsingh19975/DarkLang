//! Runtime tests for `Slice`, `FixedArray`, `Vec`, `Dict`, `Set`, and `Deque`.

use dark_lang_diagnostics::consumer::StringConsumer;
use dark_lang_dil::vm::{Value, Vm};
use dark_lang_frontend::ids::EntityId;
use dark_lang_frontend::lower::lower;
use dark_lang_frontend::sched::Outcome;
use dark_lang_frontend::session::Frontend;
use dark_lang_frontend::units::entity::EntityKind;
use dark_lang_frontend::units::{FileStage, UnitId};
use dark_lang_frontend::workspace::Workspace;

fn run_main(src: &str) -> Result<Value, String> {
    let consumer = StringConsumer::new();
    let mut fe = Frontend::new(consumer.clone());
    fe.session.build.info_level = dark_lang_frontend::workspace::InfoLevel::Full;
    let std_pkg = fe.add_package("std");
    fe.set_workspace(Workspace::std(std_pkg));
    fe.add_dir(
        std_pkg,
        std::path::Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/src/stdlib/std")),
    )
    .expect("std");
    let app = fe.add_package("app");
    let file = fe.add_file(app, "main.dk", src);
    let key = fe.key(UnitId::File(file), FileStage::Imported);
    assert!(matches!(fe.run(&[key]), Outcome::Done));
    let main = (0..fe.session.entities.len())
        .map(|i| EntityId::new(i as i32))
        .find(|&e| {
            let ent = fe.session.entities.get(e);
            ent.file == file
                && matches!(ent.kind, EntityKind::Function(_))
                && ent.name.map(|n| fe.session.stores.identifiers().get(n)) == Some("main")
        })
        .expect("main function");
    let lowered = lower(&mut fe, &[main]);
    let diags = consumer.take();
    let lowered = match lowered {
        Ok(p) => p,
        Err(e) => return Err(format!("lower error: {e}\n{diags}")),
    };
    if !diags.is_empty() {
        return Err(format!("diagnostics:\n{diags}"));
    }
    let vm = Vm::new();
    vm.set_leak_report(false);
    vm.add_built(&lowered.built).map_err(|e| format!("loads: {e}"))?;
    vm.call(&lowered.roots[0].1, &[])
        .map_err(|e| format!("vm error: {e}"))
}

#[test]
fn slice_and_fixed_array_methods_work() {
    let src = r#"
main :: fn() -> i64 {
    arr := [5i32, 2i32, 9i32, 1i32, 7i32]
    assert(!arr.isEmpty())
    assert(arr.first() is .some(f1) && f1 == 5i32)
    assert(arr.last() is .some(l1) && l1 == 7i32)

    s := arr.asSlice()
    assert(s.get(2) is .some(g) && g == 9i32)
    assert(s.get(99) is .none)
    assert(s.contains(9i32))
    assert(!s.contains(42i32))
    assert(s.position(1i32) is .some(p) && p == 3)
    assert(s.splitFirst() is .some(sf) && sf.0 == 5i32 && sf.1.len() == 4)
    assert(s.splitLast() is .some(sl) && sl.0 == 7i32 && sl.1.len() == 4)

    pfx := [5i32, 2i32]
    sfx := [1i32, 7i32]
    assert(s.startsWith(pfx.asSlice()))
    assert(s.endsWith(sfx.asSlice()))
    assert(s.stripPrefix(pfx.asSlice()) is .some(sp) && sp.len() == 3)
    assert(s.stripSuffix(sfx.asSlice()) is .some(ss) && ss.len() == 3)

    assert(!s.isSorted())
    s.sort()
    assert(s.isSorted())
    assert(s[0] == 1i32 && s[4] == 9i32)
    assert(s.binarySearch(7i32) is .ok(bi) && bi == 3)
    assert(s.binarySearch(6i32) is .err(ins) && ins == 3)

    // Large slice (> 24 elements) exercises introsort (median-of-3 quicksort + insertion sort + heapsort).
    big := Vec(i32).new()
    i: i32 = 200
    while i > 0 {
        big.push((i * 17) % 37)
        i -= 1
    }
    big.sort()
    assert(big.asSlice().isSorted())

    // SIMD `Slice.eq` and `Slice(u8).position` fast paths.
    a1 := [1i32, 2i32, 3i32, 4i32]
    a2 := [1i32, 2i32, 3i32, 4i32]
    a3 := [1i32, 2i32, 9i32, 4i32]
    assert(a1.asSlice() == a2.asSlice())
    assert(!(a1.asSlice() == a3.asSlice()))
    assert("hello world".asBytes().position(b'w') is .some(wi) && wi == 6)

    arr.fill(11i32)
    assert(arr[0] == 11i32 && arr[4] == 11i32)
    return 1
}
"#;
    assert_eq!(run_main(src).unwrap(), Value::Int(1));
}

#[test]
fn vec_enriched_methods_and_clear_drops() {
    let src = r#"
DropCounter :: struct {
    hits: Ptr(i64),
}

extend DropCounter {
    @drop
    drop :: fn(move self) {
        unsafe {
            cur := self.hits.read()
            self.hits.write(cur + 1)
        }
    }
}

main :: fn() -> i64 {
    v := Vec(i32).new()
    v.push(10i32)
    v.push(30i32)
    v.insert(1, 20i32)
    assert(v.len() == 3 && v[0] == 10i32 && v[1] == 20i32 && v[2] == 30i32)
    assert(v.get(1) is .some(g) && g == 20i32)
    assert(v.remove(1) == 20i32)
    assert(v.len() == 2 && v[1] == 30i32)
    v.push(40i32)
    assert(v.swapRemove(0) == 10i32)
    assert(v.len() == 2 && v[0] == 40i32 && v[1] == 30i32)

    v.sort()
    assert(v[0] == 30i32 && v[1] == 40i32)
    v.reverse()
    assert(v[0] == 40i32 && v[1] == 30i32)
    assert(v.contains(30i32))

    v.resize(5, 7i32)
    assert(v.len() == 5 && v[4] == 7i32)
    tail := v.splitOff(3)
    assert(v.len() == 3 && tail.len() == 2)
    v.append(&tail)
    assert(v.len() == 5 && tail.isEmpty())
    v.shrinkToFit()
    assert(v.cap() == 5)

    // Verify `clear()` and `truncate()` run destructors for `@drop` elements!
    drops: i64 = 0
    {
        dv := Vec(DropCounter).new()
        dv.push(DropCounter.{ hits = Ptr.of(drops) })
        dv.push(DropCounter.{ hits = Ptr.of(drops) })
        dv.push(DropCounter.{ hits = Ptr.of(drops) })
        dv.truncate(1)
        assert(drops == 2)
        dv.clear()
        assert(drops == 3)
    }
    assert(drops == 3)
    return 1
}
"#;
    assert_eq!(run_main(src).unwrap(), Value::Int(1));
}

#[test]
fn dict_iterators_set_and_deque_work() {
    let src = r#"
use std.collections.{ Set, Deque }

DropItem :: struct {
    hits: Ptr(i64),
}

extend DropItem {
    @drop
    drop :: fn(move self) {
        unsafe {
            self.hits.write(self.hits.read() + 1)
        }
    }
}

main :: fn() -> i64 {
    // 1. Dict iterators, getOrInsert, removeEntry, equality, and clear() drops.
    d := Dict(i32, i32).new()
    d.insert(1i32, 10i32)
    d.insert(2i32, 20i32)
    assert(d.getOrInsert(2i32, 99i32) == 20i32)
    assert(d.getOrInsert(3i32, 30i32) == 30i32)

    keySum: i32 = 0
    ki := d.keys()
    while ki.next() is .some(k) {
        keySum += k
    }
    assert(keySum == 6i32)

    valSum: i32 = 0
    vi := d.values()
    while vi.next() is .some(v) {
        valSum += v
    }
    assert(valSum == 60i32)

    pairSum: i32 = 0
    it := d.iter()
    while it.next() is .some(kv) {
        pairSum += kv.0 + kv.1
    }
    assert(pairSum == 66i32)

    assert(d.removeEntry(2i32) is .some(rem) && rem.0 == 2i32 && rem.1 == 20i32)
    assert(d.len() == 2)

    dDrops: i64 = 0
    {
        dd := Dict(i32, DropItem).new()
        dd.insert(1i32, DropItem.{ hits = Ptr.of(dDrops) })
        dd.insert(2i32, DropItem.{ hits = Ptr.of(dDrops) })
        dd.clear()
        assert(dDrops == 2)
    }
    assert(dDrops == 2)

    // 2. Set(T).
    s1 := Set(i32).new()
    assert(s1.insert(10i32))
    assert(!s1.insert(10i32))
    assert(s1.insert(20i32))
    assert(s1.contains(10i32) && s1.len() == 2)

    s2 := Set(i32).new()
    s2.insert(10i32)
    s2.insert(20i32)
    s2.insert(30i32)
    assert(s1.isSubset(s2))
    assert(!s2.isSubset(s1))

    s3 := Set(i32).new()
    s3.insert(99i32)
    assert(s1.isDisjoint(s3))
    assert(!s1.isDisjoint(s2))
    assert(s1.remove(10i32))
    assert(!s1.remove(10i32))
    assert(s1.len() == 1)

    // 3. Deque(T): pushFront/pushBack/popFront/popBack + wrap-around growth + clear() drops.
    dq := Deque(i32).new()
    dq.pushBack(2i32)
    dq.pushFront(1i32)
    dq.pushBack(3i32)
    dq.pushFront(0i32)
    // Trigger wrap-around growth beyond initial cap 4.
    dq.pushBack(4i32)
    dq.pushFront(-1i32)
    assert(dq.len() == 6)
    assert(dq.front() is .some(df) && df == -1i32)
    assert(dq.back() is .some(db) && db == 4i32)
    assert(dq[0] == -1i32 && dq[1] == 0i32 && dq[5] == 4i32)
    assert(dq.popFront() is .some(pf) && pf == -1i32)
    assert(dq.popBack() is .some(pb) && pb == 4i32)
    assert(dq.len() == 4)
    assert(dq.contains(2i32))
    assert(!dq.contains(99i32))
    segs := dq.asSlices()
    assert(segs.0.len() + segs.1.len() == 4)

    // Sparse Dict SWAR 8-slot iterator verification (50 inserts, 25 deletes).
    sparse := Dict(i32, i32).new()
    si: i32 = 0
    while si < 50 {
        sparse.insert(si, si * 10)
        si += 1
    }
    si = 0
    while si < 50 {
        sparse.remove(si)
        si += 2
    }
    assert(sparse.len() == 25)
    sparseCount: usize = 0
    sparseSum: i32 = 0
    sit := sparse.iter()
    while sit.next() is .some(e) {
        assert(e.1 == e.0 * 10)
        sparseSum += e.0
        sparseCount += 1
    }
    assert(sparseCount == 25)
    // Sum of odd numbers 1 + 3 + ... + 49 = 25^2 = 625.
    assert(sparseSum == 625i32)

    dqDrops: i64 = 0
    {
        dqd := Deque(DropItem).new()
        dqd.pushFront(DropItem.{ hits = Ptr.of(dqDrops) })
        dqd.pushBack(DropItem.{ hits = Ptr.of(dqDrops) })
        dqd.clear()
        assert(dqDrops == 2)
    }
    assert(dqDrops == 2)
    return 1
}
"#;
    assert_eq!(run_main(src).unwrap(), Value::Int(1));
}
