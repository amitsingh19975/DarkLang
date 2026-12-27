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
    vm.set_check_memory(true);
    vm.set_leak_report(false);
    vm.add_built(&lowered.built).map_err(|e| format!("loads: {e}"))?;
    vm.call(&lowered.roots[0].1, &[])
        .map_err(|e| format!("vm error: {e}"))
}

#[test]
fn slice_and_fixed_array_methods_work() {
    let src = r#"
algo :: use std.core.algo

main :: fn() -> i64 {
    arr := [5i32, 2i32, 9i32, 1i32, 7i32]
    assert(!arr.isEmpty())
    assert(arr.first() is .some(f1) && f1 == 5i32)
    assert(arr.last() is .some(l1) && l1 == 7i32)

    s := arr.asSlice()
    assert(s.get(2) is .some(g) && g == 9i32)
    assert(s.get(99) is .none)
    assert(algo.contains(s, 9i32))
    assert(!algo.contains(s, 42i32))
    assert(algo.find(s, 1i32) is .some(p) && p == 3)
    assert(s.splitFirst() is .some(sf) && sf.0 == 5i32 && sf.1.len() == 4)
    assert(s.splitLast() is .some(sl) && sl.0 == 7i32 && sl.1.len() == 4)

    pfx := [5i32, 2i32]
    sfx := [1i32, 7i32]
    assert(s.startsWith(pfx.asSlice()))
    assert(s.endsWith(sfx.asSlice()))
    assert(s.stripPrefix(pfx.asSlice()) is .some(sp) && sp.len() == 3)
    assert(s.stripSuffix(sfx.asSlice()) is .some(ss) && ss.len() == 3)

    assert(!algo.isSorted(s))
    algo.sort(&s)
    assert(algo.isSorted(s))
    assert(s[0] == 1i32 && s[4] == 9i32)
    assert(algo.binarySearch(s, 7i32) is .ok(bi) && bi == 3)
    assert(algo.binarySearch(s, 6i32) is .err(ins) && ins == 3)

    // Large slice (> 24 elements) exercises introsort (median-of-3 quicksort + insertion sort + heapsort).
    big := Vec(i32).new()
    i: i32 = 200
    while i > 0 {
        big.push((i * 17) % 37)
        i -= 1
    }
    big.sort()
    assert(algo.isSorted(big.asSlice()))

    // SIMD `Slice.eq` and `algo.find` on `Slice(u8)` fast paths.
    a1 := [1i32, 2i32, 3i32, 4i32]
    a2 := [1i32, 2i32, 3i32, 4i32]
    a3 := [1i32, 2i32, 9i32, 4i32]
    assert(a1.asSlice() == a2.asSlice())
    assert(!(a1.asSlice() == a3.asSlice()))
    assert(algo.find("hello world".asBytes(), b'w') is .some(wi) && wi == 6)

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
    assert(tail[0] == 7i32)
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

#[test]
fn binary_heap_deque_vec_and_set_advanced_ops() {
    let src = r#"
use std.collections.{ BinaryHeap, Deque, Set, Vec }
use std.core.ptr.{ Ptr }

DropNode :: struct {
    val: i64,
    hits: Ptr(i64),
}

extend DropNode {
    @drop
    drop :: fn(move self) {
        unsafe { self.hits.write(self.hits.read() + 1) }
    }
}

extend DropNode: PartialEq {
    eq :: fn(in self, other: in Self) -> bool = self.val == other.val
}

main :: fn() -> i64 {
    // 1. BinaryHeap(i64): push, peek, pop, replace, fromVec, intoSortedVec, clone.
    h := BinaryHeap(i64).new()
    assert(h.isEmpty() && h.peek() is .none && h.pop() is .none)
    h.push(30)
    h.push(10)
    h.push(50)
    h.push(20)
    h.push(40)
    assert(h.len() == 5)
    assert(h.peek() is .some(top) && top == 50)
    hCopy := h.clone()
    assert(h.replace(25) is .some(prev) && prev == 50)
    assert(h.peek() is .some(top2) && top2 == 40)
    assert(h.pop() is .some(p1) && p1 == 40)
    assert(h.pop() is .some(p2) && p2 == 30)
    assert(h.pop() is .some(p3) && p3 == 25)
    assert(h.pop() is .some(p4) && p4 == 20)
    assert(h.pop() is .some(p5) && p5 == 10)
    assert(h.pop() is .none)

    // intoSortedVec produces ascending order in-place.
    assert(hCopy.peek() is .some(hcTop) && hcTop == 50)
    sorted := hCopy.intoSortedVec()
    assert(sorted.len() == 5)
    assert(sorted[0] == 10)
    assert(sorted[1] == 20)
    assert(sorted[2] == 30)
    assert(sorted[3] == 40)
    assert(sorted[4] == 50)

    // fromVec (Floyd O(n) heapify) on 100 pseudorandom elements.
    raw := Vec(i64).withCapacity(100)
    seed: i64 = 12345
    i: usize = 0
    while i < 100 {
        seed = (seed *% 1103515245 +% 12345) & 0x7fff_ffff
        raw.push(seed % 1000)
        i += 1
    }
    bh := BinaryHeap(i64).fromVec(move raw)
    assert(bh.len() == 100)
    prevMax: i64 = 10000
    popped: usize = 0
    while bh.pop() is .some(v) {
        assert(v <= prevMax)
        prevMax = v
        popped += 1
    }
    assert(popped == 100)

    // 2. Deque: Shaped/for-in, swap, rotateLeft/Right, makeContiguous, shrinkToFit, ==, clone.
    dq := Deque(i32).new()
    dq.pushBack(10i32)
    dq.pushBack(20i32)
    dq.pushBack(30i32)
    dq.pushBack(40i32)
    // len == cap == 4: O(1) rotation!
    dq.rotateLeft(1)
    assert(dq[0] == 20i32 && dq[1] == 30i32 && dq[2] == 40i32 && dq[3] == 10i32)
    dq.rotateRight(2)
    assert(dq[0] == 40i32 && dq[1] == 10i32 && dq[2] == 20i32 && dq[3] == 30i32)
    dq.swap(0, 3)
    assert(dq[0] == 30i32 && dq[1] == 10i32 && dq[2] == 20i32 && dq[3] == 40i32)

    // Shaped + IndexedIterator: `for x in dq`
    dqSum: i32 = 0
    for x in dq {
        dqSum += x
    }
    assert(dqSum == 100i32)
    assert(dq[1] == 10i32)

    dqClone := dq.clone()
    assert(dq[1] == 10i32)
    assert(dq[0] == dqClone[0] && dq[1] == dqClone[1] && dq[2] == dqClone[2] && dq[3] == dqClone[3])
    assert(dq == dqClone)
    assert(dq.cap() == 4)
    contig := dq.makeContiguous()
    assert(dq[0] == 30i32)
    assert(dq[2] == 20i32)
    assert(dq[3] == 40i32)
    assert(dq[1] == 10i32)
    assert(contig.len() == 4)
    assert(contig[0] == 30i32)
    assert(contig[1] == 10i32)
    assert(contig[2] == 20i32)
    assert(contig[3] == 40i32)
    assert(dq[0] == dqClone[0] && dq[1] == dqClone[1] && dq[2] == dqClone[2] && dq[3] == dqClone[3])
    assert(dqClone == dq)

    dq.reserve(32)
    assert(dq.cap() >= 32)
    dq.shrinkToFit()
    assert(dq.cap() == 4 && dq == dqClone)

    // 3. Vec: extendFromSlice, retain, dedup (including DropNode destructor checks).
    v := Vec(i32).new()
    arr: [4]i32 = [1i32, 2i32, 3i32, 4i32]
    v.extendFromSlice(arr.asSlice())
    v.extendFromSlice(arr.asSlice())
    assert(v.len() == 8 && v[0] == 1i32 && v[4] == 1i32 && v[7] == 4i32)
    v.retain(fn(x: in i32) -> bool = x % 2 == 0)
    assert(v.len() == 4 && v[0] == 2i32 && v[1] == 4i32 && v[2] == 2i32 && v[3] == 4i32)
    v.sort()
    v.dedup()
    assert(v.len() == 2 && v[0] == 2i32 && v[1] == 4i32)

    // Drop checks for Vec.retain & Vec.dedup.
    drops: i64 = 0
    {
        dv := Vec(DropNode).new()
        dv.push(DropNode.{ val = 1, hits = Ptr.of(drops) })
        dv.push(DropNode.{ val = 1, hits = Ptr.of(drops) })
        dv.push(DropNode.{ val = 2, hits = Ptr.of(drops) })
        dv.push(DropNode.{ val = 3, hits = Ptr.of(drops) })
        dv.dedup()
        assert(dv.len() == 3 && drops == 1)
        dv.retain(fn(n: in DropNode) -> bool = n.val != 2)
        assert(dv.len() == 2 && drops == 2)
    }
    assert(drops == 4)

    // 4. Set: isSuperset, union, intersection, difference, symmetricDifference.
    a := Set(i32).new()
    a.insert(1i32)
    a.insert(2i32)
    a.insert(3i32)
    b := Set(i32).new()
    b.insert(2i32)
    b.insert(3i32)
    b.insert(4i32)

    u := a.union(b)
    assert(u.len() == 4 && u.contains(1i32) && u.contains(4i32) && u.isSuperset(a) && u.isSuperset(b))
    inter := a.intersection(b)
    assert(inter.len() == 2 && inter.contains(2i32) && inter.contains(3i32))
    diff := a.difference(b)
    assert(diff.len() == 1 && diff.contains(1i32))
    sym := a.symmetricDifference(b)
    assert(sym.len() == 2 && sym.contains(1i32) && sym.contains(4i32))

    return 1
}
"#;
    assert_eq!(run_main(src).unwrap(), Value::Int(1));
}

/// A value made inside a pattern test has no other owner: the name bound to it, or the test itself, frees it.
#[test]
fn values_made_for_a_pattern_are_freed() {
    let src = r#"
use std.string.{ String }

get :: fn(yes: bool) -> Option(String) {
    if yes { return .some(String.from("abc")) }
    return .none
}
sink :: fn(move s: String) {}
viaLetElse :: fn(yes: bool) -> usize {
    .some(v) := get(yes) else { return 0 }
    return v.len()
}

main :: fn() -> i64 {
    n := 0usize
    if get(true) is .some(v) { n += v.len() }
    if get(true) is .some(v) { sink(v) }
    if get(false) is .some(v) { n += v.len() }
    if get(true) is .some(_) { n += 1 }
    if get(true) !is .some(_) { n += 100 }
    i := 0
    while get(i < 3) is .some(v) {
        i += 1
        if i == 2 { continue }
        n += v.len()
    }
    n += viaLetElse(true) + viaLetElse(false)
    return n.to(i64)
}
"#;
    let consumer = StringConsumer::new();
    let mut fe = Frontend::new(consumer.clone());
    let std_pkg = fe.add_package("std");
    fe.set_workspace(Workspace::std(std_pkg));
    fe.add_dir(std_pkg, std::path::Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/src/stdlib/std")))
        .expect("std");
    let app = fe.add_package("app");
    let file = fe.add_file(app, "main.dk", src);
    let key = fe.key(UnitId::File(file), FileStage::Imported);
    assert!(matches!(fe.run(&[key]), Outcome::Done));
    let main = (0..fe.session.entities.len())
        .map(|i| EntityId::new(i as i32))
        .find(|&e| {
            let ent = fe.session.entities.get(e);
            ent.file == file && ent.name.map(|n| fe.session.stores.identifiers().get(n)) == Some("main")
        })
        .expect("main function");
    let lowered = lower(&mut fe, &[main]).unwrap_or_else(|e| panic!("lower: {e}\n{}", consumer.take()));
    let vm = Vm::new();
    vm.set_check_memory(true);
    vm.set_leak_report(false);
    vm.add_built(&lowered.built).expect("loads");
    let out = vm.call(&lowered.roots[0].1, &[]).expect("runs");
    assert_eq!(out.int(), Ok(13));
    let report = vm.leak_report();
    assert!(report.is_clean(), "{} leaks, {} bad frees", report.leaks.len(), report.bad.len());
}

#[test]
fn the_items_of_an_iterator_borrow_what_it_reads_and_not_the_iterator() {
    let src = r#"
main :: fn() -> i64 {
    text := "a bb c"
    words := Vec(str).new()
    for p in text.split(" ") { words.push(p) }
    words.push("d")
    it := text.split(" ")
    while it.next() is .some(p) { words.push(p) }
    for (_, p) in text.split(" ").enumerate() { words.push(p) }
    return words.len().to(i64) * 10i64 + words[1usize].len().to(i64)
}
"#;
    assert_eq!(run_main(src), Ok(Value::Int(102)));
}

#[test]
fn an_item_of_an_iterator_still_borrows_what_it_points_into() {
    let grown = r#"
main :: fn() -> i64 {
    owned := String.fromStr("a b c")
    words := Vec(str).new()
    for p in owned.view().split(" ") { words.push(p) }
    owned.push('x')
    return words[0usize].len().to(i64)
}
"#;
    let report = run_main(grown).expect_err("the string is borrowed by the words");
    assert!(report.contains("E324") || report.contains("E176"), "{report}");

    // the items of one that keeps what they point into are its own
    let own = r#"
Grows :: struct { s: String }
extend Grows {
    next :: fn(inout self) -> str {
        self.s.push('x')
        return self.s.view()
    }
}
main :: fn() -> i64 {
    it := Grows.{ s = String.fromStr("a") }
    a := it.next()
    b := it.next()
    return (a.len() + b.len()).to(i64)
}
"#;
    let report = run_main(own).expect_err("`a` points into `it`");
    assert!(report.contains("E324") || report.contains("E176"), "{report}");

    let inline = r#"
Fills :: struct { a: FixedArray(u8, 4) }
extend Fills {
    next :: fn(inout self) -> Slice(u8) {
        self.a[0usize] += 1u8
        return self.a.asSlice()
    }
}
main :: fn() -> i64 {
    bytes: FixedArray(u8, 4) = [1u8, 2u8, 3u8, 4u8]
    it := Fills.{ a = bytes }
    a := it.next()
    b := it.next()
    return (a[0usize] + b[0usize]).to(i64)
}
"#;
    let report = run_main(inline).expect_err("`a` points into `it`");
    assert!(report.contains("E324") || report.contains("E176"), "{report}");
}

#[test]
fn the_items_of_an_iterator_passed_in_borrow_what_it_reads() {
    let taken = r#"
Split :: use std.core.str.Split

take :: fn(it: inout Split, words: inout Vec(str)) {
    while it.next() is .some(p) { words.push(p) }
    for p in it { words.push(p) }
}
main :: fn() -> i64 {
    text := "a bb c"
    words := Vec(str).new()
    it := text.split(" ")
    take(&it, &words)
    return words.len().to(i64)
}
"#;
    assert_eq!(run_main(taken), Ok(Value::Int(3)));

    // the caller still learns what the words point into
    let grown = r#"
Split :: use std.core.str.Split

take :: fn(it: inout Split, words: inout Vec(str)) {
    while it.next() is .some(p) { words.push(p) }
}
main :: fn() -> i64 {
    owned := String.fromStr("a b c")
    words := Vec(str).new()
    it := owned.view().split(" ")
    take(&it, &words)
    owned.push('x')
    return words[0usize].len().to(i64)
}
"#;
    let report = run_main(grown).expect_err("the string is borrowed by the words");
    assert!(report.contains("E176"), "{report}");
}
