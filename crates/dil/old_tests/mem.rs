//! Round-trip coverage for the unified `mem` dialect — raw pointers (`!ptr<!T>`)
//! and shaped buffers (`!memref<!T, …>`) in one namespace.

use dark_lang_dil::testing::round_trip;

#[test]
fn alloc() {
    round_trip("%p = mem.alloc : !ptr<!f32>");
    round_trip("%p = mem.alloc #{ size = 64, align = 16 } : !ptr<!f32>");
    round_trip("%s = mem.alloca : !ptr<!i32>");
    round_trip("%g = mem.alloc.gc : !ptr<!i8>");
    round_trip("%m = mem.alloc %d : !memref<!f32, 4, ?>"); // %d supplies the ? extent
}

#[test]
fn free() {
    round_trip("mem.dealloc %p");
    round_trip("mem.free %p");
}

#[test]
fn load_store_bracket() {
    // Raw ptr: no brackets. Shaped: bracketed indices.
    round_trip("%v = mem.load %p : !f32");
    round_trip("%e = mem.load %m[%i, %j] : !f32");
    round_trip("%e = mem.load %m[0, %j] : !f32"); // static + dynamic index
    round_trip("mem.store %p, %v");
    round_trip("mem.store %m[%i, %j], %v");
    round_trip("%v = mem.atomic.load %p : !i32");
    round_trip("mem.atomic.store %v, %p");
}

#[test]
fn atomics() {
    round_trip("%o = mem.atomic.rmw %p, %v : !i32 -> !i32");
    round_trip("%o = mem.atomic.cas %p, %expected, %desired : !i32 -> (!i32, !bool)");
}

#[test]
fn copy_move() {
    round_trip("mem.copy %dst, %src, %n");
    round_trip("mem.move %dst, %src, %n");
}

#[test]
fn gep_bracket() {
    round_trip("%q = mem.gep %base[%i] : (!ptr<!f32>, !i64) -> !ptr<!f32>");
    round_trip("%q = mem.gep %base[%i, 0, %k] : (!ptr<!f32>, !i64) -> !ptr<!f32>");
}

#[test]
fn realloc() {
    round_trip("%r = mem.realloc %p, %size : (!ptr<!i8>, !i64) -> !ptr<!i8>");
    round_trip("%r = mem.realloc.safe %p, %size : (!ptr<!i8>, !i64) -> (!ptr<!i8>, !bool)");
}

#[test]
fn cast() {
    round_trip("%c = mem.cast %m : !memref<!f32, 4, ?> to !memref<!f32, ?, ?>");
    round_trip("%c = mem.cast %p : !ptr<!i8> to !ptr<!f32>");
}

#[test]
fn fence_prefetch() {
    round_trip("mem.fence");
    round_trip("mem.fence #{ ordering = \"seq_cst\" }");
    round_trip("mem.prefetch %p");
}

#[test]
fn metadata() {
    round_trip("%d = mem.dim %m, 0 : !index");
    round_trip("%r = mem.rank %m : !index");
}

// ── shape manipulation: structured metadata rides in the attribute dict ──────

#[test]
fn shape_ops() {
    round_trip(
        "%s = mem.subview %m, %o, %sz #{ strides = [1, 1] } : !memref<!f32, ?, ?> -> !memref<!f32, ?, ?>",
    );
    round_trip(
        "%c = mem.collapse_shape %m #{ reassoc = [[0, 1], [2]] } : !memref<!f32, 2, 3, 4> -> !memref<!f32, 6, 4>",
    );
    round_trip(
        "%e = mem.expand_shape %m #{ reassoc = [[0, 1], [2]] } : !memref<!f32, 6, 4> -> !memref<!f32, 2, 3, 4>",
    );
    round_trip(
        "%t = mem.transpose %m #{ perm = [1, 0] } : !memref<!f32, 2, 3> -> !memref<!f32, 3, 2>",
    );
    round_trip("%v = mem.view %buf, %off #{ } : !memref<!i8, ?> -> !memref<!f32, 4, 4>");
    round_trip("%r = mem.reshape %m, %shape : !memref<!f32, ?> -> !memref<!f32, ?, ?>");
    round_trip("mem.assume_alignment %m #{ align = 32 }");
}

#[test]
fn globals() {
    round_trip("mem.global @g #{ init = 0 } : !i32");
    round_trip("%g = mem.get_global @g : !ptr<!i32>");
}

#[test]
fn dma() {
    round_trip("mem.dma.start %src, %dst, %tag, %n");
    round_trip("mem.dma.wait %tag, %n");
}
