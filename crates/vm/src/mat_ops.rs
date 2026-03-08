use dark_lang_features::simd::native;
use half::{bf16, f16};

use crate::{
    ops::{MatOp, MatSign},
    types::TypeDescriptor,
    value::MatrixValue,
};

// =============================================================================
// MARK: Float accumulator loops
// =============================================================================

// acc and src are the same concrete float type ($acc == $src cast to $acc).
macro_rules! outer_product_loop_f {
    ($acc:ty, $src:ty, $mat:expr, $cv:expr, $rv:expr,
     $rows:expr, $cols:expr, $subtract:expr) => {{
        let tile = $mat.ptr as *mut $acc;
        let cv = $cv as *const $src;
        let rv = $rv as *const $src;
        for row in 0..$rows {
            // Hoist column-vector lane outside the inner loop.
            let a: $acc = unsafe { cv.add(row).read_unaligned() } as $acc;
            for col in 0..$cols {
                let b: $acc = unsafe { rv.add(col).read_unaligned() } as $acc;
                let dst = unsafe { tile.add(row * $cols + col) };
                unsafe {
                    if $subtract {
                        *dst -= a * b;
                    } else {
                        *dst += a * b;
                    }
                }
            }
        }
    }};
}

// f16 source -> $acc accumulator. Multiply in f32, store as $acc.
macro_rules! outer_product_loop_f16_src {
    ($acc:ty, $mat:expr, $cv:expr, $rv:expr,
     $rows:expr, $cols:expr, $subtract:expr) => {{
        let tile = $mat.ptr as *mut $acc;
        let cv = $cv as *const f16;
        let rv = $rv as *const f16;
        for row in 0..$rows {
            let a = unsafe { cv.add(row).read_unaligned() }.to_f32();
            for col in 0..$cols {
                let b = unsafe { rv.add(col).read_unaligned() }.to_f32();
                let dst = unsafe { tile.add(row * $cols + col) };
                let p = (a * b) as $acc;
                unsafe {
                    if $subtract {
                        *dst -= p;
                    } else {
                        *dst += p;
                    }
                }
            }
        }
    }};
}

// f16 accumulator, f16 source. Multiply in f32, round back to f16 at store.
macro_rules! outer_product_loop_f16_acc {
    ($mat:expr, $cv:expr, $rv:expr, $rows:expr, $cols:expr, $subtract:expr) => {{
        let tile = $mat.ptr as *mut f16;
        let cv = $cv as *const f16;
        let rv = $rv as *const f16;
        for row in 0..$rows {
            let a = unsafe { cv.add(row).read_unaligned() }.to_f32();
            for col in 0..$cols {
                let b = unsafe { rv.add(col).read_unaligned() }.to_f32();
                let dst = unsafe { tile.add(row * $cols + col) };
                let acc = unsafe { (*dst).to_f32() };
                let res = if $subtract { acc - a * b } else { acc + a * b };
                unsafe {
                    *dst = f16::from_f32(res);
                }
            }
        }
    }};
}

// bf16 source -> f32 accumulator (BFMOPA).
// bf16 is stored as u16; widen via bit-shift into f32 mantissa.
macro_rules! outer_product_loop_bf16_src {
    ($mat:expr, $cv:expr, $rv:expr, $rows:expr, $cols:expr, $subtract:expr) => {{
        let tile = $mat.ptr as *mut f32;
        let cv = $cv as *const bf16;
        let rv = $rv as *const bf16;
        for row in 0..$rows {
            let a = unsafe { cv.add(row).read_unaligned() }.to_f32();
            for col in 0..$cols {
                let b = unsafe { rv.add(col).read_unaligned() }.to_f32();
                let dst = unsafe { tile.add(row * $cols + col) };
                unsafe {
                    if $subtract {
                        *dst -= a * b;
                    } else {
                        *dst += a * b;
                    }
                }
            }
        }
    }};
}

// bf16 accumulator, bf16 source. Multiply in f32, round back to bf16 at store.
macro_rules! outer_product_loop_bf16_acc {
    ($mat:expr, $cv:expr, $rv:expr, $rows:expr, $cols:expr, $subtract:expr) => {{
        let tile = $mat.ptr as *mut bf16;
        let cv = $cv as *const bf16;
        let rv = $rv as *const bf16;
        for row in 0..$rows {
            let a = unsafe { cv.add(row).read_unaligned() }.to_f32();
            for col in 0..$cols {
                let b = unsafe { rv.add(col).read_unaligned() }.to_f32();
                let dst = unsafe { tile.add(row * $cols + col) };
                let acc = unsafe { (*dst).to_f32() };
                let res = if $subtract { acc - a * b } else { acc + a * b };
                unsafe {
                    *dst = bf16::from_f32(res);
                }
            }
        }
    }};
}

// =============================================================================
// MARK: Integer accumulator loops
// =============================================================================

macro_rules! outer_product_loop_signed {
    ($acc:ty, $src:ty, $mat:expr, $cv:expr, $rv:expr,
     $rows:expr, $cols:expr, $subtract:expr) => {{
        let tile = $mat.ptr as *mut $acc;
        let cv = $cv as *const $src;
        let rv = $rv as *const $src;
        for row in 0..$rows {
            let a = unsafe { cv.add(row).read_unaligned() } as $acc;
            for col in 0..$cols {
                let b = unsafe { rv.add(col).read_unaligned() } as $acc;
                let dst = unsafe { tile.add(row * $cols + col) };
                unsafe {
                    if $subtract {
                        *dst = (*dst).wrapping_sub(a.wrapping_mul(b));
                    } else {
                        *dst = (*dst).wrapping_add(a.wrapping_mul(b));
                    }
                }
            }
        }
    }};
}

macro_rules! outer_product_loop_unsigned {
    ($acc:ty, $src:ty, $mat:expr, $cv:expr, $rv:expr,
     $rows:expr, $cols:expr, $subtract:expr) => {{
        let tile = $mat.ptr as *mut $acc;
        let cv = $cv as *const $src;
        let rv = $rv as *const $src;
        for row in 0..$rows {
            let a = unsafe { cv.add(row).read_unaligned() } as $acc;
            for col in 0..$cols {
                let b = unsafe { rv.add(col).read_unaligned() } as $acc;
                let dst = unsafe { tile.add(row * $cols + col) };
                unsafe {
                    if $subtract {
                        *dst = (*dst).wrapping_sub(a.wrapping_mul(b));
                    } else {
                        *dst = (*dst).wrapping_add(a.wrapping_mul(b));
                    }
                }
            }
        }
    }};
}

// =============================================================================
// MARK: outer_product
// =============================================================================

/// Interpreter implementation of OuterProductAcc.
///
/// tile[row][col] += col_vec[row] * row_vec[col]   (or -= for Subtract)
///
/// col_vec: rows  lanes of src_ty  (one per tile row)
/// row_vec: cols  lanes of src_ty  (one per tile column)
///
/// Dispatches to a fully-typed inner loop — no branches inside the multiply.
/// Clamps to native::ALIGN lanes in interpreter mode; JIT handles full SVL width.
pub(super) fn outer_product(
    acc_ty: TypeDescriptor,
    src_ty: TypeDescriptor,
    tile: &MatrixValue,
    col_vec: *const u8,
    row_vec: *const u8,
    op: MatOp,
    signed: MatSign,
) -> Result<(), &'static str> {
    let rows = tile.rows as usize;
    let cols = tile.cols as usize;
    let subtract = op == MatOp::Subtract;

    // Interpreter Value is native::ALIGN bytes wide; clamp lane counts.
    let src_esize = src_ty.size_bytes() as usize;
    let max_rows = (native::ALIGN / src_esize).min(rows);
    let max_cols = (native::ALIGN / src_esize).min(cols);

    match (
        acc_ty.bit_width,
        acc_ty.is_float(),
        acc_ty.is_bfloat(),
        src_ty.bit_width,
        src_ty.is_float(),
        src_ty.is_bfloat(),
        signed,
    ) {
        // f16 <- f16 * f16
        (16, true, false, 16, true, false, _) => {
            outer_product_loop_f16_acc!(tile, col_vec, row_vec, max_rows, max_cols, subtract);
        }
        // bf16 <- bf16 * bf16
        (16, _, true, 16, _, true, _) => {
            outer_product_loop_bf16_acc!(tile, col_vec, row_vec, max_rows, max_cols, subtract);
        }
        // f32 <- f32 * f32
        (32, true, false, 32, true, false, _) => {
            outer_product_loop_f!(
                f32, f32, tile, col_vec, row_vec, max_rows, max_cols, subtract
            );
        }
        // f32 <- f16 * f16  (FMOPA with f16 source)
        (32, true, false, 16, true, false, _) => {
            outer_product_loop_f16_src!(f32, tile, col_vec, row_vec, max_rows, max_cols, subtract);
        }
        // f32 <- bf16 * bf16  (BFMOPA)
        (32, true, false, 16, _, true, _) => {
            outer_product_loop_bf16_src!(tile, col_vec, row_vec, max_rows, max_cols, subtract);
        }
        // f64 <- f64 * f64
        (64, true, false, 64, true, false, _) => {
            outer_product_loop_f!(
                f64, f64, tile, col_vec, row_vec, max_rows, max_cols, subtract
            );
        }
        // f64 <- f32 * f32  (widening accumulation)
        (64, true, false, 32, true, false, _) => {
            outer_product_loop_f!(
                f64, f32, tile, col_vec, row_vec, max_rows, max_cols, subtract
            );
        }
        // f64 <- f16 * f16
        (64, true, false, 16, true, false, _) => {
            outer_product_loop_f16_src!(f64, tile, col_vec, row_vec, max_rows, max_cols, subtract);
        }

        // i32 <- i8 * i8  (SMOPA)
        (32, false, false, 8, false, false, MatSign::Signed) => {
            outer_product_loop_signed!(
                i32, i8, tile, col_vec, row_vec, max_rows, max_cols, subtract
            );
        }
        // u32 <- u8 * u8  (UMOPA)
        (32, false, false, 8, false, false, MatSign::Unsigned) => {
            outer_product_loop_unsigned!(
                u32, u8, tile, col_vec, row_vec, max_rows, max_cols, subtract
            );
        }
        // i32 <- i16 * i16  (SMOPA)
        (32, false, false, 16, false, false, MatSign::Signed) => {
            outer_product_loop_signed!(
                i32, i16, tile, col_vec, row_vec, max_rows, max_cols, subtract
            );
        }
        // u32 <- u16 * u16  (UMOPA)
        (32, false, false, 16, false, false, MatSign::Unsigned) => {
            outer_product_loop_unsigned!(
                u32, u16, tile, col_vec, row_vec, max_rows, max_cols, subtract
            );
        }
        // i64 <- i16 * i16  (SMOPA i16i64)
        (64, false, false, 16, false, false, MatSign::Signed) => {
            outer_product_loop_signed!(
                i64, i16, tile, col_vec, row_vec, max_rows, max_cols, subtract
            );
        }
        // u64 <- u16 * u16
        (64, false, false, 16, false, false, MatSign::Unsigned) => {
            outer_product_loop_unsigned!(
                u64, u16, tile, col_vec, row_vec, max_rows, max_cols, subtract
            );
        }
        // i64 <- i32 * i32
        (64, false, false, 32, false, false, MatSign::Signed) => {
            outer_product_loop_signed!(
                i64, i32, tile, col_vec, row_vec, max_rows, max_cols, subtract
            );
        }
        // u64 <- u32 * u32
        (64, false, false, 32, false, false, MatSign::Unsigned) => {
            outer_product_loop_unsigned!(
                u64, u32, tile, col_vec, row_vec, max_rows, max_cols, subtract
            );
        }

        _ => return Err("OuterProductAcc: unsupported (acc_ty, src_ty) pair"),
    }

    Ok(())
}

// =============================================================================
// MARK: mat_mul_acc
// =============================================================================

/// Interpreter implementation of MatMulAcc.
///
/// dst_tile (M x N) += a_tile (M x K) * b_tile (K x N)
///
/// Lowers to a K-loop of outer products:
///   for k in 0..K:
///     col_vec = column k of a_tile  -> M lanes  (gathered, strided)
///     row_vec = row    k of b_tile  -> N lanes  (contiguous)
///     dst_tile += outer_product(col_vec, row_vec)
///
/// Clamped to native::ALIGN lanes per vector in interpreter mode.
/// JIT fuses the K-loop into a single ZA outer-product when dims match a tile.
pub(super) fn mat_mul_acc(
    acc_ty: TypeDescriptor,
    src_ty: TypeDescriptor,
    dst_tile: &MatrixValue, // M x N  accumulator
    a_tile: &MatrixValue,   // M x K  left operand
    b_tile: &MatrixValue,   // K x N  right operand
    op: MatOp,
    signed: MatSign,
) -> Result<(), &'static str> {
    let m = dst_tile.rows as usize;
    let n = dst_tile.cols as usize;
    let k = a_tile.cols as usize; // == b_tile.rows

    // Shape sanity — caught at the call site with TrapCode::MatMulShapeMismatch,
    // but guard here too so outer_product never sees garbage dimensions.
    if a_tile.rows as usize != m || b_tile.rows as usize != k || b_tile.cols as usize != n {
        return Err("MatMulAcc: tile shape mismatch (a: MxK, b: KxN, dst: MxN required)");
    }

    let src_esize = src_ty.size_bytes() as usize;

    // Interpreter clamp: we can hold at most native::ALIGN / src_esize lanes
    // in a single Value.  The outer_product function applies the same clamp
    // internally, so we just need to clamp K here.
    let max_k = (native::ALIGN / src_esize).min(k);

    // Stack scratch buffer for the gathered column of a_tile.
    // native::ALIGN bytes is the widest a Value can be in interpreter mode.
    let mut col_buf = [0u8; native::ALIGN];

    for ki in 0..max_k {
        // ------------------------------------------------------------------ //
        // Gather column ki of a_tile into col_buf.                            //
        // a_tile layout: row-major, element [row][ki] at                      //
        //   a_tile.ptr + (row * a_tile.cols + ki) * src_esize                 //
        // ------------------------------------------------------------------ //
        let max_m = (native::ALIGN / src_esize).min(m);
        for row in 0..max_m {
            let src_off = (row * a_tile.cols as usize + ki) * src_esize;
            let dst_off = row * src_esize;
            unsafe {
                std::ptr::copy_nonoverlapping(
                    a_tile.ptr.add(src_off),
                    col_buf.as_mut_ptr().add(dst_off),
                    src_esize,
                );
            }
        }

        // ------------------------------------------------------------------ //
        // Row ki of b_tile is already contiguous.                             //
        // b_tile layout: row-major, row ki starts at                          //
        //   b_tile.ptr + ki * b_tile.cols * src_esize                         //
        // ------------------------------------------------------------------ //
        let row_ptr = unsafe { b_tile.ptr.add(ki * b_tile.cols as usize * src_esize) as *const u8 };

        outer_product(
            acc_ty,
            src_ty,
            dst_tile,
            col_buf.as_ptr(),
            row_ptr,
            op,
            signed,
        )?;
    }

    Ok(())
}
