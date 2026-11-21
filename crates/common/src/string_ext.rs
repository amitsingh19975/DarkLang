/// Returns true if `ptr` points within the byte range of `str` (including one past the end).
#[inline]
pub fn string_contains_ptr(s: &str, ptr: *const u8) -> bool {
    let start = s.as_ptr() as usize;
    let end = start + s.len();
    let addr = ptr as usize;
    addr >= start && addr <= end
}
