//! The program's memory, read without trusting its pointers: a bad address is an error, never a crash of the debugger.

/// Reads `len` bytes at `addr`. The kernel does the access (`write` to a pipe fails with `EFAULT` on an unmapped address), so no signal is raised.
pub fn read(addr: usize, len: usize) -> Result<Vec<u8>, String> {
    let mut out = Vec::with_capacity(len);
    let mut fds = [0i32; 2];
    // SAFETY: plain libc calls on a pipe made here and closed before returning
    unsafe {
        if libc::pipe(fds.as_mut_ptr()) != 0 {
            return Err("cannot read memory (no pipe)".into());
        }
        let result = (|| {
            let mut done = 0;
            while done < len {
                let chunk = (len - done).min(4096);
                let n = libc::write(fds[1], (addr + done) as *const libc::c_void, chunk);
                if n <= 0 {
                    return Err(format!("cannot access memory at {:#x}", addr + done));
                }
                let mut buf = vec![0u8; n as usize];
                let mut got = 0;
                while got < buf.len() {
                    let r = libc::read(
                        fds[0],
                        buf[got..].as_mut_ptr() as *mut libc::c_void,
                        buf.len() - got,
                    );
                    if r <= 0 {
                        return Err("cannot read memory".into());
                    }
                    got += r as usize;
                }
                out.extend_from_slice(&buf);
                done += n as usize;
            }
            Ok(())
        })();
        libc::close(fds[0]);
        libc::close(fds[1]);
        result?;
    }
    Ok(out)
}

/// Writes `bytes` at `addr` (the range must be readable; whether it is writable is the program's affair).
pub fn write(addr: usize, bytes: &[u8]) -> Result<(), String> {
    read(addr, bytes.len())?;
    // SAFETY: the range was just read, so it is mapped
    unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), addr as *mut u8, bytes.len()) };
    Ok(())
}

/// What the heap tab shows: a line of totals, and a row for each of the `rows` biggest live blocks with the address and size a click looks at.
pub fn heap_rows(
    vm: &dark_lang_dil::vm::Vm,
    rows: usize,
) -> (String, Vec<(String, (usize, usize))>) {
    let heap = vm.heap();
    let stats = heap.stats();
    let head = format!(
        "{} made, {} freed, {} live ({} bytes), peak {}{}",
        stats.allocations,
        stats.frees,
        stats.live_blocks,
        stats.live_bytes,
        stats.peak_bytes,
        if stats.allocations == 0 {
            "  (the program tells the runtime what it allocates: nothing yet)"
        } else {
            ""
        }
    );
    let blocks = heap
        .largest(rows)
        .into_iter()
        .map(|b| {
            (
                format!(
                    "{:#014x} {:>9} bytes  {}{}",
                    b.address,
                    b.size,
                    b.site,
                    b.thread.map(|t| format!("  [{t}]")).unwrap_or_default()
                ),
                (b.address, b.size),
            )
        })
        .collect();
    (head, blocks)
}

/// `address: 00 01 02 ...  |ascii|` lines of 16 bytes.
pub fn hexdump(addr: usize, bytes: &[u8]) -> Vec<String> {
    bytes
        .chunks(16)
        .enumerate()
        .map(|(i, row)| {
            let hex: Vec<String> = row.iter().map(|b| format!("{b:02x}")).collect();
            let ascii: String = row
                .iter()
                .map(|&b| {
                    if (0x20..0x7f).contains(&b) {
                        b as char
                    } else {
                        '.'
                    }
                })
                .collect();
            format!("{:#014x}: {:<47} |{ascii}|", addr + i * 16, hex.join(" "))
        })
        .collect()
}
