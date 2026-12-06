//! The data caches of a target and the memory behind them, which is what a loop transformation sizes its tiles to.
//!
//! The host is asked (`sysctl` on macOS, `/sys/devices/system/cpu` on Linux, `GetLogicalProcessorInformation` on Windows); any other target, or a host the system will not
//! tell, gets generic levels. A level is a *data* cache (instruction caches are not tiled for).
//! The last level is always main memory: where a working set that fits no cache goes. Storage is not a level (see
//! [`Memory`]).

/// One level of the data cache.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CacheLevel {
    /// 1 is the closest to the core.
    pub level: u8,
    /// Bytes. For a level that cores share, the whole of it (see `shared`).
    pub size: usize,
    /// Bytes in a line.
    pub line: usize,
    /// Whether more than one core uses it (one thread should expect a share of `size`, not all of it).
    pub shared: bool,
}

/// What lies past the last cache: the main memory, as far as it is known.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Memory {
    /// Bytes of main memory, when the system says (the host only).
    pub bytes: Option<u64>,
}

/// Per-target data cache hierarchy table for cross-compilation when host probing is unavailable.
/// Tuned for Apple Silicon AArch64 (128 KiB L1d / 4 MiB L2), modern AVX-512 x86-64 (48 KiB L1d /
/// 1 MiB L2), generic AArch64 (64 KiB L1d / 512 KiB L2), and generic 64-byte cores (32 KiB L1d).
pub fn for_target(
    arch: crate::cpu::CpuArch,
    os: crate::os::OperatingSystem,
    vec_ext: crate::simd::VecExt,
    line: usize,
) -> Vec<CacheLevel> {
    use crate::cpu::CpuArch;
    use crate::os::OperatingSystem;
    use crate::simd::VecExt;

    let apple = matches!(
        os,
        OperatingSystem::MacOS
            | OperatingSystem::Darwin
            | OperatingSystem::IOS
            | OperatingSystem::TvOS
            | OperatingSystem::WatchOS
            | OperatingSystem::VisionOS
    );
    if apple && matches!(arch, CpuArch::AArch64) {
        return vec![
            CacheLevel { level: 1, size: 128 * 1024, line, shared: false },
            CacheLevel { level: 2, size: 4 * 1024 * 1024, line, shared: true },
        ];
    }
    if matches!(arch, CpuArch::AArch64 | CpuArch::AArch64Be) {
        return vec![
            CacheLevel { level: 1, size: 64 * 1024, line, shared: false },
            CacheLevel { level: 2, size: 512 * 1024, line, shared: false },
            CacheLevel { level: 3, size: 8 * 1024 * 1024, line, shared: true },
        ];
    }
    if matches!(arch, CpuArch::X86_64) && matches!(vec_ext, VecExt::Avx512F | VecExt::Avx512Bw) {
        return vec![
            CacheLevel { level: 1, size: 48 * 1024, line, shared: false },
            CacheLevel { level: 2, size: 1024 * 1024, line, shared: false },
            CacheLevel { level: 3, size: 16 * 1024 * 1024, line, shared: true },
        ];
    }
    generic(line)
}

/// The caches assumed for a target that is not the machine running the compiler: nothing can be asked of it, so every one gets
/// the same generic levels (a 32 KiB first level, a 512 KiB second, an 8 MiB shared third), with the line of its architecture.
/// Tuning for each target (Apple's larger first level, a server core's bigger third) is for later; until then a tile is sized
/// for a middling core.
pub fn generic(line: usize) -> Vec<CacheLevel> {
    vec![
        CacheLevel {
            level: 1,
            size: 32 * 1024,
            line,
            shared: false,
        },
        CacheLevel {
            level: 2,
            size: 512 * 1024,
            line,
            shared: false,
        },
        CacheLevel {
            level: 3,
            size: 8 * 1024 * 1024,
            line,
            shared: true,
        },
    ]
}

/// What the host's own system says, when it says.
pub fn host() -> Option<(Vec<CacheLevel>, Memory)> {
    #[cfg(target_os = "macos")]
    {
        return host_macos();
    }
    #[cfg(target_os = "linux")]
    {
        return host_linux();
    }
    #[cfg(windows)]
    {
        return host_windows();
    }
    #[allow(unreachable_code)]
    None
}

/// `GetLogicalProcessorInformation`: a record for each cache of each core (so each level is there once for each core that has
/// it): the first of a level is kept, and it is shared when more than one core is in its mask. Main memory is not asked.
#[cfg(windows)]
fn host_windows() -> Option<(Vec<CacheLevel>, Memory)> {
    // SYSTEM_LOGICAL_PROCESSOR_INFORMATION: a mask, a relationship (2 is a cache), and a union of 16 bytes, which for a cache is
    // CACHE_DESCRIPTOR { Level: u8, Associativity: u8, LineSize: u16, Size: u32, Type: u32 }
    #[repr(C)]
    struct Info {
        mask: usize,
        relationship: u32,
        data: [u64; 2],
    }
    unsafe extern "system" {
        fn GetLogicalProcessorInformation(buffer: *mut Info, length: *mut u32) -> i32;
    }
    let mut length = 0u32;
    // SAFETY: a null buffer of length 0 only asks for the size
    unsafe { GetLogicalProcessorInformation(std::ptr::null_mut(), &mut length) };
    if length == 0 {
        return None;
    }
    let count = length as usize / std::mem::size_of::<Info>();
    let mut records: Vec<Info> = (0..count)
        .map(|_| Info {
            mask: 0,
            relationship: 0,
            data: [0; 2],
        })
        .collect();
    // SAFETY: `records` has `length` bytes of room
    if unsafe { GetLogicalProcessorInformation(records.as_mut_ptr(), &mut length) } == 0 {
        return None;
    }
    let mut levels: Vec<CacheLevel> = Vec::new();
    for info in &records {
        if info.relationship != 2 {
            continue;
        }
        let bytes: [u8; 16] = unsafe { std::mem::transmute(info.data) };
        let (level, line) = (bytes[0], u16::from_ne_bytes([bytes[2], bytes[3]]) as usize);
        let size = u32::from_ne_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]) as usize;
        let kind = u32::from_ne_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]);
        // unified (0) or data (2)
        if !matches!(kind, 0 | 2) || levels.iter().any(|l| l.level == level) {
            continue;
        }
        levels.push(CacheLevel {
            level,
            size,
            line: if line == 0 { 64 } else { line },
            shared: info.mask.count_ones() > 1,
        });
    }
    levels.sort_by_key(|l| l.level);
    (!levels.is_empty()).then(|| (levels, Memory { bytes: None }))
}

#[cfg(target_os = "macos")]
fn sysctl_u64(name: &str) -> Option<u64> {
    let c = std::ffi::CString::new(name).ok()?;
    let mut value: u64 = 0;
    let mut size = std::mem::size_of::<u64>();
    // SAFETY: `value` has `size` bytes, and `c` is a NUL terminated name
    let rc = unsafe {
        libc::sysctlbyname(
            c.as_ptr(),
            (&mut value as *mut u64).cast(),
            &mut size,
            std::ptr::null_mut(),
            0,
        )
    };
    if rc != 0 {
        return None;
    }
    // some of these are 4 bytes wide
    Some(if size == 4 {
        value & 0xffff_ffff
    } else {
        value
    })
}

#[cfg(target_os = "macos")]
fn host_macos() -> Option<(Vec<CacheLevel>, Memory)> {
    let line = sysctl_u64("hw.cachelinesize")? as usize;
    let mut levels = Vec::new();
    for (n, name) in [
        (1u8, "hw.l1dcachesize"),
        (2, "hw.l2cachesize"),
        (3, "hw.l3cachesize"),
    ] {
        if let Some(size) = sysctl_u64(name).filter(|s| *s > 0) {
            levels.push(CacheLevel {
                level: n,
                size: size as usize,
                line,
                shared: n > 1,
            });
        }
    }
    (!levels.is_empty()).then(|| {
        (
            levels,
            Memory {
                bytes: sysctl_u64("hw.memsize"),
            },
        )
    })
}

#[cfg(target_os = "linux")]
fn host_linux() -> Option<(Vec<CacheLevel>, Memory)> {
    let base = std::path::Path::new("/sys/devices/system/cpu/cpu0/cache");
    let read = |dir: &std::path::Path, file: &str| {
        std::fs::read_to_string(dir.join(file))
            .ok()
            .map(|s| s.trim().to_owned())
    };
    // `32K`, `1024K`, `8M`
    let bytes = |s: &str| -> Option<usize> {
        let (digits, unit) = s.split_at(s.find(|c: char| !c.is_ascii_digit()).unwrap_or(s.len()));
        let n: usize = digits.parse().ok()?;
        Some(
            n * match unit {
                "K" | "k" => 1024,
                "M" | "m" => 1024 * 1024,
                "G" | "g" => 1024 * 1024 * 1024,
                _ => 1,
            },
        )
    };
    let mut levels: Vec<CacheLevel> = Vec::new();
    for entry in std::fs::read_dir(base).ok()?.flatten() {
        let dir = entry.path();
        if !dir.file_name()?.to_string_lossy().starts_with("index") {
            continue;
        }
        // a data or unified cache
        if !matches!(read(&dir, "type").as_deref(), Some("Data" | "Unified")) {
            continue;
        }
        let (Some(level), Some(size)) = (
            read(&dir, "level").and_then(|l| l.parse::<u8>().ok()),
            read(&dir, "size").and_then(|s| bytes(&s)),
        ) else {
            continue;
        };
        let line = read(&dir, "coherency_line_size")
            .and_then(|l| l.parse().ok())
            .unwrap_or(64);
        let shared =
            read(&dir, "shared_cpu_list").is_some_and(|l| l.contains(',') || l.contains('-'));
        levels.push(CacheLevel {
            level,
            size,
            line,
            shared,
        });
    }
    levels.sort_by_key(|l| l.level);
    let memory = std::fs::read_to_string("/proc/meminfo")
        .ok()
        .and_then(|text| {
            let line = text.lines().find(|l| l.starts_with("MemTotal:"))?;
            line.split_whitespace()
                .nth(1)?
                .parse::<u64>()
                .ok()
                .map(|kb| kb * 1024)
        });
    (!levels.is_empty()).then(|| (levels, Memory { bytes: memory }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_generic_levels_are_ordered_and_use_the_line_given() {
        let levels = generic(128);
        assert!(
            levels
                .windows(2)
                .all(|w| w[0].level < w[1].level && w[0].size < w[1].size)
        );
        assert!(levels.iter().all(|l| l.line == 128));
    }

    #[test]
    fn the_host_answers_or_says_nothing() {
        if let Some((levels, _)) = host() {
            assert!(
                levels[0].level == 1
                    && levels[0].size >= 8 * 1024
                    && levels[0].line.is_power_of_two(),
                "{levels:?}"
            );
        }
    }
}
