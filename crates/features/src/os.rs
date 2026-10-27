use once_cell::sync::Lazy;
use os_info::Info;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum OperatingSystem {
    Linux,
    Windows,
    MacOS,
    Darwin,
    IOS,
    Android,
    FreeBSD,
    OpenBSD,
    NetBSD,
    DragonFly,
    Solaris,
    Illumos,
    Haiku,
    Redox,
    None, // Bare metal
    Unknown,
    // Appended after `Unknown` so existing `target_id` values stay put.
    TvOS,
    WatchOS,
    VisionOS,
    Wasi,
    Emscripten,
    Fuchsia,
    Uefi,
    Hermit,
    Rtems,
    /// NVIDIA device code (`nvptx64-nvidia-cuda`).
    Cuda,
    /// AMD device code (`amdgcn-amd-amdhsa`).
    AmdHsa,
    /// SPIR-V for Vulkan (`spirv64-unknown-vulkan1.3`).
    Vulkan,
    /// SPIR-V for OpenCL (`spirv64-unknown-opencl`).
    OpenCl,
}

impl OperatingSystem {
    /// Stable numeric ID for the `target.os` query (declaration order). ABI
    /// between the compiler and the runtime target-info table — do not reorder.
    pub const fn target_id(self) -> u32 {
        self as u32
    }

    /// Get the current OS at compile time
    pub const fn current() -> Self {
        #[cfg(target_os = "linux")]
        return OperatingSystem::Linux;

        #[cfg(target_os = "windows")]
        return OperatingSystem::Windows;

        #[cfg(target_os = "macos")]
        return OperatingSystem::MacOS;

        #[cfg(target_os = "ios")]
        return OperatingSystem::IOS;

        #[cfg(target_os = "android")]
        return OperatingSystem::Android;

        #[cfg(target_os = "freebsd")]
        return OperatingSystem::FreeBSD;

        #[cfg(target_os = "openbsd")]
        return OperatingSystem::OpenBSD;

        #[cfg(target_os = "netbsd")]
        return OperatingSystem::NetBSD;

        #[cfg(target_os = "dragonfly")]
        return OperatingSystem::DragonFly;

        #[cfg(target_os = "solaris")]
        return OperatingSystem::Solaris;

        #[cfg(target_os = "illumos")]
        return OperatingSystem::Illumos;

        #[cfg(target_os = "haiku")]
        return OperatingSystem::Haiku;

        #[cfg(target_os = "redox")]
        return OperatingSystem::Redox;

        #[cfg(target_os = "none")]
        return OperatingSystem::None;

        #[cfg(not(any(
            target_os = "linux",
            target_os = "windows",
            target_os = "macos",
            target_os = "ios",
            target_os = "android",
            target_os = "freebsd",
            target_os = "openbsd",
            target_os = "netbsd",
            target_os = "dragonfly",
            target_os = "solaris",
            target_os = "illumos",
            target_os = "haiku",
            target_os = "redox",
            target_os = "none",
        )))]
        return OperatingSystem::Unknown;
    }

    /// Parse OS from string
    pub fn from_str(s: &str) -> Option<Self> {
        crate::with_lower(s, |s| match s {
            "linux" => Some(OperatingSystem::Linux),
            "windows" | "win32" | "win64" => Some(OperatingSystem::Windows),
            "macos" | "macosx" | "darwin" | "osx" => Some(OperatingSystem::MacOS),
            "ios" => Some(OperatingSystem::IOS),
            "android" => Some(OperatingSystem::Android),
            "freebsd" => Some(OperatingSystem::FreeBSD),
            "openbsd" => Some(OperatingSystem::OpenBSD),
            "netbsd" => Some(OperatingSystem::NetBSD),
            "dragonfly" | "dragonflybsd" => Some(OperatingSystem::DragonFly),
            "solaris" => Some(OperatingSystem::Solaris),
            "illumos" => Some(OperatingSystem::Illumos),
            "haiku" => Some(OperatingSystem::Haiku),
            "redox" => Some(OperatingSystem::Redox),
            "none" | "bare_metal" | "elf" => Some(OperatingSystem::None),
            "tvos" => Some(OperatingSystem::TvOS),
            "watchos" => Some(OperatingSystem::WatchOS),
            "visionos" | "xros" => Some(OperatingSystem::VisionOS),
            "wasi" => Some(OperatingSystem::Wasi),
            "emscripten" => Some(OperatingSystem::Emscripten),
            "fuchsia" => Some(OperatingSystem::Fuchsia),
            "uefi" => Some(OperatingSystem::Uefi),
            "hermit" => Some(OperatingSystem::Hermit),
            "rtems" => Some(OperatingSystem::Rtems),
            "cuda" => Some(OperatingSystem::Cuda),
            "amdhsa" => Some(OperatingSystem::AmdHsa),
            "vulkan" => Some(OperatingSystem::Vulkan),
            "opencl" => Some(OperatingSystem::OpenCl),
            "unknown" => Some(OperatingSystem::Unknown),
            _ => None,
        })
    }

    /// Check if this matches the current OS
    pub fn is_current(self) -> bool {
        self == Self::current()
            || (self == OperatingSystem::Darwin && Self::current() == OperatingSystem::MacOS)
    }

    fn version_helper(info: &Info) -> Option<(u32, u32, u32)> {
        if let os_info::Version::Semantic(major, minor, patch) = info.version() {
            Some((*major as u32, *minor as u32, *patch as u32))
        } else if let os_info::Version::Custom(version_str) = info.version() {
            parse_version_string(version_str)
        } else {
            None
        }
    }

    pub fn version() -> Option<(u32, u32, u32)> {
        let info = os_info::get();
        Self::version_helper(&info)
    }

    /// Get detailed OS information
    pub fn info() -> OsInfo {
        let os_info_data = os_info::get();
        let version = Self::version_helper(&os_info_data);

        OsInfo {
            os: Self::current(),
            version,
            name: Self::current().to_string(),
            full_name: format!("{}", os_info_data),
            os_type: os_info_data.os_type(),
            version_string: format!("{}", os_info_data.version()),
            edition: os_info_data.edition().map(|s| s.to_string()),
            codename: os_info_data.codename().map(|s| s.to_string()),
            bitness: os_info_data.bitness(),
            architecture: os_info_data.architecture().map(|s| s.to_string()),
        }
    }

    /// Get human-friendly OS name
    pub fn friendly_name() -> String {
        let info = os_info::get();
        format!("{}", info)
    }
}

// Cached OS info
static OS_INFO: Lazy<OsInfo> = Lazy::new(|| OperatingSystem::info());

/// Get cached OS info (more efficient for repeated calls)
pub fn get_info() -> &'static OsInfo {
    &OS_INFO
}

impl std::fmt::Display for OperatingSystem {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            OperatingSystem::Linux => write!(f, "linux"),
            OperatingSystem::Windows => write!(f, "windows"),
            OperatingSystem::MacOS | OperatingSystem::Darwin => write!(f, "macos"),
            OperatingSystem::IOS => write!(f, "ios"),
            OperatingSystem::Android => write!(f, "android"),
            OperatingSystem::FreeBSD => write!(f, "freebsd"),
            OperatingSystem::OpenBSD => write!(f, "openbsd"),
            OperatingSystem::NetBSD => write!(f, "netbsd"),
            OperatingSystem::DragonFly => write!(f, "dragonfly"),
            OperatingSystem::Solaris => write!(f, "solaris"),
            OperatingSystem::Illumos => write!(f, "illumos"),
            OperatingSystem::Haiku => write!(f, "haiku"),
            OperatingSystem::Redox => write!(f, "redox"),
            OperatingSystem::None => write!(f, "none"),
            OperatingSystem::Unknown => write!(f, "unknown"),
            OperatingSystem::TvOS => write!(f, "tvos"),
            OperatingSystem::WatchOS => write!(f, "watchos"),
            OperatingSystem::VisionOS => write!(f, "visionos"),
            OperatingSystem::Wasi => write!(f, "wasi"),
            OperatingSystem::Emscripten => write!(f, "emscripten"),
            OperatingSystem::Fuchsia => write!(f, "fuchsia"),
            OperatingSystem::Uefi => write!(f, "uefi"),
            OperatingSystem::Hermit => write!(f, "hermit"),
            OperatingSystem::Rtems => write!(f, "rtems"),
            OperatingSystem::Cuda => write!(f, "cuda"),
            OperatingSystem::AmdHsa => write!(f, "amdhsa"),
            OperatingSystem::Vulkan => write!(f, "vulkan"),
            OperatingSystem::OpenCl => write!(f, "opencl"),
        }
    }
}

fn parse_version_string(version_str: &str) -> Option<(u32, u32, u32)> {
    let parts: Vec<&str> = version_str.split(&['.', '-', ' '][..]).collect();

    if parts.is_empty() {
        return None;
    }

    let major = parts.get(0)?.parse().ok()?;
    let minor = parts.get(1).and_then(|s| s.parse().ok()).unwrap_or(0);
    let patch = parts.get(2).and_then(|s| s.parse().ok()).unwrap_or(0);

    Some((major, minor, patch))
}

#[derive(Debug, Clone)]
pub struct OsInfo {
    pub os: OperatingSystem,
    pub version: Option<(u32, u32, u32)>,
    pub name: String,
    pub full_name: String,
    pub os_type: os_info::Type,
    pub version_string: String,
    pub edition: Option<String>,
    pub codename: Option<String>,
    pub bitness: os_info::Bitness,
    pub architecture: Option<String>,
}

impl OsInfo {
    /// Get version as (major, minor) tuple (ignoring patch)
    pub fn version_major_minor(&self) -> Option<(u32, u32)> {
        self.version.map(|(major, minor, _)| (major, minor))
    }

    /// Check if OS version is at least the specified version
    pub fn version_at_least(&self, major: u32, minor: u32, patch: u32) -> bool {
        if let Some((v_major, v_minor, v_patch)) = self.version {
            (v_major, v_minor, v_patch) >= (major, minor, patch)
        } else {
            false
        }
    }
}

impl std::fmt::Display for OsInfo {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.full_name)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_os_detection() {
        let os = OperatingSystem::current();
        println!("Current OS: {}", os);
        assert_ne!(os, OperatingSystem::Unknown);
    }

    #[test]
    fn test_os_version() {
        if let Some((major, minor, patch)) = OperatingSystem::version() {
            println!("OS Version: {}.{}.{}", major, minor, patch);
            assert!(major > 0);
        } else {
            println!("OS version detection not available");
        }
    }

    #[test]
    fn test_os_info() {
        let info = OperatingSystem::info();
        println!("OS Info: {}", info);
        println!("  Type: {:?}", info.os_type);
        println!("  Version: {:?}", info.version);
        println!("  Edition: {:?}", info.edition);
        println!("  Codename: {:?}", info.codename);
        println!("  Bitness: {:?}", info.bitness);
        println!("  Architecture: {:?}", info.architecture);
    }
}
