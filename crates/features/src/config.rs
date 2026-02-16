#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BuildConfig {
    Debug,
    Release,
    Test,
    Unknown,
}

impl BuildConfig {
    pub const fn current() -> Self {
        #[cfg(debug_assertions)]
        return BuildConfig::Debug;

        #[cfg(not(debug_assertions))]
        return BuildConfig::Release;
    }

    pub fn from_str(s: &str) -> Option<Self> {
        match s.to_lowercase().as_str() {
            "debug" => Some(BuildConfig::Debug),
            "release" => Some(BuildConfig::Release),
            "test" => Some(BuildConfig::Test),
            _ => None,
        }
    }

    pub fn is_current(self) -> bool {
        self == Self::current()
    }
}

impl std::fmt::Display for BuildConfig {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            BuildConfig::Debug => write!(f, "debug"),
            BuildConfig::Release => write!(f, "release"),
            BuildConfig::Test => write!(f, "test"),
            BuildConfig::Unknown => write!(f, "unknown"),
        }
    }
}

pub fn endian() -> &'static str {
    #[cfg(target_endian = "little")]
    return "little";

    #[cfg(target_endian = "big")]
    return "big";

    #[cfg(not(any(target_endian = "little", target_endian = "big")))]
    return "unknown";
}

pub fn is_endian(endianness: &str) -> bool {
    endian().eq_ignore_ascii_case(endianness)
}
