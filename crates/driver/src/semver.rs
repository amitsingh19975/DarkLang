//! SemVer 2.0 version/constraint parsing and sparse package registry resolution with `dark.lock`
//! pinning for `.version("^1.2")` dependencies.

use std::cmp::Ordering;
use std::fmt;
use std::path::{Path, PathBuf};
use std::process::Command;

use crate::git::{DepOrigin, GitDep, LockEntry, Lockfile, fetch_git_dep};

/// A parsed SemVer 2.0 version (`MAJOR.MINOR.PATCH[-prerelease]`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Version {
    pub major: u64,
    pub minor: u64,
    pub patch: u64,
    pub pre: Option<String>,
}

impl Version {
    pub fn parse(raw: &str) -> Result<Self, String> {
        let s = raw.trim().strip_prefix('v').unwrap_or(raw.trim());
        let (core, pre) = match s.split_once('-') {
            Some((c, p)) => {
                if p.is_empty() {
                    return Err(format!("invalid semver `{raw}`: empty prerelease"));
                }
                (c, Some(p.split('+').next().unwrap_or(p).to_owned()))
            }
            None => (s.split('+').next().unwrap_or(s), None),
        };
        let parts: Vec<&str> = core.split('.').collect();
        if parts.is_empty() || parts.len() > 3 {
            return Err(format!("invalid semver `{raw}`"));
        }
        let parse_num = |p: &str| {
            p.parse::<u64>()
                .map_err(|_| format!("invalid semver number `{p}` in `{raw}`"))
        };
        let major = parse_num(parts[0])?;
        let minor = if parts.len() >= 2 { parse_num(parts[1])? } else { 0 };
        let patch = if parts.len() >= 3 { parse_num(parts[2])? } else { 0 };
        Ok(Self {
            major,
            minor,
            patch,
            pre,
        })
    }
}

impl fmt::Display for Version {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}.{}.{}", self.major, self.minor, self.patch)?;
        if let Some(ref pre) = self.pre {
            write!(f, "-{pre}")?;
        }
        Ok(())
    }
}

impl Ord for Version {
    fn cmp(&self, other: &Self) -> Ordering {
        (self.major, self.minor, self.patch)
            .cmp(&(other.major, other.minor, other.patch))
            .then_with(|| match (&self.pre, &other.pre) {
                (None, None) => Ordering::Equal,
                (Some(_), None) => Ordering::Less, // prerelease < release
                (None, Some(_)) => Ordering::Greater,
                (Some(a), Some(b)) => a.cmp(b),
            })
    }
}

impl PartialOrd for Version {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

#[derive(Clone, Debug)]
enum Op {
    Any,
    Exact,
    Greater,
    GreaterEq,
    Less,
    LessEq,
    Caret,
    Tilde,
}

#[derive(Clone, Debug)]
struct Comparator {
    op: Op,
    major: u64,
    minor: Option<u64>,
    patch: Option<u64>,
    pre: Option<String>,
}

impl Comparator {
    fn parse(raw: &str) -> Result<Self, String> {
        let s = raw.trim();
        if s.is_empty() || s == "*" {
            return Ok(Self {
                op: Op::Any,
                major: 0,
                minor: None,
                patch: None,
                pre: None,
            });
        }
        let (op, rest) = if let Some(r) = s.strip_prefix(">=") {
            (Op::GreaterEq, r)
        } else if let Some(r) = s.strip_prefix("<=") {
            (Op::LessEq, r)
        } else if let Some(r) = s.strip_prefix('>') {
            (Op::Greater, r)
        } else if let Some(r) = s.strip_prefix('<') {
            (Op::Less, r)
        } else if let Some(r) = s.strip_prefix('=') {
            (Op::Exact, r)
        } else if let Some(r) = s.strip_prefix('^') {
            (Op::Caret, r)
        } else if let Some(r) = s.strip_prefix('~') {
            (Op::Tilde, r)
        } else {
            (Op::Caret, s)
        };
        let rest = rest.trim().strip_prefix('v').unwrap_or(rest.trim());
        let (core, pre) = match rest.split_once('-') {
            Some((c, p)) => (c, Some(p.split('+').next().unwrap_or(p).to_owned())),
            None => (rest.split('+').next().unwrap_or(rest), None),
        };
        let parts: Vec<&str> = core.split('.').collect();
        if parts.is_empty() || parts.len() > 3 {
            return Err(format!("invalid semver constraint `{raw}`"));
        }
        let parse_num = |p: &str| {
            p.parse::<u64>()
                .map_err(|_| format!("invalid semver number `{p}` in `{raw}`"))
        };
        let major = parse_num(parts[0])?;
        let minor = if parts.len() >= 2 && parts[1] != "*" {
            Some(parse_num(parts[1])?)
        } else {
            None
        };
        let patch = if parts.len() >= 3 && parts[2] != "*" {
            Some(parse_num(parts[2])?)
        } else {
            None
        };
        Ok(Self {
            op,
            major,
            minor,
            patch,
            pre,
        })
    }

    fn matches(&self, v: &Version) -> bool {
        let lower = Version {
            major: self.major,
            minor: self.minor.unwrap_or(0),
            patch: self.patch.unwrap_or(0),
            pre: self.pre.clone(),
        };
        // Pre-releases only match when the comparator explicitly targets the same M.m.p with a prerelease.
        if v.pre.is_some()
            && self.pre.is_none()
            && !matches!(self.op, Op::Any)
        {
            return false;
        }
        match self.op {
            Op::Any => true,
            Op::Exact => {
                v.major == self.major
                    && self.minor.is_none_or(|m| v.minor == m)
                    && self.patch.is_none_or(|p| v.patch == p)
                    && self.pre == v.pre
            }
            Op::Greater => v > &lower,
            Op::GreaterEq => v >= &lower,
            Op::Less => v < &lower,
            Op::LessEq => v <= &lower,
            Op::Tilde => {
                if v < &lower {
                    return false;
                }
                let upper = match self.minor {
                    Some(m) => Version {
                        major: self.major,
                        minor: m + 1,
                        patch: 0,
                        pre: None,
                    },
                    None => Version {
                        major: self.major + 1,
                        minor: 0,
                        patch: 0,
                        pre: None,
                    },
                };
                v < &upper
            }
            Op::Caret => {
                if v < &lower {
                    return false;
                }
                let upper = if self.major > 0 {
                    Version {
                        major: self.major + 1,
                        minor: 0,
                        patch: 0,
                        pre: None,
                    }
                } else if let Some(m) = self.minor {
                    if m > 0 {
                        Version {
                            major: 0,
                            minor: m + 1,
                            patch: 0,
                            pre: None,
                        }
                    } else if let Some(p) = self.patch {
                        Version {
                            major: 0,
                            minor: 0,
                            patch: p + 1,
                            pre: None,
                        }
                    } else {
                        Version {
                            major: 0,
                            minor: 1,
                            patch: 0,
                            pre: None,
                        }
                    }
                } else {
                    Version {
                        major: 1,
                        minor: 0,
                        patch: 0,
                        pre: None,
                    }
                };
                v < &upper
            }
        }
    }
}

/// Comma-separated SemVer requirement (e.g. `"^1.2"`, `">=1.0, <2.0"`, `"=1.4.2"`).
#[derive(Clone, Debug)]
pub(crate) struct VersionReq {
    pub raw: String,
    comparators: Vec<Comparator>,
}

impl VersionReq {
    pub fn parse(raw: &str) -> Result<Self, String> {
        let mut comparators = Vec::new();
        for part in raw.split(',') {
            let trimmed = part.trim();
            if !trimmed.is_empty() {
                comparators.push(Comparator::parse(trimmed)?);
            }
        }
        if comparators.is_empty() {
            comparators.push(Comparator::parse("*")?);
        }
        Ok(Self {
            raw: raw.trim().to_owned(),
            comparators,
        })
    }

    pub fn matches(&self, v: &Version) -> bool {
        self.comparators.iter().all(|c| c.matches(v))
    }
}

/// One release entry parsed from `<registry>/index/<name>.index`.
#[derive(Clone, Debug)]
pub(crate) struct RegistryEntry {
    pub version: Version,
    pub origin: DepOrigin,
}

fn parse_index_lines(name: &str, text: &str) -> Result<Vec<RegistryEntry>, String> {
    let mut entries = Vec::new();
    for (idx, raw_line) in text.lines().enumerate() {
        let line = raw_line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let tokens: Vec<&str> = line.split_whitespace().collect();
        if tokens.len() < 3 {
            return Err(format!(
                "invalid registry index line {} for `{name}`: `{line}`",
                idx + 1
            ));
        }
        let version = Version::parse(tokens[0])?;
        let origin = match tokens[1] {
            "path" => DepOrigin::Path(tokens[2].to_owned()),
            "git" => {
                let url = tokens[2].to_owned();
                let mut tag = None;
                let mut branch = None;
                let mut commit = None;
                for kv in &tokens[3..] {
                    if let Some(v) = kv.strip_prefix("tag=") {
                        tag = Some(v.to_owned());
                    } else if let Some(v) = kv.strip_prefix("branch=") {
                        branch = Some(v.to_owned());
                    } else if let Some(v) = kv.strip_prefix("commit=") {
                        commit = Some(v.to_owned());
                    }
                }
                DepOrigin::Git(GitDep {
                    url,
                    tag,
                    branch,
                    commit,
                })
            }
            other => {
                return Err(format!(
                    "unsupported registry source kind `{other}` on line {} for `{name}`",
                    idx + 1
                ));
            }
        };
        entries.push(RegistryEntry { version, origin });
    }
    Ok(entries)
}

fn load_registry_index(
    registry: &str,
    root: &Path,
    name: &str,
) -> Result<(Vec<RegistryEntry>, Option<PathBuf>), String> {
    if registry.starts_with("http://") || registry.starts_with("https://") {
        let base = registry.trim_end_matches('/');
        let url = format!("{base}/index/{name}.index");
        let out = Command::new("curl")
            .args(["-fsSL", &url])
            .output()
            .map_err(|e| format!("failed to fetch registry index `{url}`: {e}"))?;
        if !out.status.success() {
            return Err(format!(
                "package `{name}` not found in registry `{registry}` (GET {url} failed)"
            ));
        }
        let text = String::from_utf8_lossy(&out.stdout);
        return Ok((parse_index_lines(name, &text)?, None));
    }

    let reg_str = registry.strip_prefix("file://").unwrap_or(registry);
    let reg_dir = {
        let p = PathBuf::from(reg_str);
        if p.is_absolute() { p } else { root.join(p) }
    };
    let index_file = reg_dir.join("index").join(format!("{name}.index"));
    if !index_file.is_file() {
        return Err(format!(
            "package `{name}` not found in registry `{}` (missing {})",
            reg_dir.display(),
            index_file.display()
        ));
    }
    let text = std::fs::read_to_string(&index_file)
        .map_err(|e| format!("can't read {}: {e}", index_file.display()))?;
    let canon_reg = std::fs::canonicalize(&reg_dir).unwrap_or(reg_dir);
    Ok((parse_index_lines(name, &text)?, Some(canon_reg)))
}

/// Resolves a registry package `name` satisfying all `reqs`, honoring `dark.lock` unless
/// `force_update` is set, and returns `(resolved_version, local_dir, git_root)`.
pub(crate) fn resolve_registry_dep(
    name: &str,
    reqs: &[VersionReq],
    registry: Option<&str>,
    root: &Path,
    lock: &mut Lockfile,
    force_update: bool,
) -> Result<(Version, PathBuf, Option<PathBuf>), String> {
    let reg_owned = registry
        .map(str::to_owned)
        .or_else(|| std::env::var("DARK_REGISTRY").ok())
        .ok_or_else(|| {
            format!(
                "registry dependency `{name}` requires `w.setRegistry(...)` in `build.dk` or `DARK_REGISTRY` env var"
            )
        })?;

    let (entries, reg_dir_opt) = load_registry_index(&reg_owned, root, name)?;

    // If locked in `dark.lock` and not updating, prefer the locked version if it still satisfies all `reqs`.
    let locked_ver = if !force_update {
        lock.entries
            .get(name)
            .and_then(|e| e.ref_spec.strip_prefix("version:"))
            .and_then(|v| Version::parse(v).ok())
            .filter(|v| reqs.iter().all(|r| r.matches(v)))
    } else {
        None
    };

    let chosen = if let Some(ref lv) = locked_ver {
        entries.iter().find(|e| &e.version == lv)
    } else {
        None
    }
    .or_else(|| {
        entries
            .iter()
            .filter(|e| reqs.iter().all(|r| r.matches(&e.version)))
            .max_by(|a, b| a.version.cmp(&b.version))
    })
    .ok_or_else(|| {
        let req_list: Vec<&str> = reqs.iter().map(|r| r.raw.as_str()).collect();
        format!(
            "no version of `{name}` in registry `{reg_owned}` satisfies all constraints: [{}]",
            req_list.join(", ")
        )
    })?;

    let ver_str = chosen.version.to_string();
    let (dir, git_root) = match &chosen.origin {
        DepOrigin::Path(rel) => {
            let base = reg_dir_opt.as_deref().unwrap_or(root);
            let candidate = base.join(rel);
            let canon = std::fs::canonicalize(&candidate).map_err(|_| {
                format!(
                    "registry package `{name}@{ver_str}` path `{}` does not exist",
                    candidate.display()
                )
            })?;
            lock.entries.insert(
                name.to_owned(),
                LockEntry {
                    name: name.to_owned(),
                    url: format!("registry:{reg_owned}"),
                    ref_spec: format!("version:{ver_str}"),
                    commit: ver_str.clone(),
                    hash: format!("path:{rel}"),
                },
            );
            lock.dirty = true;
            (canon, None)
        }
        DepOrigin::Git(git_dep) => {
            let fetched = fetch_git_dep(name, git_dep, lock, force_update)?;
            if let Some(entry) = lock.entries.get_mut(name) {
                entry.ref_spec = format!("version:{ver_str}");
                lock.dirty = true;
            }
            let canon = std::fs::canonicalize(&fetched).unwrap_or(fetched);
            (canon.clone(), Some(canon))
        }
        DepOrigin::Registry(_) => {
            return Err(format!("nested registry indirection in `{name}@{ver_str}` is unsupported"));
        }
    };

    Ok((chosen.version.clone(), dir, git_root))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn semver_parsing_and_ordering() {
        let v100 = Version::parse("1.0.0").unwrap();
        let v100_alpha = Version::parse("1.0.0-alpha.1").unwrap();
        let v120 = Version::parse("1.2").unwrap();
        let v200 = Version::parse("v2.0.0").unwrap();
        assert!(v100_alpha < v100);
        assert!(v100 < v120);
        assert!(v120 < v200);
    }

    #[test]
    fn semver_constraints_caret_tilde_and_ranges() {
        let caret = VersionReq::parse("^1.2.3").unwrap();
        assert!(!caret.matches(&Version::parse("1.2.2").unwrap()));
        assert!(caret.matches(&Version::parse("1.2.3").unwrap()));
        assert!(caret.matches(&Version::parse("1.9.0").unwrap()));
        assert!(!caret.matches(&Version::parse("2.0.0").unwrap()));

        let caret_zero = VersionReq::parse("^0.2.3").unwrap();
        assert!(caret_zero.matches(&Version::parse("0.2.9").unwrap()));
        assert!(!caret_zero.matches(&Version::parse("0.3.0").unwrap()));

        let tilde = VersionReq::parse("~1.2.3").unwrap();
        assert!(tilde.matches(&Version::parse("1.2.9").unwrap()));
        assert!(!tilde.matches(&Version::parse("1.3.0").unwrap()));

        let range = VersionReq::parse(">=1.0, <1.5").unwrap();
        assert!(range.matches(&Version::parse("1.2.0").unwrap()));
        assert!(!range.matches(&Version::parse("1.5.0").unwrap()));

        let wild = VersionReq::parse("*").unwrap();
        assert!(wild.matches(&Version::parse("3.4.5").unwrap()));
    }
}
