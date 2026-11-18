//! The memory limit: how much the search may use, and how much it uses now.
//!
//! A search whose open frontier outgrows the process's memory ends in a failed allocation, and a
//! failed allocation aborts the process: no status, no incumbent, no bound. The search instead
//! resolves a limit once at start ([`MemoryWatch::for_process`]) and reads the process's usage
//! every [`CHECK_NODES`] nodes per racer. It responds in two stages:
//!
//! * at [`SOFT`] of the limit, newly stored children carry no warm-start basis — they warm-start
//!   from the root's, as a node without one already does — and the search goes on;
//! * at [`SPILL`] of the limit, a search that spills ([`Options::spill`](crate::mip::Options::spill))
//!   gives its worst open nodes to the shared pool in batches, which writes what it cannot keep
//!   to disk ([`crate::mip::spill`]);
//! * at the limit, a search that spills goes on spilling, up to [`SPILL_HARD`] of it; one that
//!   cannot, or that reaches [`SPILL_HARD`], stops the way the time limit stops it and reports
//!   [`Status::MemLimit`](crate::mip::Status::MemLimit) with the incumbent, the dual bound and
//!   the gap.
//!
//! **Two budgets, two readings.** The kernel enforces `RLIMIT_AS` and `RLIMIT_DATA` on the
//! address space, so those bound the virtual size; a cgroup's `memory.max` and physical memory
//! bound the resident set. Each budget is compared with its own reading, and the larger ratio
//! decides.
//!
//! **Reserve.** A budget derived from the system is its limit less an eighth. The check runs
//! between nodes, so what the process allocates in between — node LP workspaces, the model copy
//! of a node re-solved cold, the other racers' allocations since their own checks — must still
//! fit; an eighth of an 8 GiB address space is 1 GiB. A racer also asks for room for its own
//! tree's next doubling when that doubling can come before its next check
//! ([`Tree::growth_bytes`](crate::mip::tree::Tree::growth_bytes)): a growing container requests its
//! whole new size at once, the one request a fixed reserve cannot cover on a large tree. A limit
//! the caller sets ([`Options::memory_limit`](crate::mip::Options::memory_limit)) is a resident
//! budget taken as given; it can lower the system's budgets, never raise them.
//!
//! Every reading comes from Linux's `/proc`; elsewhere no limit is known and nothing is read.

use std::io::Read;
use std::sync::Arc;

/// Nodes a racer solves between two readings of the process's usage. A reading is one small
/// `/proc` read of a few microseconds, so at the tens of thousands of nodes per second a racer
/// solves on an easy model the check costs well under a thousandth of the search.
pub(crate) const CHECK_NODES: u64 = 1024;

/// The share of the limit at which newly stored children stop carrying a warm-start basis.
pub(crate) const SOFT: f64 = 0.85;

/// The share of the limit at which a search that spills gives open nodes to the shared pool.
pub(crate) const SPILL: f64 = 0.90;

/// The share of the limit at which a search that spills stops all the same: spilling has not held
/// the process, and past this it eats into the reserve a budget derived from the system keeps
/// (an eighth of the system's limit is a seventh of the budget).
pub(crate) const SPILL_HARD: f64 = 1.10;

/// A budget derived from the system keeps `1 / RESERVE` of its limit in reserve.
const RESERVE: u64 = 8;

/// What the process may use, in bytes: one budget per reading. `None` = no known limit.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct MemoryLimit {
    /// The budget for the address space: the rlimits, less the reserve.
    pub(crate) virtual_bytes: Option<u64>,
    /// The budget for the resident set: the cgroup limit and physical memory less the reserve,
    /// and the caller's own limit.
    pub(crate) resident_bytes: Option<u64>,
}

impl MemoryLimit {
    /// The smaller budget — the one reported — or `None` when there is none.
    pub(crate) fn bytes(self) -> Option<u64> {
        match (self.virtual_bytes, self.resident_bytes) {
            (Some(v), Some(r)) => Some(v.min(r)),
            (v, r) => v.or(r),
        }
    }

    /// The share of the limit `usage` takes with `reserve` more bytes of address space asked
    /// for: the larger of the two ratios. `0.0` without a budget.
    pub(crate) fn load(self, usage: MemoryUsage, reserve: u64) -> f64 {
        let ratio =
            |used: u64, budget: Option<u64>| budget.map_or(0.0, |b| used as f64 / b.max(1) as f64);
        ratio(
            usage.virtual_bytes.saturating_add(reserve),
            self.virtual_bytes,
        )
        .max(ratio(usage.resident_bytes, self.resident_bytes))
    }
}

/// The process's usage, in bytes.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct MemoryUsage {
    /// The size of the address space.
    pub(crate) virtual_bytes: u64,
    /// The resident set.
    pub(crate) resident_bytes: u64,
}

/// How full memory is, as the search acts on it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Pressure {
    /// Below [`SOFT`]: nothing changes.
    Normal,
    /// At [`SOFT`] or above: new children store no basis.
    Tight,
    /// At [`SPILL`] or above: a search that spills gives open nodes to the shared pool.
    Spill,
    /// At the limit: the search stops.
    Full,
}

/// Reads the process's usage; `None` when it cannot.
pub(crate) type Gauge = Arc<dyn Fn() -> Option<MemoryUsage> + Send + Sync>;

/// A search's memory limit, the gauge that reads usage against it, and how often a racer reads.
/// A restarted search reads the same gauge, so a copy shares it.
#[derive(Clone)]
pub(crate) struct MemoryWatch {
    pub(crate) limit: MemoryLimit,
    pub(crate) gauge: Gauge,
    /// Nodes a racer solves between two readings.
    pub(crate) every: u64,
}

impl MemoryWatch {
    /// The limit this process runs under, read from the system and lowered to `user` bytes of
    /// resident memory when that is smaller; usage read from `/proc/self/statm`.
    pub(crate) fn for_process(user: Option<u64>) -> Self {
        let page = std::fs::read("/proc/self/auxv")
            .ok()
            .and_then(|auxv| page_size(&auxv))
            .unwrap_or(4096);
        MemoryWatch {
            limit: resolve(user, SystemLimits::read()),
            gauge: Arc::new(move || read_statm(page)),
            every: CHECK_NODES,
        }
    }

    /// No limit: the gauge is never read.
    #[cfg(test)]
    pub(crate) fn none() -> Self {
        MemoryWatch {
            limit: MemoryLimit::default(),
            gauge: Arc::new(|| None),
            every: CHECK_NODES,
        }
    }

    /// Read the gauge and grade the usage, with `reserve` more bytes of address space asked for.
    /// Without a limit nothing is read.
    #[cfg(test)]
    pub(crate) fn pressure(&self, reserve: u64) -> Pressure {
        self.reading(reserve).0
    }

    /// [`pressure`](Self::pressure) and the share of the limit it graded; `0.0` without a limit
    /// or a reading.
    pub(crate) fn reading(&self, reserve: u64) -> (Pressure, f64) {
        if self.limit.bytes().is_none() {
            return (Pressure::Normal, 0.0);
        }
        let Some(usage) = (self.gauge)() else {
            return (Pressure::Normal, 0.0);
        };
        let load = self.limit.load(usage, reserve);
        let p = if load >= 1.0 {
            Pressure::Full
        } else if load >= SPILL {
            Pressure::Spill
        } else if load >= SOFT {
            Pressure::Tight
        } else {
            Pressure::Normal
        };
        (p, load)
    }
}

/// The limits the system sets on the process, in bytes, before the reserve.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct SystemLimits {
    /// The smaller of the soft `RLIMIT_AS` and `RLIMIT_DATA`.
    pub(crate) address_space: Option<u64>,
    /// The smallest `memory.max` on the process's cgroup v2 path.
    pub(crate) cgroup: Option<u64>,
    /// Physical memory.
    pub(crate) physical: Option<u64>,
}

impl SystemLimits {
    fn read() -> Self {
        let text = |path: &str| std::fs::read_to_string(path).ok();
        let cgroup = text("/proc/self/cgroup").and_then(|c| {
            cgroup_dirs(&c)
                .iter()
                .filter_map(|d| text(&format!("/sys/fs/cgroup{d}/memory.max")))
                .filter_map(|m| parse_memory_max(&m))
                .min()
        });
        SystemLimits {
            address_space: text("/proc/self/limits").and_then(|l| parse_rlimits(&l)),
            cgroup,
            physical: text("/proc/meminfo").and_then(|m| parse_mem_total(&m)),
        }
    }
}

/// The search's budgets from the system's limits and the caller's own (`user`, bytes).
pub(crate) fn resolve(user: Option<u64>, system: SystemLimits) -> MemoryLimit {
    let budget = |limit: u64| limit - limit / RESERVE;
    MemoryLimit {
        virtual_bytes: system.address_space.map(budget),
        resident_bytes: [system.cgroup.map(budget), system.physical.map(budget), user]
            .into_iter()
            .flatten()
            .min(),
    }
}

/// The smaller soft limit of the address space and the data segment from `/proc/self/limits`;
/// `None` when both are unlimited.
pub(crate) fn parse_rlimits(text: &str) -> Option<u64> {
    text.lines()
        .filter_map(|l| {
            l.strip_prefix("Max address space")
                .or_else(|| l.strip_prefix("Max data size"))
        })
        .filter_map(|rest| rest.split_whitespace().next()?.parse().ok())
        .min()
}

/// The process's cgroup v2 directory and each of its ancestors up to the hierarchy's root
/// (`""`), from `/proc/self/cgroup`; each may carry a `memory.max`. Empty without a v2 entry.
pub(crate) fn cgroup_dirs(text: &str) -> Vec<String> {
    let Some(path) = text.lines().find_map(|l| l.strip_prefix("0::")) else {
        return Vec::new();
    };
    let mut dir = path.trim().trim_end_matches('/');
    let mut dirs = vec![dir.to_string()];
    while let Some((parent, _)) = dir.rsplit_once('/') {
        dirs.push(parent.to_string());
        dir = parent;
    }
    dirs
}

/// A cgroup's `memory.max`: bytes, or `None` for `max`.
pub(crate) fn parse_memory_max(text: &str) -> Option<u64> {
    text.trim().parse().ok()
}

/// Physical memory from `/proc/meminfo`'s `MemTotal` (kB), in bytes.
pub(crate) fn parse_mem_total(text: &str) -> Option<u64> {
    let kb: u64 = text
        .lines()
        .find_map(|l| l.strip_prefix("MemTotal:"))?
        .split_whitespace()
        .next()?
        .parse()
        .ok()?;
    kb.checked_mul(1024)
}

/// The page size from `/proc/self/auxv`: native-endian `(key, value)` word pairs; the page size
/// is key 6 (`AT_PAGESZ`).
pub(crate) fn page_size(auxv: &[u8]) -> Option<u64> {
    const AT_PAGESZ: usize = 6;
    const W: usize = size_of::<usize>();
    auxv.chunks_exact(2 * W).find_map(|pair| {
        let key = usize::from_ne_bytes(pair[..W].try_into().ok()?);
        let value = usize::from_ne_bytes(pair[W..].try_into().ok()?);
        (key == AT_PAGESZ).then_some(value as u64)
    })
}

/// Usage from `/proc/self/statm`: its first two fields are the address space's size and the
/// resident set, in pages of `page` bytes.
pub(crate) fn parse_statm(text: &[u8], page: u64) -> Option<MemoryUsage> {
    let mut fields = text
        .split(u8::is_ascii_whitespace)
        .filter(|f| !f.is_empty())
        .map(parse_u64);
    let size = fields.next()??;
    let resident = fields.next()??;
    Some(MemoryUsage {
        virtual_bytes: size.saturating_mul(page),
        resident_bytes: resident.saturating_mul(page),
    })
}

fn parse_u64(digits: &[u8]) -> Option<u64> {
    digits.iter().try_fold(0u64, |acc, &d| {
        if !d.is_ascii_digit() {
            return None;
        }
        acc.checked_mul(10)?.checked_add(u64::from(d - b'0'))
    })
}

/// The gauge the search runs with. Allocation-free: the path fits the standard library's
/// on-stack conversion, and the file is read into a stack buffer.
fn read_statm(page: u64) -> Option<MemoryUsage> {
    let mut buf = [0u8; 256];
    let n = std::fs::File::open("/proc/self/statm")
        .ok()?
        .read(&mut buf)
        .ok()?;
    parse_statm(&buf[..n], page)
}

#[cfg(test)]
mod tests {
    use super::*;

    const GIB: u64 = 1 << 30;

    #[test]
    fn rlimits_take_the_smaller_soft_limit_and_ignore_unlimited() {
        let both = "\
Limit                     Soft Limit           Hard Limit           Units
Max cpu time              unlimited            unlimited            seconds
Max data size             12884901888          unlimited            bytes
Max stack size            8388608              unlimited            bytes
Max address space         8589934592           17179869184          bytes
Max resident set          unlimited            unlimited            bytes
";
        assert_eq!(parse_rlimits(both), Some(8 * GIB), "the soft AS limit");
        let neither = "\
Max data size             unlimited            unlimited            bytes
Max address space         unlimited            unlimited            bytes
";
        assert_eq!(parse_rlimits(neither), None);
        let data = "\
Max data size             4294967296           4294967296           bytes
Max address space         unlimited            unlimited            bytes
";
        assert_eq!(parse_rlimits(data), Some(4 * GIB), "RLIMIT_DATA alone");
    }

    #[test]
    fn the_cgroup_path_lists_every_ancestor_up_to_the_root() {
        let text = "0::/user.slice/user-1000.slice/session-2.scope\n";
        assert_eq!(
            cgroup_dirs(text),
            [
                "/user.slice/user-1000.slice/session-2.scope",
                "/user.slice/user-1000.slice",
                "/user.slice",
                "",
            ]
        );
        // A namespaced container sees itself at the root, which carries its limit.
        assert_eq!(cgroup_dirs("0::/\n"), [""]);
        // A v1-only host has no `0::` entry.
        assert!(cgroup_dirs("12:memory:/user.slice\n").is_empty());
        // A hybrid host lists v1 controllers beside the v2 entry.
        assert_eq!(cgroup_dirs("5:cpu:/a\n0::/b\n"), ["/b", ""]);
    }

    #[test]
    fn memory_max_reads_bytes_and_max_is_none() {
        assert_eq!(parse_memory_max("max\n"), None);
        assert_eq!(parse_memory_max("4294967296\n"), Some(4 * GIB));
    }

    #[test]
    fn meminfo_total_is_kibibytes() {
        let text = "MemTotal:       65536000 kB\nMemFree:         1000000 kB\n";
        assert_eq!(parse_mem_total(text), Some(65_536_000 * 1024));
        assert_eq!(parse_mem_total("MemFree: 1 kB\n"), None);
    }

    #[test]
    fn statm_reads_size_and_resident_in_pages() {
        let usage = parse_statm(b"2048 512 100 10 0 300 0\n", 4096).unwrap();
        assert_eq!(usage.virtual_bytes, 8 << 20);
        assert_eq!(usage.resident_bytes, 2 << 20);
        assert_eq!(parse_statm(b"2048\n", 4096), None, "a truncated read");
        assert_eq!(parse_statm(b"20x8 512\n", 4096), None, "not a number");
    }

    #[test]
    fn the_page_size_is_the_auxv_pagesz_entry() {
        let mut auxv = Vec::new();
        for (key, value) in [(33usize, 0x7fff_0000usize), (6, 16384), (0, 0)] {
            auxv.extend_from_slice(&key.to_ne_bytes());
            auxv.extend_from_slice(&value.to_ne_bytes());
        }
        assert_eq!(page_size(&auxv), Some(16384));
        assert_eq!(page_size(&auxv[..2 * size_of::<usize>()]), None);
    }

    #[test]
    fn the_limit_is_the_smallest_budget_and_system_limits_keep_a_reserve() {
        let system = SystemLimits {
            address_space: Some(8 * GIB),
            cgroup: Some(16 * GIB),
            physical: Some(64 * GIB),
        };
        let limit = resolve(None, system);
        assert_eq!(limit.virtual_bytes, Some(7 * GIB), "an eighth in reserve");
        assert_eq!(
            limit.resident_bytes,
            Some(14 * GIB),
            "the cgroup is below RAM"
        );
        assert_eq!(limit.bytes(), Some(7 * GIB));
        // The caller's limit lowers the resident budget, taken as given ...
        assert_eq!(resolve(Some(GIB), system).resident_bytes, Some(GIB));
        // ... and never raises one.
        assert_eq!(
            resolve(Some(100 * GIB), system).resident_bytes,
            Some(14 * GIB)
        );
        assert_eq!(resolve(None, SystemLimits::default()).bytes(), None);
    }

    #[test]
    fn pressure_grades_the_larger_ratio_and_counts_the_reserve_on_the_address_space() {
        let watch = |virtual_bytes, resident_bytes| MemoryWatch {
            limit: MemoryLimit {
                virtual_bytes: Some(100),
                resident_bytes: Some(10),
            },
            gauge: Arc::new(move || {
                Some(MemoryUsage {
                    virtual_bytes,
                    resident_bytes,
                })
            }),
            every: 1,
        };
        assert_eq!(watch(50, 5).pressure(0), Pressure::Normal);
        assert_eq!(watch(85, 5).pressure(0), Pressure::Tight);
        assert_eq!(watch(50, 9).pressure(0), Pressure::Spill, "resident at 90%");
        assert_eq!(watch(89, 5).pressure(0), Pressure::Tight);
        assert_eq!(
            watch(50, 10).pressure(0),
            Pressure::Full,
            "resident at 100%"
        );
        assert_eq!(
            watch(60, 5).pressure(40),
            Pressure::Full,
            "virtual plus reserve"
        );
        assert_eq!(watch(50, 5).pressure(35), Pressure::Tight);
        assert_eq!(watch(50, 5).pressure(40), Pressure::Spill);
        // No limit: the gauge is not consulted at all.
        let unread = MemoryWatch {
            gauge: Arc::new(|| panic!("read without a limit")),
            ..MemoryWatch::none()
        };
        assert_eq!(unread.pressure(u64::MAX), Pressure::Normal);
    }

    #[test]
    fn this_process_reads_its_own_usage() {
        if !cfg!(target_os = "linux") {
            return;
        }
        let watch = MemoryWatch::for_process(None);
        let usage = (watch.gauge)().expect("/proc/self/statm is readable");
        assert!(usage.resident_bytes > 0 && usage.virtual_bytes >= usage.resident_bytes);
        assert!(
            watch.limit.resident_bytes.is_some(),
            "physical memory is known"
        );
    }
}
