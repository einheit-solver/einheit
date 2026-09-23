//! **How many racers `auto` means** — the physical cores this process may run on.
//!
//! A racer is a thread that solves node LPs, and node LPs are bound by memory bandwidth and by the
//! core's execution units, which two SMT threads of one core share. So the racer count is the
//! number of *physical* cores in the process's CPU affinity mask, not the number of logical CPUs:
//! two racers on the SMT siblings of one core mostly wait on each other.
//!
//! On Linux the mask is read from `/proc/self/status` (`Cpus_allowed_list`, which honours
//! `taskset` and cgroup cpusets) and each CPU's siblings from
//! `/sys/devices/system/cpu/cpuN/topology/core_cpus_list` (`thread_siblings_list` on older
//! kernels); CPUs that share a sibling list are one core. Anywhere that cannot be read, the count
//! falls back to [`std::thread::available_parallelism`], and to 1 if that fails too.

use std::collections::BTreeSet;

/// The physical cores this process may run on; at least 1.
#[must_use]
pub fn physical_cores() -> usize {
    linux_physical_cores()
        .or_else(|| std::thread::available_parallelism().ok().map(usize::from))
        .unwrap_or(1)
        .max(1)
}

fn linux_physical_cores() -> Option<usize> {
    let status = std::fs::read_to_string("/proc/self/status").ok()?;
    let allowed = status
        .lines()
        .find_map(|l| l.strip_prefix("Cpus_allowed_list:"))?;
    let cpus = parse_cpu_list(allowed.trim())?;
    count_cores(&cpus, |cpu| {
        let base = format!("/sys/devices/system/cpu/cpu{cpu}/topology");
        std::fs::read_to_string(format!("{base}/core_cpus_list"))
            .or_else(|_| std::fs::read_to_string(format!("{base}/thread_siblings_list")))
            .ok()
    })
}

/// The distinct sibling sets among `cpus`: CPUs whose sibling lists are equal are one core.
/// `siblings` returns a CPU's sibling list in the kernel's list format; `None` when it is
/// unreadable, which makes the whole count unknown rather than guessed.
fn count_cores(cpus: &[usize], siblings: impl Fn(usize) -> Option<String>) -> Option<usize> {
    let mut cores = BTreeSet::new();
    for &cpu in cpus {
        cores.insert(parse_cpu_list(siblings(cpu)?.trim())?);
    }
    (!cores.is_empty()).then_some(cores.len())
}

/// Parse the kernel's CPU list format (`0-3,8,10-11`) into the CPUs it names, ascending.
fn parse_cpu_list(s: &str) -> Option<Vec<usize>> {
    let mut out = Vec::new();
    for part in s.split(',').map(str::trim).filter(|p| !p.is_empty()) {
        match part.split_once('-') {
            Some((a, b)) => {
                let (a, b): (usize, usize) = (a.parse().ok()?, b.parse().ok()?);
                if b < a {
                    return None;
                }
                out.extend(a..=b);
            }
            None => out.push(part.parse().ok()?),
        }
    }
    out.sort_unstable();
    out.dedup();
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cpu_lists_parse_ranges_and_singles() {
        assert_eq!(
            parse_cpu_list("0-3,8,10-11"),
            Some(vec![0, 1, 2, 3, 8, 10, 11])
        );
        assert_eq!(parse_cpu_list("5"), Some(vec![5]));
        assert_eq!(parse_cpu_list(""), Some(vec![]));
        assert_eq!(parse_cpu_list("3-1"), None);
        assert_eq!(parse_cpu_list("x"), None);
    }

    /// A hybrid box shaped like the one the racing gate ran on: CPUs 0–15 are 8 cores with two
    /// SMT threads each, CPUs 16–19 are 4 single-thread cores.
    fn hybrid(cpu: usize) -> Option<String> {
        Some(if cpu < 16 {
            format!("{}-{}", cpu & !1, (cpu & !1) + 1)
        } else {
            cpu.to_string()
        })
    }

    #[test]
    fn smt_siblings_count_once() {
        let all: Vec<usize> = (0..20).collect();
        assert_eq!(count_cores(&all, hybrid), Some(12));
        // The racing gate's cpuset: CPUs 2–19 are 7 two-thread cores and 4 one-thread cores.
        let gate: Vec<usize> = (2..20).collect();
        assert_eq!(count_cores(&gate, hybrid), Some(11));
        // One thread of a core still counts that core.
        assert_eq!(count_cores(&[0, 2, 4], hybrid), Some(3));
    }

    #[test]
    fn an_unreadable_topology_is_unknown_not_guessed() {
        assert_eq!(count_cores(&[0, 1], |_| None), None);
        assert_eq!(count_cores(&[], hybrid), None);
    }

    #[test]
    fn there_is_always_at_least_one_racer() {
        assert!(physical_cores() >= 1);
    }
}
