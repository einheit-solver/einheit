//! Open nodes moved to disk under memory pressure, and read back when the search reaches them.
//!
//! A racer's tree holds its open frontier and every ancestor of it in memory. When the process
//! nears its memory limit ([`crate::mip::memory`]), a racer can move its worst-bound open nodes out
//! of its tree into **segments**: each one file holding a bound-contiguous batch of open nodes and
//! the ancestors they need, written as a forest so that nodes sharing ancestors share them on disk
//! as they did in the arena ([`Tree::write_forest`](crate::mip::tree::Tree::write_forest)). The
//! tree then frees the nodes and every ancestor no other open node needs. A spilled node carries
//! no warm-start basis; it warm-starts from the root's when it comes back, as any node without a
//! stored basis does.
//!
//! **Reading back.** Before a racer picks a node it compares its frontier's best bound with the
//! best segment's, and when the segment's is better (or the frontier is empty) it reads that
//! segment back whole into its tree.
//!
//! **Pruning unread.** A better incumbent lowers the cutoff; a segment whose best bound is at or
//! above it holds nothing the search needs, and its file is deleted without being read.
//!
//! **What the search sees.** A racer counts its spilled nodes among the nodes it holds open and
//! their best bound in the bound it publishes, so the global dual bound and the proof that no
//! open node is left anywhere read every spilled node.
//!
//! Each search spills into a directory of its own, removed when the search ends. A directory on
//! a memory-backed file system (`tmpfs`, `ramfs`) is refused, since spilling there would move the
//! nodes from one part of memory to another.

use std::fs::File;
use std::io::{self, BufReader, BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use crate::mip::tree::{NodeId, Tree};

/// The directory a search spills into: created on the first spill, removed with everything in it
/// when the search ends.
#[derive(Debug)]
pub(crate) struct SpillDir {
    path: PathBuf,
    created: std::sync::OnceLock<io::Result<()>>,
    /// The most bytes the search may hold on disk; `None` for no budget.
    limit: Option<u64>,
    /// Bytes the search's segments hold on disk now, over every racer.
    on_disk: AtomicU64,
}

/// Searches this process has started a spill directory for: each takes its own.
static SEARCHES: AtomicU64 = AtomicU64::new(0);

impl SpillDir {
    /// A directory for one search under `base`, or under the user's cache directory
    /// (`$XDG_CACHE_HOME/einheit/spill`, else `$HOME/.cache/einheit/spill`) when `base` is `None`,
    /// holding at most `limit` bytes. Nothing is created yet. `Err` when no base is known or the
    /// base is memory-backed.
    pub(crate) fn new(base: Option<&Path>, limit: Option<u64>) -> Result<Self, String> {
        let base = match base {
            Some(b) => b.to_path_buf(),
            None => default_base().ok_or("no spill directory: neither XDG_CACHE_HOME nor HOME")?,
        };
        if let Some(fs) = memory_backed(&base) {
            return Err(format!(
                "spill directory {} is on {fs}, which is memory",
                base.display()
            ));
        }
        let n = SEARCHES.fetch_add(1, Ordering::Relaxed);
        Ok(SpillDir {
            path: base.join(format!("{}-{n}", std::process::id())),
            created: std::sync::OnceLock::new(),
            limit,
            on_disk: AtomicU64::new(0),
        })
    }

    /// The path of the file named `name`, creating the directory on first use.
    fn file(&self, name: &str) -> io::Result<PathBuf> {
        match self
            .created
            .get_or_init(|| std::fs::create_dir_all(&self.path))
        {
            Ok(()) => Ok(self.path.join(name)),
            Err(e) => Err(io::Error::new(e.kind(), e.to_string())),
        }
    }

    #[cfg(test)]
    pub(crate) fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for SpillDir {
    fn drop(&mut self) {
        if matches!(self.created.get(), Some(Ok(()))) {
            let _ = std::fs::remove_dir_all(&self.path);
        }
    }
}

fn default_base() -> Option<PathBuf> {
    let cache = std::env::var_os("XDG_CACHE_HOME")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".cache")))?;
    Some(cache.join("einheit").join("spill"))
}

/// The memory-backed file system `path` would live on (`tmpfs`, `ramfs`), from the longest
/// mount point in `/proc/self/mountinfo` that holds it; `None` when it is disk or unknown.
fn memory_backed(path: &Path) -> Option<String> {
    let info = std::fs::read_to_string("/proc/self/mountinfo").ok()?;
    let path = absolute_existing(path);
    mount_fs(&info, &path).filter(|fs| fs == "tmpfs" || fs == "ramfs")
}

/// `path` made absolute, with its longest existing ancestor resolved through symlinks.
fn absolute_existing(path: &Path) -> PathBuf {
    let abs = std::path::absolute(path).unwrap_or_else(|_| path.to_path_buf());
    let mut head = abs.as_path();
    let mut tail = Vec::new();
    loop {
        if let Ok(real) = head.canonicalize() {
            return tail.iter().rev().fold(real, |p, c| p.join(c));
        }
        match (head.parent(), head.file_name()) {
            (Some(parent), Some(name)) => {
                tail.push(name.to_owned());
                head = parent;
            }
            _ => return abs,
        }
    }
}

/// The file system type of the mount in `mountinfo` (the text of `/proc/self/mountinfo`) whose
/// mount point is the longest prefix of `path`.
pub(crate) fn mount_fs(mountinfo: &str, path: &Path) -> Option<String> {
    mountinfo
        .lines()
        .filter_map(|line| {
            let fields: Vec<&str> = line.split(' ').collect();
            let point = unescape(fields.get(4)?);
            let dash = fields.iter().position(|&f| f == "-")?;
            let fs = fields.get(dash + 1)?;
            path.starts_with(&point)
                .then(|| (point.len(), (*fs).to_string()))
        })
        .max_by_key(|&(len, _)| len)
        .map(|(_, fs)| fs)
}

/// A mountinfo path with its octal escapes (`\040` for a space) decoded.
fn unescape(field: &str) -> String {
    let b = field.as_bytes();
    let mut out = Vec::with_capacity(b.len());
    let mut i = 0;
    while i < b.len() {
        if b[i] == b'\\'
            && i + 3 < b.len()
            && let Ok(v) = u8::from_str_radix(&field[i + 1..i + 4], 8)
        {
            out.push(v);
            i += 4;
        } else {
            out.push(b[i]);
            i += 1;
        }
    }
    String::from_utf8_lossy(&out).into_owned()
}

/// One written segment: its file, the best bound in it, how many open nodes it holds, and its
/// size, which it gives back to the directory's budget when it is deleted.
#[derive(Debug)]
struct Segment<'d> {
    dir: &'d SpillDir,
    file: SegmentFile,
}

impl Segment<'_> {
    /// The segment as a file record that no racer holds: the file stays on disk and keeps its
    /// bytes in the directory's budget until a racer adopts it ([`Spill::adopt`]).
    fn release(mut self) -> SegmentFile {
        std::mem::replace(
            &mut self.file,
            SegmentFile {
                path: PathBuf::new(),
                best: f64::INFINITY,
                leaves: 0,
                bytes: 0,
            },
        )
    }
}

impl Drop for Segment<'_> {
    fn drop(&mut self) {
        if self.file.path.as_os_str().is_empty() {
            return; // released to another racer
        }
        let _ = std::fs::remove_file(&self.file.path);
        self.dir
            .on_disk
            .fetch_sub(self.file.bytes, Ordering::Relaxed);
    }
}

/// A segment on its way from one racer to another through the level-1 pool: the file, the best
/// bound in it and the open nodes it holds. The search's spill directory owns the file until a
/// racer adopts it, and removes it with the directory if none does.
#[derive(Debug)]
pub(crate) struct SegmentFile {
    path: PathBuf,
    /// The best bound among its open nodes, as a bound key.
    pub(crate) best: f64,
    /// The open nodes it holds.
    pub(crate) leaves: u64,
    bytes: u64,
}

/// What a racer's spill did.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub(crate) struct SpillStats {
    /// Open nodes written to disk.
    pub(crate) spilled: u64,
    /// Spilled nodes read back into the tree.
    pub(crate) read_back: u64,
    /// Spilled nodes a better incumbent pruned, unread or as they were read.
    pub(crate) pruned: u64,
    /// Segments written.
    pub(crate) segments: u64,
    /// Bytes written.
    pub(crate) bytes: u64,
    /// The most open nodes held on disk at once.
    pub(crate) peak_nodes: u64,
    /// Segments handed to an idle racer through the level-1 pool.
    pub(crate) handed: u64,
    /// Writes or reads that failed, a write refused by the disk budget included; a failed write
    /// keeps its nodes in memory.
    pub(crate) errors: u64,
}

impl SpillStats {
    pub(crate) fn add(&mut self, o: &SpillStats) {
        self.spilled += o.spilled;
        self.read_back += o.read_back;
        self.pruned += o.pruned;
        self.segments += o.segments;
        self.bytes += o.bytes;
        self.peak_nodes += o.peak_nodes;
        self.handed += o.handed;
        self.errors += o.errors;
    }
}

/// One racer's spilled nodes: the segments it wrote and has not read back.
#[derive(Debug)]
pub(crate) struct Spill<'d> {
    dir: &'d SpillDir,
    /// The racer's index, which names its files.
    me: usize,
    segments: Vec<Segment<'d>>,
    /// Segments written so far, which names the next file.
    written: u64,
    /// Set when a read failed: the segment's remaining nodes cannot be read back, and a search
    /// that went on without them could claim a proof it does not have.
    broken: bool,
    pub(crate) stats: SpillStats,
}

impl<'d> Spill<'d> {
    pub(crate) fn new(dir: &'d SpillDir, me: usize) -> Self {
        Spill {
            dir,
            me,
            segments: Vec::new(),
            written: 0,
            broken: false,
            stats: SpillStats::default(),
        }
    }

    /// Spilled open nodes not yet read back or pruned.
    pub(crate) fn len(&self) -> usize {
        self.segments.iter().map(|s| s.file.leaves as usize).sum()
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.segments.is_empty()
    }

    /// The best bound among the spilled nodes; `+inf` when there is none.
    pub(crate) fn best_key(&self) -> f64 {
        self.segments
            .iter()
            .map(|s| s.file.best)
            .fold(f64::INFINITY, f64::min)
    }

    /// Write the open nodes `leaves` of `tree`, the first the best, as one segment. On `Err`
    /// nothing was spilled and the caller keeps the nodes; on `Ok` it closes them.
    pub(crate) fn write(&mut self, tree: &Tree, leaves: &[NodeId]) -> io::Result<()> {
        let Some(&first) = leaves.first() else {
            return Ok(());
        };
        if let Some(limit) = self.dir.limit
            && self.dir.on_disk.load(Ordering::Relaxed) >= limit
        {
            self.stats.errors += 1;
            return Err(io::Error::other("the spill's disk budget is spent"));
        }
        let path = self
            .dir
            .file(&format!("r{}-{}.seg", self.me, self.written))?;
        let result = (|| {
            let mut out = BufWriter::new(File::create(&path)?);
            let bytes = tree.write_forest(leaves, &mut out)?;
            out.flush()?;
            Ok(bytes)
        })();
        let bytes = match result {
            Ok(b) => b,
            Err(e) => {
                let _ = std::fs::remove_file(&path);
                self.stats.errors += 1;
                return Err(e);
            }
        };
        self.written += 1;
        self.stats.segments += 1;
        self.stats.spilled += leaves.len() as u64;
        self.stats.bytes += bytes;
        self.dir.on_disk.fetch_add(bytes, Ordering::Relaxed);
        self.segments.push(Segment {
            dir: self.dir,
            file: SegmentFile {
                path,
                best: tree.node(first).bound_key,
                leaves: leaves.len() as u64,
                bytes,
            },
        });
        self.stats.peak_nodes = self.stats.peak_nodes.max(self.len() as u64);
        Ok(())
    }

    /// Read the segment holding the best spilled bound back into `tree` whole: its open nodes
    /// below `cutoff` are enqueued, the rest pruned, and its file deleted. A failed read marks
    /// the spill [`broken`](Self::broken).
    pub(crate) fn read_best(&mut self, tree: &mut Tree, cutoff: f64) {
        let Some(i) = self.best_segment() else {
            return;
        };
        let seg = self.segments.swap_remove(i);
        let read = File::open(&seg.file.path)
            .and_then(|f| tree.read_forest(&mut BufReader::new(f), cutoff));
        match read {
            Ok((kept, pruned)) => {
                self.stats.read_back += kept;
                self.stats.pruned += pruned;
            }
            Err(_) => {
                // An unreadable segment cannot be skipped: its nodes would be lost, and with
                // them the proof. The caller stops the search as at the memory limit.
                self.stats.errors += 1;
                self.broken = true;
            }
        }
    }

    /// The index of the segment holding the best spilled bound.
    fn best_segment(&self) -> Option<usize> {
        (0..self.segments.len()).min_by(|&a, &b| {
            self.segments[a]
                .file
                .best
                .total_cmp(&self.segments[b].file.best)
        })
    }

    /// Give up the segment holding the best spilled bound, unread, for an idle racer to adopt
    /// through the level-1 pool. Its nodes leave this racer's count; its file stays on disk.
    pub(crate) fn hand_off(&mut self) -> Option<SegmentFile> {
        let i = self.best_segment()?;
        self.stats.handed += 1;
        Some(self.segments.swap_remove(i).release())
    }

    /// Take over a segment another racer handed off: this racer reads it back, prunes it or
    /// deletes it as one of its own.
    pub(crate) fn adopt(&mut self, file: SegmentFile) {
        self.segments.push(Segment {
            dir: self.dir,
            file,
        });
        self.stats.peak_nodes = self.stats.peak_nodes.max(self.len() as u64);
    }

    /// Delete every segment whose best bound is at or above `cutoff`, unread.
    pub(crate) fn prune(&mut self, cutoff: f64) {
        let stats = &mut self.stats;
        self.segments.retain(|s| {
            let keep = s.file.best < cutoff;
            if !keep {
                stats.pruned += s.file.leaves;
            }
            keep
        });
    }

    /// Whether a read failed: some spilled nodes could not be read back.
    pub(crate) fn broken(&self) -> bool {
        self.broken
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mip::tree::BranchStep;

    fn scratch() -> PathBuf {
        let dir = std::env::temp_dir().join(format!("einheit-spill-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    /// A directory under the test scratch space, whatever file system holds it: the tests read
    /// files, not memory.
    fn dir() -> SpillDir {
        let n = SEARCHES.fetch_add(1, Ordering::Relaxed);
        SpillDir {
            path: scratch().join(format!("d{n}")),
            created: std::sync::OnceLock::new(),
            limit: None,
            on_disk: AtomicU64::new(0),
        }
    }

    /// A tree with two root children, each with a chain and two open children: four open nodes
    /// at bounds 1 to 4.
    fn tree() -> Tree {
        let mut t = Tree::new();
        let s = BranchStep::default();
        for (r, col) in [(0u32, 10u32), (1, 11)] {
            let a = t.store(None, col, 0.0, 1.0, s, 0.0, 1, None);
            t.attach_chain(a, &[(20 + r as usize, 1.0, 2.0), (30, 0.0, 5.0)]);
            let up = BranchStep {
                up: true,
                frac_dist: 0.25,
            };
            t.push(Some(a), 40, 0.0, 0.0, s, 1.0 + 2.0 * r as f64, 2, None);
            t.push(Some(a), 40, 1.0, 1.0, up, 2.0 + 2.0 * r as f64, 2, None);
            t.close(a);
        }
        t
    }

    /// An open node as a test compares it: its trail, depth, step side and bound.
    type Open = (Vec<(usize, f64, f64)>, u32, bool, f64);

    /// Every open node, best first.
    fn open_trails(t: &mut Tree) -> Vec<Open> {
        let mut out = Vec::new();
        while let Some(id) = t.pop_best() {
            let n = t.node(id);
            out.push((t.trail(id), n.depth, n.step().up, n.bound_key));
            t.close(id);
        }
        out
    }

    #[test]
    fn a_spilled_forest_reads_back_with_every_trail_and_shares_its_ancestors() {
        let d = dir();
        let mut t = tree();
        let want = open_trails(&mut tree());
        let mut s = Spill::new(&d, 0);
        let worst = t.drain_worst(0);
        assert_eq!(worst.len(), 4);
        s.write(&t, &worst).unwrap();
        for id in worst {
            t.close(id);
        }
        assert_eq!(
            t.memory().nodes,
            0,
            "the tree freed every spilled node and ancestor"
        );
        assert_eq!((s.len(), s.best_key()), (4, 1.0));
        // Two ancestors with their chains and four open nodes: each node once.
        assert_eq!(
            s.stats.bytes,
            6 * 45 + 4 * 20,
            "two shared ancestors are written once each"
        );
        s.read_best(&mut t, f64::INFINITY);
        assert!(s.is_empty());
        assert_eq!(s.stats.read_back, 4);
        assert_eq!(
            t.memory().nodes,
            6,
            "the forest's six nodes, shared as before"
        );
        assert_eq!(open_trails(&mut t), want);
        assert_eq!(t.memory(), t.walked_memory());
        assert_eq!(
            std::fs::read_dir(d.path()).unwrap().count(),
            0,
            "spent files deleted"
        );
    }

    #[test]
    fn a_better_incumbent_prunes_whole_segments_unread_and_the_rest_on_reading() {
        let d = dir();
        let mut t = tree();
        let mut s = Spill::new(&d, 1);
        let worst = t.drain_worst(0);
        // Bounds 1, 2 in one segment and 3, 4 in another.
        s.write(&t, &worst[..2]).unwrap();
        s.write(&t, &worst[2..]).unwrap();
        for id in worst {
            t.close(id);
        }
        s.prune(2.5);
        assert_eq!(
            (s.len(), s.stats.pruned),
            (2, 2),
            "the second segment, unread"
        );
        assert_eq!(std::fs::read_dir(d.path()).unwrap().count(), 1);
        s.read_best(&mut t, 1.5);
        assert_eq!(
            (s.stats.read_back, s.stats.pruned),
            (1, 3),
            "bound 2 pruned on reading"
        );
        assert_eq!(t.open_len(), 1);
        assert!(s.is_empty());
        assert_eq!(s.best_key(), f64::INFINITY);
        let _ = open_trails(&mut t);
        assert_eq!(
            t.memory().nodes,
            0,
            "the pruned node's ancestors went with it"
        );
    }

    /// A segment handed off through the pool keeps its file and its bytes in the budget until
    /// another racer adopts it; the adopter reads back every node the writer spilled, into its
    /// own tree, and deletes the file as its own.
    #[test]
    fn a_handed_off_segment_reads_back_in_the_racer_that_adopts_it() {
        let d = dir();
        let mut writer = tree();
        let want = open_trails(&mut tree());
        let mut mine = Spill::new(&d, 3);
        let worst = writer.drain_worst(0);
        mine.write(&writer, &worst).unwrap();
        for id in worst {
            writer.close(id);
        }
        let on_disk = d.on_disk.load(Ordering::Relaxed);
        let file = mine.hand_off().expect("one segment to hand off");
        assert!(mine.is_empty() && mine.hand_off().is_none());
        assert_eq!((file.best, file.leaves, mine.stats.handed), (1.0, 4, 1));
        assert_eq!(
            std::fs::read_dir(d.path()).unwrap().count(),
            1,
            "the file stays"
        );
        assert_eq!(
            d.on_disk.load(Ordering::Relaxed),
            on_disk,
            "and keeps its bytes"
        );

        let mut adopter = Tree::new();
        let mut theirs = Spill::new(&d, 4);
        theirs.adopt(file);
        assert_eq!((theirs.len(), theirs.best_key()), (4, 1.0));
        theirs.read_best(&mut adopter, f64::INFINITY);
        assert_eq!(theirs.stats.read_back, 4);
        assert_eq!(open_trails(&mut adopter), want);
        assert_eq!(std::fs::read_dir(d.path()).unwrap().count(), 0);
        assert_eq!(d.on_disk.load(Ordering::Relaxed), 0);
    }

    #[test]
    fn a_truncated_segment_breaks_the_spill() {
        let d = dir();
        let mut t = tree();
        let mut s = Spill::new(&d, 2);
        let worst = t.drain_worst(0);
        s.write(&t, &worst).unwrap();
        for id in worst {
            t.close(id);
        }
        let file = std::fs::read_dir(d.path())
            .unwrap()
            .next()
            .unwrap()
            .unwrap()
            .path();
        let len = std::fs::metadata(&file).unwrap().len();
        std::fs::OpenOptions::new()
            .write(true)
            .open(&file)
            .unwrap()
            .set_len(len - 4)
            .unwrap();
        s.read_best(&mut t, f64::INFINITY);
        assert!(s.broken());
        assert_eq!(s.stats.errors, 1);
        assert!(t.open_len() < 4, "the cut-off node was not read");
        let _ = open_trails(&mut t);
        assert_eq!(t.memory().nodes, 0, "what was read is stored soundly");
    }

    #[test]
    fn the_disk_budget_refuses_a_write_and_a_deleted_segment_gives_its_bytes_back() {
        let mut d = dir();
        d.limit = Some(1);
        let mut t = tree();
        let mut s = Spill::new(&d, 0);
        let worst = t.drain_worst(0);
        s.write(&t, &worst[..2]).unwrap();
        assert!(d.on_disk.load(Ordering::Relaxed) > 0);
        assert!(s.write(&t, &worst[2..]).is_err(), "the budget is spent");
        assert_eq!((s.len(), s.stats.errors), (2, 1));
        for &id in &worst[..2] {
            t.close(id);
        }
        s.read_best(&mut t, f64::INFINITY);
        assert_eq!(
            d.on_disk.load(Ordering::Relaxed),
            0,
            "read back, deleted, given back"
        );
        s.write(&t, &worst[2..]).unwrap();
    }

    #[test]
    fn the_directory_is_removed_with_the_search() {
        let d = dir();
        let path = d.path().to_path_buf();
        {
            let t = tree();
            let mut s = Spill::new(&d, 0);
            let mut t = t;
            let worst = t.drain_worst(2);
            s.write(&t, &worst).unwrap();
            assert!(path.exists());
        }
        drop(d);
        assert!(!path.exists());
    }

    #[test]
    fn the_mount_holding_a_path_is_the_longest_prefix() {
        let info = "\
22 1 0:21 / / rw,relatime shared:1 - ext4 /dev/nvme0n1p2 rw
25 22 0:23 / /tmp rw,nosuid shared:5 - tmpfs tmpfs rw
26 22 0:24 / /home rw,relatime shared:6 - btrfs /dev/nvme0n1p3 rw
27 26 0:25 / /home/a\\040b rw - ramfs none rw
";
        let fs = |p: &str| mount_fs(info, Path::new(p));
        assert_eq!(fs("/tmp/einheit").as_deref(), Some("tmpfs"));
        assert_eq!(fs("/home/dennis/.cache").as_deref(), Some("btrfs"));
        assert_eq!(
            fs("/home/a b/x").as_deref(),
            Some("ramfs"),
            "an escaped space"
        );
        assert_eq!(fs("/var/x").as_deref(), Some("ext4"));
        assert_eq!(
            fs("/tmpx").as_deref(),
            Some("ext4"),
            "a prefix of a name is no mount"
        );
    }
}
