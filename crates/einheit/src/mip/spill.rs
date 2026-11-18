//! Open nodes moved to disk under memory pressure, and read back when the search reaches them.
//!
//! **No racer touches the disk.** A racer whose tree grows past its share of memory encodes a
//! batch of its worst open nodes ([`Batch::encode`]) and donates it to the level-1 pool
//! ([`crate::mip::fabric`]). The batch is a **forest**: the open nodes and the ancestors they
//! need, each node once, so nodes that share ancestors share them in the batch as they did in the
//! racer's arena ([`Tree::write_forest`](crate::mip::tree::Tree::write_forest)). A batch carries no
//! warm-start basis; its nodes warm-start from the root's when they come back. A racer may also
//! park its whole tree in the pool as it is ([`Batch::Tree`]), bases and all.
//!
//! **The pool owns the disk.** It keeps a few batches in memory, ready for racers to take, and
//! hands the rest to its I/O thread ([`NodeSpillIo`]), which writes them as files, reads the best
//! one back ahead of need and deletes what a better incumbent prunes. The thread runs on its own;
//! the pool sends it work over a channel and collects what it read back without waiting.
//!
//! Each search spills into a directory of its own, removed when the search ends. A directory on
//! a memory-backed file system (`tmpfs`, `ramfs`) is refused, since spilling there would move the
//! nodes from one part of memory to another.

use std::collections::HashMap;
use std::fs::File;
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc;
use std::sync::{Arc, Mutex, PoisonError};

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

/// What the spill did: racers' donations under memory pressure and the pool's disk.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub(crate) struct SpillStats {
    /// Open nodes racers donated to the pool in batches under memory pressure.
    pub(crate) spilled: u64,
    /// Open nodes racers took back from batches into their trees.
    pub(crate) read_back: u64,
    /// Open nodes a better incumbent pruned, unread in the pool or as a batch was taken in.
    pub(crate) pruned: u64,
    /// Batches the pool wrote to disk.
    pub(crate) segments: u64,
    /// Bytes the pool wrote to disk.
    pub(crate) bytes: u64,
    /// The most open nodes the pool held in batches at once.
    pub(crate) peak_nodes: u64,
    /// Batches racers donated under memory pressure.
    pub(crate) handed: u64,
    /// Donations the pool refused because its disk was behind; the racer kept the nodes.
    pub(crate) refused: u64,
    /// Writes that failed (their batches kept in memory) and reads that failed (the search
    /// stops at the memory limit, since their nodes cannot be searched).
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
        self.refused += o.refused;
        self.errors += o.errors;
    }
}

/// Open nodes on their way into, through or out of the level-1 pool.
pub(crate) enum Batch {
    /// Open nodes and the ancestors they need, encoded as a forest.
    Forest {
        bytes: Vec<u8>,
        /// The best bound among its open nodes, as a bound key.
        best: f64,
        /// The open nodes it holds.
        open: u64,
    },
    /// A racer's whole tree, parked as it is: nothing encoded, its nodes' bases kept.
    Tree {
        tree: Box<Tree>,
        best: f64,
        open: u64,
    },
}

impl std::fmt::Debug for Batch {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let kind = match self {
            Batch::Forest { .. } => "forest",
            Batch::Tree { .. } => "tree",
        };
        f.debug_struct("Batch")
            .field("kind", &kind)
            .field("best", &self.best())
            .field("open", &self.open())
            .finish()
    }
}

impl Batch {
    /// The open nodes `leaves` of `tree`, the first the best, as a forest; `None` for no leaves.
    pub(crate) fn encode(tree: &Tree, leaves: &[NodeId]) -> io::Result<Option<Batch>> {
        let Some(&first) = leaves.first() else {
            return Ok(None);
        };
        let mut bytes = Vec::new();
        tree.write_forest(leaves, &mut bytes)?;
        Ok(Some(Batch::Forest {
            bytes,
            best: tree.node(first).bound_key,
            open: leaves.len() as u64,
        }))
    }

    /// A whole tree parked as it is; `None` when it holds no open node.
    pub(crate) fn park(tree: Box<Tree>) -> Option<Batch> {
        let best = tree.best_open_bound()?;
        let open = tree.open_len() as u64;
        Some(Batch::Tree { tree, best, open })
    }

    /// The best bound among its open nodes, as a bound key.
    pub(crate) fn best(&self) -> f64 {
        match self {
            Batch::Forest { best, .. } | Batch::Tree { best, .. } => *best,
        }
    }

    /// The open nodes it holds.
    pub(crate) fn open(&self) -> u64 {
        match self {
            Batch::Forest { open, .. } | Batch::Tree { open, .. } => *open,
        }
    }

    /// The bytes it holds in memory.
    pub(crate) fn held_bytes(&self) -> u64 {
        match self {
            Batch::Forest { bytes, .. } => bytes.len() as u64,
            Batch::Tree { tree, .. } => tree.memory().bytes,
        }
    }

    /// The batch as a forest's bytes: a parked tree is encoded, its bases dropped.
    pub(crate) fn into_bytes(self) -> io::Result<Vec<u8>> {
        match self {
            Batch::Forest { bytes, .. } => Ok(bytes),
            Batch::Tree { mut tree, .. } => {
                let leaves = tree.drain_worst(0);
                let mut bytes = Vec::new();
                tree.write_forest(&leaves, &mut bytes)?;
                Ok(bytes)
            }
        }
    }
}

/// Work for the pool's I/O thread, done in the order the pool sends it: a batch is always
/// written before it is read back or deleted.
enum Io {
    /// `held`: the batch's bytes in memory, counted as queued until the thread has written it.
    Write {
        id: u64,
        batch: Batch,
        held: u64,
    },
    Read {
        id: u64,
    },
    Delete {
        id: u64,
    },
    /// Reply once everything sent before has been done (tests only).
    #[cfg(test)]
    Sync(mpsc::Sender<()>),
}

/// A batch the I/O thread read back as a forest's bytes, or why it could not.
pub(crate) type ReadBack = (u64, io::Result<Vec<u8>>);

/// What the I/O thread holds of one batch: its file, or its bytes when the write failed.
enum Stored {
    Disk(PathBuf, u64),
    Memory(Vec<u8>),
}

/// The level-1 pool's disk, on a thread of its own: no racer and no lock holder opens a file. The
/// pool sends a batch it cannot keep in memory over a channel; the thread encodes a parked tree
/// as a forest, writes the file and counts its bytes against the disk budget. Asked for a batch,
/// it reads the file, deletes it and leaves the bytes where the pool collects them without
/// waiting. A write that fails keeps the bytes in the thread's memory, so no node is lost.
/// Dropping the handle closes the channel and waits for the thread, which removes the directory
/// as it ends.
pub(crate) struct NodeSpillIo {
    send: Option<mpsc::Sender<Io>>,
    thread: Option<std::thread::JoinHandle<()>>,
    ready: Arc<Mutex<Vec<ReadBack>>>,
    dir: Arc<SpillDir>,
    next_id: AtomicU64,
    /// Batches written, bytes written and writes that failed, over the search.
    written: Arc<[AtomicU64; 3]>,
    /// Bytes of batches sent to be written and not written yet.
    queued: Arc<AtomicU64>,
}

impl std::fmt::Debug for NodeSpillIo {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("NodeSpillIo")
            .field("dir", &self.dir)
            .finish_non_exhaustive()
    }
}

impl NodeSpillIo {
    /// The thread, spilling into `dir`; `None` when no thread can start.
    pub(crate) fn start(dir: SpillDir) -> Option<Self> {
        let (send, recv) = mpsc::channel();
        let ready = Arc::new(Mutex::new(Vec::new()));
        let dir = Arc::new(dir);
        let written = Arc::new([AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0)]);
        let queued = Arc::new(AtomicU64::new(0));
        let (r, d, w, q) = (
            Arc::clone(&ready),
            Arc::clone(&dir),
            Arc::clone(&written),
            Arc::clone(&queued),
        );
        let thread = std::thread::Builder::new()
            .name("einheit-node-spill".into())
            .spawn(move || serve_nodes(&d, &recv, &r, &w, &q))
            .ok()?;
        Some(NodeSpillIo {
            send: Some(send),
            thread: Some(thread),
            ready,
            dir,
            next_id: AtomicU64::new(0),
            written,
            queued,
        })
    }

    /// Hand the thread `batch` to write; never waits. Its id, or `None` when the thread has
    /// ended (the caller keeps the batch).
    pub(crate) fn write(&self, batch: Batch) -> Result<u64, Batch> {
        let id = self.next_id.fetch_add(1, Ordering::Relaxed);
        let held = batch.held_bytes();
        let Some(s) = self.send.as_ref() else {
            return Err(batch);
        };
        self.queued.fetch_add(held, Ordering::Relaxed);
        s.send(Io::Write { id, batch, held })
            .map(|()| id)
            .map_err(|e| {
                self.queued.fetch_sub(held, Ordering::Relaxed);
                match e.0 {
                    Io::Write { batch, .. } => batch,
                    _ => unreachable!("the write sent is the write returned"),
                }
            })
    }

    /// Bytes of batches sent to be written and not written yet: what the disk owes the pool.
    pub(crate) fn queued(&self) -> u64 {
        self.queued.load(Ordering::Relaxed)
    }

    /// Ask the thread to read batch `id` back; never waits. `false` when the thread has ended.
    pub(crate) fn read(&self, id: u64) -> bool {
        self.send
            .as_ref()
            .is_some_and(|s| s.send(Io::Read { id }).is_ok())
    }

    /// Ask the thread to delete batch `id` unread; never waits.
    pub(crate) fn delete(&self, id: u64) {
        if let Some(s) = self.send.as_ref() {
            let _ = s.send(Io::Delete { id });
        }
    }

    /// What the thread has read back since the last call, when its lock is free.
    pub(crate) fn take_read(&self) -> Vec<ReadBack> {
        match self.ready.try_lock() {
            Ok(mut ready) => std::mem::take(&mut *ready),
            Err(_) => Vec::new(),
        }
    }

    /// Whether the batches on disk have used up the disk budget.
    pub(crate) fn budget_spent(&self) -> bool {
        self.dir
            .limit
            .is_some_and(|l| self.dir.on_disk.load(Ordering::Relaxed) >= l)
    }

    /// Batches written, bytes written and writes that failed (their bytes kept in memory).
    pub(crate) fn written(&self) -> (u64, u64, u64) {
        let [n, b, e] = &*self.written;
        (
            n.load(Ordering::Relaxed),
            b.load(Ordering::Relaxed),
            e.load(Ordering::Relaxed),
        )
    }

    /// Wait until the thread has done everything sent before (tests only).
    #[cfg(test)]
    pub(crate) fn sync(&self) {
        let (tx, rx) = mpsc::channel();
        if self
            .send
            .as_ref()
            .is_some_and(|s| s.send(Io::Sync(tx)).is_ok())
        {
            let _ = rx.recv();
        }
    }

    /// Bytes the batches on disk hold (tests only).
    #[cfg(test)]
    pub(crate) fn on_disk(&self) -> u64 {
        self.dir.on_disk.load(Ordering::Relaxed)
    }

    #[cfg(test)]
    pub(crate) fn path(&self) -> &Path {
        self.dir.path()
    }
}

impl Drop for NodeSpillIo {
    fn drop(&mut self) {
        drop(self.send.take());
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}

/// The pool's I/O thread: does each piece of work in turn until the pool's handle is gone.
fn serve_nodes(
    dir: &SpillDir,
    recv: &mpsc::Receiver<Io>,
    ready: &Mutex<Vec<ReadBack>>,
    written: &[AtomicU64; 3],
    queued: &AtomicU64,
) {
    let mut stored: HashMap<u64, Stored> = HashMap::new();
    for work in recv {
        match work {
            Io::Write { id, batch, held } => {
                let encoded = batch.into_bytes();
                let bytes = match encoded {
                    Ok(b) => b,
                    Err(e) => {
                        // Encoding into memory fails only on a broken invariant; the batch is
                        // gone, which its read reports.
                        queued.fetch_sub(held, Ordering::Relaxed);
                        ready
                            .lock()
                            .unwrap_or_else(PoisonError::into_inner)
                            .push((id, Err(e)));
                        continue;
                    }
                };
                let len = bytes.len() as u64;
                let file = dir.file(&format!("{id}.batch")).and_then(|path| {
                    File::create(&path)?.write_all(&bytes)?;
                    Ok(path)
                });
                // Off the queue: a file now, or kept here.
                queued.fetch_sub(held, Ordering::Relaxed);
                let s = match file {
                    Ok(path) => {
                        dir.on_disk.fetch_add(len, Ordering::Relaxed);
                        written[0].fetch_add(1, Ordering::Relaxed);
                        written[1].fetch_add(len, Ordering::Relaxed);
                        Stored::Disk(path, len)
                    }
                    Err(_) => {
                        written[2].fetch_add(1, Ordering::Relaxed);
                        Stored::Memory(bytes)
                    }
                };
                stored.insert(id, s);
            }
            Io::Read { id } => {
                let read = match stored.remove(&id) {
                    Some(Stored::Disk(path, len)) => {
                        let r = std::fs::read(&path);
                        let _ = std::fs::remove_file(&path);
                        dir.on_disk.fetch_sub(len, Ordering::Relaxed);
                        r
                    }
                    Some(Stored::Memory(bytes)) => Ok(bytes),
                    None => Err(io::Error::new(io::ErrorKind::NotFound, "no such batch")),
                };
                ready
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner)
                    .push((id, read));
            }
            Io::Delete { id } => {
                if let Some(Stored::Disk(path, len)) = stored.remove(&id) {
                    let _ = std::fs::remove_file(&path);
                    dir.on_disk.fetch_sub(len, Ordering::Relaxed);
                }
            }
            #[cfg(test)]
            Io::Sync(done) => {
                let _ = done.send(());
            }
        }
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

    /// Wait until the I/O thread has read batch `id` back.
    fn read_back(io: &NodeSpillIo, id: u64) -> io::Result<Vec<u8>> {
        assert!(io.read(id));
        io.sync();
        let mut got = io.take_read();
        assert_eq!(got.len(), 1);
        let (rid, r) = got.pop().unwrap();
        assert_eq!(rid, id);
        r
    }

    fn files(io: &NodeSpillIo) -> usize {
        io.sync();
        std::fs::read_dir(io.path()).map_or(0, |d| d.count())
    }

    #[test]
    fn a_forest_batch_reads_back_with_every_trail_and_shares_its_ancestors() {
        let mut t = tree();
        let want = open_trails(&mut tree());
        let worst = t.drain_worst(0);
        assert_eq!(worst.len(), 4);
        let batch = Batch::encode(&t, &worst).unwrap().unwrap();
        for id in worst {
            t.close(id);
        }
        assert_eq!(
            t.memory().nodes,
            0,
            "the tree freed every encoded node and ancestor"
        );
        assert_eq!((batch.best(), batch.open()), (1.0, 4));
        // Two ancestors with their chains and four open nodes: each node once.
        assert_eq!(
            batch.held_bytes(),
            6 * 45 + 4 * 20,
            "two shared ancestors are encoded once each"
        );
        let Batch::Forest { bytes, .. } = batch else {
            unreachable!()
        };
        let (kept, pruned) = t.read_forest(&mut bytes.as_slice(), f64::INFINITY).unwrap();
        assert_eq!((kept, pruned), (4, 0));
        assert_eq!(
            t.memory().nodes,
            6,
            "the forest's six nodes, shared as before"
        );
        assert_eq!(open_trails(&mut t), want);
        assert_eq!(t.memory(), t.walked_memory());
    }

    /// The I/O thread writes a batch, reads it back and deletes the file; a parked tree it encodes
    /// first, on its own thread. No node is lost either way.
    #[test]
    fn the_io_thread_writes_reads_back_and_deletes_forests_and_parked_trees() {
        let io = NodeSpillIo::start(dir()).unwrap();
        let want = open_trails(&mut tree());
        let mut t = tree();
        let worst = t.drain_worst(0);
        let forest = Batch::encode(&t, &worst).unwrap().unwrap();
        let parked = Batch::park(Box::new(tree())).unwrap();
        assert_eq!((parked.best(), parked.open()), (1.0, 4));
        for batch in [forest, parked] {
            let id = io.write(batch).unwrap();
            assert_eq!(files(&io), 1);
            assert!(io.on_disk() > 0);
            let bytes = read_back(&io, id).unwrap();
            assert_eq!(files(&io), 0, "a batch read back is deleted");
            assert_eq!(io.on_disk(), 0);
            let mut back = Tree::new();
            back.read_forest(&mut bytes.as_slice(), f64::INFINITY)
                .unwrap();
            assert_eq!(open_trails(&mut back), want);
        }
        assert_eq!(io.written().0, 2);
    }

    /// A batch counts as queued from the moment it is sent until the thread has written it.
    #[test]
    fn a_batch_is_queued_until_the_thread_has_written_it() {
        let io = NodeSpillIo::start(dir()).unwrap();
        let batch = Batch::park(Box::new(tree())).unwrap();
        let held = batch.held_bytes();
        assert!(held > 0);
        io.write(batch).unwrap();
        assert!(io.queued() <= held);
        io.sync();
        assert_eq!(io.queued(), 0);
        assert_eq!(io.written().0, 1);
    }

    #[test]
    fn a_deleted_batch_gives_its_bytes_back_unread() {
        let io = NodeSpillIo::start(dir()).unwrap();
        let id = io.write(Batch::park(Box::new(tree())).unwrap()).unwrap();
        assert_eq!(files(&io), 1);
        io.delete(id);
        assert_eq!((files(&io), io.on_disk()), (0, 0));
        assert!(read_back(&io, id).is_err(), "a deleted batch is gone");
    }

    #[test]
    fn a_truncated_batch_fails_to_decode() {
        let io = NodeSpillIo::start(dir()).unwrap();
        let id = io.write(Batch::park(Box::new(tree())).unwrap()).unwrap();
        assert_eq!(files(&io), 1);
        let file = std::fs::read_dir(io.path())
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
        let bytes = read_back(&io, id).unwrap();
        let mut t = Tree::new();
        assert!(t.read_forest(&mut bytes.as_slice(), f64::INFINITY).is_err());
        let _ = open_trails(&mut t);
        assert_eq!(t.memory().nodes, 0, "what was read is stored soundly");
    }

    #[test]
    fn the_disk_budget_reads_spent_once_the_files_reach_it() {
        let mut d = dir();
        d.limit = Some(1);
        let io = NodeSpillIo::start(d).unwrap();
        assert!(!io.budget_spent());
        let id = io.write(Batch::park(Box::new(tree())).unwrap()).unwrap();
        io.sync();
        assert!(io.budget_spent());
        read_back(&io, id).unwrap();
        assert!(!io.budget_spent(), "a batch read back gives its bytes back");
    }

    /// A write the thread cannot make keeps the batch's bytes in its memory: its nodes still
    /// come back, and the failure is counted.
    #[test]
    fn a_failed_write_keeps_the_batch_in_memory() {
        // A directory under a file cannot be made.
        let blocker = scratch().join(format!(
            "blocker-{}",
            SEARCHES.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::write(&blocker, b"").unwrap();
        let d = SpillDir {
            path: blocker.join("d"),
            created: std::sync::OnceLock::new(),
            limit: None,
            on_disk: AtomicU64::new(0),
        };
        let io = NodeSpillIo::start(d).unwrap();
        let want = open_trails(&mut tree());
        let id = io.write(Batch::park(Box::new(tree())).unwrap()).unwrap();
        io.sync();
        assert_eq!(io.written(), (0, 0, 1));
        let bytes = read_back(&io, id).unwrap();
        let mut t = Tree::new();
        t.read_forest(&mut bytes.as_slice(), f64::INFINITY).unwrap();
        assert_eq!(open_trails(&mut t), want);
        let _ = std::fs::remove_file(&blocker);
    }

    #[test]
    fn the_directory_is_removed_with_the_search() {
        let io = NodeSpillIo::start(dir()).unwrap();
        let path = io.path().to_path_buf();
        io.write(Batch::park(Box::new(tree())).unwrap()).unwrap();
        assert_eq!(files(&io), 1);
        assert!(path.exists());
        drop(io);
        assert!(!path.exists(), "dropping the handle waits for the thread");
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
