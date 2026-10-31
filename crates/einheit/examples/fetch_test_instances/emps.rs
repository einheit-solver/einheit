//! `emps` — expand a Netlib-compressed LP into MPS.
//!
//! The Netlib LP set is **not** stored as MPS: every problem is in a packed format that only
//! `emps` understands, and a plain download parses as garbage. This is a faithful Rust port of
//! the reference decoder `netlib.org/lp/data/emps.c` (David M. Gay, AT&T Bell Laboratories) — the
//! same algorithm the project's own Python port (`benchmark.emps`) transliterates. A port, not a
//! re-implementation: it keeps the source's formatting edge cases (the `ex == -10` special case,
//! the `nelim` widths, the two-per-line COLUMNS layout, and the mystery-line checksum-block
//! interruption in `checkline`, all preserved exactly rather than "cleaned up").
//!
//! **The format verifies itself, and this port checks it.** Every 71 decoded lines the stream
//! carries a checksum line; a mismatch is reported as [`EmpsError::Checksum`] naming the exact
//! source line that first diverged, so a decoding bug fails loudly at the byte rather than
//! producing a plausible-but-wrong model — which for a benchmark instance is the failure mode
//! that matters, since a silently corrupted LP still solves, just not to the right answer.
//!
//! Only the entry point this fetcher needs — [`decode`] — is ported; the Python module's CLI and
//! `looks_packed`/`decode_with_dims` helpers are not (the fetcher already knows, per its own
//! manifest, exactly which instances need decoding).

use std::collections::HashMap;
use std::fmt;

/// The 92-symbol alphabet, verbatim from `emps.c`. `:` and `\` are absent — `:` introduces a
/// "mystery line" (an MPS extension) and so cannot also be a digit.
const TRTAB: &[u8; 92] =
    b"!\"#$%&'()*+,-./0123456789;<=>?@ABCDEFGHIJKLMNOPQRSTUVWXYZ[]^_`abcdefghijklmnopqrstuvwxyz{|}~";

/// MPS bound types, indexed by the packed bound-type code minus one.
const BOUND_TYPES: [&[u8]; 6] = [b"UP", b"LO", b"FX", b"FR", b"MI", b"PL"];

/// The C triggers a checksum line at `ncs >= 72`, i.e. after 71 hashed lines.
const CHECK_EVERY: usize = 72;

#[derive(Debug)]
pub(crate) enum EmpsError {
    /// The packed stream is malformed (anything other than a checksum mismatch).
    Malformed(String),
    /// A checksum line did not match — the decode diverged from the encoder.
    Checksum(String),
}

impl fmt::Display for EmpsError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            EmpsError::Malformed(m) | EmpsError::Checksum(m) => write!(f, "{m}"),
        }
    }
}

impl std::error::Error for EmpsError {}

type R<T> = Result<T, EmpsError>;

/// `fgets` over an in-memory byte buffer.
///
/// Faithful to the C in one respect that matters: `fgets(s, n, f)` reads at most `n - 1`
/// characters and stops after a newline, so an over-long line is *split* rather than truncated.
/// `rdline` uses 77 and `checkline` uses 76, and both read the same stream, so the split
/// behaviour has to live in the reader rather than in a pre-split list of lines.
struct Reader<'a> {
    d: &'a [u8],
    p: usize,
    line: usize,
}

impl<'a> Reader<'a> {
    fn new(d: &'a [u8]) -> Self {
        Reader { d, p: 0, line: 0 }
    }

    fn fgets(&mut self, size: usize) -> Option<Vec<u8>> {
        if self.p >= self.d.len() {
            return None;
        }
        let limit = (self.p + size - 1).min(self.d.len());
        let nl = self.d[self.p..limit].iter().position(|&b| b == b'\n');
        let end = match nl {
            Some(i) => self.p + i + 1,
            None => limit,
        };
        let s = self.d[self.p..end].to_vec();
        self.p = end;
        Some(s)
    }
}

/// Emulate `%.8s` on an 8-byte, possibly-unterminated name buffer: first 8 bytes, cut at the
/// first NUL.
fn s8(buf: &[u8]) -> &[u8] {
    let s = &buf[..buf.len().min(8)];
    match s.iter().position(|&b| b == 0) {
        Some(z) => &s[..z],
        None => s,
    }
}

/// Emulate `strncpy(dst, src, 8)` into an 8-byte buffer: truncate, then NUL-pad.
fn pad8(s: &[u8]) -> [u8; 8] {
    let mut out = [0u8; 8];
    let n = s.len().min(8);
    out[..n].copy_from_slice(&s[..n]);
    out
}

/// Left-justify (space-pad) `s` into exactly `width` bytes, truncating first if longer.
fn ljust(s: &[u8], width: usize) -> Vec<u8> {
    let mut out = s[..s.len().min(width)].to_vec();
    while out.len() < width {
        out.push(b' ');
    }
    out
}

/// One decode pass. Holds the state the C keeps in globals.
struct Decoder<'a> {
    r: Reader<'a>,
    invtr: [u8; 256],
    keep_mystery: bool,
    out: Vec<Vec<u8>>,

    chkbuf: Vec<u8>,
    chk_lines: Vec<usize>,

    canend: bool,
    lastl: Vec<u8>,
    /// 1-based: rows 1..=nrow, then columns nrow+1..
    names: HashMap<i64, [u8; 8]>,
    /// The per-problem repeated-value table — the format's main compression.
    ss: Vec<Vec<u8>>,
    kmax: i64,
    cn: i64,
    nrow: i64,
}

impl<'a> Decoder<'a> {
    fn new(data: &'a [u8], keep_mystery: bool) -> Self {
        let mut invtr = [92u8; 256];
        for (i, &c) in TRTAB.iter().enumerate() {
            invtr[c as usize] = i as u8;
        }
        Decoder {
            r: Reader::new(data),
            invtr,
            keep_mystery,
            out: Vec::new(),
            chkbuf: vec![b' '],
            chk_lines: vec![0],
            canend: false,
            lastl: Vec::new(),
            names: HashMap::new(),
            ss: Vec::new(),
            kmax: -1,
            cn: 0,
            nrow: 0,
        }
    }

    // ── error helpers ──────────────────────────────────────────────────────────────────────

    fn scream(&self, msg: &str) -> EmpsError {
        EmpsError::Malformed(format!(
            "{msg}: line {} of the packed stream ({:?})",
            self.r.line,
            String::from_utf8_lossy(&self.lastl)
        ))
    }

    // ── the checksum machinery ─────────────────────────────────────────────────────────────

    /// The rolling hash from `emps.c`: a right shift each step, plus the character's digit, plus
    /// `16384` on odd states. It is not a good hash and does not need to be — it only has to
    /// agree with the encoder.
    fn checkchar(&mut self, s: &[u8]) -> Vec<u8> {
        let mut x: u64 = 0;
        let mut cut = s.len();
        for (i, &ch) in s.iter().enumerate() {
            if ch == b'\n' {
                cut = i;
                break;
            }
            let c = self.invtr[ch as usize] as u64;
            if x & 1 != 0 {
                x = (x >> 1) + c + 16384;
            } else {
                x = (x >> 1) + c;
            }
        }
        self.chk_lines.push(self.r.line);
        self.chkbuf.push(TRTAB[(x % 92) as usize]);
        s[..cut].to_vec()
    }

    /// Read the next line and assert it is the checksum of the block just decoded.
    fn checkline(&mut self) -> R<()> {
        loop {
            self.chkbuf.push(b'\n');
            let expected = self.chkbuf.clone();
            self.r.line += 1;
            let got = self
                .r
                .fgets(76)
                .ok_or_else(|| self.scream("premature end of file"))?;
            if got != expected {
                // A mystery line may interrupt a checksum block; hash it in and retry.
                if got.first() == Some(&b':') && self.chkbuf.len().saturating_sub(1) <= CHECK_EVERY
                {
                    self.chkbuf.pop();
                    self.chk_lines.pop();
                    let stripped = self.checkchar(&got);
                    if self.keep_mystery {
                        self.out.push(stripped[1..].to_vec());
                    }
                    continue;
                }
                return Err(self.badchk(&expected, &got));
            }
            break;
        }
        self.chkbuf = vec![b' '];
        self.chk_lines = vec![0];
        Ok(())
    }

    /// Name the source line that first diverged — the C's `badchk`, which is why this port can
    /// be trusted: a wrong decode is localized, not merely detected.
    fn badchk(&self, expected: &[u8], got: &[u8]) -> EmpsError {
        let mut detail = String::new();
        if got.first() == Some(&b' ') {
            let mut i = 1;
            while i < expected.len() && i < got.len() && expected[i] == got[i] {
                i += 1;
            }
            if i < self.chk_lines.len() {
                detail = format!("; first bad source line is {}", self.chk_lines[i]);
            }
        }
        EmpsError::Checksum(format!(
            "check sum error at stream line {}: expected {:?}, got {:?}{detail}",
            self.r.line,
            String::from_utf8_lossy(expected),
            String::from_utf8_lossy(got),
        ))
    }

    // ── line input ─────────────────────────────────────────────────────────────────────────

    fn rdline(&mut self) -> R<Option<Vec<u8>>> {
        loop {
            self.r.line += 1;
            let s = self.r.fgets(77);
            let s = match s {
                None => {
                    if self.canend {
                        return Ok(None);
                    }
                    return Err(self.scream("premature end of file"));
                }
                Some(s) => s,
            };
            let s = self.checkchar(&s);
            if self.chkbuf.len().saturating_sub(1) >= CHECK_EVERY - 1 {
                self.checkline()?;
            }
            if s.first() == Some(&b':') {
                if self.keep_mystery {
                    self.out.push(s[1..].to_vec());
                }
                continue;
            }
            self.lastl = s.clone();
            return Ok(Some(s));
        }
    }

    /// `if (!*z) z = rdline(buf);` — refill when the current line is spent.
    fn need(&mut self, z: Vec<u8>, pos: usize) -> R<(Vec<u8>, usize)> {
        if pos >= z.len() {
            let nxt = self
                .rdline()?
                .ok_or_else(|| self.scream("premature end of file"))?;
            Ok((nxt, 0))
        } else {
            Ok((z, pos))
        }
    }

    fn byte_at(&self, z: &[u8], pos: usize) -> R<u8> {
        z.get(pos)
            .copied()
            .ok_or_else(|| self.scream("ran past the end of a line"))
    }

    fn dig_at(&self, z: &[u8], pos: usize) -> R<i64> {
        Ok(self.invtr[self.byte_at(z, pos)? as usize] as i64)
    }

    // ── field decoders ─────────────────────────────────────────────────────────────────────

    /// Expand a supersparse index: base-46, high half marks the final digit.
    fn exindx(&mut self, z: &[u8], pos: usize) -> R<(i64, usize)> {
        let mut pos = pos;
        let mut k = self.dig_at(z, pos)?;
        pos += 1;
        if k >= 46 {
            return Err(self.scream(&format!(
                "exindx: bad index in {:?}",
                String::from_utf8_lossy(&z[pos - 1..])
            )));
        }
        let x;
        if k >= 23 {
            x = k - 23;
        } else {
            let mut xx = k;
            loop {
                k = self.dig_at(z, pos)?;
                pos += 1;
                xx = xx * 46 + k;
                if k >= 46 {
                    xx -= 46;
                    break;
                }
            }
            x = xx;
        }
        Ok((x, pos))
    }

    /// Expand one number, right-justified into a 12-character field. Three cases: a
    /// back-reference into the repeated-value table, a small integer, or a mantissa/exponent
    /// pair. The formatting branches are the C's verbatim.
    fn exform(&mut self, z: &[u8], pos: usize) -> R<(Vec<u8>, usize)> {
        let k0 = self.dig_at(z, pos)?;
        if k0 < 46 {
            let (idx, pos) = self.exindx(z, pos)?;
            if idx > self.kmax {
                return Err(self.scream(&format!("index {idx} > kmax = {}", self.kmax)));
            }
            let entry = self
                .ss
                .get((idx - 1) as usize)
                .ok_or_else(|| self.scream(&format!("supersparse index {idx} out of range")))?
                .clone();
            return Ok((entry, pos));
        }
        let mut pos = pos + 1;

        let mut sbuf: Vec<u8> = Vec::new();
        let mut db: Vec<u8> = Vec::new();
        let mut k = k0 - 46;
        let nelim = if k >= 23 {
            sbuf.push(b'-');
            k -= 23;
            11
        } else {
            12
        };

        if k >= 11 {
            k -= 11;
            db.push(b'.');
            let mut x;
            if k >= 6 {
                x = k - 6;
            } else {
                x = k;
                loop {
                    let kk = self.dig_at(z, pos)?;
                    pos += 1;
                    x = x * 46 + kk;
                    if kk >= 46 {
                        x -= 46;
                        break;
                    }
                }
            }
            if x == 0 {
                db.push(b'0');
            } else {
                while x != 0 {
                    db.push(48 + (x % 10) as u8);
                    x /= 10;
                }
            }
            while let Some(c) = db.pop() {
                sbuf.push(c);
            }
        } else {
            let mut ex = self.dig_at(z, pos)? - 50;
            pos += 1;
            let mut x = self.dig_at(z, pos)?;
            pos += 1;
            let mut y: i64 = 0;
            for _ in 0..k {
                if x >= 100_000_000 {
                    y = x;
                    x = self.dig_at(z, pos)?;
                    pos += 1;
                } else {
                    let d = self.dig_at(z, pos)?;
                    x = x * 92 + d;
                    pos += 1;
                }
            }

            if y != 0 {
                // `while (x > 1)` — not a typo in the C: the low half carries a leading 1
                // sentinel so its leading zeros survive, and that sentinel must not be emitted.
                while x > 1 {
                    db.push(48 + (x % 10) as u8);
                    x /= 10;
                }
                loop {
                    db.push(48 + (y % 10) as u8);
                    if y < 10 {
                        break;
                    }
                    y /= 10;
                }
            } else if x != 0 {
                loop {
                    db.push(48 + (x % 10) as u8);
                    if x < 10 {
                        break;
                    }
                    x /= 10;
                }
            } else {
                db.push(b'0');
            }

            let mut nd = db.len() as i64 + ex;
            let mut eout = false;
            if ex > 0 {
                if nd < nelim || ex < 3 {
                    while let Some(c) = db.pop() {
                        sbuf.push(c);
                    }
                    loop {
                        sbuf.push(b'0');
                        ex -= 1;
                        if ex == 0 {
                            break;
                        }
                    }
                    sbuf.push(b'.');
                } else {
                    eout = true;
                }
            } else if nd >= 0 {
                loop {
                    nd -= 1;
                    if nd < 0 {
                        break;
                    }
                    sbuf.push(
                        db.pop()
                            .ok_or_else(|| self.scream("exform: db underflow"))?,
                    );
                }
                sbuf.push(b'.');
                while let Some(c) = db.pop() {
                    sbuf.push(c);
                }
            } else if ex > -nelim {
                sbuf.push(b'.');
                loop {
                    nd += 1;
                    if nd > 0 {
                        break;
                    }
                    sbuf.push(b'0');
                }
                while let Some(c) = db.pop() {
                    sbuf.push(c);
                }
            } else {
                eout = true;
            }

            if eout {
                let ndb = db.len() as i64;
                ex += ndb - 1;
                if ex == -10 {
                    // The C skips the leading-digit pop entirely in this one case.
                    ex = -9;
                } else {
                    if ex > 9 && ex <= ndb + 8 {
                        loop {
                            sbuf.push(
                                db.pop()
                                    .ok_or_else(|| self.scream("exform: db underflow"))?,
                            );
                            ex -= 1;
                            if ex <= 9 {
                                break;
                            }
                        }
                    }
                    sbuf.push(
                        db.pop()
                            .ok_or_else(|| self.scream("exform: db underflow"))?,
                    );
                }
                sbuf.push(b'.');
                while let Some(c) = db.pop() {
                    sbuf.push(c);
                }
                sbuf.push(b'E');
                if ex < 0 {
                    sbuf.push(b'-');
                    ex = -ex;
                }
                while ex != 0 {
                    db.push(48 + (ex % 10) as u8);
                    ex /= 10;
                }
                while let Some(c) = db.pop() {
                    sbuf.push(c);
                }
            }
        }

        let pad = 12usize.saturating_sub(sbuf.len());
        let mut text = vec![b' '; pad];
        text.extend_from_slice(&sbuf);
        Ok((text, pos))
    }

    // ── sections ───────────────────────────────────────────────────────────────────────────

    /// Emit COLUMNS (1), RHS (2), RANGES (3) or BOUNDS (4).
    ///
    /// One loop for all four because the packed stream uses one encoding for all four: a run of
    /// `(row index, value)` pairs, with a zero index introducing a new column name.
    fn colout(&mut self, head: &[u8], nz: i64, what: u8) -> R<()> {
        if nz == 0 {
            if what <= 2 {
                self.out.push(head.to_vec());
            }
            return Ok(());
        }

        let mut first = true;
        let mut k: u8 = 0;
        let mut z: Vec<u8> = Vec::new();
        let mut pos: usize = 0;
        let mut curcol = [0u8; 8];
        let mut rownm = [[0u8; 8], [0u8; 8]];
        let mut rc1: Vec<u8> = Vec::new();
        let mut rc2: Vec<u8> = Vec::new();

        'outer: for _ in 0..nz {
            (z, pos) = self.need(z, pos)?;
            if first {
                self.out.push(head.to_vec());
                first = false;
            }

            let n: i64;
            loop {
                let (nn, npos) = self.exindx(&z, pos)?;
                pos = npos;
                if nn != 0 {
                    n = nn;
                    break;
                }
                if k != 0 {
                    let line = [
                        b"    ".as_slice(),
                        &ljust(s8(&curcol), 8),
                        b"  ",
                        &ljust(s8(&rownm[0]), 8),
                        b"  ",
                        &rc1[..rc1.len().min(15)],
                    ]
                    .concat();
                    self.out.push(line);
                    k = 0;
                }
                curcol = pad8(&z[pos..]);
                if what == 1 {
                    self.cn += 1;
                    self.names.insert(self.cn, pad8(&z[pos..]));
                }
                let nxt = self
                    .rdline()?
                    .ok_or_else(|| self.scream("premature end of file"))?;
                z = nxt;
                pos = 0;
            }

            if what >= 4 {
                if n >= 7 {
                    return Err(self.scream(&format!("bad bound type index = {n}")));
                }
                (z, pos) = self.need(z, pos)?;
                let (col, npos) = self.exindx(&z, pos)?;
                pos = npos;
                rownm[0] = *self.names.get(&(self.nrow + col)).unwrap_or(&[0u8; 8]);
                let old_n = n;
                let bt = (n - 1) as usize;
                if old_n >= 4 {
                    let line = [
                        b" ".as_slice(),
                        BOUND_TYPES[bt],
                        b" ",
                        &ljust(s8(&curcol), 8),
                        b"  ",
                        &s8(&rownm[0])[..s8(&rownm[0]).len().min(8)],
                    ]
                    .concat();
                    self.out.push(line);
                    continue 'outer;
                }
            } else {
                rownm[k as usize] = *self.names.get(&n).unwrap_or(&[0u8; 8]);
            }

            (z, pos) = self.need(z, pos)?;
            if k != 0 {
                let (v, npos) = self.exform(&z, pos)?;
                rc2 = v;
                pos = npos;
            } else {
                let (v, npos) = self.exform(&z, pos)?;
                rc1 = v;
                pos = npos;
            }

            if what <= 3 {
                k += 1;
                if k == 1 {
                    continue;
                }
                let line = [
                    b"    ".as_slice(),
                    &ljust(s8(&curcol), 8),
                    b"  ",
                    &ljust(s8(&rownm[0]), 8),
                    b"  ",
                    &ljust(&rc1[..rc1.len().min(15)], 15),
                    &ljust(s8(&rownm[1]), 8),
                    b"  ",
                    &rc2[..rc2.len().min(15)],
                ]
                .concat();
                self.out.push(line);
                k = 0;
            } else {
                let n_bt = (n - 1) as usize;
                let line = [
                    b" ".as_slice(),
                    BOUND_TYPES[n_bt],
                    b" ",
                    &ljust(s8(&curcol), 8),
                    b"  ",
                    &ljust(s8(&rownm[0]), 8),
                    b"  ",
                    &rc1[..rc1.len().min(15)],
                ]
                .concat();
                self.out.push(line);
            }
        }

        if k != 0 {
            let line = [
                b"    ".as_slice(),
                &ljust(s8(&curcol), 8),
                b"  ",
                &ljust(s8(&rownm[0]), 8),
                b"  ",
                &rc1[..rc1.len().min(15)],
            ]
            .concat();
            self.out.push(line);
        }
        Ok(())
    }

    /// Decode every problem in the stream, reporting malformation as [`EmpsError`].
    fn run(&mut self) -> R<Vec<u8>> {
        self.canend = false;
        let mut buf = self.rdline()?;

        loop {
            self.kmax = -1;
            self.chkbuf = vec![b' '];
            self.chk_lines = vec![0];

            loop {
                match &buf {
                    Some(b) if b.starts_with(b"NAME") => break,
                    _ => {}
                }
                buf = self.rdline()?;
                if buf.is_none() {
                    return Ok(self.finish());
                }
            }

            self.canend = false;
            self.out.push(buf.clone().unwrap());
            self.chkbuf = vec![b' '];
            self.chk_lines = vec![0];

            let stats1 = self
                .rdline()?
                .ok_or_else(|| self.scream("bad statistics line"))?;
            let stats2 = self
                .rdline()?
                .ok_or_else(|| self.scream("bad statistics line"))?;
            let a = parse_ints(&stats1).ok_or_else(|| self.bad_stats(&stats1, &stats2))?;
            let b = parse_ints(&stats2).ok_or_else(|| self.bad_stats(&stats1, &stats2))?;
            if a.len() != 8 || b.len() != 3 {
                return Err(self.bad_stats(&stats1, &stats2));
            }
            let (nrow, ncol, _colmx, nz, _nrhs, rhsnz, _nran, ranz) =
                (a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7]);
            let (_nbd, bdnz, ns) = (b[0], b[1], b[2]);
            let _ = (ncol, _colmx, _nrhs, _nran, _nbd);
            self.chkbuf = vec![b' '];
            self.chk_lines = vec![0];
            self.nrow = nrow;
            self.cn = nrow;
            self.names = HashMap::new();

            self.ss = Vec::new();
            let mut z: Vec<u8> = Vec::new();
            let mut pos: usize = 0;
            for _ in 0..ns {
                (z, pos) = self.need(z, pos)?;
                let (text, npos) = self.exform(&z, pos)?;
                pos = npos;
                self.ss.push(text);
            }
            self.kmax = ns;

            for i in 1..=nrow {
                let line = self
                    .rdline()?
                    .ok_or_else(|| self.scream("premature end of file in ROWS"))?;
                if i == 1 {
                    self.out.push(b"ROWS".to_vec());
                }
                let mut row_line = vec![b' ', line[0], b' ', b' '];
                row_line.extend_from_slice(&line[1..]);
                self.out.push(row_line);
                self.names.insert(i, pad8(&line[1..]));
            }

            self.colout(b"COLUMNS", nz, 1)?;
            self.colout(b"RHS", rhsnz, 2)?;
            self.colout(b"RANGES", ranz, 3)?;
            self.colout(b"BOUNDS", bdnz, 4)?;

            if self.chkbuf.len() > 1 {
                self.checkline()?;
            }

            self.out.push(b"ENDATA".to_vec());

            self.canend = true;
            self.chkbuf = vec![b' '];
            self.chk_lines = vec![0];
            buf = self.rdline()?;
            if buf.is_none() {
                return Ok(self.finish());
            }
        }
    }

    fn bad_stats(&self, s1: &[u8], s2: &[u8]) -> EmpsError {
        self.scream(&format!(
            "bad statistics line: {:?} / {:?}",
            String::from_utf8_lossy(s1),
            String::from_utf8_lossy(s2)
        ))
    }

    fn finish(&self) -> Vec<u8> {
        let mut out = self.out.join(&b'\n');
        out.push(b'\n');
        out
    }
}

fn parse_ints(line: &[u8]) -> Option<Vec<i64>> {
    let s = std::str::from_utf8(line).ok()?;
    s.split_whitespace()
        .map(|t| t.parse::<i64>().ok())
        .collect()
}

/// Expand a Netlib-compressed LP into MPS bytes.
///
/// Returns [`EmpsError::Checksum`] if the stream's own checksums reject the decode, and
/// [`EmpsError::Malformed`] on any other malformation. Both are hard failures on purpose: a
/// benchmark instance that decoded wrong still solves, just not to the published optimum.
pub(crate) fn decode(data: &[u8]) -> R<Vec<u8>> {
    Decoder::new(data, true).run()
}
