//! Reading an instance file for the command line: plain or gzip-compressed, MPS or CPLEX LP.
//!
//! The format comes from the file name: `.lp` (or `.lp.gz`) is CPLEX LP format, anything else is
//! MPS. A name ending in `.gz` is decompressed while it is read, so `afiro.mps.gz` and
//! `model.lp.gz` read the same as their uncompressed files. Instance libraries such as MIPLIB ship
//! gzipped MPS, and keeping a collection compressed saves most of its disk.

use std::io::Read;
use std::path::Path;

/// Whether `path` names a CPLEX LP-format file: its extension, after any `.gz`, is `lp`.
pub(crate) fn is_lp_format(path: &str) -> bool {
    let p = Path::new(path);
    let inner = if is_gzip(path) {
        p.file_stem().map(Path::new)
    } else {
        Some(p)
    };
    inner
        .and_then(Path::extension)
        .is_some_and(|e| e.eq_ignore_ascii_case("lp"))
}

fn is_gzip(path: &str) -> bool {
    Path::new(path)
        .extension()
        .is_some_and(|e| e.eq_ignore_ascii_case("gz"))
}

/// The text of the instance at `path`, decompressed first when the name ends in `.gz`.
///
/// A gzip file of several members (as `cat a.gz b.gz` writes) is read whole. The error names the
/// path, as the CLI reports it.
pub(crate) fn read_instance_text(path: &str) -> Result<String, String> {
    let fail = |e: std::io::Error| format!("cannot read {path}: {e}");
    if !is_gzip(path) {
        return std::fs::read_to_string(path).map_err(fail);
    }
    let file = std::fs::File::open(path).map_err(fail)?;
    let mut text = String::new();
    flate2::read::MultiGzDecoder::new(std::io::BufReader::new(file))
        .read_to_string(&mut text)
        .map_err(fail)?;
    Ok(text)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    #[test]
    fn the_format_is_read_past_a_gz_suffix() {
        assert!(is_lp_format("model.lp"));
        assert!(is_lp_format("model.LP.gz"));
        assert!(is_lp_format("dir.v2/model.lp.gz"));
        assert!(!is_lp_format("afiro.mps"));
        assert!(!is_lp_format("afiro.mps.gz"));
        assert!(!is_lp_format("afiro"));
        assert!(!is_lp_format("lp.gz"));
    }

    #[test]
    fn a_gzipped_file_reads_as_its_text_and_several_members_read_whole() {
        let dir = std::env::temp_dir().join(format!("einheit-gz-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("two.mps.gz");
        let mut bytes = Vec::new();
        for part in ["NAME x\n", "ROWS\n N obj\nENDATA\n"] {
            let mut enc = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::default());
            enc.write_all(part.as_bytes()).unwrap();
            bytes.extend(enc.finish().unwrap());
        }
        std::fs::write(&path, bytes).unwrap();
        let text = read_instance_text(path.to_str().unwrap()).unwrap();
        assert_eq!(text, "NAME x\nROWS\n N obj\nENDATA\n");
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_file_that_is_not_gzip_but_named_so_is_an_error_naming_it() {
        let dir = std::env::temp_dir().join(format!("einheit-gz-bad-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("plain.mps.gz");
        std::fs::write(&path, "NAME x\n").unwrap();
        let err = read_instance_text(path.to_str().unwrap()).unwrap_err();
        assert!(
            err.starts_with("cannot read ") && err.contains("plain.mps.gz"),
            "{err}"
        );
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
