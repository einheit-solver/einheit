//! The checked-in C header is the one `src/mip/abi.rs` generates, and the kind strings it defines by
//! hand are the crate's.

use std::path::Path;

fn header() -> String {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    let config =
        cbindgen::Config::from_file(dir.join("cbindgen-mip.toml")).expect("cbindgen.toml reads");
    let mut generated = Vec::new();
    cbindgen::Builder::new()
        .with_src(dir.join("src/mip/abi.rs"))
        .with_config(config)
        .generate()
        .expect("the header generates")
        .write(&mut generated);
    String::from_utf8(generated).expect("the header is UTF-8")
}

#[test]
fn the_header_matches_the_crate() {
    let generated = header();
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("include/einheit_mip_plugin.h");
    if std::env::var_os("EINHEIT_BLESS").is_some() {
        std::fs::write(&path, &generated).expect("the header writes");
        return;
    }
    let checked_in = std::fs::read_to_string(&path).unwrap_or_default();
    assert!(
        checked_in == generated,
        "include/einheit_mip_plugin.h is stale; run `EINHEIT_BLESS=1 cargo test -p einheit-plugin-sdk --test header_mip` and commit the result"
    );
}

#[test]
fn the_header_defines_every_kind_as_the_crate_does() {
    let generated = header();
    for (name, value) in [
        (
            "EH_KIND_MIP_BRANCHER",
            einheit_plugin_sdk::mip::abi::EH_KIND_MIP_BRANCHER,
        ),
        (
            "EH_KIND_MIP_HEURISTIC",
            einheit_plugin_sdk::mip::abi::EH_KIND_MIP_HEURISTIC,
        ),
        (
            "EH_KIND_MIP_SEPARATOR",
            einheit_plugin_sdk::mip::abi::EH_KIND_MIP_SEPARATOR,
        ),
        (
            "EH_KIND_MIP_LAZY",
            einheit_plugin_sdk::mip::abi::EH_KIND_MIP_LAZY,
        ),
    ] {
        let line = format!("#define {name} \"{value}\"");
        assert!(generated.contains(&line), "the header lacks `{line}`");
    }
}

/// Every public type of the crate is declared in the header: a type left out of `cbindgen.toml`'s
/// list would silently be missing from it.
#[test]
fn the_header_declares_every_type() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    let source = std::fs::read_to_string(dir.join("src/mip/abi.rs")).expect("src/mip/abi.rs reads");
    let header = std::fs::read_to_string(dir.join("include/einheit_mip_plugin.h"))
        .expect("the header reads");
    for line in source.lines() {
        let words: Vec<&str> = line.split_whitespace().collect();
        if let ["pub", "struct" | "type", name, ..] = words.as_slice() {
            let name = name.trim_end_matches(|c: char| !c.is_alphanumeric());
            let declared = header.contains(&format!("}} {name};"))
                || header.contains(&format!("(*{name})("))
                || header.contains(&format!(" {name};"));
            assert!(declared, "`{name}` is not declared in the header");
        }
    }
    assert!(
        !header.contains("Option_"),
        "the header has an unresolved `Option<…>`"
    );
}
