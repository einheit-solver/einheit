//! The checked-in C header is the one `src/abi.rs` generates.

use std::path::Path;

#[test]
fn the_header_matches_the_crate() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    let config =
        cbindgen::Config::from_file(dir.join("cbindgen-plugin.toml")).expect("cbindgen.toml reads");
    let mut generated = Vec::new();
    cbindgen::Builder::new()
        .with_src(dir.join("src/abi.rs"))
        .with_config(config)
        .generate()
        .expect("the header generates")
        .write(&mut generated);
    let generated = String::from_utf8(generated).expect("the header is UTF-8");
    let path = dir.join("include/einheit_plugin.h");
    if std::env::var_os("EINHEIT_BLESS").is_some() {
        std::fs::write(&path, &generated).expect("the header writes");
        return;
    }
    let checked_in = std::fs::read_to_string(&path).unwrap_or_default();
    assert!(
        checked_in == generated,
        "include/einheit_plugin.h is stale; run `EINHEIT_BLESS=1 cargo test -p einheit-plugin-sdk \
         --test header_plugin` and commit the result"
    );
}

/// The header declares every type of the crate, and every string constant with the crate's value:
/// the header generator writes only what a function reaches, and this crate exports none, so a
/// type left out of `cbindgen.toml`'s list would silently be missing from the header.
#[test]
fn the_header_declares_every_type_and_constant() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    let source = std::fs::read_to_string(dir.join("src/abi.rs")).expect("src/abi.rs reads");
    let header =
        std::fs::read_to_string(dir.join("include/einheit_plugin.h")).expect("the header reads");
    for line in source.lines() {
        let words: Vec<&str> = line.split_whitespace().collect();
        match words.as_slice() {
            ["pub", "struct" | "type", name, ..] => {
                let name = name.trim_end_matches(|c: char| !c.is_alphanumeric());
                let declared = header.contains(&format!("}} {name};"))
                    || header.contains(&format!("(*{name})("))
                    || header.contains(&format!(" {name};"));
                assert!(declared, "`{name}` is not declared in the header");
            }
            ["pub", "const", name, "&str", "=", value] => {
                let name = name.trim_end_matches(':');
                let value = value.trim_end_matches(';');
                assert!(
                    header.contains(&format!("#define {name} {value}")),
                    "`{name}` is not `#define {name} {value}` in the header"
                );
            }
            _ => {}
        }
    }
    // A generic the generator could not resolve is written as an opaque struct named after it.
    assert!(
        !header.contains("Option_"),
        "the header has an unresolved `Option<…>`"
    );
    assert!(
        header.contains("const EhPlugin *einheit_plugin_entry(void);"),
        "the header does not declare the entry function"
    );
}
