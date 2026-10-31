//! Reading a built plugin library's name, version and ABI version from its descriptor.
//!
//! The library is loaded and its entry function called, which runs the plugin's own code: the
//! installer does what a host does when it loads the plugin, and no more. The library stays loaded
//! until the process exits, as a host keeps it.
#![allow(unsafe_code)]

use std::path::Path;

use einheit_plugin_sdk::abi::{EH_ENTRY_SYMBOL, EhPlugin, EhStr};

/// What a plugin library says about itself.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Descriptor {
    /// The plugin's name.
    pub(crate) name: String,
    /// The plugin's version.
    pub(crate) version: String,
    /// The plugin ABI version it was built for, `major.minor`.
    pub(crate) abi: String,
}

/// The type of the entry function every plugin library exports.
type Entry = unsafe extern "C" fn() -> *const EhPlugin;

/// Load the library at `path` and read its descriptor.
pub(crate) fn read(path: &Path) -> Result<Descriptor, String> {
    let at = |why: String| format!("the library `{}`: {why}", path.display());
    // SAFETY: loading a library runs its initializers; installing a plugin is the decision to
    // trust it, as loading it into Einheit is.
    let library = unsafe { libloading::Library::new(path) }.map_err(|e| at(e.to_string()))?;
    // SAFETY: the symbol is the plugin ABI's entry function, whose signature the ABI fixes.
    let entry: Entry =
        *unsafe { library.get::<Entry>(EH_ENTRY_SYMBOL.as_bytes()) }.map_err(|_| {
            at(format!(
                "it has no `{EH_ENTRY_SYMBOL}` function, so it is not a plugin"
            ))
        })?;
    // The descriptor stays valid while the library is loaded, which is the rest of the process.
    std::mem::forget(library);
    // SAFETY: the entry function takes no arguments and returns the plugin's static descriptor.
    let plugin = unsafe { entry() };
    if plugin.is_null() {
        return Err(at("its entry function returned no descriptor".to_owned()));
    }
    // SAFETY: a non-null descriptor is valid for the life of the library; its first field is its
    // size, read before any field past it.
    let size = unsafe { (*plugin).size };
    let needed = std::mem::offset_of!(EhPlugin, items);
    if size < needed {
        return Err(at(format!(
            "its descriptor is {size} bytes, smaller than the {needed} that hold its name and \
             version"
        )));
    }
    // SAFETY: the descriptor holds at least the fields up to `items`, checked above.
    let (abi_major, abi_minor, name, version) = unsafe {
        (
            (*plugin).abi_major,
            (*plugin).abi_minor,
            (*plugin).name,
            (*plugin).version,
        )
    };
    Ok(Descriptor {
        name: text(name).map_err(|why| at(format!("its name {why}")))?,
        version: text(version).map_err(|why| at(format!("its version {why}")))?,
        abi: format!("{abi_major}.{abi_minor}"),
    })
}

/// An `EhStr` as text.
fn text(s: EhStr) -> Result<String, String> {
    if s.len == 0 {
        return Ok(String::new());
    }
    if s.ptr.is_null() {
        return Err("is a null pointer with a length".to_owned());
    }
    // SAFETY: a non-null `EhStr` points at `len` bytes that stay valid while the library is
    // loaded.
    let bytes = unsafe { std::slice::from_raw_parts(s.ptr, s.len) };
    std::str::from_utf8(bytes)
        .map(str::to_owned)
        .map_err(|_| "is not UTF-8".to_owned())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_file_that_is_not_a_library_is_refused() {
        let dir = std::env::temp_dir().join(format!("cargo-einheit-desc-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let file = dir.join("not-a-library.so");
        std::fs::write(&file, b"no").unwrap();
        let why = read(&file).unwrap_err();
        assert!(why.contains("not-a-library.so"), "{why}");
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn text_reads_utf8_and_refuses_a_null_pointer_with_a_length() {
        let s = "acme";
        assert_eq!(
            text(EhStr {
                ptr: s.as_ptr(),
                len: s.len()
            })
            .unwrap(),
            "acme"
        );
        assert_eq!(
            text(EhStr {
                ptr: std::ptr::null(),
                len: 0
            })
            .unwrap(),
            ""
        );
        assert!(
            text(EhStr {
                ptr: std::ptr::null(),
                len: 3
            })
            .is_err()
        );
    }
}
