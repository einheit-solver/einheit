//! Plugins from Python: one registry per process, holding einheit_form's own algorithms and every
//! plugin library loaded so far, which every solve resolves references against.
//!
//! Python never supplies an algorithm's code: a plugin is a library in the user plugin folder
//! (`einheit.form.registry` loads them) or one a program loads by path, and a model names its
//! algorithms by string.
//!
//! The registry is shared as an `Arc` snapshot: loading a library builds a new registry with
//! every library loaded so far plus the new one and replaces the snapshot, so a solve in progress
//! keeps the registry it started with and runs without holding a lock.

use std::path::PathBuf;
use std::sync::{Arc, LazyLock, Mutex, PoisonError};

use einheit::form::algorithms::Registry;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

/// The registry, and the libraries it was built from with each one's plugin and version.
struct State {
    registry: Arc<Registry>,
    loaded: Vec<(PathBuf, String, String)>,
}

static STATE: LazyLock<Mutex<State>> = LazyLock::new(|| {
    Mutex::new(State {
        registry: Arc::new(Registry::with_builtins()),
        loaded: Vec::new(),
    })
});

/// The registry as it stands now.
pub(crate) fn snapshot() -> Arc<Registry> {
    Arc::clone(
        &STATE
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .registry,
    )
}

/// Load the plugin library at `path`, once: a path loaded before returns its plugin again.
/// Returns the plugin's `(name, version)`.
///
/// Loading a library runs its code: load only plugins you trust.
#[pyfunction]
pub(crate) fn load_plugin(path: PathBuf) -> PyResult<(String, String)> {
    let path = path.canonicalize().unwrap_or(path);
    let mut state = STATE.lock().unwrap_or_else(PoisonError::into_inner);
    if let Some((_, name, version)) = state.loaded.iter().find(|(p, _, _)| *p == path) {
        return Ok((name.clone(), version.clone()));
    }
    let mut registry = Registry::with_builtins();
    for (earlier, _, _) in &state.loaded {
        registry
            .load(earlier)
            .map_err(|e| PyValueError::new_err(format!("{}: {e}", earlier.display())))?;
    }
    let info = registry
        .load(&path)
        .map_err(|e| PyValueError::new_err(format!("{}: {e}", path.display())))?;
    state.registry = Arc::new(registry);
    state
        .loaded
        .push((path, info.name.clone(), info.version.clone()));
    Ok((info.name, info.version))
}

/// Every plugin library loaded so far: `(path, name, version)`, in load order.
#[pyfunction]
pub(crate) fn loaded_plugins() -> Vec<(PathBuf, String, String)> {
    STATE
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .loaded
        .clone()
}
