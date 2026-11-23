//! Plugins from Python: one registry per process, holding einheit's own parts and every plugin
//! library loaded so far, which a solve selects from by name.
//!
//! Python never supplies a plugin's code: a plugin is a library in the user plugin folder (the
//! `einheit` package loads them, `einheit/_plugins.py`) or one a program loads by path, and a
//! solve names its parts. Settings are applied per call, on a copy of each item's defaults,
//! so one call's settings never reach the next.
//!
//! The registry is shared as an `Arc` snapshot: loading a library builds a new registry with every
//! library loaded so far plus the new one and replaces the snapshot, so a solve in progress keeps
//! the registry it started with and runs without holding a lock.

use einheit::mip::plugin as mip;
use einheit::plugin::discover;
use einheit::plugin::{Kind, PluginConfig, Registry, SettingKind, Value};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyDict, PyFloat, PyInt, PyList, PyString};
use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::{Arc, LazyLock, Mutex};

/// The registry, and the libraries it was built from with each one's plugin.
struct State {
    registry: Arc<Registry>,
    loaded: Vec<(PathBuf, String, String)>,
}

static STATE: LazyLock<Mutex<State>> = LazyLock::new(|| {
    Mutex::new(State {
        registry: Arc::new(einheit::mip::plugin::registry()),
        loaded: Vec::new(),
    })
});

/// The registry as it stands now.
pub(crate) fn snapshot() -> Arc<Registry> {
    Arc::clone(&STATE.lock().expect("plugin state").registry)
}

/// A registry of its own for one MIP solve, holding what [`snapshot`] holds: the MIP search
/// configures its components on the registry it resolves them in, and a shared snapshot must keep
/// every item's defaults for the next call.
pub(crate) fn fresh() -> PyResult<Registry> {
    let paths: Vec<PathBuf> = STATE
        .lock()
        .expect("plugin state")
        .loaded
        .iter()
        .map(|(p, _, _)| p.clone())
        .collect();
    let mut registry = einheit::mip::plugin::registry();
    for path in &paths {
        registry
            .load(path)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
    }
    Ok(registry)
}

/// Load the plugin library at `path`, once: a path loaded before returns its plugin again.
/// Returns the plugin's name and version.
#[pyfunction]
#[pyo3(name = "_load_plugin")]
pub(crate) fn load_plugin(path: PathBuf) -> PyResult<(String, String)> {
    let path = std::fs::canonicalize(&path).unwrap_or(path);
    let mut state = STATE.lock().expect("plugin state");
    if let Some((_, name, version)) = state.loaded.iter().find(|(p, _, _)| *p == path) {
        return Ok((name.clone(), version.clone()));
    }
    // A registry cannot be cloned, so build the next one: every library loaded so far (already in
    // the process, so loading it again only re-reads its descriptor), then the new one.
    let mut next = einheit::mip::plugin::registry();
    for (p, _, _) in &state.loaded {
        next.load(p)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
    }
    let info = next
        .load(&path)
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    state
        .loaded
        .push((path, info.name.clone(), info.version.clone()));
    state.registry = Arc::new(next);
    Ok((info.name, info.version))
}

/// The plugins in the user plugin folder, without loading any: `(name, library, version)` for
/// each (`name` and `version` are `None` for a library copied in by hand without them), and the
/// warnings for what the folder holds but cannot offer.
#[pyfunction]
#[pyo3(name = "_installed_plugins")]
#[allow(clippy::type_complexity)]
pub(crate) fn installed_plugins() -> (Vec<(Option<String>, String, Option<String>)>, Vec<String>) {
    let Some(dir) = discover::plugin_dir() else {
        return (Vec::new(), Vec::new());
    };
    let (found, warnings) = discover::installed(&dir);
    let found = found
        .iter()
        .map(|p| {
            (
                p.name.clone(),
                p.library.display().to_string(),
                p.version().map(str::to_owned),
            )
        })
        .collect();
    (found, warnings)
}

/// Check the plugin list of the project file that applies in the current directory: each plugin
/// it requires must be loaded or installed, at a version its requirement accepts. Returns the
/// reason the project refuses, or `None`. Only the plugin list is read, never the file's solver
/// settings: a script's settings come from its code.
#[pyfunction]
#[pyo3(name = "_check_project")]
pub(crate) fn check_project() -> PyResult<Option<String>> {
    let cwd = std::env::current_dir().map_err(|e| PyValueError::new_err(e.to_string()))?;
    let Some(project) = discover::find_project(&cwd).map_err(PyValueError::new_err)? else {
        return Ok(None);
    };
    let registry = snapshot();
    let (installed, _) = discover::plugin_dir()
        .map(|dir| discover::installed(&dir))
        .unwrap_or_default();
    let file = project.path.display();
    for req in &project.require {
        let loaded = registry
            .plugins()
            .find(|p| p.name == req.plugin)
            .map(|p| Some(p.version.clone()));
        let folder = installed
            .iter()
            .find(|p| p.name.as_deref() == Some(req.plugin.as_str()))
            .map(|p| p.version().map(str::to_owned));
        let wants = req
            .version
            .as_ref()
            .map(|v| format!(" {v}"))
            .unwrap_or_default();
        match loaded.or(folder) {
            None => {
                return Ok(Some(format!(
                    "`{file}` requires the plugin `{}`{wants}, which is not installed; run \
                     `cargo einheit sync` to install it",
                    req.plugin
                )));
            }
            Some(Some(v)) if !req.accepts(&v) => {
                return Ok(Some(format!(
                    "`{file}` requires the plugin `{}`{wants}, and the installed one is {v}; run \
                     `cargo einheit sync` to install the version it requires",
                    req.plugin
                )));
            }
            Some(_) => {}
        }
    }
    Ok(None)
}

fn value_to_py(py: Python<'_>, value: &Value) -> PyResult<Py<PyAny>> {
    Ok(match value {
        Value::Bool(b) => PyBool::new(py, *b).to_owned().into_any().unbind(),
        Value::Int(i) => i.into_pyobject(py)?.into_any().unbind(),
        Value::Float(f) => PyFloat::new(py, *f).into_any().unbind(),
        Value::Str(s) => PyString::new(py, s).into_any().unbind(),
        _ => py.None(),
    })
}

fn kind_name(kind: &SettingKind) -> &'static str {
    match kind {
        SettingKind::Bool => "bool",
        SettingKind::Int => "int",
        SettingKind::Float => "float",
        SettingKind::Str => "str",
        SettingKind::Choice(_) => "choice",
        _ => "other",
    }
}

fn settings_list<'py>(
    py: Python<'py>,
    registry: &Registry,
    item: &str,
) -> PyResult<Bound<'py, PyList>> {
    let settings = PyList::empty(py);
    for spec in registry.settings(item) {
        let s = PyDict::new(py);
        s.set_item("key", &spec.key)?;
        s.set_item("kind", kind_name(&spec.kind))?;
        s.set_item("default", value_to_py(py, &spec.default)?)?;
        s.set_item("help", &spec.help)?;
        if let SettingKind::Choice(choices) = &spec.kind {
            s.set_item("choices", choices.clone())?;
        }
        settings.append(s)?;
    }
    Ok(settings)
}

/// Every plugin in the registry: its name, version and items, each item with its kind and
/// settings, as dicts the `einheit` package turns into `PluginInfo` values.
#[pyfunction]
#[pyo3(name = "_plugins")]
pub(crate) fn plugins(py: Python<'_>) -> PyResult<Py<PyList>> {
    let registry = snapshot();
    let list = PyList::empty(py);
    for info in registry.plugins() {
        let prefix = format!("{}.", info.name);
        let items = PyList::empty(py);
        for (kind, label) in [
            (Kind::Backend, "lp-backend"),
            (Kind::Observer, "observer"),
            (Kind::Controller, "controller"),
            (Kind::DualPricer, "dual-pricer"),
            (Kind::PrimalPricer, "primal-pricer"),
            (Kind::RatioTest, "ratio-test"),
            (Kind::Other(mip::EH_KIND_MIP_BRANCHER), "mip-brancher"),
            (Kind::Other(mip::EH_KIND_MIP_HEURISTIC), "mip-heuristic"),
            (Kind::Other(mip::EH_KIND_MIP_SEPARATOR), "mip-separator"),
            (Kind::Other(mip::EH_KIND_MIP_LAZY), "mip-lazy"),
        ] {
            for name in registry.names(kind) {
                if !name.starts_with(&prefix) {
                    continue;
                }
                let d = PyDict::new(py);
                d.set_item("settings", settings_list(py, &registry, &name)?)?;
                d.set_item("name", name)?;
                d.set_item("kind", label)?;
                items.append(d)?;
            }
        }
        let d = PyDict::new(py);
        d.set_item("name", &info.name)?;
        d.set_item("version", &info.version)?;
        d.set_item("items", items)?;
        list.append(d)?;
    }
    Ok(list.unbind())
}

/// `plugin_settings` as `(item, key, text)` triples, for the MIP search, which checks each against
/// the component its strategy selects.
pub(crate) fn texts(
    plugin_settings: Option<&Bound<'_, PyDict>>,
) -> PyResult<Vec<(String, String, String)>> {
    let mut out = Vec::new();
    let Some(settings) = plugin_settings else {
        return Ok(out);
    };
    for (item, values) in settings.iter() {
        let item: String = item.extract()?;
        let values = values.cast::<PyDict>().map_err(|_| {
            PyTypeError::new_err(format!(
                "plugin_settings[{item:?}] must be a dict of setting values"
            ))
        })?;
        for (key, value) in values.iter() {
            let key: String = key.extract()?;
            let text = setting_text(&item, &key, &value)?;
            out.push((item.clone(), key, text));
        }
    }
    Ok(out)
}

/// One setting's value as the text a settings file would give it.
fn setting_text(item: &str, key: &str, value: &Bound<'_, PyAny>) -> PyResult<String> {
    // `bool` first: a Python `bool` is also an `int`.
    if value.is_instance_of::<PyBool>() {
        Ok(value.extract::<bool>()?.to_string())
    } else if value.is_instance_of::<PyInt>() {
        Ok(value.extract::<i64>()?.to_string())
    } else if value.is_instance_of::<PyFloat>() {
        Ok(format!("{:?}", value.extract::<f64>()?))
    } else if value.is_instance_of::<PyString>() {
        value.extract::<String>()
    } else {
        Err(PyTypeError::new_err(format!(
            "plugin_settings[{item:?}][{key:?}] must be a bool, int, float or str"
        )))
    }
}

/// The per-call settings `plugin_settings` gives: `{item: {key: value}}` by qualified item name,
/// each item starting from its declared defaults. Refused with the key named when an item, key or
/// value is wrong.
pub(crate) fn configs(
    registry: &Registry,
    plugin_settings: Option<&Bound<'_, PyDict>>,
) -> PyResult<BTreeMap<String, PluginConfig>> {
    let mut configs = BTreeMap::new();
    let Some(settings) = plugin_settings else {
        return Ok(configs);
    };
    for (item, values) in settings.iter() {
        let item: String = item.extract()?;
        let values = values.cast::<PyDict>().map_err(|_| {
            PyTypeError::new_err(format!(
                "plugin_settings[{item:?}] must be a dict of setting values"
            ))
        })?;
        let mut texts: Vec<(String, String)> = Vec::with_capacity(values.len());
        for (key, value) in values.iter() {
            let key: String = key.extract()?;
            let text = setting_text(&item, &key, &value)?;
            texts.push((key, text));
        }
        let config = registry
            .item_config(&item, texts.iter().map(|(k, v)| (k.as_str(), v.as_str())))
            .map_err(PyValueError::new_err)?;
        configs.insert(item, config);
    }
    Ok(configs)
}
