//! The host side of the plugin C ABI: loading a plugin library, checking its descriptor, and
//! calling its items. Every `unsafe` block of this crate is here; everything it hands the rest of
//! the crate is a safe type.
//!
//! What is checked when a plugin is added, before any of its code runs past the entry function:
//! the ABI version, the size of the descriptor and of every item, setting and table, that every
//! name is valid UTF-8 in the registry's alphabet, and that every function a kind needs is
//! present. What is checked on every call: the length of every vector a backend returns. The rest
//! is the plugin's contract, and trusting a plugin is the user's decision.
//!
//! Loaded libraries are never unloaded. A Rust library's thread-local destructors would run code
//! that unloading removed, and a plugin's items may outlive the registry that loaded them.

#![allow(unsafe_code)]

use crate::lp::{
    Callbacks, Controller, Model, Observer, Options, Progress, ProgressEvent, ProgressPhase,
    SearchEvent, Solution, SolveInfo, Status, StopReason, VarType,
};
use crate::plugin::config::{SettingKind, SettingSpec, Value};
use crate::plugin::name::{RegistryError, check};
use einheit_plugin_sdk::abi::{
    EH_ABI_MAJOR, EH_ABI_MINOR, EH_CONTINUE, EH_ENTRY_SYMBOL, EH_INVALID, EH_KIND_CONTROLLER,
    EH_KIND_DUAL_PRICER, EH_KIND_LP_BACKEND, EH_KIND_OBSERVER, EH_KIND_PRIMAL_PRICER,
    EH_KIND_RATIO_TEST, EH_NO_ROW, EH_NO_VARIABLE, EH_OK, EH_RATIO_FLIP, EH_RATIO_UNBOUNDED,
    EH_REQUEST_PIVOT_ROW, EH_REQUEST_TAU, EH_STOP, EhConfig, EhConfigEntry, EhControllerTable,
    EhDualPivot, EhDualPricerTable, EhEnteringView, EhEntry, EhError, EhItem, EhLeavingView, EhLp,
    EhLpBackendTable, EhNative, EhObserverTable, EhPlugin, EhPrimalPivot, EhPrimalPricerTable,
    EhProgress, EhRatioTestTable, EhRatioView, EhSearchEvent, EhSettingSpec, EhSolution,
    EhSolutionSink, EhSolveCtx, EhSolveInfo, EhStr, EhValue, size_of,
};
use std::ffi::c_void;
use std::path::Path;
use std::sync::Arc;

/// This binary's identity, as an [`EhNative::token`]: the address of a static only this binary
/// has. A component compiled into it recognizes the address; a loaded library has its own copy of
/// this static at another address.
static TOKEN: u8 = 0;

/// [`TOKEN`]'s address.
pub(crate) fn token() -> *const c_void {
    (&raw const TOKEN).cast()
}

// ---------------------------------------------------------------------------------------------
// Reading a descriptor
// ---------------------------------------------------------------------------------------------

/// The text of `s`, or why it is not text.
///
/// # Safety
/// `s.ptr` points to `s.len` readable bytes, or `s.len` is 0.
unsafe fn text(s: EhStr) -> Result<String, String> {
    if s.len == 0 {
        return Ok(String::new());
    }
    if s.ptr.is_null() {
        return Err("a string with a length but no bytes".to_owned());
    }
    // SAFETY: non-null with `len` readable bytes by the caller's contract.
    let bytes = unsafe { std::slice::from_raw_parts(s.ptr, s.len) };
    std::str::from_utf8(bytes)
        .map(str::to_owned)
        .map_err(|_| "a string that is not UTF-8".to_owned())
}

/// The `len` values at `ptr`; empty for a null pointer with a zero length.
///
/// # Safety
/// When `len` is nonzero, `ptr` points to `len` initialized values valid for `'a`.
unsafe fn array<'a, T>(ptr: *const T, len: usize) -> Result<&'a [T], String> {
    if len == 0 {
        Ok(&[])
    } else if ptr.is_null() {
        Err("an array with a length but no data".to_owned())
    } else {
        // SAFETY: the caller's contract.
        Ok(unsafe { std::slice::from_raw_parts(ptr, len) })
    }
}

/// One item of a plugin, checked.
pub(crate) struct RawItem {
    pub(crate) kind: String,
    pub(crate) name: String,
    data: *const c_void,
    table: *const c_void,
    /// For a backend: the settings tables it reads.
    pub(crate) reads: Vec<String>,
    /// The settings the item declares.
    pub(crate) settings: Vec<SettingSpec>,
}

impl RawItem {
    /// The item's function table.
    pub(crate) fn table(&self) -> *const c_void {
        self.table
    }
}

// SAFETY: an item's data and table are immutable for the life of the process (libraries are never
// unloaded, and an in-process descriptor is built once into a static). The plugin's contract makes
// its functions callable from any thread: observers and controllers concurrently, a backend's
// state from one thread at a time, which `Backend` enforces with `&mut self`.
unsafe impl Send for RawItem {}
// SAFETY: as above.
unsafe impl Sync for RawItem {}

/// A plugin's descriptor, checked and copied out of the plugin's memory.
pub(crate) struct RawPlugin {
    pub(crate) name: String,
    pub(crate) version: String,
    pub(crate) items: Vec<RawItem>,
}

fn invalid(plugin: &str, reason: impl Into<String>) -> RegistryError {
    RegistryError::InvalidPlugin {
        plugin: plugin.to_owned(),
        reason: reason.into(),
    }
}

/// The value `v` holds, as a setting of `kind` expects it.
///
/// # Safety
/// `v.string` is a valid [`EhStr`].
unsafe fn value_of(v: &EhValue, kind: &SettingKind) -> Result<Value, String> {
    use einheit_plugin_sdk::abi::{EH_VALUE_BOOL, EH_VALUE_FLOAT, EH_VALUE_INT, EH_VALUE_STR};
    let value = match v.kind {
        EH_VALUE_BOOL => Value::Bool(v.boolean != 0),
        EH_VALUE_INT => Value::Int(v.int),
        EH_VALUE_FLOAT if v.float.is_finite() => Value::Float(v.float),
        // SAFETY: the caller's contract.
        EH_VALUE_STR => Value::Str(unsafe { text(v.string) }?),
        _ => return Err("a default of an unknown type".to_owned()),
    };
    let fits = matches!(
        (kind, &value),
        (SettingKind::Bool, Value::Bool(_))
            | (SettingKind::Int, Value::Int(_))
            | (SettingKind::Float, Value::Float(_) | Value::Int(_))
            | (SettingKind::Str, Value::Str(_))
    ) || matches!((kind, &value), (SettingKind::Choice(c), Value::Str(s)) if c.contains(s));
    if fits {
        Ok(value)
    } else {
        Err("a default that does not fit its setting".to_owned())
    }
}

/// Check the descriptor `entry` returns and copy it out.
///
/// # Safety
/// `entry` is a plugin's entry function: it returns null or a descriptor that stays valid while
/// its library is loaded.
unsafe fn read(entry: EhEntry, origin: &str) -> Result<RawPlugin, RegistryError> {
    // SAFETY: the caller's contract.
    let ptr = unsafe { entry() };
    // SAFETY: the entry function's descriptor, valid while its library is loaded.
    unsafe { read_descriptor(ptr, origin) }
}

/// Check the descriptor at `ptr` and copy it out.
///
/// # Safety
/// `ptr` is null or a descriptor that stays valid while its library is loaded.
unsafe fn read_descriptor(ptr: *const EhPlugin, origin: &str) -> Result<RawPlugin, RegistryError> {
    if ptr.is_null() {
        return Err(invalid(origin, "the entry function returned no descriptor"));
    }
    // SAFETY: non-null and valid by the caller's contract.
    let d: &EhPlugin = unsafe { &*ptr };
    if d.size < size_of::<EhPlugin>() {
        return Err(invalid(origin, "its descriptor is smaller than this ABI's"));
    }
    if d.abi_major != EH_ABI_MAJOR || (EH_ABI_MAJOR == 0 && d.abi_minor != EH_ABI_MINOR) {
        return Err(invalid(
            origin,
            format!(
                "it was built for plugin ABI {}.{}, and this einheit reads {EH_ABI_MAJOR}.{EH_ABI_MINOR}",
                d.abi_major, d.abi_minor
            ),
        ));
    }
    // SAFETY: the descriptor's strings are valid while the library is loaded.
    let name = unsafe { text(d.name) }.map_err(|e| invalid(origin, format!("its name is {e}")))?;
    check(&name)?;
    // SAFETY: as above.
    let version =
        unsafe { text(d.version) }.map_err(|e| invalid(&name, format!("its version is {e}")))?;

    // SAFETY: `items` holds `n_items` items.
    let raw_items = unsafe { array(d.items, d.n_items) }.map_err(|e| invalid(&name, e))?;
    let mut items = Vec::with_capacity(raw_items.len());
    for item in raw_items {
        // SAFETY: each item's strings and table are valid while the library is loaded.
        items.push(unsafe { item_of(item) }.map_err(|e| invalid(&name, e))?);
    }
    Ok(RawPlugin {
        name,
        version,
        items,
    })
}

/// # Safety
/// `spec`'s strings and choices are valid.
unsafe fn setting_of(spec: &EhSettingSpec) -> Result<SettingSpec, String> {
    use einheit_plugin_sdk::abi::{
        EH_VALUE_BOOL, EH_VALUE_CHOICE, EH_VALUE_FLOAT, EH_VALUE_INT, EH_VALUE_STR,
    };
    if spec.size < size_of::<EhSettingSpec>() {
        return Err("a setting is smaller than this ABI's".to_owned());
    }
    // SAFETY: the caller's contract.
    let key = unsafe { text(spec.key) }?;
    check(&key).map_err(|e| e.to_string())?;
    // SAFETY: the caller's contract.
    let help = unsafe { text(spec.help) }?;
    let kind = match spec.kind {
        EH_VALUE_BOOL => SettingKind::Bool,
        EH_VALUE_INT => SettingKind::Int,
        EH_VALUE_FLOAT => SettingKind::Float,
        EH_VALUE_STR => SettingKind::Str,
        EH_VALUE_CHOICE => {
            // SAFETY: `choices` holds `n_choices` strings.
            let list = unsafe { array(spec.choices, spec.n_choices) }?;
            let mut choices = Vec::with_capacity(list.len());
            for c in list {
                // SAFETY: the caller's contract.
                choices.push(unsafe { text(*c) }?);
            }
            SettingKind::Choice(choices)
        }
        _ => return Err(format!("the setting `{key}` has an unknown type")),
    };
    // SAFETY: the caller's contract.
    let default = unsafe { value_of(&spec.default_value, &kind) }
        .map_err(|e| format!("the setting `{key}` has {e}"))?;
    Ok(SettingSpec {
        key,
        help,
        kind,
        default,
    })
}

/// # Safety
/// `item`'s strings and table are valid.
unsafe fn item_of(item: &EhItem) -> Result<RawItem, String> {
    if item.size < size_of::<EhItem>() {
        return Err("an item is smaller than this ABI's".to_owned());
    }
    // SAFETY: the caller's contract.
    let kind = unsafe { text(item.kind) }?;
    // SAFETY: the caller's contract.
    let name = unsafe { text(item.name) }?;
    check(&name).map_err(|e| e.to_string())?;
    if item.table.is_null() {
        return Err(format!("the item `{name}` has no function table"));
    }
    let what = |missing: &str| format!("the {kind} `{name}` has no `{missing}` function");
    let mut reads = Vec::new();
    match kind.as_str() {
        EH_KIND_LP_BACKEND => {
            // SAFETY: the table of a backend item is an `EhLpBackendTable`; its size is checked
            // before any field past `size` is read.
            let t = unsafe { &*item.table.cast::<EhLpBackendTable>() };
            if t.size < size_of::<EhLpBackendTable>() {
                return Err(format!(
                    "the backend `{name}`'s table is smaller than this ABI's"
                ));
            }
            if t.create.is_none() || t.destroy.is_none() {
                return Err(what("create"));
            }
            if t.solve.is_none() {
                return Err(what("solve"));
            }
            // SAFETY: `reads` holds `n_reads` strings.
            for r in unsafe { array(t.reads, t.n_reads) }? {
                // SAFETY: the caller's contract.
                reads.push(unsafe { text(*r) }?);
            }
        }
        EH_KIND_OBSERVER => {
            // SAFETY: the table of an observer item is an `EhObserverTable`, size checked first.
            let t = unsafe { &*item.table.cast::<EhObserverTable>() };
            if t.size < size_of::<EhObserverTable>() {
                return Err(format!(
                    "the observer `{name}`'s table is smaller than this ABI's"
                ));
            }
            if t.create.is_none() || t.destroy.is_none() {
                return Err(what("create"));
            }
        }
        EH_KIND_CONTROLLER => {
            // SAFETY: the table of a controller item is an `EhControllerTable`, size checked
            // first.
            let t = unsafe { &*item.table.cast::<EhControllerTable>() };
            if t.size < size_of::<EhControllerTable>() {
                return Err(format!(
                    "the controller `{name}`'s table is smaller than this ABI's"
                ));
            }
            if t.create.is_none() || t.destroy.is_none() {
                return Err(what("create"));
            }
        }
        EH_KIND_DUAL_PRICER => {
            // SAFETY: the table of a dual pricer item is an `EhDualPricerTable`, size checked
            // first.
            let t = unsafe { &*item.table.cast::<EhDualPricerTable>() };
            if t.size < size_of::<EhDualPricerTable>() {
                return Err(format!(
                    "the dual pricer `{name}`'s table is smaller than this ABI's"
                ));
            }
            if t.create.is_none() || t.destroy.is_none() {
                return Err(what("create"));
            }
            if t.choose.is_none() {
                return Err(what("choose"));
            }
        }
        EH_KIND_PRIMAL_PRICER => {
            // SAFETY: the table of a primal pricer item is an `EhPrimalPricerTable`, size checked
            // first.
            let t = unsafe { &*item.table.cast::<EhPrimalPricerTable>() };
            if t.size < size_of::<EhPrimalPricerTable>() {
                return Err(format!(
                    "the primal pricer `{name}`'s table is smaller than this ABI's"
                ));
            }
            if t.create.is_none() || t.destroy.is_none() {
                return Err(what("create"));
            }
            if t.choose.is_none() {
                return Err(what("choose"));
            }
        }
        EH_KIND_RATIO_TEST => {
            // SAFETY: the table of a ratio test item is an `EhRatioTestTable`, size checked first.
            let t = unsafe { &*item.table.cast::<EhRatioTestTable>() };
            if t.size < size_of::<EhRatioTestTable>() {
                return Err(format!(
                    "the ratio test `{name}`'s table is smaller than this ABI's"
                ));
            }
            if t.create.is_none() || t.destroy.is_none() {
                return Err(what("create"));
            }
            if t.choose.is_none() {
                return Err(what("choose"));
            }
        }
        // A kind this einheit does not call yet: kept, listed, never called.
        _ => {}
    }
    // SAFETY: `settings` holds `n_settings` specs, valid while the library is loaded.
    let specs = unsafe { array(item.settings, item.n_settings) }?;
    let mut settings = Vec::with_capacity(specs.len());
    for spec in specs {
        // SAFETY: each spec's strings and choices are valid while the library is loaded.
        settings.push(unsafe { setting_of(spec) }.map_err(|e| format!("the item `{name}`: {e}"))?);
    }
    Ok(RawItem {
        kind,
        name,
        data: item.data,
        table: item.table,
        reads,
        settings,
    })
}

/// The checked descriptor of a plugin compiled into this program.
pub(crate) fn read_entry(
    entry: einheit_plugin_sdk::Entry,
    origin: &str,
) -> Result<RawPlugin, RegistryError> {
    // SAFETY: an `Entry` is made only by the SDK's `plugin_entry!`, whose function returns a
    // descriptor the SDK built into a static that lives for the process.
    unsafe { read(entry.function(), origin) }
}

/// The checked descriptor of a plugin this program built at run time.
pub(crate) fn read_built(plugin: einheit_plugin_sdk::Plugin) -> Result<RawPlugin, RegistryError> {
    let ptr = einheit_plugin_sdk::__private::leak(plugin);
    // SAFETY: the SDK built the descriptor and leaked it, so it lives for the process.
    unsafe { read_descriptor(ptr, "a plugin built in this program") }
}

/// Load the plugin library at `path` and read its checked descriptor. The library stays loaded
/// for the rest of the process.
pub(crate) fn load(path: &Path) -> Result<RawPlugin, RegistryError> {
    let entry = open(path)?;
    // SAFETY: `open` returned the library's `einheit_plugin_entry`, which the ABI makes a function
    // returning a descriptor valid while the library is loaded; it is never unloaded.
    unsafe { read(entry, &path.display().to_string()) }
}

/// An error and every cause under it, joined with `: `. The dynamic loader's own reason (a missing
/// dependency, a file that is not a library) is a cause of the loader error, not its message.
fn with_causes(e: &dyn std::error::Error) -> String {
    let mut text = e.to_string();
    let mut cause = e.source();
    while let Some(c) = cause {
        text.push_str(": ");
        text.push_str(&c.to_string());
        cause = c.source();
    }
    text
}

/// The entry function of the plugin library at `path`. The library stays loaded for the rest of
/// the process.
fn open(path: &Path) -> Result<EhEntry, RegistryError> {
    let fail = |reason: String| RegistryError::Load {
        path: path.display().to_string(),
        reason,
    };
    // SAFETY: loading a library runs its initialisers. Loading a plugin is the user's decision to
    // trust it (the registry's contract); the path is the one the user named.
    let library = unsafe { libloading::Library::new(path) }.map_err(|e| fail(with_causes(&e)))?;
    let symbol = format!("{EH_ENTRY_SYMBOL}\0");
    // SAFETY: the symbol a plugin exports under this name has the type `EhEntry` (the ABI's
    // contract). The library is leaked just below, so the function stays valid.
    let entry: EhEntry = unsafe { library.get::<EhEntry>(symbol.as_bytes()) }
        .map(|s| *s)
        .map_err(|e| {
            fail(format!(
                "no `{EH_ENTRY_SYMBOL}` function: {}",
                with_causes(&e)
            ))
        })?;
    // Never unloaded: see the module documentation.
    std::mem::forget(library);
    Ok(entry)
}

// ---------------------------------------------------------------------------------------------
// Creating items
// ---------------------------------------------------------------------------------------------

/// An item's settings as its `create` receives them, with the memory they point into.
struct ConfigView {
    _keys: Vec<String>,
    _strings: Vec<String>,
    entries: Vec<EhConfigEntry>,
}

impl ConfigView {
    fn new(config: &crate::plugin::config::PluginConfig) -> Self {
        use einheit_plugin_sdk::abi::{EH_VALUE_BOOL, EH_VALUE_FLOAT, EH_VALUE_INT, EH_VALUE_STR};
        let keys: Vec<String> = config.iter().map(|(k, _)| k.to_owned()).collect();
        let strings: Vec<String> = config
            .iter()
            .map(|(_, v)| match v {
                Value::Str(s) => s.clone(),
                _ => String::new(),
            })
            .collect();
        let entries = config
            .iter()
            .zip(keys.iter().zip(&strings))
            .map(|((_, v), (k, s))| {
                let mut value = EhValue {
                    kind: EH_VALUE_BOOL,
                    boolean: 0,
                    int: 0,
                    float: 0.0,
                    string: EhStr::EMPTY,
                };
                match v {
                    Value::Bool(b) => value.boolean = u8::from(*b),
                    Value::Int(i) => {
                        value.kind = EH_VALUE_INT;
                        value.int = *i;
                    }
                    Value::Float(f) => {
                        value.kind = EH_VALUE_FLOAT;
                        value.float = *f;
                    }
                    Value::Str(_) => {
                        value.kind = EH_VALUE_STR;
                        value.string = EhStr::new(s);
                    }
                }
                EhConfigEntry {
                    key: EhStr::new(k),
                    value,
                }
            })
            .collect();
        Self {
            _keys: keys,
            _strings: strings,
            entries,
        }
    }

    fn raw(&self) -> EhConfig {
        EhConfig {
            entries: self.entries.as_ptr(),
            len: self.entries.len(),
        }
    }
}

/// Where a plugin reports an error; it copies the message out.
struct ErrorSlot(Option<String>);

unsafe extern "C" fn set_error(host: *mut c_void, message: EhStr) {
    // SAFETY: `host` is the `ErrorSlot` this call's `EhError` was made for, and the message is
    // valid for the call.
    let slot = unsafe { &mut *host.cast::<ErrorSlot>() };
    // SAFETY: as above.
    slot.0 = Some(unsafe { text(message) }.unwrap_or_else(|e| format!("({e})")));
}

impl ErrorSlot {
    fn sink(&mut self) -> EhError {
        EhError {
            host: std::ptr::from_mut(self).cast(),
            set: Some(set_error),
        }
    }

    fn message(self, fallback: &str) -> String {
        self.0.unwrap_or_else(|| fallback.to_owned())
    }
}

/// Create the item's state with `config`.
///
/// # Safety
/// `create` is the item's `create` function and `data` its data.
unsafe fn create(
    create: Option<einheit_plugin_sdk::abi::EhCreate>,
    data: *const c_void,
    config: &crate::plugin::config::PluginConfig,
    qualified: &str,
) -> Result<*mut c_void, RegistryError> {
    let create = create.expect("checked at load");
    let view = ConfigView::new(config);
    let raw = view.raw();
    let mut state: *mut c_void = std::ptr::null_mut();
    let mut slot = ErrorSlot(None);
    let mut error = slot.sink();
    // SAFETY: the item's own function and data; every pointer passed lives across the call.
    let status = unsafe { create(data, &raw, &mut state, &mut error) };
    if status != EH_OK || state.is_null() {
        return Err(RegistryError::Create {
            name: qualified.to_owned(),
            reason: slot.message("the plugin gave no reason"),
        });
    }
    Ok(state)
}

impl crate::plugin::ForeignItem {
    /// Create the item's state with its settings through `create`, the `create` function of its
    /// table.
    ///
    /// # Errors
    /// [`RegistryError::Create`] with the plugin's reason when `create` fails, returns no state,
    /// or is absent.
    ///
    /// # Safety
    /// `create` is the `create` function of this item's table.
    #[doc(hidden)]
    pub unsafe fn create(
        &self,
        create_fn: Option<einheit_plugin_sdk::abi::EhCreate>,
    ) -> Result<*mut c_void, RegistryError> {
        if create_fn.is_none() {
            return Err(RegistryError::Create {
                name: self.name.clone(),
                reason: "its table has no `create` function".to_owned(),
            });
        }
        // SAFETY: the item's own `create` and data, by the caller's contract.
        unsafe { create(create_fn, self.item.data, &self.config, &self.name) }
    }
}

/// An observer from a plugin, as einheit's [`Observer`].
pub(crate) struct AbiObserver {
    table: &'static EhObserverTable,
    state: *mut c_void,
}

// SAFETY: the observer contract makes every event callable from several threads at once.
unsafe impl Send for AbiObserver {}
// SAFETY: as above.
unsafe impl Sync for AbiObserver {}

impl Drop for AbiObserver {
    fn drop(&mut self) {
        if let Some(destroy) = self.table.destroy {
            // SAFETY: the state this observer created; freed once, here.
            unsafe { destroy(self.state) };
        }
    }
}

/// Build the observer `item` with `config`.
pub(crate) fn observer(
    item: &RawItem,
    config: &crate::plugin::config::PluginConfig,
    qualified: &str,
) -> Result<Arc<dyn Observer>, RegistryError> {
    // SAFETY: an observer item's table is an `EhObserverTable`, checked at load, and lives for the
    // process.
    let table: &'static EhObserverTable = unsafe { &*item.table.cast::<EhObserverTable>() };
    // SAFETY: the item's own `create` and data.
    let state = unsafe { create(table.create, item.data, config, qualified) }?;
    Ok(Arc::new(AbiObserver { table, state }))
}

fn phase_code(p: ProgressPhase) -> u32 {
    use einheit_plugin_sdk::abi::{
        EH_PHASE_CLEANUP, EH_PHASE_DUAL_1, EH_PHASE_DUAL_2, EH_PHASE_OTHER, EH_PHASE_PRIMAL_1,
        EH_PHASE_PRIMAL_2,
    };
    match p {
        ProgressPhase::PrimalPhase1 => EH_PHASE_PRIMAL_1,
        ProgressPhase::PrimalPhase2 => EH_PHASE_PRIMAL_2,
        ProgressPhase::DualPhase1 => EH_PHASE_DUAL_1,
        ProgressPhase::DualPhase2 => EH_PHASE_DUAL_2,
        ProgressPhase::Cleanup => EH_PHASE_CLEANUP,
        _ => EH_PHASE_OTHER,
    }
}

fn progress_raw(p: &Progress) -> EhProgress {
    use einheit_plugin_sdk::abi::{
        EH_EVENT_PERIODIC, EH_EVENT_PHASE_END, EH_EVENT_REFACTORIZATION,
    };
    EhProgress {
        size: size_of::<EhProgress>(),
        phase: phase_code(p.phase),
        event: match p.event {
            ProgressEvent::Refactorization => EH_EVENT_REFACTORIZATION,
            ProgressEvent::PhaseEnd => EH_EVENT_PHASE_END,
            _ => EH_EVENT_PERIODIC,
        },
        iterations: p.iters,
        objective: p.objective,
        primal_infeasibility: p.primal_infeasibility,
        dual_infeasibility: p.dual_infeasibility,
        elapsed: p.elapsed.as_secs_f64(),
    }
}

fn progress_of(p: &EhProgress) -> Progress {
    use einheit_plugin_sdk::abi::{
        EH_EVENT_PHASE_END, EH_EVENT_REFACTORIZATION, EH_PHASE_CLEANUP, EH_PHASE_DUAL_1,
        EH_PHASE_DUAL_2, EH_PHASE_PRIMAL_1, EH_PHASE_PRIMAL_2,
    };
    Progress {
        phase: match p.phase {
            EH_PHASE_PRIMAL_1 => ProgressPhase::PrimalPhase1,
            EH_PHASE_PRIMAL_2 => ProgressPhase::PrimalPhase2,
            EH_PHASE_DUAL_1 => ProgressPhase::DualPhase1,
            EH_PHASE_DUAL_2 => ProgressPhase::DualPhase2,
            EH_PHASE_CLEANUP => ProgressPhase::Cleanup,
            _ => ProgressPhase::Backend,
        },
        event: match p.event {
            EH_EVENT_REFACTORIZATION => ProgressEvent::Refactorization,
            EH_EVENT_PHASE_END => ProgressEvent::PhaseEnd,
            _ => ProgressEvent::Periodic,
        },
        iters: p.iterations,
        objective: p.objective,
        primal_infeasibility: p.primal_infeasibility,
        dual_infeasibility: p.dual_infeasibility,
        elapsed: std::time::Duration::try_from_secs_f64(p.elapsed).unwrap_or_default(),
    }
}

fn search_raw(e: &SearchEvent) -> EhSearchEvent {
    EhSearchEvent {
        size: size_of::<EhSearchEvent>(),
        nodes: e.nodes,
        frontier: e.frontier,
        has_incumbent: u8::from(e.incumbent.is_some()),
        incumbent: e.incumbent.unwrap_or(f64::NAN),
        has_dual_bound: u8::from(e.dual_bound.is_some()),
        dual_bound: e.dual_bound.unwrap_or(f64::NAN),
        has_gap: u8::from(e.gap.is_some()),
        gap: e.gap.unwrap_or(f64::NAN),
        lp_iterations: e.lp_iters,
        elapsed: e.elapsed,
    }
}

fn status_code(status: Status) -> u32 {
    use einheit_plugin_sdk::abi::{
        EH_STATUS_INFEASIBLE, EH_STATUS_OPTIMAL, EH_STATUS_STOPPED, EH_STATUS_UNBOUNDED,
    };
    match status {
        Status::Optimal => EH_STATUS_OPTIMAL,
        Status::Infeasible => EH_STATUS_INFEASIBLE,
        Status::Unbounded => EH_STATUS_UNBOUNDED,
        Status::IterationLimit => EH_STATUS_STOPPED,
    }
}

fn stop_code(stop: StopReason) -> u32 {
    use einheit_plugin_sdk::abi::{
        EH_STOP_CONCLUDED, EH_STOP_CONTROLLER, EH_STOP_ITERATION_LIMIT, EH_STOP_NUMERICAL,
        EH_STOP_OTHER, EH_STOP_TIME_LIMIT,
    };
    match stop {
        StopReason::Concluded => EH_STOP_CONCLUDED,
        StopReason::IterationCap => EH_STOP_ITERATION_LIMIT,
        StopReason::TimeLimit => EH_STOP_TIME_LIMIT,
        StopReason::Stopped => EH_STOP_CONTROLLER,
        StopReason::SingularBasis | StopReason::InfeasiblePoint | StopReason::RefactorChurn => {
            EH_STOP_NUMERICAL
        }
        _ => EH_STOP_OTHER,
    }
}

impl Observer for AbiObserver {
    fn on_solve_start(&self, info: &SolveInfo<'_>) {
        if let Some(f) = self.table.on_solve_start {
            let raw = EhSolveInfo {
                size: size_of::<EhSolveInfo>(),
                backend: EhStr::new(info.backend),
                rows: info.rows,
                cols: info.cols,
                nonzeros: info.nonzeros,
            };
            // SAFETY: the observer's own function and state; `raw` lives across the call.
            unsafe { f(self.state, &raw) };
        }
    }

    fn on_progress(&self, progress: &Progress) {
        if let Some(f) = self.table.on_progress {
            let raw = progress_raw(progress);
            // SAFETY: as above.
            unsafe { f(self.state, &raw) };
        }
    }

    fn on_solve_end(&self, solution: &Solution) {
        if let Some(f) = self.table.on_solve_end {
            let raw = EhSolution {
                size: size_of::<EhSolution>(),
                status: status_code(solution.status),
                stop_reason: stop_code(solution.stop_reason),
                objective: solution.objective,
                x: solution.x.as_ptr(),
                n_x: solution.x.len(),
                row_duals: solution.row_duals.as_ptr(),
                n_row_duals: solution.row_duals.len(),
                iterations: solution.iters,
                native: EhNative {
                    token: token(),
                    value: std::ptr::from_ref(solution).cast(),
                },
            };
            // SAFETY: as above; the solution outlives the call.
            unsafe { f(self.state, &raw) };
        }
    }

    fn on_root(&self, event: &SearchEvent) {
        self.search(self.table.on_root, event);
    }

    fn on_incumbent(&self, event: &SearchEvent) {
        self.search(self.table.on_incumbent, event);
    }

    fn on_nodes(&self, event: &SearchEvent) {
        self.search(self.table.on_nodes, event);
    }

    fn on_search_end(&self, event: &SearchEvent) {
        self.search(self.table.on_search_end, event);
    }
}

type SearchFn = unsafe extern "C" fn(*mut c_void, *const EhSearchEvent);

impl AbiObserver {
    fn search(&self, f: Option<SearchFn>, event: &SearchEvent) {
        if let Some(f) = f {
            let raw = search_raw(event);
            // SAFETY: the observer's own function and state; `raw` lives across the call.
            unsafe { f(self.state, &raw) };
        }
    }
}

/// A controller from a plugin, as einheit's [`Controller`].
pub(crate) struct AbiController {
    table: &'static EhControllerTable,
    state: *mut c_void,
    name: String,
}

// SAFETY: the controller contract makes every poll callable from several threads at once.
unsafe impl Send for AbiController {}
// SAFETY: as above.
unsafe impl Sync for AbiController {}

impl Drop for AbiController {
    fn drop(&mut self) {
        if let Some(destroy) = self.table.destroy {
            // SAFETY: the state this controller created; freed once, here.
            unsafe { destroy(self.state) };
        }
    }
}

/// Build the controller `item` with `config`; it reports itself as `qualified`.
pub(crate) fn controller(
    item: &RawItem,
    config: &crate::plugin::config::PluginConfig,
    qualified: &str,
) -> Result<Arc<dyn Controller>, RegistryError> {
    // SAFETY: a controller item's table is an `EhControllerTable`, checked at load.
    let table: &'static EhControllerTable = unsafe { &*item.table.cast::<EhControllerTable>() };
    // SAFETY: the item's own `create` and data.
    let state = unsafe { create(table.create, item.data, config, qualified) }?;
    Ok(Arc::new(AbiController {
        table,
        state,
        name: qualified.to_owned(),
    }))
}

impl Controller for AbiController {
    fn name(&self) -> &str {
        &self.name
    }

    fn poll(&self, progress: &Progress) -> crate::lp::Control {
        let Some(f) = self.table.poll else {
            return crate::lp::Control::Continue;
        };
        let raw = progress_raw(progress);
        // SAFETY: the controller's own function and state; `raw` lives across the call.
        if unsafe { f(self.state, &raw) } == EH_STOP {
            crate::lp::Control::Stop
        } else {
            crate::lp::Control::Continue
        }
    }

    fn poll_search(&self, event: &SearchEvent) -> crate::lp::Control {
        let Some(f) = self.table.poll_search else {
            return crate::lp::Control::Continue;
        };
        let raw = search_raw(event);
        // SAFETY: as above.
        if unsafe { f(self.state, &raw) } == EH_STOP {
            crate::lp::Control::Stop
        } else {
            crate::lp::Control::Continue
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Solving on a backend
// ---------------------------------------------------------------------------------------------

/// What a backend wrote through its sink.
struct SinkState {
    n_rows: usize,
    n_cols: usize,
    status: Option<(u32, u32)>,
    objective: f64,
    x: Vec<f64>,
    row_duals: Vec<f64>,
    iterations: u64,
    native: Option<Box<Solution>>,
}

unsafe extern "C" fn sink_status(host: *mut c_void, status: u32, stop: u32) {
    // SAFETY: `host` is this solve's `SinkState`, used by no one else during the call.
    let s = unsafe { &mut *host.cast::<SinkState>() };
    s.status = Some((status, stop));
}

unsafe extern "C" fn sink_objective(host: *mut c_void, objective: f64) {
    // SAFETY: as above.
    unsafe { &mut *host.cast::<SinkState>() }.objective = objective;
}

unsafe extern "C" fn sink_x(host: *mut c_void, x: *const f64, len: usize) -> i32 {
    // SAFETY: as above.
    let s = unsafe { &mut *host.cast::<SinkState>() };
    if len != s.n_cols {
        return EH_INVALID;
    }
    // SAFETY: the backend passes `len` values valid for the call.
    match unsafe { array(x, len) } {
        Ok(values) if values.iter().all(|v| v.is_finite()) => {
            s.x = values.to_vec();
            EH_OK
        }
        Ok(_) => EH_INVALID,
        Err(_) => EH_INVALID,
    }
}

unsafe extern "C" fn sink_duals(host: *mut c_void, duals: *const f64, len: usize) -> i32 {
    // SAFETY: as above.
    let s = unsafe { &mut *host.cast::<SinkState>() };
    if len != s.n_rows {
        return EH_INVALID;
    }
    // SAFETY: the backend passes `len` values valid for the call.
    match unsafe { array(duals, len) } {
        Ok(values) if values.iter().all(|v| v.is_finite()) => {
            s.row_duals = values.to_vec();
            EH_OK
        }
        Ok(_) => EH_INVALID,
        Err(_) => EH_INVALID,
    }
}

unsafe extern "C" fn sink_iterations(host: *mut c_void, iterations: u64) {
    // SAFETY: as above.
    unsafe { &mut *host.cast::<SinkState>() }.iterations = iterations;
}

unsafe extern "C" fn sink_native(host: *mut c_void, solution: *mut c_void) {
    if solution.is_null() {
        return;
    }
    // SAFETY: as above.
    let s = unsafe { &mut *host.cast::<SinkState>() };
    // SAFETY: only a component of this binary calls this, after matching the sink's token, and it
    // passes a `Box<Solution>` it turned into a raw pointer: ownership moves here.
    s.native = Some(unsafe { Box::from_raw(solution.cast::<Solution>()) });
}

/// What `report` needs: the run's callbacks, and the controller that stopped the solve.
struct ReportState<'a> {
    callbacks: &'a Callbacks,
    stopped_by: Option<String>,
}

unsafe extern "C" fn report_progress(host: *mut c_void, progress: *const EhProgress) -> u32 {
    // SAFETY: `host` is this solve's `ReportState`; the backend uses its state from one thread.
    let r = unsafe { &mut *host.cast::<ReportState<'_>>() };
    if progress.is_null() {
        return EH_CONTINUE;
    }
    // SAFETY: non-null and valid for the call; the size is checked before the fields are read.
    let p = unsafe { &*progress };
    if p.size < size_of::<EhProgress>() {
        return EH_CONTINUE;
    }
    match r.callbacks.report_progress(&progress_of(p)) {
        Some(name) => {
            r.stopped_by.get_or_insert(name);
            EH_STOP
        }
        None => EH_CONTINUE,
    }
}

/// Calls `f` with the model as the ABI hands it to a component. The pointers in the view are valid
/// while `f` runs. The native value is `lp` itself, under this crate's token.
///
/// The ABI gives `col_type` `n_cols` entries. A `Model` may leave its `col_type` empty to mean that
/// every column is continuous; such a model is handed over with an all-continuous array built for
/// the call, so a component never reads `n_cols` entries through the empty vector's pointer.
pub fn with_lp_raw<R>(lp: &Model, f: impl FnOnce(&EhLp) -> R) -> R {
    let n = lp.num_cols();
    if lp.col_type.len() == n {
        return f(&lp_raw(lp, &lp.col_type));
    }
    let col_type: Vec<VarType> = (0..n)
        .map(|j| lp.col_type.get(j).copied().unwrap_or(VarType::Continuous))
        .collect();
    f(&lp_raw(lp, &col_type))
}

/// The view [`with_lp_raw`] hands out, with `col_type` as its column types (`n_cols` entries).
fn lp_raw(lp: &Model, col_type: &[VarType]) -> EhLp {
    // `VarType` is `repr(u8)` with the ABI's column-type codes, so its array is the codes.
    const _: () = assert!(VarType::Binary as u8 == einheit_plugin_sdk::abi::EH_COL_BINARY);
    debug_assert_eq!(col_type.len(), lp.num_cols());
    EhLp {
        size: size_of::<EhLp>(),
        name: EhStr::new(&lp.name),
        sense: match lp.sense {
            crate::lp::Sense::Minimize => einheit_plugin_sdk::abi::EH_MINIMIZE,
            crate::lp::Sense::Maximize => einheit_plugin_sdk::abi::EH_MAXIMIZE,
        },
        n_rows: lp.num_rows(),
        n_cols: lp.num_cols(),
        nnz: lp.nnz(),
        obj_offset: lp.obj_offset,
        obj: lp.obj.as_ptr(),
        col_ptr: lp.col_ptr.as_ptr(),
        row_idx: lp.row_idx.as_ptr(),
        val: lp.val.as_ptr(),
        col_lower: lp.col_lower.as_ptr(),
        col_upper: lp.col_upper.as_ptr(),
        row_lower: lp.row_lower.as_ptr(),
        row_upper: lp.row_upper.as_ptr(),
        col_type: col_type.as_ptr().cast::<u8>(),
        native: EhNative {
            token: token(),
            value: std::ptr::from_ref(lp).cast(),
        },
    }
}

/// Solve `lp` on the backend `item`, created with `config`, under `options`.
pub(crate) fn solve(
    item: &RawItem,
    config: &crate::plugin::config::PluginConfig,
    qualified: &str,
    lp: &Model,
    options: &Options,
    threads: usize,
) -> Result<Solution, RegistryError> {
    // SAFETY: a backend item's table is an `EhLpBackendTable`, checked at load.
    let table: &'static EhLpBackendTable = unsafe { &*item.table.cast::<EhLpBackendTable>() };
    // SAFETY: the item's own `create` and data.
    let state = unsafe { create(table.create, item.data, config, qualified) }?;
    let mut report = ReportState {
        callbacks: &options.callbacks,
        stopped_by: None,
    };
    let ctx = EhSolveCtx {
        size: size_of::<EhSolveCtx>(),
        threads: threads.max(1),
        time_limit: options.time_limit.unwrap_or(f64::INFINITY),
        iteration_limit: options.max_iters,
        host: std::ptr::from_mut(&mut report).cast(),
        report: Some(report_progress),
        native: EhNative {
            token: token(),
            value: std::ptr::from_ref(options).cast(),
        },
    };
    let mut sink_state = SinkState {
        n_rows: lp.num_rows(),
        n_cols: lp.num_cols(),
        status: None,
        objective: f64::NAN,
        x: Vec::new(),
        row_duals: Vec::new(),
        iterations: 0,
        native: None,
    };
    let mut sink = EhSolutionSink {
        size: size_of::<EhSolutionSink>(),
        host: std::ptr::from_mut(&mut sink_state).cast(),
        token: token(),
        set_status: Some(sink_status),
        set_objective: Some(sink_objective),
        set_x: Some(sink_x),
        set_row_duals: Some(sink_duals),
        set_iterations: Some(sink_iterations),
        put_native: Some(sink_native),
    };
    let mut slot = ErrorSlot(None);
    let mut error = slot.sink();
    let solve = table.solve.expect("checked at load");
    // SAFETY: the backend's own function and the state it created; every pointer passed lives
    // across the call, and nothing else uses the state.
    let status = with_lp_raw(lp, |raw_lp| unsafe {
        solve(state, raw_lp, &ctx, &mut sink, &mut error)
    });
    if let Some(destroy) = table.destroy {
        // SAFETY: the state created above; freed once, here.
        unsafe { destroy(state) };
    }
    if status != EH_OK {
        return Err(RegistryError::Solve {
            backend: qualified.to_owned(),
            reason: slot.message("the backend gave no reason"),
        });
    }
    if let Some(native) = sink_state.native {
        return Ok(*native);
    }
    finish(sink_state, qualified, report.stopped_by)
}

/// The solution a backend wrote through its sink, or why Einheit cannot report it. A backend's
/// optimum is the user's trust, as the backend is; a malformed answer is not. A run never reports
/// an unknown status as another, nor an optimum without a finite objective and a full point.
fn finish(
    s: SinkState,
    backend: &str,
    stopped_by: Option<String>,
) -> Result<Solution, RegistryError> {
    use einheit_plugin_sdk::abi::{EH_STATUS_OPTIMAL, EH_STATUS_STOPPED, EH_STOP_OTHER};
    let refuse = |reason: String| {
        Err(RegistryError::Solve {
            backend: backend.to_owned(),
            reason,
        })
    };
    let Some((status, stop)) = s.status else {
        return refuse("the backend returned no status".to_owned());
    };
    if status > EH_STATUS_STOPPED {
        return refuse(format!("the backend returned the unknown status {status}"));
    }
    if stop > EH_STOP_OTHER {
        return refuse(format!(
            "the backend returned the unknown stop reason {stop}"
        ));
    }
    if status == EH_STATUS_OPTIMAL {
        if !s.objective.is_finite() {
            return refuse(format!(
                "the backend reported an optimum with the objective {}",
                s.objective
            ));
        }
        if s.x.len() != s.n_cols {
            return refuse("the backend reported an optimum without its point".to_owned());
        }
    }
    Ok(solution_of(s, status, stop, stopped_by))
}

fn solution_of(s: SinkState, status: u32, stop: u32, stopped_by: Option<String>) -> Solution {
    use einheit_plugin_sdk::abi::{
        EH_STATUS_INFEASIBLE, EH_STATUS_OPTIMAL, EH_STATUS_UNBOUNDED, EH_STOP_CONCLUDED,
        EH_STOP_CONTROLLER, EH_STOP_ITERATION_LIMIT, EH_STOP_NUMERICAL, EH_STOP_TIME_LIMIT,
    };
    let status = match status {
        EH_STATUS_OPTIMAL => Status::Optimal,
        EH_STATUS_INFEASIBLE => Status::Infeasible,
        EH_STATUS_UNBOUNDED => Status::Unbounded,
        _ => Status::IterationLimit,
    };
    let stop_reason = match stop {
        EH_STOP_CONCLUDED => StopReason::Concluded,
        EH_STOP_ITERATION_LIMIT => StopReason::IterationCap,
        EH_STOP_TIME_LIMIT => StopReason::TimeLimit,
        EH_STOP_CONTROLLER => StopReason::Stopped,
        EH_STOP_NUMERICAL => StopReason::SingularBasis,
        _ => StopReason::Unattributed,
    };
    Solution {
        status,
        stop_reason,
        stopped_by: if stop_reason == StopReason::Stopped {
            stopped_by
        } else {
            None
        },
        objective: s.objective,
        x: s.x,
        row_duals: s.row_duals,
        iters: s.iterations,
        composition: String::new(),
        ..Solution::structurally_infeasible()
    }
}

// ---------------------------------------------------------------------------------------------
// Native values, for einheit's own parts
// ---------------------------------------------------------------------------------------------

/// The model behind `view` when this binary made it.
pub(crate) fn native_lp<'a>(view: &einheit_plugin_sdk::LpView<'a>) -> Option<&'a Model> {
    // SAFETY: a value under this binary's token is the `Model` `lp_raw` pointed to, borrowed for the
    // solve the view belongs to.
    view.native(token()).map(|p| unsafe { &*p.cast::<Model>() })
}

/// The run's options behind `ctx` when this binary made it.
pub(crate) fn native_options<'a>(ctx: &einheit_plugin_sdk::SolveCtx<'a>) -> Option<&'a Options> {
    // SAFETY: a value under this binary's token is the `Options` `solve` pointed to, borrowed for
    // the solve.
    ctx.native(token())
        .map(|p| unsafe { &*p.cast::<Options>() })
}

/// Hand `solution` to the sink as its native type, when this binary made the sink; otherwise
/// return it for the caller to write through the setters.
pub(crate) fn put_native(
    out: &mut einheit_plugin_sdk::SolutionOut<'_>,
    solution: Solution,
) -> Option<Solution> {
    if out.token() != token() {
        return Some(solution);
    }
    let raw = Box::into_raw(Box::new(solution)).cast::<c_void>();
    // SAFETY: this binary made the sink (the token matched), and `raw` is a `Box<Solution>`.
    unsafe { out.put_native(raw) };
    None
}

/// A dual pricer from a plugin, as einheit's [`DualPricer`](crate::lp::DualPricer): one state per
/// solve, called from the solve's thread only.
pub(crate) struct AbiDualPricer {
    table: &'static EhDualPricerTable,
    state: *mut c_void,
    name: String,
    tau: bool,
}

// SAFETY: a pricer's state is used by one thread at a time (the plugin ABI's contract for a
// pricer), and `AbiDualPricer` hands out no reference to it; moving it to another thread between
// calls is what the contract allows.
unsafe impl Send for AbiDualPricer {}

impl Drop for AbiDualPricer {
    fn drop(&mut self) {
        let destroy = self.table.destroy.expect("checked at load");
        // SAFETY: the item's own `destroy` on the state its `create` made, freed once.
        unsafe { destroy(self.state) };
    }
}

/// A dual pricer of the item `item`, created with `config`.
pub(crate) fn dual_pricer(
    item: &RawItem,
    config: &crate::plugin::config::PluginConfig,
    qualified: &str,
) -> Result<AbiDualPricer, RegistryError> {
    // SAFETY: a dual pricer item's table is an `EhDualPricerTable`, checked at load.
    let table: &'static EhDualPricerTable = unsafe { &*item.table.cast::<EhDualPricerTable>() };
    // SAFETY: the item's own `create` and data.
    let state = unsafe { create(table.create, item.data, config, qualified) }?;
    let tau = match table.requests {
        // SAFETY: the item's own function on its own state.
        Some(f) => (unsafe { f(state) } & EH_REQUEST_TAU) != 0,
        None => false,
    };
    Ok(AbiDualPricer {
        table,
        state,
        name: qualified.to_owned(),
        tau,
    })
}

impl crate::lp::DualPricer for AbiDualPricer {
    fn name(&self) -> &str {
        &self.name
    }

    fn requests(&self) -> crate::lp::DualPricerRequests {
        crate::lp::DualPricerRequests {
            tau: self.tau,
            ..crate::lp::DualPricerRequests::default()
        }
    }

    fn start(&mut self, rows: usize) {
        if let Some(f) = self.table.start {
            // SAFETY: the item's own function on its own state.
            unsafe { f(self.state, rows) };
        }
    }

    fn resume(&mut self, rows: usize, same_basis: bool) {
        match self.table.resume {
            // SAFETY: the item's own function on its own state.
            Some(f) => unsafe { f(self.state, rows, u8::from(same_basis)) },
            None => crate::lp::DualPricer::start(self, rows),
        }
    }

    fn phase_start(&mut self, phase: crate::lp::DualPricerPhase) {
        let Some(f) = self.table.phase_start else {
            return;
        };
        let code = match phase {
            crate::lp::DualPricerPhase::Phase1 => einheit_plugin_sdk::abi::EH_PHASE_DUAL_1,
            _ => einheit_plugin_sdk::abi::EH_PHASE_DUAL_2,
        };
        // SAFETY: the item's own function on its own state.
        unsafe { f(self.state, code) };
    }

    fn refactorized(&mut self) {
        if let Some(f) = self.table.refactorized {
            // SAFETY: the item's own function on its own state.
            unsafe { f(self.state) };
        }
    }

    fn choose_leaving(&mut self, view: &crate::lp::LeavingView<'_>) -> Option<usize> {
        let choose = self.table.choose.expect("checked at load");
        let raw = EhLeavingView {
            size: size_of::<EhLeavingView>(),
            n_rows: view.infeasibility.len(),
            infeasibility: view.infeasibility.as_ptr(),
        };
        let mut row = EH_NO_ROW;
        let mut slot = ErrorSlot(None);
        let mut error = slot.sink();
        // SAFETY: the item's own function on its own state; `raw`, `row` and `error` live across
        // the call, and `raw` points at `n_rows` values.
        let status = unsafe { choose(self.state, &raw, &mut row, &mut error) };
        // A failed choice leaves the row to einheit, which takes the largest infeasibility.
        (status == EH_OK && row != EH_NO_ROW).then_some(row)
    }

    fn update(&mut self, pivot: &crate::lp::DualPivot<'_>) {
        let Some(f) = self.table.update else {
            return;
        };
        let raw = EhDualPivot {
            size: size_of::<EhDualPivot>(),
            n_rows: pivot.column.len(),
            row: pivot.row,
            column: pivot.column.as_ptr(),
            rho_norm2: pivot.rho_norm2,
            tau: pivot.tau.map_or(std::ptr::null(), <[f64]>::as_ptr),
        };
        // SAFETY: the item's own function on its own state; `raw` and the vectors it points at
        // live across the call.
        unsafe { f(self.state, &raw) };
    }
}

/// A primal pricer from a plugin, as einheit's [`Pricing`](crate::lp::Pricing): one state per
/// solve, called from the solve's thread only. The pricer sees the reduced cost of every variable
/// that may enter, `0` for the rest, and picks one; a pick that may not enter, or none while one
/// may, is replaced by the variable with the largest reduced cost.
pub(crate) struct AbiPrimalPricer {
    table: &'static EhPrimalPricerTable,
    state: *mut c_void,
    name: String,
    pivot_row: bool,
    /// The view handed to `choose`, one entry per variable, refilled for each choice.
    view: std::cell::RefCell<Vec<f64>>,
}

// SAFETY: a pricer's state is used by one thread at a time (the plugin ABI's contract for a
// pricer), and `AbiPrimalPricer` hands out no reference to it; moving it to another thread between
// calls is what the contract allows.
unsafe impl Send for AbiPrimalPricer {}

impl Drop for AbiPrimalPricer {
    fn drop(&mut self) {
        let destroy = self.table.destroy.expect("checked at load");
        // SAFETY: the item's own `destroy` on the state its `create` made, freed once.
        unsafe { destroy(self.state) };
    }
}

/// A primal pricer of the item `item`, created with `config`.
pub(crate) fn primal_pricer(
    item: &RawItem,
    config: &crate::plugin::config::PluginConfig,
    qualified: &str,
) -> Result<AbiPrimalPricer, RegistryError> {
    // SAFETY: a primal pricer item's table is an `EhPrimalPricerTable`, checked at load.
    let table: &'static EhPrimalPricerTable = unsafe { &*item.table.cast::<EhPrimalPricerTable>() };
    // SAFETY: the item's own `create` and data.
    let state = unsafe { create(table.create, item.data, config, qualified) }?;
    let pivot_row = match table.requests {
        // SAFETY: the item's own function on its own state.
        Some(f) => (unsafe { f(state) } & EH_REQUEST_PIVOT_ROW) != 0,
        None => false,
    };
    Ok(AbiPrimalPricer {
        table,
        state,
        name: qualified.to_owned(),
        pivot_row,
        view: std::cell::RefCell::new(Vec::new()),
    })
}

impl crate::lp::Pricing for AbiPrimalPricer {
    fn name(&self) -> &str {
        &self.name
    }

    fn owns_choice(&self) -> bool {
        true
    }

    fn reset(&mut self, ntot: usize) {
        if let Some(f) = self.table.start {
            // SAFETY: the item's own function on its own state.
            unsafe { f(self.state, ntot) };
        }
    }

    fn select(&self, view: &crate::lp::pricing::PriceView) -> Option<(usize, f64)> {
        let mut buf = self.view.borrow_mut();
        buf.clear();
        buf.resize(view.status.len(), 0.0);
        // The largest reduced cost, the choice when the pricer's is refused.
        let mut best: Option<(usize, f64)> = None;
        let mut best_mag = 0.0;
        for (k, at) in view.status.iter().enumerate() {
            let Some(at) = *at else { continue };
            let d = view.reduced_cost[k];
            if let Some((dir, mag)) = crate::lp::pricing::improving(at, d, view.tol) {
                buf[k] = d;
                if mag > best_mag {
                    best_mag = mag;
                    best = Some((k, dir));
                }
            }
        }
        best?;
        let choose = self.table.choose.expect("checked at load");
        let raw = EhEnteringView {
            size: size_of::<EhEnteringView>(),
            n_vars: buf.len(),
            reduced_cost: buf.as_ptr(),
        };
        let mut variable = EH_NO_VARIABLE;
        let mut slot = ErrorSlot(None);
        let mut error = slot.sink();
        // SAFETY: the item's own function on its own state; `raw`, `variable` and `error` live
        // across the call, and `raw` points at `n_vars` values.
        let status = unsafe { choose(self.state, &raw, &mut variable, &mut error) };
        match buf.get(variable) {
            // An entry that may enter: its sign says which way.
            Some(&d) if status == EH_OK && d != 0.0 => {
                Some((variable, if d < 0.0 { 1.0 } else { -1.0 }))
            }
            _ => best,
        }
    }

    fn needs_pivot_row(&self) -> bool {
        self.pivot_row
    }

    fn on_pivot(&mut self, info: &crate::lp::pricing::PivotInfo) {
        let Some(f) = self.table.update else {
            return;
        };
        let raw = EhPrimalPivot {
            size: size_of::<EhPrimalPivot>(),
            n_vars: info.pivot_row.len(),
            entering: info.entering,
            leaving: info.leaving.unwrap_or(EH_NO_VARIABLE),
            pivot: info.pivot,
            pivot_row: if info.pivot_row.is_empty() {
                std::ptr::null()
            } else {
                info.pivot_row.as_ptr()
            },
        };
        // SAFETY: the item's own function on its own state; `raw` and the row it points at live
        // across the call.
        unsafe { f(self.state, &raw) };
    }
}

/// A ratio test from a plugin, as einheit's [`RatioTest`](crate::lp::RatioTest): one state per
/// solve, called from the solve's thread only. The plugin chooses the row; the step is taken to
/// that row's bound, and the choice stands only when no basic variable then passes its bound by
/// more than the feasibility tolerance. Otherwise the Harris two-pass test chooses.
pub(crate) struct AbiRatioTest {
    table: &'static EhRatioTestTable,
    state: *mut c_void,
    name: String,
}

// SAFETY: as for `AbiPrimalPricer`: one thread at a time, no reference handed out.
unsafe impl Send for AbiRatioTest {}

impl Drop for AbiRatioTest {
    fn drop(&mut self) {
        let destroy = self.table.destroy.expect("checked at load");
        // SAFETY: the item's own `destroy` on the state its `create` made, freed once.
        unsafe { destroy(self.state) };
    }
}

/// A ratio test of the item `item`, created with `config`.
pub(crate) fn ratio_test(
    item: &RawItem,
    config: &crate::plugin::config::PluginConfig,
    qualified: &str,
) -> Result<AbiRatioTest, RegistryError> {
    // SAFETY: a ratio test item's table is an `EhRatioTestTable`, checked at load.
    let table: &'static EhRatioTestTable = unsafe { &*item.table.cast::<EhRatioTestTable>() };
    // SAFETY: the item's own `create` and data.
    let state = unsafe { create(table.create, item.data, config, qualified) }?;
    Ok(AbiRatioTest {
        table,
        state,
        name: qualified.to_owned(),
    })
}

/// The step `choice` names for the move `view`, when it keeps every basic variable within its
/// bound widened by the feasibility tolerance: a row that blocks, stepped to the bound it moves
/// toward; the entering variable's own other bound; or no bound at all. `None` for any other
/// choice.
pub(crate) fn admit_ratio_choice(
    view: &crate::lp::ratio_test::RatioView,
    choice: usize,
) -> Option<crate::lp::ratio_test::RatioOutcome> {
    use crate::lp::ratio_test::{LeaveAt, RatioOutcome};
    let feas = view.feas_tol;
    // The row's bound the move runs into, and the step to it; `None` for a row that cannot block.
    let breakpoint = |i: usize, widen: f64| -> Option<(f64, LeaveAt)> {
        let delta = -view.dir * view.col[i];
        if delta.abs() <= feas {
            return None;
        }
        let (bound, at) = if delta > 0.0 {
            (view.basic_upper[i] + widen, LeaveAt::Upper)
        } else {
            (view.basic_lower[i] - widen, LeaveAt::Lower)
        };
        bound
            .is_finite()
            .then(|| (((bound - view.basic_value[i]) / delta).max(0.0), at))
    };
    // The largest step every row allows with its bound widened by the tolerance.
    let mut widest = f64::INFINITY;
    for i in 0..view.col.len() {
        if let Some((t, _)) = breakpoint(i, feas) {
            widest = widest.min(t);
        }
    }
    match choice {
        EH_RATIO_UNBOUNDED => (widest.is_infinite() && view.entering_flip.is_infinite())
            .then_some(RatioOutcome::Unbounded),
        EH_RATIO_FLIP => {
            let t = view.entering_flip;
            (t.is_finite() && t <= widest).then_some(RatioOutcome::Step { t, leave: None })
        }
        i if i < view.col.len() => {
            let (t, at) = breakpoint(i, 0.0)?;
            (t <= widest && t <= view.entering_flip).then_some(RatioOutcome::Step {
                t,
                leave: Some((i, view.col[i], at)),
            })
        }
        _ => None,
    }
}

impl crate::lp::RatioTest for AbiRatioTest {
    fn name(&self) -> &str {
        &self.name
    }

    fn choose(
        &self,
        view: &crate::lp::ratio_test::RatioView,
    ) -> crate::lp::ratio_test::RatioOutcome {
        let choose = self.table.choose.expect("checked at load");
        let raw = EhRatioView {
            size: size_of::<EhRatioView>(),
            n_rows: view.col.len(),
            column: view.col.as_ptr(),
            basic_value: view.basic_value.as_ptr(),
            basic_lower: view.basic_lower.as_ptr(),
            basic_upper: view.basic_upper.as_ptr(),
            dir: view.dir,
            entering_flip: view.entering_flip,
            feas_tol: view.feas_tol,
        };
        let mut choice = EH_NO_ROW;
        let mut slot = ErrorSlot(None);
        let mut error = slot.sink();
        // SAFETY: the item's own function on its own state; `raw`, `choice` and `error` live
        // across the call, and each vector `raw` points at holds `n_rows` values.
        let status = unsafe { choose(self.state, &raw, &mut choice, &mut error) };
        (status == EH_OK)
            .then(|| admit_ratio_choice(view, choice))
            .flatten()
            .unwrap_or_else(|| crate::lp::ratio_test::Harris.choose(view))
    }

    fn reset(&mut self) {
        if let Some(f) = self.table.reset {
            // SAFETY: the item's own function on its own state.
            unsafe { f(self.state) };
        }
    }

    fn on_step(&mut self) {
        if let Some(f) = self.table.on_step {
            // SAFETY: the item's own function on its own state.
            unsafe { f(self.state) };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use einheit_plugin_sdk::abi::EhObserverTable;

    /// A descriptor with one observer item and that item's table.
    struct Fixture {
        table: EhObserverTable,
        item: EhItem,
        plugin: EhPlugin,
    }

    const NAME: &str = "fixture";
    const ITEM: &str = "watch";
    const BAD_UTF8: [u8; 2] = [0xff, 0xfe];

    unsafe extern "C" fn create_ok(
        _: *const c_void,
        _: *const EhConfig,
        state: *mut *mut c_void,
        _: *mut EhError,
    ) -> i32 {
        // SAFETY: the registry passes a writable state slot.
        unsafe { *state = std::ptr::dangling_mut::<c_void>() };
        EH_OK
    }

    unsafe extern "C" fn destroy_ok(_: *mut c_void) {}

    fn table() -> EhObserverTable {
        EhObserverTable {
            size: size_of::<EhObserverTable>(),
            create: Some(create_ok),
            destroy: Some(destroy_ok),
            on_solve_start: None,
            on_progress: None,
            on_solve_end: None,
            on_root: None,
            on_incumbent: None,
            on_nodes: None,
            on_search_end: None,
        }
    }

    /// The item's table pointer before wiring: replaced by the address of the fixture's own table
    /// unless `edit` changed it (to null, say).
    const UNWIRED: *const c_void = std::ptr::dangling();

    /// A fixture behind a raw pointer, freed on drop. The loader reads it through the pointers
    /// wired into it, so it is never accessed through a `Box` or a `&mut` while those exist.
    struct Owned(*mut Fixture);

    impl std::ops::Deref for Owned {
        type Target = Fixture;
        fn deref(&self) -> &Fixture {
            // SAFETY: `self.0` came from `Box::into_raw` and is freed only in `drop`.
            unsafe { &*self.0 }
        }
    }

    impl Drop for Owned {
        fn drop(&mut self) {
            // SAFETY: `self.0` came from `Box::into_raw`; this is its only release.
            drop(unsafe { Box::from_raw(self.0) });
        }
    }

    /// The fixture, `edit` applied first and the internal pointers wired last, through the raw
    /// pointer it lives behind.
    fn fixture(edit: impl FnOnce(&mut Fixture)) -> Owned {
        let mut value = Fixture {
            table: table(),
            item: EhItem {
                size: size_of::<EhItem>(),
                kind: EhStr::new(EH_KIND_OBSERVER),
                name: EhStr::new(ITEM),
                data: std::ptr::null(),
                table: UNWIRED,
                settings: std::ptr::null(),
                n_settings: 0,
            },
            plugin: EhPlugin {
                size: size_of::<EhPlugin>(),
                abi_major: EH_ABI_MAJOR,
                abi_minor: EH_ABI_MINOR,
                name: EhStr::new(NAME),
                version: EhStr::new("1.0.0"),
                items: std::ptr::null(),
                n_items: 1,
            },
        };
        edit(&mut value);
        let p = Box::into_raw(Box::new(value));
        // SAFETY: `p` is a live allocation; the writes go through it and nothing else refers to it.
        unsafe {
            if (*p).item.table == UNWIRED {
                (*p).item.table = (&raw const (*p).table).cast();
            }
            (*p).plugin.items = &raw const (*p).item;
        }
        Owned(p)
    }

    /// Read `f` through the entry path, with a thread-local standing in for the entry function's
    /// static.
    fn read_fixture(f: &Fixture) -> Result<RawPlugin, RegistryError> {
        thread_local!(static CURRENT: std::cell::Cell<*const EhPlugin> =
            const { std::cell::Cell::new(std::ptr::null()) });
        unsafe extern "C" fn entry() -> *const EhPlugin {
            CURRENT.with(std::cell::Cell::get)
        }
        CURRENT.with(|c| c.set(&raw const f.plugin));
        // SAFETY: `entry` returns `f`'s descriptor, which outlives this call.
        unsafe { read(entry, "the fixture") }
    }

    fn refusal(f: &Fixture) -> String {
        match read_fixture(f) {
            Err(RegistryError::InvalidPlugin { reason, .. }) => reason,
            other => panic!("expected a refusal, got {:?}", other.map(|p| p.name)),
        }
    }

    #[test]
    fn a_well_formed_descriptor_is_read() {
        let f = fixture(|_| {});
        let raw = read_fixture(&f).unwrap();
        assert_eq!((raw.name.as_str(), raw.version.as_str()), (NAME, "1.0.0"));
        assert_eq!(raw.items.len(), 1);
        assert_eq!(
            (raw.items[0].kind.as_str(), raw.items[0].name.as_str()),
            (EH_KIND_OBSERVER, ITEM)
        );
    }

    #[test]
    fn another_abi_version_is_refused_with_both_versions_named() {
        let f = fixture(|f| f.plugin.abi_minor = EH_ABI_MINOR + 1);
        let why = refusal(&f);
        assert!(why.contains("built for plugin ABI"), "{why}");
        assert!(
            why.contains(&format!("{EH_ABI_MAJOR}.{EH_ABI_MINOR}")),
            "{why}"
        );
        let f = fixture(|f| f.plugin.abi_major = EH_ABI_MAJOR + 1);
        assert!(refusal(&f).contains("built for plugin ABI"));
    }

    #[test]
    fn a_truncated_descriptor_or_table_is_refused() {
        let f = fixture(|f| f.plugin.size = size_of::<EhPlugin>() - 8);
        assert!(refusal(&f).contains("descriptor is smaller"));
        let f = fixture(|f| f.table.size = size_of::<EhObserverTable>() - 8);
        assert!(refusal(&f).contains("table is smaller"));
        let f = fixture(|f| f.item.size = 8);
        assert!(refusal(&f).contains("item is smaller"));
    }

    #[test]
    fn a_missing_function_or_table_is_refused() {
        let f = fixture(|f| f.table.create = None);
        assert!(refusal(&f).contains("no `create` function"));
        let f = fixture(|f| f.item.table = std::ptr::null());
        assert!(refusal(&f).contains("no function table"));
    }

    #[test]
    fn a_name_that_is_not_utf8_or_not_in_the_alphabet_is_refused() {
        let f = fixture(|f| {
            f.item.name = EhStr {
                ptr: BAD_UTF8.as_ptr(),
                len: BAD_UTF8.len(),
            };
        });
        assert!(refusal(&f).contains("not UTF-8"));
        let f = fixture(|f| f.item.name = EhStr::new("Upper"));
        assert!(refusal(&f).contains("not a valid name"));
        let f = fixture(|f| f.plugin.name = EhStr::new("has space"));
        assert!(matches!(
            read_fixture(&f),
            Err(RegistryError::InvalidName { .. })
        ));
    }

    #[test]
    fn an_item_of_an_unknown_kind_is_kept_but_never_called() {
        let f = fixture(|f| f.item.kind = EhStr::new("structure-solver"));
        let raw = read_fixture(&f).unwrap();
        assert_eq!(raw.items[0].kind, "structure-solver");
    }

    /// The table of a kind this crate does not define: what another crate's header would declare.
    #[repr(C)]
    struct GreetTable {
        size: usize,
        create: Option<einheit_plugin_sdk::abi::EhCreate>,
        destroy: Option<einheit_plugin_sdk::abi::EhDestroy>,
        greet: Option<unsafe extern "C" fn(state: *mut c_void) -> u32>,
    }

    unsafe extern "C" fn greet(state: *mut c_void) -> u32 {
        // SAFETY: the state `create_with_greeting` made: a boxed `u32`.
        unsafe { *state.cast::<u32>() }
    }

    unsafe extern "C" fn destroy_greeting(state: *mut c_void) {
        // SAFETY: the state `create_with_greeting` made with `Box::into_raw`, freed once here.
        drop(unsafe { Box::from_raw(state.cast::<u32>()) });
    }

    unsafe extern "C" fn create_with_greeting(
        _: *const c_void,
        config: *const EhConfig,
        state: *mut *mut c_void,
        _: *mut EhError,
    ) -> i32 {
        // SAFETY: the registry passes a valid config and a writable state slot.
        let config = unsafe { einheit_plugin_sdk::ffi::config(config) };
        let times = config.int("times").unwrap_or(0);
        let value = Box::into_raw(Box::new(u32::try_from(times).unwrap_or(0)));
        // SAFETY: as above.
        unsafe { *state = value.cast() };
        EH_OK
    }

    static GREET: GreetTable = GreetTable {
        size: size_of::<GreetTable>(),
        create: Some(create_with_greeting),
        destroy: Some(destroy_greeting),
        greet: Some(greet),
    };

    fn greeter() -> einheit_plugin_sdk::Plugin {
        let plugin = einheit_plugin_sdk::Plugin::new("greeter", "0.1.0");
        // SAFETY: `GREET` is a `GreetTable`, the layout the kind `greeting` has in this test, and
        // a static; the item has no data.
        let plugin = unsafe {
            plugin.foreign_item(
                "greeting",
                "hello",
                std::ptr::from_ref(&GREET).cast(),
                std::ptr::null(),
            )
        };
        plugin.setting(einheit_plugin_sdk::Setting::int("times", 2, "How often."))
    }
    einheit_plugin_sdk::plugin_entry!(fn greeter_entry = greeter);

    #[test]
    fn an_item_of_a_foreign_kind_is_resolved_created_and_listed() {
        use crate::plugin::{Kind, Registry};
        let mut registry = Registry::builtin().with(greeter_entry()).unwrap();
        assert_eq!(registry.names(Kind::Other("greeting")), ["greeter.hello"]);
        assert_eq!(
            registry.other_items().get("greeting").map(Vec::as_slice),
            Some(&["greeter.hello".to_owned()][..])
        );
        registry
            .configure_text("greeter.hello", [("times", "3")])
            .unwrap();
        let item = registry.foreign("greeting", "hello").unwrap();
        assert_eq!(item.name(), "greeter.hello");
        assert_eq!(item.plugin().to_string(), "greeter@0.1.0");
        assert!(!item.builtin());
        // SAFETY: the item's table is a `GreetTable` (registered above).
        let table = unsafe { &*item.table().cast::<GreetTable>() };
        // SAFETY: `create` is the item's own.
        let state = unsafe { item.create(table.create) }.unwrap();
        // SAFETY: the item's own function and the state it created.
        assert_eq!(unsafe { greet(state) }, 3);
        // SAFETY: the item's own `destroy`, once, on the state its `create` made.
        unsafe { destroy_greeting(state) };
        assert!(matches!(
            registry.foreign("greeting", "missing"),
            Err(RegistryError::Unknown { .. })
        ));
        assert!(matches!(
            registry.foreign("no-such-kind", "hello"),
            Err(RegistryError::Unknown { .. })
        ));
    }

    #[test]
    fn einheit_s_own_parts_extend_without_a_plugin_name() {
        use crate::plugin::{Kind, Registry};
        fn more() -> einheit_plugin_sdk::Plugin {
            let plugin = einheit_plugin_sdk::Plugin::new(crate::plugin::builtin::BUILTIN, "0.0.0");
            // SAFETY: as in `greeter`.
            unsafe {
                plugin.foreign_item(
                    "greeting",
                    "hi",
                    std::ptr::from_ref(&GREET).cast(),
                    std::ptr::null(),
                )
            }
        }
        einheit_plugin_sdk::plugin_entry!(fn more_entry = more);
        let mut registry = Registry::builtin();
        registry.extend_builtin(more_entry()).unwrap();
        assert_eq!(registry.names(Kind::Other("greeting")), ["hi"]);
        assert!(registry.foreign("greeting", "hi").unwrap().builtin());
        // A second time, the name is taken.
        assert!(matches!(
            registry.extend_builtin(more_entry()),
            Err(RegistryError::DuplicateItem { .. })
        ));
        // Only `einheit` extends einheit's own parts.
        assert!(matches!(
            registry.extend_builtin(greeter_entry()),
            Err(RegistryError::InvalidPlugin { .. })
        ));
    }

    /// A small deterministic generator for the fuzz test below (xorshift64*).
    struct Rng(u64);

    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 >> 12;
            self.0 ^= self.0 << 25;
            self.0 ^= self.0 >> 27;
            self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
        }
        fn below(&mut self, n: u64) -> u64 {
            self.next() % n
        }
        /// A value a careless backend might write: finite mostly, sometimes NaN or infinite.
        fn value(&mut self) -> f64 {
            match self.below(10) {
                0 => f64::NAN,
                1 => f64::INFINITY,
                2 => f64::NEG_INFINITY,
                _ => (self.next() % 2001) as f64 / 10.0 - 100.0,
            }
        }
    }

    /// The host's validation of what a backend writes, fuzzed: any sequence of sink calls, with
    /// wrong lengths, null data, non-finite values and unknown codes, either is refused or yields
    /// a solution that keeps every promise a reported solution makes.
    #[test]
    fn any_sequence_of_sink_calls_is_refused_or_valid() {
        use einheit_plugin_sdk::abi::{EH_STATUS_OPTIMAL, EH_STATUS_STOPPED, EH_STOP_OTHER};
        let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
        let rounds = if cfg!(miri) { 40 } else { 20_000 };
        let (mut refused, mut accepted) = (0_u32, 0_u32);
        for _ in 0..rounds {
            let (n_rows, n_cols) = (rng.below(4) as usize, rng.below(4) as usize);
            let mut state = SinkState {
                n_rows,
                n_cols,
                status: None,
                objective: f64::NAN,
                x: Vec::new(),
                row_duals: Vec::new(),
                iterations: 0,
                native: None,
            };
            let host = (&raw mut state).cast::<c_void>();
            for _ in 0..rng.below(8) {
                let len = rng.below(5) as usize;
                let data: Vec<f64> = (0..len).map(|_| rng.value()).collect();
                let ptr = if len > 0 && rng.below(8) == 0 {
                    std::ptr::null()
                } else {
                    data.as_ptr()
                };
                // SAFETY: `host` is the live `SinkState` above, and `ptr` is null or points to
                // `len` values that live across the call.
                unsafe {
                    match rng.below(5) {
                        0 => {
                            let (status, stop) = (rng.below(6) as u32, rng.below(8) as u32);
                            sink_status(host, status, stop);
                        }
                        1 => sink_objective(host, rng.value()),
                        2 => {
                            let ok = sink_x(host, ptr, len) == EH_OK;
                            let valid = len == n_cols
                                && (len == 0 || !ptr.is_null())
                                && data.iter().all(|v| v.is_finite());
                            assert_eq!(ok, valid, "set_x accepted {data:?} for {n_cols} columns");
                        }
                        3 => {
                            let ok = sink_duals(host, ptr, len) == EH_OK;
                            let valid = len == n_rows
                                && (len == 0 || !ptr.is_null())
                                && data.iter().all(|v| v.is_finite());
                            assert_eq!(
                                ok, valid,
                                "set_row_duals accepted {data:?} for {n_rows} rows"
                            );
                        }
                        _ => sink_iterations(host, rng.next()),
                    }
                }
            }
            let written = state.status;
            let objective = state.objective;
            match finish(state, "fuzz.backend", None) {
                Err(RegistryError::Solve { .. }) => refused += 1,
                Err(other) => panic!("a sink is refused only as a solve error: {other:?}"),
                Ok(solution) => {
                    accepted += 1;
                    let (status, stop) = written.expect("a solution needs a status");
                    assert!(status <= EH_STATUS_STOPPED && stop <= EH_STOP_OTHER);
                    assert!(solution.x.iter().all(|v| v.is_finite()));
                    assert!(solution.row_duals.iter().all(|v| v.is_finite()));
                    assert!(solution.row_duals.is_empty() || solution.row_duals.len() == n_rows);
                    if status == EH_STATUS_OPTIMAL {
                        assert_eq!(solution.status, Status::Optimal);
                        assert!(objective.is_finite());
                        assert_eq!(solution.x.len(), n_cols);
                    } else {
                        assert_ne!(solution.status, Status::Optimal);
                    }
                }
            }
        }
        // Both outcomes are reached, so the property is not vacuous.
        assert!(
            refused > 0 && accepted > 0,
            "refused {refused}, accepted {accepted}"
        );
    }

    /// An optimum is reported only with a finite objective and a point for every column, and an
    /// unknown status is never reported as another.
    #[test]
    fn a_malformed_answer_is_refused() {
        use einheit_plugin_sdk::abi::{EH_STATUS_OPTIMAL, EH_STOP_CONCLUDED};
        let state = |status: u32, objective: f64, x: Vec<f64>| SinkState {
            n_rows: 0,
            n_cols: 2,
            status: Some((status, EH_STOP_CONCLUDED)),
            objective,
            x,
            row_duals: Vec::new(),
            iterations: 0,
            native: None,
        };
        let reason = |s: SinkState| match finish(s, "b.x", None) {
            Err(RegistryError::Solve { reason, .. }) => reason,
            other => panic!("not refused: {other:?}"),
        };
        assert!(reason(state(EH_STATUS_OPTIMAL, 1.0, Vec::new())).contains("without its point"));
        assert!(
            reason(state(EH_STATUS_OPTIMAL, f64::NAN, vec![0.0, 1.0])).contains("objective NaN")
        );
        assert!(reason(state(7, 1.0, vec![0.0, 1.0])).contains("unknown status 7"));
        let ok = finish(state(EH_STATUS_OPTIMAL, 1.0, vec![0.0, 1.0]), "b.x", None).unwrap();
        assert_eq!(ok.status, Status::Optimal);
    }

    #[test]
    fn a_wrong_length_vector_is_refused_by_the_sink() {
        let mut state = SinkState {
            n_rows: 2,
            n_cols: 3,
            status: None,
            objective: 0.0,
            x: Vec::new(),
            row_duals: Vec::new(),
            iterations: 0,
            native: None,
        };
        let host = (&raw mut state).cast::<c_void>();
        let x = [1.0, 2.0];
        // SAFETY: `host` is a live `SinkState` and `x` has two values.
        assert_eq!(unsafe { sink_x(host, x.as_ptr(), x.len()) }, EH_INVALID);
        // SAFETY: as above.
        assert_eq!(unsafe { sink_duals(host, x.as_ptr(), x.len()) }, EH_OK);
        assert_eq!(state.row_duals, [1.0, 2.0]);
    }

    /// The move `x_B = (1, 5)` within `[0, 2]` and `[0, 6]`, the entering variable increasing,
    /// `column = (1, -1)`: row 0 falls to 0 at `t = 1`, row 1 rises to 6 at `t = 1`.
    fn move_view<'a>(column: &'a [f64], flip: f64) -> crate::lp::ratio_test::RatioView<'a> {
        crate::lp::ratio_test::RatioView {
            col: column,
            basic_value: &[1.0, 5.0],
            basic_lower: &[0.0, 0.0],
            basic_upper: &[2.0, 6.0],
            dir: 1.0,
            entering_flip: flip,
            feas_tol: 1e-7,
        }
    }

    /// A plugin's ratio test choice is kept only when the step to the chosen bound leaves every
    /// basic variable within its bound and the tolerance.
    #[test]
    fn a_ratio_choice_is_admitted_only_when_its_step_keeps_the_point_feasible() {
        use crate::lp::ratio_test::{LeaveAt, RatioOutcome};
        let column = [1.0, -1.0];
        let view = move_view(&column, f64::INFINITY);
        assert_eq!(
            admit_ratio_choice(&view, 0),
            Some(RatioOutcome::Step {
                t: 1.0,
                leave: Some((0, 1.0, LeaveAt::Lower))
            })
        );
        // Row 0 now reaches 0 at t = 0.5, so row 1's step of 1 overshoots it; an index out of
        // range, unbounded, and a flip with no other bound are refused too.
        let column = [2.0, -1.0];
        let view = move_view(&column, f64::INFINITY);
        assert_eq!(admit_ratio_choice(&view, 1), None);
        assert_eq!(admit_ratio_choice(&view, 7), None);
        assert_eq!(admit_ratio_choice(&view, EH_RATIO_UNBOUNDED), None);
        assert_eq!(admit_ratio_choice(&view, EH_RATIO_FLIP), None);
        // A flip within the rows' steps is kept; one beyond them is refused.
        let view = move_view(&column, 0.25);
        assert_eq!(
            admit_ratio_choice(&view, EH_RATIO_FLIP),
            Some(RatioOutcome::Step {
                t: 0.25,
                leave: None
            })
        );
        assert_eq!(admit_ratio_choice(&view, 0), None);
        // Nothing blocks and no other bound: unbounded is kept.
        let column = [0.0, 0.0];
        let view = move_view(&column, f64::INFINITY);
        assert_eq!(
            admit_ratio_choice(&view, EH_RATIO_UNBOUNDED),
            Some(RatioOutcome::Unbounded)
        );
    }
}
