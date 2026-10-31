//! The host side of the three kinds' function tables: an item resolved in the registry, its state,
//! and the calls that send a request and read the answer back. Every `unsafe` block of the
//! algorithms is here.
//!
//! A call encodes the request ([`einheit_plugin_sdk::form::payload`]), hands the bytes to the item's
//! table with a sink for the answer and a slot for its error, and decodes what the sink received.
//! An item that declared serial calls is called under a lock.

#![allow(unsafe_code)]

use std::ffi::c_void;
use std::sync::Mutex;

use crate::plugin::{ForeignItem, RegistryError};
use einheit_plugin_sdk::abi::{EH_INVALID, EH_OK, EhDestroy, EhError, EhStatus, EhStr};
use einheit_plugin_sdk::form::abi::{
    EH_EXACT, EH_FORM_CALLS_CONCURRENT, EH_FORM_CALLS_SERIAL, EhBytesSink, EhFormOracleTable,
    EhFormPricerTable, EhFormSeparatorTable, size_of,
};
use einheit_plugin_sdk::form::payload;

use super::{
    Cut, Oracle, OracleRequest, OracleResponse, Pricer, PricingRequest, PricingResponse,
    SeparationRequest, Separator,
};

/// What every resolved item carries for the solve log: the id a model names it by and its
/// version.
#[derive(Debug, Clone)]
pub(super) struct Named {
    pub(super) id: String,
    pub(super) version: String,
}

fn invalid(item: &ForeignItem, reason: &str) -> RegistryError {
    RegistryError::InvalidPlugin {
        plugin: item.plugin().name.clone(),
        reason: format!("`{}`: {reason}", item.name()),
    }
}

/// The table of `item`, an item of a kind whose table is a `T`, checked to be at least this
/// build's `T` by its leading `size`, and by `check`.
fn table_of<T>(
    item: &ForeignItem,
    size: impl FnOnce(&T) -> usize,
    check: impl FnOnce(&T) -> Option<&'static str>,
) -> Result<&'static T, RegistryError> {
    let ptr = item.table().cast::<T>();
    if ptr.is_null() {
        return Err(invalid(item, "no function table"));
    }
    // SAFETY: the registry gives every item of this kind a table of this kind, valid for the
    // process (libraries are never unloaded), whose leading field is its size; the size is read
    // first, and nothing past it before it is checked.
    let t: &'static T = unsafe { &*ptr };
    if size(t) < size_of::<T>() {
        return Err(invalid(item, "its table is smaller than this einheit's"));
    }
    match check(t) {
        Some(why) => Err(invalid(item, why)),
        None => Ok(t),
    }
}

fn calls_ok(calls: u32) -> bool {
    calls == EH_FORM_CALLS_SERIAL || calls == EH_FORM_CALLS_CONCURRENT
}

/// Where an item reports an error; the message is copied out.
struct ErrorSlot(Option<String>);

unsafe extern "C" fn set_error(host: *mut c_void, message: EhStr) {
    // SAFETY: `host` is the `ErrorSlot` this call's `EhError` was made for.
    let slot = unsafe { &mut *host.cast::<ErrorSlot>() };
    let text = if message.len == 0 || message.ptr.is_null() {
        String::new()
    } else {
        // SAFETY: the message is valid for the call.
        let bytes = unsafe { std::slice::from_raw_parts(message.ptr, message.len) };
        String::from_utf8_lossy(bytes).into_owned()
    };
    slot.0 = Some(text);
}

impl ErrorSlot {
    fn sink(&mut self) -> EhError {
        EhError {
            host: std::ptr::from_mut(self).cast(),
            set: Some(set_error),
        }
    }
}

/// Where an item writes its answer; the bytes are copied out.
struct Answer(Option<Vec<u8>>);

unsafe extern "C" fn write_answer(host: *mut c_void, bytes: *const u8, len: usize) -> EhStatus {
    // SAFETY: `host` is the `Answer` this call's sink was made for.
    let answer = unsafe { &mut *host.cast::<Answer>() };
    if len > 0 && bytes.is_null() {
        return EH_INVALID;
    }
    answer.0 = Some(if len == 0 {
        Vec::new()
    } else {
        // SAFETY: `len` bytes valid for the call, by the sink's contract.
        unsafe { std::slice::from_raw_parts(bytes, len) }.to_vec()
    });
    EH_OK
}

/// An item's state, freed by its `destroy` when dropped.
struct State {
    ptr: *mut c_void,
    destroy: Option<EhDestroy>,
}

// SAFETY: a state is handed to the item's function only under the item's declared calling rules:
// under a lock unless it declared concurrent calls.
unsafe impl Send for State {}
// SAFETY: as above.
unsafe impl Sync for State {}

impl Drop for State {
    fn drop(&mut self) {
        if let Some(destroy) = self.destroy {
            // SAFETY: the state this item's `create` made; freed once, here.
            unsafe { destroy(self.ptr) };
        }
    }
}

/// The function every kind's table calls with a request: `(state, request, len, answer, error)`.
type Call = unsafe extern "C" fn(
    state: *mut c_void,
    request: *const u8,
    len: usize,
    answer: *mut EhBytesSink,
    error: *mut EhError,
) -> EhStatus;

/// A created item: its state, how to call it, and its lock when it declared serial calls.
struct Live {
    item: ForeignItem,
    state: State,
    call: Call,
    lock: Option<Mutex<()>>,
}

impl Live {
    fn new(
        item: ForeignItem,
        create: Option<einheit_plugin_sdk::abi::EhCreate>,
        destroy: Option<EhDestroy>,
        call: Call,
        calls: u32,
    ) -> Result<Self, RegistryError> {
        // SAFETY: `create` is the `create` function of this item's table.
        let ptr = unsafe { item.create(create) }?;
        Ok(Live {
            item,
            state: State { ptr, destroy },
            call,
            lock: (calls == EH_FORM_CALLS_SERIAL).then(|| Mutex::new(())),
        })
    }

    /// Send `request` and return the answer's bytes.
    fn send(&self, request: &[u8]) -> Result<Vec<u8>, String> {
        let _guard = self
            .lock
            .as_ref()
            .map(|l| l.lock().unwrap_or_else(std::sync::PoisonError::into_inner));
        let mut answer = Answer(None);
        let mut sink = EhBytesSink {
            size: size_of::<EhBytesSink>(),
            host: std::ptr::from_mut(&mut answer).cast(),
            write: Some(write_answer),
        };
        let mut slot = ErrorSlot(None);
        let mut error = slot.sink();
        // SAFETY: the item's own function and state, called under its declared rules; every
        // pointer passed lives across the call.
        let status = unsafe {
            (self.call)(
                self.state.ptr,
                request.as_ptr(),
                request.len(),
                &mut sink,
                &mut error,
            )
        };
        if status != EH_OK {
            return Err(format!(
                "{} failed: {}",
                self.item.name(),
                slot.0.unwrap_or_else(|| "it gave no reason".to_owned())
            ));
        }
        answer
            .0
            .ok_or_else(|| format!("{} returned no answer", self.item.name()))
    }
}

/// An oracle item, called through its table.
pub(super) struct TableOracle {
    named: Named,
    exact: bool,
    live: Live,
}

impl TableOracle {
    pub(super) fn new(named: Named, item: ForeignItem) -> Result<Self, RegistryError> {
        let table = table_of::<EhFormOracleTable>(
            &item,
            |t| t.size,
            |t| {
                if t.create.is_none() || t.destroy.is_none() {
                    Some("its table has no `create` or `destroy`")
                } else if t.solve.is_none() {
                    Some("its table has no `solve`")
                } else if !calls_ok(t.calls) {
                    Some("its `calls` is neither serial nor concurrent")
                } else {
                    None
                }
            },
        )?;
        let call = table.solve.expect("checked");
        Ok(TableOracle {
            named,
            exact: table.exact == EH_EXACT,
            live: Live::new(item, table.create, table.destroy, call, table.calls)?,
        })
    }
}

impl Oracle for TableOracle {
    fn id(&self) -> &str {
        &self.named.id
    }

    fn version(&self) -> &str {
        &self.named.version
    }

    fn exact(&self) -> bool {
        self.exact
    }

    fn solve(&self, request: &OracleRequest) -> Result<OracleResponse, String> {
        let bytes = self.live.send(&payload::encode_oracle_request(request)?)?;
        payload::decode_oracle_response(&bytes).map_err(|e| format!("{}: {e}", self.named.id))
    }
}

/// A separator item, called through its table.
pub(super) struct TableSeparator {
    named: Named,
    live: Live,
}

impl TableSeparator {
    pub(super) fn new(named: Named, item: ForeignItem) -> Result<Self, RegistryError> {
        let table = table_of::<EhFormSeparatorTable>(
            &item,
            |t| t.size,
            |t| {
                if t.create.is_none() || t.destroy.is_none() {
                    Some("its table has no `create` or `destroy`")
                } else if t.separate.is_none() {
                    Some("its table has no `separate`")
                } else if !calls_ok(t.calls) {
                    Some("its `calls` is neither serial nor concurrent")
                } else {
                    None
                }
            },
        )?;
        let call = table.separate.expect("checked");
        Ok(TableSeparator {
            named,
            live: Live::new(item, table.create, table.destroy, call, table.calls)?,
        })
    }
}

impl Separator for TableSeparator {
    fn id(&self) -> &str {
        &self.named.id
    }

    fn version(&self) -> &str {
        &self.named.version
    }

    fn separate(&self, request: &SeparationRequest) -> Result<Vec<Cut>, String> {
        let bytes = self
            .live
            .send(&payload::encode_separation_request(request)?)?;
        payload::decode_cuts(&bytes).map_err(|e| format!("{}: {e}", self.named.id))
    }
}

/// A pricer item, called through its table.
pub(super) struct TablePricer {
    named: Named,
    live: Live,
}

impl TablePricer {
    pub(super) fn new(named: Named, item: ForeignItem) -> Result<Self, RegistryError> {
        let table = table_of::<EhFormPricerTable>(
            &item,
            |t| t.size,
            |t| {
                if t.create.is_none() || t.destroy.is_none() {
                    Some("its table has no `create` or `destroy`")
                } else if t.price.is_none() {
                    Some("its table has no `price`")
                } else if !calls_ok(t.calls) {
                    Some("its `calls` is neither serial nor concurrent")
                } else {
                    None
                }
            },
        )?;
        let call = table.price.expect("checked");
        Ok(TablePricer {
            named,
            live: Live::new(item, table.create, table.destroy, call, table.calls)?,
        })
    }
}

impl Pricer for TablePricer {
    fn id(&self) -> &str {
        &self.named.id
    }

    fn version(&self) -> &str {
        &self.named.version
    }

    fn price(&self, request: &PricingRequest) -> Result<PricingResponse, String> {
        let bytes = self.live.send(&payload::encode_pricing_request(request)?)?;
        payload::decode_pricing_response(&bytes).map_err(|e| format!("{}: {e}", self.named.id))
    }
}
