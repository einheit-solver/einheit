//! The boundary: the three kinds' traits turned into their C function tables, and einheit's calls
//! turned back into the traits. Every `unsafe` block of this crate is here.
//!
//! Every function einheit calls catches a panic before it can cross the boundary and reports it as
//! an error with the panic's message.

#![allow(unsafe_code)]

use crate::abi::{
    EH_EXACT, EH_FORM_CALLS_CONCURRENT, EH_INEXACT, EH_KIND_FORM_ORACLE, EH_KIND_FORM_PRICER,
    EH_KIND_FORM_SEPARATOR, EhBytesSink, EhFormOracleTable, EhFormPricerTable,
    EhFormSeparatorTable, size_of,
};
use crate::{Factory, Oracle, Pricer, Separator, payload};
use einheit_plugin_abi::{EH_OK, EhConfig, EhError, EhStatus};
use einheit_plugin_sdk::{Error, Plugin, ffi};
use std::ffi::c_void;

/// The request `request` points to.
///
/// # Safety
/// `request` points to `len` bytes valid for the call, or `len` is 0.
unsafe fn request_of<'a>(request: *const u8, len: usize) -> Result<&'a [u8], Error> {
    if len == 0 {
        return Ok(&[]);
    }
    // SAFETY: the caller's contract.
    unsafe { ffi::slice(request, len) }.ok_or_else(|| "the request is missing".into())
}

/// Write `bytes` to einheit's sink.
///
/// # Safety
/// `answer` is null or einheit's sink for the call.
unsafe fn write(answer: *mut EhBytesSink, bytes: &[u8]) -> Result<(), Error> {
    // SAFETY: the caller's contract; the sink is used by this call alone.
    let sink =
        unsafe { ffi::sized(answer.cast_const(), |s| s.size) }.ok_or("no place for the answer")?;
    let Some(write) = sink.write else {
        return Err("no place for the answer".into());
    };
    // SAFETY: einheit's own function and data; `bytes` lives across the call, which copies it.
    match unsafe { write(sink.host, bytes.as_ptr(), bytes.len()) } {
        EH_OK => Ok(()),
        _ => Err("einheit refused the answer".into()),
    }
}

// ---------------------------------------------------------------------------------------------
// Oracles
// ---------------------------------------------------------------------------------------------

unsafe extern "C" fn oracle_create(
    data: *const c_void,
    config: *const EhConfig,
    state: *mut *mut c_void,
    error: *mut EhError,
) -> EhStatus {
    // SAFETY: an item of this kind made by `oracle` has a leaked `Factory<dyn Oracle>` as its
    // data.
    let factory = unsafe { &*data.cast::<Factory<dyn Oracle>>() };
    // SAFETY: einheit's config, valid for the call.
    let config = unsafe { ffi::config(config) };
    // SAFETY: einheit's state slot and error, by the `create` contract.
    unsafe { ffi::create(|| factory(&config), state, error) }
}

unsafe extern "C" fn oracle_destroy(state: *mut c_void) {
    // SAFETY: a state `oracle_create` made.
    unsafe { ffi::destroy::<dyn Oracle>(state) };
}

unsafe extern "C" fn oracle_solve(
    state: *mut c_void,
    request: *const u8,
    len: usize,
    answer: *mut EhBytesSink,
    error: *mut EhError,
) -> EhStatus {
    // SAFETY: a live oracle state; `Oracle` is `Sync`, so shared calls are sound.
    let o: &dyn Oracle = unsafe { ffi::state::<dyn Oracle>(state) };
    let run = || -> Result<(), Error> {
        // SAFETY: einheit's request, valid for the call.
        let bytes = unsafe { request_of(request, len) }?;
        let response = o.solve(&payload::decode_oracle_request(bytes)?)?;
        let encoded = payload::encode_oracle_response(&response)?;
        // SAFETY: einheit's sink, valid for the call.
        unsafe { write(answer, &encoded) }
    };
    // SAFETY: einheit's error.
    unsafe { ffi::guard(error, run) }
}

static ORACLE_EXACT: EhFormOracleTable = EhFormOracleTable {
    size: size_of::<EhFormOracleTable>(),
    create: Some(oracle_create),
    destroy: Some(oracle_destroy),
    calls: EH_FORM_CALLS_CONCURRENT,
    exact: EH_EXACT,
    solve: Some(oracle_solve),
};

static ORACLE_INEXACT: EhFormOracleTable = EhFormOracleTable {
    size: size_of::<EhFormOracleTable>(),
    create: Some(oracle_create),
    destroy: Some(oracle_destroy),
    calls: EH_FORM_CALLS_CONCURRENT,
    exact: EH_INEXACT,
    solve: Some(oracle_solve),
};

pub(crate) fn oracle(
    plugin: Plugin,
    name: &str,
    exact: bool,
    factory: Factory<dyn Oracle>,
) -> Plugin {
    let table = if exact {
        &ORACLE_EXACT
    } else {
        &ORACLE_INEXACT
    };
    let data: &'static Factory<dyn Oracle> = Box::leak(Box::new(factory));
    // SAFETY: `table` is the oracle kind's table and a static; `data` is leaked, so lives for the
    // process, and is what `oracle_create` reads.
    unsafe {
        plugin.foreign_item(
            EH_KIND_FORM_ORACLE,
            name,
            std::ptr::from_ref(table).cast(),
            std::ptr::from_ref(data).cast(),
        )
    }
}

// ---------------------------------------------------------------------------------------------
// Separators
// ---------------------------------------------------------------------------------------------

unsafe extern "C" fn separator_create(
    data: *const c_void,
    config: *const EhConfig,
    state: *mut *mut c_void,
    error: *mut EhError,
) -> EhStatus {
    // SAFETY: an item of this kind made by `separator` has a `Factory<dyn Separator>` as its data.
    let factory = unsafe { &*data.cast::<Factory<dyn Separator>>() };
    // SAFETY: einheit's config, valid for the call.
    let config = unsafe { ffi::config(config) };
    // SAFETY: einheit's state slot and error, by the `create` contract.
    unsafe { ffi::create(|| factory(&config), state, error) }
}

unsafe extern "C" fn separator_destroy(state: *mut c_void) {
    // SAFETY: a state `separator_create` made.
    unsafe { ffi::destroy::<dyn Separator>(state) };
}

unsafe extern "C" fn separator_separate(
    state: *mut c_void,
    request: *const u8,
    len: usize,
    answer: *mut EhBytesSink,
    error: *mut EhError,
) -> EhStatus {
    // SAFETY: a live separator state; `Separator` is `Sync`, so shared calls are sound.
    let s: &dyn Separator = unsafe { ffi::state::<dyn Separator>(state) };
    let run = || -> Result<(), Error> {
        // SAFETY: einheit's request, valid for the call.
        let bytes = unsafe { request_of(request, len) }?;
        let cuts = s.separate(&payload::decode_separation_request(bytes)?)?;
        let encoded = payload::encode_cuts(&cuts)?;
        // SAFETY: einheit's sink, valid for the call.
        unsafe { write(answer, &encoded) }
    };
    // SAFETY: einheit's error.
    unsafe { ffi::guard(error, run) }
}

static SEPARATOR_TABLE: EhFormSeparatorTable = EhFormSeparatorTable {
    size: size_of::<EhFormSeparatorTable>(),
    create: Some(separator_create),
    destroy: Some(separator_destroy),
    calls: EH_FORM_CALLS_CONCURRENT,
    separate: Some(separator_separate),
};

pub(crate) fn separator(plugin: Plugin, name: &str, factory: Factory<dyn Separator>) -> Plugin {
    let data: &'static Factory<dyn Separator> = Box::leak(Box::new(factory));
    // SAFETY: `SEPARATOR_TABLE` is the separator kind's table and a static; `data` is leaked and
    // is what `separator_create` reads.
    unsafe {
        plugin.foreign_item(
            EH_KIND_FORM_SEPARATOR,
            name,
            std::ptr::from_ref(&SEPARATOR_TABLE).cast(),
            std::ptr::from_ref(data).cast(),
        )
    }
}

// ---------------------------------------------------------------------------------------------
// Pricers
// ---------------------------------------------------------------------------------------------

unsafe extern "C" fn pricer_create(
    data: *const c_void,
    config: *const EhConfig,
    state: *mut *mut c_void,
    error: *mut EhError,
) -> EhStatus {
    // SAFETY: an item of this kind made by `pricer` has a `Factory<dyn Pricer>` as its data.
    let factory = unsafe { &*data.cast::<Factory<dyn Pricer>>() };
    // SAFETY: einheit's config, valid for the call.
    let config = unsafe { ffi::config(config) };
    // SAFETY: einheit's state slot and error, by the `create` contract.
    unsafe { ffi::create(|| factory(&config), state, error) }
}

unsafe extern "C" fn pricer_destroy(state: *mut c_void) {
    // SAFETY: a state `pricer_create` made.
    unsafe { ffi::destroy::<dyn Pricer>(state) };
}

unsafe extern "C" fn pricer_price(
    state: *mut c_void,
    request: *const u8,
    len: usize,
    answer: *mut EhBytesSink,
    error: *mut EhError,
) -> EhStatus {
    // SAFETY: a live pricer state; `Pricer` is `Sync`, so shared calls are sound.
    let p: &dyn Pricer = unsafe { ffi::state::<dyn Pricer>(state) };
    let run = || -> Result<(), Error> {
        // SAFETY: einheit's request, valid for the call.
        let bytes = unsafe { request_of(request, len) }?;
        let response = p.price(&payload::decode_pricing_request(bytes)?)?;
        // SAFETY: einheit's sink, valid for the call.
        unsafe { write(answer, &payload::encode_pricing_response(&response)) }
    };
    // SAFETY: einheit's error.
    unsafe { ffi::guard(error, run) }
}

static PRICER_TABLE: EhFormPricerTable = EhFormPricerTable {
    size: size_of::<EhFormPricerTable>(),
    create: Some(pricer_create),
    destroy: Some(pricer_destroy),
    calls: EH_FORM_CALLS_CONCURRENT,
    price: Some(pricer_price),
};

pub(crate) fn pricer(plugin: Plugin, name: &str, factory: Factory<dyn Pricer>) -> Plugin {
    let data: &'static Factory<dyn Pricer> = Box::leak(Box::new(factory));
    // SAFETY: `PRICER_TABLE` is the pricer kind's table and a static; `data` is leaked and is what
    // `pricer_create` reads.
    unsafe {
        plugin.foreign_item(
            EH_KIND_FORM_PRICER,
            name,
            std::ptr::from_ref(&PRICER_TABLE).cast(),
            std::ptr::from_ref(data).cast(),
        )
    }
}
