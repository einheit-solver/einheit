//! The **item kinds of einheit_form's algorithms** on Einheit's plugin C ABI: oracles that solve a
//! structure, separators that cut a point off a structure's projection, and pricers that generate
//! a formulation's columns.
//!
//! The ABI's core — the descriptor, versioning, strings, errors and native values — is
//! [`einheit_plugin_abi`]. Kinds are keyed by string, so these three are defined here, beside the
//! einheit_form core that calls them, and their C header `include/einheit_form_plugin.h` includes
//! the core's `einheit_plugin.h`. A plugin's item names its kind ([`EH_KIND_FORM_ORACLE`], …) and
//! points its `table` at the kind's function table ([`EhFormOracleTable`], …). An item is named
//! from a model by its qualified name, `<plugin>.<item>`, and its version is its plugin's.
//!
//! The rules every table follows are the core's: each starts with its own `size`, a call that can
//! fail returns a status and reports through its error, nothing unwinds across the boundary,
//! pointers handed in are valid until the call returns, and the answer goes back through a sink
//! einheit provides ([`EhBytesSink`]).
//!
//! # Requests and answers
//!
//! A call is made once per structure instance, so its request and answer are **CBOR** (RFC 8949):
//! the request is deterministically encoded; the answer may use any definite-length encoding, with
//! no key repeated in a map. The vocabulary:
//!
//! - an **element** of a set is text, an integer, or an array of elements (a member of a product
//!   set; the unit set's one member is the empty array);
//! - an **input** is one of `{"set": [element, …]}`, `{"table": [[element, number], …]}` (a
//!   parameter over its index set, defaults applied) or `{"scalar": number | null}`;
//! - **port values** map a port's name to `[[element, number], …]`, by key; a scalar port's key is
//!   the empty array.
//!
//! Every request is a map holding `"structure"` (the structure's name) and `"inputs"` (input name
//! → input), plus what the kind adds:
//!
//! | kind | request adds | answer |
//! |---|---|---|
//! | oracle | `"ports"`: port → `[[element, lower, upper], …]` | `{"status": "optimal" \| "infeasible" \| "inapplicable", "ports": port values, "message": text}` |
//! | separator | `"point"`: port values | `{"cuts": [{"coeffs": [[port, element, number], …], "lo": number, "hi": number}, …]}` |
//! | pricer | `"duals"`: row family → `[[element, number], …]`, `"members"`: local set → `[element, …]` | `{"members": [[local set, [element, …]], …]}` |
//!
//! An infinite bound or side is the float infinity. A pricer's duals are those of the formulation's
//! linear relaxation written as a minimization: a generated column improves it exactly when
//! `Σ coefficient · dual > 0` over the rows it enters.
//!
//! # What einheit checks
//!
//! Every answer is decoded and checked before it is used. An oracle's optimum is checked against
//! the structure's default formulation; only an item of einheit's own that declares itself exact
//! ([`EH_EXACT`]) has its optimum taken as a proof, and any other optimal answer as a feasible
//! point. A separator's cut is checked structurally; whether it holds for every point of the
//! projection cannot be checked, so a solve that used one from outside einheit claims no proof.
//! A pricer's members are checked against the local set's dimension. Every solve logs every item
//! that ran, with its plugin's version.
//!
//! # State and threads
//!
//! An item has one state per solve, created with its settings. Einheit calls it one call at a time
//! ([`EH_FORM_CALLS_SERIAL`]) or concurrently ([`EH_FORM_CALLS_CONCURRENT`]), as its table declares.

#![no_std]
#![warn(missing_docs)]

use core::ffi::c_void;
use einheit_plugin_abi::{EhConfig, EhError, EhStatus};

/// The item kind of an oracle, whose table is an [`EhFormOracleTable`].
pub const EH_KIND_FORM_ORACLE: &str = "form-oracle";
/// The item kind of a separator, whose table is an [`EhFormSeparatorTable`].
pub const EH_KIND_FORM_SEPARATOR: &str = "form-separator";
/// The item kind of a pricer, whose table is an [`EhFormPricerTable`].
pub const EH_KIND_FORM_PRICER: &str = "form-pricer";

/// How einheit may call one state.
pub type EhFormCalls = u32;
/// One call at a time: einheit holds a lock around every call.
pub const EH_FORM_CALLS_SERIAL: EhFormCalls = 0;
/// Calls from several threads at once: the item keeps its state safe itself.
pub const EH_FORM_CALLS_CONCURRENT: EhFormCalls = 1;

/// Whether an oracle's optimal answer is an optimum or only a feasible point.
pub type EhExact = u32;
/// An optimal answer is a feasible point, not a proven optimum.
pub const EH_INEXACT: EhExact = 0;
/// An optimal answer is a proven optimum. Einheit takes it as a proof only from its own items.
pub const EH_EXACT: EhExact = 1;

/// Where an item writes its answer. Einheit provides it and copies the bytes before `write`
/// returns.
#[repr(C)]
#[derive(Debug)]
pub struct EhBytesSink {
    /// This struct's size in bytes.
    pub size: usize,
    /// Einheit's own data, passed back to `write`.
    pub host: *mut c_void,
    /// Write the answer: `len` bytes of CBOR. A second write replaces the first.
    pub write:
        Option<unsafe extern "C" fn(host: *mut c_void, bytes: *const u8, len: usize) -> EhStatus>,
}

/// The table of an [`EH_KIND_FORM_ORACLE`] item: solves one structure given its inputs and the
/// bounds of its ports.
#[repr(C)]
#[derive(Debug)]
pub struct EhFormOracleTable {
    /// This struct's size in bytes.
    pub size: usize,
    /// Create an oracle.
    pub create: Option<
        unsafe extern "C" fn(
            data: *const c_void,
            config: *const EhConfig,
            state: *mut *mut c_void,
            error: *mut EhError,
        ) -> EhStatus,
    >,
    /// Free an oracle.
    pub destroy: Option<unsafe extern "C" fn(state: *mut c_void)>,
    /// How einheit may call the state: [`EH_FORM_CALLS_SERIAL`] or [`EH_FORM_CALLS_CONCURRENT`].
    pub calls: EhFormCalls,
    /// [`EH_EXACT`] or [`EH_INEXACT`].
    pub exact: EhExact,
    /// Answer the request, `len` bytes of CBOR, writing the answer to `answer`.
    pub solve: Option<
        unsafe extern "C" fn(
            state: *mut c_void,
            request: *const u8,
            len: usize,
            answer: *mut EhBytesSink,
            error: *mut EhError,
        ) -> EhStatus,
    >,
}

/// The table of an [`EH_KIND_FORM_SEPARATOR`] item: inequalities over a structure's ports, valid
/// for every point of its projection, that cut off a point.
#[repr(C)]
#[derive(Debug)]
pub struct EhFormSeparatorTable {
    /// This struct's size in bytes.
    pub size: usize,
    /// Create a separator.
    pub create: Option<
        unsafe extern "C" fn(
            data: *const c_void,
            config: *const EhConfig,
            state: *mut *mut c_void,
            error: *mut EhError,
        ) -> EhStatus,
    >,
    /// Free a separator.
    pub destroy: Option<unsafe extern "C" fn(state: *mut c_void)>,
    /// How einheit may call the state: [`EH_FORM_CALLS_SERIAL`] or [`EH_FORM_CALLS_CONCURRENT`].
    pub calls: EhFormCalls,
    /// Answer the request, `len` bytes of CBOR, writing the answer to `answer`.
    pub separate: Option<
        unsafe extern "C" fn(
            state: *mut c_void,
            request: *const u8,
            len: usize,
            answer: *mut EhBytesSink,
            error: *mut EhError,
        ) -> EhStatus,
    >,
}

/// The table of an [`EH_KIND_FORM_PRICER`] item: new members for a formulation's local sets, from
/// the duals of its linear relaxation.
#[repr(C)]
#[derive(Debug)]
pub struct EhFormPricerTable {
    /// This struct's size in bytes.
    pub size: usize,
    /// Create a pricer.
    pub create: Option<
        unsafe extern "C" fn(
            data: *const c_void,
            config: *const EhConfig,
            state: *mut *mut c_void,
            error: *mut EhError,
        ) -> EhStatus,
    >,
    /// Free a pricer.
    pub destroy: Option<unsafe extern "C" fn(state: *mut c_void)>,
    /// How einheit may call the state: [`EH_FORM_CALLS_SERIAL`] or [`EH_FORM_CALLS_CONCURRENT`].
    pub calls: EhFormCalls,
    /// Answer the request, `len` bytes of CBOR, writing the answer to `answer`.
    pub price: Option<
        unsafe extern "C" fn(
            state: *mut c_void,
            request: *const u8,
            len: usize,
            answer: *mut EhBytesSink,
            error: *mut EhError,
        ) -> EhStatus,
    >,
}

/// The size of `T` in bytes, as the `size` field of a table or struct states it.
#[must_use]
pub const fn size_of<T>() -> usize {
    core::mem::size_of::<T>()
}
