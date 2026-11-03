/* The item kinds of einheit_form's algorithms on Einheit's plugin ABI. Generated from crates/einheit-plugin-sdk/src/form/abi.rs by cbindgen; do not edit. */

#ifndef EINHEIT_FORM_PLUGIN_H
#define EINHEIT_FORM_PLUGIN_H

#include <stdarg.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include "einheit_plugin.h"

// The item kind of an oracle, whose table is an `EhFormOracleTable`.
#define EH_KIND_FORM_ORACLE "form-oracle"

// The item kind of a separator, whose table is an `EhFormSeparatorTable`.
#define EH_KIND_FORM_SEPARATOR "form-separator"

// The item kind of a pricer, whose table is an `EhFormPricerTable`.
#define EH_KIND_FORM_PRICER "form-pricer"


// How einheit may call one state.
typedef uint32_t EhFormCalls;

// Whether an oracle's optimal answer is an optimum or only a feasible point.
typedef uint32_t EhExact;

// Where an item writes its answer. Einheit provides it and copies the bytes before `write`
// returns.
typedef struct EhBytesSink {
  // This struct's size in bytes.
  size_t size;
  // Einheit's own data, passed back to `write`.
  void *host;
  // Write the answer: `len` bytes of CBOR. A second write replaces the first.
  EhStatus (*write)(void *host,
                    const uint8_t *bytes,
                    size_t len);
} EhBytesSink;

// The table of an [`EH_KIND_FORM_ORACLE`] item: solves one structure given its inputs and the
// bounds of its ports.
typedef struct EhFormOracleTable {
  // This struct's size in bytes.
  size_t size;
  // Create an oracle.
  EhStatus (*create)(const void *data,
                     const EhConfig *config,
                     void **state,
                     EhError *error);
  // Free an oracle.
  void (*destroy)(void *state);
  // How einheit may call the state: [`EH_FORM_CALLS_SERIAL`] or [`EH_FORM_CALLS_CONCURRENT`].
  EhFormCalls calls;
  // [`EH_EXACT`] or [`EH_INEXACT`].
  EhExact exact;
  // Answer the request, `len` bytes of CBOR, writing the answer to `answer`.
  EhStatus (*solve)(void *state,
                    const uint8_t *request,
                    size_t len,
                    struct EhBytesSink *answer,
                    EhError *error);
} EhFormOracleTable;

// The table of an [`EH_KIND_FORM_SEPARATOR`] item: inequalities over a structure's ports, valid
// for every point of its projection, that cut off a point.
typedef struct EhFormSeparatorTable {
  // This struct's size in bytes.
  size_t size;
  // Create a separator.
  EhStatus (*create)(const void *data,
                     const EhConfig *config,
                     void **state,
                     EhError *error);
  // Free a separator.
  void (*destroy)(void *state);
  // How einheit may call the state: [`EH_FORM_CALLS_SERIAL`] or [`EH_FORM_CALLS_CONCURRENT`].
  EhFormCalls calls;
  // Answer the request, `len` bytes of CBOR, writing the answer to `answer`.
  EhStatus (*separate)(void *state,
                       const uint8_t *request,
                       size_t len,
                       struct EhBytesSink *answer,
                       EhError *error);
} EhFormSeparatorTable;

// The table of an [`EH_KIND_FORM_PRICER`] item: new members for a formulation's local sets, from
// the duals of its linear relaxation.
typedef struct EhFormPricerTable {
  // This struct's size in bytes.
  size_t size;
  // Create a pricer.
  EhStatus (*create)(const void *data,
                     const EhConfig *config,
                     void **state,
                     EhError *error);
  // Free a pricer.
  void (*destroy)(void *state);
  // How einheit may call the state: [`EH_FORM_CALLS_SERIAL`] or [`EH_FORM_CALLS_CONCURRENT`].
  EhFormCalls calls;
  // Answer the request, `len` bytes of CBOR, writing the answer to `answer`.
  EhStatus (*price)(void *state,
                    const uint8_t *request,
                    size_t len,
                    struct EhBytesSink *answer,
                    EhError *error);
} EhFormPricerTable;

// One call at a time: einheit holds a lock around every call.
#define EH_FORM_CALLS_SERIAL 0

// Calls from several threads at once: the item keeps its state safe itself.
#define EH_FORM_CALLS_CONCURRENT 1

// An optimal answer is a feasible point, not a proven optimum.
#define EH_INEXACT 0

// An optimal answer is a proven optimum. Einheit takes it as a proof only from its own items.
#define EH_EXACT 1

#endif  /* EINHEIT_FORM_PLUGIN_H */
