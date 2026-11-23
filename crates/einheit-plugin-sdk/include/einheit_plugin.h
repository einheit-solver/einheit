/* The C ABI of Einheit's plugins. Generated from crates/einheit-plugin-sdk/src/abi.rs by cbindgen; do not edit. */

#ifndef EINHEIT_PLUGIN_H
#define EINHEIT_PLUGIN_H

#include <stdarg.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>

// The ABI major version. A plugin built for another major version is refused at load.
#define EH_ABI_MAJOR 0

// The ABI minor version. While [`EH_ABI_MAJOR`] is 0, a plugin must match it exactly.
#define EH_ABI_MINOR 6

// A controller's answer: let the solve go on.
#define EH_CONTINUE 0

// A controller's answer: stop the solve.
#define EH_STOP 1









// The outcome of a call that can fail.
typedef int32_t EhStatus;

// The type of a setting's values, and of an [`EhValue`].
typedef uint32_t EhValueKind;

// The sense of a model's objective.
typedef uint32_t EhSense;

// A column's type.
typedef uint8_t EhColType;

// A solve's outcome.
typedef uint32_t EhSolveStatus;

// Why a solve stopped.
typedef uint32_t EhStopReason;

// The phase of a simplex solve a progress report comes from.
typedef uint32_t EhPhase;

// What a progress report marks.
typedef uint32_t EhProgressEvent;

// What a dual pricer asks the dual simplex to compute at each pivot: a bit set.
typedef uint32_t EhPricerRequests;

// What a primal pricer asks the primal simplex to compute at each pivot: a bit set.
typedef uint32_t EhPrimalRequests;

// A UTF-8 string that is not NUL-terminated. `ptr` may be null when `len` is 0.
typedef struct EhStr {
  // The first byte.
  const uint8_t *ptr;
  // The length in bytes.
  size_t len;
} EhStr;

// A setting's value. `kind` says which field holds it; the others are zero.
typedef struct EhValue {
  // Which field holds the value: [`EH_VALUE_BOOL`], [`EH_VALUE_INT`], [`EH_VALUE_FLOAT`] or
  // [`EH_VALUE_STR`].
  EhValueKind kind;
  // The value of a boolean: 0 or 1.
  uint8_t boolean;
  // The value of an integer.
  int64_t int_;
  // The value of a number.
  double float_;
  // The value of a string.
  struct EhStr string;
} EhValue;

// One setting an item declares. A run sets it under the item's place in the configuration tree,
// for a backend `lp.<plugin>.<item>.<key>`.
typedef struct EhSettingSpec {
  // This struct's size in bytes.
  size_t size;
  // The key: lower-case ASCII letters, digits, `-` and `_`, starting with a letter.
  struct EhStr key;
  // One sentence on what the setting does.
  struct EhStr help;
  // The type of its values; [`EH_VALUE_CHOICE`] for one of `choices`.
  EhValueKind kind;
  // The accepted strings when `kind` is [`EH_VALUE_CHOICE`].
  const struct EhStr *choices;
  // The number of `choices`.
  size_t n_choices;
  // The value when nothing sets it. A choice's default is a string.
  struct EhValue default_value;
} EhSettingSpec;

// One item of a plugin: a component Einheit can select by name.
typedef struct EhItem {
  // This struct's size in bytes.
  size_t size;
  // The item's kind, e.g. [`EH_KIND_LP_BACKEND`]. It says what `table` points to.
  struct EhStr kind;
  // The item's name within the plugin. Same characters as a plugin name.
  struct EhStr name;
  // The plugin's own data for this item, passed to the table's `create`.
  const void *data;
  // The function table for `kind`.
  const void *table;
  // The settings the item declares.
  const struct EhSettingSpec *settings;
  // The number of `settings`.
  size_t n_settings;
} EhItem;

// What [`EH_ENTRY_SYMBOL`] returns: a plugin's identity and items.
typedef struct EhPlugin {
  // This struct's size in bytes.
  size_t size;
  // The ABI major version the plugin was built for: [`EH_ABI_MAJOR`].
  uint32_t abi_major;
  // The ABI minor version the plugin was built for: [`EH_ABI_MINOR`].
  uint32_t abi_minor;
  // The plugin's name, which qualifies every item it has (`<plugin>.<item>`). Lower-case ASCII
  // letters, digits, `-` and `_`, starting with a letter.
  struct EhStr name;
  // The plugin's version, reported beside every solve it takes part in.
  struct EhStr version;
  // The plugin's items.
  const struct EhItem *items;
  // The number of `items`.
  size_t n_items;
} EhPlugin;

// The function every plugin exports as [`EH_ENTRY_SYMBOL`]. It returns a descriptor that stays
// valid while the library is loaded, and the same descriptor on every call.
typedef const struct EhPlugin *(*EhEntry)(void);

// Where a failing call reports why. Einheit provides it; a plugin calls `set` at most once per
// call with a message, which Einheit copies before `set` returns.
typedef struct EhError {
  // Einheit's own data, passed back to `set`.
  void *host;
  // Record the message.
  void (*set)(void *host,
              struct EhStr message);
} EhError;

// A value Einheit and a component of the same binary may hand each other without the C
// representation, such as the model or the solution as Einheit's own types.
//
// `token` is the address of a static in Einheit's binary. A component compiled into that binary
// recognizes it and may read `value` as the native type the field documents. A component in a
// loaded library has its own copy of that static at another address, so it never matches, and
// it must ignore `value`. Einheit's own parts use this to read the model without a copy and to
// return the solution with all its diagnostics.
typedef struct EhNative {
  // The identity of the binary that filled `value`; null when there is no native value.
  const void *token;
  // The native value; meaningful only to a component whose own token equals `token`.
  const void *value;
} EhNative;

// One configured setting, as an item's `create` receives it.
typedef struct EhConfigEntry {
  // The setting's key.
  struct EhStr key;
  // Its value: the declared default unless the run set it.
  struct EhValue value;
} EhConfigEntry;

// An item's settings, every declared key present.
typedef struct EhConfig {
  // The settings.
  const struct EhConfigEntry *entries;
  // The number of `entries`.
  size_t len;
} EhConfig;

// What an item's `create` has: the item's data, its settings, where to write the new state, and
// where to report an error. The tables spell this type out in their `create` fields, because the
// header generator writes a nullable function pointer only for an inline `Option<fn>`; the two
// are the same type.
typedef EhStatus (*EhCreate)(const void *data,
                             const struct EhConfig *config,
                             void **state,
                             struct EhError *error);

// Free a state `create` made.
typedef void (*EhDestroy)(void *state);

// A linear program: minimize or maximize `obj · x + obj_offset` subject to
// `row_lower <= A x <= row_upper` and `col_lower <= x <= col_upper`. Infinite bounds are IEEE
// infinities. `A` is stored by column: column `j`'s entries are `row_idx[k]`, `val[k]` for `k` in
// `col_ptr[j] .. col_ptr[j + 1]`.
typedef struct EhLp {
  // This struct's size in bytes.
  size_t size;
  // The model's name; may be empty.
  struct EhStr name;
  // [`EH_MINIMIZE`] or [`EH_MAXIMIZE`].
  EhSense sense;
  // The number of rows.
  size_t n_rows;
  // The number of columns.
  size_t n_cols;
  // The number of nonzeros in `A`: `col_ptr[n_cols]`.
  size_t nnz;
  // The objective's constant term.
  double obj_offset;
  // The objective, `n_cols` entries.
  const double *obj;
  // Where each column starts in `row_idx` and `val`, `n_cols + 1` entries.
  const size_t *col_ptr;
  // The row of each nonzero, `nnz` entries.
  const size_t *row_idx;
  // The value of each nonzero, `nnz` entries.
  const double *val;
  // Column lower bounds, `n_cols` entries.
  const double *col_lower;
  // Column upper bounds, `n_cols` entries.
  const double *col_upper;
  // Row lower bounds, `n_rows` entries.
  const double *row_lower;
  // Row upper bounds, `n_rows` entries.
  const double *row_upper;
  // Column types ([`EH_COL_CONTINUOUS`], …), `n_cols` entries.
  const EhColType *col_type;
  // For a component of Einheit's binary: the model as `einheit::Model`.
  struct EhNative native;
} EhLp;

// A solution, as an observer sees it at the end of a solve.
typedef struct EhSolution {
  // This struct's size in bytes.
  size_t size;
  // The outcome.
  EhSolveStatus status;
  // Why the solve stopped.
  EhStopReason stop_reason;
  // The objective value.
  double objective;
  // The primal point, `n_x` entries; null when there is none.
  const double *x;
  // The number of entries of `x`.
  size_t n_x;
  // The row duals, `n_row_duals` entries; null when there are none.
  const double *row_duals;
  // The number of entries of `row_duals`.
  size_t n_row_duals;
  // The simplex iterations, or the backend's own count of steps.
  uint64_t iterations;
  // For a component of Einheit's binary: the solution as `einheit::lp::Solution`.
  struct EhNative native;
} EhSolution;

// Where a backend writes its solution. Einheit provides it. A backend sets at least the status;
// every setter copies its arguments before it returns.
typedef struct EhSolutionSink {
  // This struct's size in bytes.
  size_t size;
  // Einheit's own data, passed back to every function.
  void *host;
  // The identity of Einheit's binary, as in [`EhNative::token`].
  const void *token;
  // Set the outcome and why the solve stopped.
  void (*set_status)(void *host,
                     EhSolveStatus status,
                     EhStopReason stop);
  // Set the objective value.
  void (*set_objective)(void *host,
                        double objective);
  // Set the primal point. [`EH_INVALID`] unless `len` is the model's number of columns.
  EhStatus (*set_x)(void *host,
                    const double *x,
                    size_t len);
  // Set the row duals. [`EH_INVALID`] unless `len` is the model's number of rows.
  EhStatus (*set_row_duals)(void *host,
                            const double *duals,
                            size_t len);
  // Set the iteration count.
  void (*set_iterations)(void *host,
                         uint64_t iterations);
  // For a component of Einheit's binary only: hand over the whole solution as a boxed
  // `einheit::lp::Solution`, which Einheit takes ownership of. A component in a loaded library
  // never calls it.
  void (*put_native)(void *host,
                     void *solution);
} EhSolutionSink;

// A progress report during an LP solve.
typedef struct EhProgress {
  // This struct's size in bytes.
  size_t size;
  // The phase.
  EhPhase phase;
  // What the report marks.
  EhProgressEvent event;
  // Iterations so far.
  uint64_t iterations;
  // The current objective value.
  double objective;
  // The current primal infeasibility.
  double primal_infeasibility;
  // The current dual infeasibility.
  double dual_infeasibility;
  // Seconds since the solve started.
  double elapsed;
} EhProgress;

// What an observer is told when a solve starts.
typedef struct EhSolveInfo {
  // This struct's size in bytes.
  size_t size;
  // The backend's qualified name.
  struct EhStr backend;
  // The model's number of rows.
  size_t rows;
  // The model's number of columns.
  size_t cols;
  // The model's number of nonzeros.
  size_t nonzeros;
} EhSolveInfo;

// A report from a search over many LPs, such as branch and bound.
typedef struct EhSearchEvent {
  // This struct's size in bytes.
  size_t size;
  // Nodes processed.
  uint64_t nodes;
  // Open nodes.
  size_t frontier;
  // 1 when `incumbent` holds a value.
  uint8_t has_incumbent;
  // The best solution's objective.
  double incumbent;
  // 1 when `dual_bound` holds a value.
  uint8_t has_dual_bound;
  // The best proven bound.
  double dual_bound;
  // 1 when `gap` holds a value.
  uint8_t has_gap;
  // The relative gap.
  double gap;
  // LP iterations so far.
  uint64_t lp_iterations;
  // Seconds since the search started.
  double elapsed;
} EhSearchEvent;

// What a backend's `solve` is handed besides the model.
typedef struct EhSolveCtx {
  // This struct's size in bytes.
  size_t size;
  // How many threads the backend may use, its own included.
  size_t threads;
  // The run's time limit in seconds; infinite for none.
  double time_limit;
  // The run's iteration limit; `u64::MAX` for none.
  uint64_t iteration_limit;
  // Einheit's own data, passed back to `report`.
  void *host;
  // Report progress to the run's observers and ask its controllers whether to go on:
  // [`EH_CONTINUE`] or [`EH_STOP`]. A backend that stops on [`EH_STOP`] reports
  // [`EH_STOP_CONTROLLER`].
  uint32_t (*report)(void *host,
                     const struct EhProgress *progress);
  // For a component of Einheit's binary: the run's options as `einheit::lp::Options`.
  struct EhNative native;
} EhSolveCtx;

// The table of an [`EH_KIND_LP_BACKEND`] item: something that solves a whole LP.
typedef struct EhLpBackendTable {
  // This struct's size in bytes.
  size_t size;
  // The tables of the built-in simplex's settings the backend reads, named as they sit under
  // `lp.simplex` (e.g. `presolve` for `lp.simplex.presolve.*`); `*` for all. A run that sets
  // anything else is refused while this backend is selected.
  const struct EhStr *reads;
  // The number of `reads`.
  size_t n_reads;
  // Create a backend.
  EhStatus (*create)(const void *data,
                     const struct EhConfig *config,
                     void **state,
                     struct EhError *error);
  // Free a backend.
  void (*destroy)(void *state);
  // Solve `lp`, writing the solution to `out`.
  EhStatus (*solve)(void *state,
                    const struct EhLp *lp,
                    const struct EhSolveCtx *ctx,
                    struct EhSolutionSink *out,
                    struct EhError *error);
} EhLpBackendTable;

// The table of an [`EH_KIND_OBSERVER`] item: something that watches solves. Every event is
// optional.
typedef struct EhObserverTable {
  // This struct's size in bytes.
  size_t size;
  // Create an observer.
  EhStatus (*create)(const void *data,
                     const struct EhConfig *config,
                     void **state,
                     struct EhError *error);
  // Free an observer.
  void (*destroy)(void *state);
  // A solve started.
  void (*on_solve_start)(void *state,
                         const struct EhSolveInfo *info);
  // A progress report.
  void (*on_progress)(void *state,
                      const struct EhProgress *progress);
  // A solve ended.
  void (*on_solve_end)(void *state,
                       const struct EhSolution *solution);
  // A search finished its root.
  void (*on_root)(void *state,
                  const struct EhSearchEvent *event);
  // A search found a better solution.
  void (*on_incumbent)(void *state,
                       const struct EhSearchEvent *event);
  // A search's periodic report.
  void (*on_nodes)(void *state,
                   const struct EhSearchEvent *event);
  // A search ended.
  void (*on_search_end)(void *state,
                        const struct EhSearchEvent *event);
} EhObserverTable;

// The table of an [`EH_KIND_CONTROLLER`] item: something that may stop a solve. A controller
// can only stop; the solve then reports that it was stopped and by which controller.
typedef struct EhControllerTable {
  // This struct's size in bytes.
  size_t size;
  // Create a controller.
  EhStatus (*create)(const void *data,
                     const struct EhConfig *config,
                     void **state,
                     struct EhError *error);
  // Free a controller.
  void (*destroy)(void *state);
  // Asked at each progress report of an LP solve: [`EH_CONTINUE`] or [`EH_STOP`].
  uint32_t (*poll)(void *state,
                   const struct EhProgress *progress);
  // Asked at each periodic report of a search: [`EH_CONTINUE`] or [`EH_STOP`].
  uint32_t (*poll_search)(void *state,
                          const struct EhSearchEvent *event);
} EhControllerTable;

// The rows a dual pricer chooses the leaving row from.
typedef struct EhLeavingView {
  // This struct's size in bytes.
  size_t size;
  // The number of basis rows.
  size_t n_rows;
  // Per basis row, the primal infeasibility of its basic variable past the feasibility
  // tolerance: `> 0` for a row that may leave, `0` for one that may not. `n_rows` entries.
  const double *infeasibility;
} EhLeavingView;

// One dual pivot, as a dual pricer's `update` sees it. Every vector is indexed by basis row and
// taken before the pivot.
typedef struct EhDualPivot {
  // This struct's size in bytes.
  size_t size;
  // The number of basis rows.
  size_t n_rows;
  // The leaving row `r`.
  size_t row;
  // The entering column `α = B⁻¹a_q`, `n_rows` entries; the pivot element is `column[row]`.
  const double *column;
  // `‖ρ‖² = ‖B⁻ᵀe_r‖²`, exact.
  double rho_norm2;
  // `τ = B⁻¹ρ`, `n_rows` entries, when the pricer requested [`EH_REQUEST_TAU`] and no
  // refactorization intervened; null otherwise.
  const double *tau;
} EhDualPivot;

// The table of an [`EH_KIND_DUAL_PRICER`] item: the dual simplex's leaving-row rule. Einheit
// creates one per solve and calls it from one thread at a time: `start` once (or `resume` on a
// warm-start handle's re-solve), `phase_start` as each dual phase begins, then `choose` for each
// leaving row, `update` after each pivot and `refactorized` after each refactorization. A pick
// that is not a row that may leave, or [`EH_NO_ROW`] while one exists, is replaced by the row
// with the largest infeasibility. The pricer owns the whole choice: the dual simplex's
// positive-edge preference applies to its own pricers only.
typedef struct EhDualPricerTable {
  // This struct's size in bytes.
  size_t size;
  // Create a pricer.
  EhStatus (*create)(const void *data,
                     const struct EhConfig *config,
                     void **state,
                     struct EhError *error);
  // Free a pricer.
  void (*destroy)(void *state);
  // What the pricer needs computed at each pivot ([`EH_REQUEST_TAU`]); absent means nothing.
  EhPricerRequests (*requests)(void *state);
  // A solve over `n_rows` basis rows starts. Optional.
  void (*start)(void *state,
                size_t n_rows);
  // Choose the leaving row: write its index, or [`EH_NO_ROW`], to `row`.
  EhStatus (*choose)(void *state,
                     const struct EhLeavingView *view,
                     size_t *row,
                     struct EhError *error);
  // The pivot on the chosen row has been taken. Optional.
  void (*update)(void *state,
                 const struct EhDualPivot *pivot);
  // A warm re-solve on a persistent warm-start handle continues with this state, left by the
  // handle's previous solve, instead of calling `start`. `same_basis` is 1 when it enters on the
  // basis that solve left on (weights kept for it are current), 0 when the basis was restored.
  // Optional; absent, einheit calls `start`.
  void (*resume)(void *state,
                 size_t n_rows,
                 uint8_t same_basis);
  // A dual phase starts: [`EH_PHASE_DUAL_1`] or [`EH_PHASE_DUAL_2`]. Optional.
  void (*phase_start)(void *state,
                      EhPhase phase);
  // The basis was refactorized from scratch: the same basis, a fresh factorization. Optional.
  void (*refactorized)(void *state);
} EhDualPricerTable;

// The variables a primal pricer chooses the entering variable from.
typedef struct EhEnteringView {
  // This struct's size in bytes.
  size_t size;
  // The number of variables: the model's columns, then one logical per row.
  size_t n_vars;
  // Per variable, its reduced cost when moving it would improve the objective, and `0` for a
  // variable that may not enter (a basic one, one at the bound its reduced cost points to, one
  // whose reduced cost is within the optimality tolerance). A negative entry enters by
  // increasing, a positive one by decreasing. `n_vars` entries.
  const double *reduced_cost;
} EhEnteringView;

// One primal pivot, as a primal pricer's `update` sees it.
typedef struct EhPrimalPivot {
  // This struct's size in bytes.
  size_t size;
  // The number of variables.
  size_t n_vars;
  // The variable that entered.
  size_t entering;
  // The variable that left the basis, or [`EH_NO_VARIABLE`] when the entering variable moved
  // to its other bound and the basis did not change.
  size_t leaving;
  // The pivot element, the entering column's entry in the leaving row.
  double pivot;
  // The pivot row `ρᵀa_j` for every variable `j`, `n_vars` entries, when the pricer requested
  // it ([`EH_REQUEST_PIVOT_ROW`]); null otherwise.
  const double *pivot_row;
} EhPrimalPivot;

// The table of an [`EH_KIND_PRIMAL_PRICER`] item: the primal simplex's entering-variable rule.
// Einheit creates one per solve and calls it from one thread at a time: `start` once, `choose`
// for each entering variable and `update` after each pivot. A pick whose view entry is `0`, or
// [`EH_NO_VARIABLE`] while a variable may enter, is replaced by the variable with the largest
// reduced cost. The direction follows the reduced cost's sign. After many degenerate pivots the
// primal simplex takes the first variable that may enter instead of asking, so it terminates
// whatever the pricer picks.
typedef struct EhPrimalPricerTable {
  // This struct's size in bytes.
  size_t size;
  // Create a pricer.
  EhStatus (*create)(const void *data,
                     const struct EhConfig *config,
                     void **state,
                     struct EhError *error);
  // Free a pricer.
  void (*destroy)(void *state);
  // What the pricer needs computed at each pivot ([`EH_REQUEST_PIVOT_ROW`]); absent means
  // nothing.
  EhPrimalRequests (*requests)(void *state);
  // A solve over `n_vars` variables starts. Optional.
  void (*start)(void *state,
                size_t n_vars);
  // Choose the entering variable: write its index, or [`EH_NO_VARIABLE`], to `variable`.
  EhStatus (*choose)(void *state,
                     const struct EhEnteringView *view,
                     size_t *variable,
                     struct EhError *error);
  // The pivot has been taken. Optional.
  void (*update)(void *state,
                 const struct EhPrimalPivot *pivot);
} EhPrimalPricerTable;

// The entering move a ratio test chooses the leaving row for. For basis row `i`, as the entering
// variable moves by `t` in direction `dir`, the basic variable of row `i` moves by
// `−dir·column[i]·t`.
typedef struct EhRatioView {
  // This struct's size in bytes.
  size_t size;
  // The number of basis rows.
  size_t n_rows;
  // The entering column `B⁻¹a_q`, `n_rows` entries.
  const double *column;
  // The value of each row's basic variable, `n_rows` entries.
  const double *basic_value;
  // The lower bound of each row's basic variable (`-inf` allowed), `n_rows` entries.
  const double *basic_lower;
  // The upper bound of each row's basic variable (`+inf` allowed), `n_rows` entries.
  const double *basic_upper;
  // `+1` when the entering variable increases, `−1` when it decreases.
  double dir;
  // The step at which the entering variable reaches its own other bound (`+inf` when there is
  // none).
  double entering_flip;
  // The primal feasibility tolerance: a row whose motion `|column[i]|` is at most this does not
  // block.
  double feas_tol;
} EhRatioView;

// The table of an [`EH_KIND_RATIO_TEST`] item: the primal simplex's leaving-row rule. Einheit
// creates one per solve and calls it from one thread at a time: `choose` for each entering move,
// `on_step` after each pivot that changed the basis, and `reset` as a phase starts and after each
// refactorization. The ratio test chooses the row; einheit takes the step to that row's bound
// (or to the entering variable's other bound for [`EH_RATIO_FLIP`]) and accepts it only when no
// basic variable then passes its bound by more than the feasibility tolerance. A choice that
// fails this, or is not a row that blocks, is replaced by the Harris two-pass test's.
typedef struct EhRatioTestTable {
  // This struct's size in bytes.
  size_t size;
  // Create a ratio test.
  EhStatus (*create)(const void *data,
                     const struct EhConfig *config,
                     void **state,
                     struct EhError *error);
  // Free a ratio test.
  void (*destroy)(void *state);
  // Choose the leaving row: write its index, [`EH_RATIO_FLIP`] or [`EH_RATIO_UNBOUNDED`] to
  // `choice`.
  EhStatus (*choose)(void *state,
                     const struct EhRatioView *view,
                     size_t *choice,
                     struct EhError *error);
  // A phase starts or the basis was refactorized. Optional.
  void (*reset)(void *state);
  // A pivot that changed the basis was taken. Optional.
  void (*on_step)(void *state);
} EhRatioTestTable;

// The call succeeded.
#define EH_OK 0

// The call failed; the message went to the call's [`EhError`].
#define EH_ERROR 1

// An argument was out of range (a vector of the wrong length, a non-finite value).
#define EH_INVALID 2

// `true` or `false`, in [`EhValue::boolean`].
#define EH_VALUE_BOOL 0

// A signed integer, in [`EhValue::int`].
#define EH_VALUE_INT 1

// A finite floating-point number, in [`EhValue::float`]; an integer is accepted for it too.
#define EH_VALUE_FLOAT 2

// A string, in [`EhValue::string`].
#define EH_VALUE_STR 3

// One of a setting's listed choices, in [`EhValue::string`]. Only a setting's kind is ever a
// choice; its values are strings.
#define EH_VALUE_CHOICE 4

// Minimize the objective.
#define EH_MINIMIZE 0

// Maximize the objective.
#define EH_MAXIMIZE 1

// A real-valued column.
#define EH_COL_CONTINUOUS 0

// An integer column.
#define EH_COL_INTEGER 1

// A binary column: integer with the box `[0, 1]`.
#define EH_COL_BINARY 2

// Solved to optimality.
#define EH_STATUS_OPTIMAL 0

// The model has no feasible point.
#define EH_STATUS_INFEASIBLE 1

// The objective is unbounded.
#define EH_STATUS_UNBOUNDED 2

// The solve stopped before it concluded; the stop reason says why.
#define EH_STATUS_STOPPED 3

// It concluded: optimal, infeasible or unbounded.
#define EH_STOP_CONCLUDED 0

// It reached its iteration limit.
#define EH_STOP_ITERATION_LIMIT 1

// It reached its time limit.
#define EH_STOP_TIME_LIMIT 2

// A controller stopped it.
#define EH_STOP_CONTROLLER 3

// It stopped for a numerical reason.
#define EH_STOP_NUMERICAL 4

// It stopped for another reason.
#define EH_STOP_OTHER 5

// Primal phase 1.
#define EH_PHASE_PRIMAL_1 0

// Primal phase 2.
#define EH_PHASE_PRIMAL_2 1

// Dual phase 1.
#define EH_PHASE_DUAL_1 2

// Dual phase 2.
#define EH_PHASE_DUAL_2 3

// A backend's own phase, outside the simplex.
#define EH_PHASE_OTHER 4

// The primal pass after dual phase 2 that removes shifted or perturbed costs.
#define EH_PHASE_CLEANUP 5

// A refactorization of the basis.
#define EH_EVENT_REFACTORIZATION 0

// The end of a phase.
#define EH_EVENT_PHASE_END 1

// A backend's own periodic report.
#define EH_EVENT_PERIODIC 2

// `τ = B⁻¹ρ`, the FTRAN of the leaving row's BTRAN image `ρ = B⁻ᵀe_r`: one extra FTRAN per pivot.
#define EH_REQUEST_TAU 1

// The pivot row `ρᵀA` of the leaving row: one extra BTRAN and a row of products per pivot.
#define EH_REQUEST_PIVOT_ROW 1

/* The string constants, which cbindgen cannot emit; `tests/header.rs` checks them against the
   crate. */
#define EH_ENTRY_SYMBOL "einheit_plugin_entry"
#define EH_KIND_LP_BACKEND "lp-backend"
#define EH_KIND_OBSERVER "observer"
#define EH_KIND_CONTROLLER "controller"
#define EH_KIND_DUAL_PRICER "dual-pricer"
#define EH_KIND_PRIMAL_PRICER "primal-pricer"
#define EH_KIND_RATIO_TEST "ratio-test"

/* A dual pricer's answer when no row may leave: `usize::MAX`, which cbindgen cannot write. */
#define EH_NO_ROW SIZE_MAX
/* A primal pricer's answer when no variable may enter: `usize::MAX`. */
#define EH_NO_VARIABLE SIZE_MAX
/* A ratio test's answers for a bound flip and for an unbounded move: `usize::MAX` and
   `usize::MAX - 1`. */
#define EH_RATIO_FLIP SIZE_MAX
#define EH_RATIO_UNBOUNDED (SIZE_MAX - 1)

/* Marks the one symbol a plugin exports. Build the plugin with hidden visibility, so nothing else
   is exported. */
#if defined(_WIN32)
#define EH_PLUGIN_EXPORT __declspec(dllexport)
#else
#define EH_PLUGIN_EXPORT __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* Defined by the plugin: its descriptor, valid for as long as the library is loaded. */
EH_PLUGIN_EXPORT const EhPlugin *einheit_plugin_entry(void);

#ifdef __cplusplus
}
#endif

#endif /* EINHEIT_PLUGIN_H */
