/* The item kinds of einheit-mip's search on Einheit's plugin ABI. Generated from crates/einheit-plugin-sdk/src/mip/abi.rs by cbindgen; do not edit. */

#ifndef EINHEIT_MIP_PLUGIN_H
#define EINHEIT_MIP_PLUGIN_H

#include <stdarg.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include "einheit_plugin.h"

// The item kind of a branching rule, whose table is an `EhMipBrancherTable`.
#define EH_KIND_MIP_BRANCHER "mip-brancher"

// The item kind of a primal heuristic, whose table is an `EhMipHeuristicTable`.
#define EH_KIND_MIP_HEURISTIC "mip-heuristic"

// The item kind of a cut separator, whose table is an `EhMipSeparatorTable`.
#define EH_KIND_MIP_SEPARATOR "mip-separator"

// The item kind of a lazy-constraint check, whose table is an `EhMipLazyTable`.
#define EH_KIND_MIP_LAZY "mip-lazy"


// A branch that lowered a column's upper bound.
#define EH_DOWN 0

// A branch that raised a column's lower bound.
#define EH_UP 1

// How einheit may call one state from several racers.
typedef uint32_t EhCalls;

// How an LP solve of [`EhMipCtx::solve_lp`] ended.
typedef uint32_t EhLpStatus;

// What a brancher decides.
typedef uint32_t EhBranchKind;

// When a heuristic runs at the root.
typedef uint32_t EhAtRoot;

// Whether a heuristic's cost is one the tree should wait for.
typedef uint32_t EhHeurKind;

// The data a heuristics job can carry, one bit each, for a heuristic's `pinned` and `live`
// masks.
typedef uint32_t EhJobItems;

// A column's bounds at a node.
typedef struct EhBound {
  // The column.
  size_t col;
  // Its lower bound.
  double lower;
  // Its upper bound.
  double upper;
} EhBound;

// A row's sides: `lower <= row <= upper`, an infinite side absent.
typedef struct EhRowSides {
  // The row.
  size_t row;
  // Its lower side.
  double lower;
  // Its upper side.
  double upper;
} EhRowSides;

// What [`EhMipCtx::solve_lp`] changes in the model's LP before it solves. Bounds and sides not
// named keep the values of the LP that produced the call's point: a node's bounds at a node.
typedef struct EhLpChanges {
  // This struct's size in bytes.
  size_t size;
  // Column bounds, `n_cols` entries; a later entry for the same column wins.
  const struct EhBound *cols;
  // The number of entries in `cols`.
  size_t n_cols;
  // Row sides, `n_rows` entries; a later entry for the same row wins.
  const struct EhRowSides *rows;
  // The number of entries in `rows`.
  size_t n_rows;
  // A new objective, one entry per column in the model's sense; null keeps the model's.
  const double *objective;
  // At most this many simplex iterations; 0 for no limit of the plugin's own.
  uint64_t max_iters;
  // At most this many seconds; infinite for no limit of the plugin's own. The solve never
  // runs past the search's own time limit.
  double time_limit;
} EhLpChanges;

// Where [`EhMipCtx::solve_lp`] writes its outcome. The plugin provides it, and the buffer `x`.
typedef struct EhLpResult {
  // This struct's size in bytes.
  size_t size;
  // How the solve ended.
  EhLpStatus status;
  // The optimal objective in the model's sense, its constant included; NaN unless optimal.
  double objective;
  // A buffer of `len` values for the optimal point; null when the plugin wants no point.
  // Written only when the solve is optimal.
  double *x;
  // The number of values `x` holds: the model's number of columns.
  size_t len;
  // Simplex iterations the solve took.
  uint64_t iters;
} EhLpResult;

// What every call of a search's item is handed besides its own arguments: the model, where the
// search stands, and a way to offer points.
typedef struct EhMipCtx {
  // This struct's size in bytes.
  size_t size;
  // The model the search runs on. Every point and row a call exchanges is over its columns.
  const EhLp *lp;
  // The racer making the call; 0 is the lead, which solves the root.
  size_t racer;
  // Nodes solved so far, by every racer.
  uint64_t nodes;
  // The incumbent over the model's columns, `lp.n_cols` entries; null when there is none.
  const double *incumbent;
  // The incumbent's objective in the model's sense; NaN when there is none.
  double incumbent_objective;
  // Seconds left in the solve; infinite when it has no time limit.
  double remaining;
  // Einheit's own data, passed back to `offer_point`.
  void *host;
  // Offer a point over the model's columns, `len` of them. Einheit verifies it on the model
  // and against every lazy-constraint check after the call returns, and installs it when it
  // holds and beats the incumbent. [`EH_INVALID`](crate::abi::EH_INVALID) unless
  // `len` is the model's number of columns and every value is finite.
  EhStatus (*offer_point)(void *host,
                          const double *x,
                          size_t len);
  // For a component of einheit's binary: the search's own state for this call.
  EhNative native;
  // Solve the model's LP with `changes` applied, warm from the basis of the LP that produced
  // the point the call was made from, and write the outcome to `result`. Null when the call
  // cannot lend an LP: everywhere but a heuristic's `run`. The racer's own LP is not touched.
  // [`EH_INVALID`](crate::abi::EH_INVALID) when a change names a column or row out of
  // range, has a non-finite objective entry or a NaN side, or puts a lower side above an upper
  // one, or when `result.x` is not null and `result.len` is not the model's number of columns.
  EhStatus (*solve_lp)(void *host,
                       const struct EhLpChanges *changes,
                       struct EhLpResult *result);
  // The bound changes of the node a heuristic's `run` is called at, from the model's bounds,
  // root first; a later entry for the same column wins. The list a brancher gets in
  // [`EhMipNode::bounds`] for that node. Empty (`n_node_bounds` 0) at the root and for every
  // call that is not a heuristic's `run`.
  const struct EhBound *node_bounds;
  // The number of `node_bounds`.
  size_t n_node_bounds;
  // The depth of the node a heuristic's `run` is called at; 0 at the root and for every call
  // that is not a heuristic's `run`.
  uint32_t node_depth;
} EhMipCtx;

// Where a separator or a lazy-constraint check writes rows. Einheit provides it and copies every
// row before `add_row` returns.
typedef struct EhRowSink {
  // This struct's size in bytes.
  size_t size;
  // Einheit's own data, passed back to `add_row`.
  void *host;
  // Add the row `lower <= sum vals[k] * x[cols[k]] <= upper` over `len` entries; an infinite
  // side is absent. [`EH_INVALID`](crate::abi::EH_INVALID), with the row refused, when
  // a column is out of range or repeated, a coefficient or a finite side is not finite, both
  // sides are infinite, or `lower > upper`.
  EhStatus (*add_row)(void *host,
                      const size_t *cols,
                      const double *vals,
                      size_t len,
                      double lower,
                      double upper);
} EhRowSink;

// A node whose LP point a brancher decides on.
typedef struct EhMipNode {
  // This struct's size in bytes.
  size_t size;
  // The node's depth; the root is 0.
  uint32_t depth;
  // The node LP's optimal point, `n_x` entries.
  const double *x;
  // The number of entries of `x`: the model's number of columns.
  size_t n_x;
  // The node LP's objective in the model's sense.
  double objective;
  // The node's bound changes from the model's bounds, root first; a later entry for the same
  // column wins.
  const struct EhBound *bounds;
  // The number of `bounds`.
  size_t n_bounds;
  // A value within this distance of an integer counts as integral.
  double int_tol;
  // For a component of einheit's binary: the search's own view of the node.
  EhNative native;
} EhMipNode;

// A brancher's decision, which einheit initializes to [`EH_BRANCH_DEFAULT`] before the call.
typedef struct EhBranch {
  // This struct's size in bytes.
  size_t size;
  // [`EH_BRANCH_DEFAULT`] or [`EH_BRANCH_ON`].
  EhBranchKind kind;
  // The column to branch on.
  size_t col;
  // The value to branch at.
  double value;
} EhBranch;

// The table of an [`EH_KIND_MIP_BRANCHER`] item: decides how a node branches. One state per
// racer, called from that racer's thread only.
typedef struct EhMipBrancherTable {
  // This struct's size in bytes.
  size_t size;
  // Create a brancher; the core ABI's `EhCreate`, spelled out so the header declares a
  // function pointer that may be null.
  EhStatus (*create)(const void *data,
                     const EhConfig *config,
                     void **state,
                     EhError *error);
  // Free a brancher.
  void (*destroy)(void *state);
  // A state for another racer, starting from this one's: what it learned so far, or a share of
  // it. Absent: each racer's state is created anew.
  EhStatus (*fork)(void *state,
                   void **forked,
                   EhError *error);
  // Decide how `node` branches, writing the decision to `out`.
  EhStatus (*branch)(void *state,
                     const struct EhMipCtx *ctx,
                     const struct EhMipNode *node,
                     struct EhBranch *out,
                     EhError *error);
  // After a child LP solved: its parent branched `col` in direction `dir` ([`EH_DOWN`] or
  // [`EH_UP`]) across a rounding distance `distance`, and the LP bound rose by `gain >= 0` in
  // the minimization sense. Optional.
  void (*observe)(void *state,
                  size_t col,
                  uint32_t dir,
                  double distance,
                  double gain);
} EhMipBrancherTable;

// The table of an [`EH_KIND_MIP_HEURISTIC`] item: proposes points through
// [`EhMipCtx::offer_point`], with the incumbent in view.
typedef struct EhMipHeuristicTable {
  // This struct's size in bytes.
  size_t size;
  // Create a heuristic.
  EhStatus (*create)(const void *data,
                     const EhConfig *config,
                     void **state,
                     EhError *error);
  // Free a heuristic.
  void (*destroy)(void *state);
  // How several racers may call the state: [`EH_CALLS_SERIAL`] or [`EH_CALLS_CONCURRENT`].
  EhCalls calls;
  // When it runs at the root: [`EH_ROOT_INLINE`], [`EH_ROOT_DEFER`] or [`EH_ROOT_NEVER`].
  EhAtRoot at_root;
  // Also run at every this-many-th node each racer solves, from the node's point; 0 for
  // never.
  uint64_t node_every;
  // Run from the LP point `x`, `len` entries.
  EhStatus (*run)(void *state,
                  const struct EhMipCtx *ctx,
                  const double *x,
                  size_t len,
                  EhError *error);
  // Whether the search should wait for it: [`EH_HEUR_DEFERRED`] or [`EH_HEUR_LOCAL`].
  EhHeurKind kind;
  // The items it reads as they were when a job was posted (`EH_JOB_*` bits).
  EhJobItems pinned;
  // The items it reads as they are when it runs (`EH_JOB_*` bits), none of them in `pinned`.
  EhJobItems live;
} EhMipHeuristicTable;

// The table of an [`EH_KIND_MIP_SEPARATOR`] item: rows valid for every integer-feasible point
// that cut off an LP point. At the root they enter the cut loop's candidates and go through the
// same selection and pool as einheit's own cuts; at a node the selected ones join every racer's
// relaxation and the node is solved again.
typedef struct EhMipSeparatorTable {
  // This struct's size in bytes.
  size_t size;
  // Create a separator.
  EhStatus (*create)(const void *data,
                     const EhConfig *config,
                     void **state,
                     EhError *error);
  // Free a separator.
  void (*destroy)(void *state);
  // How several racers may call the state: [`EH_CALLS_SERIAL`] or [`EH_CALLS_CONCURRENT`].
  EhCalls calls;
  // Also separate at every this-many-th node each racer solves; 0 for the root only.
  uint64_t node_every;
  // Separate the LP point `x`, `len` entries, writing rows to `rows`.
  EhStatus (*separate)(void *state,
                       const struct EhMipCtx *ctx,
                       const double *x,
                       size_t len,
                       struct EhRowSink *rows,
                       EhError *error);
} EhMipSeparatorTable;

// The table of an [`EH_KIND_MIP_LAZY`] item: constraints the model leaves out and the search
// needs for correctness. Called at every point the search would install as its incumbent.
typedef struct EhMipLazyTable {
  // This struct's size in bytes.
  size_t size;
  // Create a check.
  EhStatus (*create)(const void *data,
                     const EhConfig *config,
                     void **state,
                     EhError *error);
  // Free a check.
  void (*destroy)(void *state);
  // How several racers may call the state: [`EH_CALLS_SERIAL`] or [`EH_CALLS_CONCURRENT`].
  EhCalls calls;
  // Check the integer-feasible point `x`, `len` entries: write the rows it violates to `rows`.
  // Writing none accepts `x`. The rows join every racer's relaxation and stay for the rest of
  // the solve. Writing rows of which `x` violates none rejects `x` and leaves the node it came
  // from without a proof.
  EhStatus (*check)(void *state,
                    const struct EhMipCtx *ctx,
                    const double *x,
                    size_t len,
                    struct EhRowSink *rows,
                    EhError *error);
} EhMipLazyTable;

// One call at a time: einheit holds a lock around every call.
#define EH_CALLS_SERIAL 0

// Calls from several racers at once: the item keeps its state safe itself.
#define EH_CALLS_CONCURRENT 1

// Solved to a proven optimum.
#define EH_LP_OPTIMAL 0

// Proven to have no feasible point.
#define EH_LP_INFEASIBLE 1

// Feasible, and the objective is unbounded.
#define EH_LP_UNBOUNDED 2

// Stopped at the iteration or time limit before a conclusion.
#define EH_LP_LIMIT 3

// Leave the choice to einheit: the most fractional integer column, or none when the point is
// integral.
#define EH_BRANCH_DEFAULT 0

// Branch on [`EhBranch::col`] at [`EhBranch::value`]: one child with `x[col] <= floor(value)`
// and one with `x[col] >= ceil(value)`. Einheit takes it when `col` is an integer column,
// `value` is not integral and lies strictly inside the column's bounds at the node; otherwise it
// branches as for [`EH_BRANCH_DEFAULT`].
#define EH_BRANCH_ON 1

// On the lead, after the root's cut loop and before the tree starts.
#define EH_ROOT_INLINE 0

// On the heuristics queue's time, beside the racers, when the search has a queue; inline
// otherwise.
#define EH_ROOT_DEFER 1

// Not at the root.
#define EH_ROOT_NEVER 2

// Posted to the heuristics queue when the search has one; run between nodes otherwise.
#define EH_HEUR_DEFERRED 0

// Run inline by the racer that calls it, which waits for it.
#define EH_HEUR_LOCAL 1

// The LP point of the node the job was posted from.
#define EH_JOB_NODE_POINT (1 << 0)

// That node's optimal basis.
#define EH_JOB_NODE_BASIS (1 << 1)

// That node's local column bounds.
#define EH_JOB_NODE_BOUNDS (1 << 2)

// The incumbent's objective and point in the original model.
#define EH_JOB_INCUMBENT (1 << 3)

// The incumbent's point in the searched (presolved) model.
#define EH_JOB_SEARCH_POINT (1 << 4)

// The incumbents the search point replaced, newest first.
#define EH_JOB_SOLUTION_POOL (1 << 5)

// The root LP's point.
#define EH_JOB_ROOT_POINT (1 << 6)

// The job's work budget.
#define EH_JOB_BUDGET (1 << 7)

// The objective cutoff a new point must beat.
#define EH_JOB_CUTOFF (1 << 8)

// Every item's bit.
#define EH_JOB_ALL ((1 << 9) - 1)

#endif  /* EINHEIT_MIP_PLUGIN_H */
