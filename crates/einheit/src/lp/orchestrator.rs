//! Solve orchestration — **Seam O** of the structural-approach framework
//! (ADR 0007 (Structural-approach seam (the swap framework that gates parallel structural
//! builds))).
//!
//! Every simplex pivot solves several linear systems against the basis factorization (the
//! [`Basis`] seam, ADR 0002 (Pluggable strategies)): the BTRAN `B⁻ᵀ e_p` that forms the pivot row, the PRICE projection
//! that follows it, and the **FTRAN trio** — the entering column `B⁻¹ a_q`, the bound-flip
//! (BFRT) pivotal-column FTRAN, and the DSE-τ FTRAN. *Which* factorization performs a solve is the
//! [`Basis`] seam (Seam F); ***how* the per-pivot solves are dispatched** — serially, overlapped,
//! or in parallel — is this seam, **Seam O**.
//!
//! The driver holds its orchestrator as a component resolved once per solve and calls it once per
//! solve operation, as it does its [`Pricing`] and [`RatioTest`] (ADR 0002 (Pluggable strategies)).
//! The **default** is [`Serial`]: a zero-sized, pass-through orchestrator whose methods forward
//! straight to the [`Basis`], so the per-pivot path makes the same solves in the same order it
//! always has (proven by the `refactor-gate` fingerprint). This module ships **only** that serial
//! orchestrator: it is the seam the structural approaches (HYDRA, CLEAVER) build into, not an
//! approach itself.
//!
//! ## What a parallel orchestrator will need (not built here)
//!
//! - **HYDRA** overlaps the FTRAN trio. The three solves are independent (same immutable `L`/`U`,
//!   different RHS, different output), so the overlap is **bit-identical** — *but* it has a hard
//!   precondition: a [`SparseLu`](crate::lp::basis::SparseLu) carries interior-mutable per-solve
//!   scratch behind `RefCell`, so it is `!Sync` and the trio cannot be spawned against one
//!   factorization today. The **scratch-hoist** (move the scratch into a per-thread `SolveContext`
//!   the orchestrator owns N-of) must land first, byte-identical to the serial path. See
//!   ADR 0007 (Structural-approach seam (the swap framework that gates parallel structural builds))
//!   §5.
//! - **CLEAVER** runs the PRICE projection in parallel over column slices of `A` — a Seam-F
//!   layout change plus a parallel-PRICE dispatch here.
//!
//! Both ride a shared, fabric-budgeted runtime (**SWARM**, a `rayon` resource) owned by the
//! parallel orchestrator — added when the first parallel approach lands, not in this serial
//! scaffolding.
//!
//! [`Basis`]: crate::lp::basis::Basis
//! [`Pricing`]: crate::lp::pricing::Pricing
//! [`RatioTest`]: crate::lp::ratio_test::RatioTest
// The driver holds its orchestrator as a component resolved once per solve and calls it once per
// solve operation, as it does its [`Pricing`] and [`RatioTest`] (ADR 0002 (Pluggable strategies)).
// The **shipped carry** is [`Serial`]: a zero-sized, pass-through orchestrator whose methods
// forward straight to the [`Basis`], so the per-pivot path makes the same solves in the same order
// it always has (proven by the `refactor-gate` fingerprint). This module ships
// **only** that serial carry: it is the seam the structural approaches (HYDRA, CLEAVER) build into,
// not an approach itself.
//
// - **HYDRA** overlaps the FTRAN trio. The three solves are independent (same immutable `L`/`U`,
//   different RHS, different output), so the overlap is **bit-identical** — *but* it has a hard
//   precondition: a [`SparseLu`](crate::lp::basis::SparseLu) carries interior-mutable per-solve scratch
//   behind `RefCell`, so it is `!Sync` and the trio cannot be spawned against one factorization
//   today. The **scratch-hoist** (move the scratch into a per-thread `SolveContext` the orchestrator
//   owns N-of) must land first, byte-identical to the serial carry. See ADR 0007 (Structural-approach seam (the swap framework that gates parallel structural builds)) §5.

use crate::lp::basis::{Basis, SparseVec};

/// The per-pivot **solve-orchestration** strategy (ADR 0007 (Structural-approach seam (the swap framework that gates parallel structural builds)), Seam O): how the linear systems of a
/// pivot are dispatched against the [`Basis`] factorization.
///
/// Each method performs one solve *through* the orchestrator instead of calling the [`Basis`]
/// directly, so an approach can change the dispatch (overlap, parallelize) without the driver
/// knowing. The solver holds its orchestrator and its factorization as components resolved once
/// per solve, so each method takes the factorization as `&dyn Basis` and stays decoupled from the
/// factorization choice (Seam F).
///
/// The default method bodies are the **serial pass-through**: they forward to the matching
/// [`Basis`] solve. The default [`Serial`] keeps every default, so it is a zero-cost indirection. A
/// parallel orchestrator overrides the methods (and, for the FTRAN trio, will add a batched entry
/// point alongside these once the scratch-hoist lands — see the module docs).
// The default method bodies are the **serial pass-through**: they forward to the matching
// [`Basis`] solve. The carry [`Serial`] keeps every default, so it is a zero-cost indirection.
// A parallel orchestrator overrides the methods (and, for the FTRAN trio, will add a batched entry
// point alongside these once the scratch-hoist lands — see the module docs).
pub trait SolveOrchestrator {
    /// The component's name, as [`Solution::composition`](crate::lp::Solution::composition) reports it.
    fn name(&self) -> &'static str {
        std::any::type_name::<Self>()
    }

    /// Dense FTRAN: solve `B x = rhs`, writing `x` into `out`. Serial pass-through by default.
    #[inline]
    fn ftran(&self, basis: &dyn Basis, rhs: &[f64], out: &mut [f64]) {
        basis.ftran(rhs, out);
    }

    /// FTRAN from a sparse right-hand side — see [`Basis::ftran_seeded`].
    fn ftran_seeded(
        &self,
        basis: &dyn Basis,
        seeds: &mut dyn Iterator<Item = (u32, f64)>,
        out: &mut [f64],
    ) {
        basis.ftran_seeded(seeds, out);
    }

    /// Dense BTRAN: solve `Bᵀ y = rhs`, writing `y` into `out`. Serial pass-through by default.
    #[inline]
    fn btran(&self, basis: &dyn Basis, rhs: &[f64], out: &mut [f64]) {
        basis.btran(rhs, out);
    }

    /// Hyper-sparse FTRAN (dual-form [`SparseVec`] in/out). Serial pass-through by default.
    #[inline]
    fn ftran_sparse(&self, basis: &dyn Basis, rhs: &SparseVec, out: &mut SparseVec) {
        basis.ftran_sparse(rhs, out);
    }

    /// Hyper-sparse FTRAN whose consumer reads the result densely — see
    /// [`Basis::ftran_sparse_dense_ok`]. Serial pass-through by default.
    #[inline]
    fn ftran_sparse_dense_ok(&self, basis: &dyn Basis, rhs: &SparseVec, out: &mut SparseVec) {
        basis.ftran_sparse_dense_ok(rhs, out);
    }

    /// Class-routed entering-column FTRAN — the `col_aq` solve class, routed on its own
    /// result-density estimate by a class-aware [`Basis`]. Serial pass-through by default.
    #[inline]
    fn ftran_sparse_col(&self, basis: &dyn Basis, rhs: &SparseVec, out: &mut SparseVec) {
        basis.ftran_sparse_col(rhs, out);
    }

    /// Hyper-sparse BTRAN (dual-form [`SparseVec`] in/out). Serial pass-through by default.
    #[inline]
    fn btran_sparse(&self, basis: &dyn Basis, rhs: &SparseVec, out: &mut SparseVec) {
        basis.btran_sparse(rhs, out);
    }
}

/// The **default** orchestrator
/// (ADR 0007 (Structural-approach seam (the swap framework that gates parallel structural builds))):
/// a zero-sized, serial pass-through. Every method is the trait default — it forwards each solve
/// straight to the [`Basis`], so the default composition `{Serial + SparseLu}` is
/// **byte-identical** to calling the factorization directly. This is the zero-overhead default a
/// structural approach must be measured faster than before it can replace it.
///
/// [`Basis`]: crate::lp::basis::Basis
// The **shipped carry** orchestrator (ADR 0007 (Structural-approach seam (the swap framework that gates parallel structural builds))): a zero-sized, serial pass-through. Every method
// is the trait default — it forwards each solve straight to the [`Basis`], so the default
// composition `{Serial + SparseLu}` is **byte-identical** to calling the factorization directly.
// This is the zero-overhead default the structural approaches must provably beat before any of
// them promotes (lever-promotion protocol).
#[derive(Debug, Default, Clone, Copy)]
pub struct Serial;

impl SolveOrchestrator for Serial {}

// ---------------------------------------------------------------------------------------------
// SWARM — the runtime-resource seam (ADR 0007 (Structural-approach seam (the swap framework that gates parallel structural builds))). A *resource*, not an algorithm: the worker pool a
// parallel orchestrator draws its threads from. Defined here as the seam shape; the carry needs
// none, and no `rayon` dependency is taken until a parallel orchestrator consumes it.
// ---------------------------------------------------------------------------------------------

/// **SWARM** (ADR 0007 (Structural-approach seam (the swap framework that gates parallel structural builds))): the execution substrate a parallel [`SolveOrchestrator`] draws worker
/// threads from. It carries **no algorithm and no numerics** — it only decides *where* work runs.
///
/// The single primitive is [`join`](Runtime::join) (the `rayon::join` shape, and the same
/// fork-join shape HiGHS uses for its own parallel FTRAN/BTRAN pair): run two closures, possibly in parallel, and collect both results. A parallel
/// orchestrator (HYDRA) will own a `Runtime` and `join` the independent FTRANs of the trio; the
/// carry [`Serial`] owns none.
///
/// The default needs **zero threads**, so the default runtime [`SerialRuntime`] constructs no pool
/// and runs `join` **serially** — the single-thread path stays thread-free
/// (ADR 0004 (Hot-path zero-overhead policy)). The real `rayon`-backed runtime — **one pool, sized
/// to the racing fabric's core budget** so `R` racers never multiply by `T` solve-threads — is
/// added with the first parallel orchestrator, behind a feature flag; this trait is the documented
/// injection point.
// The shipped carry needs **zero threads**, so the default runtime [`SerialRuntime`] constructs no
// pool and runs `join` **serially** — the single-thread carry path stays thread-free
// (ADR 0004 (Hot-path zero-overhead policy)). The real `rayon`-backed runtime — **one pool,
// sized to the racing fabric's core budget** so `R` racers never multiply by `T` solve-threads —
// is added with the first parallel orchestrator, behind a feature flag, by the performance
// engineer; this trait is the documented injection point.
pub trait Runtime {
    /// Run `a` and `b` — possibly concurrently — and return both results. The serial runtime runs
    /// them in order; a parallel runtime may overlap them. Intended for the independent FTRANs of a
    /// pivot, which read the same immutable factors and write disjoint outputs (so the overlap is
    /// bit-identical — *given the per-thread scratch-hoist precondition*, ADR 0007 (Structural-approach seam (the swap framework that gates parallel structural builds)) §5).
    fn join<A, B, RA, RB>(&self, a: A, b: B) -> (RA, RB)
    where
        A: FnOnce() -> RA,
        B: FnOnce() -> RB;
}

/// The default runtime: **no pool, no threads**. `join` runs the two closures serially, so the
/// default composition spawns nothing and the single-thread hot path is unchanged. A parallel,
/// `rayon`-backed [`Runtime`] replaces it under a parallel orchestrator.
// The carry runtime: **no pool, no threads**. `join` runs the two closures serially, so the
// default composition spawns nothing and the single-thread hot path is unchanged. A parallel,
// `rayon`-backed [`Runtime`] replaces it under a parallel orchestrator (perf owns that impl).
#[derive(Debug, Default, Clone, Copy)]
pub struct SerialRuntime;

impl Runtime for SerialRuntime {
    #[inline]
    fn join<A, B, RA, RB>(&self, a: A, b: B) -> (RA, RB)
    where
        A: FnOnce() -> RA,
        B: FnOnce() -> RB,
    {
        // Serial: no threads, no `rayon`. Same observable result as a parallel `join`, in order.
        (a(), b())
    }
}
