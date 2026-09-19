//! **Composing a strategy identity as a type.**
//!
//! A solve runs one *composition* of the nine pluggable seams (ADR 0002 (Pluggable strategies)):
//! [`Basis`] · [`Pricing`] · [`RatioTest`] · [`SolveOrchestrator`] · [`DualPricer`] ·
//! [`DualRatioTest`] · [`DualPhase1`] · [`Scaler`] · [`Presolver`]. The runtime facade ([`solve`],
//! driven by [`Options`]) picks among the compositions *compiled into the crate*; this module is the
//! other door — a composition **named as a type**, which is what lets a type from outside the crate
//! take one of the nine seats.
//!
//! ## The three pieces
//!
//! - [`Composition`] — a trait whose nine associated types *are* the composition. It carries no
//!   values: every seat is a type, and the solve constructs each strategy fresh through
//!   [`Strategy::fresh`]. The whole identity is therefore known at compile time and the solve is
//!   monomorphized on it, exactly as the facade's own erase boundary does — there is no `dyn` and
//!   no per-iteration indirection on this path.
//! - [`Carry`] — the shipped composition, public and nameable. `solve_as::<Carry>` under
//!   `Options::default()` runs the same monomorphization as [`solve`], and
//!   [`carry_composition`] is its name.
//! - The `With*` **forwarding adapters** — one per seat. `WithDualPricer<C, DP>` is the
//!   composition `C` with its dual pricer replaced by `DP` and the other eight seats forwarded
//!   unchanged. They nest, so a one-knob override is a type alias, and [`compose!`] spells the
//!   nest by seat name.
//!
//! ```
//! use einheit_lp::simplex::{Carry, Options, WithDualPricer, solve_as};
//! use einheit_lp::{DualDantzig, LpBuilder, Sense, Status};
//!
//! // The carry with the dual pricer swapped for Dantzig; everything else is the carry's.
//! type DantzigRun = WithDualPricer<Carry, DualDantzig>;
//!
//! let mut b = LpBuilder::new();
//! b.sense(Sense::Maximize);
//! let x = b.add_var("x", 3.0, 0.0, f64::INFINITY);
//! let y = b.add_var("y", 2.0, 0.0, f64::INFINITY);
//! b.add_constraint("c1", &[(x, 1.0), (y, 1.0)], f64::NEG_INFINITY, 4.0);
//! b.add_constraint("c2", &[(x, 1.0), (y, 3.0)], f64::NEG_INFINITY, 6.0);
//! let lp = b.build().unwrap();
//!
//! let sol = solve_as::<DantzigRun>(&lp, &Options::default());
//! assert_eq!(sol.status, Status::Optimal);
//! assert!((sol.objective - 12.0).abs() < 1e-6);
//! assert!(sol.composition.contains("DualDantzig"));
//! ```
//!
//! ## What `Options` still does on this path
//!
//! `Options` keeps every tolerance, resource limit, pipeline switch (`presolve`, `scale`,
//! `driver`) and per-strategy `Config`; a composed solve reads all of them. What it no longer
//! decides is the **identity** of the seven strategy seats the type names: the runtime selectors
//! `edge_weight`, `dual_phase1`, `dual.ratio.bound_flip` and `dual.ratio.movability_screen` are
//! inert under [`solve_as`], because the composition has already answered the question they ask.
//! [`Solution::composition`] reports what actually ran, so a caller can hold a composed solve to
//! its type.
//!
//! ## Why a trait of associated types and not a builder
//!
//! A runtime builder would carry the composition as values and dispatch on them per solve — the
//! zero-overhead thesis of ADR 0002 (Pluggable strategies) is precisely that the composition is a
//! *type*. A type-state builder keeps the type but spells every seat positionally: overriding the
//! sixth seat means naming the first five. Associated types plus forwarding adapters give one-knob
//! override without either cost: the adapter names the seat it changes and forwards the rest.
//! Type-parameter defaults cannot do this in Rust — they are positional and only trailing ones may
//! be omitted.

use std::any::type_name;
use std::marker::PhantomData;

use crate::basis::{Basis, DenseInverse, SparseLu};
use crate::dual_phase1::{BoundFlipPhase1, CostShiftPhase1, DualPhase1};
use crate::dual_pricing::{DualDantzig, DualDevex, DualPricer, DualSteepestEdge};
use crate::dual_ratio_test::{
    DualBfrtRatio, DualBfrtScreenedRatio, DualRatioTest, DualTextbookRatio,
};
use crate::model::Lp;
use crate::orchestrator::{Serial, SolveOrchestrator};
use crate::presolve::{DefaultPresolve, IdentityPresolve, Presolver};
use crate::pricing::{Dantzig, Devex, Pricing};
use crate::ratio_test::{Expand, Harris, RatioTest, Standard};
use crate::scaling::{GeometricMean, Scaler};

#[allow(unused_imports)] // rustdoc link targets
use crate::{
    simplex::{Options, carry_composition, solve, solve_as},
    solution::Solution,
};

/// A strategy that can construct itself fresh for a solve.
///
/// The composition path names strategies as **types**, so the solve — not the caller — has to
/// build each one; this is the one constructor it calls. Most strategies are zero-sized markers
/// whose `fresh` is `Self`; a factorization sizes itself from the model
/// (`SparseLu::new(lp.num_rows())`); a strategy with tuning may read its `Config` off `opts`.
///
/// A type from outside the crate takes a seat by implementing its seam trait **and** this one:
///
/// ```
/// use einheit_lp::simplex::{Options, Strategy};
/// use einheit_lp::{DualPricer, Lp};
///
/// struct MyPricer;
///
/// impl DualPricer for MyPricer {
///     type Config = ();
///     const USES_EDGE_WEIGHTS: bool = false;
///     const USES_STEEPEST_EDGE: bool = false;
///     const USES_DEVEX: bool = false;
/// }
///
/// impl Strategy for MyPricer {
///     fn fresh(_lp: &Lp, _opts: &Options) -> Self {
///         Self
///     }
/// }
/// ```
///
/// There is deliberately no blanket impl over `Default`: the shipped presolver's `Default` is not
/// its shipped configuration (`DefaultPresolve::shipped()` is), and a constructor that silently
/// picked the wrong one would be worse than one line of boilerplate.
pub trait Strategy: Sized {
    /// Construct the strategy for a solve of `lp` under `opts`.
    fn fresh(lp: &Lp, opts: &Options) -> Self;
}

/// A strategy composition, named as a type: one type per seam seat, nothing at runtime.
///
/// Implement it directly to name a whole composition, or start from [`Carry`] and override seats
/// with the `With*` adapters (or [`compose!`]). Run it with [`solve_as`].
pub trait Composition {
    /// Seam F — the basis factorization the per-pivot FTRAN/BTRAN run against.
    type Basis: Basis + Strategy;
    /// The primal entering-variable rule.
    type Pricing: Pricing + Strategy;
    /// The primal leaving-variable rule.
    type RatioTest: RatioTest + Strategy;
    /// Seam O — how the per-pivot linear-algebra block is dispatched.
    type Orchestrator: SolveOrchestrator + Strategy;
    /// The dual leaving-row (edge-weight) rule.
    type DualPricer: DualPricer + Strategy;
    /// The dual leaving-step (CHUZC) rule.
    type DualRatioTest: DualRatioTest + Strategy;
    /// How the dual driver reaches dual feasibility.
    type DualPhase1: DualPhase1 + Strategy;
    /// The matrix scaler applied before the solve when `Options::scale` is set.
    type Scaler: Scaler + Strategy;
    /// The presolver run before the solve when `Options::presolve` resolves to on.
    type Presolver: Presolver + Strategy;

    /// The composition's name: the type name of its seven per-pivot strategy seats, in the order
    /// the solver's own type parameters take them. This is the same string
    /// [`Solution::composition`] reports for a solve that ran this composition, so the two can be
    /// compared directly.
    ///
    /// The scaler and presolver are pipeline stages rather than per-pivot seats and are not part of
    /// the name; a solve reports whether scaling fired through `Solution::scaling_applied`.
    #[must_use]
    fn name() -> &'static str {
        type_name::<(
            Self::Basis,
            Self::Pricing,
            Self::RatioTest,
            Self::Orchestrator,
            Self::DualPricer,
            Self::DualRatioTest,
            Self::DualPhase1,
        )>()
    }
}

/// **The shipped carry, as a public type.** The nine strategy choices `Options::default()` runs
/// with, written down once so a reader can see the whole composition in one place, a test can hold
/// the binary to it ([`carry_composition`]), and a caller can compose against it.
///
/// Changing the carry is of course allowed; it just cannot happen *silently*. A deliberate
/// promotion updates this composition in the same PR as the default it promotes, exactly as a lever
/// promotion re-captures the behaviour fingerprint.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct Carry;

impl Composition for Carry {
    type Basis = SparseLu;
    type Pricing = Devex;
    type RatioTest = Standard;
    type Orchestrator = Serial;
    type DualPricer = DualSteepestEdge;
    // ADR 0039 (fixed nonbasics are refused dual ratio-test candidacy (the movability screen)): the
    // movability screen was promoted, so the carry's dual ratio test is the screened arm.
    // `DualBfrtRatio` remains the unscreened composition, reachable via
    // `dual_simplex.ratio_test.movability_screen = "off"` on the facade or `WithDualRatioTest<Carry, DualBfrtRatio>` here.
    type DualRatioTest = DualBfrtScreenedRatio;
    type DualPhase1 = BoundFlipPhase1;
    type Scaler = GeometricMean;
    type Presolver = DefaultPresolve;
}

// ---------------------------------------------------------------------------------------------
// The forwarding adapters: one per seat, each overriding exactly that seat.
// ---------------------------------------------------------------------------------------------

macro_rules! forwarding_adapter {
    (
        $(#[$meta:meta])*
        $name:ident, $seat:ident, $bound:path,
        [$($other:ident),* $(,)?]
    ) => {
        $(#[$meta])*
        pub struct $name<C, T>(PhantomData<fn() -> (C, T)>);

        impl<C: Composition, T: $bound + Strategy> Composition for $name<C, T> {
            type $seat = T;
            $(type $other = <C as Composition>::$other;)*
        }
    };
}

forwarding_adapter!(
    /// `C` with its [`Basis`] (Seam F) replaced by `T`; the other eight seats are `C`'s.
    WithBasis, Basis, Basis,
    [Pricing, RatioTest, Orchestrator, DualPricer, DualRatioTest, DualPhase1, Scaler, Presolver]
);
forwarding_adapter!(
    /// `C` with its primal [`Pricing`] rule replaced by `T`; the other eight seats are `C`'s.
    WithPricing, Pricing, Pricing,
    [Basis, RatioTest, Orchestrator, DualPricer, DualRatioTest, DualPhase1, Scaler, Presolver]
);
forwarding_adapter!(
    /// `C` with its primal [`RatioTest`] replaced by `T`; the other eight seats are `C`'s.
    WithRatioTest, RatioTest, RatioTest,
    [Basis, Pricing, Orchestrator, DualPricer, DualRatioTest, DualPhase1, Scaler, Presolver]
);
forwarding_adapter!(
    /// `C` with its [`SolveOrchestrator`] (Seam O) replaced by `T`; the other eight seats are `C`'s.
    WithOrchestrator, Orchestrator, SolveOrchestrator,
    [Basis, Pricing, RatioTest, DualPricer, DualRatioTest, DualPhase1, Scaler, Presolver]
);
forwarding_adapter!(
    /// `C` with its [`DualPricer`] replaced by `T`; the other eight seats are `C`'s.
    WithDualPricer, DualPricer, DualPricer,
    [Basis, Pricing, RatioTest, Orchestrator, DualRatioTest, DualPhase1, Scaler, Presolver]
);
forwarding_adapter!(
    /// `C` with its [`DualRatioTest`] replaced by `T`; the other eight seats are `C`'s.
    WithDualRatioTest, DualRatioTest, DualRatioTest,
    [Basis, Pricing, RatioTest, Orchestrator, DualPricer, DualPhase1, Scaler, Presolver]
);
forwarding_adapter!(
    /// `C` with its [`DualPhase1`] rule replaced by `T`; the other eight seats are `C`'s.
    WithDualPhase1, DualPhase1, DualPhase1,
    [Basis, Pricing, RatioTest, Orchestrator, DualPricer, DualRatioTest, Scaler, Presolver]
);
forwarding_adapter!(
    /// `C` with its [`Scaler`] replaced by `T`; the other eight seats are `C`'s.
    WithScaler, Scaler, Scaler,
    [Basis, Pricing, RatioTest, Orchestrator, DualPricer, DualRatioTest, DualPhase1, Presolver]
);
forwarding_adapter!(
    /// `C` with its [`Presolver`] replaced by `T`; the other eight seats are `C`'s.
    WithPresolver, Presolver, Presolver,
    [Basis, Pricing, RatioTest, Orchestrator, DualPricer, DualRatioTest, DualPhase1, Scaler]
);

/// Spell a nest of forwarding adapters by seat name.
///
/// `compose!(Base, seat = Type, …)` wraps `Base` in one `With*` adapter per `seat = Type` pair,
/// innermost first, so the pairs read as a list of overrides on `Base`. The seat names are the
/// [`Composition`] associated types in snake case: `basis`, `pricing`, `ratio_test`,
/// `orchestrator`, `dual_pricer`, `dual_ratio_test`, `dual_phase1`, `scaler`, `presolver`.
///
/// ```
/// use einheit_lp::simplex::{Carry, Options, compose, solve_as};
/// use einheit_lp::{DualDantzig, Harris, LpBuilder, Sense, Status};
///
/// type Run = compose!(Carry, dual_pricer = DualDantzig, ratio_test = Harris);
///
/// let mut b = LpBuilder::new();
/// b.sense(Sense::Maximize);
/// let x = b.add_var("x", 3.0, 0.0, f64::INFINITY);
/// let y = b.add_var("y", 2.0, 0.0, f64::INFINITY);
/// b.add_constraint("c1", &[(x, 1.0), (y, 1.0)], f64::NEG_INFINITY, 4.0);
/// b.add_constraint("c2", &[(x, 1.0), (y, 3.0)], f64::NEG_INFINITY, 6.0);
/// let lp = b.build().unwrap();
///
/// let sol = solve_as::<Run>(&lp, &Options::default());
/// assert_eq!(sol.status, Status::Optimal);
/// assert!(sol.composition.contains("DualDantzig") && sol.composition.contains("Harris"));
/// ```
#[macro_export]
macro_rules! compose {
    ($base:ty $(,)?) => { $base };
    ($base:ty, basis = $t:ty $(, $($rest:tt)*)?) => {
        $crate::compose!($crate::simplex::WithBasis<$base, $t> $(, $($rest)*)?)
    };
    ($base:ty, pricing = $t:ty $(, $($rest:tt)*)?) => {
        $crate::compose!($crate::simplex::WithPricing<$base, $t> $(, $($rest)*)?)
    };
    ($base:ty, ratio_test = $t:ty $(, $($rest:tt)*)?) => {
        $crate::compose!($crate::simplex::WithRatioTest<$base, $t> $(, $($rest)*)?)
    };
    ($base:ty, orchestrator = $t:ty $(, $($rest:tt)*)?) => {
        $crate::compose!($crate::simplex::WithOrchestrator<$base, $t> $(, $($rest)*)?)
    };
    ($base:ty, dual_pricer = $t:ty $(, $($rest:tt)*)?) => {
        $crate::compose!($crate::simplex::WithDualPricer<$base, $t> $(, $($rest)*)?)
    };
    ($base:ty, dual_ratio_test = $t:ty $(, $($rest:tt)*)?) => {
        $crate::compose!($crate::simplex::WithDualRatioTest<$base, $t> $(, $($rest)*)?)
    };
    ($base:ty, dual_phase1 = $t:ty $(, $($rest:tt)*)?) => {
        $crate::compose!($crate::simplex::WithDualPhase1<$base, $t> $(, $($rest)*)?)
    };
    ($base:ty, scaler = $t:ty $(, $($rest:tt)*)?) => {
        $crate::compose!($crate::simplex::WithScaler<$base, $t> $(, $($rest)*)?)
    };
    ($base:ty, presolver = $t:ty $(, $($rest:tt)*)?) => {
        $crate::compose!($crate::simplex::WithPresolver<$base, $t> $(, $($rest)*)?)
    };
}

// The macro is `#[macro_export]`ed at the crate root; this makes `simplex::compose` a path too.
pub use crate::compose;

// ---------------------------------------------------------------------------------------------
// `Strategy` for every shipped strategy, so each can take a seat by name.
// ---------------------------------------------------------------------------------------------

/// Zero-sized (or model-independent) strategies: `fresh` is `Default`, spelled explicitly per type
/// rather than as a blanket impl (see [`Strategy`]).
macro_rules! fresh_is_default {
    ($($t:ty),* $(,)?) => {
        $(impl Strategy for $t {
            #[inline]
            fn fresh(_lp: &Lp, _opts: &Options) -> Self {
                Self::default()
            }
        })*
    };
}

fresh_is_default!(
    Devex,
    Dantzig,
    Standard,
    Harris,
    Expand,
    Serial,
    DualSteepestEdge,
    DualDantzig,
    DualDevex,
    DualBfrtRatio,
    DualBfrtScreenedRatio,
    DualTextbookRatio,
    BoundFlipPhase1,
    CostShiftPhase1,
    GeometricMean,
    IdentityPresolve,
);

impl Strategy for SparseLu {
    /// Sized from the model it is handed — the reduced model when presolve ran, so a composed
    /// solve never sees a basis sized for the wrong row count.
    #[inline]
    fn fresh(lp: &Lp, _opts: &Options) -> Self {
        Self::new(lp.num_rows())
    }
}

impl Strategy for DenseInverse {
    #[inline]
    fn fresh(lp: &Lp, _opts: &Options) -> Self {
        Self::neg_identity(lp.num_rows())
    }
}

impl Strategy for DefaultPresolve {
    /// The shipped configuration, not `Default::default()` — the same presolver [`solve`] runs.
    #[inline]
    fn fresh(_lp: &Lp, _opts: &Options) -> Self {
        Self::shipped()
    }
}

#[cfg(test)]
mod tests {
    use std::any::TypeId;

    use super::*;

    /// A composition's name is the solver's seven-tuple type name, so the pin and the reporter
    /// compare the same rendering.
    #[test]
    fn carry_name_is_the_seven_seat_type_name() {
        assert_eq!(
            Carry::name(),
            type_name::<(
                SparseLu,
                Devex,
                Standard,
                Serial,
                DualSteepestEdge,
                DualBfrtScreenedRatio,
                BoundFlipPhase1,
            )>()
        );
    }

    /// The macro nests innermost-first, and a nest of overrides lands every override.
    #[test]
    fn compose_macro_lands_every_override() {
        type Run = compose!(
            Carry,
            dual_pricer = DualDantzig,
            ratio_test = Harris,
            presolver = IdentityPresolve
        );
        assert_eq!(
            TypeId::of::<<Run as Composition>::DualPricer>(),
            TypeId::of::<DualDantzig>()
        );
        assert_eq!(
            TypeId::of::<<Run as Composition>::RatioTest>(),
            TypeId::of::<Harris>()
        );
        assert_eq!(
            TypeId::of::<<Run as Composition>::Presolver>(),
            TypeId::of::<IdentityPresolve>()
        );
        assert_eq!(
            TypeId::of::<<Run as Composition>::Basis>(),
            TypeId::of::<SparseLu>()
        );
        // A bare base and a trailing comma are both accepted.
        type Same = compose!(Carry,);
        assert_eq!(Same::name(), Carry::name());
    }
}
