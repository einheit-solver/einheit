//! **Adaptive mechanics** — the parts of einheit that choose a knob's value from what they observe
//! rather than from a compiled constant.
//!
//! Two cadences, and the distinction is *when the decision is taken*:
//!
//! - **Instance-adaptive** ([`instance`]) — decided **once per solve**, before the loop runs, from
//!   the model's own shape. A small decision tree, fitted offline on a synthetic corpus and
//!   exported here as **generated Rust**, so the solver binary carries no inference dependency and
//!   a decision costs a handful of integer reads.
//! - **Iteration-adaptive** — decided **repeatedly inside the solve**, from live feedback the solve
//!   itself produces. These live beside the loop they observe rather than in this module, because
//!   the signal is local to that loop and nothing is shared between them: hyper-sparse FTRAN/BTRAN
//!   routing on a running density EWMA, and the drift-triggered refactorize and synthetic eta clock,
//!   both in [`crate::lp::basis`]; EXPAND's drifting feasibility tolerance and the DSE divergence
//!   trigger, in [`crate::lp::simplex`].
//!
//! Both are ordinary einheit mechanics. An adaptive mechanism becomes a default the same way any
//! other change does — by being measured faster than the shipped default — whether what it ships is
//! a better constant or a decision taken at run time.
//!
//! What the two cadences *do* differ in is what fits them: an instance-adaptive unit is a fitted
//! model over instance features and needs a training corpus, held-out falsification, and a
//! generated artifact; an iteration-adaptive route needs only its bar, which is a constant like any
//! other. Hence one shared module for the first and none for the second.
// - **Instance-adaptive** ([`instance`]) — decided **once per solve**, before the loop runs, from
//   the model's own shape. A small decision tree, fitted offline on a forge synthetic corpus
//   and exported here as **generated Rust**, so the solver
//   binary carries no inference dependency and a decision costs a handful of integer reads.
//
// Both are ordinary einheit mechanics. A mechanism earns its default the same way any lever does —
// by winning the ship-gate against the shipped carry — whether what it ships is a better constant
// or a decision taken at run time.

pub mod instance;
