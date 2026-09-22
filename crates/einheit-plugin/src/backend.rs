//! The LP backend extension point: something that solves a whole LP.

use super::config::PluginConfig;
use einheit_lp::{Lp, LpReopt, Options, Solution, WarmStart};

/// What a backend's [`solve`](LpBackend::solve) is handed besides the model.
#[non_exhaustive]
#[derive(Debug, Clone, Copy)]
pub struct SolveCtx<'a> {
    /// The run's options: tolerances, limits, and the [`Callbacks`](einheit_lp::Callbacks) a
    /// backend reports [`Progress`](einheit_lp::Progress) to and polls for a stop. A backend reads
    /// the options that apply to it and ignores the rest.
    pub options: &'a Options,
    /// The backend's plugin's settings.
    pub config: &'a PluginConfig,
    /// How many threads the backend may use. It takes them from the caller's pool rather than
    /// starting its own, so several solves do not oversubscribe the machine.
    pub threads: usize,
}

impl<'a> SolveCtx<'a> {
    /// A context for one single-threaded solve under `options`, with `config` as the plugin's
    /// settings.
    #[must_use]
    pub fn new(options: &'a Options, config: &'a PluginConfig) -> Self {
        Self {
            options,
            config,
            threads: 1,
        }
    }
}

/// A warm re-solve: solve a model again from a parent's basis under changed bounds, as a
/// branch-and-bound node does.
pub trait WarmResolve {
    /// Solve `lp` under `warm`'s bound changes, starting from `warm`'s basis.
    fn reoptimize(&mut self, lp: &Lp, warm: &WarmStart<'_>, options: &Options) -> Solution;
}

impl WarmResolve for LpReopt {
    fn reoptimize(&mut self, lp: &Lp, warm: &WarmStart<'_>, options: &Options) -> Solution {
        LpReopt::reoptimize(self, lp, warm, options)
    }
}

/// Solves a whole LP. The built-in simplex is one ([`SimplexBackend`], `einheit.simplex`); a
/// plugin registers others with [`Registrar::lp_backend`](super::Registrar::lp_backend).
///
/// A backend returns its [`Solution`] in the model space of the `lp` it was handed. It reports
/// progress to `ctx.options.callbacks` if it can, and it may stop early when a controller asks.
/// einheit does not check a plugin backend's answer: trusting a plugin is the user's
/// responsibility, and every solve names the backend and plugin that produced it
/// ([`Solved`]).
pub trait LpBackend: Send {
    /// Solve `lp`.
    fn solve(&mut self, lp: &Lp, ctx: &SolveCtx<'_>) -> Solution;

    /// The backend's warm re-solve, if it has one. Branch and bound needs one; a backend without
    /// it can still solve single LPs.
    fn warm(&mut self) -> Option<&mut dyn WarmResolve> {
        None
    }
}

/// The built-in simplex as a backend, `einheit.simplex`: [`solve`](einheit_lp::solve) under the
/// context's options, and [`LpReopt`] as its warm re-solve.
#[derive(Default)]
pub struct SimplexBackend {
    reopt: LpReopt,
}

impl std::fmt::Debug for SimplexBackend {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("SimplexBackend")
    }
}

impl SimplexBackend {
    /// A fresh backend, with no warm-start state.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
}

impl LpBackend for SimplexBackend {
    fn solve(&mut self, lp: &Lp, ctx: &SolveCtx<'_>) -> Solution {
        einheit_lp::solve(lp, ctx.options)
    }

    fn warm(&mut self) -> Option<&mut dyn WarmResolve> {
        Some(&mut self.reopt)
    }
}

/// A solve run through the registry: the solution, and which backend and plugin produced it.
#[derive(Debug, Clone)]
pub struct Solved {
    /// The backend's solution.
    pub solution: Solution,
    /// The backend's qualified name, e.g. `einheit.simplex`.
    pub backend: String,
    /// The backend's plugin as `name@version`.
    pub plugin: String,
}
