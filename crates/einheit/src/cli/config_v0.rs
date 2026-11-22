//! The translation of a version-0 settings file's LP settings to version 1 (`config_version = 0`,
//! the schema einheit 0.7.0 read).
//!
//! Most version-0 keys only moved: [`MOVED`] names each one's version-1 key, and the value carries
//! over. The rest were folded: several version-0 switches became one choice, or a switch became a
//! value of a choice. Each [`Fold`] replays the version-0 keys of one group on the option table's
//! state, the way version 0 applied them, and reads the version-1 values back off that state with
//! the settings' own printers. A group whose replayed state no version-1 value reproduces is refused,
//! naming its keys.

use super::config::{BACKEND_KEY, IPM_BACKEND, Value, apply, entry};
use super::flags::Settings;
use crate::config_version::{self, Flat, Upgraded, text};
use crate::lp::presolve::DefaultPresolve;

/// `(version-0 key, version-1 key)` for every version-0 key that only moved, sorted by the old key.
const MOVED: &[(&str, &str)] = &[
    ("lp.simplex.dualize_loop", "lp.simplex.dualize.loop"),
    (
        "lp.simplex.factorization.abover_touched_only",
        "lp.simplex.factorization.rewrite_touched_rows_only",
    ),
    (
        "lp.simplex.factorization.adj_guard_consumption",
        "lp.simplex.factorization.update.column_driven.consumption_guard",
    ),
    (
        "lp.simplex.factorization.adj_guard_den",
        "lp.simplex.factorization.adjacency.guard_den",
    ),
    (
        "lp.simplex.factorization.adj_guard_num",
        "lp.simplex.factorization.adjacency.guard_num",
    ),
    (
        "lp.simplex.factorization.adj_warm_on_cold",
        "lp.simplex.factorization.adjacency.warm_on_cold",
    ),
    (
        "lp.simplex.factorization.amortized_clock",
        "lp.simplex.factorization.rebuild.amortized_clock",
    ),
    (
        "lp.simplex.factorization.eta_budget",
        "lp.simplex.factorization.rebuild.eta_budget",
    ),
    (
        "lp.simplex.factorization.eta_drift_rebuild",
        "lp.simplex.factorization.rebuild.on_drift",
    ),
    (
        "lp.simplex.factorization.eta_work_clock",
        "lp.simplex.factorization.rebuild.work_clock",
    ),
    (
        "lp.simplex.factorization.invert_col_repair",
        "lp.simplex.factorization.invert.col_repair",
    ),
    (
        "lp.simplex.factorization.invert_persist",
        "lp.simplex.factorization.invert.persist",
    ),
    (
        "lp.simplex.factorization.invert_single_pass",
        "lp.simplex.factorization.invert.single_pass",
    ),
    (
        "lp.simplex.factorization.shift_rides_elim",
        "lp.simplex.factorization.shift_in_elimination",
    ),
    (
        "lp.simplex.factorization.spike_reuse",
        "lp.simplex.factorization.spike.reuse",
    ),
    (
        "lp.simplex.factorization.spike_reuse_sparse",
        "lp.simplex.factorization.spike.reuse_sparse",
    ),
    (
        "lp.simplex.factorization.spike_scan_sparse",
        "lp.simplex.factorization.spike.scan_sparse",
    ),
    (
        "lp.simplex.factorization.spike_sparse_clear",
        "lp.simplex.factorization.spike.sparse_clear",
    ),
    (
        "lp.simplex.factorization.u_anchor",
        "lp.simplex.factorization.update.column_driven.anchor",
    ),
    (
        "lp.simplex.factorization.u_back_colscatter",
        "lp.simplex.factorization.u_back_column_scatter",
    ),
    (
        "lp.simplex.factorization.update_column_u",
        "lp.simplex.factorization.update.column_driven.enabled",
    ),
    (
        "lp.simplex.method.dual.perturbation.bound_flip",
        "lp.simplex.method.dual.perturbation.on_boundflip_phase1",
    ),
    (
        "lp.simplex.method.dual.phase1.cost_shift_strip",
        "lp.simplex.method.dual.phase1.costshift.strip",
    ),
    (
        "lp.simplex.method.dual.phase1.seat_resync",
        "lp.simplex.method.dual.phase1.boundflip.seat_resync",
    ),
    (
        "lp.simplex.method.dual.phase1.strategy",
        "lp.simplex.method.dual.phase1.boundflip.pace",
    ),
    (
        "lp.simplex.method.dual.phase1.strip_recompute",
        "lp.simplex.method.dual.phase1.costshift.strip_recompute",
    ),
    (
        "lp.simplex.method.dual.pricing.steepest.max_rechoose_per_m",
        "lp.simplex.method.dual.pricing.steepest.max_rechoose_per_row",
    ),
    (
        "lp.simplex.method.dual.ratio_test.absorb_bounded",
        "lp.simplex.method.dual.ratio_test.absorb.bounded",
    ),
    (
        "lp.simplex.method.dual.ratio_test.absorb_collect_sparse",
        "lp.simplex.method.dual.ratio_test.absorb.collect_sparse",
    ),
    (
        "lp.simplex.method.dual.ratio_test.absorb_crossings",
        "lp.simplex.method.dual.ratio_test.absorb.crossings",
    ),
    (
        "lp.simplex.method.dual.ratio_test.absorb_gate",
        "lp.simplex.method.dual.ratio_test.absorb.gate",
    ),
    (
        "lp.simplex.method.dual.ratio_test.absorb_once",
        "lp.simplex.method.dual.ratio_test.absorb.once",
    ),
    (
        "lp.simplex.method.dual.ratio_test.bound_flip",
        "lp.simplex.method.dual.ratio_test.long_step",
    ),
    (
        "lp.simplex.method.dual.ratio_test.g1_absorb_skip",
        "lp.simplex.method.dual.ratio_test.absorb.first_group_before_sort",
    ),
    (
        "lp.simplex.method.dual.slipstream.sparse_x_fold",
        "lp.simplex.method.dual.slipstream.sparse_basic_update",
    ),
    (
        "lp.simplex.presolve.agg_gate",
        "lp.simplex.presolve.aggregator.keep_share",
    ),
    (
        "lp.simplex.presolve.aggregator",
        "lp.simplex.presolve.aggregator.enabled",
    ),
    (
        "lp.simplex.presolve.fill_cap",
        "lp.simplex.presolve.aggregator.fill_cap",
    ),
    (
        "lp.simplex.presolve.implied_layer",
        "lp.simplex.presolve.implied.layer",
    ),
    (
        "lp.simplex.presolve.implied_lone_infinite",
        "lp.simplex.presolve.implied.lone_infinite",
    ),
    (
        "lp.simplex.presolve.implied_width_bar",
        "lp.simplex.presolve.implied.width_bar",
    ),
    (
        "lp.simplex.presolve.revert_sub",
        "lp.simplex.presolve.aggregator.revert_sub",
    ),
    (
        "lp.simplex.presolve.row_fill",
        "lp.simplex.presolve.aggregator.row_fill",
    ),
    (
        "lp.simplex.resync.adaptive",
        "lp.simplex.resync.margin.adaptive",
    ),
    (
        "lp.simplex.resync.margin",
        "lp.simplex.resync.margin.pivots",
    ),
    (
        "lp.simplex.resync.period",
        "lp.simplex.resync.period.pivots",
    ),
    (
        "lp.simplex.resync.periodic_adaptive",
        "lp.simplex.resync.period.adaptive",
    ),
    (
        "lp.simplex.resync.quiet_fraction",
        "lp.simplex.resync.quiet_share",
    ),
    (
        "lp.simplex.solves.col_obs_sampled",
        "lp.simplex.solves.density_sampling",
    ),
    (
        "lp.simplex.solves.drift_check_alpha",
        "lp.simplex.solves.drift_check",
    ),
    (
        "lp.simplex.solves.hyper_btran",
        "lp.simplex.solves.hyper.btran",
    ),
    (
        "lp.simplex.solves.hyper_cancel",
        "lp.simplex.solves.hyper.cancel",
    ),
    (
        "lp.simplex.solves.hyper_ftran",
        "lp.simplex.solves.hyper.ftran",
    ),
    (
        "lp.simplex.solves.hyper_triangle",
        "lp.simplex.solves.hyper.triangle",
    ),
    (
        "lp.simplex.warm_start.dual_form",
        "lp.simplex.dive.dual_form.mode",
    ),
    (
        "lp.simplex.warm_start.dual_inherit_weights",
        "lp.simplex.dive.dual_form.inherit_weights",
    ),
    (
        "lp.simplex.warm_start.dual_long_step",
        "lp.simplex.dive.dual_form.long_step",
    ),
    (
        "lp.simplex.warm_start.dual_perturb",
        "lp.simplex.dive.dual_form.perturb",
    ),
    (
        "lp.simplex.warm_start.dual_steepest_edge",
        "lp.simplex.dive.dual_form.steepest_edge",
    ),
    (
        "lp.simplex.warm_start.dual_steepest_unit_seed",
        "lp.simplex.dive.dual_form.steepest_unit_seed",
    ),
    (
        "lp.simplex.warm_start.edge_weight",
        "lp.simplex.dive.edge_weight",
    ),
    ("lp.simplex.warm_start.handle", "lp.simplex.dive.handle"),
    (
        "lp.simplex.warm_start.tau_guard",
        "lp.simplex.dive.tau_guard",
    ),
];

/// One version-0 key of a fold: how version 0 applied its value to the option table's state.
type Member = (
    &'static str,
    fn(&mut Settings, &toml::Value) -> Result<(), String>,
);

/// A group of version-0 keys that became one or two version-1 settings.
struct Fold {
    /// The version-0 keys, in the order version 0 applied them.
    members: &'static [Member],
    /// Each version-1 key the group writes, with the version-0 keys that decide it: the key is
    /// written only when one of them is in the file.
    targets: &'static [(&'static str, &'static [&'static str])],
    /// What of the state the version-1 values must reproduce.
    effective: fn(&Settings) -> String,
}

/// Translate the LP settings of a version-0 file, in place.
pub(crate) fn upgrade(table: &mut toml::Table) -> Result<(), String> {
    config_version::upgrade(table, MOVED, is_switch, |old, up| {
        ipm(old, up)?;
        for fold in FOLDS {
            replay(fold, old, up)?;
        }
        Ok(())
    })
}

/// A version-1 setting that version 0 also accepted `yes` and `no` for.
fn is_switch(key: &str) -> bool {
    entry(key).is_some_and(|f| matches!(f.shape, super::flags::Shape::Switch(_)))
}

/// `lp.ipm.enabled = true` is `lp.use = "ipm"`; `false` left the backend to `lp.use`.
fn ipm(old: &mut Flat, up: &mut Upgraded) -> Result<(), String> {
    const KEY: &str = "lp.ipm.enabled";
    let Some(value) = old.remove(KEY) else {
        return Ok(());
    };
    if !switch(&value).map_err(|why| at(KEY, &why))? {
        return Ok(());
    }
    if old.get(BACKEND_KEY).map(text).as_deref() == Some("simplex") {
        old.remove(BACKEND_KEY);
    }
    up.put(
        BACKEND_KEY,
        toml::Value::String(IPM_BACKEND.to_owned()),
        KEY,
    )
}

fn replay(fold: &Fold, old: &mut Flat, up: &mut Upgraded) -> Result<(), String> {
    let stated: Vec<(&str, toml::Value)> = fold
        .members
        .iter()
        .filter_map(|(key, _)| old.remove(*key).map(|v| (*key, v)))
        .collect();
    if stated.is_empty() {
        return Ok(());
    }
    let mut s = Settings::default();
    for (key, apply_v0) in fold.members {
        if let Some((_, value)) = stated.iter().find(|(k, _)| k == key) {
            apply_v0(&mut s, value).map_err(|why| at(key, &why))?;
        }
    }
    let from: Vec<&str> = stated.iter().map(|(k, _)| *k).collect();
    let mut written = Settings::default();
    let mut values = Vec::new();
    for (target, deciders) in fold.targets {
        if !deciders.iter().any(|d| from.contains(d)) {
            continue;
        }
        let flag = entry(target).expect("a fold's target is a setting");
        let Some(value) = (flag.default)(&s) else {
            continue;
        };
        apply(&mut written, flag, Value::Text(value.clone()))
            .map_err(|why| format!("`{target} = {value}`: {why}"))?;
        values.push((*target, value));
    }
    let names = from
        .iter()
        .map(|k| format!("`{k}`"))
        .collect::<Vec<_>>()
        .join(", ");
    if (fold.effective)(&s) != (fold.effective)(&written) {
        return Err(format!(
            "`config_version = 0`: version 1 has no setting that says what {names} said together; \
             write the file for version 1"
        ));
    }
    for (target, value) in values {
        up.put(target, toml::Value::String(value), &names)?;
    }
    Ok(())
}

fn at(key: &str, why: &str) -> String {
    format!("`config_version = 0`: `{key}` {why}")
}

/// A version-0 switch's value: `true`, `false`, or the words version 0 read for them.
fn switch(value: &toml::Value) -> Result<bool, String> {
    if let toml::Value::Boolean(b) = value {
        return Ok(*b);
    }
    match text(value).to_ascii_lowercase().as_str() {
        "true" | "on" | "yes" => Ok(true),
        "false" | "off" | "no" => Ok(false),
        _ => Err("wants true or false".to_owned()),
    }
}

/// A version-0 switch that had no off form: only `true` was accepted.
fn switch_on(value: &toml::Value) -> Result<(), String> {
    if switch(value)? {
        Ok(())
    } else {
        Err("can only be set to true; leave it out to keep the default".to_owned())
    }
}

/// A version-0 `on|off` choice over an `Option<bool>`.
fn on_off(value: &toml::Value) -> Result<bool, String> {
    match value {
        toml::Value::Boolean(b) => Ok(*b),
        v => match text(v).to_ascii_lowercase().as_str() {
            "on" => Ok(true),
            "off" => Ok(false),
            _ => Err("wants on or off".to_owned()),
        },
    }
}

/// A version-0 key whose value version 1 reads the same way under `key`.
fn same(s: &mut Settings, key: &str, value: &toml::Value) -> Result<(), String> {
    let value = match value {
        toml::Value::Boolean(b) => Value::Bool(*b),
        v => Value::Text(text(v)),
    };
    apply(s, entry(key).expect("a version-1 setting"), value)
}

/// A number version 0 read for a value setting.
fn number(value: &toml::Value) -> Result<f64, String> {
    text(value)
        .parse::<f64>()
        .map_err(|_| format!("wants a number, not `{}`", text(value)))
}

/// What an instance-adaptive route does once the run is finished: an explicit pin on the knob it
/// decides makes it stand down.
fn route(route: Option<bool>, pinned: bool) -> Option<bool> {
    if pinned { Some(false) } else { route }
}

const FOLDS: &[Fold] = &[
    // The crossover's four switches became one choice.
    Fold {
        members: &[
            ("lp.ipm.crossover", |s, v| {
                s.ipm_opts.crossover = switch(v)?;
                Ok(())
            }),
            ("lp.ipm.crossover_complementary", |s, v| {
                s.ipm_opts.crossover_complementary = switch(v)?;
                Ok(())
            }),
            ("lp.ipm.crossover_dual_push", |s, v| {
                s.ipm_opts.crossover_dual_push = switch(v)?;
                Ok(())
            }),
            ("lp.ipm.crossover_push", |s, v| {
                s.ipm_opts.crossover_push = switch(v)?;
                Ok(())
            }),
        ],
        targets: &[(
            "lp.ipm.crossover.mode",
            &[
                "lp.ipm.crossover",
                "lp.ipm.crossover_complementary",
                "lp.ipm.crossover_dual_push",
                "lp.ipm.crossover_push",
            ],
        )],
        // The complementary push replaces the primal push, and the dual push follows the primal
        // push; with the crossover off, none of them runs.
        effective: |s| {
            let o = &s.ipm_opts;
            let on = o.crossover;
            let complementary = on && o.crossover_complementary;
            let push = on && !complementary && o.crossover_push;
            format!(
                "{on} {complementary} {push} {}",
                push && o.crossover_dual_push
            )
        },
    },
    // Each instance-adaptive route's switch became the `auto` value of the knob it decides.
    Fold {
        members: &[
            ("lp.simplex.adaptive.compound", |s, v| {
                s.opts.adaptive_compound = Some(switch(v)?);
                Ok(())
            }),
            ("lp.simplex.method.dual.pricing.use", |s, v| {
                same(s, "lp.simplex.method.dual.pricing.use", v)
            }),
        ],
        targets: &[(
            "lp.simplex.method.dual.pricing.use",
            &[
                "lp.simplex.adaptive.compound",
                "lp.simplex.method.dual.pricing.use",
            ],
        )],
        effective: |s| {
            format!(
                "{:?} {:?}",
                route(s.opts.adaptive_compound, s.edge_weight_explicit),
                s.opts.edge_weight
            )
        },
    },
    Fold {
        members: &[
            ("lp.simplex.adaptive.dse_batch", |s, v| {
                s.opts.adaptive_dse_batch = Some(switch(v)?);
                Ok(())
            }),
            (
                "lp.simplex.method.dual.pricing.steepest.recompute_batched",
                |s, v| {
                    s.dse_recompute_batched = switch(v)?;
                    s.dse_explicit = true;
                    Ok(())
                },
            ),
        ],
        targets: &[(
            "lp.simplex.method.dual.pricing.steepest.recompute",
            &[
                "lp.simplex.adaptive.dse_batch",
                "lp.simplex.method.dual.pricing.steepest.recompute_batched",
            ],
        )],
        effective: |s| {
            format!(
                "{:?} {}",
                route(s.opts.adaptive_dse_batch, s.dse_explicit),
                s.dse_recompute_batched
            )
        },
    },
    Fold {
        members: &[
            ("lp.simplex.adaptive.dualize", |s, v| {
                s.opts.adaptive_dualize = Some(switch(v)?);
                Ok(())
            }),
            ("lp.simplex.dualize", |s, v| {
                same(s, "lp.simplex.dualize.mode", v)
            }),
        ],
        targets: &[(
            "lp.simplex.dualize.mode",
            &["lp.simplex.adaptive.dualize", "lp.simplex.dualize"],
        )],
        effective: |s| {
            format!(
                "{:?} {}",
                route(s.opts.adaptive_dualize, s.dualize_explicit),
                s.dualize
            )
        },
    },
    Fold {
        members: &[
            ("lp.simplex.adaptive.ft_chain", |s, v| {
                s.opts.adaptive_ft_chain = Some(switch(v)?);
                Ok(())
            }),
            ("lp.simplex.adaptive.refactor_clock", |s, v| {
                s.opts.adaptive_refactor_clock = Some(switch(v)?);
                Ok(())
            }),
            ("lp.simplex.factorization.refactor_clock", |s, v| {
                same(s, "lp.simplex.factorization.rebuild.fill_clock", v)
            }),
            ("lp.simplex.factorization.update_scheme", |s, v| {
                same(s, "lp.simplex.factorization.update.scheme", v)
            }),
        ],
        targets: &[
            (
                "lp.simplex.factorization.update.scheme",
                &[
                    "lp.simplex.adaptive.ft_chain",
                    "lp.simplex.factorization.update_scheme",
                ],
            ),
            (
                "lp.simplex.factorization.rebuild.fill_clock",
                &[
                    "lp.simplex.adaptive.refactor_clock",
                    "lp.simplex.factorization.refactor_clock",
                ],
            ),
        ],
        // A pinned clock makes both routes stand down.
        effective: |s| {
            let clock = s.refactor_clock.is_some();
            format!(
                "{:?} {} {} {:?} {:?}",
                route(s.opts.adaptive_ft_chain, clock || s.ft_scheme_explicit),
                s.opts.ft_scheme_append,
                s.opts.ft_scheme_packed,
                route(s.opts.adaptive_refactor_clock, clock),
                s.refactor_clock
            )
        },
    },
    // The phase-1 route's share armed the route; version 1 names it with `use = "auto"`. Version 0
    // routed to the cost shift at or below the share, and to the configured phase 1 above it.
    Fold {
        members: &[
            ("lp.simplex.method.dual.phase1.use", |s, v| {
                same(s, "lp.simplex.method.dual.phase1.use", v)
            }),
            ("lp.simplex.method.dual.phase1.route_shift_share", |s, v| {
                if matches!(v, toml::Value::Boolean(false)) || text(v).eq_ignore_ascii_case("off") {
                    s.phase1_auto = false;
                    s.phase1_auto_share = None;
                    return Ok(());
                }
                let share = number(v)?;
                if !(0.0..=1.0).contains(&share) {
                    return Err(format!("wants a share in [0, 1], not `{share}`"));
                }
                s.phase1_auto = true;
                s.phase1_auto_share = Some(share);
                Ok(())
            }),
        ],
        targets: &[
            (
                "lp.simplex.method.dual.phase1.use",
                &[
                    "lp.simplex.method.dual.phase1.use",
                    "lp.simplex.method.dual.phase1.route_shift_share",
                ],
            ),
            (
                "lp.simplex.method.dual.phase1.auto.shift_share",
                &["lp.simplex.method.dual.phase1.route_shift_share"],
            ),
        ],
        effective: |s| {
            format!(
                "{} {:?} {:?}",
                s.phase1_auto, s.phase1_auto_share, s.opts.dual_phase1
            )
        },
    },
    Fold {
        members: &[("lp.simplex.method.dual.pricing.steepest.abandon", |s, v| {
            s.opts.dual.dse.abandon = switch(v)?;
            Ok(())
        })],
        targets: &[(
            "lp.simplex.method.dual.pricing.steepest.fallback",
            &["lp.simplex.method.dual.pricing.steepest.abandon"],
        )],
        effective: |s| format!("{}", s.opts.dual.dse.abandon),
    },
    // Positive edge's switch and its factor became one value: the factor, or `off`.
    Fold {
        members: &[
            ("lp.simplex.method.dual.ratio_test.positive_edge", |s, v| {
                switch_on(v)?;
                s.opts.dual.positive_edge.enabled = true;
                Ok(())
            }),
            (
                "lp.simplex.method.dual.ratio_test.positive_edge_psi",
                |s, v| {
                    let psi = number(v)?;
                    if !(psi > 0.0 && psi <= 1.0) {
                        return Err(format!("wants a factor in (0, 1], not `{psi}`"));
                    }
                    s.opts.dual.positive_edge.enabled = true;
                    s.opts.dual.positive_edge.psi = Some(psi);
                    Ok(())
                },
            ),
        ],
        targets: &[(
            "lp.simplex.method.dual.ratio_test.positive_edge",
            &[
                "lp.simplex.method.dual.ratio_test.positive_edge",
                "lp.simplex.method.dual.ratio_test.positive_edge_psi",
            ],
        )],
        effective: |s| {
            let pe = &s.opts.dual.positive_edge;
            format!("{} {:?}", pe.enabled, pe.psi.filter(|_| pe.enabled))
        },
    },
    // The slipstream's two switches became one choice; `force` was applied after `enabled`.
    Fold {
        members: &[
            ("lp.simplex.method.dual.slipstream.enabled", |s, v| {
                if switch(v)? {
                    s.slipstream = true;
                    s.opts.slipstream_candidate_set = true;
                    s.opts.slipstream_sparse_basic_update = true;
                    s.opts.slipstream_by_size = true;
                } else {
                    let defaults = crate::lp::simplex::Options::default();
                    s.slipstream = false;
                    s.opts.slipstream_candidate_set = defaults.slipstream_candidate_set;
                    s.opts.slipstream_sparse_basic_update = defaults.slipstream_sparse_basic_update;
                    s.opts.slipstream_by_size = false;
                }
                Ok(())
            }),
            ("lp.simplex.method.dual.slipstream.force", |s, v| {
                switch_on(v)?;
                s.slipstream = true;
                s.opts.slipstream_candidate_set = true;
                s.opts.slipstream_sparse_basic_update = true;
                s.opts.slipstream_by_size = false;
                Ok(())
            }),
        ],
        targets: &[(
            "lp.simplex.method.dual.slipstream.mode",
            &[
                "lp.simplex.method.dual.slipstream.enabled",
                "lp.simplex.method.dual.slipstream.force",
            ],
        )],
        effective: |s| {
            format!(
                "{} {} {} {}",
                s.slipstream,
                s.opts.slipstream_candidate_set,
                s.opts.slipstream_sparse_basic_update,
                s.opts.slipstream_by_size
            )
        },
    },
    // The shape selector overrode the simplex method; it became the method's `by_shape` value.
    Fold {
        members: &[
            ("lp.simplex.method.use", |s, v| {
                same(s, "lp.simplex.method.use", v)
            }),
            ("lp.simplex.node_shape_select", |s, v| {
                s.opts.method_by_shape = switch(v)?;
                Ok(())
            }),
        ],
        targets: &[(
            "lp.simplex.method.use",
            &["lp.simplex.method.use", "lp.simplex.node_shape_select"],
        )],
        effective: |s| {
            let by_shape = s.opts.method_by_shape;
            format!(
                "{by_shape} {:?}",
                (!by_shape).then_some(format!("{:?}", s.opts.driver))
            )
        },
    },
    // The strict presolve became a value of the presolve mode, which runs it on every model.
    Fold {
        members: &[
            ("lp.simplex.presolve.mode", |s, v| {
                same(s, "lp.simplex.presolve.mode", v)
            }),
            ("lp.simplex.presolve.strict", |s, v| {
                switch_on(v)?;
                s.presolve_flags.strict = true;
                Ok(())
            }),
        ],
        targets: &[(
            "lp.simplex.presolve.mode",
            &["lp.simplex.presolve.mode", "lp.simplex.presolve.strict"],
        )],
        effective: |s| format!("{} {:?}", s.presolve_flags.strict, s.presolve),
    },
    // The doubleton fill cap's two switches became one; the exemption won when both were set.
    Fold {
        members: &[
            ("lp.simplex.presolve.doubleton_capped", |s, v| {
                switch_on(v)?;
                s.presolve_flags.doubleton_fill_cap = Some(true);
                Ok(())
            }),
            ("lp.simplex.presolve.doubleton_uncapped", |s, v| {
                switch_on(v)?;
                s.presolve_flags.doubleton_fill_cap = Some(false);
                Ok(())
            }),
        ],
        targets: &[(
            "lp.simplex.presolve.doubleton_fill_cap",
            &[
                "lp.simplex.presolve.doubleton_capped",
                "lp.simplex.presolve.doubleton_uncapped",
            ],
        )],
        effective: |s| {
            format!(
                "{}",
                s.presolve_flags
                    .doubleton_fill_cap
                    .unwrap_or_else(|| !DefaultPresolve::shipped().exempts_doubletons())
            )
        },
    },
    // The dual pin and its every-pass switch became one choice.
    Fold {
        members: &[
            ("lp.simplex.presolve.dual_pin", |s, v| {
                s.presolve_flags.dual_pin = Some(on_off(v)?);
                Ok(())
            }),
            ("lp.simplex.presolve.dual_pin_all_passes", |s, v| {
                s.presolve_flags.dual_pin_all_passes = Some(on_off(v)?);
                Ok(())
            }),
        ],
        targets: &[(
            "lp.simplex.presolve.dual_pin",
            &[
                "lp.simplex.presolve.dual_pin",
                "lp.simplex.presolve.dual_pin_all_passes",
            ],
        )],
        effective: |s| {
            let shipped = DefaultPresolve::shipped();
            let on = s
                .presolve_flags
                .dual_pin
                .unwrap_or_else(|| shipped.pins_duals());
            let every = s
                .presolve_flags
                .dual_pin_all_passes
                .unwrap_or_else(|| shipped.pins_duals_every_pass());
            format!("{on} {}", on && every)
        },
    },
    // The two implied-free switches became one choice; per side won when both were set.
    Fold {
        members: &[
            ("lp.simplex.presolve.implied_free_per_side", |s, v| {
                switch_on(v)?;
                s.presolve_flags.implied_free_per_side = Some(true);
                Ok(())
            }),
            ("lp.simplex.presolve.implied_free_two_sided", |s, v| {
                switch_on(v)?;
                if s.presolve_flags.implied_free_per_side != Some(true) {
                    s.presolve_flags.implied_free_per_side = Some(false);
                }
                Ok(())
            }),
        ],
        targets: &[(
            "lp.simplex.presolve.implied.free",
            &[
                "lp.simplex.presolve.implied_free_per_side",
                "lp.simplex.presolve.implied_free_two_sided",
            ],
        )],
        effective: |s| {
            format!(
                "{}",
                s.presolve_flags
                    .implied_free_per_side
                    .unwrap_or_else(|| DefaultPresolve::shipped().implied_free_by_side())
            )
        },
    },
    // The dive's pivot budget and its multiple became one value: the multiple, or `off`.
    Fold {
        members: &[
            ("lp.simplex.warm_start.pivot_budget", |s, v| {
                s.opts.reopt_pivot_budget = on_off(v)?;
                Ok(())
            }),
            ("lp.simplex.warm_start.pivot_budget_ratio", |s, v| {
                let ratio = number(v)?;
                if !(ratio.is_finite() && ratio >= 0.0) {
                    return Err(format!("wants a finite multiple >= 0, not `{ratio}`"));
                }
                s.opts.reopt_pivot_budget_ratio = ratio;
                Ok(())
            }),
        ],
        targets: &[(
            "lp.simplex.dive.pivot_budget",
            &[
                "lp.simplex.warm_start.pivot_budget",
                "lp.simplex.warm_start.pivot_budget_ratio",
            ],
        )],
        effective: |s| {
            let on = s.opts.reopt_pivot_budget;
            format!("{on} {:?}", on.then_some(s.opts.reopt_pivot_budget_ratio))
        },
    },
];

#[cfg(test)]
mod tests {
    use super::super::config::apply_toml;
    use super::super::flags::{FLAGS, Shape};
    use super::*;

    fn load(text: &str) -> Result<Settings, String> {
        let mut s = Settings::default();
        apply_toml(&mut s, text, &mut Vec::new())?;
        Ok(s)
    }

    fn debug(s: &Settings) -> String {
        format!("{s:?}")
    }

    /// The version-0 file `v0` loads to the same settings as the version-1 file `v1`.
    fn same_as(v0: &str, v1: &str) {
        let old = load(&format!("config_version = 0\n{v0}"))
            .unwrap_or_else(|why| panic!("version 0 `{v0}`: {why}"));
        let new = load(v1).unwrap_or_else(|why| panic!("version 1 `{v1}`: {why}"));
        assert_eq!(debug(&old), debug(&new), "version 0 `{v0}` against `{v1}`");
    }

    /// A value of the version-1 setting `key` that differs from its default, written as a TOML
    /// literal, when the setting takes one.
    fn other_value(key: &str) -> Option<String> {
        let flag = entry(key)?;
        let default = Settings::default();
        let shown = (flag.default)(&default);
        let candidates: Vec<String> = match flag.shape {
            Shape::Switch(_) => vec!["true".into(), "false".into()],
            Shape::Value { choices, .. } if !choices.is_empty() => {
                choices.iter().map(|c| format!("\"{}\"", c[0])).collect()
            }
            Shape::Value { .. } => ["\"off\"", "3", "0.25", "2", "\"auto\"", "1"]
                .iter()
                .map(|c| (*c).to_string())
                .collect(),
        };
        candidates.into_iter().find(|literal| {
            let Ok(s) = load(&format!("{key} = {literal}\n")) else {
                return false;
            };
            (flag.default)(&s) != shown
        })
    }

    /// Every key that only moved loads from a version-0 file under its old name to exactly what
    /// its version-1 key gives, with a value that changes the settings.
    #[test]
    fn every_moved_key_loads_as_its_new_key() {
        for (old, new) in MOVED {
            assert!(entry(old).is_none(), "{old} is still a setting");
            assert!(entry(new).is_some(), "{old} -> {new}: no such setting");
            let value = other_value(new).unwrap_or_else(|| panic!("{new}: no value to try"));
            let v1 = load(&format!("{new} = {value}\n")).unwrap();
            assert_ne!(debug(&v1), debug(&Settings::default()), "{new} = {value}");
            same_as(&format!("{old} = {value}\n"), &format!("{new} = {value}\n"));
        }
        assert!(
            MOVED.windows(2).all(|w| w[0].0 < w[1].0),
            "MOVED is not sorted"
        );
    }

    /// Every folded version-0 key is no setting of version 1 any more, or one whose value
    /// changed shape, and every target is a setting.
    #[test]
    fn every_fold_writes_settings() {
        for fold in FOLDS {
            for (target, deciders) in fold.targets {
                assert!(entry(target).is_some(), "{target}: no such setting");
                for d in *deciders {
                    assert!(
                        fold.members.iter().any(|(k, _)| k == d),
                        "{target}: {d} is no member"
                    );
                }
            }
        }
    }

    #[test]
    fn the_folded_switches_load_as_their_choices() {
        let cases = [
            (
                "[lp.ipm]\ncrossover = false\n",
                "[lp.ipm.crossover]\nmode = \"off\"\n",
            ),
            (
                "[lp.ipm]\ncrossover_complementary = false\n",
                "[lp.ipm.crossover]\nmode = \"push\"\n",
            ),
            (
                "[lp.ipm]\ncrossover_complementary = false\ncrossover_push = false\n",
                "[lp.ipm.crossover]\nmode = \"guess\"\n",
            ),
            (
                "[lp.ipm]\ncrossover_complementary = false\ncrossover_dual_push = true\n",
                "[lp.ipm.crossover]\nmode = \"push_dual\"\n",
            ),
            ("[lp.ipm]\nenabled = true\n", "[lp]\nuse = \"ipm\"\n"),
            (
                "[lp]\nuse = \"simplex\"\n[lp.ipm]\nenabled = true\n",
                "[lp]\nuse = \"ipm\"\n",
            ),
            ("[lp.ipm]\nenabled = false\n", ""),
            (
                "[lp.simplex.adaptive]\ncompound = true\n",
                "[lp.simplex.method.dual.pricing]\nuse = \"auto\"\n",
            ),
            // An explicit pricing rule made the route stand down.
            (
                "[lp.simplex.adaptive]\ncompound = true\n\
                 [lp.simplex.method.dual.pricing]\nuse = \"devex\"\n",
                "[lp.simplex.method.dual.pricing]\nuse = \"devex\"\n",
            ),
            (
                "[lp.simplex.adaptive]\ndse_batch = true\n",
                "[lp.simplex.method.dual.pricing.steepest]\nrecompute = \"auto\"\n",
            ),
            (
                "[lp.simplex.method.dual.pricing.steepest]\nrecompute_batched = false\n",
                "[lp.simplex.method.dual.pricing.steepest]\nrecompute = \"per_row\"\n",
            ),
            (
                "[lp.simplex]\ndualize = \"on\"\n",
                "[lp.simplex.dualize]\nmode = \"on\"\n",
            ),
            (
                "[lp.simplex.adaptive]\nft_chain = true\n",
                "[lp.simplex.factorization.update]\nscheme = \"auto\"\n",
            ),
            (
                "[lp.simplex.factorization]\nupdate_scheme = \"append\"\nrefactor_clock = 4.0\n",
                "[lp.simplex.factorization.update]\nscheme = \"append\"\n\
                 [lp.simplex.factorization.rebuild]\nfill_clock = 4.0\n",
            ),
            (
                "[lp.simplex.method.dual.phase1]\nroute_shift_share = 0.4\n",
                "[lp.simplex.method.dual.phase1]\nuse = \"auto\"\n\
                 [lp.simplex.method.dual.phase1.auto]\nshift_share = 0.4\n",
            ),
            (
                "[lp.simplex.method.dual.pricing.steepest]\nabandon = true\n",
                "[lp.simplex.method.dual.pricing.steepest]\nfallback = \"devex\"\n",
            ),
            (
                "[lp.simplex.method.dual.ratio_test]\npositive_edge_psi = 0.25\n",
                "[lp.simplex.method.dual.ratio_test]\npositive_edge = 0.25\n",
            ),
            (
                "[lp.simplex.method.dual.slipstream]\nenabled = true\n",
                "[lp.simplex.method.dual.slipstream]\nmode = \"by_size\"\n",
            ),
            (
                "[lp.simplex.method.dual.slipstream]\nenabled = true\nforce = true\n",
                "[lp.simplex.method.dual.slipstream]\nmode = \"always\"\n",
            ),
            (
                "[lp.simplex.method]\nuse = \"primal\"\n[lp.simplex]\nnode_shape_select = true\n",
                "[lp.simplex.method]\nuse = \"by_shape\"\n",
            ),
            (
                "[lp.simplex.presolve]\nmode = \"on\"\nstrict = true\n",
                "[lp.simplex.presolve]\nmode = \"strict\"\n",
            ),
            (
                "[lp.simplex.presolve]\ndoubleton_capped = true\ndoubleton_uncapped = true\n",
                "[lp.simplex.presolve]\ndoubleton_fill_cap = false\n",
            ),
            (
                "[lp.simplex.presolve]\ndoubleton_capped = true\n",
                "[lp.simplex.presolve]\ndoubleton_fill_cap = true\n",
            ),
            (
                "[lp.simplex.presolve]\ndual_pin = \"off\"\n",
                "[lp.simplex.presolve]\ndual_pin = \"off\"\n",
            ),
            (
                "[lp.simplex.presolve]\ndual_pin = \"on\"\ndual_pin_all_passes = \"on\"\n",
                "[lp.simplex.presolve]\ndual_pin = \"every_pass\"\n",
            ),
            (
                "[lp.simplex.presolve]\nimplied_free_per_side = true\nimplied_free_two_sided = true\n",
                "[lp.simplex.presolve.implied]\nfree = \"per_side\"\n",
            ),
            (
                "[lp.simplex.presolve]\nimplied_free_two_sided = true\n",
                "[lp.simplex.presolve.implied]\nfree = \"two_sided\"\n",
            ),
            (
                "[lp.simplex.warm_start]\npivot_budget = \"on\"\npivot_budget_ratio = 3.0\n",
                "[lp.simplex.dive]\npivot_budget = 3.0\n",
            ),
            (
                "[lp.simplex.warm_start]\npivot_budget = \"off\"\n",
                "[lp.simplex.dive]\npivot_budget = \"off\"\n",
            ),
            // Version 0 read `yes` and `no` for a switch.
            (
                "[lp.simplex.scaling]\nenabled = \"yes\"\n",
                "[lp.simplex.scaling]\nenabled = true\n",
            ),
        ];
        for (v0, v1) in cases {
            same_as(v0, v1);
        }
    }

    /// A version-0 combination with no version-1 form is refused, naming its keys, and loads
    /// nothing.
    #[test]
    fn a_combination_version_1_cannot_say_is_refused() {
        for (v0, named) in [
            // Version 0 ran the strict presolve on large models only; version 1 runs it on all.
            (
                "[lp.simplex.presolve]\nmode = \"auto\"\nstrict = true\n",
                "lp.simplex.presolve.strict",
            ),
            // The route fell back to the cost shift above its share; version 1's falls back to
            // bound flipping.
            (
                "[lp.simplex.method.dual.phase1]\nuse = \"costshift\"\nroute_shift_share = 0.4\n",
                "lp.simplex.method.dual.phase1.route_shift_share",
            ),
            // Two version-0 keys give one version-1 key two values.
            (
                "[lp.simplex.adaptive]\nft_chain = true\n\
                 [lp.simplex.factorization.update]\nscheme = \"append\"\n",
                "lp.simplex.factorization.update.scheme",
            ),
        ] {
            let why = load(&format!("config_version = 0\n{v0}")).unwrap_err();
            assert!(why.contains(named), "{v0}: {why}");
        }
    }

    /// A key version 1 refuses is still refused in a version-1 file: the translation runs only
    /// for a file that states version 0.
    #[test]
    fn a_version_1_file_is_not_translated() {
        let why = load("[lp.simplex.presolve]\nstrict = true\n").unwrap_err();
        assert!(why.contains("lp.simplex.presolve.mode"), "{why}");
        assert!(
            FLAGS
                .iter()
                .all(|f| f.key != Some("lp.simplex.presolve.strict")),
            "strict is a version-1 setting again"
        );
    }
}
