//! The MIP search's own components, added to the plugin `einheit`: the branching rules and the root
//! cut loop's separators. They are written with the MIP SDK and enter the registry through the
//! same function tables as any plugin's. Called by the search, they take the search's
//! own node or round through the native token and run as the search would call them directly.

use einheit_plugin_sdk::mip::{Branch, Brancher, Ctx, Dir, MipItems, Node, Rows, Separator};
use einheit_plugin_sdk::{Config, Error, Plugin, Setting};

use super::abi::{native_branch, native_separate};
use crate::mip::brancher::{
    ALLOWANCE_FREE, ALLOWANCE_SHARE, BranchDir, MostFractional, Pseudocost, PseudocostTable,
    Reliability,
};
use crate::mip::cuts::Family;

einheit_plugin_sdk::plugin_entry!(
    /// The MIP search's own components, as items of the plugin `einheit`.
    pub(super) fn entry = plugin
);

/// The name of each of einheit's own separators and its cut loop family, in the order the root's
/// cut loop runs them.
pub(super) const SEPARATORS: [(&str, Family); 7] = [
    ("cmir", Family::Cmir),
    ("aggregation", Family::Aggregated),
    ("gmi", Family::Gmi),
    ("indicator", Family::Indicator),
    ("clique", Family::Clique),
    ("zero_half", Family::ZeroHalf),
    ("implied_bound", Family::ImpliedBound),
];

/// The cut loop family of einheit's own separator `name`.
pub(super) fn family_of(name: &str) -> Option<Family> {
    SEPARATORS
        .iter()
        .find(|(n, _)| *n == name)
        .map(|&(_, family)| family)
}

const TABLE_HELP: &str = "Where the rule keeps its statistics: one table every racer reads and \
                          writes (fleet), or one per racer (racer).";

fn plugin() -> Plugin {
    let plugin = Plugin::new("einheit", env!("CARGO_PKG_VERSION"))
        .mip_brancher("most-fractional", |_| Ok(Builtin(Box::new(MostFractional))))
        .mip_brancher("pseudocost", |c| {
            Ok(Builtin(if fleet(c)? {
                Box::new(Pseudocost::fleet())
            } else {
                Box::new(Pseudocost::default())
            }))
        })
        .setting(Setting::choice(
            "table",
            &["fleet", "racer"],
            "fleet",
            TABLE_HELP,
        ))
        .mip_brancher("reliability", |c| {
            let chain = c.bool("chain").unwrap_or(false);
            let cutoff_history = c.bool("cutoff_history").unwrap_or(true);
            let budget = budget(c)?;
            let allowance = allowance(c)?;
            Ok(Builtin(if fleet(c)? {
                Box::new(limited(
                    Reliability::fleet()
                        .with_chain(chain)
                        .with_cutoff_history(cutoff_history),
                    budget,
                    allowance,
                ))
            } else {
                Box::new(limited(
                    Reliability::default()
                        .with_chain(chain)
                        .with_cutoff_history(cutoff_history),
                    budget,
                    allowance,
                ))
            }))
        })
        .setting(Setting::choice(
            "table",
            &["fleet", "racer"],
            "fleet",
            TABLE_HELP,
        ))
        .setting(Setting::string(
            "sb_budget",
            "off",
            "Strong branching below the root may spend this many simplex iterations per \
             iteration of the racer's other LPs; `off` for no bound.",
        ))
        .setting(Setting::string(
            "sb_allowance",
            ALLOWANCE_SHARE,
            "Over the whole search, strong branching below the root may take this many simplex \
             iterations per iteration of the other LPs, and `sb_allowance_free` more; the \
             reliability threshold falls as the allowance runs out. `off` for no allowance.",
        ))
        .setting(Setting::int(
            "sb_allowance_free",
            ALLOWANCE_FREE as i64,
            "With `sb_allowance`, the simplex iterations strong branching below the root may \
             take whatever the other LPs took.",
        ))
        .setting(Setting::bool(
            "chain",
            false,
            "Start each strong-branching probe from the previous probe's final basis.",
        ))
        .setting(Setting::bool(
            "cutoff_history",
            true,
            "Score candidates by their pseudocosts and, at a small weight, how often the \
             children of earlier branchings on the column were cut off.",
        ));
    SEPARATORS.iter().fold(plugin, |plugin, &(name, family)| {
        plugin.mip_separator(name, 0, move |_| Ok(BuiltinSeparator(family)))
    })
}

fn fleet(c: &Config) -> Result<bool, Error> {
    match c.str("table").unwrap_or("fleet") {
        "fleet" => Ok(true),
        "racer" => Ok(false),
        other => Err(format!("`table` is fleet or racer, not `{other}`").into()),
    }
}

fn budget(c: &Config) -> Result<Option<f64>, Error> {
    match c.str("sb_budget").unwrap_or("off") {
        "off" => Ok(None),
        text => match text.parse::<f64>() {
            Ok(q) if q.is_finite() && q >= 0.0 => Ok(Some(q)),
            _ => Err(format!("`sb_budget` is `off` or a number >= 0, not `{text}`").into()),
        },
    }
}

/// The strong-branching allowance's share and free iterations, when `sb_allowance` sets one.
fn allowance(c: &Config) -> Result<Option<(f64, u64)>, Error> {
    let share = match c.str("sb_allowance").unwrap_or(ALLOWANCE_SHARE) {
        "off" => return Ok(None),
        text => match text.parse::<f64>() {
            Ok(q) if q.is_finite() && q >= 0.0 => q,
            _ => {
                return Err(
                    format!("`sb_allowance` is `off` or a number >= 0, not `{text}`").into(),
                );
            }
        },
    };
    let free = c.int("sb_allowance_free").unwrap_or(ALLOWANCE_FREE as i64);
    match u64::try_from(free) {
        Ok(free) => Ok(Some((share, free))),
        Err(_) => Err(format!("`sb_allowance_free` is a number >= 0, not `{free}`").into()),
    }
}

/// `rule` with the budget and the allowance its settings ask for.
fn limited<T: PseudocostTable>(
    rule: Reliability<T>,
    budget: Option<f64>,
    allowance: Option<(f64, u64)>,
) -> Reliability<T> {
    let rule = match budget {
        Some(q) => rule.with_budget(q),
        None => rule,
    };
    match allowance {
        Some((share, free)) => rule.with_allowance(share, free),
        None => rule,
    }
}

/// One of einheit's own branching rules.
struct Builtin(Box<dyn crate::mip::Brancher + Send>);

impl Brancher for Builtin {
    fn branch(&mut self, _ctx: &Ctx<'_>, node: &Node<'_>) -> Result<Branch, Error> {
        match native_branch(node) {
            Some(native) => {
                native.decide(&mut *self.0);
                Ok(Branch::Default)
            }
            None => Err("einheit's own branching rules run inside the MIP search".into()),
        }
    }

    fn observe(&mut self, col: usize, dir: Dir, distance: f64, gain: f64) {
        let dir = match dir {
            Dir::Down => BranchDir::Down,
            Dir::Up => BranchDir::Up,
        };
        self.0.observe(col, dir, distance, gain);
    }

    fn fork(&self) -> Option<Box<dyn Brancher>> {
        self.0
            .fork()
            .map(|rule| Box::new(Builtin(rule)) as Box<dyn Brancher>)
    }
}

/// One of einheit's own separators: a family of the root cut loop.
struct BuiltinSeparator(Family);

impl Separator for BuiltinSeparator {
    fn separate(&self, ctx: &Ctx<'_>, _x: &[f64], _rows: &mut Rows<'_>) -> Result<(), Error> {
        match native_separate(ctx).map(|native| native.run(self.0)) {
            Some(true) => Ok(()),
            _ => Err("einheit's own separators run in the MIP search's root cut loop".into()),
        }
    }
}
