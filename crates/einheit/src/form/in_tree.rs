//! A picked formulation's lazy separators run inside einheit-mip's tree.
//!
//! Each lazy separator of a picked instance becomes a lazy-constraint check of the search: every
//! point the search would install as its incumbent is read back as the instance's port values,
//! the separator is asked about it, and each cut it violates is written as a row over the flat
//! model's columns. The rows join every racer's relaxation for the rest of the search, so the
//! search proves the optimum of the completed formulation in one run, instead of the model being
//! solved again from scratch after each round of cuts.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, PoisonError};

use einheit_plugin_sdk::mip::{Ctx, LazyCheck, MipItems, Rows};
use einheit_plugin_sdk::{Error, Plugin};

use crate::form::algorithms::{Inputs, PortValues, SeparationRequest, Separator};
use crate::form::instance::{PortColumns, cut_row};
use crate::mip;

/// What the checks of one search did: the rows they wrote, and the first failure of a separator.
#[derive(Debug, Default)]
pub(crate) struct Tally {
    added: AtomicUsize,
    failure: Mutex<Option<String>>,
}

impl Tally {
    /// Rows the checks wrote.
    pub(crate) fn added(&self) -> usize {
        self.added.load(Ordering::Relaxed)
    }

    /// The first separator failure, as `<separator>: <message>`.
    pub(crate) fn failure(&self) -> Option<String> {
        self.failure
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }

    fn fail(&self, message: String) {
        let mut slot = self.failure.lock().unwrap_or_else(PoisonError::into_inner);
        if slot.is_none() {
            *slot = Some(message);
        }
    }
}

/// One picked instance's lazy separator, as the search's lazy-constraint check.
#[derive(Clone)]
pub(crate) struct Check(Arc<Inner>);

struct Inner {
    structure: String,
    inputs: Inputs,
    columns: PortColumns,
    separator: Arc<dyn Separator>,
    tally: Arc<Tally>,
}

impl Check {
    /// The check for `separator` on an instance of `structure`, whose ports are `columns` of the
    /// flat model the search runs on, counting into `tally`.
    pub(crate) fn new(
        structure: String,
        inputs: Inputs,
        columns: PortColumns,
        separator: Arc<dyn Separator>,
        tally: Arc<Tally>,
    ) -> Self {
        Check(Arc::new(Inner {
            structure,
            inputs,
            columns,
            separator,
            tally,
        }))
    }
}

impl LazyCheck for Check {
    fn check(&self, _: &Ctx<'_>, x: &[f64], rows: &mut Rows<'_>) -> Result<(), Error> {
        let inner = &self.0;
        let point: PortValues = inner
            .columns
            .iter()
            .map(|(port, keys)| {
                let values = keys
                    .iter()
                    .map(|(key, &col)| (key.clone(), x.get(col as usize).copied().unwrap_or(0.0)))
                    .collect();
                (port.clone(), values)
            })
            .collect();
        let request = SeparationRequest {
            structure: inner.structure.clone(),
            inputs: inner.inputs.clone(),
            point,
        };
        let cuts = match inner.separator.separate(&request) {
            Ok(cuts) => cuts,
            Err(e) => {
                let message = format!("{}: {e}", inner.separator.id());
                inner.tally.fail(message.clone());
                return Err(message.into());
            }
        };
        for cut in cuts {
            if cut.violation(&request.point) <= 1e-9 {
                continue;
            }
            let row = cut_row(&cut, &inner.columns, String::new());
            let (cols, vals): (Vec<usize>, Vec<f64>) =
                row.coeffs.iter().map(|&(c, v)| (c as usize, v)).unzip();
            rows.add(&cols, &vals, row.lo, row.hi)?;
            inner.tally.added.fetch_add(1, Ordering::Relaxed);
        }
        Ok(())
    }
}

/// The search's lazy-constraint checks for `checks`, through a registry of their own.
///
/// # Errors
/// When the plugin registry refuses the items, which a fault in this module would cause.
pub(crate) fn lazy_checks(checks: Vec<Check>) -> Result<Vec<mip::Lazy>, String> {
    let mut plugin = Plugin::new("einheit-form", env!("CARGO_PKG_VERSION"));
    let names: Vec<String> = (0..checks.len()).map(|k| format!("lazy{k}")).collect();
    for (name, check) in names.iter().zip(checks) {
        plugin = plugin.mip_lazy(name, move |_| Ok(check.clone()));
    }
    let mut registry = mip::plugin::registry();
    registry.add_plugin(plugin).map_err(|e| e.to_string())?;
    names
        .iter()
        .map(|name| {
            mip::plugin::lazy(&registry, &format!("einheit-form.{name}")).map_err(|e| e.to_string())
        })
        .collect()
}
