//! PLACEHOLDER — not a fitted artifact. `adaptive fit --unit dualize` regenerates this file from
//! the tuning corpus; until then [`super::DUALIZE_FITTED`] is `false`, the CLI refuses to arm the
//! route, and this body routes every instance to the primal form — the shipped carry.

use super::{DualizeRoute, ModelDims};

/// The routed form for one instance's solve-time model dimensions.
#[rustfmt::skip]
pub(super) fn route(_f: &ModelDims) -> DualizeRoute {
    DualizeRoute::Primal
}
