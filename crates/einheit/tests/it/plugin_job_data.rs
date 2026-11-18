//! **What a plugin heuristic declares about its job data**: its kind, and which items it reads
//! pinned at post time or live when it runs. The search reads back exactly what the plugin
//! declared, and a heuristic that declares nothing is deferred when it runs on the heuristics
//! queue's time and local otherwise.

#![cfg(feature = "mip")]

use einheit::mip::plugin;
use einheit_plugin_sdk::mip::{AtRoot, Carry, Ctx, HeurKind, JobData, JobItem, MipItems};
use einheit_plugin_sdk::{Error, Plugin};

struct Nothing;

impl einheit_plugin_sdk::mip::Heuristic for Nothing {
    fn run(&self, _ctx: &Ctx<'_>, _x: &[f64]) -> Result<(), Error> {
        Ok(())
    }
}

#[test]
fn the_search_reads_the_job_data_a_plugin_heuristic_declared() {
    let declared = JobData::deferred()
        .pinned(JobItem::NodePoint)
        .live(JobItem::SearchPoint)
        .live(JobItem::Cutoff);
    let mut registry = plugin::registry();
    registry
        .add_plugin(
            Plugin::new("test", "0.1.0")
                .mip_heuristic_with("declared", AtRoot::Defer, 0, declared.clone(), |_| {
                    Ok(Nothing)
                })
                .mip_heuristic("plain-defer", AtRoot::Defer, 0, |_| Ok(Nothing))
                .mip_heuristic("plain-inline", AtRoot::Inline, 0, |_| Ok(Nothing)),
        )
        .unwrap();
    let got = plugin::heuristic(&registry, "declared").unwrap().job_data();
    assert_eq!(got.kind, HeurKind::Deferred);
    assert_eq!(
        got.items,
        vec![
            (JobItem::NodePoint, Carry::Pinned),
            (JobItem::SearchPoint, Carry::Live),
            (JobItem::Cutoff, Carry::Live),
        ]
    );
    let defer = plugin::heuristic(&registry, "plain-defer")
        .unwrap()
        .job_data();
    assert_eq!((defer.kind, defer.items.len()), (HeurKind::Deferred, 0));
    let inline = plugin::heuristic(&registry, "plain-inline")
        .unwrap()
        .job_data();
    assert_eq!(inline.kind, HeurKind::Local);
}

/// A table's masks hold each item once: one both pinned and live, or an unknown bit or kind, is
/// not a declaration.
#[test]
fn a_mask_with_an_item_both_pinned_and_live_is_refused() {
    let both = JobItem::Incumbent.bit();
    assert!(JobData::from_table(0, both, both).is_none());
    assert!(JobData::from_table(0, 1 << 20, 0).is_none());
    assert!(JobData::from_table(7, 0, 0).is_none());
    let data = JobData::local()
        .pinned(JobItem::RootPoint)
        .live(JobItem::RootPoint);
    assert_eq!(
        data.items,
        vec![(JobItem::RootPoint, Carry::Live)],
        "the later choice stands"
    );
    let (pinned, live) = data.masks();
    assert_eq!(JobData::from_table(1, pinned, live), Some(data));
}
