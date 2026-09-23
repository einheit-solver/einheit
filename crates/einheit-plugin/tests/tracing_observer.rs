//! The built-in `einheit.tracing` observer: selected by name, it emits the solve's start, progress
//! and end as `tracing` events, and the solve is unchanged.
#![cfg(feature = "tracing")]

use std::sync::{Arc, Mutex};

use einheit_lp::mps::parse_mps;
use einheit_lp::{Lp, Options, Status, fnv1a_f64s};
use einheit_plugin::Registry;
use tracing::field::{Field, Visit};
use tracing::span::{Attributes, Id, Record};
use tracing::{Event, Metadata, Subscriber};

fn fixture(name: &str) -> Lp {
    let path = format!(
        "{}/../einheit-lp/tests/fixtures/{name}",
        env!("CARGO_MANIFEST_DIR")
    );
    parse_mps(&std::fs::read_to_string(path).unwrap()).unwrap()
}

/// Records the `event` field of every event under the target `einheit`.
#[derive(Clone, Default)]
struct Recorder(Arc<Mutex<Vec<String>>>);

struct EventField(Option<String>);

impl Visit for EventField {
    fn record_str(&mut self, field: &Field, value: &str) {
        if field.name() == "event" {
            self.0 = Some(value.to_owned());
        }
    }
    fn record_debug(&mut self, _: &Field, _: &dyn std::fmt::Debug) {}
}

impl Subscriber for Recorder {
    fn enabled(&self, _: &Metadata<'_>) -> bool {
        true
    }
    fn new_span(&self, _: &Attributes<'_>) -> Id {
        Id::from_u64(1)
    }
    fn record(&self, _: &Id, _: &Record<'_>) {}
    fn record_follows_from(&self, _: &Id, _: &Id) {}
    fn event(&self, event: &Event<'_>) {
        if event.metadata().target() == "einheit" {
            let mut f = EventField(None);
            event.record(&mut f);
            if let Some(name) = f.0 {
                self.0.lock().unwrap().push(name);
            }
        }
    }
    fn enter(&self, _: &Id) {}
    fn exit(&self, _: &Id) {}
}

#[test]
fn the_tracing_observer_emits_the_solve_and_changes_nothing() {
    let lp = fixture("25fv47.mps");
    let registry = Registry::builtin();
    let plain = registry
        .solve("einheit.simplex", &lp, &Options::default())
        .unwrap();

    let recorder = Recorder::default();
    let traced = tracing::subscriber::with_default(recorder.clone(), || {
        let callbacks = registry.callbacks(&["einheit.tracing"], &[]).unwrap();
        let options = Options {
            callbacks,
            ..Options::default()
        };
        registry.solve("simplex", &lp, &options).unwrap()
    });
    assert_eq!(traced.solution.status, Status::Optimal);
    assert_eq!(
        (traced.solution.iters, fnv1a_f64s(&traced.solution.x)),
        (plain.solution.iters, fnv1a_f64s(&plain.solution.x))
    );
    let events = recorder.0.lock().unwrap().clone();
    assert_eq!(events.first().map(String::as_str), Some("solve_start"));
    assert_eq!(events.last().map(String::as_str), Some("solve_end"));
    assert!(events.iter().any(|e| e == "progress"), "{events:?}");
}
