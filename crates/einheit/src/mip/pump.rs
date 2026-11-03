//! **The event pump** — how a branch-and-bound search reports to observers and controllers
//! without ever calling one.
//!
//! The search pushes each event into a bounded channel with a non-blocking send and goes on. One
//! drain thread, started per solve, receives the events and calls the observers and controllers in
//! [`Options::callbacks`](crate::mip::Options::callbacks). A slow observer delays the drain thread,
//! never the search. When a controller asks to stop, the drain thread sets a flag the search reads
//! at its loop top; the search then ends with [`Status::Stopped`](crate::mip::Status::Stopped).
//!
//! A periodic snapshot that finds the channel full is dropped (the next one carries the newer
//! state); the root, incumbent and final events are never dropped, since the channel has room for
//! them by construction ([`CAPACITY`] is far above the number of those per solve that can be in
//! flight at once). The drain thread exists only when the callbacks are not empty.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Receiver, SyncSender, TrySendError, sync_channel};
use std::thread::JoinHandle;

use crate::lp::simplex::{Callbacks, SearchEvent};

/// Events the channel holds before a periodic snapshot is dropped.
const CAPACITY: usize = 256;

enum Event {
    Root(SearchEvent),
    Incumbent(SearchEvent),
    Nodes(SearchEvent),
    End(SearchEvent),
}

/// The search's end of the pump.
pub(crate) struct EventPump {
    tx: SyncSender<Event>,
    stop: Arc<AtomicBool>,
    drain: JoinHandle<Option<String>>,
}

impl EventPump {
    /// Start a pump for `callbacks`, or `None` when there is nothing to report to.
    pub(crate) fn start(callbacks: &Callbacks) -> Option<Self> {
        if callbacks.is_empty() {
            return None;
        }
        let (tx, rx) = sync_channel(CAPACITY);
        let stop = Arc::new(AtomicBool::new(false));
        let drain = {
            let callbacks = callbacks.clone();
            let stop = Arc::clone(&stop);
            std::thread::Builder::new()
                .name("einheit-mip-events".into())
                .spawn(move || drain(&rx, &callbacks, &stop))
                .expect("spawn the event drain thread")
        };
        Some(EventPump { tx, stop, drain })
    }

    fn send(&self, event: Event) {
        match self.tx.try_send(event) {
            Ok(()) | Err(TrySendError::Disconnected(_)) => {}
            // Full: only periodic snapshots are allowed to be lost; the rest block briefly.
            Err(TrySendError::Full(Event::Nodes(_))) => {}
            Err(TrySendError::Full(event)) => {
                let _ = self.tx.send(event);
            }
        }
    }

    pub(crate) fn root(&self, e: SearchEvent) {
        self.send(Event::Root(e));
    }

    pub(crate) fn incumbent(&self, e: SearchEvent) {
        self.send(Event::Incumbent(e));
    }

    pub(crate) fn nodes(&self, e: SearchEvent) {
        self.send(Event::Nodes(e));
    }

    /// Whether a controller asked to stop. One relaxed load.
    #[inline]
    pub(crate) fn stop_requested(&self) -> bool {
        self.stop.load(Ordering::Relaxed)
    }

    /// Send the final snapshot, wait for the drain thread to deliver everything, and return the
    /// name of the controller that asked to stop, if one did.
    pub(crate) fn finish(self, e: SearchEvent) -> Option<String> {
        self.send(Event::End(e));
        drop(self.tx);
        self.drain.join().unwrap_or(None)
    }
}

/// The drain thread: deliver every event in order until the search hangs up. An incumbent found
/// before the root concluded (by a heuristic that needs no LP) is held and delivered right after
/// the root event, or before the end when no root event comes, so observers always see the root
/// first.
fn drain(rx: &Receiver<Event>, callbacks: &Callbacks, stop: &AtomicBool) -> Option<String> {
    let mut stopped_by = None;
    let mut rooted = false;
    let mut held: Vec<SearchEvent> = Vec::new();
    while let Ok(event) = rx.recv() {
        match event {
            Event::Root(e) => {
                callbacks.search_root(&e);
                rooted = true;
                for e in held.drain(..) {
                    callbacks.search_incumbent(&e);
                }
            }
            Event::Incumbent(e) if !rooted => held.push(e),
            Event::Incumbent(e) => callbacks.search_incumbent(&e),
            Event::Nodes(e) => {
                if let Some(name) = callbacks.search_nodes(&e)
                    && stopped_by.is_none()
                {
                    stopped_by = Some(name);
                    stop.store(true, Ordering::Relaxed);
                }
            }
            Event::End(e) => {
                for e in held.drain(..) {
                    callbacks.search_incumbent(&e);
                }
                callbacks.search_end(&e);
            }
        }
    }
    stopped_by
}
