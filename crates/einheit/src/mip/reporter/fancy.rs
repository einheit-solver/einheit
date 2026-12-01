//! [`Fancy`]: the full-screen terminal display of a MIP search (`einheit mip --output fancy`).
//!
//! The display takes over the terminal's alternate screen, as `htop` or `top` do, and gives the
//! screen back when the search ends. It is drawn with ratatui on its crossterm backend:
//!
//! * **A render thread draws, the search only records.** The reporter's hooks update a shared
//!   [`State`] under a lock; a thread of the display's own redraws it every [`FRAME`], reads the
//!   keys, and follows a resize. The clock and the plots' time axes keep moving through a long
//!   root LP that reports nothing.
//! * **A frame replaces only the cells that changed**, inside one synchronized update, so the
//!   terminal never shows a half-drawn frame or a line cleared before it is redrawn.
//! * **The terminal is always given back**: when the search ends, when the reporter is dropped,
//!   on a panic, and before a second Ctrl-C ends the process.
//!
//! The terminal is in raw mode while the display is up, so Ctrl-C reaches the display as a key
//! rather than as a signal. The display does what the CLI's Ctrl-C handler does: the first Ctrl-C
//! (or `q`) raises the search's interrupt flag, and the search stops and reports its best solution;
//! a second Ctrl-C ends the process at once with status 130.
//!
//! What the search printed while it ran (each phase, and every message sent through
//! [`write_note`](super::write_note)) is kept in the display's log panel and printed to stderr when
//! the screen is given back, above the one-line summary, so the scrollback keeps the run's story.

use std::collections::VecDeque;
use std::io::{BufWriter, IsTerminal as _, Stderr, Write};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, Once, PoisonError};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use ratatui::backend::{Backend, CrosstermBackend};
use ratatui::crossterm::event::{self, Event, KeyCode, KeyEvent, KeyEventKind, KeyModifiers};
use ratatui::crossterm::{cursor, execute, queue, terminal as term};
use ratatui::layout::{Alignment, Constraint, Layout, Rect};
use ratatui::style::{Color, Modifier, Style};
use ratatui::symbols::Marker;
use ratatui::text::{Line, Span as Run};
use ratatui::widgets::{Axis, Block, Chart, Dataset, Gauge, GraphType, LegendPosition, Paragraph};
use ratatui::{Frame, Terminal};

use super::{HeuristicsQueue, Phase, Reporter, SearchEvent, Workers, fmt_opt, short};
use crate::mip::Solution;

/// How often the display redraws, and the shortest interval between two progress events it asks
/// the search for (~10 Hz: enough to feel live, cheap enough to never matter against a node LP).
const FRAME: Duration = Duration::from_millis(100);
/// The most samples the plots' trail keeps. Past it every other sample is dropped, so a long run
/// costs a bounded redraw.
const TRAIL_CAP: usize = 4096;
/// The share of the run, counted back from now, that the zoom plot shows.
const ZOOM_SHARE: f64 = 0.25;
/// The space the zoom plot leaves above and below the values it shows, as a share of their range.
const ZOOM_MARGIN: f64 = 0.1;
/// The most lines the log panel keeps.
const LOG_CAP: usize = 1000;
/// The smallest terminal the display draws in; a smaller one shows how much room it needs.
const MIN_WIDTH: u16 = 60;
const MIN_HEIGHT: u16 = 20;
/// The output buffer of one frame. A frame larger than this goes out in more than one write,
/// still inside one synchronized update.
const FRAME_BUFFER: usize = 1 << 16;

/// The incumbent's colour and the dual bound's, in the numbers and in the plots.
const INCUMBENT: Color = Color::Green;
const BOUND: Color = Color::Cyan;

/// The full-screen display of a MIP search: the racers and what the threads do, nodes per second,
/// the incumbent and the dual bound, the gap, two plots of the incumbent and the dual bound (the
/// whole run, and a zoom on its last quarter), and a log of the search's phases and messages.
///
/// [`Fancy::new`] draws when stderr is a terminal that is not `TERM=dumb`; elsewhere, and from
/// [`Fancy::headless`], it records the run and prints only the log and the summary at the end.
/// Call [`Reporter::on_done`] after the solve: it gives the terminal back and prints the summary.
pub struct Fancy {
    state: Arc<Mutex<State>>,
    /// Whether the display draws on the terminal when the search first reports.
    draws: bool,
    colour: bool,
    interrupt: Option<&'static AtomicBool>,
    /// The `elapsed` of the last progress event asked for.
    last: f64,
    ui: Option<Ui>,
}

/// The render thread and the flag that ends it.
struct Ui {
    stop: Arc<AtomicBool>,
    thread: JoinHandle<()>,
}

/// What the display shows, as the search reported it.
#[derive(Default)]
struct State {
    /// The model's name, in the title bar.
    title: String,
    /// When the reporter was made: the display's clock.
    clock: Option<Instant>,
    racers: Option<usize>,
    workers: Option<Workers>,
    /// The heuristics queue at the last progress tick, once [`Reporter::on_queue`] said.
    queue: Option<HeuristicsQueue>,
    in_root: Option<bool>,
    /// When the tree last started, in seconds since the search began; the plots mark it.
    tree_at: Option<f64>,
    incumbents: u64,
    latest: Option<SearchEvent>,
    /// The incumbent and the dual bound at each event, oldest first, thinned to [`TRAIL_CAP`].
    trail: VecDeque<Sample>,
    log: VecDeque<Entry>,
    /// Whether a key asked the search to stop.
    stopping: bool,
}

/// One line of the log panel.
#[derive(Clone, Debug, PartialEq)]
struct Entry {
    /// A new incumbent's line, drawn in the incumbent's colour.
    incumbent: bool,
    text: String,
}

/// The two curves' values at one event, model sense; `None` while a value does not exist yet.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Sample {
    t: f64,
    incumbent: Option<f64>,
    bound: Option<f64>,
}

impl State {
    /// Adds `e` to the trail, halving the trail when it passes [`TRAIL_CAP`].
    fn record(&mut self, e: &SearchEvent) {
        self.latest = Some(*e);
        let sample = Sample {
            t: e.elapsed,
            incumbent: e.incumbent.filter(|v| v.is_finite()),
            bound: e.dual_bound.filter(|v| v.is_finite()),
        };
        match self.trail.back_mut() {
            // An incumbent and a progress event at the same instant: the later one stands.
            Some(back) if back.t >= sample.t => *back = sample,
            _ => self.trail.push_back(sample),
        }
        if self.trail.len() > TRAIL_CAP {
            // Keep the even samples and the latest: a step curve only needs the samples where a
            // value changed, and every sample moves by at most one interval.
            let last = self.trail.len() - 1;
            let mut i = 0usize;
            self.trail.retain(|_| {
                let keep = i.is_multiple_of(2) || i == last;
                i += 1;
                keep
            });
        }
    }

    fn note(&mut self, line: String) {
        self.push(Entry {
            incumbent: false,
            text: line,
        });
    }

    /// A log line for the incumbent `e` reports, naming what found it when the search said.
    fn found(&mut self, e: &SearchEvent, by: Option<&str>) {
        let Some(objective) = e.incumbent else {
            return;
        };
        let by = by.map_or_else(String::new, |by| format!(" by {by}"));
        let gap = e
            .gap
            .map_or_else(String::new, |g| format!(", gap {:.2}%", g * 100.0));
        self.push(Entry {
            incumbent: true,
            text: format!(
                "{:>8.1}s  incumbent {}{by}{gap}",
                e.elapsed,
                short(objective)
            ),
        });
    }

    fn push(&mut self, entry: Entry) {
        if self.log.len() == LOG_CAP {
            self.log.pop_front();
        }
        self.log.push_back(entry);
    }

    /// Seconds since the search began: the display's clock, never behind the latest event.
    fn now(&self) -> f64 {
        let clock = self.clock.map_or(0.0, |c| c.elapsed().as_secs_f64());
        let event = self.latest.map_or(0.0, |e| e.elapsed);
        clock.max(event)
    }
}

impl Fancy {
    /// The display, drawn on the terminal when stderr is one and `TERM` is not `dumb`.
    #[must_use]
    #[allow(clippy::new_without_default)]
    pub fn new() -> Self {
        let terminal = std::io::stderr().is_terminal();
        let dumb = std::env::var_os("TERM").is_some_and(|v| v == "dumb");
        Self::with_screen(terminal && !dumb)
    }

    /// The display without a screen: it records the run, and [`Reporter::on_done`] prints the log
    /// and the summary. For tests, and for a caller that wants the summary without the display.
    #[must_use]
    pub fn headless() -> Self {
        Self::with_screen(false)
    }

    fn with_screen(draws: bool) -> Self {
        let state = State {
            clock: Some(Instant::now()),
            ..State::default()
        };
        Fancy {
            state: Arc::new(Mutex::new(state)),
            draws,
            colour: true,
            interrupt: None,
            last: 0.0,
            ui: None,
        }
    }

    /// The display with colour on or off; [`Fancy::new`] has it on.
    #[must_use]
    pub fn with_colour(mut self, colour: bool) -> Self {
        self.colour = colour;
        self
    }

    /// The name the title bar shows, such as the model's file.
    #[must_use]
    pub fn with_title(self, title: &str) -> Self {
        lock(&self.state).title = title.to_owned();
        self
    }

    /// The flag the first Ctrl-C or `q` raises to stop the search
    /// ([`Options::interrupt`](crate::mip::Options::interrupt)). Without one, Ctrl-C ends the
    /// process at once, as it does without a display.
    #[must_use]
    pub fn with_interrupt(mut self, interrupt: &'static AtomicBool) -> Self {
        self.interrupt = Some(interrupt);
        self
    }

    /// Starts the render thread the first time the search reports, when the display draws.
    fn start(&mut self) {
        if !self.draws || self.ui.is_some() {
            return;
        }
        self.draws = false;
        let Ok(screen) = open_screen() else {
            // No terminal to take over after all: record, and print the log at the end.
            return;
        };
        *sink() = Some(Arc::clone(&self.state));
        let stop = Arc::new(AtomicBool::new(false));
        let (state, ended, colour, interrupt) = (
            Arc::clone(&self.state),
            Arc::clone(&stop),
            self.colour,
            self.interrupt,
        );
        let thread = std::thread::Builder::new()
            .name("einheit-display".to_owned())
            .spawn(move || render_loop(screen, &state, &ended, colour, interrupt));
        match thread {
            Ok(thread) => self.ui = Some(Ui { stop, thread }),
            Err(_) => {
                *sink() = None;
                restore_terminal();
            }
        }
    }

    /// Ends the render thread and gives the terminal back.
    fn close(&mut self) {
        if let Some(ui) = self.ui.take() {
            ui.stop.store(true, Ordering::Relaxed);
            let _ = ui.thread.join();
        }
        *sink() = None;
        restore_terminal();
    }

    fn with_state(&mut self, f: impl FnOnce(&mut State)) {
        self.start();
        f(&mut lock(&self.state));
    }
}

impl Drop for Fancy {
    fn drop(&mut self) {
        self.close();
    }
}

impl Reporter for Fancy {
    const ACTIVE: bool = true;

    fn on_racers(&mut self, racers: usize) {
        self.with_state(|s| s.racers = Some(racers));
    }

    fn on_root(&mut self, e: &SearchEvent) {
        self.with_state(|s| s.record(e));
    }

    fn on_incumbent(&mut self, e: &SearchEvent) {
        self.on_incumbent_by(e, None);
    }

    fn on_incumbent_by(&mut self, e: &SearchEvent, by: Option<&'static str>) {
        self.with_state(|s| {
            s.incumbents += 1;
            s.record(e);
            s.found(e, by);
        });
    }

    fn on_phase(&mut self, phase: &Phase, elapsed: f64) {
        self.with_state(|s| {
            s.in_root = Some(phase.in_root());
            if let Phase::Tree { .. } = phase {
                s.tree_at = Some(elapsed);
            }
            s.note(format!("{elapsed:>8.1}s  {}", phase.describe()));
        });
    }

    fn on_workers(&mut self, w: Workers) {
        self.with_state(|s| s.workers = Some(w));
    }

    fn on_queue(&mut self, q: HeuristicsQueue) {
        self.with_state(|s| s.queue = Some(q));
    }

    fn on_progress(&mut self, e: &SearchEvent) {
        self.with_state(|s| s.record(e));
    }

    fn on_done(&mut self, sol: &Solution) {
        self.close();
        let state = lock(&self.state);
        let mut out = std::io::stderr().lock();
        for entry in &state.log {
            let _ = writeln!(out, "{}", entry.text);
        }
        let status = if self.colour {
            format!("\x1b[1m{}\x1b[0m", sol.status.as_str())
        } else {
            sol.status.as_str().to_owned()
        };
        let _ = writeln!(
            out,
            "einheit mip: {status} — objective {}, bound {}, gap {:.4}%, {} nodes in {:.1}s",
            sol.objective,
            sol.dual_bound,
            sol.gap * 100.0,
            sol.nodes,
            sol.wall_secs,
        );
    }

    fn progress_due(&mut self, elapsed: f64) -> bool {
        if elapsed - self.last >= FRAME.as_secs_f64() {
            self.last = elapsed;
            return true;
        }
        false
    }
}

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

// ---------------------------------------------------------------------------------------------
// Messages: the log panel while the display is up.
// ---------------------------------------------------------------------------------------------

/// The state of the display on screen now, which a message printed during the search goes to.
/// One per process, because there is one terminal.
static SINK: Mutex<Option<Arc<Mutex<State>>>> = Mutex::new(None);

fn sink() -> MutexGuard<'static, Option<Arc<Mutex<State>>>> {
    lock(&SINK)
}

/// Puts `message` in the log panel of the display on screen, if one is; `false` when none is, and
/// the caller prints it.
pub(super) fn note(message: std::fmt::Arguments<'_>) -> bool {
    let Some(state) = sink().clone() else {
        return false;
    };
    lock(&state).note(message.to_string());
    true
}

// ---------------------------------------------------------------------------------------------
// The screen: raw mode, the alternate screen, and giving them back.
// ---------------------------------------------------------------------------------------------

/// Whether this process has the terminal in raw mode on the alternate screen.
static TAKEN: AtomicBool = AtomicBool::new(false);

/// Gives the terminal back if the display has it: shows the cursor, leaves the alternate screen
/// and ends raw mode. Safe to call at any time and more than once; the CLI calls it before it
/// ends the process on a second Ctrl-C.
pub fn restore_terminal() {
    if TAKEN.swap(false, Ordering::SeqCst) {
        let mut err = std::io::stderr();
        let _ = execute!(
            err,
            term::EndSynchronizedUpdate,
            cursor::Show,
            term::LeaveAlternateScreen
        );
        let _ = term::disable_raw_mode();
    }
}

/// The terminal, taken over for the display.
type Screen = Terminal<CrosstermBackend<BufWriter<Stderr>>>;

/// Takes the terminal over: raw mode, the alternate screen and a hidden cursor, with the terminal
/// given back on a panic.
fn open_screen() -> std::io::Result<Screen> {
    term::enable_raw_mode()?;
    TAKEN.store(true, Ordering::SeqCst);
    restore_on_panic();
    let mut err = std::io::stderr();
    if let Err(e) = execute!(err, term::EnterAlternateScreen, cursor::Hide) {
        restore_terminal();
        return Err(e);
    }
    let out = BufWriter::with_capacity(FRAME_BUFFER, std::io::stderr());
    Terminal::new(CrosstermBackend::new(out)).inspect_err(|_| restore_terminal())
}

/// Gives the terminal back before a panic's message prints, so it lands on the normal screen.
fn restore_on_panic() {
    static HOOK: Once = Once::new();
    HOOK.call_once(|| {
        let previous = std::panic::take_hook();
        std::panic::set_hook(Box::new(move |info| {
            restore_terminal();
            previous(info);
        }));
    });
}

/// Draws one frame as one synchronized update: the terminal shows it whole or not at all.
/// `full` repaints every cell, for a resize or a screen something else wrote over.
fn draw<B: Backend<Error = std::io::Error> + Write>(
    terminal: &mut Terminal<B>,
    full: bool,
    render: impl FnOnce(&mut Frame<'_>),
) -> std::io::Result<()> {
    queue!(terminal.backend_mut(), term::BeginSynchronizedUpdate)?;
    if full {
        // `resize` over the current area clears the screen and forgets the last frame, so the
        // next draw writes every cell. Not `Terminal::clear`: it asks the terminal where the
        // cursor is and waits for the answer, and the question sits unsent in the frame buffer
        // until the wait times out.
        let area = terminal.get_frame().area();
        terminal.resize(area)?;
    }
    terminal.draw(render)?;
    execute!(terminal.backend_mut(), term::EndSynchronizedUpdate)
}

/// The render thread: a frame every [`FRAME`], the keys in between, until `stop` is raised or the
/// terminal was given back (a panic elsewhere).
fn render_loop(
    mut screen: Screen,
    state: &Mutex<State>,
    stop: &AtomicBool,
    colour: bool,
    interrupt: Option<&'static AtomicBool>,
) {
    let mut full = true;
    while !stop.load(Ordering::Relaxed) && TAKEN.load(Ordering::SeqCst) {
        let drawn = draw(&mut screen, full, |f| render(f, &lock(state), colour));
        full = false;
        if drawn.is_err() {
            break;
        }
        let deadline = Instant::now() + FRAME;
        loop {
            let left = deadline.saturating_duration_since(Instant::now());
            if left.is_zero() || !event::poll(left).unwrap_or(false) {
                break;
            }
            match event::read() {
                Ok(Event::Key(key)) => match on_key(&key, interrupt) {
                    Key::Stop => lock(state).stopping = true,
                    Key::Quit => {
                        restore_terminal();
                        std::process::exit(130);
                    }
                    Key::Redraw => full = true,
                    Key::None => {}
                },
                Ok(Event::Resize(..)) => full = true,
                _ => {}
            }
        }
    }
}

/// What a key asks of the display.
#[derive(Debug, PartialEq, Eq)]
enum Key {
    /// Stop the search: it reports its best solution.
    Stop,
    /// End the process at once.
    Quit,
    /// Repaint every cell (Ctrl-L).
    Redraw,
    None,
}

/// The first Ctrl-C, `q` or Esc raises `interrupt` and stops the search; a Ctrl-C after that, or
/// any of them with no flag to raise, quits.
fn on_key(key: &KeyEvent, interrupt: Option<&AtomicBool>) -> Key {
    if key.kind != KeyEventKind::Press {
        return Key::None;
    }
    let ctrl = key.modifiers.contains(KeyModifiers::CONTROL);
    match key.code {
        KeyCode::Char('c') if ctrl => match interrupt {
            Some(flag) if flag.swap(true, Ordering::Relaxed) => Key::Quit,
            Some(_) => Key::Stop,
            None => Key::Quit,
        },
        KeyCode::Char('l') if ctrl => Key::Redraw,
        KeyCode::Char('q') | KeyCode::Esc => match interrupt {
            Some(flag) => {
                flag.store(true, Ordering::Relaxed);
                Key::Stop
            }
            None => Key::Quit,
        },
        _ => Key::None,
    }
}

// ---------------------------------------------------------------------------------------------
// The frame.
// ---------------------------------------------------------------------------------------------

/// Styles, or none without colour.
#[derive(Clone, Copy)]
struct Paint(bool);

impl Paint {
    fn fg(self, colour: Color) -> Style {
        if self.0 {
            Style::new().fg(colour)
        } else {
            Style::new()
        }
    }
    fn bold(self) -> Style {
        if self.0 {
            Style::new().add_modifier(Modifier::BOLD)
        } else {
            Style::new()
        }
    }
    fn dim(self) -> Style {
        if self.0 {
            Style::new().add_modifier(Modifier::DIM)
        } else {
            Style::new()
        }
    }
    fn bar(self) -> Style {
        if self.0 {
            Style::new().add_modifier(Modifier::REVERSED)
        } else {
            Style::new()
        }
    }
}

/// Draws the whole display for `s` into `f`.
fn render(f: &mut Frame<'_>, s: &State, colour: bool) {
    let p = Paint(colour);
    let area = f.area();
    if area.width < MIN_WIDTH || area.height < MIN_HEIGHT {
        let text = format!(
            "einheit mip needs a terminal of at least {MIN_WIDTH}×{MIN_HEIGHT}; this one is {}×{}",
            area.width, area.height
        );
        f.render_widget(
            Paragraph::new(text).wrap(ratatui::widgets::Wrap { trim: true }),
            area,
        );
        return;
    }
    let log_rows = (area.height / 5).clamp(3, 12);
    let [title, numbers, threads, queue, gap, plots, log, footer] = Layout::vertical([
        Constraint::Length(1),
        Constraint::Length(4),
        Constraint::Length(1),
        Constraint::Length(1),
        Constraint::Length(1),
        Constraint::Min(8),
        Constraint::Length(log_rows + 2),
        Constraint::Length(1),
    ])
    .areas(area);
    let now = s.now();
    render_title(f, title, s, now, p);
    render_numbers(f, numbers, s, p);
    render_threads(f, threads, s, p);
    render_queue(f, queue, s, p);
    render_gap(f, gap, s, p);
    render_plots(f, plots, s, now, p);
    render_log(f, log, s, p);
    render_footer(f, footer, s, p);
}

fn render_title(f: &mut Frame<'_>, area: Rect, s: &State, now: f64, p: Paint) {
    let racers = match s.racers {
        Some(1) => "⚡ 1 racer".to_owned(),
        Some(n) => format!("⚡ {n} racers"),
        None => String::new(),
    };
    let place = match s.in_root {
        Some(true) => "in the root",
        Some(false) => "in the tree",
        None => "starting",
    };
    let right = format!("{place}   {racers}   {} ", fmt_clock(now));
    // The title gives way to the status on the right: cut with `…` where the two would meet.
    let room = (area.width as usize).saturating_sub(right.chars().count() + 2);
    let mut left = format!(" einheit mip  {}", s.title);
    if left.chars().count() > room {
        left = left
            .chars()
            .take(room.saturating_sub(1))
            .collect::<String>()
            + "…";
    }
    f.render_widget(Paragraph::new(left).style(p.bar().patch(p.bold())), area);
    f.render_widget(
        Paragraph::new(right)
            .alignment(Alignment::Right)
            .style(p.bar()),
        area,
    );
}

fn render_numbers(f: &mut Frame<'_>, area: Rect, s: &State, p: Paint) {
    let block = Block::bordered().border_style(p.dim());
    let inner = block.inner(area);
    f.render_widget(block, area);
    let [left, right] =
        Layout::horizontal([Constraint::Percentage(55), Constraint::Percentage(45)]).areas(inner);
    let e = s.latest;
    let label = |t: &'static str| Run::styled(format!("{t:<12}"), p.dim());
    let found = match s.incumbents {
        0 => String::new(),
        1 => "  (1 found)".to_owned(),
        n => format!("  ({n} found)"),
    };
    let incumbent = Line::from(vec![
        label("incumbent"),
        Run::styled(
            fmt_opt(e.and_then(|e| e.incumbent)),
            p.fg(INCUMBENT).patch(p.bold()),
        ),
        Run::styled(found, p.dim()),
    ]);
    let bound = Line::from(vec![
        label("dual bound"),
        Run::styled(
            fmt_opt(e.and_then(|e| e.dual_bound)),
            p.fg(BOUND).patch(p.bold()),
        ),
    ]);
    f.render_widget(Paragraph::new(vec![incumbent, bound]), left);

    let count = |v: Option<u64>| v.map_or_else(|| "-".to_owned(), group);
    let nodes = Line::from(vec![
        label("nodes"),
        Run::styled(format!("{:>14}", count(e.map(|e| e.nodes))), p.bold()),
        Run::styled("   nodes/s ", p.dim()),
        Run::styled(
            format!("{:>10}", count(e.map(|e| e.nps().round() as u64))),
            p.bold(),
        ),
    ]);
    let frontier = Line::from(vec![
        label("open nodes"),
        Run::raw(format!("{:>14}", count(e.map(|e| e.frontier as u64)))),
        Run::styled("   lp iters", p.dim()),
        Run::raw(format!("{:>11}", count(e.map(|e| e.lp_iters)))),
    ]);
    f.render_widget(Paragraph::new(vec![nodes, frontier]), right);
}

/// One meter of what the threads do, as `htop` draws a CPU: a bar split into the threads on the
/// tree, on heuristics and idle, in that order.
fn render_threads(f: &mut Frame<'_>, area: Rect, s: &State, p: Paint) {
    let Some(w) = s.workers else {
        f.render_widget(
            Paragraph::new(Line::from(vec![
                Run::styled(" threads    ", p.dim()),
                Run::styled("waiting for the first progress report", p.dim()),
            ])),
            area,
        );
        return;
    };
    let legend = format!(
        "  {} tree · {} heuristics · {} idle",
        w.tree, w.heuristics, w.idle
    );
    let head = " threads    [";
    let room = (area.width as usize)
        .saturating_sub(head.chars().count() + 1 + legend.chars().count())
        .max(10);
    let total = (w.tree + w.heuristics + w.idle).max(1);
    let tree = room * w.tree / total;
    let heuristics = room * w.heuristics / total;
    let idle = room - tree - heuristics;
    let line = Line::from(vec![
        Run::styled(head, p.dim()),
        Run::styled("|".repeat(tree), p.fg(Color::Green)),
        Run::styled("|".repeat(heuristics), p.fg(Color::Yellow)),
        Run::styled(" ".repeat(idle), p.dim()),
        Run::styled("]", p.dim()),
        Run::raw(legend),
    ]);
    f.render_widget(Paragraph::new(line), area);
}

/// The heuristics queue: how full it is, as a bar of its slots, and what its jobs did.
fn render_queue(f: &mut Frame<'_>, area: Rect, s: &State, p: Paint) {
    let head = Run::styled(" heuristics ", p.dim());
    let line = match s.queue {
        None => Line::from(vec![
            head,
            Run::styled("waiting for the first progress report", p.dim()),
        ]),
        Some(q) if !q.on => Line::from(vec![
            head,
            Run::styled("no queue: heuristics run on the racers", p.dim()),
        ]),
        Some(q) => {
            // One cell per slot up to the room there is; a larger queue is drawn to scale.
            let cells = q.capacity.clamp(1, 32);
            let full = (q.queued * cells).div_ceil(q.capacity.max(1)).min(cells);
            Line::from(vec![
                head,
                Run::styled("[", p.dim()),
                Run::styled("■".repeat(full), p.fg(Color::Yellow)),
                Run::styled("□".repeat(cells - full), p.dim()),
                Run::styled("]", p.dim()),
                Run::raw(format!(
                    "  {} of {} queued · {} run · {} found an incumbent",
                    q.queued,
                    q.capacity,
                    group(q.jobs_run),
                    group(q.jobs_paid)
                )),
            ])
        }
    };
    f.render_widget(Paragraph::new(line), area);
}

/// The gap as a bar that fills as it closes.
fn render_gap(f: &mut Frame<'_>, area: Rect, s: &State, p: Paint) {
    let gap = s.latest.and_then(|e| e.gap);
    let (ratio, label) = match gap {
        Some(g) => (
            (1.0 - g.clamp(0.0, 1.0)).clamp(0.0, 1.0),
            format!("gap {:.2}%", g * 100.0),
        ),
        None => (0.0, "gap ∞ (no incumbent yet)".to_owned()),
    };
    let [head, bar] = Layout::horizontal([Constraint::Length(12), Constraint::Min(10)]).areas(area);
    f.render_widget(Paragraph::new(" gap closed").style(p.dim()), head);
    f.render_widget(
        Gauge::default()
            .ratio(ratio)
            .label(label)
            .gauge_style(p.fg(Color::Green)),
        bar,
    );
}

/// The two plots side by side when the terminal is wide, else stacked: the whole run, and a zoom
/// on its last [`ZOOM_SHARE`].
fn render_plots(f: &mut Frame<'_>, area: Rect, s: &State, now: f64, p: Paint) {
    let span = now.max(FRAME.as_secs_f64());
    let from = span * (1.0 - ZOOM_SHARE);
    let [overview, zoom] = if area.width >= 140 {
        Layout::horizontal([Constraint::Percentage(40), Constraint::Percentage(60)]).areas(area)
    } else {
        Layout::vertical([Constraint::Percentage(40), Constraint::Percentage(60)]).areas(area)
    };
    let whole = Window::of(s, 0.0, span, 0.0);
    let last = Window::of(s, from, span, ZOOM_MARGIN);
    let factor = match (whole.span, last.span) {
        (Some(o), Some(z)) => ((o.hi - o.lo) / (z.hi - z.lo)).max(1.0),
        _ => 1.0,
    };
    let factor = if factor >= 10.0 {
        format!("{factor:.0}")
    } else {
        format!("{factor:.1}")
    };
    render_plot(
        f,
        overview,
        &whole,
        " the whole solve ".to_owned(),
        false,
        s,
        p,
    );
    render_plot(
        f,
        zoom,
        &last,
        format!(
            " the last quarter, {} to {}, zoom ×{factor} ",
            fmt_secs(from),
            fmt_secs(span)
        ),
        true,
        s,
        p,
    );
}

/// One plot's data: its time window, its vertical scale, and the two step curves.
struct Window {
    from: f64,
    to: f64,
    span: Option<Span>,
    incumbent: Vec<(f64, f64)>,
    bound: Vec<(f64, f64)>,
}

impl Window {
    /// The curves from `from` to `to` seconds, on a scale fitted to them with `margin` of their
    /// range above and below.
    fn of(s: &State, from: f64, to: f64, margin: f64) -> Window {
        let incumbent = steps(&s.trail, |x| x.incumbent, from, to);
        let bound = steps(&s.trail, |x| x.bound, from, to);
        let span = Span::fit(incumbent.iter().chain(&bound).map(|&(_, v)| v), margin);
        Window {
            from,
            to,
            span,
            incumbent,
            bound,
        }
    }
}

fn render_plot(
    f: &mut Frame<'_>,
    area: Rect,
    w: &Window,
    title: String,
    legend: bool,
    s: &State,
    p: Paint,
) {
    let block = Block::bordered()
        .title(title)
        .border_style(p.dim())
        .title_style(p.bold());
    let Some(span) = w.span else {
        let inner = block.inner(area);
        f.render_widget(block, area);
        f.render_widget(
            Paragraph::new("no bound yet: the root LP is solving")
                .style(p.dim())
                .alignment(Alignment::Center),
            inner,
        );
        return;
    };
    let tree = s
        .tree_at
        .filter(|&t| (w.from..=w.to).contains(&t))
        .map(|t| [(t, span.lo), (t, span.hi)]);
    let mut datasets = Vec::with_capacity(3);
    if let Some(tree) = &tree {
        datasets.push(
            Dataset::default()
                .name("tree starts")
                .marker(Marker::Braille)
                .graph_type(GraphType::Line)
                .style(p.dim())
                .data(tree),
        );
    }
    datasets.push(
        Dataset::default()
            .name("dual bound")
            .marker(Marker::Braille)
            .graph_type(GraphType::Line)
            .style(p.fg(BOUND))
            .data(&w.bound),
    );
    datasets.push(
        Dataset::default()
            .name("incumbent")
            .marker(Marker::Braille)
            .graph_type(GraphType::Line)
            .style(p.fg(INCUMBENT))
            .data(&w.incumbent),
    );
    let chart = Chart::new(datasets)
        .block(block)
        .legend_position(legend.then_some(LegendPosition::TopRight))
        .hidden_legend_constraints((Constraint::Ratio(1, 3), Constraint::Ratio(1, 3)))
        .x_axis(
            Axis::default()
                .bounds([w.from, w.to])
                .labels([fmt_secs(w.from), fmt_secs(w.to)])
                .style(p.dim()),
        )
        .y_axis(
            Axis::default()
                .bounds([span.lo, span.hi])
                .labels([fmt_axis(span.lo), fmt_axis(span.hi)])
                .style(p.dim()),
        );
    f.render_widget(chart, area);
}

fn render_log(f: &mut Frame<'_>, area: Rect, s: &State, p: Paint) {
    let block = Block::bordered()
        .title(" log ")
        .border_style(p.dim())
        .title_style(p.bold());
    let rows = block.inner(area).height as usize;
    let lines: Vec<Line<'_>> = s
        .log
        .iter()
        .skip(s.log.len().saturating_sub(rows))
        .map(|e| {
            let style = if e.incumbent {
                p.fg(INCUMBENT)
            } else {
                Style::new()
            };
            Line::styled(e.text.as_str(), style)
        })
        .collect();
    f.render_widget(Paragraph::new(lines).block(block), area);
}

fn render_footer(f: &mut Frame<'_>, area: Rect, s: &State, p: Paint) {
    let line = if s.stopping {
        Line::from(vec![
            Run::styled(" stopping: ", p.fg(Color::Yellow).patch(p.bold())),
            Run::raw("the search reports its best solution   "),
            Run::styled("Ctrl-C", p.bold()),
            Run::raw(" quits at once"),
        ])
    } else {
        Line::from(vec![
            Run::styled(" q", p.bold()),
            Run::raw(" stop the search and report   "),
            Run::styled("Ctrl-C", p.bold()),
            Run::raw(" stop, twice to quit   "),
            Run::styled("Ctrl-L", p.bold()),
            Run::raw(" redraw"),
        ])
    };
    f.render_widget(Paragraph::new(line).style(p.dim()), area);
}

/// The points of one step curve from `from` to `to` seconds: the value in force at `from`, a
/// vertical step at each change, and the latest value held to `to`. Only the corners are kept, so
/// a curve that rarely moves is a handful of points however long the trail.
fn steps(
    trail: &VecDeque<Sample>,
    pick: impl Fn(&Sample) -> Option<f64>,
    from: f64,
    to: f64,
) -> Vec<(f64, f64)> {
    let mut points = Vec::new();
    let mut held: Option<f64> = None;
    for sample in trail {
        if sample.t > to {
            break;
        }
        let Some(v) = pick(sample) else { continue };
        if sample.t <= from {
            held = Some(v);
            continue;
        }
        match held {
            None => points.push((sample.t, v)),
            Some(h) if h != v => {
                if points.is_empty() {
                    points.push((from, h));
                }
                points.push((sample.t, h));
                points.push((sample.t, v));
            }
            Some(h) => {
                if points.is_empty() {
                    points.push((from, h));
                }
            }
        }
        held = Some(v);
    }
    if let Some(h) = held {
        if points.is_empty() {
            points.push((from, h));
        }
        points.push((to, h));
    }
    points
}

/// A plot's vertical scale: linear from `lo` at its bottom to `hi` at its top.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Span {
    lo: f64,
    hi: f64,
}

impl Span {
    /// The span of `values`, widened by `margin` of its range above and below; a single value
    /// gets a relative hair either side, so it is a flat line in the middle. `None` when there is
    /// no value.
    fn fit(values: impl Iterator<Item = f64>, margin: f64) -> Option<Span> {
        let (lo, hi) = values.fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), v| {
            (lo.min(v), hi.max(v))
        });
        if lo > hi {
            return None;
        }
        let pad = if hi - lo <= 1e-9 * hi.abs().max(1.0) {
            1e-6 * hi.abs().max(1.0)
        } else {
            margin * (hi - lo)
        };
        Some(Span {
            lo: lo - pad,
            hi: hi + pad,
        })
    }
}

/// Seconds for a time axis: one decimal below 10 s, whole seconds from there.
fn fmt_secs(t: f64) -> String {
    if t < 10.0 {
        format!("{t:.1}s")
    } else {
        format!("{t:.0}s")
    }
}

/// The title bar's clock: `12.3s`, then `2m 05s`, then `1h 02m`.
fn fmt_clock(t: f64) -> String {
    let whole = t as u64;
    if t < 60.0 {
        format!("{t:.1}s")
    } else if whole < 3600 {
        format!("{}m {:02}s", whole / 60, whole % 60)
    } else {
        format!("{}h {:02}m", whole / 3600, whole / 60 % 60)
    }
}

/// An axis label of at most 12 characters: six significant digits, or scientific notation for a
/// value too large or too small for that.
fn fmt_axis(v: f64) -> String {
    let a = v.abs();
    if a != 0.0 && !(1e-3..1e6).contains(&a) {
        return format!("{v:.3e}");
    }
    let int_digits = if a >= 1.0 {
        a.log10().floor() as usize + 1
    } else {
        1
    };
    format!("{v:.*}", 6usize.saturating_sub(int_digits))
}

/// `1234567` as `1,234,567`.
fn group(n: u64) -> String {
    let digits = n.to_string();
    let mut out = String::with_capacity(digits.len() + digits.len() / 3);
    for (i, c) in digits.chars().enumerate() {
        if i > 0 && (digits.len() - i).is_multiple_of(3) {
            out.push(',');
        }
        out.push(c);
    }
    out
}

#[cfg(test)]
mod tests {
    use ratatui::TerminalOptions;
    use ratatui::Viewport;
    use ratatui::backend::TestBackend;
    use ratatui::buffer::Buffer;

    use super::*;

    fn event(t: f64, incumbent: Option<f64>, bound: f64) -> SearchEvent {
        SearchEvent {
            nodes: 2_000,
            frontier: 10,
            incumbent,
            dual_bound: Some(bound),
            gap: incumbent.map(|i| (i - bound).abs() / i.abs().max(1.0)),
            lp_iters: 12_345,
            elapsed: t,
        }
    }

    /// A state that has seen `events`, its clock pinned to the last one.
    fn state(events: &[SearchEvent]) -> State {
        let mut s = State::default();
        for e in events {
            s.record(e);
        }
        s
    }

    fn screen(s: &State, colour: bool, width: u16, height: u16) -> Buffer {
        let mut terminal = Terminal::new(TestBackend::new(width, height)).unwrap();
        terminal.draw(|f| render(f, s, colour)).unwrap();
        terminal.backend().buffer().clone()
    }

    fn text(b: &Buffer) -> String {
        let mut out = String::new();
        for y in 0..b.area.height {
            for x in 0..b.area.width {
                out.push_str(b[(x, y)].symbol());
            }
            out.push('\n');
        }
        out
    }

    /// The numbers the search reported are on screen: the racers, where the search is, the
    /// incumbent and how many were found, the bound, nodes per second, and what the threads do.
    #[test]
    fn the_display_shows_what_the_search_reported() {
        let mut s = state(&[event(1.0, None, 90.0), event(2.0, Some(100.0), 95.0)]);
        s.title = "knapsack.mps".to_owned();
        s.racers = Some(8);
        s.in_root = Some(false);
        s.incumbents = 3;
        s.workers = Some(Workers {
            tree: 5,
            heuristics: 2,
            idle: 1,
        });
        let shown = text(&screen(&s, true, 120, 40));
        for want in [
            "knapsack.mps",
            "8 racers",
            "in the tree",
            "100.000000",
            "(3 found)",
            "95.000000",
            "1,000",
            "12,345",
            "5 tree · 2 heuristics · 1 idle",
            "gap 5.00%",
        ] {
            assert!(shown.contains(want), "missing {want:?} in\n{shown}");
        }
    }

    /// A long title is cut before it reaches the status on the right of the title bar.
    #[test]
    fn a_long_title_gives_way_to_the_status() {
        let mut s = state(&[event(1.0, Some(100.0), 90.0)]);
        s.title = "a-model-file-name-much-longer-than-the-title-bar-has-room-for.mps".to_owned();
        s.racers = Some(8);
        s.in_root = Some(false);
        let b = screen(&s, true, 60, 20);
        let bar: String = (0..60).map(|x| b[(x, 0)].symbol()).collect();
        assert!(bar.contains('…'), "{bar}");
        assert!(bar.contains("in the tree"), "{bar}");
    }

    /// Phases and messages fill the log panel, newest at the bottom.
    #[test]
    fn the_log_panel_shows_the_latest_lines() {
        let mut s = state(&[event(1.0, None, 90.0)]);
        for i in 0..40 {
            s.note(format!("line {i}"));
        }
        let shown = text(&screen(&s, true, 100, 30));
        assert!(shown.contains("line 39"), "{shown}");
        // 30 rows give the panel 6 lines: 34 to 39.
        assert!(
            shown.contains("line 34") && !shown.contains("line 33"),
            "{shown}"
        );
    }

    /// Without colour no cell carries a colour or a modifier.
    #[test]
    fn a_display_without_colour_draws_no_styles() {
        let mut s = state(&[event(1.0, Some(100.0), 90.0), event(2.0, Some(99.0), 91.0)]);
        s.workers = Some(Workers {
            tree: 3,
            heuristics: 1,
            idle: 0,
        });
        let b = screen(&s, false, 100, 30);
        for cell in b.content() {
            assert_eq!(cell.fg, Color::Reset, "{:?}", cell);
            assert!(cell.modifier.is_empty(), "{:?}", cell);
        }
        let coloured = screen(&s, true, 100, 30);
        assert!(coloured.content().iter().any(|c| c.fg == INCUMBENT));
    }

    /// A terminal too small for the display says how much room it needs instead of drawing.
    #[test]
    fn a_small_terminal_says_what_the_display_needs() {
        let s = state(&[event(1.0, Some(100.0), 90.0)]);
        let shown = text(&screen(&s, true, 40, 10));
        assert!(shown.contains("einheit mip needs"), "{shown}");
    }

    /// Before the root LP the plots say what they wait for; the display draws at every size from
    /// the smallest it accepts without panicking.
    #[test]
    fn the_display_draws_before_the_first_event_and_at_every_size() {
        let s = State::default();
        assert!(text(&screen(&s, true, 80, 24)).contains("no bound yet"));
        let s = state(&[event(1.0, Some(100.0), 90.0), event(30.0, Some(95.0), 92.0)]);
        for (w, h) in [
            (60, 20),
            (61, 21),
            (80, 24),
            (140, 40),
            (200, 60),
            (300, 100),
        ] {
            screen(&s, true, w, h);
        }
    }

    /// The mechanism behind the flicker the hand-written display had: a frame goes out inside one
    /// synchronized update, and a frame identical to the last writes no cell, so the terminal
    /// never shows a line cleared before it is redrawn.
    #[test]
    fn a_frame_is_one_synchronized_update_and_an_unchanged_frame_writes_no_cell() {
        let out = Shared::default();
        let backend = CrosstermBackend::new(out.clone());
        let area = Rect::new(0, 0, 100, 30);
        let mut terminal = Terminal::with_options(
            backend,
            TerminalOptions {
                viewport: Viewport::Fixed(area),
            },
        )
        .unwrap();
        let s = state(&[event(1.0, Some(100.0), 90.0), event(2.0, Some(99.0), 91.0)]);

        draw(&mut terminal, false, |f| render(f, &s, true)).unwrap();
        let first = out.take();
        let begin = b"\x1b[?2026h";
        let end = b"\x1b[?2026l";
        assert!(
            first.starts_with(begin),
            "{:?}",
            String::from_utf8_lossy(&first)
        );
        assert!(
            first.ends_with(end),
            "{:?}",
            String::from_utf8_lossy(&first)
        );
        assert!(String::from_utf8_lossy(&first).contains("99.000000"));

        draw(&mut terminal, false, |f| render(f, &s, true)).unwrap();
        let second = out.take();
        assert!(second.starts_with(begin) && second.ends_with(end));
        let printed = visible(&second);
        assert!(
            printed.trim().is_empty(),
            "an unchanged frame printed {printed:?}"
        );
        // No clearing either: no erase-line or erase-screen sequence.
        let raw = String::from_utf8_lossy(&second);
        assert!(!raw.contains("\x1b[2K") && !raw.contains("\x1b[K") && !raw.contains("\x1b[2J"));
    }

    /// What `bytes` print, with every control sequence (`ESC [ … final byte`) removed.
    fn visible(bytes: &[u8]) -> String {
        let text = String::from_utf8_lossy(bytes);
        let mut out = String::new();
        let mut chars = text.chars();
        while let Some(c) = chars.next() {
            if c != '\x1b' {
                out.push(c);
                continue;
            }
            if chars.next() == Some('[') {
                for c in chars.by_ref() {
                    if ('@'..='~').contains(&c) {
                        break;
                    }
                }
            }
        }
        out
    }

    /// A full repaint (the first frame, a resize, Ctrl-L) clears and redraws every cell inside one
    /// synchronized update, and never asks the terminal where its cursor is: the question would
    /// sit unsent in the frame buffer, the wait for its answer would time out, and the display
    /// would stop after its first frame.
    #[test]
    fn a_full_repaint_redraws_every_cell_without_asking_for_the_cursor() {
        let out = Shared::default();
        let area = Rect::new(0, 0, 100, 30);
        let mut terminal = Terminal::with_options(
            Sized(CrosstermBackend::new(out.clone()), area.as_size()),
            TerminalOptions {
                viewport: Viewport::Fixed(area),
            },
        )
        .unwrap();
        let s = state(&[event(1.0, Some(100.0), 90.0), event(2.0, Some(99.0), 91.0)]);
        draw(&mut terminal, false, |f| render(f, &s, true)).unwrap();
        out.take();

        draw(&mut terminal, true, |f| render(f, &s, true)).unwrap();
        let repaint = out.take();
        let raw = String::from_utf8_lossy(&repaint);
        assert!(
            !raw.contains("\x1b[6n"),
            "a repaint asked for the cursor position"
        );
        assert!(repaint.starts_with(b"\x1b[?2026h") && repaint.ends_with(b"\x1b[?2026l"));
        assert!(
            visible(&repaint).contains("99.000000"),
            "a repaint redraws every cell"
        );
    }

    /// A crossterm backend that reports a fixed size instead of asking the terminal, so a test
    /// that clears a fixed viewport runs where there is no terminal: in CI the size query fails.
    struct Sized(CrosstermBackend<Shared>, ratatui::layout::Size);

    impl Write for Sized {
        fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
            self.0.write(buf)
        }

        fn flush(&mut self) -> std::io::Result<()> {
            Write::flush(&mut self.0)
        }
    }

    impl Backend for Sized {
        type Error = std::io::Error;

        fn draw<'a, I>(&mut self, content: I) -> std::io::Result<()>
        where
            I: Iterator<Item = (u16, u16, &'a ratatui::buffer::Cell)>,
        {
            self.0.draw(content)
        }

        fn hide_cursor(&mut self) -> std::io::Result<()> {
            self.0.hide_cursor()
        }

        fn show_cursor(&mut self) -> std::io::Result<()> {
            self.0.show_cursor()
        }

        fn get_cursor_position(&mut self) -> std::io::Result<ratatui::layout::Position> {
            self.0.get_cursor_position()
        }

        fn set_cursor_position<P: Into<ratatui::layout::Position>>(
            &mut self,
            position: P,
        ) -> std::io::Result<()> {
            self.0.set_cursor_position(position)
        }

        fn clear(&mut self) -> std::io::Result<()> {
            self.0.clear()
        }

        fn clear_region(&mut self, clear_type: ratatui::backend::ClearType) -> std::io::Result<()> {
            self.0.clear_region(clear_type)
        }

        fn size(&self) -> std::io::Result<ratatui::layout::Size> {
            Ok(self.1)
        }

        fn window_size(&mut self) -> std::io::Result<ratatui::backend::WindowSize> {
            Ok(ratatui::backend::WindowSize {
                columns_rows: self.1,
                pixels: ratatui::layout::Size::default(),
            })
        }

        fn flush(&mut self) -> std::io::Result<()> {
            Backend::flush(&mut self.0)
        }
    }

    /// A writer the test reads back.
    #[derive(Clone, Default)]
    struct Shared(Arc<Mutex<Vec<u8>>>);

    impl Shared {
        fn take(&self) -> Vec<u8> {
            std::mem::take(&mut *lock(&self.0))
        }
    }

    impl Write for Shared {
        fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
            lock(&self.0).extend_from_slice(buf);
            Ok(buf.len())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    fn press(code: KeyCode, modifiers: KeyModifiers) -> KeyEvent {
        KeyEvent::new(code, modifiers)
    }

    /// The first Ctrl-C stops the search through its flag, the second quits; `q` stops; with no
    /// flag to raise, Ctrl-C quits at once, as it does without a display.
    #[test]
    fn ctrl_c_stops_the_search_then_quits() {
        let flag = AtomicBool::new(false);
        let ctrl_c = press(KeyCode::Char('c'), KeyModifiers::CONTROL);
        assert_eq!(on_key(&ctrl_c, Some(&flag)), Key::Stop);
        assert!(flag.load(Ordering::Relaxed));
        assert_eq!(on_key(&ctrl_c, Some(&flag)), Key::Quit);

        let flag = AtomicBool::new(false);
        assert_eq!(
            on_key(&press(KeyCode::Char('q'), KeyModifiers::NONE), Some(&flag)),
            Key::Stop
        );
        assert!(flag.load(Ordering::Relaxed));
        assert_eq!(on_key(&ctrl_c, None), Key::Quit);
        assert_eq!(
            on_key(&press(KeyCode::Char('c'), KeyModifiers::NONE), None),
            Key::None
        );
        assert_eq!(
            on_key(&press(KeyCode::Char('l'), KeyModifiers::CONTROL), None),
            Key::Redraw
        );
    }

    /// A step curve keeps only its corners: the value in force at the window's start, a vertical
    /// step at each change, and the latest value held to the window's end.
    #[test]
    fn a_step_curve_keeps_its_corners() {
        let s = state(&[
            event(1.0, Some(100.0), 90.0),
            event(2.0, Some(100.0), 90.0),
            event(3.0, Some(98.0), 90.0),
            event(4.0, Some(98.0), 92.0),
        ]);
        let whole = steps(&s.trail, |x| x.incumbent, 0.0, 5.0);
        assert_eq!(
            whole,
            vec![(1.0, 100.0), (3.0, 100.0), (3.0, 98.0), (5.0, 98.0)]
        );
        // A window that starts after the first change carries the value in force into it.
        let late = steps(&s.trail, |x| x.incumbent, 3.5, 5.0);
        assert_eq!(late, vec![(3.5, 98.0), (5.0, 98.0)]);
        let bound = steps(&s.trail, |x| x.bound, 2.5, 5.0);
        assert_eq!(
            bound,
            vec![(2.5, 90.0), (4.0, 90.0), (4.0, 92.0), (5.0, 92.0)]
        );
    }

    /// The zoom is fitted to its own window with a margin, the overview to the whole run, so a
    /// poor first incumbent leaves the zoom once it is older than the window.
    #[test]
    fn the_zoom_is_fitted_to_its_window() {
        let s = state(&[
            event(1.0, Some(1000.0), 90.0),
            event(2.0, Some(101.0), 99.0),
            event(10.0, Some(100.0), 99.0),
        ]);
        let whole = Window::of(&s, 0.0, 10.0, 0.0).span.unwrap();
        assert_eq!((whole.lo, whole.hi), (90.0, 1000.0));
        let zoom = Window::of(&s, 7.5, 10.0, ZOOM_MARGIN).span.unwrap();
        assert!(zoom.hi < 102.0 && zoom.lo > 98.0, "{zoom:?}");
    }

    /// A long run keeps a bounded trail that still ends at the latest sample.
    #[test]
    fn a_long_run_is_thinned() {
        let mut s = State::default();
        for i in 0..3 * TRAIL_CAP {
            s.record(&event(i as f64 * 0.1, Some(100.0), 90.0));
        }
        assert!(s.trail.len() <= TRAIL_CAP);
        assert_eq!(s.trail.back().unwrap().t, (3 * TRAIL_CAP - 1) as f64 * 0.1);
    }

    /// A message goes to the log panel while a display is on screen, and is printed otherwise.
    #[test]
    fn a_message_goes_to_the_log_panel_while_the_display_is_up() {
        let state = Arc::new(Mutex::new(State::default()));
        assert!(!note(format_args!("before")));
        *sink() = Some(Arc::clone(&state));
        assert!(note(format_args!("einheit mip: a separator failed")));
        *sink() = None;
        assert!(!note(format_args!("after")));
        assert_eq!(
            lock(&state)
                .log
                .iter()
                .map(|e| e.text.as_str())
                .collect::<Vec<_>>(),
            ["einheit mip: a separator failed"]
        );
    }

    #[test]
    fn a_new_incumbent_is_logged_with_what_found_it() {
        let mut fancy = Fancy::headless();
        let e = |incumbent: Option<f64>, gap: Option<f64>, elapsed: f64| SearchEvent {
            nodes: 10,
            frontier: 4,
            incumbent,
            dual_bound: Some(1.0),
            gap,
            lp_iters: 100,
            elapsed,
        };
        fancy.on_incumbent_by(&e(Some(4.0), Some(0.75), 1.3), Some("sub-mip"));
        fancy.on_incumbent(&e(Some(2.0), Some(0.5), 3.0));
        // An event without an incumbent counts, but has nothing to log.
        fancy.on_incumbent_by(&e(None, None, 4.0), Some("leaf"));
        let s = lock(&fancy.state);
        assert_eq!(s.incumbents, 3);
        assert_eq!(
            s.log.iter().cloned().collect::<Vec<_>>(),
            [
                Entry {
                    incumbent: true,
                    text: "     1.3s  incumbent 4 by sub-mip, gap 75.00%".into(),
                },
                Entry {
                    incumbent: true,
                    text: "     3.0s  incumbent 2, gap 50.00%".into(),
                },
            ]
        );
    }

    #[test]
    fn the_heuristics_queue_line_says_how_full_it_is() {
        let shot = |queue: Option<HeuristicsQueue>| {
            let state = State {
                queue,
                ..State::default()
            };
            text(&screen(&state, false, 100, 30))
        };
        assert!(shot(None).contains("heuristics waiting for the first progress report"));
        assert!(shot(Some(HeuristicsQueue::default())).contains("no queue"));
        let full = HeuristicsQueue {
            on: true,
            queued: 2,
            capacity: 8,
            jobs_run: 12_345,
            jobs_paid: 3,
        };
        assert!(
            shot(Some(full))
                .contains("[■■□□□□□□]  2 of 8 queued · 12,345 run · 3 found an incumbent"),
            "{}",
            shot(Some(full))
        );
    }

    #[test]
    fn numbers_read_at_a_glance() {
        assert_eq!(group(0), "0");
        assert_eq!(group(999), "999");
        assert_eq!(group(1_234_567), "1,234,567");
        assert_eq!(fmt_clock(12.34), "12.3s");
        assert_eq!(fmt_clock(125.0), "2m 05s");
        assert_eq!(fmt_clock(3_720.0), "1h 02m");
        for v in [0.0, 1.5, -2.25, 123_456.7, 1e9, -3e-7] {
            assert!(fmt_axis(v).len() <= 12, "{v}: {}", fmt_axis(v));
        }
    }

    /// A headless display records the run and draws nothing.
    #[test]
    fn a_headless_display_records_without_a_screen() {
        let mut d = Fancy::headless().with_title("m");
        d.on_racers(4);
        d.on_phase(
            &Phase::Tree {
                racers: 4,
                early: false,
            },
            1.0,
        );
        d.on_progress(&event(1.5, Some(10.0), 9.0));
        assert!(d.ui.is_none());
        let s = lock(&d.state);
        assert_eq!(s.racers, Some(4));
        assert_eq!(s.tree_at, Some(1.0));
        assert_eq!(s.log.len(), 1);
        assert_eq!(s.trail.len(), 1);
    }
}
