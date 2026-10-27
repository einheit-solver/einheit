//! Whether the command line writes colour: one rule for `--help`, usage errors and the terminal
//! display, in every subcommand.
//!
//! `--color auto|always|never` decides; without it the `EINHEIT_COLOR` variable does (the same
//! three words), and without either it is `auto`. Under `auto` a stream is coloured when it is a
//! terminal, `NO_COLOR` is unset or empty, `CLICOLOR` is not `0` and `TERM` is not `dumb`;
//! `CLICOLOR_FORCE` colours it even when it is not a terminal. That is the rule clap's help
//! applies by itself, read through the same crate ([anstream](https://docs.rs/anstream)), so the
//! help and the display cannot disagree about one terminal.
//!
//! `--color` is taken off the command line before anything parses it ([`take`]), because `einheit
//! mip` and `einheit form` hand their arguments to parsers of their own that do not know it. It
//! may therefore stand anywhere before a bare `--`, in any subcommand.

use clap::builder::styling::{AnsiColor, Effects, Styles};
use clap::{Arg, Command};

/// `--color`, or `EINHEIT_COLOR`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum ColorChoice {
    /// Colour a stream that takes it: see the module documentation.
    #[default]
    Auto,
    Always,
    Never,
}

/// The variable that sets the colour choice when the command line does not.
pub(crate) const ENV: &str = "EINHEIT_COLOR";

/// The words `--color` and `EINHEIT_COLOR` accept.
const WORDS: [(&str, ColorChoice); 3] = [
    ("auto", ColorChoice::Auto),
    ("always", ColorChoice::Always),
    ("never", ColorChoice::Never),
];

impl ColorChoice {
    fn parse(word: &str) -> Option<Self> {
        WORDS
            .iter()
            .find(|(w, _)| w.eq_ignore_ascii_case(word))
            .map(|&(_, c)| c)
    }

    /// Whether `stream` (stdout or stderr) is written in colour.
    pub(crate) fn on<S: anstream::stream::RawStream>(self, stream: &S) -> bool {
        self.decide(|| anstream::AutoStream::choice(stream))
    }

    fn decide(self, auto: impl FnOnce() -> anstream::ColorChoice) -> bool {
        match self {
            Self::Always => true,
            Self::Never => false,
            Self::Auto => auto() != anstream::ColorChoice::Never,
        }
    }

    /// The same choice for clap, which applies it to the stream it writes: help to stdout, a
    /// usage error to stderr.
    pub(crate) fn clap(self) -> clap::ColorChoice {
        match self {
            Self::Auto => clap::ColorChoice::Auto,
            Self::Always => clap::ColorChoice::Always,
            Self::Never => clap::ColorChoice::Never,
        }
    }
}

/// The colours of `--help` and of a usage error: headings and the usage line in bold green,
/// options and subcommands in bold cyan, their values in cyan.
pub(crate) const STYLES: Styles = Styles::styled()
    .header(AnsiColor::Green.on_default().effects(Effects::BOLD))
    .usage(AnsiColor::Green.on_default().effects(Effects::BOLD))
    .literal(AnsiColor::Cyan.on_default().effects(Effects::BOLD))
    .placeholder(AnsiColor::Cyan.on_default())
    .error(AnsiColor::Red.on_default().effects(Effects::BOLD))
    .valid(AnsiColor::Green.on_default().effects(Effects::BOLD))
    .invalid(AnsiColor::Yellow.on_default().effects(Effects::BOLD))
    .context(AnsiColor::Cyan.on_default())
    .context_value(AnsiColor::Cyan.on_default().effects(Effects::BOLD));

/// `cmd` styled and coloured by `choice`.
pub(crate) fn paint(cmd: Command, choice: ColorChoice) -> Command {
    cmd.styles(STYLES).color(choice.clap())
}

/// The `--color` option as `--help` shows it. It is never parsed by clap: [`take`] removes it
/// first.
pub(crate) fn arg() -> Arg {
    Arg::new("color")
        .long("color")
        .value_name("auto|always|never")
        .global(true)
        .help_heading("Output")
        .help(
            "When to use colour in help, errors and the terminal display; `auto` colours a \
             terminal unless NO_COLOR is set. Without it, EINHEIT_COLOR decides [default: auto]",
        )
}

/// The colour choice `args` and the environment make, and `args` without `--color`.
///
/// The last `--color VALUE` or `--color=VALUE` before a bare `--` wins over `EINHEIT_COLOR`. An
/// unknown word on the command line is an error; in the variable it is ignored with a warning, so a
/// stale shell setting does not stop every run.
pub(crate) fn take(args: &[String]) -> Result<(ColorChoice, Vec<String>), String> {
    take_with(args, std::env::var(ENV).ok().as_deref())
}

fn take_with(args: &[String], env: Option<&str>) -> Result<(ColorChoice, Vec<String>), String> {
    let mut flag = None;
    let mut rest = Vec::with_capacity(args.len());
    let mut it = args.iter();
    while let Some(a) = it.next() {
        if a == "--" {
            rest.push(a.clone());
            rest.extend(it.cloned());
            break;
        }
        let value = match a.strip_prefix("--color") {
            Some("") => Some(
                it.next()
                    .ok_or("--color takes a value: auto, always or never")?
                    .as_str(),
            ),
            Some(glued) => glued.strip_prefix('='),
            None => None,
        };
        // `--colorful` is someone else's option.
        if value.is_none() {
            rest.push(a.clone());
            continue;
        }
        let value = value.unwrap_or_default();
        flag = Some(
            ColorChoice::parse(value)
                .ok_or_else(|| format!("--color takes auto, always or never, not `{value}`"))?,
        );
    }
    let choice = match (flag, env.filter(|v| !v.is_empty())) {
        (Some(choice), _) => choice,
        (None, Some(word)) => ColorChoice::parse(word).unwrap_or_else(|| {
            eprintln!("einheit: ignoring {ENV}={word}: it takes auto, always or never");
            ColorChoice::Auto
        }),
        (None, None) => ColorChoice::Auto,
    };
    Ok((choice, rest))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn args(words: &[&str]) -> Vec<String> {
        words.iter().map(|w| (*w).to_owned()).collect()
    }

    #[test]
    fn the_flag_is_taken_off_in_both_spellings() {
        let (choice, rest) = take_with(&args(&["mip", "--color", "never", "m.mps"]), None).unwrap();
        assert_eq!(choice, ColorChoice::Never);
        assert_eq!(rest, args(&["mip", "m.mps"]));
        let (choice, rest) = take_with(&args(&["--color=always", "--help"]), None).unwrap();
        assert_eq!(choice, ColorChoice::Always);
        assert_eq!(rest, args(&["--help"]));
    }

    #[test]
    fn the_last_flag_wins_and_beats_the_variable() {
        let line = args(&["--color", "never", "lp", "--color=always"]);
        assert_eq!(
            take_with(&line, Some("never")).unwrap().0,
            ColorChoice::Always
        );
        assert_eq!(
            take_with(&args(&["m.mps"]), Some("never")).unwrap().0,
            ColorChoice::Never
        );
        assert_eq!(
            take_with(&args(&["m.mps"]), Some("ALWAYS")).unwrap().0,
            ColorChoice::Always
        );
    }

    #[test]
    fn without_a_choice_it_is_auto() {
        assert_eq!(
            take_with(&args(&["m.mps"]), None).unwrap().0,
            ColorChoice::Auto
        );
        assert_eq!(
            take_with(&args(&["m.mps"]), Some("")).unwrap().0,
            ColorChoice::Auto
        );
        assert_eq!(
            take_with(&args(&["m.mps"]), Some("rainbow")).unwrap().0,
            ColorChoice::Auto,
            "a bad variable is ignored"
        );
    }

    #[test]
    fn a_bad_flag_is_refused_and_other_words_stay() {
        assert!(take_with(&args(&["--color", "rainbow"]), None).is_err());
        assert!(take_with(&args(&["--color"]), None).is_err());
        let line = args(&["--colorful", "--", "--color", "never"]);
        let (choice, rest) = take_with(&line, None).unwrap();
        assert_eq!(choice, ColorChoice::Auto, "after `--` it is an argument");
        assert_eq!(rest, line);
    }

    /// The styles and `--color` reach the subcommands clap renders from the `einheit` command.
    #[test]
    fn every_subcommand_is_styled_and_lists_the_option() {
        let mut cmd = paint(super::super::flags::command(), ColorChoice::Always);
        cmd.build();
        let bold_green = "\x1b[1m\x1b[32m";
        let top = cmd.render_help().ansi().to_string();
        assert!(top.contains(bold_green) && top.contains("--color"), "{top}");
        for name in ["lp", "config"] {
            let sub = cmd.find_subcommand_mut(name).unwrap();
            let help = sub.render_long_help().ansi().to_string();
            assert!(help.contains(bold_green), "{name}:\n{help}");
            assert!(help.contains("--color"), "{name}:\n{help}");
        }
    }

    #[test]
    fn always_and_never_ignore_the_stream() {
        assert!(ColorChoice::Always.decide(|| anstream::ColorChoice::Never));
        assert!(!ColorChoice::Never.decide(|| anstream::ColorChoice::Always));
        assert!(ColorChoice::Auto.decide(|| anstream::ColorChoice::Always));
        assert!(!ColorChoice::Auto.decide(|| anstream::ColorChoice::Never));
    }
}
